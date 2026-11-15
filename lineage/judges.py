"""Judges decide how well a passage supports a claim.

Every judge returns a verdict with a probability per option, so judges can be
compared and chained. The intended production setup is a cascade:

    ClassifierJudge (cheap, calibrated, e.g. Jev)  ->  LLMJudge only when unsure

HeuristicJudge needs no API and no network. It is the offline baseline used
by the tests and the evaluation harness, and the floor any model must beat.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from . import calllog
from .drift import check_drift
from .passages import best_passage, overlap
from .schema import Basis, DriftFlag, Verdict

VERDICT_OPTIONS = [Verdict.SUPPORTS, Verdict.PARTLY, Verdict.CONTRADICTS, Verdict.NOT_MENTIONED]


@dataclass
class Judgement:
    verdict: Verdict
    probs: dict[str, float]
    passage: str
    judge: str
    basis: Basis = Basis.MODEL
    drift: list[DriftFlag] = field(default_factory=list)
    escalated: bool = False

    @property
    def confidence(self) -> float:
        return max(self.probs.values()) if self.probs else 0.0


class Judge(Protocol):
    name: str

    def judge(self, claim: str, source_text: str) -> Judgement: ...


_NEG = re.compile(r"\b(no|not|never|none|neither|nor|failed to|did not|does not|doesn't|didn't)\b", re.I)
_OPPOSITES = [
    ("increase", "decrease"), ("increases", "decreases"), ("higher", "lower"),
    ("raises", "lowers"), ("more", "less"), ("more", "fewer"), ("rise", "fall"),
    ("rose", "fell"), ("rise", "fell"), ("benefit", "harm"),
]


def _contradicts(claim: str, passage: str) -> bool:
    if bool(_NEG.search(claim)) != bool(_NEG.search(passage)):
        return True
    c, p = claim.lower(), passage.lower()
    def n(word, text):
        return len(re.findall(rf"\b{word}\b", text))

    # The claim uses a word more often than the passage while the passage uses its
    # opposite more often than the claim. "Higher steps, lower mortality" on both
    # sides is agreement; "higher ... higher" against "higher ... lower" is not.
    return any(
        (n(a, c) > n(a, p) and n(b, p) > n(b, c)) or (n(b, c) > n(b, p) and n(a, p) > n(a, c))
        for a, b in _OPPOSITES
    )


class HeuristicJudge:
    """Offline baseline: passage ranking + word overlap + mechanical drift."""

    name = "heuristic"

    def __init__(self, min_overlap: float = 0.5):
        self.min_overlap = min_overlap

    def judge(self, claim: str, source_text: str) -> Judgement:
        _, passage = best_passage(claim, source_text)
        ov = overlap(claim, passage) if passage else 0.0
        drift = check_drift(claim, passage) if passage else []
        if ov < self.min_overlap:
            v, conf = Verdict.NOT_MENTIONED, 0.5 + 0.4 * (1 - ov / self.min_overlap)
        elif _contradicts(claim, passage):
            v, conf = Verdict.CONTRADICTS, 0.55
        elif drift:
            v, conf = Verdict.PARTLY, 0.6 + 0.1 * min(len(drift), 3)
        else:
            v, conf = Verdict.SUPPORTS, 0.45 + 0.5 * ov
        rest = (1 - conf) / (len(VERDICT_OPTIONS) - 1)
        probs = {o.value: (conf if o == v else rest) for o in VERDICT_OPTIONS}
        return Judgement(v, probs, passage, self.name, Basis.SOURCE_QUOTE if passage else Basis.MODEL, drift)


# --- Classifier judge (Jev or similar) ------------------------------------

class ClassifierClient(Protocol):
    def classify(self, text: str, question: str, options: list[str]) -> dict[str, float]:
        """Return a probability per option."""
        ...


class JevClient:
    """Placeholder for the Jev API.

    Jev answers user-defined questions about a text, returning a yes/no
    probability or a choice from a supplied list with per-option
    probabilities. Its public API format was not available when this was
    written, so ``classify`` must be filled in from Jev's docs once access is
    granted. Everything else in the pipeline already works with any client
    that returns per-option probabilities.
    """

    def __init__(self, api_key: Optional[str] = None, endpoint: Optional[str] = None):
        self.api_key = api_key or os.environ.get("JEV_API_KEY")
        self.endpoint = endpoint or os.environ.get("JEV_ENDPOINT")

    def classify(self, text: str, question: str, options: list[str]) -> dict[str, float]:
        raise NotImplementedError(
            "Fill in JevClient.classify from Jev's API docs (set JEV_API_KEY and JEV_ENDPOINT)."
        )


DRIFT_QUESTIONS = {
    "hedge_dropped": "Is the CLAIM stated more certainly than the PASSAGE (a hedge such as 'may' or 'up to' was dropped)?",
    "scope_widened": "Does the CLAIM apply to a wider group of people or cases than the PASSAGE studied?",
    "causal_upgrade": "Does the CLAIM state a cause where the PASSAGE only reports an association?",
}


class ClassifierJudge:
    """Asks a classification model the verdict and drift questions.

    Mechanical drift checks still run; the model adds drift flags only for
    the kinds code cannot see reliably.
    """

    def __init__(self, client: ClassifierClient, name: str = "classifier", drift_threshold: float = 0.6):
        self.client = client
        self.name = name
        self.drift_threshold = drift_threshold

    def _classify(self, text: str, question: str, options: list[str]) -> dict[str, float]:
        log = calllog.current()
        log.check(self.name, len(text) + len(question))
        with log.timed() as t:
            try:
                probs = self.client.classify(text, question, options)
            except Exception as e:
                log.record(f"judge:{self.name}", self.name, status="error", seconds=t[0], note=str(e)[:200])
                raise
        log.record(f"judge:{self.name}", self.name, seconds=t[0])
        return probs

    def judge(self, claim: str, source_text: str) -> Judgement:
        _, passage = best_passage(claim, source_text)
        text = f"PASSAGE:\n{passage}\n\nCLAIM:\n{claim}"
        probs = self._classify(
            text,
            "Does the PASSAGE support the CLAIM?",
            [o.value for o in VERDICT_OPTIONS],
        )
        verdict = Verdict(max(probs, key=probs.get))
        drift = check_drift(claim, passage)
        seen = {d.kind for d in drift}
        for kind, q in DRIFT_QUESTIONS.items():
            if kind in seen:
                continue
            yn = self._classify(text, q, ["yes", "no"])
            if yn.get("yes", 0) >= self.drift_threshold:
                drift.append(DriftFlag(kind, f"model: {yn['yes']:.0%} confident", Basis.MODEL))
        if drift and verdict == Verdict.SUPPORTS:
            verdict = Verdict.PARTLY
        return Judgement(verdict, probs, passage, self.name, Basis.MODEL, drift)


# --- LLM judge ------------------------------------------------------------

LLM_PROMPT = """You check whether a source passage supports a claim.

PASSAGE:
{passage}

CLAIM:
{claim}

Answer with JSON only:
{{"verdict": one of {options}, "probs": {{option: probability, ...}}, "drift": [list of any of "number_changed", "hedge_dropped", "scope_widened", "causal_upgrade"]}}"""


class LLMError(RuntimeError):
    """The model returned no usable verdict (refusal, cut off, or unparseable)."""


class LLMJudge:
    """Frontier-model judge, used for escalation. Needs the anthropic SDK and credentials.

    Every call is checked against the spending caps and logged (see calllog).
    """

    def __init__(self, model: Optional[str] = None, name: str = "llm", client=None, max_tokens: int = 2048):
        self.model = model or os.environ.get("LINEAGE_LLM_MODEL", "claude-sonnet-5-5")
        self.name = name
        self.max_tokens = max_tokens  # room for thinking, which current models do by default
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily so the package works offline
            self._client = anthropic.Anthropic()
        return self._client

    def judge(self, claim: str, source_text: str) -> Judgement:
        _, passage = best_passage(claim, source_text)
        prompt = LLM_PROMPT.format(passage=passage, claim=claim, options=[o.value for o in VERDICT_OPTIONS])
        log = calllog.current()
        log.check(self.model, len(prompt), self.max_tokens)
        with log.timed() as t:
            try:
                msg = self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
            except Exception as e:
                log.record(f"judge:{self.name}", self.model, status="error", seconds=t[0], note=str(e)[:200])
                raise
        u = msg.usage
        status = {"refusal": "refusal", "max_tokens": "truncated"}.get(msg.stop_reason, "ok")
        log.record(
            f"judge:{self.name}", self.model, status=status, seconds=t[0],
            input_tokens=u.input_tokens, output_tokens=u.output_tokens,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        if status != "ok":
            raise LLMError(f"{self.model} stopped with {msg.stop_reason}")
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        try:
            data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        except json.JSONDecodeError as e:
            raise LLMError(f"{self.model} returned no JSON verdict") from e
        verdict = Verdict(data["verdict"])
        probs = {k: float(v) for k, v in data.get("probs", {verdict.value: 1.0}).items()}
        drift = check_drift(claim, passage)
        seen = {d.kind for d in drift}
        drift += [DriftFlag(k, "model", Basis.MODEL) for k in data.get("drift", []) if k not in seen]
        return Judgement(verdict, probs, passage, self.name, Basis.MODEL, drift)


class CascadeJudge:
    """Use a cheap judge; escalate to a stronger one when it is unsure."""

    def __init__(self, first: Judge, second: Judge, threshold: float = 0.7):
        self.first, self.second, self.threshold = first, second, threshold
        self.name = f"{first.name}->{second.name}"
        self.calls = {"first": 0, "escalated": 0}

    def judge(self, claim: str, source_text: str) -> Judgement:
        self.calls["first"] += 1
        j = self.first.judge(claim, source_text)
        if j.confidence >= self.threshold:
            return j
        self.calls["escalated"] += 1
        with calllog.current().context(escalated=True):
            try:
                j2 = self.second.judge(claim, source_text)
            except LLMError:
                self.calls["failed"] = self.calls.get("failed", 0) + 1
                return j  # the failed call is in the log; keep the cheap verdict
        j2.escalated = True
        return j2
