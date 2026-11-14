"""Claim extraction: the rule-based parser, or an LLM that splits compound sentences.

Both have the same interface, ``extract(text, source_id) -> list[Claim]``,
and return claims in document order with the citations of the sentence they
came from.

``LLMExtractor`` only sends sentences likely to hold more than one claim
(long, several numbers, or a semicolon) and only splits them; it never adds
claims. Every split claim must stay grounded in its sentence, or the
original sentence is kept instead:

- every number in the claim appears in the sentence;
- nearly all of the claim's content words appear in the sentence;
- a hedge attached to a number in the sentence ("about 0.05 Wh", "up to 40%")
  is kept with that number, so splitting cannot itself drop a hedge.

Splits are cached on disk by model, effort, prompt version and sentence, so
the same text is never paid for twice. Every call goes through the call log
and its spending caps.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional, Protocol

from . import calllog
from .parser import classify_kind, extract_claims, split_sentences, strip_citations
from .passages import tokens
from .schema import Claim

PROMPT_VERSION = "split-v1"
DEFAULT_CACHE = Path(os.environ.get("LINEAGE_CACHE_DIR", Path.home() / ".cache" / "lineage")) / "extract"

_NUM = re.compile(r"(?<![A-Za-z0-9.])\d+(?:[.,]\d+)*")
_HEDGE_BEFORE_NUM = re.compile(
    r"\b(about|around|roughly|approximately|approx\.|nearly|almost|up to|over|more than|less than|"
    r"at least|at most|as much as|as many as|some|~)\s*$", re.I)


class Extractor(Protocol):
    name: str

    def extract(self, text: str, source_id: str) -> list[Claim]: ...


class RuleExtractor:
    """One claim per sentence (the offline default)."""

    name = "rules"

    def extract(self, text: str, source_id: str) -> list[Claim]:
        return extract_claims(text, source_id)


SPLIT_PROMPT = """You split sentences from a document into single, self-contained factual claims, so each claim can be checked against a source on its own.

Rules:
- Return only sentences that contain more than one claim. Leave out any sentence that is already a single claim.
- Use the sentence's own words. You may repeat the subject or context (who, where, when, which study) so each claim stands alone.
- Never add facts, numbers, units or qualifiers that are not in the sentence, and never drop them from the part you keep.
- Keep every hedge with the number or statement it qualifies ("about 0.05 Wh", "may reduce", "up to 40%").
- Do not split a number from its range, unit or comparison.

Sentences:
{sentences}"""

SPLIT_SCHEMA = {
    "type": "object",
    "properties": {
        "splits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "claims": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["sentence", "claims"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["splits"],
    "additionalProperties": False,
}


def is_candidate(sentence: str) -> bool:
    """Might this sentence hold more than one claim?"""
    nums = len(_NUM.findall(sentence))
    return ";" in sentence or nums >= 2 or len(sentence.split()) >= 30


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUM.findall(text)]


def grounded(claim: str, sentence: str) -> Optional[str]:
    """None if ``claim`` is faithful to ``sentence``, else the reason it is not."""
    s_nums = set(_numbers(sentence))
    for n in _numbers(claim):
        if n not in s_nums:
            return f"number {n} is not in the sentence"
    s_tok = set(tokens(sentence))
    c_tok = [t for t in tokens(claim) if not t.isdigit()]
    if c_tok:
        hits = sum(1 for t in c_tok if t in s_tok or any(t[:5] == u[:5] for u in s_tok if len(t) > 4))
        if hits / len(c_tok) < 0.8:
            return "words not in the sentence"
    for m in _NUM.finditer(sentence):
        hedge = _HEDGE_BEFORE_NUM.search(sentence[: m.start()])
        num = m.group().replace(",", "")
        if hedge and num in _numbers(claim):
            pat = rf"{re.escape(hedge.group(1))}\s*{re.escape(m.group())}"
            if not re.search(pat, claim, re.I):
                return f'hedge "{hedge.group(1)}" dropped from {m.group()}'
    return None


class LLMExtractor:
    """Splits compound sentences with a model, behind the same interface as the rules."""

    name = "llm"

    def __init__(self, model: Optional[str] = None, client=None, effort: Optional[str] = None,
                 batch_size: int = 40, max_tokens: int = 8000, cache_dir: Optional[Path | str] = DEFAULT_CACHE):
        self.model = model or os.environ.get("LINEAGE_EXTRACT_MODEL", "claude-sonnet-5-5")
        self.effort = effort or os.environ.get("LINEAGE_EXTRACT_EFFORT", "low")
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._client = client
        self.warnings: list[str] = []
        self.rejected: list[tuple[str, str, str]] = []  # (sentence, claim, reason)

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily so the package works offline
            self._client = anthropic.Anthropic()
        return self._client

    # --- public ----------------------------------------------------------
    def extract(self, text: str, source_id: str) -> list[Claim]:
        sentences = extract_claims(text, source_id)  # one per sentence, citations attached
        todo = [i for i, c in enumerate(sentences) if is_candidate(c.text)]
        splits: dict[int, list[str]] = {}
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            splits.update(self._split([sentences[i].text for i in batch], batch))
        out: list[Claim] = []
        for i, c in enumerate(sentences):
            parts = splits.get(i)
            if not parts:
                out.append(c)
                continue
            for p in parts:
                out.append(Claim(text=p, source_id=source_id, kind=classify_kind(p), citations=list(c.citations),
                                 has_number=bool(re.search(r"\d", p)), extracted_by=f"model:{self.model}",
                                 from_sentence=c.text))
        return out

    # --- one batch -------------------------------------------------------
    def _split(self, texts: list[str], index: list[int]) -> dict[int, list[str]]:
        raw = self._cached_or_call(texts)
        if raw is None:
            return {}
        result: dict[int, list[str]] = {}
        for item in raw:
            k = item.get("sentence")
            if not isinstance(k, int) or not 1 <= k <= len(texts):
                continue
            sentence = texts[k - 1]
            claims = [c.strip() for c in item.get("claims", []) if isinstance(c, str) and c.strip()]
            good = []
            for c in claims:
                reason = grounded(c, sentence)
                if reason:
                    self.rejected.append((sentence, c, reason))
                else:
                    good.append(c)
            if len(good) >= 2 and len(good) == len(claims):
                result[index[k - 1]] = good
            elif claims:
                self.warnings.append(f"kept the whole sentence: a split part was not grounded in it ({sentence[:80]}…)")
        return result

    def _cache_path(self, texts: list[str]) -> Optional[Path]:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(json.dumps([PROMPT_VERSION, self.model, self.effort, texts]).encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key[:24]}.json"

    def _cached_or_call(self, texts: list[str]) -> Optional[list[dict]]:
        path = self._cache_path(texts)
        if path and path.exists():
            try:
                return json.loads(path.read_text())["splits"]
            except (json.JSONDecodeError, KeyError):
                pass
        listing = "\n".join(f"[{n}] {t}" for n, t in enumerate(texts, 1))
        prompt = SPLIT_PROMPT.format(sentences=listing)
        log = calllog.current()
        log.check(self.model, len(prompt), self.max_tokens)
        with log.timed() as t:
            try:
                msg = self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    output_config={"effort": self.effort,
                                   "format": {"type": "json_schema", "schema": SPLIT_SCHEMA}},
                )
            except Exception as e:
                log.record("extract:llm", self.model, status="error", seconds=t[0], note=str(e)[:200])
                self.warnings.append(f"claim splitting failed ({type(e).__name__}); used one claim per sentence")
                return None
        u = msg.usage
        status = {"refusal": "refusal", "max_tokens": "truncated"}.get(msg.stop_reason, "ok")
        log.record("extract:llm", self.model, status=status, seconds=t[0],
                   input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                   cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                   cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                   note=f"{len(texts)} sentences")
        if status != "ok":
            self.warnings.append(f"claim splitting stopped ({msg.stop_reason}); used one claim per sentence")
            return None
        try:
            text = next(b.text for b in msg.content if getattr(b, "type", "") == "text")
            splits = json.loads(text)["splits"]
        except (StopIteration, json.JSONDecodeError, KeyError, TypeError):
            self.warnings.append("claim splitting returned no usable JSON; used one claim per sentence")
            return None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": self.model, "texts": texts, "splits": splits}, ensure_ascii=False))
        return splits


def make_extractor(name: str) -> Extractor:
    if name == "rules":
        return RuleExtractor()
    if name == "llm":
        return LLMExtractor()
    raise SystemExit(f"unknown extractor: {name}")


def raw_sentence_for(text: str, clean: str) -> Optional[str]:
    """The sentence of ``text`` (with its citation markers) whose clean form is ``clean``."""
    for s in split_sentences(text):
        if strip_citations(s) == clean:
            return s
    return None


