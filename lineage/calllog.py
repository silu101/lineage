"""Cost and call logging for every model call, with spending caps.

Each call to a model (LLM judge, classifier, claim extractor) is recorded
with its component, model, tokens, estimated cost, time taken, outcome and
the claim it was about. Records go to a JSON-lines file
(``~/.cache/lineage/calls.jsonl`` or ``$LINEAGE_LOG``) so costs add up across
runs, and ``lineage costs`` summarises them.

Two hard caps, both optional:

- a per-run budget (``--budget`` / ``$LINEAGE_BUDGET_USD``);
- a monthly budget (``--monthly-budget`` / ``$LINEAGE_MONTHLY_BUDGET_USD``),
  counted from the log file for the current calendar month (UTC).

Before each call, ``check`` assumes the worst case (the full ``max_tokens``
of output) and refuses the call if it could cross a cap, so a cap is never
overshot. With a cap set, a model with no known price is refused too.

Costs are estimates from the list prices in ``data/prices.json``; the
provider's bill is the authority.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

PRICES = Path(__file__).parent / "data" / "prices.json"
DEFAULT_LOG = Path(os.environ.get("LINEAGE_LOG", Path.home() / ".cache" / "lineage" / "calls.jsonl"))
CHARS_PER_TOKEN = 3.0  # deliberately low, so pre-call estimates err on the high side


class BudgetExceeded(RuntimeError):
    """A model call was refused because it could cross a spending cap."""


@dataclass
class CallRecord:
    ts: str
    component: str  # judge:llm, judge:jev, extract:llm, ...
    model: str
    status: str = "ok"  # ok, refusal, truncated, error
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: Optional[float] = None  # None when the price is unknown
    seconds: float = 0.0
    run: str = ""
    claim: str = ""
    escalated: bool = False
    note: str = ""


def load_prices(path: Optional[Path | str] = None) -> dict:
    path = Path(path or os.environ.get("LINEAGE_PRICES") or PRICES)
    return json.loads(path.read_text())


def token_cost(prices: dict, model: str, input_tokens: int, output_tokens: int,
               cache_read: int = 0, cache_write: int = 0) -> Optional[float]:
    p = prices.get("models", {}).get(model)
    if not p:
        return None
    rate_in, rate_out = p["input"], p["output"]
    lc = p.get("long_context")
    if lc and input_tokens + cache_read + cache_write > lc["above"]:
        rate_in, rate_out = lc["input"], lc["output"]
    read = p.get("cache_read", rate_in * 0.1)
    write = p.get("cache_write", rate_in * 1.25)
    return (input_tokens * rate_in + output_tokens * rate_out + cache_read * read + cache_write * write) / 1e6


def call_cost(prices: dict, model: str) -> Optional[float]:
    v = prices.get("per_call", {}).get(model)
    return float(v) if isinstance(v, (int, float)) else None


class CallLog:
    def __init__(
        self,
        path: Optional[Path | str] = None,
        budget: Optional[float] = None,
        monthly_budget: Optional[float] = None,
        prices: Optional[dict] = None,
        run_id: Optional[str] = None,
    ):
        """``path=None`` keeps records in memory only (the default for library use and tests)."""
        self.path = Path(path) if path else None
        self.budget = budget
        self.monthly_budget = monthly_budget
        self.prices = prices if prices is not None else load_prices()
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.records: list[CallRecord] = []
        self._ctx: dict = {}
        self._month_before = self._spent_this_month_in_file() if monthly_budget is not None else 0.0

    @classmethod
    def from_env(cls, path: Optional[Path | str] = DEFAULT_LOG, **kw) -> "CallLog":
        def env_float(name):
            v = os.environ.get(name)
            return float(v) if v else None
        kw.setdefault("budget", env_float("LINEAGE_BUDGET_USD"))
        kw.setdefault("monthly_budget", env_float("LINEAGE_MONTHLY_BUDGET_USD"))
        return cls(path, **kw)

    # --- context ---------------------------------------------------------
    @contextmanager
    def context(self, **fields) -> Iterator[None]:
        """Attach fields (claim, escalated, ...) to every record made inside the block."""
        old = self._ctx
        self._ctx = {**old, **fields}
        try:
            yield
        finally:
            self._ctx = old

    # --- spending --------------------------------------------------------
    @property
    def spent(self) -> float:
        return sum(r.cost_usd or 0.0 for r in self.records)

    @property
    def spent_this_month(self) -> float:
        return self._month_before + self.spent

    def estimate(self, model: str, prompt_chars: int, max_output_tokens: int) -> Optional[float]:
        per_call = call_cost(self.prices, model)
        if per_call is not None:
            return per_call
        return token_cost(self.prices, model, int(prompt_chars / CHARS_PER_TOKEN) + 1, max_output_tokens)

    def check(self, model: str, prompt_chars: int = 0, max_output_tokens: int = 0) -> None:
        """Raise BudgetExceeded if this call could cross a cap. Call before every model call."""
        if self.budget is None and self.monthly_budget is None:
            return
        est = self.estimate(model, prompt_chars, max_output_tokens)
        if est is None:
            raise BudgetExceeded(
                f"no price known for {model!r}, so a spending cap cannot be enforced; "
                f"add it to prices.json or run without a budget")
        if self.budget is not None and self.spent + est > self.budget:
            raise BudgetExceeded(
                f"run budget ${self.budget:.2f}: spent ${self.spent:.4f}, next call could cost up to ${est:.4f}")
        if self.monthly_budget is not None and self.spent_this_month + est > self.monthly_budget:
            raise BudgetExceeded(
                f"monthly budget ${self.monthly_budget:.2f}: spent ${self.spent_this_month:.4f} this month, "
                f"next call could cost up to ${est:.4f}")

    # --- recording -------------------------------------------------------
    def record(self, component: str, model: str, *, status: str = "ok",
               input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
               cache_read_tokens: int = 0, cache_write_tokens: int = 0,
               seconds: float = 0.0, note: str = "") -> CallRecord:
        if input_tokens is not None and output_tokens is not None:
            cost = token_cost(self.prices, model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
        else:
            cost = call_cost(self.prices, model)
        rec = CallRecord(
            ts=datetime.now(timezone.utc).isoformat(timespec="seconds"), component=component, model=model,
            status=status, input_tokens=input_tokens, output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens,
            cost_usd=round(cost, 6) if cost is not None else None, seconds=round(seconds, 3),
            run=self.run_id, claim=str(self._ctx.get("claim", ""))[:300],
            escalated=bool(self._ctx.get("escalated", False)), note=note,
        )
        self.records.append(rec)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    @contextmanager
    def timed(self) -> Iterator[list[float]]:
        """``with log.timed() as t: ...`` then ``t[0]`` is the elapsed seconds."""
        out = [0.0]
        start = time.monotonic()
        try:
            yield out
        finally:
            out[0] = time.monotonic() - start

    def _spent_this_month_in_file(self) -> float:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        return sum(r.cost_usd or 0.0 for r in read_log(self.path) if r.ts.startswith(month)) if self.path else 0.0


# --- the log used by judges and extractors ----------------------------------

_current: Optional[CallLog] = None  # in-memory until a caller installs a file-backed log


def current() -> CallLog:
    global _current
    if _current is None:
        _current = CallLog()
    return _current


@contextmanager
def use(log: CallLog) -> Iterator[CallLog]:
    """Make ``log`` the log every model call in this block writes to."""
    global _current
    old = _current
    _current = log
    try:
        yield log
    finally:
        _current = old


# --- reading and summarising ------------------------------------------------

def read_log(path: Optional[Path | str]) -> list[CallRecord]:
    if not path or not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            try:
                out.append(CallRecord(**json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                continue  # a damaged line should not hide the rest
    return out


@dataclass
class Summary:
    calls: int = 0
    cost: float = 0.0
    unpriced_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    claims: int = 0
    by_status: dict = field(default_factory=dict)


def summarise(records: list[CallRecord]) -> dict[str, Summary]:
    """Totals overall, per month, and per component/model."""
    groups: dict[str, list[CallRecord]] = defaultdict(list)
    for r in records:
        groups["all"].append(r)
        groups[f"month {r.ts[:7]}"].append(r)
        groups[f"{r.component} / {r.model}"].append(r)
    out = {}
    for key, rs in groups.items():
        s = Summary(calls=len(rs))
        status: dict[str, int] = defaultdict(int)
        for r in rs:
            s.cost += r.cost_usd or 0.0
            s.unpriced_calls += r.cost_usd is None
            s.input_tokens += r.input_tokens or 0
            s.output_tokens += r.output_tokens or 0
            status[r.status] += 1
        s.claims = len({r.claim for r in rs if r.claim})
        s.by_status = dict(status)
        out[key] = s
    return out


def format_summary(records: list[CallRecord]) -> str:
    if not records:
        return "No model calls logged."
    sums = summarise(records)
    lines = [f"{'':<38}{'calls':>7}{'cost (US$)':>13}{'per claim':>12}{'in tok':>11}{'out tok':>10}"]
    order = ["all"] + sorted(k for k in sums if k.startswith("month ")) + sorted(
        k for k in sums if k != "all" and not k.startswith("month "))
    for k in order:
        s = sums[k]
        per = f"{s.cost / s.claims:.4f}" if s.claims else "—"
        lines.append(f"{k[:37]:<38}{s.calls:>7}{s.cost:>13.4f}{per:>12}{s.input_tokens:>11}{s.output_tokens:>10}")
    total = sums["all"]
    bad = {k: v for k, v in total.by_status.items() if k != "ok"}
    if bad:
        lines.append("Not ok: " + ", ".join(f"{v} {k}" for k, v in sorted(bad.items())))
    if total.unpriced_calls:
        lines.append(f"{total.unpriced_calls} calls have no known price and are not in the totals.")
    lines.append("Costs are estimates from list prices (lineage/data/prices.json), not a bill.")
    return "\n".join(lines)
