"""Telephone-game evaluation: does checking only one step miss drift from earlier steps?

Each chain is a real source passage followed by three retellings
(original -> step 1 -> step 2 -> step 3). Chains come in three kinds:

- ``upstream``: the drift is introduced at step 1 or 2, and later steps repeat it
  faithfully. The final claim is wrong, but it matches the source it cites.
- ``last_hop``: steps 1 and 2 are faithful; step 3 drifts.
- ``faithful``: every step is reworded, but the facts are kept.

Every chain is checked three ways with the same judge:

- ``one_step``: the final claim against the step it cites (step 2), which is
  what checkers usually do;
- ``every_step``: each step against the one before it, flagged if any step fails;
- ``origin``: the final claim against the original passage, which is what Lineage does.

A check "flags" a pair when the verdict is anything other than "supports".
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import calllog
from .eval import wilson
from .schema import Verdict

DATA = Path(__file__).parent / "data" / "telephone.json"
CATEGORIES = ("upstream", "last_hop", "faithful")
CONDITIONS = ("one_step", "every_step", "origin")


def load(path: Path = DATA) -> list[dict]:
    return json.loads(Path(path).read_text())["chains"]


def pairs(chain: dict, condition: str) -> list[tuple[str, str]]:
    """(claim, source text) pairs a condition checks for one chain."""
    texts = [chain["source"]["passage"], *chain["hops"]]
    if condition == "one_step":
        return [(texts[-1], texts[-2])]
    if condition == "every_step":
        return [(texts[i + 1], texts[i]) for i in range(len(texts) - 1)]
    if condition == "origin":
        return [(texts[-1], texts[0])]
    raise ValueError(f"unknown condition: {condition}")


def evaluate(judge, chains=None, conditions=CONDITIONS) -> dict:
    """Run every chain under every condition. Judgements of the same pair are reused."""
    chains = chains if chains is not None else load()
    memo: dict[tuple[str, str], object] = {}
    rows = []
    for ch in chains:
        for cond in conditions:
            checks = []
            for claim, source in pairs(ch, cond):
                if (claim, source) not in memo:
                    with calllog.current().context(claim=f"{ch['id']}:{cond}"):
                        memo[(claim, source)] = judge.judge(claim, source)
                j = memo[(claim, source)]
                checks.append({"verdict": j.verdict.value, "flags": sorted({d.kind for d in j.drift})})
            rows.append({"chain": ch["id"], "category": ch["category"], "condition": cond,
                         "flagged": any(c["verdict"] != Verdict.SUPPORTS.value for c in checks),
                         "checks": checks})
    return {"judge": judge.name, "rows": rows, "judge_calls": len(memo)}


def summarise(result: dict) -> dict:
    """Flag rate per (category, condition)."""
    out: dict = defaultdict(lambda: {"n": 0, "flagged": 0, "checks": 0})
    for r in result["rows"]:
        s = out[(r["category"], r["condition"])]
        s["n"] += 1
        s["flagged"] += r["flagged"]
        s["checks"] += len(r["checks"])
    return dict(out)


def format_report(result: dict) -> str:
    s = summarise(result)

    def cell(cat, cond):
        x = s.get((cat, cond))
        if not x:
            return "—"
        lo, hi = wilson(x["flagged"], x["n"])
        return f"{x['flagged']}/{x['n']} ({lo:.0%}–{hi:.0%})"

    head = f"{'chains':<14}" + "".join(f"{c:<22}" for c in CONDITIONS)
    lines = [f"Judge: {result['judge']}", "",
             "Share of chains flagged (95% CI). Upstream and last-step chains should be flagged;",
             "faithful chains should not.", "", head]
    for cat in CATEGORIES:
        lines.append(f"{cat:<14}" + "".join(f"{cell(cat, c):<22}" for c in CONDITIONS))
    checks = {c: sum(x["checks"] for (cat, cond), x in s.items() if cond == c) for c in CONDITIONS}
    lines += ["", "checks per condition: " + ", ".join(f"{c} {n}" for c, n in checks.items()),
              f"distinct judge calls: {result['judge_calls']}"]
    misses = [r for r in result["rows"] if r["flagged"] != (r["category"] != "faithful")]
    if misses:
        lines += ["", "Wrong calls (chain, condition: verdicts):"]
        for r in misses:
            what = "missed" if r["category"] != "faithful" else "false alarm"
            v = "; ".join(c["verdict"] + (f" {c['flags']}" if c["flags"] else "") for c in r["checks"])
            lines.append(f"  {what:<12}{r['chain']}, {r['condition']}: {v}")
    return "\n".join(lines)


def run(judge, out: Path | None = None) -> str:
    result = evaluate(judge)
    if out:
        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return format_report(result)
