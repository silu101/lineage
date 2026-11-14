"""Planted-distortion evaluation.

Each item is a source passage plus hand-written variants of a claim citing
it. Because each distortion was planted on purpose, the correct verdict and
drift flag are known exactly. Any judge can be scored on the same set.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from .schema import Verdict

DATA = Path(__file__).parent / "data" / "distortions.json"

EXPECTED = {
    "faithful": (Verdict.SUPPORTS, None),
    "number": (Verdict.PARTLY, "number_changed"),
    "hedge": (Verdict.PARTLY, "hedge_dropped"),
    "scope": (Verdict.PARTLY, "scope_widened"),
    "causal": (Verdict.PARTLY, "causal_upgrade"),
    "contradicts": (Verdict.CONTRADICTS, None),
    "unrelated": (Verdict.NOT_MENTIONED, None),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(path: Path = DATA) -> list[dict]:
    return json.loads(path.read_text())


def evaluate(judge, items=None) -> dict:
    items = items or load()
    by_type = defaultdict(lambda: {"n": 0, "verdict_ok": 0, "drift_ok": 0, "extra_flags": 0})
    rows = []
    for it in items:
        for vtype, claim in it["variants"].items():
            exp_v, exp_flag = EXPECTED[vtype]
            j = judge.judge(claim, it["passage"])
            kinds = {d.kind for d in j.drift}
            s = by_type[vtype]
            s["n"] += 1
            s["verdict_ok"] += j.verdict == exp_v
            if exp_flag:
                s["drift_ok"] += exp_flag in kinds
            if vtype == "faithful" and kinds:
                s["extra_flags"] += 1
            rows.append({"item": it["id"], "variant": vtype, "expected": exp_v.value,
                         "got": j.verdict.value, "flags": sorted(kinds)})
    return {"by_type": dict(by_type), "rows": rows}


def run(judge) -> str:
    res = evaluate(judge)
    out = [f"Judge: {judge.name}", "",
           f"{'variant':<12}{'n':>4}  {'verdict accuracy (95% CI)':<30}{'drift caught':<14}"]
    total_n = total_ok = 0
    for vtype in EXPECTED:
        s = res["by_type"].get(vtype)
        if not s:
            continue
        lo, hi = wilson(s["verdict_ok"], s["n"])
        acc = f"{s['verdict_ok']}/{s['n']}  ({lo:.0%}–{hi:.0%})"
        drift = f"{s['drift_ok']}/{s['n']}" if EXPECTED[vtype][1] else "—"
        out.append(f"{vtype:<12}{s['n']:>4}  {acc:<30}{drift:<14}")
        total_n += s["n"]
        total_ok += s["verdict_ok"]
    lo, hi = wilson(total_ok, total_n)
    out += ["", f"overall verdict accuracy: {total_ok}/{total_n} ({total_ok/total_n:.0%}, 95% CI {lo:.0%}–{hi:.0%})"]
    false_flags = res["by_type"].get("faithful", {}).get("extra_flags", 0)
    out.append(f"faithful claims wrongly flagged as drifted: {false_flags}")
    misses = [r for r in res["rows"] if r["got"] != r["expected"]]
    if misses:
        out += ["", "Misses:"] + [
            f"  {r['item']}/{r['variant']}: expected {r['expected']}, got {r['got']} {r['flags']}" for r in misses
        ]
    return "\n".join(out)
