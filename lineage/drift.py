"""Mechanical drift checks between a claim and the passage it came from.

These run in code, not a model, so they are cheap and their results are
exact for what they cover. They catch the most common ways a claim changes
as it is passed along: the number changes, a hedge disappears, the group it
applies to widens, or a correlation becomes a cause.
"""

from __future__ import annotations

import re

from .schema import Basis, DriftFlag

_NUM = r"\d+(?:\.\d+)?"
_RANGE_RE = re.compile(rf"({_NUM})\s*%?\s*(?:–|—|-|to)\s*({_NUM})\s*%?")
_BETWEEN_RE = re.compile(rf"\bbetween\s+({_NUM})\s*%?\s+and\s+({_NUM})", re.I)
_UPTO_RE = re.compile(rf"\bup to\s+({_NUM})", re.I)
_ANYNUM_RE = re.compile(rf"(?<![A-Za-z0-9.]){_NUM}")  # not the 2 in CO2e or the 100 in A100

HEDGES = [
    "may", "might", "could", "up to", "some", "suggests", "suggest", "possibly",
    "likely", "associated", "linked", "appears", "preliminary", "in some",
]
ASSOCIATIVE = ["associated", "linked", "correlated", "observed", "association", "related to"]
CAUSAL = [
    "cuts", "cut", "causes", "cause", "prevents", "prevent", "reduces", "reduce",
    "protects", "protect", "boosts", "boost", "lowers", "lower risk", "stops", "increases",
]
SCOPE_QUALIFIERS = [
    r"\bmen\b", r"\bwomen\b", r"\bover \d+", r"\bunder \d+", r"\baged\b", r"\bin some\b",
    r"\bmice\b", r"\brats\b", r"\bpatients\b", r"\bchildren\b", r"\bsmokers\b",
    r"\bsubgroup\b", r"\bparticipants in\b", r"\bin (?:one|a single) (?:country|city|hospital)\b",
]


def _has_word(text: str, words: list[str]) -> list[str]:
    low = text.lower()
    return [w for w in words if re.search(rf"\b{re.escape(w)}\b", low)]


def _numbers(text: str) -> tuple[set[float], set[float]]:
    """Return (point estimates, range bounds) found in text."""
    bounds: set[float] = set()
    spans = []
    for m in [*_RANGE_RE.finditer(text), *_BETWEEN_RE.finditer(text)]:
        bounds.update({float(m.group(1)), float(m.group(2))})
        spans.append(m.span())
    for m in _UPTO_RE.finditer(text):
        bounds.add(float(m.group(1)))
        spans.append(m.span())
    points = set()
    for m in _ANYNUM_RE.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        before = text[max(0, m.start() - 12) : m.start()].lower()
        after = text[m.end() : m.end() + 14].lower()
        if re.search(r"(over|under|aged|age|ages)\s*$", before):
            continue  # describes who was studied, not the result
        if re.match(r"\s*%?\s*(ci|confidence)", after):
            continue  # a confidence level, not a result
        if re.match(r"\s*(years?|months?|weeks?|days?|hours?|minutes?)\b", after):
            continue  # a duration
        if re.match(r"[,\d]*\s*(men|women|people|adults|participants|patients|households|children)\b", text[m.end():m.end()+20].lower()):
            continue  # a sample size
        if re.match(r",\d{3}\b", text[m.end():]) or re.search(r"\d,$", text[max(0, m.start() - 2):m.start()]):
            continue  # part of a count written with thousands separators ("80,243")
        val = float(m.group())
        if 1900 <= val <= 2100 and "." not in m.group():
            continue  # a year, not a quantity
        points.add(val)
    return points, bounds


def _ranges(text: str) -> list[tuple[float, float]]:
    """Two-sided ranges ("4–10%", "between 130 and 1500"), not one-sided "up to"."""
    return [(float(m.group(1)), float(m.group(2)))
            for m in [*_RANGE_RE.finditer(text), *_BETWEEN_RE.finditer(text)]]


def number_drift(claim: str, passage: str) -> list[DriftFlag]:
    c_points, c_bounds = _numbers(claim)
    p_points, p_bounds = _numbers(passage)
    p_ranges = _ranges(passage)
    flags = []
    for n in sorted(c_points | c_bounds):
        if n in p_points:
            continue
        if n in p_bounds and p_points:
            est = ", ".join(_fmt(x) for x in sorted(p_points))
            flags.append(DriftFlag(
                "number_changed",
                f"{_fmt(n)} is the edge of the source's range; its estimate is {est}",
            ))
        elif n in p_bounds:
            # A single number that is one end of a two-sided range in the source:
            # the claim reports the extreme as if it were the finding.
            ends = [r for r in p_ranges if n in r]
            if n in c_points and ends:
                lo, hi = ends[0]
                flags.append(DriftFlag(
                    "number_changed",
                    f"{_fmt(n)} is one end of the source's range {_fmt(lo)}–{_fmt(hi)}; the claim gives only that end",
                ))
            continue
        elif p_points or p_bounds:
            flags.append(DriftFlag("number_changed", f"{_fmt(n)} does not appear in the source"))
    return flags


def hedge_drift(claim: str, passage: str) -> list[DriftFlag]:
    p = _has_word(passage, HEDGES)
    if p and not _has_word(claim, HEDGES):
        return [DriftFlag("hedge_dropped", f"source hedges with \"{p[0]}\"; the claim does not")]
    return []


def causal_drift(claim: str, passage: str) -> list[DriftFlag]:
    assoc = _has_word(passage, ASSOCIATIVE)
    c_causal = _has_word(claim, CAUSAL)
    if assoc and c_causal and not _has_word(passage, CAUSAL):
        return [DriftFlag(
            "causal_upgrade",
            f"source reports an association (\"{assoc[0]}\"); the claim says \"{c_causal[0]}\"",
        )]
    return []


def scope_drift(claim: str, passage: str) -> list[DriftFlag]:
    low_p, low_c = passage.lower(), claim.lower()
    found = [q for q in SCOPE_QUALIFIERS if re.search(q, low_p)]
    if found and not any(re.search(q, low_c) for q in SCOPE_QUALIFIERS):
        m = re.search(found[0], low_p)
        return [DriftFlag("scope_widened", f"source is limited to \"{m.group().strip()}\"; the claim is not")]
    return []


def check_drift(claim: str, passage: str) -> list[DriftFlag]:
    flags = []
    for fn in (number_drift, hedge_drift, causal_drift, scope_drift):
        flags.extend(fn(claim, passage))
    for f in flags:
        f.basis = Basis.MECHANICAL
    return flags


def _fmt(x: float) -> str:
    return str(int(x)) if x == int(x) else str(x)
