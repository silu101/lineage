"""Find the passage in a source that a claim most likely came from."""

from __future__ import annotations

import math
import re
from collections import Counter

from .parser import split_sentences, strip_citations

STOP = set(
    "a an the of in on at to for from by with and or but is are was were be been "
    "this that these those it its as than then so such per a day each who which "
    "according new more most".split()
)


# Abbreviations common in tables, mapped to the word a claim would use.
ABBREV = {"avg": "average", "approx": "approximately", "pct": "percent", "yr": "year", "yrs": "years"}


def tokens(text: str) -> list[str]:
    return [ABBREV.get(t, t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def chunks(text: str, size: int = 2) -> list[str]:
    sents = [strip_citations(s) for s in split_sentences(text)]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else []
    return [" ".join(sents[i : i + size]) for i in range(0, len(sents) - size + 1)]


def rank(claim: str, text: str, k: int = 3) -> list[tuple[float, str]]:
    """BM25-style ranking of source chunks against the claim."""
    cands = chunks(text, size=1) + chunks(text, size=2)
    if not cands:
        return []
    docs = [tokens(c) for c in cands]
    n = len(docs)
    df = Counter(t for d in docs for t in set(d))
    avg = sum(len(d) for d in docs) / n or 1
    q = tokens(claim)
    scored = []
    for c, d in zip(cands, docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            weight = 2.0 if t.isdigit() and t != "0" else 1.0  # a shared number is strong evidence
            s += weight * idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / avg))
        scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def best_passage(claim: str, text: str) -> tuple[float, str]:
    r = rank(claim, text, k=1)
    return r[0] if r else (0.0, "")


def overlap(claim: str, passage: str) -> float:
    """Share of the claim's content words that appear in the passage."""
    c = set(tokens(claim))
    if not c:
        return 0.0
    p = set(tokens(passage))
    # allow simple stem matches: "drinking"/"drink", "cups"/"cup"
    hits = sum(1 for t in c if t in p or any(t[:5] == u[:5] for u in p if len(t) > 4))
    return hits / len(c)
