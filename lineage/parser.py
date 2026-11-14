"""Split a document into claims and attach the sources each claim cites.

The local corpus format marks citations inline as ``[@source_id]``. Real web
pages will need a fetcher that turns links and reference lists into the same
markers; the rest of the pipeline does not care where the markers came from.
"""

from __future__ import annotations

import re

from .schema import Claim, ClaimKind

CITE_RE = re.compile(r"\[@([A-Za-z0-9_\-.]+)\]")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*%?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
# A full stop after these does not end a sentence ("Zheng et al. (2023) showed").
_ABBREV = re.compile(
    r"(?:\bet al|\be\.g|\bi\.e|\bcf|\bvs|\bFigs?|\bEqs?|\bSecs?|\bRefs?|\bNo|\bVol|\bpp|\bapprox|\bca"
    r"|\bDr|\bProf|\bMrs?|\bMs|\bSt|\bInc|\bLtd|\bCo|\bU\.S|\bU\.K|\b[A-Z])\.$"
)

_PREDICTION = re.compile(r"\b(will|is expected to|by 20\d\d|forecast)\b", re.I)
_RULE = re.compile(r"\b(must|should|required|recommend(s|ed)?|law|ban(s|ned)?)\b", re.I)
_OPINION = re.compile(r"\b(i think|we believe|in my view|arguably|good news)\b", re.I)
_FINDING = re.compile(r"\b(study|studies|research|found|shows?|trial|data)\b", re.I)


def split_sentences(text: str) -> list[str]:
    """Sentences, never joined across a blank line (paragraphs, list items)."""
    out = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = re.sub(r"\s+", " ", para).strip()
        pieces = [s.strip() for s in _SENT_RE.split(para) if s.strip()]
        merged: list[str] = []
        for piece in pieces:
            if merged and _ABBREV.search(merged[-1]):
                merged[-1] += " " + piece
            else:
                merged.append(piece)
        out += merged
    return out


def strip_citations(text: str) -> str:
    text = re.sub(r"\s+([.,;:)])", r"\1", CITE_RE.sub("", text))
    return re.sub(r"\s{2,}", " ", text).strip()


def classify_kind(text: str) -> ClaimKind:
    if _OPINION.search(text):
        return ClaimKind.OPINION
    if _PREDICTION.search(text):
        return ClaimKind.PREDICTION
    if NUMBER_RE.search(text) and re.search(r"\d", text):
        return ClaimKind.STATISTIC
    if _RULE.search(text):
        return ClaimKind.RULE
    if _FINDING.search(text):
        return ClaimKind.FINDING
    return ClaimKind.OTHER


def extract_claims(text: str, source_id: str) -> list[Claim]:
    """Rule-based extraction: one claim per sentence.

    Good enough for the local corpus and for tests. An LLM extractor that
    splits compound sentences into single claims can replace it later
    without changing anything downstream.
    """
    claims = []
    for sent in split_sentences(text):
        cites = CITE_RE.findall(sent)
        clean = strip_citations(sent)
        if not clean:
            continue
        claims.append(
            Claim(
                text=clean,
                source_id=source_id,
                kind=classify_kind(clean),
                citations=cites,
                has_number=bool(re.search(r"\d", clean)),
            )
        )
    return claims
