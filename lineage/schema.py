"""Data model for claim family trees.

A tree is a chain (or branching set) of nodes. Each node is a claim as it
appears in one source. Each link joins a node to the node it got its claim
from, and carries a verdict on how faithfully the claim was carried over.

Every judgement records how it is known (``basis``): quoted from the source,
inferred by a model, or checked by a person. Readers can then tell which
links rest on real quotes and which on model guesses.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional


class Verdict(str, Enum):
    SUPPORTS = "supports"
    PARTLY = "partly_supports"
    CONTRADICTS = "contradicts"
    NOT_MENTIONED = "not_mentioned"
    NO_ACCESS = "no_access"


class Basis(str, Enum):
    """How a judgement is known."""

    SOURCE_QUOTE = "source_quote"  # backed by a passage found in the source
    MECHANICAL = "mechanical"  # computed by code (numbers, hedges, dates)
    MODEL = "model"  # inferred by a classifier or LLM
    HUMAN = "human"  # confirmed by a reviewer


class ClaimKind(str, Enum):
    STATISTIC = "statistic"
    FINDING = "finding"
    RULE = "rule"
    PREDICTION = "prediction"
    OPINION = "opinion"
    OTHER = "other"


@dataclass
class Source:
    id: str
    title: str
    kind: str = "web"  # article, report, study, post, ...
    date: Optional[str] = None  # ISO date, as precise as known
    url: Optional[str] = None
    is_original_data: bool = False
    text_scope: str = "full"  # full, abstract, ocr or none: how much of the source was read, and how
    retracted: bool = False
    uncertain_text: list[str] = field(default_factory=list)  # words OCR read with low confidence


@dataclass
class Claim:
    text: str
    source_id: str
    kind: ClaimKind = ClaimKind.OTHER
    citations: list[str] = field(default_factory=list)  # source ids it cites
    has_number: bool = False
    extracted_by: str = "rules"  # "rules", or "model:<id>" when a model split the sentence
    from_sentence: Optional[str] = None  # the original sentence, when this claim was split from it


@dataclass
class DriftFlag:
    kind: str  # number_changed, hedge_dropped, scope_widened, causal_upgrade
    detail: str
    basis: Basis = Basis.MECHANICAL


@dataclass
class Link:
    """Judgement on how a child claim was carried over from its parent."""

    child: int  # index of the citing node
    parent: int  # index of the cited node
    verdict: Verdict
    confidence: float
    passage: Optional[str] = None  # supporting passage found in the parent
    drift: list[DriftFlag] = field(default_factory=list)
    basis: Basis = Basis.MODEL
    judge: str = ""  # which judge produced the verdict
    escalated: bool = False


@dataclass
class Node:
    claim: Claim
    source: Source
    depth: int


@dataclass
class Tree:
    root_claim: str
    nodes: list[Node] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # dead ends, cycles, ...

    @property
    def status(self) -> str:
        """One-word summary used for highlighting in an interface."""
        if not self.links:
            return "no_source"
        if all(l.verdict == Verdict.NO_ACCESS for l in self.links):
            return "no_access"
        if any(l.verdict in (Verdict.CONTRADICTS, Verdict.NOT_MENTIONED) for l in self.links):
            return "not_supported"
        if any(l.drift or l.verdict == Verdict.PARTLY for l in self.links):
            return "drifted"
        return "holds_up"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status
        return d

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), default=_enum_value, ensure_ascii=False, **kw)


def _enum_value(o):
    if isinstance(o, Enum):
        return o.value
    raise TypeError(f"not serialisable: {type(o)}")
