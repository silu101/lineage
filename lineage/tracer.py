"""Follow a claim back through the sources it cites."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import calllog
from .judges import HeuristicJudge, Judge
from .parser import CITE_RE, extract_claims, split_sentences, strip_citations
from .passages import best_passage, overlap
from .schema import Basis, Claim, Link, Node, Source, Tree, Verdict


@dataclass
class Doc:
    source: Source
    text: str


class Corpus:
    """Documents keyed by source id.

    A local folder holds ``sources.json`` (metadata) and one ``<id>.md`` per
    document. A web fetcher can later fill the same structure on demand.
    """

    def __init__(self, docs: dict[str, Doc]):
        self.docs = docs

    @classmethod
    def from_dir(cls, path: str | Path) -> "Corpus":
        path = Path(path)
        meta = json.loads((path / "sources.json").read_text())
        docs = {}
        for m in meta:
            text = (path / f"{m['id']}.md").read_text()
            docs[m["id"]] = Doc(Source(**m), text)
        return cls(docs)

    def get(self, sid: str) -> Optional[Doc]:
        return self.docs.get(sid)


def find_claim(doc: Doc, query: str, extractor=None) -> Claim:
    """The claim in ``doc`` that best matches ``query``, with its citations.

    The best-matching sentence is found first; with a model extractor only that
    sentence is split, and the best-matching part is returned.
    """
    claims = extract_claims(doc.text, doc.source.id)
    if not claims:
        raise ValueError(f"no claims found in {doc.source.id}")
    claim = _best(query, claims)
    if extractor is not None and getattr(extractor, "name", "rules") != "rules":
        from .extract import raw_sentence_for
        raw = raw_sentence_for(doc.text, claim.text) or claim.text
        parts = extractor.extract(raw, doc.source.id)
        if parts:
            claim = _best(query, parts)
    return claim


def _best(query: str, claims: list[Claim]) -> Claim:
    _, best = best_passage(query, "\n\n".join(c.text for c in claims))
    for c in claims:
        if c.text in best or best in c.text:
            return c
    return claims[0]


def _citations_near(passage: str, raw_text: str) -> list[str]:
    """Citation markers in the raw sentences that make up ``passage``."""
    cites = []
    for sent in split_sentences(raw_text):
        clean = strip_citations(sent)
        if clean and clean in passage:
            cites += CITE_RE.findall(sent)
    return list(dict.fromkeys(cites))


def trace(
    corpus: Corpus,
    doc_id: str,
    query: str,
    judge: Optional[Judge] = None,
    max_depth: int = 4,
    extractor=None,
) -> Tree:
    """Find the claim in ``doc_id`` that matches ``query`` and trace it."""
    start = corpus.get(doc_id)
    if start is None:
        raise KeyError(f"unknown document: {doc_id}")
    claim = find_claim(start, query, extractor)
    tree = trace_claim(corpus, doc_id, claim, judge, max_depth)
    if overlap(query, claim.text) < 0.3:
        tree.notes.insert(0, "the claim above is the closest match to your words; check it is the one you meant")
    return tree


def trace_claim(
    corpus: Corpus,
    doc_id: str,
    claim: Claim,
    judge: Optional[Judge] = None,
    max_depth: int = 4,
) -> Tree:
    """Trace an already-extracted claim of ``doc_id`` back through its citations."""
    judge = judge or HeuristicJudge()
    start = corpus.get(doc_id)
    if start is None:
        raise KeyError(f"unknown document: {doc_id}")
    tree = Tree(root_claim=claim.text)
    if claim.from_sentence:
        tree.notes.append(f'split by {claim.extracted_by} from the sentence: "{claim.from_sentence}"')
    tree.nodes.append(Node(claim, start.source, 0))
    _expand(corpus, tree, 0, judge, (doc_id,), max_depth)
    _ocr_warnings(tree, start.source)
    return tree


def _ocr_warnings(tree: Tree, source) -> None:
    """Numbers OCR read with low confidence must not pass silently as drift."""
    if not source.uncertain_text:
        return
    shaky = {n for w in source.uncertain_text for n in re.findall(r"\d+(?:\.\d+)?", w)}
    in_claim = sorted(n for n in shaky if re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", tree.root_claim))
    if in_claim:
        tree.notes.insert(0, f"OCR read {', '.join(in_claim)} with low confidence; check the image before "
                             f"trusting any number flag")
    for link in tree.links:
        if link.child != 0:
            continue
        for d in link.drift:
            if d.kind == "number_changed" and any(re.match(rf"{re.escape(n)}\b", d.detail) for n in in_claim):
                d.detail += " (this number was read by OCR with low confidence)"



def _label(corpus, sid: str) -> str:
    return corpus.label(sid) if hasattr(corpus, "label") else sid


def _expand(corpus, tree, idx, judge, path, max_depth):
    """Follow the citations of node ``idx``. ``path`` holds the source ids from
    the root down to this node: only a source already on this path is a
    circular citation; two branches citing the same source is not."""
    node = tree.nodes[idx]
    if node.source.retracted:
        tree.notes.append(f"{node.source.title}: this source has been retracted")
    if node.depth >= max_depth:
        tree.notes.append(f"stopped at depth {max_depth}")
        return
    if node.source.is_original_data:
        return
    if not node.claim.citations and node.depth > 0:
        if node.source.text_scope == "abstract":
            tree.notes.append(f"{node.source.title}: only the abstract was available, so its own sources were not followed")
        else:
            tree.notes.append(f"{node.source.title}: cites nothing further for this claim")
    for sid in node.claim.citations:
        if sid in path:
            tree.notes.append(f"circular citation: {node.source.id} -> {sid}")
            continue
        parent = corpus.get(sid)
        if parent is None:
            tree.links.append(Link(idx, -1, Verdict.NO_ACCESS, 1.0, basis=Basis.MECHANICAL, judge="fetch"))
            tree.notes.append(f"could not access source {_label(corpus, sid)}")
            continue
        with calllog.current().context(claim=tree.root_claim):
            j = judge.judge(node.claim.text, parent.text)
        cites = _citations_near(j.passage, parent.text)
        parent_claim = Claim(
            text=j.passage, source_id=sid, citations=cites,
            has_number=any(ch.isdigit() for ch in j.passage),
        )
        tree.nodes.append(Node(parent_claim, parent.source, node.depth + 1))
        pidx = len(tree.nodes) - 1
        tree.links.append(Link(
            child=idx, parent=pidx, verdict=j.verdict, confidence=round(j.confidence, 3),
            passage=j.passage, drift=j.drift, basis=j.basis, judge=j.judge, escalated=j.escalated,
        ))
        if j.verdict != Verdict.NOT_MENTIONED:
            _expand(corpus, tree, pidx, judge, path + (sid,), max_depth)
