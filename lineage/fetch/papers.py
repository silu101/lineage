"""Research papers via OpenAlex, Semantic Scholar, arXiv and Crossref.

``resolve`` returns a ``Paper`` with metadata, the abstract and where open
full text may be found (an open-access PDF, a landing page, arXiv's HTML).
Fetching that full text is the corpus's job. ``resolve_reference`` matches a
reference-list entry with no link to a DOI.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import quote

from .http import FetchError, HttpClient

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>#?&]+)", re.I)
ARXIV_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)", re.I
)
OPENALEX = "https://api.openalex.org/works/"
S2 = "https://api.semanticscholar.org/graph/v1/paper/"
S2_FIELDS = "title,abstract,publicationDate,year,openAccessPdf,externalIds,publicationTypes,url"
ARXIV_API = "https://export.arxiv.org/api/query?id_list="
ATOM = {"a": "http://www.w3.org/2005/Atom"}



@dataclass
class Paper:
    title: str = ""
    date: Optional[str] = None
    abstract: str = ""
    doi: Optional[str] = None
    arxiv: Optional[str] = None
    url: Optional[str] = None
    pdf_url: Optional[str] = None
    kind: str = "paper"
    is_retracted: bool = False
    found_via: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.abstract

    @property
    def text_scope(self) -> str:
        return "abstract" if self.abstract else "none"


def find_doi(s: str) -> Optional[str]:
    m = DOI_RE.search(s)
    if not m:
        return None
    doi = m.group(1).rstrip(".,;)]")
    doi = re.sub(r"(\.pdf|/full|/abstract|/pdf)$", "", doi, flags=re.I)
    return doi.lower()


def find_arxiv(s: str) -> Optional[str]:
    m = ARXIV_RE.search(s)
    return m.group(1).removesuffix(".pdf") if m else None


def _contact() -> dict[str, str]:
    """OpenAlex gives faster service to clients that name a contact; optional."""
    email = os.environ.get("LINEAGE_CONTACT_EMAIL", "").strip()
    return {"mailto": email} if email else {}


def openalex(client: HttpClient, doi: str) -> Optional[Paper]:
    url = OPENALEX + "doi:" + quote(doi, safe="/")
    if c := _contact():
        url += "?mailto=" + quote(c["mailto"])
    try:
        d = json.loads(client.get(url, api=True).text())
    except (FetchError, json.JSONDecodeError):
        return None
    loc = d.get("best_oa_location") or {}
    kind = d.get("type") or "paper"
    return Paper(
        title=d.get("display_name") or d.get("title") or "",
        date=d.get("publication_date"),
        abstract=rebuild_abstract(d.get("abstract_inverted_index")),
        doi=doi,
        url=(d.get("primary_location") or {}).get("landing_page_url") or f"https://doi.org/{doi}",
        pdf_url=loc.get("pdf_url") or (d.get("open_access") or {}).get("oa_url"),
        kind=kind,
        is_retracted=bool(d.get("is_retracted")),
        found_via=["openalex"],
    )


def rebuild_abstract(inv: Optional[dict[str, list[int]]]) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not inv:
        return ""
    pos = {p: w for w, ps in inv.items() for p in ps}
    text = " ".join(pos[i] for i in sorted(pos))
    return re.sub(r"^(abstract|summary)\b[:.]?\s*", "", text, flags=re.I)


def semantic_scholar(client: HttpClient, doi: Optional[str] = None, arxiv: Optional[str] = None) -> Optional[Paper]:
    pid = f"DOI:{doi}" if doi else f"ARXIV:{arxiv}" if arxiv else None
    if not pid:
        return None
    headers = {}
    if key := os.environ.get("S2_API_KEY"):
        headers["x-api-key"] = key
    try:
        d = json.loads(client.get(f"{S2}{quote(pid, safe=':/')}?fields={S2_FIELDS}", headers, api=True).text())
    except (FetchError, json.JSONDecodeError):
        return None
    ext = d.get("externalIds") or {}
    types = [t.lower() for t in d.get("publicationTypes") or []]
    return Paper(
        title=d.get("title") or "",
        date=d.get("publicationDate") or (str(d["year"]) if d.get("year") else None),
        abstract=d.get("abstract") or "",
        doi=(ext.get("DOI") or doi or "").lower() or None,
        arxiv=ext.get("ArXiv") or arxiv,
        url=d.get("url"),
        pdf_url=(d.get("openAccessPdf") or {}).get("url") or None,
        kind="review" if "review" in types else "paper",
        found_via=["semantic_scholar"],
    )


def arxiv(client: HttpClient, arxiv_id: str) -> Optional[Paper]:
    try:
        root = ET.fromstring(client.get(ARXIV_API + quote(arxiv_id, safe="/."), api=True).body)
    except (FetchError, ET.ParseError):
        return None
    e = root.find("a:entry", ATOM)
    if e is None or e.find("a:title", ATOM) is None:
        return None

    def txt(tag):
        el = e.find(tag, ATOM)
        return re.sub(r"\s+", " ", el.text or "").strip() if el is not None else ""

    doi_el = e.find("{http://arxiv.org/schemas/atom}doi")
    return Paper(
        title=txt("a:title"),
        date=txt("a:published")[:10] or None,
        abstract=txt("a:summary"),
        doi=(doi_el.text.strip().lower() if doi_el is not None and doi_el.text else None),
        arxiv=arxiv_id,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        kind="preprint",
        found_via=["arxiv"],
    )


def pdf_text(body: bytes) -> Optional[str]:
    """Raw text of a PDF with its line breaks (needed to split the reference
    list into entries), or None if pypdf is not installed or the PDF is unreadable."""
    try:
        from pypdf import PdfReader  # optional extra
    except ImportError:
        return None
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # font warnings are noise here
    try:
        reader = PdfReader(io.BytesIO(body))
        pages = [p.extract_text() or "" for p in reader.pages]
    except Exception:  # pypdf raises many kinds of errors on broken files
        return None
    text = "\n\n".join(pages)
    return text.strip() or None


def fetch_pdf(client: HttpClient, url: str) -> Optional[str]:
    try:
        r = client.get(url)
    except FetchError:
        return None
    return pdf_text(r.body) if r.body[:5] == b"%PDF-" else None


def resolve(client: HttpClient, doi: Optional[str] = None, arxiv_id: Optional[str] = None) -> Optional[Paper]:
    """Look a paper up by DOI or arXiv id, merging what each service knows."""
    paper = None
    if arxiv_id:
        paper = arxiv(client, arxiv_id)
        doi = doi or (paper.doi if paper else None)
    if doi:
        oa = openalex(client, doi)
        paper = _merge(paper, oa)
    if paper is None or not paper.abstract:
        paper = _merge(paper, semantic_scholar(client, doi=doi, arxiv=arxiv_id))
    return paper


CROSSREF = "https://api.crossref.org/works?rows=1&select=DOI,title,issued&query.bibliographic="


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def resolve_reference(client: HttpClient, text: str) -> Optional[str]:
    """A DOI URL for a reference entry with no link, via Crossref, or None.

    Crossref always returns its best guess, so the guess is accepted only if
    nearly all words of its title appear in the entry and the years agree.
    Raises FetchError on network failure (so the caller does not cache it).
    """
    url = CROSSREF + quote(text[:400])
    if c := _contact():
        url += "&mailto=" + quote(c["mailto"])
    try:
        items = json.loads(client.get(url, api=True).text())["message"]["items"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not items:
        return None
    item = items[0]
    title = _tokens(" ".join(item.get("title") or []))
    if len(title) < 3:
        return None
    entry = set(_tokens(text))
    if sum(t in entry for t in title) / len(title) < 0.85:
        return None
    years = re.findall(r"\b(?:19|20)\d\d\b", text)
    issued = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
    if years and issued and all(abs(int(y) - issued) > 1 for y in years):
        return None
    return f"https://doi.org/{item['DOI'].lower()}" if item.get("DOI") else None


def _merge(a: Optional[Paper], b: Optional[Paper]) -> Optional[Paper]:
    if a is None or b is None:
        return a or b
    for f in ("title", "date", "abstract", "doi", "arxiv", "url", "pdf_url"):
        if not getattr(a, f) and getattr(b, f):
            setattr(a, f, getattr(b, f))
    if b.kind == "review" or a.kind == "paper":
        a.kind = b.kind  # keep the more specific type
    a.is_retracted = a.is_retracted or b.is_retracted
    a.found_via += b.found_via
    return a
