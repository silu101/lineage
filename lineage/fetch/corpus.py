"""A corpus that fetches sources on demand.

``WebCorpus`` has the same ``get(source_id)`` interface as the local
``Corpus``. Each URL gets a stable short id (a hash of its normalised URL),
and citations in a fetched page become ``[@id]`` markers, so the tracer
follows them exactly as it follows the local demo's citations.

What a URL becomes:

- a DOI or arXiv link -> the paper's full text when openly available (arXiv
  HTML or the publisher's page, which keep citations structured; else the
  open PDF, whose citations are parsed from plain text), otherwise its abstract;
- a PDF -> its text and citations (needs ``pypdf``);
- a journal landing page (``citation_doi`` meta tag) -> the page's own text
  when it carries the full article, otherwise the paper as above;
- any other page -> readable text, with inline links and footnotes as citations.

A reference-list entry without a link gets an id of its own and is matched
to a source (DOI or arXiv id in its text, else Crossref) only if the tracer
follows it.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional
from urllib.parse import urlsplit

from ..schema import Source
from ..tracer import Doc
from . import citations, papers
from .cache import Cache, url_key
from .http import FetchError, HttpClient
from .web import best_link, extract_page

# A page with at least this many words of body text is taken to hold the
# full article; below it, the paper's other full-text routes or abstract are used.
FULL_ARTICLE_WORDS = 800

# Failures worth remembering between runs; network errors are retried.
_PERMANENT = ("not found", "access denied", "robots.txt", "unsupported", "no readable text", "too large")


class WebCorpus:
    def __init__(
        self,
        client: Optional[HttpClient] = None,
        cache: Optional[Cache] = None,
        full_text: bool = True,
        use_trafilatura: bool = True,
    ):
        self.client = client or HttpClient()
        self.cache = cache or Cache()
        self.full_text = full_text
        self.use_trafilatura = use_trafilatura
        self.docs: dict[str, Doc] = {}
        self.urls: dict[str, str] = {}
        self.refs: dict[str, str] = {}  # id -> reference entry text, for entries with no link
        self.alias: dict[str, str] = {}  # reference id -> id of the source it was matched to
        self.errors: dict[str, str] = {}

    # --- ids -------------------------------------------------------------
    def register(self, url: str) -> str:
        sid = "s" + url_key(url)[:10]
        self.urls.setdefault(sid, url)
        return sid

    def register_ref(self, text: str) -> str:
        sid = "r" + hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:10]
        self.refs.setdefault(sid, text)
        return sid

    def add(self, url: str) -> str:
        """Fetch ``url`` now and return its source id; raises FetchError if it fails."""
        sid = self.register(url)
        if self.get(sid) is None:
            raise FetchError(url, self.errors.get(sid, "unknown error"))
        return sid

    def describe(self, sid: str) -> str:
        if sid in self.urls:
            return self.urls[sid]
        text = self.refs.get(sid, sid)
        return f'reference "{text[:140]}{"…" if len(text) > 140 else ""}"'

    def add_document(self, data: dict) -> str:
        """Add a document read some other way (e.g. OCR of a post); its citations are fetched on demand."""
        sid = "m" + url_key(data["url"] + data.get("text", ""))[:10]
        self.urls.setdefault(sid, data["url"])
        self.docs[sid] = self._to_doc(sid, data)
        return sid

    def label(self, sid: str) -> str:
        return f"{self.describe(sid)} ({self.errors[sid]})" if sid in self.errors else self.describe(sid)

    # --- loading ---------------------------------------------------------
    def get(self, sid: str) -> Optional[Doc]:
        if sid in self.docs:
            return self.docs[sid]
        if sid in self.refs:
            return self._get_ref(sid)
        url = self.urls.get(sid)
        if url is None:
            return None
        data = self._load(url)
        if data.get("error"):
            self.errors[sid] = data["error"]
            return None
        doc = self._to_doc(sid, data)
        self.docs[sid] = doc
        return doc

    def _get_ref(self, sid: str) -> Optional[Doc]:
        if sid not in self.alias:
            text = self.refs[sid]
            key = url_key("ref:" + " ".join(text.split()))
            cached = self.cache.get(key)
            if cached is not None:
                url = cached.get("resolved")
            else:
                url = best_link([], text)
                try:
                    url = url or papers.resolve_reference(self.client, text)
                except FetchError as e:
                    self.errors[sid] = f"could not look the reference up: {e.reason}"
                    return None
                self.cache.put(key, {"ref": text, "resolved": url})
            if not url:
                self.errors[sid] = "no link, DOI or confident Crossref match"
                return None
            self.alias[sid] = self.register(url)
        target = self.alias[sid]
        doc = self.get(target)
        if doc is None:
            self.errors[sid] = self.errors.get(target, "unknown error")
        return doc

    def _load(self, url: str) -> dict:
        key = url_key(url)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        try:
            data = self._fetch(url)
        except FetchError as e:
            data = {"url": url, "error": e.reason}
            if not any(p in e.reason for p in _PERMANENT):
                return data  # transient: do not cache
        self.cache.put(key, data)
        return data

    def _to_doc(self, sid: str, data: dict) -> Doc:
        links = data.get("links", [])

        def cite(m: re.Match) -> str:
            n = int(m.group(1))
            if n >= len(links):
                return ""
            link = links[n]
            return f"[@{self.register_ref(link[4:]) if link.startswith('ref:') else self.register(link)}]"

        src = Source(
            id=sid, title=data.get("title") or data["url"], kind=data.get("kind", "web page"),
            date=data.get("date"), url=data.get("final_url") or data["url"],
            text_scope=data.get("text_scope", "full"), retracted=bool(data.get("retracted")),
            uncertain_text=list(data.get("uncertain", [])),
        )
        return Doc(src, re.sub(r"\[@L(\d+)\]", cite, data["text"]))

    # --- fetching --------------------------------------------------------
    def _fetch(self, url: str) -> dict:
        doi, arxiv_id = papers.find_doi(url), papers.find_arxiv(url)
        if doi or arxiv_id:
            paper = papers.resolve(self.client, doi=doi, arxiv_id=arxiv_id)
            if paper:
                data = self._paper(url, paper)
                if data:
                    return data
        r = self.client.get(url)
        if r.body[:5] == b"%PDF-" or "application/pdf" in r.content_type:
            raw = papers.pdf_text(r.body)
            if not raw:
                raise FetchError(url, "no readable text (PDF; install pypdf to read PDFs)")
            text, links = citations.process(raw)
            return {"url": url, "final_url": r.url, "title": _pdf_title(r.url), "kind": "pdf",
                    "text": text, "links": links, "text_scope": "full", "found_via": ["pdf"]}
        page = extract_page(r.text(), r.url, self.use_trafilatura)
        page_doi = papers.find_doi(page.meta.get("citation_doi", "") or page.meta.get("dc.identifier", ""))
        paper = None
        if page_doi:
            paper = papers.resolve(self.client, doi=page_doi)
            if paper and page.word_count < FULL_ARTICLE_WORDS:
                data = self._paper(url, paper, tried=r.url)
                if data:
                    data["final_url"] = r.url
                    return data
        if not page.text:
            raise FetchError(url, "no readable text found on the page")
        data = _page_data(url, r.url, page)
        if page_doi:
            data["kind"] = "paper (publisher page)"
        if paper:
            data.update(title=paper.title or data["title"], date=paper.date or data["date"],
                        retracted=paper.is_retracted)
        return data

    def _paper(self, url: str, paper: papers.Paper, tried: Optional[str] = None) -> Optional[dict]:
        """Best available text for a paper: structured HTML, then PDF, then abstract."""
        if self.full_text:
            data = self._full_text(url, paper, tried)
            if data is None and not paper.arxiv and paper.doi:
                # Many journal papers also have an arXiv version with readable HTML.
                s2 = papers.semantic_scholar(self.client, doi=paper.doi)
                if s2 and s2.arxiv:
                    paper.arxiv = s2.arxiv
                    paper.found_via.append("semantic_scholar")
                    data = self._full_text(url, paper, tried, pdf=False)
            if data:
                return data
        if paper.abstract:
            data = {"url": url, "final_url": paper.url or url, "text": paper.abstract, "links": [],
                    "text_scope": "abstract", "found_via": paper.found_via}
            data.update(_paper_meta(paper))
            return data
        return None

    def _full_text(self, url: str, paper: papers.Paper, tried: Optional[str],
                   pdf: bool = True) -> Optional[dict]:
        pages = []
        if paper.arxiv:
            aid = paper.arxiv
            pages = [f"https://arxiv.org/html/{aid}", f"https://ar5iv.labs.arxiv.org/html/{aid}"]
        elif paper.url and paper.url != tried:
            pages = [paper.url]
        for page_url in pages:
            try:
                r = self.client.get(page_url)
            except FetchError:
                continue
            if r.body[:5] == b"%PDF-":
                continue
            page = extract_page(r.text(), r.url, self.use_trafilatura)
            if page.word_count >= FULL_ARTICLE_WORDS:
                data = _page_data(url, r.url, page)
                data.update(_paper_meta(paper))
                data["found_via"] = paper.found_via + [f"html:{page.extractor}"]
                return data
        if pdf and paper.pdf_url and (raw := papers.fetch_pdf(self.client, paper.pdf_url)):
            text, links = citations.process(raw)
            data = {"url": url, "final_url": paper.url or url, "text": text, "links": links,
                    "text_scope": "full", "found_via": paper.found_via + ["pdf"]}
            data.update(_paper_meta(paper))
            return data
        return None


def _paper_meta(p: papers.Paper) -> dict:
    return {"title": p.title, "date": p.date, "kind": p.kind, "retracted": p.is_retracted,
            "doi": p.doi, "arxiv": p.arxiv}


def _page_data(url: str, final_url: str, page) -> dict:
    return {
        "url": url, "final_url": final_url, "title": page.title, "date": page.date, "kind": "web page",
        "text": page.text, "links": page.links, "text_scope": "full",
        "found_via": [f"html:{page.extractor}"],
    }


def _pdf_title(url: str) -> str:
    name = urlsplit(url).path.rsplit("/", 1)[-1]
    return name or url
