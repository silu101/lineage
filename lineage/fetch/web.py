"""Readable text and inline links from an HTML page.

The standard-library extractor keeps paragraph-like blocks from the page's
main content (``<article>`` or ``<main>`` when present), drops navigation,
footers, share bars and scripts, and writes ``[@L<n>]`` right after each
link's anchor text. ``links[n]`` is that link's absolute URL. The corpus
later swaps ``L<n>`` for a stable source id, so the rule-based parser sees
ordinary citation markers.

If ``trafilatura`` is installed it is used for the body text instead (it is
better at boilerplate removal); metadata still comes from this module.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Optional
from urllib.parse import unquote, urljoin, urlsplit

from .papers import find_arxiv, find_doi

SKIP_TAGS = {
    "script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form",
    "button", "iframe", "template", "select", "dialog",
}
SKIP_CLASS_WORDS = {
    "nav", "navbar", "menu", "footer", "share", "sharing", "social", "related", "comments",
    "comment", "newsletter", "sidebar", "cookie", "cookies", "breadcrumb", "breadcrumbs",
    "advert", "ads", "promo", "subscribe", "paywall", "byline", "author-bio",
    "noprint",  # Wikipedia maintenance tags such as [citation needed]
    "ltx_note",  # arXiv HTML footnotes, which LaTeXML places inline mid-sentence
    # reference lists: parsed separately as citation targets, never as claims
    "references", "reflist", "footnotes", "endnotes", "bibliography", "ref-list", "ltx_bibliography",
}
# Inside a reference entry, text that is not part of the reference itself.
CAPTURE_IGNORE_WORDS = {"backlink", "linkback", "mw-cite-backlink"}
FOOTNOTE_LABEL = re.compile(r"^\s*[\[(]?\s*(?:\d{1,4}|[a-z]|[ivxlc]+|note\s*\d+)\s*[\])]?\s*$", re.I)
SHARE_LINK = re.compile(
    r"(twitter\.com|x\.com|bsky\.app|threads\.net)/(intent|share)|facebook\.com/sharer|"
    r"linkedin\.com/(share|sharing|shareArticle)|reddit\.com/submit|pinterest\.[a-z.]+/pin/create|"
    r"wa\.me/|t\.me/share|news\.ycombinator\.com/submitlink|addtoany\.com|sharethis\.com|/share\?|/sharer",
    re.I,
)
BLOCK_TAGS = {
    "p", "div", "section", "li", "ul", "ol", "dl", "dd", "dt", "blockquote", "table", "tr",
    "figcaption", "caption", "pre", "article", "main", "br", "h1", "h2", "h3", "h4", "h5", "h6",
}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
MIN_WORDS = 4


@dataclass
class Page:
    url: str
    title: str = ""
    date: Optional[str] = None
    text: str = ""  # paragraphs separated by blank lines, links marked [@L<n>]
    links: list[str] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)  # lower-cased meta names -> content
    extractor: str = "stdlib"
    ref_citations: int = 0  # citations that came from footnotes / a reference list

    @property
    def word_count(self) -> int:
        return len(re.sub(r"\[@L\d+\]", "", self.text).split())


_MARK_AFTER_STOP = re.compile(r"([.!?])((?:\s*\[@L\d+\])+)")
CELL = "\x1f"  # separates table cells inside a row until the row is written out
# Fragment targets that are reference entries: Wikipedia cite_note-…, arXiv bib.bib12,
# footnotes fn3 / ftn3, PubMed Central B12 / CR12 / ref12.
REF_TARGET_ID = re.compile(r"(cite|bib|ref|note|fn|ftn|foot|endnote)|^(B|R|CR|C)\d+$", re.I)
NOT_REF_TEXT = re.compile(r"^\s*(table|figure|fig\.|appendix|section|algorithm|equation|eq\.)\b", re.I)


def _fix_marks(text: str) -> str:
    """Move a marker that follows a full stop back inside its sentence.

    A link whose anchor text ends with the full stop would otherwise leave
    its marker at the start of the next sentence and cite the wrong claim.
    """
    return _MARK_AFTER_STOP.sub(r"\2\1", text)


_STATE_PREFIX = ("has-", "is-", "with-", "no-", "js-", "has_", "is_")


def _class_words(attrs: dict[str, str]) -> set[str]:
    """Words in class and id names, ignoring state classes such as ``has-menu``."""
    names = [n for n in f"{attrs.get('class', '')} {attrs.get('id', '')}".lower().split()
             if not n.startswith(_STATE_PREFIX)]
    words = set(names)
    for n in names:
        parts = re.split(r"[_\-]+", n)
        if len(parts) <= 3:  # "site-nav", "share-bar"; not "vector-feature-main-menu-pinned-disabled"
            words |= set(parts)
    return words


class _Extractor(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.stack: list[tuple[str, bool]] = []  # (tag, starts a skipped region)
        self.skip = 0
        self.main_depth = 0
        self.buf: list[str] = []
        self.buf_main = False
        self.buf_heading = False
        self.blocks: list[tuple[str, bool, bool]] = []  # (text, in main content, is heading)
        self.links: list[str] = []
        self.link_index: dict[str, int] = {}
        self.open_link: Optional[int] = None
        self.meta: dict[str, str] = {}
        self.title = ""
        self.h1 = ""
        self.in_title = False
        self.time_dt: Optional[str] = None
        self.ldjson: list[str] = []
        self.in_ldjson = False
        self.has_main = False
        # fragment links (#cite_note-3, #bib.bib12) and the elements they point to
        self.frags: list[str] = []
        self.frag_index: dict[str, int] = {}
        self.open_frag: Optional[tuple[int, int]] = None  # (frag number, buffer length at start)
        self.frag_uses: list[tuple[int, str]] = []  # each in-text use: (frag number, anchor text)
        self.tables: list[Optional[list[str]]] = []  # header cells of each open table
        self.table_has_data: list[bool] = []
        self.row_has_th = False
        self.captures: list[dict] = []  # open elements whose id is a fragment target
        self.ignore_depths: list[int] = []  # stack depths of regions captures ignore
        self.targets: dict[str, tuple[str, list[str]]] = {}  # id -> (text, absolute links)

    # --- structure -------------------------------------------------------
    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "base" and a.get("href"):
            self.base = urljoin(self.base, a["href"])
        if tag == "meta":
            name = (a.get("name") or a.get("property") or a.get("itemprop") or "").lower()
            if name and "content" in a and name not in self.meta:
                self.meta[name] = a["content"].strip()
            return
        if tag == "title":
            self.in_title = True
        if tag == "script" and a.get("type", "").lower() == "application/ld+json":
            self.in_ldjson = True
        if tag == "time" and a.get("datetime") and not self.time_dt:
            self.time_dt = a["datetime"]
        if tag in VOID_TAGS:
            if tag == "br":
                self.buf.append(" ")
            return
        words = _class_words(a)
        skips = tag not in ("html", "body", "main", "article") and (
            tag in SKIP_TAGS or a.get("role") in ("navigation", "banner", "contentinfo")
            or bool(words & SKIP_CLASS_WORDS) or a.get("aria-hidden") == "true" or "hidden" in a)
        if tag in BLOCK_TAGS:
            self._flush()
        self.stack.append((tag, skips))
        if skips:
            self.skip += 1
        if tag == "table":
            self.tables.append(None)
            self.table_has_data.append(False)
        if tag in ("td", "th") and self.tables:
            self.buf.append(CELL)
            self.row_has_th = self.row_has_th or tag == "th"
        if a.get("id") in self.frag_index and a["id"] not in self.targets:
            self.captures.append({"id": a["id"], "depth": len(self.stack), "parts": [], "links": []})
        if self.captures and (tag in ("style", "script") or words & CAPTURE_IGNORE_WORDS):
            self.ignore_depths.append(len(self.stack))
        if tag == "a" and self.captures and not self.ignore_depths:
            url = self._abs_url(a.get("href", "").strip())
            if url:
                for c in self.captures:
                    c["links"].append(url)
        if tag in ("article", "main") and not self.skip:
            self.main_depth += 1
            self.has_main = True
        if tag in HEADINGS:
            self.buf_heading = True
        if tag == "a" and not self.skip:
            href = a.get("href", "").strip()
            if len(href) > 1 and href.startswith("#"):
                fid = unquote(href[1:])
                if fid not in self.frag_index:
                    self.frag_index[fid] = len(self.frags)
                    self.frags.append(fid)
                self.open_frag = (self.frag_index[fid], len(self.buf))
                return
            url = self._link_url(href)
            if url:
                if url not in self.link_index:
                    self.link_index[url] = len(self.links)
                    self.links.append(url)
                self.open_link = self.link_index[url]

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag == "script":
            self.in_ldjson = False
        if tag in VOID_TAGS:
            return
        if not any(t == tag for t, _ in self.stack):
            return  # stray end tag
        if tag == "a" and self.open_link is not None and not self.skip:
            self.buf.append(f" [@L{self.open_link}]")
            self.open_link = None
        if tag == "a" and self.open_frag is not None and not self.skip:
            # Decided after parsing, once we know whether the target is a reference.
            k, start = self.open_frag
            anchor = "".join(self.buf[start:])
            del self.buf[start:]
            self.buf.append(f"[@F{len(self.frag_uses)}]")
            self.frag_uses.append((k, anchor))
            self.open_frag = None
        while self.stack:
            t, skips = self.stack.pop()
            if skips:
                self.skip -= 1
            if t in ("article", "main") and self.main_depth and not self.skip:
                self.main_depth -= 1
            while self.ignore_depths and self.ignore_depths[-1] > len(self.stack):
                self.ignore_depths.pop()
            if t == "table" and self.tables:
                self.tables.pop()
                self.table_has_data.pop()
            while self.captures and self.captures[-1]["depth"] > len(self.stack):
                c = self.captures.pop()
                self.targets.setdefault(c["id"], (_clean_ref("".join(c["parts"])), c["links"]))
            if t == tag:
                break
        if tag in BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.in_ldjson:
            self.ldjson.append(data)
            return
        if self.captures and not self.ignore_depths:
            for c in self.captures:
                c["parts"].append(data)
        if self.skip:
            return
        if not self.buf:
            self.buf_main = self.main_depth > 0
        self.buf.append(data)

    def _flush(self):
        raw = "".join(self.buf)
        heading = self.buf_heading
        if CELL in raw:
            raw, heading = self._table_row(raw)
            self.buf_heading = heading
        text = re.sub(r"\s+", " ", raw).strip()
        text = _fix_marks(re.sub(r"\s+([.,;:!?)])", r"\1", text))
        if text:
            if self.buf_heading and not self.h1:
                self.h1 = re.sub(r"\s*\[@L\d+\]", "", text)
            self.blocks.append((text, self.buf_main or self.main_depth > 0, self.buf_heading))
        self.buf, self.buf_heading, self.open_link, self.open_frag = [], False, None, None
        self.row_has_th = False

    def _table_row(self, raw: str) -> tuple[str, bool]:
        """A table row as a sentence that names its columns, so a number in a
        table can be matched to a claim: "Dataset: Arena; Avg. tokens: 269.0."
        Returns (text, is_header)."""
        cells = [re.sub(r"\s+", " ", c).strip() for c in raw.split(CELL)[1:]]
        if not self.tables:
            return " ".join(cells), False
        if self.tables[-1] is None:  # first row of the table is its header
            self.tables[-1] = cells
            return " ".join(cells), True
        header = self.tables[-1]
        if not self.table_has_data[-1] and not any(re.search(r"\d", c) for c in cells):
            # a second header row ("per Response" under "Avg. # Tokens"): join it to
            # the first, aligned from the right when it has fewer cells
            off = len(header) - len(cells)
            if off >= 0:
                self.tables[-1] = header[:off] + [f"{h} {c}".strip() for h, c in zip(header[off:], cells)]
            return " ".join(cells), True
        self.table_has_data[-1] = True
        header = self.tables[-1]
        if len(header) == len(cells):
            parts = [f"{h}: {v}" if h and v else v for h, v in zip(header, cells) if v]
        else:
            parts = [c for c in cells if c]
        return "; ".join(parts) + ".", False
    def _abs_url(self, href: str) -> Optional[str]:
        if not href or href.startswith(("#", "mailto:", "javascript:", "tel:", "data:")):
            return None
        url = urljoin(self.base, href)
        return url.split("#")[0] if urlsplit(url).scheme in ("http", "https") else None

    def _link_url(self, href: str) -> Optional[str]:
        """An inline link worth treating as a citation, or None."""
        url = self._abs_url(href)
        if url is None or SHARE_LINK.search(url):
            return None
        p, page = urlsplit(url), urlsplit(self.base)
        if (p.netloc, p.path) == (page.netloc, page.path):
            return None  # link to the same page
        if p.netloc == page.netloc and p.path.startswith(("/wiki/", "/w/index.php")):
            return None  # a wiki's links to its own articles explain terms; they are not sources
        return url

    def close(self):
        super().close()
        self._flush()


def _date_from(meta: dict[str, str], time_dt: Optional[str], ldjson: list[str]) -> Optional[str]:
    candidates = [
        meta.get(k) for k in (
            "citation_publication_date", "citation_date", "article:published_time", "datepublished",
            "dc.date", "dcterms.date", "date", "pubdate", "publishdate",
        )
    ]
    for raw in ldjson:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        candidates += _find_key(data, "datePublished")
    candidates.append(time_dt)
    for c in candidates:
        if c and (d := _iso_date(c)):
            return d
    return None


def _find_key(data, key) -> list[str]:
    out = []
    if isinstance(data, dict):
        for k, v in data.items():
            if k == key and isinstance(v, str):
                out.append(v)
            else:
                out += _find_key(v, key)
    elif isinstance(data, list):
        for v in data:
            out += _find_key(v, key)
    return out


def _iso_date(s: str) -> Optional[str]:
    m = re.match(r"\s*(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?", s)
    if not m:
        m2 = re.match(r"\s*(\d{4})\s*$", s)
        return m2.group(1) if m2 else None
    y, mo, d = m.groups()
    return f"{y}-{int(mo):02d}" + (f"-{int(d):02d}" if d else "")


def extract_page(html: str, url: str, use_trafilatura: bool = True) -> Page:
    ex = _Extractor(url)
    ex.feed(html)
    ex.close()
    blocks = ex.blocks
    if ex.has_main and any(m for _, m, _ in blocks):
        blocks = [b for b in blocks if b[1]]
    paras = [t for t, _, heading in blocks if not heading and _keep(t)]
    title = (ex.meta.get("citation_title") or ex.meta.get("og:title") or ex.h1 or ex.title).strip()
    page = Page(
        url=url, title=re.sub(r"\s+", " ", title), date=_date_from(ex.meta, ex.time_dt, ex.ldjson),
        text="\n\n".join(paras), links=ex.links, meta=ex.meta,
    )
    _resolve_fragments(page, ex)
    page.text = _fix_marks(page.text)
    if use_trafilatura and not page.ref_citations:
        # trafilatura drops footnote links, so keep our own text when the page has them
        _try_trafilatura(page, html)
    _drop_unused_links(page)
    return page


def _keep(text: str) -> bool:
    words = re.sub(r"\[@[LF]\d+\]", "", text).split()
    return len(words) >= MIN_WORDS


_MD_LINK = re.compile(r"(?<!!)\[([^\]]*)\]\((https?://[^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _unescape_md(text: str) -> str:
    """Remove markdown backslash escapes (``\\~4 Wh`` -> ``~4 Wh``)."""
    return re.sub(r"\\([\\`*_{}\[\]()#+\-.!~|>$%])", r"\1", text)


def _try_trafilatura(page: Page, html: str) -> None:
    try:
        import trafilatura  # optional extra
    except ImportError:
        return
    md = trafilatura.extract(
        html, url=page.url, include_links=True, include_comments=False, include_tables=False,
        include_images=False, output_format="markdown", favor_precision=True,
    )
    if not md:
        return
    links = list(page.links)
    index = {u: i for i, u in enumerate(links)}

    def mark(m: re.Match) -> str:
        url = m.group(2).split("#")[0]
        if url not in index:
            index[url] = len(links)
            links.append(url)
        return f"{m.group(1)} [@L{index[url]}]"

    paras = []
    for block in re.split(r"\n\s*\n", md):
        if re.match(r"\s*#{1,6}\s", block):
            continue  # headings are not claims
        block = _MD_LINK.sub(mark, block)
        block = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", block, flags=re.M)  # list bullets
        block = re.sub(r"(\*\*|__|\*|_|`)(?=\S)(.+?)(?<=\S)\1", r"\2", block)  # emphasis
        block = _fix_marks(_unescape_md(re.sub(r"\s+", " ", block).strip()))
        if _keep(block):
            paras.append(block)
    if paras:
        page.text, page.links, page.extractor = "\n\n".join(paras), links, "trafilatura"


def _drop_unused_links(page: Page) -> None:
    """Keep only links that appear in the kept text, renumbered from 0."""
    used = [int(n) for n in re.findall(r"\[@L(\d+)\]", page.text)]
    order = list(dict.fromkeys(used))
    remap = {old: new for new, old in enumerate(order)}
    page.text = re.sub(r"\[@L(\d+)\]", lambda m: f"[@L{remap[int(m.group(1))]}]", page.text)
    page.links = [page.links[i] for i in order]


# --- footnotes and reference lists -----------------------------------------

_ARXIV_IN_TEXT = re.compile(r"arXiv[:\s]*(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
_URL_IN_TEXT = re.compile(r"https?://[^\s<>\"]+")
_META_HOSTS = ("wikipedia.org", "wikidata.org", "worldcat.org", "wikimedia.org", "id.loc.gov",
               "api.semanticscholar.org", "search.worldcat.org", "ui.adsabs.harvard.edu/abs/")
_ARCHIVE_HOSTS = ("archive.org", "archive.ph", "archive.today", "webcitation.org")


def _clean_ref(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:[\^↑]\s*)+(?:[a-z]{1,2}\s+)*", "", text)  # back-link marks
    return text[:600]


def looks_like_reference(text: str, links: list[str]) -> bool:
    """Is a footnote target a source (not an explanatory note or a figure)?"""
    if find_doi(text) or _ARXIV_IN_TEXT.search(text):
        return True
    if any(not _meta_link(u) for u in links):
        return True
    return bool(re.search(r"\b(19|20)\d\d[a-z]?\b", text)) and len(text.split()) >= 5


def _meta_link(url: str) -> bool:
    low = url.lower()
    return any(h in low for h in _META_HOSTS) or "special:booksources" in low


def best_link(links: list[str], text: str, page_url: str = "") -> Optional[str]:
    """The most useful URL for a reference: DOI, then arXiv, then the original
    page, then an archived copy. None if the entry has no usable link."""
    for u in links:
        if find_doi(u) and "doi.org/" in u:
            return u
    if doi := find_doi(text):
        return f"https://doi.org/{doi}"
    for u in links:
        if find_arxiv(u):
            return u
    if m := _ARXIV_IN_TEXT.search(text):
        return f"https://arxiv.org/abs/{m.group(1)}"
    host = urlsplit(page_url).netloc
    usable = [u for u in links if urlsplit(u).netloc != host and not _meta_link(u)]
    if not usable:
        usable = [u.rstrip(".,;)") for u in _URL_IN_TEXT.findall(text)]
    original = [u for u in usable if not any(a in urlsplit(u).netloc for a in _ARCHIVE_HOSTS)]
    return (original or usable or [None])[0]


def _resolve_fragments(page: Page, ex: "_Extractor") -> None:
    """Turn [@F<k>] markers into citations of reference entries, or drop them."""
    index = {u: i for i, u in enumerate(page.links)}
    count = 0

    def use(m: re.Match) -> str:
        nonlocal count
        k, anchor = ex.frag_uses[int(m.group(1))]
        fid = ex.frags[k]
        text, links = ex.targets.get(fid, ("", []))
        is_note = bool(REF_TARGET_ID.search(fid))
        if not (text and is_note and not NOT_REF_TEXT.match(text) and looks_like_reference(text, links)):
            if is_note and FOOTNOTE_LABEL.match(anchor):
                return ""  # "[a]" pointing to an explanatory note
            return anchor  # a link to a section, figure or table: keep its words
        link = best_link(links, text, page.url) or "ref:" + text
        if link not in index:
            index[link] = len(page.links)
            page.links.append(link)
        count += 1
        kept = "" if FOOTNOTE_LABEL.match(anchor) else anchor  # "[3]" is a pointer, not words
        return f"{kept} [@L{index[link]}]"

    page.text = re.sub(r"\[@F(\d+)\]", use, page.text)
    page.text = re.sub(r"[ \t]{2,}", " ", re.sub(r"\s+([.,;:!?)])", r"\1", page.text))
    page.ref_citations = count
