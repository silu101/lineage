"""Fetchers, cache and WebCorpus, tested offline against saved responses.

No test touches the network: ``FakeWeb`` serves fixture files by URL and
fails the test if anything else is requested.
"""

import json
from pathlib import Path

import pytest

from lineage.fetch import Cache, FetchError, HttpClient, Response, WebCorpus
from lineage.fetch.cache import normalise_url
from lineage.fetch.papers import find_arxiv, find_doi, rebuild_abstract
from lineage.drift import check_drift
from lineage.fetch.web import _unescape_md, extract_page
from lineage.parser import extract_claims, split_sentences
from lineage.schema import Verdict
from lineage.tracer import Corpus, Doc, Source, trace

FIX = Path(__file__).parent / "fixtures" / "fetch"
ARTICLE = "https://news.example/2026/05/ai-grid"
OPENALEX_FAKE1 = "https://api.openalex.org/works/doi:10.5555/fake.1"
ARXIV_API = "https://export.arxiv.org/api/query?id_list=2101.00001v2"


def html(name):
    return Response("", 200, (FIX / name).read_bytes(), "text/html; charset=utf-8")


def js(name):
    return Response("", 200, (FIX / name).read_bytes(), "application/json")


class FakeWeb:
    def __init__(self, routes):
        self.routes = dict(routes)
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append(url)
        if url.endswith("/robots.txt") and url not in self.routes:
            return Response(url, 404, b"")
        r = self.routes.get(url)
        if r is None:
            raise AssertionError(f"unexpected request: {url}")
        if isinstance(r, Exception):
            raise r
        return Response(url, r.status, r.body, r.content_type, r.headers)


def standard_routes():
    return {
        ARTICLE: html("article.html"),
        OPENALEX_FAKE1: js("openalex_fake1.json"),
        ARXIV_API: Response("", 200, (FIX / "arxiv_2101.00001.xml").read_bytes(), "application/atom+xml"),
        "https://news.example/forecast": Response("", 404, b""),
    }


def make_corpus(tmp_path, routes=None, **kw):
    web = FakeWeb(routes or standard_routes())
    client = HttpClient(fetch=web, min_interval=0, sleep=lambda s: None)
    corpus = WebCorpus(client=client, cache=Cache(tmp_path / "cache"), full_text=False,
                       use_trafilatura=False, **kw)
    return corpus, web


# --- page extraction -----------------------------------------------------

def test_page_keeps_main_text_and_inline_links_only():
    page = extract_page((FIX / "article.html").read_text(), ARTICLE, use_trafilatura=False)
    assert page.title == "AI data centres now use a tenth of the grid, report says"
    assert page.date == "2026-05-02"
    for junk in ("Politics", "Share this story", "Copyright", "Related:", "tracking", "What the numbers say"):
        assert junk not in page.text
    assert "Short item" not in page.text  # too short to be a claim
    assert page.links == [
        "https://doi.org/10.5555/fake.1",
        "https://news.example/forecast",
        "https://arxiv.org/abs/2101.00001v2",
    ]
    assert "according to a new analysis [@L0]." in page.text


def test_link_marker_stays_with_its_own_sentence():
    page = extract_page((FIX / "article.html").read_text(), ARTICLE, use_trafilatura=False)
    claims = extract_claims(page.text, "a")
    by_text = {c.text: c.citations for c in claims}
    warned = next(t for t in by_text if t.startswith("Demand from these sites"))
    assert by_text[warned] == ["L1"]
    growth = next(t for t in by_text if t.startswith("Most of the growth"))
    assert by_text[growth] == []


def test_markdown_escapes_are_removed():
    assert _unescape_md(r"about \~4 Wh per query \(BLOOM\) [@L0]") == "about ~4 Wh per query (BLOOM) [@L0]"


def test_between_x_and_y_is_a_range():
    flags = check_drift("Data centres use 10% of electricity.",
                        "Data centres use between 4% and 10% of electricity, with a central estimate of 6%.")
    assert [f.detail for f in flags] == ["10 is the edge of the source's range; its estimate is 6"]


def test_sentences_never_join_across_paragraphs():
    assert split_sentences("A heading\n\nThe claim is here.") == ["A heading", "The claim is here."]


# --- identifiers and paper APIs -------------------------------------------

def test_find_doi_and_arxiv():
    assert find_doi("https://doi.org/10.1038/S41586-020-2649-2") == "10.1038/s41586-020-2649-2"
    assert find_doi("https://journals.example/article?id=10.1371/journal.pone.0123&x=1") == "10.1371/journal.pone.0123"
    assert find_doi("https://example.com/about") is None
    assert find_arxiv("https://arxiv.org/pdf/2101.00001v2.pdf") == "2101.00001v2"
    assert find_arxiv("https://arxiv.org/abs/hep-th/9901001") == "hep-th/9901001"


def test_rebuild_abstract_orders_words_and_drops_label():
    assert rebuild_abstract({"Abstract": [0], "world": [2], "Hello": [1]}) == "Hello world"
    assert rebuild_abstract(None) == ""


def test_normalise_url():
    assert normalise_url("HTTPS://News.Example/a/?utm_source=x&id=3#frag") == "https://news.example/a?id=3"


# --- WebCorpus and tracing -----------------------------------------------

def test_trace_from_web_article_to_paper_abstract(tmp_path):
    corpus, _ = make_corpus(tmp_path)
    sid = corpus.add(ARTICLE)
    tree = trace(corpus, sid, "data centres 10% national grid electricity")
    assert len(tree.nodes) == 2
    paper = tree.nodes[1].source
    assert paper.title.startswith("Electricity use of AI data centres")
    assert paper.text_scope == "abstract"
    assert paper.date == "2026-03-15"
    assert tree.links[0].verdict != Verdict.NO_ACCESS
    flags = {d.kind for d in tree.links[0].drift}
    assert "number_changed" in flags  # 10% is the top of the paper's 4-10% range; its estimate is 6%
    assert any("only the abstract" in n for n in tree.notes)


def test_arxiv_source_and_missing_source(tmp_path):
    corpus, _ = make_corpus(tmp_path)
    sid = corpus.add(ARTICLE)
    tree = trace(corpus, sid, "Cooling third of the power large sites")
    assert tree.nodes[1].source.kind == "preprint"
    assert tree.nodes[1].source.title == "Where the Watts Go: Cooling in Large Training Clusters"

    tree = trace(corpus, sid, "Demand could double by 2030")
    assert tree.links[0].verdict == Verdict.NO_ACCESS
    assert any("news.example/forecast" in n and "404" in n for n in tree.notes)


def test_second_run_is_served_from_cache(tmp_path):
    corpus, web = make_corpus(tmp_path)
    trace(corpus, corpus.add(ARTICLE), "data centres 10% national grid")
    assert web.calls

    corpus2, web2 = make_corpus(tmp_path, routes={})  # any request fails the test
    tree = trace(corpus2, corpus2.add(ARTICLE), "data centres 10% national grid")
    assert web2.calls == []
    assert len(tree.nodes) == 2
    assert corpus2.cache.hits >= 2


def test_network_errors_are_not_cached_but_404s_are(tmp_path):
    routes = {ARTICLE: FetchError(ARTICLE, "network error: timed out"),
              "https://gone.example/x": Response("", 404, b"")}
    corpus, _ = make_corpus(tmp_path, routes=routes)
    with pytest.raises(FetchError):
        corpus.add(ARTICLE)
    with pytest.raises(FetchError, match="404"):
        corpus.add("https://gone.example/x")

    corpus2, web2 = make_corpus(tmp_path, routes={ARTICLE: html("article.html")})
    corpus2.add(ARTICLE)  # retried, now works
    with pytest.raises(FetchError, match="404"):
        corpus2.add("https://gone.example/x")  # remembered, not refetched
    assert "https://gone.example/x" not in web2.calls


def test_landing_page_without_full_text_uses_paper(tmp_path):
    url = "https://journal.example/articles/fake1"
    corpus, _ = make_corpus(tmp_path, routes={url: html("landing.html"), OPENALEX_FAKE1: js("openalex_fake1.json")})
    doc = corpus.get(corpus.add(url))
    assert doc.source.text_scope == "abstract"
    assert "central estimate of 6%" in doc.text


def test_semantic_scholar_fills_missing_abstract(tmp_path):
    no_abs = json.loads((FIX / "openalex_fake1.json").read_text())
    no_abs["abstract_inverted_index"] = None
    s2 = {"title": "Electricity use of AI data centres", "abstract": "From Semantic Scholar: 6% in 2025.",
          "publicationDate": "2026-03-15", "externalIds": {"DOI": "10.5555/fake.1"}, "openAccessPdf": None}
    routes = {
        OPENALEX_FAKE1: Response("", 200, json.dumps(no_abs).encode()),
        "https://api.semanticscholar.org/graph/v1/paper/DOI:10.5555/fake.1?fields="
        "title,abstract,publicationDate,year,openAccessPdf,externalIds,publicationTypes,url":
            Response("", 200, json.dumps(s2).encode()),
    }
    corpus, _ = make_corpus(tmp_path, routes=routes)
    doc = corpus.get(corpus.add("https://doi.org/10.5555/fake.1"))
    assert doc.text == "From Semantic Scholar: 6% in 2025."
    assert doc.source.title == "Electricity use of AI data centres: a national estimate"  # OpenAlex title kept


# --- HTTP client ------------------------------------------------------------

def test_robots_txt_is_respected_for_pages_not_apis():
    web = FakeWeb({"https://blocked.example/robots.txt": Response("", 200, b"User-agent: *\nDisallow: /private\n"),
                   "https://blocked.example/public": Response("", 200, b"ok")})
    client = HttpClient(fetch=web, min_interval=0)
    assert client.get("https://blocked.example/public").body == b"ok"
    with pytest.raises(FetchError, match="robots"):
        client.get("https://blocked.example/private/page")


def test_retry_after_rate_limit_and_gap_between_requests():
    seq = [Response("", 429, b"", headers={"Retry-After": "2"}), Response("", 200, b"done")]
    slept, now = [], [0.0]

    def fetch(url, headers):
        return seq.pop(0) if seq else Response("", 200, b"again")

    client = HttpClient(fetch=fetch, respect_robots=False, min_interval=1.0,
                        sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)), clock=lambda: now[0])
    assert client.get("https://api.example/x").body == b"done"
    assert 2 in slept  # waited as asked by Retry-After
    client.get("https://api.example/y")
    assert client.requests == 3


def test_non_http_urls_are_refused():
    client = HttpClient(fetch=lambda u, h: Response(u, 200, b""))
    with pytest.raises(FetchError, match="scheme"):
        client.get("file:///etc/passwd")


# --- tracer fix -----------------------------------------------------------

def test_two_branches_citing_one_source_is_not_circular():
    docs = {
        "a": Doc(Source("a", "A"), "Coffee may cut risk by 12% [@b] [@c]."),
        "b": Doc(Source("b", "B"), "Coffee may cut risk by 12% [@d]."),
        "c": Doc(Source("c", "C"), "Coffee may cut risk by 12% [@d]."),
        "d": Doc(Source("d", "D", is_original_data=True), "Coffee may cut risk by 12%."),
    }
    tree = trace(Corpus(docs), "a", "coffee risk 12%")
    assert not any("circular" in n for n in tree.notes)
    assert [n.source.id for n in tree.nodes].count("d") == 2
