"""Citation extraction (step 2), tested offline on fictional fixtures."""

import json
from pathlib import Path

import pytest

from lineage.fetch import Cache, HttpClient, Response, WebCorpus
from lineage.fetch import citations, corpus as corpus_mod, papers
from lineage.fetch.web import best_link, extract_page
from lineage.parser import extract_claims
from lineage.schema import Verdict
from lineage.tracer import trace

from test_fetch import ARXIV_API, OPENALEX_FAKE1, FakeWeb, html, js

FIX = Path(__file__).parent / "fixtures" / "fetch"
WIKI = "https://wiki.example/wiki/Energy_use_of_computing"
LEE_ENTRY = 'Lee, K.; Park, S. (2023). "Water footprints of cloud computing". Proceedings of the Example Conference, pp. 1–9.'
CROSSREF_LEE = papers.CROSSREF + papers.quote(LEE_ENTRY)


def cites(text):
    """sentence prefix -> citation markers, from text with [@L<n>] markers."""
    return {c.text: c.citations for c in extract_claims(text, "x")}


def find_text(d, prefix):
    return next(k for k in d if k.startswith(prefix))


def find(d, prefix):
    return next(v for k, v in d.items() if k.startswith(prefix))


# --- HTML footnotes and reference lists -----------------------------------

def test_wiki_footnotes_become_citations_of_their_references():
    page = extract_page((FIX / "wiki.html").read_text(), WIKI, use_trafilatura=False)
    c = cites(page.text)
    assert [page.links[int(x[1:])] for x in find(c, "Data centres used about 6%")] == ["https://doi.org/10.5555/fake.1"]
    assert [page.links[int(x[1:])] for x in find(c, "Cooling is the largest")] == ["https://blog.example/heat"]
    assert find(c, "Some operators reuse") == []  # an explanatory note is not a source
    lee = page.links[int(find(c, "Water use is reported")[0][1:])]
    assert lee.startswith("ref:Lee, K.; Park, S. (2023)")


def test_wiki_text_has_no_reference_list_labels_or_concept_links():
    page = extract_page((FIX / "wiki.html").read_text(), WIKI, use_trafilatura=False)
    assert "[1]" not in page.text and "[a]" not in page.text
    assert "Doe, J." not in page.text  # the reference list is not body text
    assert not any("wiki.example/wiki/" in u for u in page.links)
    assert "electricity in 2025" in page.text  # concept link text kept, link dropped
    assert page.ref_citations == 3


def test_arxiv_html_author_year_citations():
    page = extract_page((FIX / "arxiv_html.html").read_text(), "https://arxiv.org/html/2101.00001v2",
                        use_trafilatura=False)
    c = cites(page.text)
    links = [page.links[int(x[1:])] for x in find(c, "Earlier national estimates")]
    assert links == ["https://doi.org/10.5555/fake.1", "https://arxiv.org/abs/2201.00002"]
    assert "(Doe, 2026; Smith et al., 2022)" in find_text(c, "Earlier national")  # still readable
    assert find(c, "Fan power") == []


def test_best_link_prefers_doi_then_arxiv_then_original_over_archive():
    assert best_link(["https://a.example/x", "https://doi.org/10.1234/abc"], "") == "https://doi.org/10.1234/abc"
    assert best_link([], "Some paper. arXiv:2201.00002, 2022.") == "https://arxiv.org/abs/2201.00002"
    assert best_link(["https://web.archive.org/web/1/https://b.example", "https://b.example/p"], "") \
        == "https://b.example/p"
    assert best_link(["https://en.wikipedia.org/wiki/Doi_(identifier)"], "Book, 2019.") is None


def test_share_links_are_not_citations():
    page = extract_page(
        '<main><p>Grid demand rose 3% last year <a href="https://twitter.com/intent/tweet?u=1">tweet</a>'
        ' according to <a href="https://grid.example/report">the operator</a>.</p></main>',
        "https://news.example/a", use_trafilatura=False)
    assert page.links == ["https://grid.example/report"]


# --- plain text (PDF) ---------------------------------------------------------

NUMBERED = """Power use

Cooling took 18% of power [1]. Fans took
another 4% [2, 3]. Lighting is negligible [4-5]. We
used a 95% interval [0.9, 1.0] throughout.

References
[1] A. Smith. Measuring server power. arXiv:2201.00002,
2022.
[2] B. Jones. Fans and racks. doi:10.5555/fans.2
[3] C. Wu. Rack-level power. 2021.
[4] D. Lee. Lighting. 2020.
[5] E. Kim. Lighting again. 2020.
Appendix
A1 Extra tables are here and they are long enough to count.
"""


def test_numbered_citations_in_plain_text():
    text, links = citations.process(NUMBERED)
    c = cites(text)
    assert [links[int(x[1:])] for x in find(c, "Cooling took 18%")] == ["https://arxiv.org/abs/2201.00002"]
    assert [links[int(x[1:])] for x in find(c, "Fans took another 4%")] == [
        "https://doi.org/10.5555/fans.2", "ref:C. Wu. Rack-level power. 2021."]
    assert len(find(c, "Lighting is negligible")) == 2
    assert "[0.9, 1.0]" in text  # not a citation
    assert "Extra tables" in text  # appendix after the references stays in the body
    assert "Measuring server power" not in text


AUTHOR_YEAR = """Results

Chatbot answers averaged 269 tokens (Chiang et al., 2024; OpenAI, 2023). As
Zheng et al. (2023b) showed, judges agree with people. Zheng et al. (2023)
is a different paper.

References
Chiang, W.-L., Zheng, L., and Sheng, Y. Chatbot Arena: an open
platform. arXiv preprint arXiv:2403.04132, 2024.
OpenAI. GPT-4 technical report. 2023.
Zheng, L., Chiang, W.-L., and Stoica, I. Judging LLM-as-a-judge.
In Advances in Neural Information Processing Systems, 2023b.
Zheng, L. and Sheng, Y. Another study. 2023c.
"""


def test_author_year_citations_in_plain_text():
    text, links = citations.process(AUTHOR_YEAR)
    c = cites(text)
    first = [links[int(x[1:])] for x in find(c, "Chatbot answers averaged 269")]
    assert first == ["https://arxiv.org/abs/2403.04132", "ref:OpenAI. GPT-4 technical report. 2023."]
    second = [links[int(x[1:])] for x in find(c, "As Zheng et al. (2023b)")]
    assert second[0].startswith("ref:Zheng, L., Chiang, W.-L., and Stoica, I. Judging")
    assert find(c, "Zheng et al. (2023) is") == []  # no entry for plain 2023: not guessed


def test_text_without_references_is_unchanged():
    text, links = citations.process("Just a paragraph\nwrapped over lines.")
    assert (text, links) == ("Just a paragraph wrapped over lines.", [])


# --- resolving references without links -------------------------------------

def crossref(doi, title, year):
    body = {"message": {"items": [{"DOI": doi, "title": [title], "issued": {"date-parts": [[year]]}}]}}
    return Response("", 200, json.dumps(body).encode(), "application/json")


def test_crossref_match_is_accepted_only_when_title_and_year_agree():
    entry = 'Lee, K.; Park, S. (2023). "Water footprints of cloud computing". Proceedings, pp. 1–9.'
    url = papers.CROSSREF + papers.quote(entry)
    ok = HttpClient(fetch=FakeWeb({url: crossref("10.5555/W.3", "Water footprints of cloud computing", 2023)}),
                    min_interval=0)
    assert papers.resolve_reference(ok, entry) == "https://doi.org/10.5555/w.3"
    wrong_title = HttpClient(fetch=FakeWeb({url: crossref("10.5555/x", "Cloud gaming latency in Korea", 2023)}),
                             min_interval=0)
    assert papers.resolve_reference(wrong_title, entry) is None
    wrong_year = HttpClient(fetch=FakeWeb({url: crossref("10.5555/W.3", "Water footprints of cloud computing", 2015)}),
                            min_interval=0)
    assert papers.resolve_reference(wrong_year, entry) is None


def make(tmp_path, routes, full_text=False):
    client = HttpClient(fetch=FakeWeb(routes), min_interval=0, sleep=lambda s: None)
    return WebCorpus(client=client, cache=Cache(tmp_path / "c"), full_text=full_text, use_trafilatura=False)


def test_trace_through_a_footnote_and_a_crossref_match(tmp_path):
    lee_doi = "https://api.openalex.org/works/doi:10.5555/w.3"
    oa = json.loads((FIX / "openalex_fake1.json").read_text())
    oa.update(display_name="Water footprints of cloud computing", publication_date="2023-06-01",
              abstract_inverted_index={"Water": [0], "use": [1], "is": [2], "rarely": [3], "reported.": [4]})
    routes = {
        WIKI: html("wiki.html"),
        OPENALEX_FAKE1: js("openalex_fake1.json"),
        CROSSREF_LEE: crossref("10.5555/W.3", "Water footprints of cloud computing", 2023),
        lee_doi: Response("", 200, json.dumps(oa).encode()),
    }
    corpus = make(tmp_path, routes)
    sid = corpus.add(WIKI)
    tree = trace(corpus, sid, "Data centres used about 6% of national electricity")
    assert tree.nodes[1].source.title.startswith("Electricity use of AI data centres")
    assert tree.links[0].drift == []  # 6% is the paper's central estimate

    tree = trace(corpus, sid, "Water use is reported less often")
    assert tree.nodes[1].source.title == "Water footprints of cloud computing"


def test_unmatched_reference_is_reported_with_its_text(tmp_path):
    routes = {WIKI: html("wiki.html"), CROSSREF_LEE: Response("", 200, b'{"message": {"items": []}}')}
    corpus = make(tmp_path, routes)
    tree = trace(corpus, corpus.add(WIKI), "Water use is reported less often")
    assert tree.links[0].verdict == Verdict.NO_ACCESS
    assert any('reference "Lee, K.; Park, S. (2023)' in n and "Crossref" in n for n in tree.notes)


def test_arxiv_paper_prefers_html_with_structured_citations(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus_mod, "FULL_ARTICLE_WORDS", 20)
    routes = {
        ARXIV_API: Response("", 200, (FIX / "arxiv_2101.00001.xml").read_bytes()),
        "https://arxiv.org/html/2101.00001v2": html("arxiv_html.html"),
    }
    corpus = make(tmp_path, routes, full_text=True)
    doc = corpus.get(corpus.add("https://arxiv.org/abs/2101.00001v2"))
    assert doc.source.text_scope == "full"
    assert doc.source.title == "Where the Watts Go: Cooling in Large Training Clusters"  # from the API
    cited = {corpus.describe(s) for c in extract_claims(doc.text, "x") for s in c.citations}
    assert cited == {"https://doi.org/10.5555/fake.1", "https://arxiv.org/abs/2201.00002"}


def test_pdf_full_text_gets_plain_text_citations(tmp_path, monkeypatch):
    monkeypatch.setattr(papers, "pdf_text", lambda body: NUMBERED)
    oa = json.loads((FIX / "openalex_fake1.json").read_text())
    oa["best_oa_location"] = {"pdf_url": "https://journal.example/fake1.pdf"}
    routes = {
        OPENALEX_FAKE1: Response("", 200, json.dumps(oa).encode()),
        "https://journal.example/articles/fake1": Response("", 403, b""),
        "https://journal.example/fake1.pdf": Response("", 200, b"%PDF-1.7 fake", "application/pdf"),
    }
    corpus = make(tmp_path, routes, full_text=True)
    doc = corpus.get(corpus.add("https://doi.org/10.5555/fake.1"))
    assert doc.source.text_scope == "full"
    cooling = next(c for c in extract_claims(doc.text, "x") if c.text.startswith("Cooling took"))
    assert [corpus.describe(s) for s in cooling.citations] == ["https://arxiv.org/abs/2201.00002"]


def test_crawl_delay_from_robots_txt_is_honoured():
    slept, now = [], [0.0]
    web = FakeWeb({"https://slow.example/robots.txt": Response("", 200, b"User-agent: *\nCrawl-delay: 15\n"),
                   "https://slow.example/a": Response("", 200, b"a"),
                   "https://slow.example/b": Response("", 200, b"b")})
    client = HttpClient(fetch=web, min_interval=1.0, clock=lambda: now[0],
                        sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    client.get("https://slow.example/a")
    client.get("https://slow.example/b")
    assert slept and max(slept) == pytest.approx(15)


def test_sentences_do_not_split_after_et_al_or_initials():
    from lineage.parser import split_sentences
    assert split_sentences("As Zheng et al. (2023) showed, judges agree. J. Doe disagreed.") == [
        "As Zheng et al. (2023) showed, judges agree.", "J. Doe disagreed."]


def test_table_rows_carry_column_names_and_figure_links_keep_words():
    page = extract_page((FIX / "arxiv_html.html").read_text(), "https://arxiv.org/html/2101.00001v2",
                        use_trafilatura=False)
    assert "Cluster: C; Climate: hot; Cooling share of total power: 31%." in page.text
    assert "as shown in Table 1 and Figure 2." in page.text  # not footnotes, not references
    assert page.ref_citations == 2
    assert not any("Cooling share of total power by cluster" in u for u in page.links)


def test_digits_inside_names_are_not_numbers():
    from lineage.drift import check_drift
    flags = check_drift("AI emits 130 to 1500 times less CO2e per page.",
                        "AI systems emit between 130 and 1500 times less CO2e per page on A100 GPUs.")
    assert flags == []
