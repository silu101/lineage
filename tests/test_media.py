"""Pictures and videos (OCR). Fictional content; fake OCR engine unless the real tools are present."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from lineage import calllog  # noqa: E402
from lineage.calllog import CallLog  # noqa: E402
from lineage.cli import main  # noqa: E402
from lineage.fetch import Cache, HttpClient, Response, WebCorpus  # noqa: E402
from lineage.media import is_media_path, load_post  # noqa: E402
from lineage.media import ocr as ocr_mod  # noqa: E402
from lineage.media.ocr import ClaudeVisionEngine, OcrResult, TesseractEngine, _from_tesseract  # noqa: E402
from lineage.media.post import source_link  # noqa: E402
from lineage.media.video import extract_frames, merge_captions  # noqa: E402
from lineage.parser import extract_claims  # noqa: E402
from lineage.tracer import trace  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "fetch"
OPENALEX_FAKE1 = "https://api.openalex.org/works/doi:10.5555/fake.1"


def png(path: Path, text: str = "") -> Path:
    img = Image.new("RGB", (900, 300), "white")
    if text:
        ImageDraw.Draw(img).text((30, 110), text, fill="black", font=ImageFont.load_default(size=40))
    img.save(path)
    return path


class FakeEngine:
    name = "fake"

    def __init__(self, texts: dict[str, OcrResult]):
        self.texts = texts
        self.reads = []

    def read(self, image):
        self.reads.append(Path(image).name)
        return self.texts[Path(image).name]


def carousel(tmp_path):
    d = tmp_path / "post"
    d.mkdir()
    for n in (1, 2, 3):
        png(d / f"slide{n}.png")
    engine = FakeEngine({
        "slide1.png": OcrResult("AI data centres now use 10% of national electricity", "fake", 91.0, ["10%"]),
        "slide2.png": OcrResult("Cooling takes about 30% of their power\n\nSource: doi 10.5555/fake.1", "fake", 88.0),
        "slide3.png": OcrResult("Sources: IEA Energy and AI 2025; iea.org/reports/energy-and-ai", "fake", 95.0),
    })
    return d, engine


# --- reading a post ----------------------------------------------------------------

def test_carousel_slides_sources_and_order(tmp_path):
    d, engine = carousel(tmp_path)
    data = load_post(d, engine)
    assert engine.reads == ["slide1.png", "slide2.png", "slide3.png"]  # natural order
    assert data["kind"] == "carousel" and data["text_scope"] == "ocr" and data["uncertain"] == ["10%"]
    claims = extract_claims(data["text"], "p")
    assert [c.text for c in claims] == ["AI data centres now use 10% of national electricity.",
                                        "Cooling takes about 30% of their power."]
    links = data["links"]
    slide1 = sorted(links[int(x[1:])] for x in claims[0].citations)
    assert slide1 == ["https://iea.org/reports/energy-and-ai", "ref:IEA Energy and AI 2025"]  # from the sources slide
    assert [links[int(x[1:])] for x in claims[1].citations] == ["https://doi.org/10.5555/fake.1"]  # its own source


def test_user_supplied_source_applies_to_every_slide(tmp_path):
    d = tmp_path / "one"
    d.mkdir()
    png(d / "a.png")
    data = load_post(d, FakeEngine({"a.png": OcrResult("Grid demand rose 3% last year", "fake")}),
                     user_sources=["https://grid.example/report"])
    (c,) = extract_claims(data["text"], "p")
    assert [data["links"][int(x[1:])] for x in c.citations] == ["https://grid.example/report"]


def test_source_link_forms():
    assert source_link("doi:10.5555/fake.1") == "https://doi.org/10.5555/fake.1"
    assert source_link("arXiv:2201.00002") == "https://arxiv.org/abs/2201.00002"
    assert source_link("ourworldindata.org/energy.") == "https://ourworldindata.org/energy"
    assert source_link("IEA (2025)") == "ref:IEA (2025)"


def test_media_paths_are_recognised(tmp_path):
    d, _ = carousel(tmp_path)
    assert is_media_path(str(d)) and is_media_path(str(d / "slide1.png"))
    assert not is_media_path(str(Path(__file__).parent.parent / "examples" / "coffee"))  # a text corpus


def test_tesseract_words_grouped_and_low_confidence_numbers_listed():
    data = {"text": ["Uses", "10%", "of", "power", "", "Source:", "IEA"],
            "conf": [96, 61, 95, 93, -1, 90, 92], "block_num": [1, 1, 1, 1, 1, 2, 2],
            "par_num": [1, 1, 1, 1, 1, 1, 1], "line_num": [1, 1, 1, 2, 2, 1, 1]}
    r = _from_tesseract(data, "tesseract")
    assert r.text == "Uses 10% of power\n\nSource: IEA"
    assert r.uncertain == ["10%"] and 85 < r.mean_confidence < 90


# --- video --------------------------------------------------------------------------

def test_repeated_captions_merge_and_keep_the_best_reading():
    rs = [(0.0, OcrResult("AI uses 10% of power", "f", 70.0, ["10%"])),
          (2.0, OcrResult("AI uses 10% of power.", "f", 95.0)),
          (4.0, OcrResult("", "f")),
          (6.0, OcrResult("Cooling takes 30%", "f", 90.0))]
    caps = merge_captions(rs)
    assert [(c.start, c.end, c.text) for c in caps] == [(0.0, 2.0, "AI uses 10% of power."), (6.0, 6.0, "Cooling takes 30%")]
    assert caps[0].uncertain == []  # the clearer frame replaced the shaky one


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_frames_with_times(tmp_path):
    a, b = png(tmp_path / "a.png", "first caption"), png(tmp_path / "b.png", "second caption")
    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-loop", "1", "-t", "2", "-i", str(a),
                    "-loop", "1", "-t", "2", "-i", str(b), "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]",
                    "-map", "[v]", "-r", "5", "-pix_fmt", "yuv420p", str(video)], check=True)
    frames = extract_frames(video, tmp_path / "frames", every=1.0)
    times = [t for t, _ in frames]
    assert len(frames) >= 3 and times == sorted(times) and times[-1] >= 2.0
    data = load_post(video, FakeEngine({p.name: OcrResult("first caption" if t < 2 else "second caption", "f", 90.0)
                                        for t, p in frames}))
    assert data["kind"] == "video" and [u["text"] for u in data["units"]] == ["first caption", "second caption"]


# --- tracing a post -------------------------------------------------------------------

class FakeWeb:
    def __init__(self, routes):
        self.routes = routes

    def __call__(self, url, headers):
        if url.endswith("/robots.txt"):
            return Response(url, 404, b"")
        r = self.routes[url]
        return Response(url, r.status, r.body, r.content_type)


def test_shaky_ocr_number_is_flagged_when_it_drives_a_drift_flag(tmp_path):
    d = tmp_path / "post"
    d.mkdir()
    png(d / "a.png")
    engine = FakeEngine({"a.png": OcrResult(
        "Data centres used 10% of national electricity demand\n\nSource: doi:10.5555/fake.1", "fake", 80.0, ["10%"])})
    routes = {OPENALEX_FAKE1: Response("", 200, (FIX / "openalex_fake1.json").read_bytes(), "application/json")}
    corpus = WebCorpus(client=HttpClient(fetch=FakeWeb(routes), min_interval=0, sleep=lambda s: None),
                       cache=Cache(tmp_path / "c"), full_text=False, use_trafilatura=False)
    sid = corpus.add_document(load_post(d, engine))
    tree = trace(corpus, sid, "data centres 10% electricity")
    assert tree.nodes[0].source.text_scope == "ocr"
    assert tree.notes[0].startswith("OCR read 10 with low confidence")
    flags = [f.detail for l in tree.links for f in l.drift if f.kind == "number_changed"]
    assert flags and flags[0].endswith("(this number was read by OCR with low confidence)")


# --- engines ------------------------------------------------------------------------------

def test_claude_vision_engine_is_logged_and_marks_unclear_numbers(tmp_path):
    calls = []

    class Msgs:
        def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="AI uses 10%[?] of power\n\nSource: IEA")],
                usage=SimpleNamespace(input_tokens=1700, output_tokens=20), stop_reason="end_turn")

    eng = ClaudeVisionEngine(model="m", client=SimpleNamespace(messages=Msgs()))
    prices = {"models": {"m": {"input": 2.0, "output": 10.0}}}
    with calllog.use(CallLog(prices=prices)) as log:
        r = eng.read(png(tmp_path / "x.png", "AI uses 10% of power"))
    assert r.text == "AI uses 10% of power\n\nSource: IEA" and r.uncertain == ["10%"]
    assert calls[0]["messages"][0]["content"][0]["type"] == "image"
    assert log.records[0].component == "ocr:claude" and log.records[0].cost_usd > 0


def test_cached_engine_reads_each_image_once(tmp_path):
    img = png(tmp_path / "x.png")
    inner = FakeEngine({"x.png": OcrResult("hello there friend", "fake")})
    eng = ocr_mod.CachedEngine(inner, tmp_path / "cache")
    eng.read(img)
    eng.read(img)
    assert inner.reads == ["x.png"]


@pytest.mark.skipif(not TesseractEngine.available(), reason="tesseract not installed")
def test_real_tesseract_reads_a_clear_image(tmp_path):
    r = TesseractEngine().read(png(tmp_path / "t.png", "Cooling takes 30% of power"))
    assert "30%" in r.text and "Cooling" in r.text


def test_cli_ocr_command(tmp_path, capsys, monkeypatch):
    d, engine = carousel(tmp_path)
    import lineage.media as media
    monkeypatch.setattr(media, "make_engine", lambda name: engine)
    assert main(["ocr", str(d)]) == 0
    out = capsys.readouterr().out
    assert "[slide 2]" in out and "Read with low confidence: 10%" in out
    assert "IEA Energy and AI 2025 (name only)" in out and "2 claims, 2 with a source" in out


def test_handles_and_fragments_are_not_claims(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    png(d / "a.png")
    text = "Pictures too\n\nAI uses 10% of the grid\n\n@example_creator\n\n#climate #ai"
    data = load_post(d, FakeEngine({"a.png": OcrResult(text, "fake")}))
    assert [c.text for c in extract_claims(data["text"], "p")] == ["AI uses 10% of the grid."]


def test_ocr_fixes_al_for_ai_and_rejoins_split_sentences(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    png(d / "a.png")
    text = "Al illustration systems\n\nemit 2900 times less CO2e per image.\n\nAl Gore said so too, in 2006."
    data = load_post(d, FakeEngine({"a.png": OcrResult(text, "fake")}))
    assert [c.text for c in extract_claims(data["text"], "p")] == [
        "AI illustration systems emit 2900 times less CO2e per image.", "Al Gore said so too, in 2006."]


def test_quoting_one_end_of_a_two_sided_range_is_drift():
    from lineage.drift import check_drift
    p = "AI systems emit between 130 and 1500 times less CO2e per page than human writers."
    (f,) = [f for f in check_drift("AI systems emit 1500 times less CO2e per page than human writers.", p)
            if f.kind == "number_changed"]
    assert f.detail == "1500 is one end of the source's range 130–1500; the claim gives only that end"
    assert not [f for f in check_drift("AI emits 130 to 1500 times less CO2e per page.", p)
                if f.kind == "number_changed"]
