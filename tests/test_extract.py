"""LLM claim splitting (step 3). Fake clients only; no real model is called."""

import json
from types import SimpleNamespace

import pytest

from lineage import calllog
from lineage.calllog import BudgetExceeded, CallLog
from lineage.cli import main
from lineage.extract import LLMExtractor, RuleExtractor, grounded, is_candidate
from lineage.tracer import Corpus, Doc, Source, trace

PRICES = {"models": {"m": {"input": 2.0, "output": 10.0}}}

COMPOUND = ("In that benchmark, text classification used about 0.002 Wh per prompt, while image generation "
            "averaged 2.91 Wh per prompt [@paper].")
SIMPLE = "Data centres are large buildings [@paper]."
TEXT = f"{COMPOUND} {SIMPLE}"

GOOD_SPLIT = {"splits": [{"sentence": 1, "claims": [
    "In that benchmark, text classification used about 0.002 Wh per prompt.",
    "In that benchmark, image generation averaged 2.91 Wh per prompt."]}]}


class FakeMessages:
    def __init__(self, payload, stop="end_turn"):
        self.payload, self.stop = payload, stop
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        content = [SimpleNamespace(type="thinking", thinking=""),
                   SimpleNamespace(type="text", text=json.dumps(self.payload))]
        usage = SimpleNamespace(input_tokens=800, output_tokens=150,
                                cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=content, usage=usage, stop_reason=self.stop)


def extractor(tmp_path, payload=GOOD_SPLIT, stop="end_turn"):
    msgs = FakeMessages(payload, stop)
    ex = LLMExtractor(model="m", client=SimpleNamespace(messages=msgs), cache_dir=tmp_path / "x")
    return ex, msgs


# --- grounding --------------------------------------------------------------------

def test_grounding_rejects_new_numbers_new_words_and_dropped_hedges():
    s = "Text classification used about 0.002 Wh per prompt, while image generation averaged 2.91 Wh."
    assert grounded("Text classification used about 0.002 Wh per prompt.", s) is None
    assert "number 0.003" in grounded("Text classification used about 0.003 Wh per prompt.", s)
    assert "hedge" in grounded("Text classification used 0.002 Wh per prompt.", s)
    assert "words" in grounded("Smartphones drain their batteries quickly at night.", s)


def test_only_likely_compound_sentences_are_candidates():
    assert is_candidate(COMPOUND)
    assert not is_candidate("Data centres are large buildings.")
    assert is_candidate("Demand rose; prices fell.")


# --- splitting --------------------------------------------------------------------

def test_split_claims_keep_citations_order_and_provenance(tmp_path):
    ex, msgs = extractor(tmp_path)
    with calllog.use(CallLog(prices=PRICES)) as log:
        claims = ex.extract(TEXT, "a")
    assert [c.text for c in claims] == GOOD_SPLIT["splits"][0]["claims"] + ["Data centres are large buildings."]
    assert all(c.citations == ["paper"] for c in claims)
    assert claims[0].extracted_by == "model:m" and claims[0].from_sentence.startswith("In that benchmark")
    assert claims[2].extracted_by == "rules" and claims[2].from_sentence is None
    sent = msgs.calls[0]["messages"][0]["content"]
    assert "[1] In that benchmark" in sent and "large buildings" not in sent  # simple sentence not sent
    assert msgs.calls[0]["output_config"]["format"]["type"] == "json_schema"
    (r,) = log.records
    assert (r.component, r.status, r.input_tokens) == ("extract:llm", "ok", 800)


def test_ungrounded_split_keeps_the_whole_sentence(tmp_path):
    bad = {"splits": [{"sentence": 1, "claims": [
        "Text classification used 0.002 Wh per prompt.",  # hedge "about" dropped
        "In that benchmark, image generation averaged 2.91 Wh per prompt."]}]}
    ex, _ = extractor(tmp_path, bad)
    with calllog.use(CallLog(prices=PRICES)):
        claims = ex.extract(TEXT, "a")
    assert claims[0].text == COMPOUND.replace(" [@paper]", "")
    assert ex.rejected and "hedge" in ex.rejected[0][2]
    assert ex.warnings


def test_second_run_uses_the_cache_and_costs_nothing(tmp_path):
    ex, msgs = extractor(tmp_path)
    with calllog.use(CallLog(prices=PRICES)):
        ex.extract(TEXT, "a")
    ex2, msgs2 = extractor(tmp_path)
    with calllog.use(CallLog(prices=PRICES)) as log:
        claims = ex2.extract(TEXT, "a")
    assert msgs2.calls == [] and log.records == []
    assert len(claims) == 3


def test_refusal_falls_back_to_sentences_with_a_warning(tmp_path):
    ex, _ = extractor(tmp_path, stop="refusal")
    with calllog.use(CallLog(prices=PRICES)) as log:
        claims = ex.extract(TEXT, "a")
    assert [c.text for c in claims] == [c.text for c in RuleExtractor().extract(TEXT, "a")]
    assert log.records[0].status == "refusal" and ex.warnings


def test_budget_is_checked_before_splitting(tmp_path):
    ex, msgs = extractor(tmp_path)
    with calllog.use(CallLog(prices=PRICES, budget=0.0001)), pytest.raises(BudgetExceeded):
        ex.extract(TEXT, "a")
    assert msgs.calls == []


# --- tracing a split claim ------------------------------------------------------------

def test_trace_uses_the_matching_part_of_a_compound_sentence(tmp_path):
    docs = {
        "a": Doc(Source("a", "Article"), TEXT),
        "paper": Doc(Source("paper", "Paper", is_original_data=True),
                     "Image generation averaged 2.91 Wh per prompt. Classification used 0.002 Wh."),
    }
    ex, msgs = extractor(tmp_path)
    with calllog.use(CallLog(prices=PRICES)):
        tree = trace(Corpus(docs), "a", "image generation 2.91 Wh", extractor=ex)
    assert tree.root_claim == "In that benchmark, image generation averaged 2.91 Wh per prompt."
    assert tree.nodes[0].claim.citations == ["paper"]
    assert any(n.startswith("split by model:m") for n in tree.notes)
    assert len(msgs.calls) == 1 and "[1] In that benchmark" in msgs.calls[0]["messages"][0]["content"]


def test_cli_extract_llm_respects_the_budget(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sources.json").write_text(json.dumps([{"id": "a", "title": "Article"},
                                                     {"id": "paper", "title": "Paper"}]))
    (corpus / "a.md").write_text(TEXT)
    (corpus / "paper.md").write_text("Image generation averaged 2.91 Wh per prompt.")
    code = main(["trace", str(corpus), "a", "image generation", "--extract", "llm",
                 "--budget", "0.000001", "--log", str(tmp_path / "calls.jsonl")])
    assert code == 2
    assert "stopped: run budget" in capsys.readouterr().err
