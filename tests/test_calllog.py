"""Cost and call logging (step 4). No real model is called: fake clients only."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lineage import calllog
from lineage.calllog import BudgetExceeded, CallLog, read_log, token_cost
from lineage.cli import main
from lineage.judges import CascadeJudge, ClassifierJudge, LLMError, LLMJudge
from lineage.tracer import Corpus, trace

COFFEE = Path(__file__).parent.parent / "examples" / "coffee"
PRICES = {"models": {"m": {"input": 2.0, "output": 10.0, "cache_read": 0.1},
                     "small": {"input": 0.1, "output": 0.5,
                               "long_context": {"above": 100000, "input": 0.5, "output": 2.5}}},
          "per_call": {"jev": None, "clf": 0.001}}
VERDICT = '{"verdict": "supports", "probs": {"supports": 0.9, "partly_supports": 0.05, ' \
          '"contradicts": 0.03, "not_mentioned": 0.02}, "drift": []}'


class FakeMessages:
    def __init__(self, stop="end_turn", text=VERDICT, inp=1000, out=200):
        self.stop, self.text, self.inp, self.out = stop, text, inp, out
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)]
        usage = SimpleNamespace(input_tokens=self.inp, output_tokens=self.out,
                                cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=content, usage=usage, stop_reason=self.stop)


def fake_llm(**kw):
    msgs = FakeMessages(**kw)
    return LLMJudge(model="m", client=SimpleNamespace(messages=msgs)), msgs


# --- prices ---------------------------------------------------------------------

def test_token_cost():
    assert token_cost(PRICES, "m", 1_000_000, 100_000) == pytest.approx(2.0 + 1.0)
    assert token_cost(PRICES, "m", 0, 0, cache_read=1_000_000, cache_write=1_000_000) == pytest.approx(0.1 + 2.5)
    assert token_cost(PRICES, "small", 200_000, 0) == pytest.approx(0.1)  # long-context rate
    assert token_cost(PRICES, "unknown", 10, 10) is None


def test_shipped_price_file_names_its_source_and_current_models():
    prices = calllog.load_prices()
    assert "anthropic.com/pricing" in prices["_source"]
    assert {"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"} <= set(prices["models"])


# --- caps -----------------------------------------------------------------------

def test_run_budget_refuses_a_call_that_could_cross_it():
    log = CallLog(prices=PRICES, budget=0.01)
    log.check("m", prompt_chars=3000, max_output_tokens=500)  # worst case ~$0.007: allowed
    with pytest.raises(BudgetExceeded, match="run budget"):
        log.check("m", prompt_chars=3000, max_output_tokens=2000)  # worst case ~$0.022


def test_monthly_budget_counts_earlier_runs_in_the_log(tmp_path):
    path = tmp_path / "calls.jsonl"
    first = CallLog(path, prices=PRICES)
    first.record("judge:llm", "m", input_tokens=1_000_000, output_tokens=0)  # $2.00
    later = CallLog(path, prices=PRICES, monthly_budget=2.5)
    assert later.spent_this_month == pytest.approx(2.0)
    with pytest.raises(BudgetExceeded, match="monthly budget"):
        later.check("m", prompt_chars=3_000_000, max_output_tokens=0)  # ~$2 more


def test_unknown_price_is_refused_only_when_a_cap_is_set():
    CallLog(prices=PRICES).check("jev", 100)
    with pytest.raises(BudgetExceeded, match="no price known"):
        CallLog(prices=PRICES, budget=5).check("jev", 100)


# --- the judges log their calls ---------------------------------------------------

def test_llm_judge_logs_tokens_cost_and_reads_text_after_thinking():
    judge, msgs = fake_llm()
    with calllog.use(CallLog(prices=PRICES)) as log:
        j = judge.judge("Coffee may cut risk by 12%.", "Coffee may cut risk by 12%.")
    assert j.verdict.value == "supports"
    (r,) = log.records
    assert (r.component, r.model, r.status, r.input_tokens, r.output_tokens) == ("judge:llm", "m", "ok", 1000, 200)
    assert r.cost_usd == pytest.approx(0.004)


def test_refusal_and_truncation_are_logged_and_raised():
    for stop, status in (("refusal", "refusal"), ("max_tokens", "truncated")):
        judge, _ = fake_llm(stop=stop)
        with calllog.use(CallLog(prices=PRICES)) as log, pytest.raises(LLMError):
            judge.judge("a claim here", "a passage here")
        assert log.records[0].status == status
        assert log.records[0].cost_usd > 0  # still billed


def test_budget_stops_the_call_before_it_is_made():
    judge, msgs = fake_llm()
    with calllog.use(CallLog(prices=PRICES, budget=0.0001)), pytest.raises(BudgetExceeded):
        judge.judge("a claim here", "a passage here")
    assert msgs.calls == 0


class Clf:
    def __init__(self, top):
        self.top = top

    def classify(self, text, question, options):
        p = {o: 0.0 for o in options}
        p[options[0] if self.top is None else self.top] = 1.0
        return p


def test_cascade_marks_escalated_calls_and_keeps_cheap_verdict_if_llm_fails():
    llm, _ = fake_llm(stop="refusal")
    cascade = CascadeJudge(ClassifierJudge(Clf("not_mentioned"), name="clf"), llm, threshold=1.1)
    with calllog.use(CallLog(prices=PRICES)) as log:
        j = cascade.judge("Coffee cuts risk.", "Coffee may cut risk.")
    assert j.judge == "clf" and not j.escalated
    assert cascade.calls["failed"] == 1
    clf_calls = [r for r in log.records if r.component == "judge:clf"]
    llm_calls = [r for r in log.records if r.component == "judge:llm"]
    # verdict question + drift questions not already settled by the mechanical checks
    assert len(clf_calls) == 3 and all(r.cost_usd == 0.001 and not r.escalated for r in clf_calls)
    assert len(llm_calls) == 1 and llm_calls[0].escalated


def test_each_call_records_the_claim_being_traced():
    judge, _ = fake_llm()
    with calllog.use(CallLog(prices=PRICES)) as log:
        trace(Corpus.from_dir(COFFEE), "article", "two cups heart disease 30%", judge)
    assert log.records and {r.claim for r in log.records} == {
        "Drinking two cups a day cuts heart disease risk by 30%."}


def test_summary_per_claim_and_unpriced_calls(tmp_path):
    path = tmp_path / "calls.jsonl"
    log = CallLog(path, prices=PRICES)
    for claim in ("a", "a", "b"):
        with log.context(claim=claim):
            log.record("judge:llm", "m", input_tokens=500_000, output_tokens=0)  # $1 each
    log.record("judge:jev", "jev")
    recs = read_log(path)
    s = calllog.summarise(recs)
    assert s["all"].cost == pytest.approx(3.0) and s["all"].claims == 2 and s["all"].unpriced_calls == 1
    text = calllog.format_summary(recs)
    assert "1.5000" in text  # $3 over 2 claims
    assert "no known price" in text


def test_damaged_log_lines_are_skipped(tmp_path):
    path = tmp_path / "calls.jsonl"
    CallLog(path, prices=PRICES).record("judge:llm", "m", input_tokens=1, output_tokens=1)
    with path.open("a") as f:
        f.write("{not json\n")
    assert len(read_log(path)) == 1


# --- command line ---------------------------------------------------------------------

def test_cli_budget_stop_and_costs_command(tmp_path, capsys):
    log = tmp_path / "calls.jsonl"
    code = main(["trace", str(COFFEE), "article", "two cups", "--judge", "llm",
                 "--budget", "0.000001", "--log", str(log)])
    assert code == 2
    assert "stopped: run budget" in capsys.readouterr().err
    assert read_log(log) == []  # refused before any call

    CallLog(log, prices=calllog.load_prices()).record(
        "judge:llm", "claude-sonnet-5-5", input_tokens=1000, output_tokens=100)
    assert main(["costs", "--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "judge:llm / claude-sonnet-5-5" in out and "0.0030" in out
