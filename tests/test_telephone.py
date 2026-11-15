"""Telephone-game evaluation: the chain set, the three checking conditions, the report."""

from lineage.cli import main
from lineage.drift import check_drift
from lineage.judges import HeuristicJudge, Judgement, _contradicts
from lineage.schema import Verdict
from lineage.telephone import CATEGORIES, evaluate, format_report, load, pairs, summarise


def test_chain_set_is_balanced_and_well_formed():
    chains = load()
    assert len(chains) == 30
    assert {c: sum(ch["category"] == c for ch in chains) for c in CATEGORIES} == \
        {"upstream": 10, "last_hop": 10, "faithful": 10}
    assert len({ch["id"] for ch in chains}) == 30
    for ch in chains:
        assert len(ch["hops"]) == 3 and ch["source"]["passage"] and ch["source"]["doi"].startswith("https://doi.org/")
        if ch["category"] == "upstream":
            assert ch["drift_hop"] in (1, 2) and ch["drift_kind"]
        elif ch["category"] == "last_hop":
            assert ch["drift_hop"] == 3 and ch["drift_kind"]
        else:
            assert ch["drift_hop"] is None


def test_conditions_check_the_right_pairs():
    ch = {"source": {"passage": "P"}, "hops": ["A", "B", "C"]}
    assert pairs(ch, "one_step") == [("C", "B")]
    assert pairs(ch, "every_step") == [("A", "P"), ("B", "A"), ("C", "B")]
    assert pairs(ch, "origin") == [("C", "P")]


class MarkerJudge:
    """Says "partly supports" whenever the claim contains WRONG and its source does not."""

    name = "marker"

    def __init__(self):
        self.calls = 0

    def judge(self, claim, source):
        self.calls += 1
        bad = "WRONG" in claim and "WRONG" not in source
        v = Verdict.PARTLY if bad else Verdict.SUPPORTS
        return Judgement(v, {v.value: 1.0}, source, self.name)


def _chain(cid, cat, hops):
    return {"id": cid, "category": cat, "source": {"passage": "fact"}, "hops": hops}


def test_upstream_drift_is_missed_by_one_step_and_caught_at_the_origin():
    chains = [_chain("u", "upstream", ["WRONG", "WRONG again", "WRONG still"]),
              _chain("l", "last_hop", ["fact.", "fact!", "WRONG"]),
              _chain("f", "faithful", ["fact.", "fact!", "fact?"])]
    judge = MarkerJudge()
    res = evaluate(judge, chains)
    got = {(r["chain"], r["condition"]): r["flagged"] for r in res["rows"]}
    assert got == {("u", "one_step"): False, ("u", "every_step"): True, ("u", "origin"): True,
                   ("l", "one_step"): True, ("l", "every_step"): True, ("l", "origin"): True,
                   ("f", "one_step"): False, ("f", "every_step"): False, ("f", "origin"): False}
    assert judge.calls == res["judge_calls"] == 3 * 4 - 3  # one_step pairs reused by every_step
    s = summarise(res)
    assert s[("upstream", "one_step")] == {"n": 1, "flagged": 0, "checks": 1}
    report = format_report(res)
    assert "missed      u, one_step: supports" in report and "false alarm" not in report


def test_cli_runs_the_free_baseline(capsys, tmp_path):
    out = tmp_path / "res.json"
    assert main(["telephone", "--out", str(out), "--log", str(tmp_path / "calls.jsonl")]) == 0
    text = capsys.readouterr().out
    assert "Judge: heuristic" in text and "upstream" in text and out.exists()


def test_heuristic_baseline_one_step_misses_most_upstream_drift():
    s = summarise(evaluate(HeuristicJudge()))
    assert s[("upstream", "one_step")]["flagged"] <= 2
    assert s[("upstream", "origin")]["flagged"] >= 6


# --- regressions for bugs this evaluation found -------------------------------------------

def test_number_before_a_comma_is_not_mistaken_for_a_sample_size():
    p = "Living alone was associated with mortality (n = 80,243, hazard ratio [HR] = 1.48, 95% CI 1.20-1.83)."
    assert not [f for f in check_drift("Living alone was associated with mortality (HR 1.48).", p)
                if f.kind == "number_changed"]
    assert [f for f in check_drift("Living alone was associated with mortality (HR 1.84).", p)
            if f.kind == "number_changed"]


def test_same_pair_of_opposites_on_both_sides_is_not_a_contradiction():
    p = "Higher daily step count was associated with lower all-cause mortality."
    assert not _contradicts("More daily steps: higher counts, lower all-cause mortality.", p)
    assert _contradicts("Higher daily step count was associated with higher all-cause mortality.", p)


def test_cli_can_pick_a_judge_model():
    from lineage.cli import make_judge
    j = make_judge("llm:claude-haiku-5-5")
    assert (j.name, j.model) == ("claude-haiku-5-5", "claude-haiku-5-5")


def test_openrouter_client_speaks_the_judges_interface():
    import json
    from lineage.judges import LLMJudge
    from lineage.openrouter import OpenRouterClient, slug
    from lineage import calllog
    from lineage.calllog import CallLog

    assert slug("claude-haiku-5-5") == "anthropic/claude-haiku-5.5"
    assert slug("claude-opus-5") == "anthropic/claude-opus-5"
    sent, replies = [], [(429, b"{}"), (200, json.dumps({
        "choices": [{"message": {"content": '{"verdict": "partly_supports", "probs": {"partly_supports": 0.9}}'},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 300, "completion_tokens": 40}}).encode())]

    def post(url, body, headers):
        sent.append(json.loads(body))
        return replies.pop(0)

    client = OpenRouterClient(api_key="test-key", post=post, sleep=lambda s: None)
    judge = LLMJudge(model="claude-haiku-5-5", client=client)
    prices = {"models": {"claude-haiku-5-5": {"input": 0.1, "output": 0.5}}}
    with calllog.use(CallLog(prices=prices)) as log:
        j = judge.judge("Coffee cuts deaths by 14%.", "Coffee was associated with 14% lower mortality.")
    assert j.verdict.value == "partly_supports"
    assert sent[-1]["model"] == "anthropic/claude-haiku-5.5" and len(sent) == 2  # retried once after 429
    assert log.records[0].output_tokens == 40 and log.records[0].cost_usd > 0
