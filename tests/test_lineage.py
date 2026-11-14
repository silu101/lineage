import json
from pathlib import Path

from lineage.drift import check_drift
from lineage.judges import CascadeJudge, ClassifierJudge, HeuristicJudge
from lineage.schema import Verdict
from lineage.tracer import Corpus, Doc, Source, trace

COFFEE = Path(__file__).parent.parent / "examples" / "coffee"


def kinds(claim, passage):
    return {d.kind for d in check_drift(claim, passage)}


def test_number_range_edge_flagged():
    assert "number_changed" in kinds(
        "cuts risk by up to 30%", "a 12% lower risk (range 4–30% across subgroups)"
    )


def test_sample_size_and_age_not_treated_as_results():
    p = "We followed 8,200 men aged over 50. Coffee was associated with a 12% lower risk."
    assert "number_changed" not in kinds("Coffee was associated with a 12% lower risk.", p)


def test_hedge_scope_causal():
    p = "In mice, fibre may be associated with slower tumour growth."
    k = kinds("Fibre reduces tumour growth.", p)
    assert {"hedge_dropped", "scope_widened", "causal_upgrade"} <= k


def test_faithful_claim_has_no_drift():
    p = "In mice, fibre may slow tumour growth by up to 40%."
    assert kinds("In mice, fibre may slow tumour growth by up to 40%.", p) == set()


def test_coffee_chain_is_traced_to_original_data():
    tree = trace(Corpus.from_dir(COFFEE), "article", "two cups heart disease 30%")
    assert len(tree.nodes) == 3
    assert tree.nodes[-1].source.is_original_data
    assert tree.status == "drifted"
    flags = {d.kind for l in tree.links for d in l.drift}
    assert {"hedge_dropped", "number_changed"} <= flags
    json.loads(tree.to_json())  # serialisable


def test_missing_source_and_unsupported_claim():
    corpus = Corpus.from_dir(COFFEE)
    assert trace(corpus, "article", "leading cause of death worldwide").status == "no_access"
    assert trace(corpus, "article", "doctors recommend coffee diet").status == "not_supported"


def test_circular_citations_are_reported():
    a = Doc(Source("a", "A"), "Tea lowers stress by 10% [@b].")
    b = Doc(Source("b", "B"), "Tea lowers stress by 10% [@a].")
    tree = trace(Corpus({"a": a, "b": b}), "a", "tea stress")
    assert any("circular" in n for n in tree.notes)


class FakeClient:
    def __init__(self, top):
        self.top = top

    def classify(self, text, question, options):
        if options == ["yes", "no"]:
            return {"yes": 0.1, "no": 0.9}
        rest = (1 - self.top) / (len(options) - 1)
        return {o: (self.top if i == 0 else rest) for i, o in enumerate(options)}


def test_cascade_escalates_only_when_unsure():
    sure = CascadeJudge(ClassifierJudge(FakeClient(0.9)), HeuristicJudge(), threshold=0.7)
    unsure = CascadeJudge(ClassifierJudge(FakeClient(0.4)), HeuristicJudge(), threshold=0.7)
    p, c = "Tea may lower stress.", "Tea may lower stress."
    assert not sure.judge(c, p).escalated
    j = unsure.judge(c, p)
    assert j.escalated and unsure.calls == {"first": 1, "escalated": 1}


def test_eval_runs():
    from lineage.eval import evaluate

    res = evaluate(HeuristicJudge())
    assert res["by_type"]["faithful"]["n"] > 0
    assert all(r["expected"] in {v.value for v in Verdict} for r in res["rows"])
