"""Stages page: rule labels per stage, outcome labels, model labels from turn_labels.jsonl, flow-chart links."""
import json

from agml_agent import bench_view as bv


def _call(name, **args):
    return {"role": "assistant", "text": "", "tool_calls": [{"name": name, "arguments": args}]}


def _ans(text):
    return {"role": "assistant", "text": text, "tool_calls": []}


def test_look_only_item():
    s = bv.item_stages({"first_answer": None, "trace": [_ans("[]")]})
    assert s == {"first look": "no check (look only)", "decision": "no check", "result": "no tool result", "changed": None}


def test_kept_healthy_and_no_call():
    s = bv.item_stages({"first_answer": "Healthy", "healthy_first": True, "trace": [_ans("Healthy"), _ans("Healthy")]})
    assert (s["first look"], s["decision"], s["changed"]) == ("healthy first answer", "kept healthy", False)
    s = bv.item_stages({"first_answer": "B", "trace": [_ans("B"), _ans("B")]})
    assert (s["first look"], s["decision"], s["result"]) == ("first answer", "no tool call", "no tool result")


def test_retrieve_nothing_found_and_changed_answer():
    trace = [_ans("early blight"), _call("retrieve", candidates=["early blight"]),
             {"role": "tool", "name": "retrieve", "result": "## early blight\nNo results found for 'early blight'."},
             _ans("Target spot")]
    s = bv.item_stages({"first_answer": "early blight", "trace": trace})
    assert (s["decision"], s["result"], s["changed"]) == ("retrieve", "nothing found", True)


def test_code_results_and_both_tools():
    ok = {"role": "tool", "name": "run_python", "result": "printed", "images": ["a.png"]}
    err = {"role": "tool", "name": "run_python", "result": "error: NameError"}
    s = bv.item_stages({"first_answer": "A", "trace": [_ans("A"), _call("run_python", code="x"), err, _ans("A")]})
    assert (s["decision"], s["result"]) == ("run_python", "code error")
    s = bv.item_stages({"first_answer": "A", "trace": [_ans("A"), _call("run_python", code="x"), err,
                                                       _call("run_python", code="y"), ok, _ans("A")]})
    assert s["result"] == "code images"
    trace = [_ans("A"), _call("run_python", code="x"), ok, _call("retrieve", candidates=["A"]),
             {"role": "tool", "name": "retrieve", "result": "## A\nNo results found for 'A'."}, _ans("A")]
    s = bv.item_stages({"first_answer": "A", "trace": trace})
    assert (s["decision"], s["result"]) == ("retrieve + run_python", "nothing found + code images")


def test_invalid_tool_name():
    trace = [_ans("A"), _call("The answer is A"), {"role": "tool", "name": "The answer is A", "result": "error: unknown tool"},
             _ans("A")]
    s = bv.item_stages({"first_answer": "A", "trace": trace})
    assert (s["decision"], s["result"]) == (bv.INVALID_CALL, "tool error")


def test_outcome():
    assert bv.outcome(1.0, 0.0) == "fixed" and bv.outcome(0.0, 1.0) == "broken"
    assert bv.outcome(1.0, 1.0) == "stayed right" and bv.outcome(0.0, 0.0) == "stayed wrong"
    assert bv.outcome(1.0, float("nan"), True) == "changed · right"  # no baseline score: within run
    assert bv.outcome(0.0, None, False) == "kept · wrong" and bv.outcome(1.0, None, None) == "no check · right"


def test_turn_labels(tmp_path):
    with open(tmp_path / bv.TURN_LABELS, "w") as f:
        for r in [{"item_id": "a", "stage": "decision", "label": "needs more info", "reason": "lists 3 candidates"},
                  {"item_id": "a", "stage": "outcome", "label": "x"},  # not a labelled stage: ignored
                  {"item_id": "b", "stage": "result", "label": ""}]:  # empty label: ignored
            f.write(json.dumps(r) + "\n")
    assert bv.read_turn_labels(tmp_path) == {("a", "decision"): {"label": "needs more info", "reason": "lists 3 candidates"}}
    assert bv.read_turn_labels(tmp_path / "missing") == {}


def test_sankey_links():
    rows = [{"a": "x", "b": "p", "outcome": "fixed"}, {"a": "x", "b": "p", "outcome": "fixed"},
            {"a": "y", "b": "p", "outcome": "broken"}]
    nodes, links = bv.sankey_links(rows, ["a", "b"])
    assert nodes == ["a: x", "a: y", "b: p"]
    assert sorted(links) == [(0, 2, 2, "fixed"), (1, 2, 1, "broken")]


def test_stage_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(bv, "CACHE_DIR", tmp_path / "cache")
    f = tmp_path / "traces.jsonl"
    f.write_text(json.dumps({"item_id": "a", "first_answer": "B", "trace": [_ans("B"), _ans("C")]}) + "\n")
    assert bv.trace_stages(f)["a"]["changed"] is True
