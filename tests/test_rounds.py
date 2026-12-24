import json
from pathlib import Path

import yaml

from agml_agent import rounds


def _round(run, label, code, passed, check_ok=True, n=6):
    f = run / "memory/sim/x/foundation.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(code)
    rev = run / f"review_{label}.json"
    rev.write_text(json.dumps({"verdict": "FAIL", "plants": [{"kind": "library", "answer": {"overall": "unusual" if i < passed else "doubtful"}}
                                                             for i in range(n)] + [{"kind": "test_middle", "answer": {"overall": "possible"}}]}))
    chk = run / f"check_{label}.txt"
    chk.write_text(f"runs/r/library/poaceae/x: {'ok' if check_ok else 'FAIL'}\nverdict: FAIL\n")
    return rounds.record(run, "x", label, chk, rev, None)


def test_rounds_record_the_build_file_and_the_reviewers_count(tmp_path):
    r = _round(tmp_path, "grow", "v1", 2)
    assert r["passed"] == 2 and r["reviewed"] == 6 and r["check_ok"] and r["build_file"] == "rounds/grow.py"
    assert (tmp_path / "memory/sim/x/rounds/grow.py").read_text() == "v1"
    assert rounds.load(tmp_path, "x")[0]["round"] == "grow"


def test_a_worse_round_puts_the_best_build_file_back(tmp_path):
    _round(tmp_path, "grow", "v1", 1)
    assert rounds.after(tmp_path, "x", None) == ""
    _round(tmp_path, "fix1", "v2", 2)
    assert rounds.after(tmp_path, "x", None) == ""                     # better: kept
    _round(tmp_path, "fix2", "v3", 0)
    note = rounds.after(tmp_path, "x", None)                           # worse: fix1's file is back
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v2"
    assert "fix2: reviewer passed 0 of 6" in note and "best so far fix1" in note and "rounds/fix2.py" in note
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "fix1"


def test_equal_rounds_keep_the_later_file_and_a_failed_check_counts(tmp_path):
    _round(tmp_path, "grow", "v1", 2)
    _round(tmp_path, "fix1", "v2", 2)
    assert rounds.after(tmp_path, "x", None) == "" and (tmp_path / "memory/sim/x/foundation.py").read_text() == "v2"
    _round(tmp_path, "fix2", "v3", 2, check_ok=False)
    assert rounds.after(tmp_path, "x", None) != "" and (tmp_path / "memory/sim/x/foundation.py").read_text() == "v1"


def test_a_round_without_a_review_counts_as_nothing_passed(tmp_path):
    r = rounds.record(tmp_path, "x", "grow", None, tmp_path / "missing.json", None)
    assert r["passed"] == 0 and r["reviewed"] is None and not r["check_ok"]


def _session(run, label, stop):
    t = run / "traces" / f"agent_1_x_{label}.jsonl"
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text(json.dumps({"type": "assistant"}) + "\n" + json.dumps({"type": "result", "stop": stop}) + "\n")


def test_a_round_the_deadline_stopped_is_not_compared(tmp_path):
    """23 Dec: fix1 cut off mid-regrow (37 plants, check failing) must not put grow's build file back."""
    _session(tmp_path, "grow", "done")
    _round(tmp_path, "grow", "v1", 0)
    _session(tmp_path, "fix1", "deadline")
    r = _round(tmp_path, "fix1", "v2", 0, check_ok=False)
    assert r["stopped"] == "deadline"
    note = rounds.after(tmp_path, "x", None)
    assert "stopped by the run's deadline" in note
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v2"          # kept: the builder carries on
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "grow"              # never the best
    _session(tmp_path, "fix2", "done")
    _round(tmp_path, "fix2", "v3", 0, check_ok=False)                             # finished and worse than grow
    assert rounds.after(tmp_path, "x", None) != ""
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v1"


def test_rounds_recorded_before_the_stop_field_read_it_from_the_trace(tmp_path):
    _round(tmp_path, "grow", "v1", 0)
    f = tmp_path / "memory/sim/x/rounds/rounds.yaml"
    rs = yaml.safe_load(f.read_text()); rs[0].pop("stopped"); f.write_text(yaml.safe_dump(rs))
    _session(tmp_path, "grow", "deadline")
    assert rounds.load(tmp_path, "x")[0]["stopped"] == "deadline"
    assert rounds.best(rounds.load(tmp_path, "x")) is None


def test_a_round_the_budget_stopped_is_not_compared_either(tmp_path):
    _session(tmp_path, "grow", "done")
    _round(tmp_path, "grow", "v1", 0)
    _session(tmp_path, "fix1", "budget")
    _round(tmp_path, "fix1", "v2", 0, check_ok=False)
    note = rounds.after(tmp_path, "x", None)
    assert "stopped by the run's budget" in note
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v2"
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "grow"


def test_a_passing_check_counts_before_plants_passed(tmp_path):
    """Run 5: fix3 (3 passed, check failing, 28 plants) against fix5 (1 passed, check ok, 68 plants)."""
    _round(tmp_path, "fix3", "v3", 3, check_ok=False)
    _round(tmp_path, "fix5", "v5", 1, check_ok=True)
    assert rounds.after(tmp_path, "x", None) == ""
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "fix5"
    _round(tmp_path, "fix6", "v6", 4, check_ok=False)                  # more passed but the check fails: worse
    assert rounds.after(tmp_path, "x", None) != ""
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v5"


def test_a_check_counts_for_a_library_named_below_the_species(tmp_path):
    """24 Dec, run 6: the library is triticum_aestivum_subsp_aestivum; its passing check counts (not another crop's)."""
    f = tmp_path / "check.txt"
    f.write_text("runs/r/library/poaceae/triticum_aestivum_subsp_aestivum: ok\nverdict: FAIL\n")
    assert rounds._check_ok(f, "triticum_aestivum")
    f.write_text("runs/r/library/poaceae/triticum_aestivum_subsp_aestivum: FAIL\nruns/r/library/poaceae/triticum_durum: ok\n")
    assert not rounds._check_ok(f, "triticum_aestivum")
