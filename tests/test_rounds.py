import json
from pathlib import Path

import yaml

from agml_agent import rounds


def _round(run, label, code, passed, check_ok=True, n=6, wrong=0):
    f = run / "memory/sim/x/foundation.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(code)
    rev = run / f"review_{label}.json"
    rev.write_text(json.dumps({"verdict": "FAIL", "plants": [{"kind": "library", "answer": {"overall": "unusual" if i < passed else "wrong" if i >= n - wrong else "doubtful"}}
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
    _round(tmp_path, "fix2", "v3", 2, check_ok=False)                 # worse: the later of the equal two is back
    assert rounds.after(tmp_path, "x", None) != "" and (tmp_path / "memory/sim/x/foundation.py").read_text() == "v2"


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


def test_plants_passed_count_before_a_passing_check(tmp_path):
    """29 Dec: the reviewer ranks before the library check. fix3 (1 passed, check ok) against fix4 (3 passed, check
    failing): fix4 is best; a check only splits rounds the reviewer graded the same."""
    _round(tmp_path, "fix3", "v3", 1, check_ok=True)
    _round(tmp_path, "fix4", "v4", 3, check_ok=False)
    assert rounds.after(tmp_path, "x", None) == ""
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "fix4"
    _round(tmp_path, "fix5", "v5", 3, check_ok=True)                   # as many passed and the check ok: better
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "fix5"
    _round(tmp_path, "fix6", "v6", 2, check_ok=True)                   # fewer passed, check ok: worse
    assert rounds.after(tmp_path, "x", None) != ""
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v5"


def test_a_passing_review_counts_before_a_passing_check():
    """Run 13: fix3 (check ok, review FAIL, 10 passed) against fix4 (check failing, review PASS, 8 passed)."""
    fix3 = {"round": "fix3", "check_ok": True, "verdict": "FAIL", "passed": 10}
    fix4 = {"round": "fix4", "check_ok": False, "verdict": "PASS", "passed": 8}
    fix6 = {"round": "fix6", "check_ok": False, "verdict": "FAIL", "passed": 7}
    assert rounds.best([fix3, fix4, fix6])["round"] == "fix4"


def test_a_check_counts_for_a_library_named_below_the_species(tmp_path):
    """24 Dec, run 6: the library is triticum_aestivum_subsp_aestivum; its passing check counts (not another crop's)."""
    f = tmp_path / "check.txt"
    f.write_text("runs/r/library/poaceae/triticum_aestivum_subsp_aestivum: ok\nverdict: FAIL\n")
    assert rounds._check_ok(f, "triticum_aestivum")
    f.write_text("runs/r/library/poaceae/triticum_aestivum_subsp_aestivum: FAIL\nruns/r/library/poaceae/triticum_durum: ok\n")
    assert not rounds._check_ok(f, "triticum_aestivum")


def test_equal_rounds_the_later_is_best_unless_it_has_more_plants_judged_wrong(tmp_path):
    """25 Dec, run 6: fix1 and fix2 both passed the check with 0 of 12; fix1 (one plant wrong) stayed best."""
    _round(tmp_path, "fix1", "v1", 0, wrong=1)
    r2 = _round(tmp_path, "fix2", "v2", 0)
    assert r2["wrong"] == 0 and rounds.best(rounds.load(tmp_path, "x"))["round"] == "fix2"
    _round(tmp_path, "fix3", "v3", 0)                                  # equal to fix2: the later
    assert rounds.best(rounds.load(tmp_path, "x"))["round"] == "fix3"
    _round(tmp_path, "fix4", "v4", 0, wrong=2)                         # more wrong: worse, fix3's file back
    assert rounds.after(tmp_path, "x", None) != "" and (tmp_path / "memory/sim/x/foundation.py").read_text() == "v3"
    assert "2 judged wrong" in rounds.describe(rounds.load(tmp_path, "x")[-1])


def test_at_the_end_the_best_build_file_is_put_back_after_a_round_the_budget_cut_short(tmp_path):
    """25 Dec: the run's library is the best round's, also when the last round was stopped by the budget."""
    _round(tmp_path, "fix1", "v1", 1)
    _session(tmp_path, "fix2", "budget")
    _round(tmp_path, "fix2", "v2", 0)
    assert rounds.after(tmp_path, "x", None).startswith("Round fix2 was stopped")   # the builder carries on
    assert (tmp_path / "memory/sim/x/foundation.py").read_text() == "v2"
    note = rounds.final(tmp_path, "x", None)
    assert "fix1" in note and (tmp_path / "memory/sim/x/foundation.py").read_text() == "v1"
    assert rounds.final(tmp_path, "x", None) == ""                     # already in place: nothing to do


def test_equal_rounds_go_to_fewer_checklist_items_open():
    a = {"round": "grow", "check_ok": True, "passed": 11, "wrong": 0, "checklist": {"open": 21}}
    b = {"round": "fix1", "check_ok": True, "passed": 11, "wrong": 0, "checklist": {"open": 25}}
    c = {"round": "fix2", "check_ok": True, "passed": 10, "wrong": 0, "checklist": {"open": 3}}
    assert rounds.best([a, b, c])["round"] == "grow"      # more open items or fewer passed plants: not better
    assert rounds.best([a, dict(b, checklist={"open": 9})])["round"] == "fix1"


def test_passing_rounds_go_to_more_possible_then_better_against_the_standard_before_open_items():
    """26 Dec, run 7's figures: all 12 of 12 passed, check ok, none wrong. The open count kept fix 2; Earl chose fix 5."""
    def r(label, possible, better, worse, open_):
        return {"round": label, "check_ok": True, "passed": 12, "wrong": 0, "possible": possible,
                "versus_standard": better - worse, "checklist": {"open": open_}}
    rs = [r("fix2", 7, 2, 4, 20), r("fix3", 7, 1, 5, 21), r("fix4", 9, 3, 2, 25), r("fix5", 11, 3, 1, 23)]
    assert rounds.best(rs)["round"] == "fix5"
    assert rounds.best(rs[:3])["round"] == "fix4"                      # more possible beats fewer open items
    assert rounds.best([r("a", 9, 3, 1, 30), r("b", 9, 2, 2, 5)])["round"] == "a"   # then the standard
    assert rounds.best([r("a", 9, 3, 1, 30), r("b", 9, 3, 1, 5)])["round"] == "b"   # then open items


def test_a_round_records_its_possible_count_and_standard_comparison(tmp_path):
    rev = tmp_path / "review.json"
    rev.write_text(json.dumps({"verdict": "PASS", "versus_standard": {"better": 3, "same": 8, "worse": 1},
                               "plants": [{"kind": "library", "answer": {"overall": o}} for o in
                                          ["possible", "possible", "unusual", "wrong"]]
                               + [{"kind": "test_middle", "answer": {"overall": "possible"}}]}))
    g = rounds.grades(rev)
    assert (g["passed"], g["possible"], g["wrong"], g["reviewed"], g["versus_standard"]) == (3, 2, 1, 4, 2)
    rec = rounds.record(tmp_path, "x", "grow", None, rev, None)
    assert rec["possible"] == 2 and rec["versus_standard"] == 2
    assert "2 graded possible" in rounds.describe(rec) and "+2" in rounds.describe(rec)


def test_a_passing_review_counts_before_plants_passed():
    """26 Dec, run 8b: grow (12 of 12, FAIL on a leaf angle form) against fix 3 (9 of 12, PASS): fix 3 is best."""
    def r(name, passed, verdict):
        return {"round": name, "check_ok": True, "passed": passed, "reviewed": 12, "wrong": 0, "possible": 2,
                "versus_standard": -11, "verdict": verdict, "checklist": {"open": 20}}
    rs = [r("grow", 12, "FAIL"), r("fix1", 10, "FAIL"), r("fix3", 9, "PASS")]
    assert rounds.best(rs)["round"] == "fix3"
    assert rounds.best(rs + [r("fix4", 11, "PASS")])["round"] == "fix4"     # among passing rounds, plants passed
