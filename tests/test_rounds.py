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
