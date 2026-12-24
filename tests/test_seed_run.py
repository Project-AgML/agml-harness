"""seed_run: a new run from an earlier run's checked types, card and Helios map, starting at grow."""
import datetime as dt
import json

import pytest
import yaml

from agml_agent import seed_run as sr

S = "triticum_aestivum"


def _src(tmp_path, study_ok=True):
    src = tmp_path / "runs" / "old"
    t = src / "traces"; t.mkdir(parents=True)
    (src / "cards/crops/poaceae").mkdir(parents=True); (src / f"cards/crops/poaceae/{S}.yaml").write_text("card")
    (src / f"memory/cards/{S}").mkdir(parents=True); (src / f"memory/cards/{S}/plant_types.yaml").write_text("types")
    (src / f"memory/sim/{S}").mkdir(parents=True); (src / f"memory/sim/{S}/helios_map.yaml").write_text("map")
    (src / f"memory/sim/{S}/foundation.py").write_text("the 18 Dec build file")
    (t / f"helios_model_{S}.txt").write_text("wheat\n")
    end = dt.datetime(2026, 12, 18, 18, 0, 3).timestamp()
    for k, cost in (("types", 0.07), ("read", 0.4), ("study", 0.14), ("grow", 1.2)):
        (t / f"agent_1_{S}_{k}.jsonl").write_text(
            json.dumps({"ts": end - 100, "type": "start"}) + "\n"
            + json.dumps({"ts": end, "type": "result", "usage": {"cost_usd": cost}}) + "\n")
        (t / f"check_1_{S}_{k}.txt").write_text("verdict: PASS" if (k != "study" or study_ok) else "verdict: FAIL")
    (t / "mcp_config.json").write_text(json.dumps({"env": {"AGML_RUN_DIR": str(src.resolve())}}))
    (src / "logs").mkdir()
    (src / "logs/builder.md").write_text("## 2026-12-18T17:58\nstudy map\n## 2026-12-18T18:00\nstudy more\n"
                                         "## 2026-12-18T18:29\ngrow: foundation written\n")
    (src / "logs/reader.md").write_text("## 2026-12-18T17:40\ntypes\n## 2026-12-18T19:04\nanswers to the builder\n")
    return src


def _new(root):
    def new(run_id, start, crops, agent="", notes=""):
        d = root / "runs" / run_id
        for s in ("traces", "memory"):          # like runs.new: no logs/ yet
            (d / s).mkdir(parents=True)
        (d / "run.yaml").write_text(yaml.safe_dump({"id": run_id, "notes": notes}))
        return d
    return new


def test_seeds_the_checked_work_and_nothing_from_grow(tmp_path):
    src = _src(tmp_path)
    d = sr.seed(src, "new", "Triticum aestivum", root=tmp_path, new=_new(tmp_path))
    assert (d / f"cards/crops/poaceae/{S}.yaml").read_text() == "card"
    assert (d / f"memory/cards/{S}/plant_types.yaml").exists() and (d / f"memory/sim/{S}/helios_map.yaml").exists()
    assert not (d / f"memory/sim/{S}/foundation.py").exists()                 # no build file from the old run
    assert not (d / f"traces/agent_1_{S}_grow.jsonl").exists()
    assert (d / f"traces/helios_model_{S}.txt").read_text() == "wheat\n"
    for k in sr.SESSIONS:                                                     # RESUME=1 skips these
        assert "PASS" in (d / f"traces/check_1_{S}_{k}.txt").read_text()
        res = [json.loads(x) for x in (d / f"traces/agent_1_{S}_{k}.jsonl").read_text().splitlines()][-1]
        assert res["usage"]["cost_usd"] == 0 and res["usage"]["seeded_cost_usd"] > 0 and res["seeded_from"] == "old"
    b = (d / "logs/builder.md").read_text()
    assert "study map" in b and "study more" in b and "grow" not in b
    r = (d / "logs/reader.md").read_text()
    assert "types" in r and "answers to the builder" not in r
    assert str(d.resolve()) in (d / "traces/mcp_config.json").read_text() and "old" not in (d / "traces/mcp_config.json").read_text()
    assert yaml.safe_load((d / "run.yaml").read_text())["seeded_from"]["run"] == "old"


def test_refuses_a_source_whose_study_did_not_pass(tmp_path):
    with pytest.raises(SystemExit, match="study session did not pass"):
        sr.seed(_src(tmp_path, study_ok=False), "new", "Triticum aestivum", root=tmp_path, new=_new(tmp_path))


def test_seeds_the_readers_work_only_for_a_new_study(tmp_path):
    """24 Dec: Helios gained the wheat ear's awn_length, so run 6 keeps run 5's types and card and studies again."""
    src = _src(tmp_path)
    (src / "cards/crops/poaceae/triticum_aestivum_subsp_aestivum.yaml").write_text("the card")
    d = sr.seed(src, "new", "Triticum aestivum", root=tmp_path, new=_new(tmp_path), sessions=("types", "read"))
    assert (d / "cards/crops/poaceae/triticum_aestivum_subsp_aestivum.yaml").read_text() == "the card"
    assert (d / f"memory/cards/{S}/plant_types.yaml").exists()
    assert not (d / f"memory/sim/{S}/helios_map.yaml").exists() and not (d / f"traces/helios_model_{S}.txt").exists()
    assert not (d / f"traces/agent_1_{S}_study.jsonl").exists() and not (d / f"traces/check_1_{S}_study.txt").exists()
    assert "grow" not in (d / "logs/builder.md").read_text()          # (the fixture's sessions all end together)
    with pytest.raises(SystemExit):
        sr.seed(src, "new2", "Triticum aestivum", root=tmp_path, new=_new(tmp_path), sessions=("read",))
