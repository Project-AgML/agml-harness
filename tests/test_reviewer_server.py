"""The reviewer's MCP server: the builder's plant_review call, confined to the run and capped per session."""
from agml_agent import reviewer_server as rs
from agml_agent import runs


def test_plant_review_is_confined_and_capped(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "run.yaml").write_text("id: r\n")
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    monkeypatch.setenv("AGML_RUN_DIR", str(run))
    monkeypatch.setenv("PLANT_REVIEW_MAX", "2")
    monkeypatch.setattr(rs, "CALLS", {"n": 0})
    calls = []
    fake = lambda lib, plants: calls.append((lib, plants)) or {"plants": [{"overall": "possible"}]}
    out = rs.plant_review_impl("try/20261216-1", [1, 2], review=fake)
    assert out["ok"] and out["calls_left"] == 1 and calls == [("runs/r/try/20261216-1", [1, 2])]
    assert "outside this run" in rs.plant_review_impl("../other/try/1", None, review=fake)["error"]
    rs.plant_review_impl("try/x", None, review=fake)
    assert "2 calls per session" in rs.plant_review_impl("try/x", None, review=fake)["error"]
