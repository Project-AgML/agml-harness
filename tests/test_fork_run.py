"""fork_run: a run as it stood just before one of its sessions (toy runs; no Helios: the library step is skipped)."""
import datetime as dt
import json
import os

import pytest
import yaml

from agml_agent import fork_run as fr

T = dt.datetime(2026, 12, 20, 20, 43, 0).timestamp()


def iso(t):
    return dt.datetime.fromtimestamp(t).isoformat(timespec="milliseconds")


def touch(p, text, t):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    os.utime(p, (t, t))


def trace(*events):
    return "".join(json.dumps(e) + "\n" for e in events)


def test_replay_rebuilds_agent_files_up_to_the_cut():
    ok = {"ok": True}
    t = trace({"ts": iso(T - 300), "tool": "file_write", "args": {"path": "notes/x.md", "content": "a b a"}, "result": ok},
              {"ts": iso(T - 200), "tool": "file_edit", "args": {"path": "runs/src/notes/x.md", "old": "a", "new": "c"},
               "result": ok},
              {"ts": iso(T - 100), "tool": "file_edit", "args": {"path": "notes/x.md", "old": "zz", "new": "q"},
               "result": {"ok": False}},                                       # a refused edit changes nothing
              {"ts": iso(T - 50), "tool": "file_edit", "args": {"path": "notes/y.md", "old": "a", "new": "b"},
               "result": ok},                                                  # no write before it: unknown
              {"ts": iso(T + 10), "tool": "file_write", "args": {"path": "notes/x.md", "content": "later"}, "result": ok})
    files = fr.replay(t, T, "src")
    assert files == {"notes/x.md": "c b a", "notes/y.md": None}


def test_cut_jsonl_and_brief_sentence():
    text = trace({"ts": iso(T - 1)}, {"ts": iso(T + 1)})
    assert [json.loads(x)["ts"] for x in fr.cut_jsonl(text, T).splitlines()] == [iso(T - 1)]
    brief = "a\nb\nTo see which organ a named part is (x), `library_view`\nwith y draws each organ in its own colour.\nc\n"
    assert fr.without_organ_view(brief) == "a\nb\nc\n"
    with pytest.raises(SystemExit):
        fr.without_organ_view("no sentence here\n")
    assert fr._try_time("20261220-205117") > T > fr._try_time("20261220-130532")
    assert fr._try_time("notes") == float("inf")


def src_run(root):
    s = root / "runs/src"
    touch(s / "traces/agent_1_triticum_aestivum_fix4.jsonl", trace({"ts": T, "type": "start"}), T + 900)
    touch(s / "traces/agent_1_triticum_aestivum_fix3.jsonl", trace({"ts": T - 9000}, {
        "ts": T - 8000, "type": "result", "usage": {"cost_usd": 0.7}}), T - 8000)
    touch(s / "traces/check_1_triticum_aestivum_fix4.txt", "PASS", T + 900)
    touch(s / "traces/mcp_config.json", json.dumps({"mcpServers": {"agml": {"env": {"AGML_RUN_DIR": str(s)}}}}), T - 9e4)
    touch(s / "traces/mcp.jsonl", trace(
        {"ts": iso(T - 500), "tool": "file_write", "args": {"path": "notes/w.md", "content": "before"},
         "result": {"ok": True}},
        {"ts": iso(T + 500), "tool": "file_write", "args": {"path": "notes/w.md", "content": "after"},
         "result": {"ok": True}}), T + 900)
    touch(s / "notes/w.md", "after", T + 500)
    touch(s / "logs/builder.md", "# log\n\n## 2026-12-20T14:25\nfix 3\n\n## 2026-12-20T20:48\nfix 4\n", T + 800)
    touch(s / "logs/reviewer.jsonl", trace({"ts": "2026-12-20T20:25:51"}, {"ts": "2026-12-20T23:33:59"}), T + 900)
    rd = s / "memory/sim/triticum_aestivum/rounds"
    touch(rd / "fix3.py", "LINK = {}  # fix3\n", T - 8000)
    touch(rd / "recheck_before_fix4.py", "LINK = {}  # fix2\n", T - 10)
    touch(rd / "fix4.py", "LINK = {}  # fix4\n", T + 900)
    touch(rd / "rounds.yaml", "# reviewed rounds\n" + yaml.safe_dump([
        {"round": "fix3", "ts": "2026-12-20T14:34:22", "build_file": "rounds/fix3.py"},
        {"round": "recheck_before_fix4", "ts": "2026-12-20T20:42:55", "build_file": "rounds/recheck_before_fix4.py"},
        {"round": "fix4", "ts": "2026-12-20T23:33:59", "build_file": "rounds/fix4.py"}]), T + 900)
    touch(s / "memory/sim/triticum_aestivum/foundation.py", "LINK = {}  # fix4\n", T + 800)
    touch(s / "try/20261220-130532/manifest.yaml", "x", T - 9000)
    touch(s / "try/20261220-205117/manifest.yaml", "x", T + 400)
    touch(s / "reports/triticum_aestivum/coverage.md", "later", T + 900)
    touch(s / "run.yaml", yaml.safe_dump({"id": "src"}), T - 9e4)
    touch(root / "scripts/mcp_run/brief/BRIEF.md", "a\nTo see which organ a named part is x\ny draws each organ in its own colour.\nb\n", T)
    return s


def test_fork_is_the_run_before_the_session(tmp_path):
    s = src_run(tmp_path)
    d, left = fr.fork(s, "arm-b", "Triticum aestivum", "fix4", organ_view=False, root=tmp_path)
    assert (d / "notes/w.md").read_text() == "before"                       # replayed from the tool trace
    assert (d / "memory/sim/triticum_aestivum/foundation.py").read_text() == "LINK = {}  # fix2\n"
    rounds = yaml.safe_load((d / "memory/sim/triticum_aestivum/rounds/rounds.yaml").read_text())
    assert [r["round"] for r in rounds] == ["fix3", "recheck_before_fix4"]
    assert not (d / "memory/sim/triticum_aestivum/rounds/fix4.py").exists()
    assert "fix 3" in (d / "logs/builder.md").read_text() and "fix 4" not in (d / "logs/builder.md").read_text()
    assert len((d / "logs/reviewer.jsonl").read_text().splitlines()) == 1
    assert (d / "try/20261220-130532").is_dir() and not (d / "try/20261220-205117").exists()
    assert not (d / "traces/agent_1_triticum_aestivum_fix4.jsonl").exists()   # RESUME=1 starts at fix4
    res = json.loads((d / "traces/agent_1_triticum_aestivum_fix3.jsonl").read_text().splitlines()[-1])
    assert res["usage"] == {"cost_usd": 0, "seeded_cost_usd": 0.7}               # BUDGET counts this run's sessions
    assert "reports/triticum_aestivum/coverage.md" in left
    cfg = json.loads((d / "traces/mcp_config.json").read_text())
    assert cfg["mcpServers"]["agml"]["env"] == {"AGML_RUN_DIR": str(d.resolve()), "AGML_ORGAN_VIEW": "0"}
    assert (d / "docs/BRIEF.md").read_text() == "a\nb\n"
    meta = yaml.safe_load((d / "run.yaml").read_text())
    assert meta["id"] == "arm-b" and meta["forked_from"]["before"] == "fix4" and not meta["forked_from"]["organ_view"]
    with pytest.raises(SystemExit, match="never reused"):
        fr.fork(s, "arm-b", "Triticum aestivum", "fix4", root=tmp_path)


def test_fork_refuses_a_file_it_cannot_restore(tmp_path):
    s = src_run(tmp_path)
    touch(s / "memory/cards/triticum_aestivum/plant_types.yaml", "changed by hand", T + 100)   # not in the trace
    with pytest.raises(SystemExit, match="not restorable: memory/cards"):
        fr.fork(s, "arm-x", "Triticum aestivum", "fix4", root=tmp_path)
    assert not (tmp_path / "runs/arm-x").exists()


def test_a_file_first_written_after_the_cut_is_left_out(tmp_path):
    s = src_run(tmp_path)
    (s / "memory/sim/triticum_aestivum/rounds").rename(tmp_path / "no_rounds")         # before the first round
    touch(s / "traces/mcp.jsonl", trace(
        {"ts": iso(T + 60), "tool": "file_write", "args": {"path": "runs/src/memory/sim/triticum_aestivum/foundation.py",
                                                          "content": "LINK = {}"}, "result": {"ok": True}},
        {"ts": iso(T + 90), "tool": "file_write", "args": {"path": "notes/new.md", "content": "x"},
         "result": {"ok": True}}), T + 900)
    touch(s / "notes/new.md", "x", T + 90)
    (s / "notes/w.md").unlink()
    assert fr.created_after((s / "traces/mcp.jsonl").read_text(), T, "src") == {
        "memory/sim/triticum_aestivum/foundation.py", "notes/new.md"}
    d, _ = fr.fork(s, "arm-g", "Triticum aestivum", "fix4", root=tmp_path)
    assert not (d / "memory/sim/triticum_aestivum/foundation.py").exists()
    assert not (d / "notes/new.md").exists()
