import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("refresh_mod", ROOT / "sim/library/refresh.py")
rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)


def eq(a, b):
    return [] if a == b else ["differs"]


def setup(tmp_path, monkeypatch, plants=({"i": 0, "h": 1.0}, {"i": 1, "h": 2.0})):
    monkeypatch.setattr(rf, "ROOT", tmp_path)
    lib = tmp_path / "library/fam/sp/v1"; lib.mkdir(parents=True)
    (lib / "plants.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plants))
    (lib / "manifest.yaml").write_text(yaml.safe_dump({
        "variant": "v1", "built_by": "agent", "inputs": {"link": {"path": "memory/sim/sp/link.yaml"}},
        "sampling": {"n": len(plants), "seed": 1}, "build": {"age_days": 100}, "renders": {"cache": "sim/out/r/v1"}}))
    ren = tmp_path / "sim/out/r/v1/plants"; ren.mkdir(parents=True); (ren / "plant_000.png").write_text("old")
    return lib


def fake_build(plants, rc=0):
    def run(argv):
        lib = Path(argv[2]); lib.mkdir(parents=True)
        if rc == 0:
            (lib / "manifest.yaml").write_text("new: manifest\n")
            (lib / "plants.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plants))
            r = Path(argv[argv.index("--renders") + 1]) / "plants"; r.mkdir(parents=True); (r / "plant_000.png").write_text("new")
        run.argv = argv
        return rc, "log"
    return run


def test_same_plants_are_refreshed(tmp_path, monkeypatch):
    lib = setup(tmp_path, monkeypatch)
    b = fake_build([{"i": 0, "h": 1.0}, {"i": 1, "h": 2.0}])
    ok, msg = rf.refresh(lib, b, eq)
    assert ok and "all 2 plants the same" in msg
    assert (lib / "manifest.yaml").read_text() == "new: manifest\n"
    assert (tmp_path / "sim/out/r/v1/plants/plant_000.png").read_text() == "new"
    assert not list(lib.parent.glob(".*.old")) and not list((tmp_path / "sim/out/r").glob(".*"))
    assert b.argv[b.argv.index("--variant") + 1] == "v1" and b.argv[b.argv.index("--seed") + 1] == "1"


def test_different_plants_leave_the_library(tmp_path, monkeypatch):
    lib = setup(tmp_path, monkeypatch)
    ok, msg = rf.refresh(lib, fake_build([{"i": 0, "h": 1.0}, {"i": 1, "h": 9.0}]), eq)
    assert not ok and "plant 1" in msg and "left as it was" in msg
    assert "variant: v1" in (lib / "manifest.yaml").read_text()
    assert (tmp_path / "sim/out/r/v1/plants/plant_000.png").read_text() == "old"
    assert not list(lib.parent.glob(".*.old"))


def test_failed_build_leaves_the_library(tmp_path, monkeypatch):
    lib = setup(tmp_path, monkeypatch)
    ok, msg = rf.refresh(lib, fake_build([], rc=1), eq)
    assert not ok and "build failed" in msg and "variant: v1" in (lib / "manifest.yaml").read_text()


def test_leftover_old_stops(tmp_path, monkeypatch):
    lib = setup(tmp_path, monkeypatch)
    (lib.parent / ".v1.old").mkdir()
    ok, msg = rf.refresh(lib, fake_build([]), eq)
    assert not ok and "did not finish" in msg


def test_refuses_a_folder_holding_other_libraries(tmp_path, monkeypatch):
    lib = setup(tmp_path, monkeypatch)
    inner = lib / "v1b"; inner.mkdir(); (inner / "manifest.yaml").write_text("x: 1\n")
    run = fake_build([{"i": 0, "h": 1.0}, {"i": 1, "h": 2.0}])
    ok, msg = rf.refresh(lib, build_cmd=run, differences=eq)
    assert not ok and "holds other libraries (v1b)" in msg
    assert (inner / "manifest.yaml").exists() and not hasattr(run, "argv")   # nothing built, nothing moved
