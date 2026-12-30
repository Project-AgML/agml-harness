"""Temporary workspaces (workspaces.py): which library is the original and which is not, a save from a copy, and
what the end of the session deletes."""
import json
import shutil

import yaml
from test_versions import FakeHelios, files, lib, make, run_save  # noqa: F401 (lib: a fixture)
from test_plants import root  # noqa: F401

from agml_viewer.workspaces import Workspaces


def copy_to_workspace(root, lib, name="run13"):
    """What workspace.sh does: the run's library copied into runs/viewer-<name>/, its pictures linked, marked
    temporary."""
    ws = root / f"runs/viewer-{name}"
    rel = lib.split("/", 2)[2]                       # library/poaceae/triticum_aestivum
    shutil.copytree(root / lib, ws / rel)
    shutil.copytree(root / "sim/out" / lib, root / "sim/out" / ws.relative_to(root) / rel)
    (ws / "workspace.yaml").write_text(yaml.safe_dump({"temporary": True, "source": "runs/r1"}))
    return ws, ws.relative_to(root).as_posix() + "/" + rel


def test_each_library_says_what_it_is(lib, monkeypatch):
    root, lib = lib
    v, ed, jobs = make(root)
    ws, copy = copy_to_workspace(root, lib)
    e = ed.make(lib, 1, "taller", targets={"plant_height": 1.6})["edit"]
    run_save(v, ed, jobs, v.save(lib, [e], "w", "new", "x"), root, monkeypatch)
    roles = {x["library"]: (x["role"], x["role_label"]) for x in v.plants.libraries()}
    assert roles[lib] == ("original", "Original source")
    assert roles["runs/custom-w/library/poaceae/triticum_aestivum/v1"] == ("version", f"Saved version v1 of w (from {lib})")
    assert roles[copy][0] == "copy" and roles[copy][1].startswith("Temporary copy of runs/r1: deleted at the end")
    assert v.plants.summary(copy)["role"] == "copy"


def test_a_save_from_a_copy_names_the_library_it_was_copied_from(lib, monkeypatch):
    root, lib = lib
    v, ed, jobs = make(root)
    ws, copy = copy_to_workspace(root, lib)
    assert Workspaces(root).source_of(copy) == lib and Workspaces(root).source_of(lib) is None
    e = ed.make(copy, 2, "awnless", forms={"spike.awns": "awnless"})["edit"]
    s = run_save(v, ed, jobs, v.save(copy, [e], "w", "new", "from the copy"), root, monkeypatch)
    new = s["library"]
    man = yaml.safe_load((root / new / "manifest.yaml").read_text())
    assert man["origin"]["library"] == lib and man["derived_from"]["library"] == lib and man["batches_from"] == lib
    assert yaml.safe_load((root / new / "changes.yaml").read_text())["changes"][0]["from"] == lib
    # the end of the session: the copy and this session's edits go, the saved version stays
    before = files(root / lib)
    assert Workspaces(root).end_all() == ["viewer-run13"] and ed.discard_session() == 1
    assert not ws.exists() and not (root / "sim/out/runs/viewer-run13").exists() and not (ed.dir / e).exists()
    assert (root / new / "plants.jsonl").exists() and files(root / lib) == before
    assert [x["role"] for x in v.plants.libraries()].count("copy") == 0


def test_only_marked_workspaces_are_deleted(root):
    keep = root / "runs/viewer-old"
    (keep / "out").mkdir(parents=True)
    (root / "runs/viewer-said-no").mkdir(parents=True)
    (root / "runs/viewer-said-no/workspace.yaml").write_text("temporary: false\n")
    w = Workspaces(root)
    assert w.end_all() == [] and keep.exists() and (root / "runs/viewer-said-no").exists()
    assert w.end(root / "runs/r1") is False and (root / "runs/r1").exists()
    assert w.end(root / "runs/../library") is False


def test_an_edit_from_before_this_session_is_kept(lib):
    root, lib = lib
    _, ed, _ = make(root)
    old = ed.make(lib, 1, "taller", targets={"plant_height": 1.6})["edit"]
    ed.session = []                                    # as if made before the viewer started
    new = ed.make(lib, 2, "taller", targets={"plant_height": 1.7})["edit"]
    assert ed.discard_session() == 1 and (ed.dir / old).exists() and not (ed.dir / new).exists()
    assert json.loads((ed.dir / old / "edit.json").read_text())["plant"] == 1


# ---- opening a workspace from the viewer, and the workshop servers following it

def fake_script(root):
    """workspace.sh without uv or copying: makes runs/viewer-<name>/ with run.yaml and workspace.yaml."""
    calls = []

    class R:
        returncode, stdout, stderr = 0, "", ""

    def run(argv, cwd, **kw):
        calls.append(argv)
        ws = root / f"runs/viewer-{argv[2]}"
        ws.mkdir(parents=True)
        (ws / "run.yaml").write_text("crops: [Triticum aestivum]\n")
        (ws / "workspace.yaml").write_text(yaml.safe_dump({"temporary": True, "source": f"runs/{argv[3]}"}))
        return R()
    return run, calls


def test_open_workspace_makes_a_temporary_copy_and_makes_it_current(root):
    w = Workspaces(root)
    run, calls = fake_script(root)
    assert "a library under runs/" in w.open("library/poaceae/triticum_aestivum/v2", run)["error"]
    r = w.open("runs/r1/library/poaceae/triticum_aestivum", run)
    assert r["ok"] and not r["reused"] and calls[0][2:] == [r["workspace"].removeprefix("runs/viewer-"), "r1"]
    assert r["library"] == r["workspace"] + "/library/poaceae/triticum_aestivum" and w.current() == r["workspace"]
    again = w.open("runs/r1/library/poaceae/triticum_aestivum", run)
    assert again["reused"] and again["workspace"] == r["workspace"] and len(calls) == 1
    assert w.end_all() == [r["workspace"].removeprefix("runs/")] and w.current() is None


def test_the_workshop_servers_follow_the_current_workspace(root, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helios"))
    import current
    monkeypatch.setattr(current, "ROOT", root)
    monkeypatch.setattr(current, "POINTER", root / "sim/out/viewer/workspace.json")
    monkeypatch.setattr(current, "LAUNCH", None)                            # connect.sh: started with none
    monkeypatch.setattr(current, "_set", False)
    monkeypatch.delenv("AGML_RUN_DIR", raising=False)
    assert current.follow() is None
    run, _ = fake_script(root)
    r = Workspaces(root).open("runs/r1/library/poaceae/triticum_aestivum", run)
    assert current.follow() == r["workspace"] and __import__("os").environ["AGML_RUN_DIR"] == r["workspace"]
    Workspaces(root).end_all()
    assert current.follow() is None and "AGML_RUN_DIR" not in __import__("os").environ
