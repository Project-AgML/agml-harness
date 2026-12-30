import importlib.util
import sys
from pathlib import Path

import pytest

HELIOS = Path(__file__).resolve().parents[1] / "helios"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_t", HELIOS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def ws(tmp_path, monkeypatch):
    w = load("workshop")
    root = tmp_path
    (root / "runs/viewer-a/code").mkdir(parents=True)
    (root / "runs/viewer-a/code/field.py").write_text("print(1)")
    (root / "runs/viewer-a/out").mkdir()
    (root / "runs/viewer-a/out/a.png").write_bytes(b"\x89PNG")
    (root / "runs/r1").mkdir()
    (root / "runs/r1/x.py").write_text("")
    monkeypatch.setattr(w.ht, "ROOT", root)
    started = []
    monkeypatch.setattr(w.ht, "start", lambda kind, argv, out, jobs: started.append((kind, argv, out, jobs)) or
                        {"ok": True, "job_id": "j1"})
    monkeypatch.setenv("AGML_RUN_DIR", "runs/viewer-a")
    monkeypatch.setattr(w.current, "POINTER", root / "sim/out/viewer/workspace.json")   # not the live viewer's
    w.started = started
    return w, root


def test_helios_run_runs_only_workspace_scripts_in_the_viewers_job_folder(ws):
    w, root = ws
    assert w.helios_run("code/field.py", ["--seed", "1; rm -rf /"]) == {"ok": True, "job_id": "j1"}
    [(kind, argv, out, jobs)] = w.started
    assert kind == "workshop" and jobs == w.JOBS and jobs.parts[-3:] == ("out", "viewer", "jobs")
    assert argv[:2] == ["bash", "-c"] and out == str(root / "runs/viewer-a")
    cmd = argv[2]
    assert cmd.startswith(f"cd {root / 'runs/viewer-a'} && PYTHONPATH=") and "'1; rm -rf /'" in cmd   # quoted
    for bad in ("../r1/x.py", str(root / "runs/r1/x.py"), "code/none.py", "out/a.png"):
        assert not w.helios_run(bad)["ok"]
    assert len(w.started) == 1


def test_not_a_workspace(ws, monkeypatch):
    w, _ = ws
    for d in ("runs/r1", "", "runs/viewer-none"):
        monkeypatch.setenv("AGML_RUN_DIR", d)
        assert "not a workspace" in w.helios_run("code/field.py")["error"]
    assert w.started == []


def test_image_view_only_in_the_workspace(ws):
    w, root = ws
    assert not isinstance(w.image_view("../r1/x.py"), w.Image) and not isinstance(w.image_view("code/field.py"), w.Image)
    assert isinstance(w.image_view("out/a.png"), w.Image)


def test_agml_server_uses_the_viewers_job_folder(monkeypatch):
    from agml_agent import helios_tools as ht
    before = ht.JOBS
    try:
        load("agml_server")
        assert ht.JOBS == ht.ROOT / "sim/out/viewer/jobs"
    finally:
        ht.JOBS = before


def test_calls_are_traced_in_the_workspace(ws):
    import json
    w, root = ws
    w.helios_run("code/field.py", ["--n", "3"])
    w.helios_run("../r1/x.py")
    w.image_view("out/a.png")
    rows = [json.loads(x) for x in (root / "runs/viewer-a/traces/workshop.jsonl").read_text().splitlines()]
    assert [(r["tool"], r["result"].get("ok", True)) for r in rows] == [("helios_run", True), ("helios_run", False),
                                                                         ("image_view", True)]
    assert rows[0]["arguments"] == {"script": "code/field.py", "args": ["--n", "3"]} and rows[2]["result"] == {"image": "out/a.png"}


def test_assets_only_from_the_allowed_sites(ws, monkeypatch):
    w, root = ws
    asked = []
    monkeypatch.setattr(w, "_get", lambda url, limit: asked.append(url) or (b"x", url))
    for bad in ("http://dl.polyhaven.org/a.jpg", "https://evil.example/a.jpg", "https://dl.polyhaven.org.evil.com/a.jpg",
                "file:///etc/passwd", "https://polyhaven.com@evil.example/a.jpg"):
        assert "only these sites" in w.asset_fetch(bad)["error"]
        assert "only these sites" in w.asset_browse(bad)["error"]
    assert asked == []
    assert w.site_of("https://api.polyhaven.com/files/x") == "Poly Haven"
    assert w.site_of("https://acg-download.struffelproductions.com/file/x.zip") == "ambientCG"
    # a redirect outside the sites is refused
    import urllib.error
    with pytest.raises(urllib.error.URLError):
        w._Stay().redirect_request(None, None, 302, "", {}, "https://evil.example/x.jpg")


def test_asset_fetch_saves_and_locks(ws, monkeypatch):
    import io
    import json
    import zipfile

    import yaml
    w, root = ws
    jpg = b"\xff\xd8\xff" + b"sky" * 10
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Ground054_2K_Color.jpg", b"\xff\xd8colour")
        z.writestr("Ground054_2K_NormalGL.png", b"\x89PNGnormal")
        z.writestr("Ground054.usda", b"not an image")
        z.writestr("../escape.jpg", b"no")
    files = {"https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/farm.jpg": (jpg, None),
             "https://ambientcg.com/get?file=Ground054_2K-JPG.zip":
                 (buf.getvalue(), "https://acg-download.struffelproductions.com/file/x/Ground054_2K-JPG.zip"),
             "https://dl.polyhaven.org/file/x/readme.txt": (b"text", None)}
    monkeypatch.setattr(w, "_get", lambda url, limit: (files[url][0], files[url][1] or url))
    r = w.asset_fetch("https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/farm.jpg", "sky.jpg", "field sky")
    assert r == {"ok": True, "site": "Poly Haven", "licence": "CC0 1.0", "files": [{"path": "assets/sky.jpg", "bytes": len(jpg)}]}
    r = w.asset_fetch("https://ambientcg.com/get?file=Ground054_2K-JPG.zip", why="ground")
    assert r["ok"] and sorted(f["path"] for f in r["files"]) == ["assets/Ground054_2K-JPG/Ground054_2K_Color.jpg",
                                                                  "assets/Ground054_2K-JPG/Ground054_2K_NormalGL.png"]
    assert not (root / "runs/viewer-a/escape.jpg").exists() and not (root / "runs/viewer-a/assets/escape.jpg").exists()
    assert "only JPG or PNG" in w.asset_fetch("https://dl.polyhaven.org/file/x/readme.txt")["error"]
    lock = yaml.safe_load((root / "runs/viewer-a/assets/lock.yaml").read_text())
    assert [e["file"] for e in lock] == ["assets/sky.jpg", "assets/Ground054_2K-JPG/Ground054_2K_Color.jpg",
                                         "assets/Ground054_2K-JPG/Ground054_2K_NormalGL.png"]
    import hashlib
    assert lock[0]["sha256"] == hashlib.sha256(jpg).hexdigest() and lock[0]["why"] == "field sky"
    assert lock[0]["licence_url"] == "https://polyhaven.com/license" and "downloaded_from" not in lock[0]
    assert lock[1]["site"] == "ambientCG" and lock[1]["downloaded_from"].startswith("https://acg-download.")
    # fetching again replaces the entry, not duplicates it
    w.asset_fetch("https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/farm.jpg", "sky.jpg")
    lock = yaml.safe_load((root / "runs/viewer-a/assets/lock.yaml").read_text())
    assert [e["file"] for e in lock].count("assets/sky.jpg") == 1
    rows = [json.loads(x) for x in (root / "runs/viewer-a/traces/workshop.jsonl").read_text().splitlines()]
    assert [r["tool"] for r in rows] == ["asset_fetch"] * 4


def test_asset_browse_returns_the_catalogue(ws, monkeypatch):
    w, _ = ws
    monkeypatch.setattr(w, "_get", lambda url, limit: (b'{"farm_field": {"name": "Farm Field"}}', url))
    r = w.asset_browse("https://api.polyhaven.com/assets?t=hdris")
    assert r["ok"] and '"Farm Field"' in r["json"] and r["cut"] is False
    monkeypatch.setattr(w, "_get", lambda url, limit: (b"<html>", url))
    assert not w.asset_browse("https://api.polyhaven.com/assets?t=hdris")["ok"]
