"""Helios's own drawing of 3D panels: reading GLBs back into Helios's frame, the camera options, and which files a
panel's picture is made from (the Helios job itself is not started here)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helios"))
import glb  # noqa: E402
import helios_view  # noqa: E402

from agml_viewer import helios_pictures as hp

QUAD = [[0, 0, 0], [1, 0, 0], [1, 0, 2], [0, 0, 2]]


def test_read_gives_back_what_write_was_given(tmp_path):
    tex = tmp_path / "leaf.png"
    Image.new("RGBA", (4, 4), (10, 200, 30, 255)).save(tex)
    groups = [{"organ": "stem", "vertices": QUAD, "counts": [4], "colors": [[0.2, 0.5, 0.1]]},
              {"organ": "leaf", "vertices": QUAD, "counts": [4], "colors": [[0.3, 0.6, 0.2]], "texture": tex,
               "mask": True, "uv": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
    glb.write(tmp_path / "p.glb", groups)
    parts = {p["organ"]: p for p in glb.read(tmp_path / "p.glb")}
    assert set(parts) == {"stem", "leaf"}
    assert np.allclose(parts["stem"]["vertices"], QUAD, atol=1e-6)            # z up again, metres
    assert parts["stem"]["faces"].shape == (2, 3) and parts["stem"]["texture"] is None
    assert np.allclose(parts["stem"]["colors"], [[0.2, 0.5, 0.1]] * 4, atol=2e-3)   # display values, as Helios keeps
    leaf = parts["leaf"]
    assert leaf["mask"] and leaf["texture"][:4] == b"\x89PNG"
    assert np.allclose(leaf["uv"], [[0, 0], [1, 0], [1, 1], [0, 1]], atol=1e-6)     # Helios's v, running up


def test_place_puts_files_side_by_side_like_the_panel(tmp_path):
    for n in ("a", "b"):
        glb.write(tmp_path / f"{n}.glb", [{"organ": "stem", "vertices": QUAD, "counts": [4], "colors": [[0, 1, 0]]}])
    (_, dx0), (_, dx1) = helios_view.place([tmp_path / "a.glb", tmp_path / "b.glb"])
    assert dx0 == 0 and dx1 == pytest.approx(1.12)        # width 1 plus a 12 % gap, as plant3d.js lays them out


def test_viewer_frame_to_helios_frame():
    assert helios_view.to_helios(1, 2, 3) == (1, -3, 2)   # y up to z up, the inverse of glb.write's turn


def test_camera_args():
    assert hp.camera_args(None) == ["--size", "1200x900"]
    args = hp.camera_args({"position": [1, 1, 1], "target": [0, 0.5, 0], "fov": 35, "aspect": 2})
    assert args[:2] == ["--camera", "1.0000,1.0000,1.0000,0.0000,0.5000,0.0000"] and args[-1] == "2160x720"            # aspect 2 drawn 3 wide: the picture panel crops it
    for bad in ({"position": [1, 1], "target": [0, 0, 0]}, {"position": [0, 0, 0], "target": [0, 0, 0]},
                {"position": [1, 1, 1], "target": [0, 0, 0], "fov": 500}, {"position": ["x", 1, 1], "target": [0, 0, 0]},
                {"position": [float("nan"), 1, 1], "target": [0, 0, 0]}):
        assert isinstance(hp.camera_args(bad), str)


class FakePlants:
    def __init__(self, root):
        self.root = root

    def state(self, lib, i, stage=None):
        return {"state": "ready" if i < 2 else "building"}

    def mesh(self, lib, i, stage=None):
        return self.root / f"plant_{i}.glb"


class FakeEdits:
    def state(self, e):
        return {"state": "ready"}

    def mesh(self, e):
        return Path(f"/edits/{e}.glb")


def pictures(tmp_path, start=None, popen=None):
    return hp.HeliosPictures(FakePlants(tmp_path), FakeEdits(), root=tmp_path, start=start or (lambda *a: {"ok": False}),
                             jobs=tmp_path / "jobs", popen=popen or (lambda *a, **k: None))


def test_files_of_a_panel(tmp_path):
    h = pictures(tmp_path)
    assert h.files({"type": "plants3d", "library": "L", "plants": [0, 1], "edits": ["e1"]}) == \
        [tmp_path / "plant_0.glb", tmp_path / "plant_1.glb", Path("/edits/e1.glb")]
    assert "not ready" in h.files({"type": "plants3d", "library": "L", "plants": [0, 5]})
    assert "3D panels" in h.files({"type": "images"})


def test_picture_runs_one_helios_job_in_the_viewers_job_folder(tmp_path):
    asked = []
    h = pictures(tmp_path, start=lambda kind, argv, out, jobs: asked.append((kind, argv, jobs)) or
                 {"ok": False, "error": "busy"})
    r = h.picture({"type": "plants3d", "id": "p3", "library": "L", "plants": [0]}, None)
    assert r == {"ok": False, "error": "busy"}
    kind, argv, jobs = asked[0]
    assert kind == "helios-picture" and jobs == tmp_path / "jobs"
    assert argv[1].endswith("viewer/helios/helios_view.py") and argv[2] == str(tmp_path / "plant_0.glb")
    out = argv[argv.index("--png") + 1]
    assert out.startswith(str(tmp_path / "sim/out/viewer/helios/")) and out.endswith("-p3.png")
    assert "--exact" not in argv
    h.picture({"type": "plants3d", "id": "p3", "library": "L", "plants": [0]}, None, exact=True)
    assert asked[1][1][-1] == "--exact"


def test_window_opens_one_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")

    class Proc:
        def poll(self):
            return None                                   # still open

    calls = []
    h = pictures(tmp_path, popen=lambda argv, **k: calls.append(argv) or Proc())
    spec = {"type": "plants3d", "library": "L", "plants": [0]}
    assert h.window(spec)["ok"] and calls[0][-1] == "--window"
    assert "already open" in h.window(spec)["error"] and len(calls) == 1
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    h.window_proc = None
    assert "no DISPLAY" in h.window(spec)["error"]


def test_a_field_picture_gets_the_checked_field_with_full_paths(tmp_path):
    import json
    ws = tmp_path / "runs/viewer-a"
    (ws / "out").mkdir(parents=True)
    (ws / "assets").mkdir()
    (ws / "out/p6.glb").write_bytes(b"glTF")
    (ws / "assets/sky.jpg").write_bytes(b"\xff\xd8")
    (ws / "out/field.json").write_text(json.dumps({
        "plants": [{"mesh": "p6.glb"}], "layout": [[0, 0, 0, 0], [1, 0, 90, 0]], "plot": {"length": 2, "width": 1},
        "scene": {"sky": {"image": "../assets/sky.jpg"}, "shadows": True}}))
    asked = []
    h = pictures(tmp_path, start=lambda kind, argv, out, jobs: asked.append(argv) or {"ok": False, "error": "busy"})
    spec = {"type": "field3d", "id": "p2", "field": "runs/viewer-a/out/field.json"}
    cam = {"position": [-1, 1, 0.5], "target": [1, 0.5, 0.5], "fov": 50, "aspect": 2}
    assert "needs the panel's camera" in h.picture(spec, None)["error"]
    h.picture(spec, cam)
    argv = asked[0]
    side = Path(argv[argv.index("--field") + 1])
    f = json.loads(side.read_text())
    assert f["plants"][0]["mesh"] == str(ws / "out/p6.glb") and f["scene"]["sky"]["image"] == str(ws / "assets/sky.jpg")
    assert f["scene"]["shadows"] is True and "--camera" in argv
    assert "no .json" in h.picture({"type": "field3d", "field": "runs/r1/f.json"}, cam)["error"]


def test_field_spots_the_camera_sees_nearest_first():
    layout = [[x, 0.0, 0, 0] for x in (1, 2, 3, 10)] + [[-5, 0.0, 0, 0]]       # one behind the camera
    seen, far = helios_view.seen(layout, [0, 1, 0, 1, 0.5, 0], 50, 1.5, 1.0, [100], 10**6, 3)
    assert [s[0] for s in seen] == [1, 2, 3] and [s[0] for s in far] == [10]       # past the plant limit: a cut-out
    # plants right beside or behind the camera are not drawn (they used to fill the whole budget in a dense field)
    near = [[0.1 * i, 0.1 * j, 0, 0] for i in range(-5, 6) for j in range(-5, 6)]
    seen, _ = helios_view.seen(near + [[4.0, 0.0, 0, 0]], [0, 1.2, 0, 1, 1.0, 0], 50, 1.7, 1.0, [100], 10**6, 1000)
    assert [4.0, 0.0, 0, 0] in seen and all(s[0] > -0.35 for s in seen)
    assert not any(abs(s[1]) >= 0.5 and s[0] <= 0 for s in seen)
    # the triangle budget stops the nearest-first fill
    seen, far = helios_view.seen(layout, [0, 1, 0, 1, 0.5, 0], 50, 1.5, 1.0, [100], 250, 10)
    assert [s[0] for s in seen] == [1, 2] and [s[0] for s in far] == [3, 10]       # the rest in view: cut-outs
    v = np.array([[1.0, 0.0, 0.5]])                       # a vertex 1 m along Helios x
    out = helios_view.turned(v, 90, 2.0, 3.0)              # turned 90 degrees, set at viewer (x 2, z 3)
    assert np.allclose(out, [[2.0, 1.0 - 3.0, 0.5]])      # three.js rotateY(90): x -> -z (Helios +y), then (2, -3)
