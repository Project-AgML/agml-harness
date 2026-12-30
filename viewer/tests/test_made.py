import asyncio
import json

import pytest
from mcp import Client
from starlette.testclient import TestClient

from agml_viewer.display import build_server
from agml_viewer.made import Made
from agml_viewer.panels import ViewState


@pytest.fixture
def root(tmp_path):
    ws = tmp_path / "runs/viewer-a/out"
    ws.mkdir(parents=True)
    (ws / "p6.glb").write_bytes(b"glTF")
    (ws / "p6.json").write_text(json.dumps({"label": "plant 6", "height": 0.8}))
    (ws / "p9.glb").write_bytes(b"glTF")
    (tmp_path / "runs/r1").mkdir(parents=True)
    (tmp_path / "runs/r1/x.glb").write_bytes(b"glTF")               # a run's file: not a workspace
    (ws / "field.json").write_text(json.dumps({
        "plants": [{"mesh": "p6.glb", "label": "plant 6"}, {"mesh": "runs/viewer-a/out/p9.glb"}],
        "layout": [[0.01, 0.1, 30, 0], [0.03, 0.1, 200, 1], [0.05, 0.3, 0, 0]],
        "plot": {"length": 2, "width": 1}, "notes": "row spacing given by the user"}))
    return tmp_path


def test_meshes_only_from_a_workspace(root):
    m = Made(root)
    assert m.mesh("runs/viewer-a/out/p6.glb") == {"ok": True, "path": "runs/viewer-a/out/p6.glb",
                                                  "meta": {"label": "plant 6", "height": 0.8}}
    for bad in ("runs/r1/x.glb", "runs/viewer-a/out/field.json", "runs/viewer-a/../r1/x.glb", "/etc/passwd", "", None):
        assert not m.mesh(bad)["ok"]


def test_a_field_is_checked(root):
    f = Made(root).field("runs/viewer-a/out/field.json")
    assert f["ok"] and [x["mesh"] for x in f["plants"]] == ["runs/viewer-a/out/p6.glb", "runs/viewer-a/out/p9.glb"]
    assert f["plants"][1]["label"] == "p9" and f["counts"] == [2, 1] and f["plot"] == {"length": 2.0, "width": 1.0}
    bad = {"layout": [[0, 0, 0, 2]], "plot": {"length": 0, "width": 1}, "plants": [{"mesh": "../../r1/x.glb"}]}
    good = json.loads((root / "runs/viewer-a/out/field.json").read_text())
    for k, v in bad.items():
        (root / "runs/viewer-a/out/bad.json").write_text(json.dumps({**good, k: v}))
        r = Made(root).field("runs/viewer-a/out/bad.json")
        assert not r["ok"] and r["error"].startswith(k), (k, r)


def test_tools_and_routes(root):
    from mcp.server.mcpserver import MCPServer
    from test_app import BASE, model
    from agml_viewer.app import create_app
    view = ViewState()
    server = build_server(view, root / "kb", root)

    async def go():
        async with Client(server) as c:
            a = json.loads((await c.call_tool("show_meshes", {"title": "growth", "meshes": [
                {"src": "runs/viewer-a/out/p6.glb", "caption": "BBCH 1"}]})).content[0].text)
            b = json.loads((await c.call_tool("show_field", {"path": "runs/viewer-a/out/field.json"})).content[0].text)
            c_ = json.loads((await c.call_tool("show_meshes", {"title": "x", "meshes": [{"src": "runs/r1/x.glb", "caption": ""}]})).content[0].text)
            return a, b, c_
    a, b, c_ = asyncio.run(go())
    assert a["ok"] and b["ok"] and b["kinds"] == [2, 1] and not c_["ok"]
    assert view.panels[0]["meshes"] == [{"path": "runs/viewer-a/out/p6.glb", "label": "BBCH 1"}]
    assert view.panels[1] == {"id": "p2", "type": "field3d", "title": "Field out: 2 x 1 m, 3 plants",
                              "field": "runs/viewer-a/out/field.json"}
    web = TestClient(create_app(kb_root=root / "kb", models=[model("a")], agml=MCPServer("agml"), root=root),
                     base_url=BASE)
    s = web.get("/api/plant3d", params={"made": "runs/viewer-a/out/p6.glb"}).json()
    assert s["state"] == "ready" and s["meta"]["height"] == 0.8 and s["meta"]["matches_record"]
    assert web.get("/api/mesh", params={"made": "runs/viewer-a/out/p6.glb"}).content == b"glTF"
    assert web.get("/api/mesh", params={"made": "runs/r1/x.glb"}).status_code == 404
    assert web.get("/api/field", params={"path": "runs/viewer-a/out/field.json"}).json()["counts"] == [2, 1]


def test_a_field_scene_is_checked(root):
    ws = root / "runs/viewer-a"
    (ws / "assets").mkdir()
    (ws / "assets/sky.jpg").write_bytes(b"\xff\xd8")
    (ws / "assets/soil.png").write_bytes(b"\x89PNG")
    good = json.loads((ws / "out/field.json").read_text())
    scene = {"sky": {"image": "../assets/sky.jpg"}, "ground": {"image": "runs/viewer-a/assets/soil.png", "tile": 2},
             "sun": {"elevation": 35, "azimuth": 200, "intensity": 2.6, "color": "#fff1dc"}, "ambient": 0.9,
             "shadows": True, "haze": {"near": 40, "far": 400}, "start": {"x": -1, "z": 0.5, "height": 1, "walk": True}}
    (ws / "out/s.json").write_text(json.dumps({**good, "scene": scene}))
    f = Made(root).field("runs/viewer-a/out/s.json")
    assert f["ok"], f
    assert f["scene"]["sky"] == {"image": "runs/viewer-a/assets/sky.jpg"}
    assert f["scene"]["ground"] == {"image": "runs/viewer-a/assets/soil.png", "tile": 2.0}
    assert f["scene"]["shadows"] is True and f["scene"]["start"]["walk"] is True
    assert Made(root).field("runs/viewer-a/out/field.json")["scene"] == {}
    for bad, says in [({"sky": {"image": "/etc/passwd"}}, "scene.sky.image"),
                      ({"sky": {"image": "../../r1/x.jpg"}}, "scene.sky.image"),
                      ({"ground": {"image": "../out/p6.glb"}}, "scene.ground.image"),
                      ({"sun": {"elevation": 120}}, "scene.sun.elevation"),
                      ({"sun": {"colour": "#ffffff"}}, "scene.sun: unknown"),
                      ({"sky": {"color": "red"}}, "scene.sky.color"),
                      ({"shadows": "yes"}, "scene.shadows"),
                      ({"haze": {"near": 50, "far": 10}}, "scene.haze"),
                      ({"weather": "rain"}, "scene: unknown"),
                      ({"start": {"walk": 1}}, "scene.start.walk")]:
        (ws / "out/bad.json").write_text(json.dumps({**good, "scene": bad}))
        r = Made(root).field("runs/viewer-a/out/bad.json")
        assert not r["ok"] and r["error"].startswith(says), (bad, r)
    assert Made(root).image("runs/viewer-a/assets/sky.jpg") == ws / "assets/sky.jpg"
    from mcp.server.mcpserver import MCPServer
    from test_app import BASE, model
    from agml_viewer.app import create_app
    web = TestClient(create_app(kb_root=root / "kb", models=[model("a")], agml=MCPServer("agml"), root=root),
                     base_url=BASE)
    assert web.get("/api/asset", params={"path": "runs/viewer-a/assets/sky.jpg"}).content == b"\xff\xd8"
    for bad in ("runs/viewer-a/out/p6.glb", "runs/viewer-a/../r1/x.glb", "/etc/passwd"):
        assert web.get("/api/asset", params={"path": bad}).status_code == 404
    assert Made(root).image("runs/viewer-a/out/p6.glb") is None
