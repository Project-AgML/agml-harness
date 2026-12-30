import base64
import hashlib
import json
import re

import pytest
from conftest import PAGE
from mcp.server.mcpserver import MCPServer
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from agml_viewer.app import agml_server, create_app
from agml_viewer.chat import Call, Turn

BASE = "http://127.0.0.1:8504"
ORIGIN = {"origin": BASE, "host": "127.0.0.1:8504"}


class Scripted:
    """A model that opens a panel, then answers."""

    def __init__(self, cfg, system, tools, log):
        self.names, self.n = [t["name"] for t in tools], 0

    def add_user(self, text): pass

    def add_results(self, calls, results): pass

    async def turn(self, emit):
        self.n += 1
        usage = {"prompt": 1, "cached": 0, "output": 1}
        if self.n == 1:
            return Turn([Call("c1", "show_markdown", {"title": "Hi", "text": "x"})], "tools", usage)
        emit({"kind": "text", "text": "do"})
        emit({"kind": "text", "text": "ne"})
        return Turn([], "done", usage)


def model(i, missing=None):
    return {"id": i, "label": i, "api": "scripted", "model": i, "missing": missing}


@pytest.fixture
def client(kb_root, repo):
    agml = MCPServer("agml")

    @agml.tool()
    def kb_search(query: str) -> list: return []

    @agml.tool()
    def papers_add(name: str) -> dict: return {}

    app = create_app(kb_root=kb_root, models=[model("a"), model("b"), model("c", "KEY is not set")], agml=agml,
                     providers={"scripted": Scripted}, root=repo)
    with TestClient(app, base_url=BASE) as c:
        yield c


def until(ws, done):
    out = []
    while not out or not done(out[-1]):
        out.append(ws.receive_json())
    return out


def idle(m): return m["type"] == "busy" and not m["busy"]


def test_page_and_files(client):
    r = client.get("/")
    assert r.status_code == 200 and "default-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/web/app.js").status_code == 200
    assert client.get("/web/app.js").headers["cache-control"] == "no-cache"
    p = client.get("/api/kb/page", params={"url": PAGE, "quote": ["resistant", "pustules"]}).json()
    assert p["highlights"] == 2
    assert client.get("/api/kb/page", params={"url": "x"}).status_code == 404
    assert client.get("/api/image", params={"path": "sim/out/plant.png"}).content == b"png"
    assert client.get("/api/image", params={"path": "secret.png"}).status_code == 404


def test_only_the_pages_own_import_map_may_run_inline(client):
    r = client.get("/")
    [inline] = re.findall(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", r.text, re.S)
    sha = base64.b64encode(hashlib.sha256(inline.encode()).digest()).decode()
    assert f"script-src 'self' 'sha256-{sha}'" in r.headers["content-security-policy"]
    for url in json.loads(inline)["imports"].values():
        assert client.get(url + ("loaders/GLTFLoader.js" if url.endswith("/") else "")).status_code == 200


def test_libraries_and_meshes(client, repo):
    lib = "library/poaceae/triticum_aestivum/v1"
    (repo / lib).mkdir(parents=True)
    (repo / lib / "manifest.yaml").write_text("variant: v1")
    row = json.dumps({"i": 0, "group": "g", "measured": {"plant_height": 1}})
    (repo / lib / "plants.jsonl").write_text(row + "\n")
    assert client.get("/api/library", params={"library": lib}).json()["rows"][0]["measured"] == {"plant_height": 1}
    assert client.get("/api/library", params={"library": "sim"}).status_code == 404
    q = {"library": lib, "plant": 0}
    assert client.get("/api/plant3d", params=q).json()["state"] == "missing"
    assert client.get("/api/mesh", params=q).status_code == 404
    assert client.get("/api/plant3d", params={"library": lib, "plant": "x"}).json()["state"] == "failed"
    out = repo / "sim/out/viewer/meshes" / lib
    out.mkdir(parents=True)
    (out / "plant_000.glb").write_bytes(b"glTF")
    (out / "plant_000.json").write_text(json.dumps({"record_sha256": hashlib.sha256(row.encode()).hexdigest()}))
    assert client.get("/api/plant3d", params=q).json()["state"] == "ready"
    assert client.get("/api/mesh", params=q).content == b"glTF"
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_json({"type": "show_plants", "library": lib, "plants": [0]})
        assert ws.receive_json()["view"]["panels"][0]["type"] == "plants3d"


def test_other_sites_are_refused(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    for origin in ("http://evil.example", "http://127.0.0.1:9999", "null"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={**ORIGIN, "origin": origin}) as ws:
                ws.receive_json()


def test_chat_changes_the_view_and_is_logged(client, repo):
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["model"] == "a" and hello["view"]["panels"] == []
        ws.send_json({"type": "send", "text": "open something"})
        msgs = until(ws, idle)
    assert [m["view"]["panels"][0]["title"] for m in msgs if m["type"] == "view"] == ["Hi"]
    assert [m["event"]["kind"] for m in msgs if m["type"] == "chat"] == \
        ["user", "tool", "tool_done", "text", "text", "done"]
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:        # a tab opened later sees the same chat
        hello = ws.receive_json()
        assert [e["text"] for e in hello["chat"] if e["kind"] == "text"] == ["done"]
        assert len(hello["view"]["panels"]) == 1
    [log] = (repo / "sim/out/viewer/chats").glob("*.jsonl")
    start = json.loads(log.read_text().splitlines()[0])
    names = [t["name"] for t in start["tools"]]
    assert "kb_search" in names and "show_kb_page" in names and "papers_add" not in names


def test_switching_model_starts_a_new_chat_and_keeps_the_view(client):
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_json({"type": "send", "text": "q"})
        until(ws, idle)
        ws.send_json({"type": "new_chat", "model": "b"})
        hello = until(ws, lambda m: m["type"] == "hello")[-1]
        assert hello["model"] == "b" and hello["chat"] == [] and len(hello["view"]["panels"]) == 1
        ws.send_json({"type": "close_panel", "panel": "p1"})
        assert ws.receive_json()["view"]["panels"] == []


def test_a_model_without_its_key_says_so(client):
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_json({"type": "new_chat", "model": "c"})
        ws.receive_json()
        ws.send_json({"type": "send", "text": "q"})
        assert "KEY is not set" in ws.receive_json()["event"]["text"]


def test_agml_server_gets_no_keys_and_no_run(monkeypatch, tmp_path):
    for k in ("DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY", "AGML_RUN_DIR", "AGML_ROLE", "AGML_SESSION"):
        monkeypatch.setenv(k, "x")
    env = agml_server(tmp_path).env
    assert not {"DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY", "AGML_RUN_DIR", "AGML_ROLE", "AGML_SESSION"} & set(env)
    assert env["AGML_KB"] == str(tmp_path)


def test_a_cards_source_opens_beside_it_in_one_panel(client):
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_json({"type": "send", "text": "q"})
        until(ws, idle)
        for quote in ("pustules", "resistant"):
            ws.send_json({"type": "show_source", "ref": PAGE, "quote": quote, "panel": "p1"})
            view = until(ws, lambda m: m["type"] == "view" and m["view"]["panels"][-1].get("quotes") == [quote]
                         and len(m["view"]["shown"]) == 2)[-1]["view"]
        assert [p["type"] for p in view["panels"]] == ["markdown", "kb_page"] and view["shown"] == ["p1", "p2"]


def test_a_python_run_is_served_by_its_id_only(client, repo):
    run = repo / "sim/out/viewer/python/20261217-120000-1-1"
    run.mkdir(parents=True)
    (run / "code.py").write_text("print(1)")
    (run / "inputs.json").write_text(json.dumps({"record": {"lib": {"plants.jsonl": "ab"}}}))
    (run / "result.json").write_text(json.dumps({"outputs": [{"type": "figure", "title": "", "file": "figure_1.png"}],
                                                "error": None, "notes": []}))
    r = client.get("/api/python", params={"run": run.name}).json()
    assert r["code"] == "print(1)" and r["inputs"] == {"lib": {"plants.jsonl": "ab"}}
    assert r["outputs"][0]["src"] == f"sim/out/viewer/python/{run.name}/figure_1.png"
    for bad in ["../../../etc", "x", ""]:
        assert client.get("/api/python", params={"run": bad}).status_code == 404


def test_a_pictures_chart_gets_each_plants_picture(client, repo):
    lib = "library/poaceae/triticum_aestivum/v1"
    (repo / lib).mkdir(parents=True)
    (repo / lib / "manifest.yaml").write_text("variant: v1")
    (repo / lib / "plants.jsonl").write_text("".join(json.dumps({"i": i, "measured": {"plant_height": 1}}) + "\n" for i in (0, 1)))
    pic = repo / "sim/out" / lib / "plants/plant_000.png"
    pic.parent.mkdir(parents=True)
    __import__("PIL.Image").Image.new("RGB", (20, 40), "white").save(pic)
    run = repo / "sim/out/viewer/python/20261217-120000-1-2"
    run.mkdir(parents=True)
    (run / "code.py").write_text("")
    (run / "inputs.json").write_text("{}")
    chart = {"type": "chart", "kind": "pictures", "library": lib, "view": "side", "rows": [{"plant": 0}, {"plant": 1}]}
    (run / "result.json").write_text(json.dumps({"outputs": [chart], "error": None, "notes": []}))
    got = client.get("/api/python", params={"run": run.name}).json()["outputs"][0]["pictures"]
    assert got == {"0": f"sim/out/viewer/cutouts/{lib}/plants/plant_000.png"}
    assert (repo / got["0"]).exists()


def test_a_view_page_is_served_under_its_own_lock(client, repo):
    from agml_viewer import views
    vid = views.save("<p>v</p>", {"libraries": {}}, {}, repo / "sim/out/viewer/views")
    r = client.get(f"/view/{vid}", params={"theme": "dark"})
    assert r.status_code == 200 and r.text.endswith("<p>v</p>")
    assert r.headers["content-security-policy"] == views.CSP
    assert client.get("/view/nope").status_code == 404
    assert client.get("/web/vendor/three/three.module.js").headers.get("access-control-allow-origin") == "*"
    assert "access-control-allow-origin" not in client.get("/web/app.js").headers
