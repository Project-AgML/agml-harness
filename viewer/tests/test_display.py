import asyncio
import json

from conftest import PAGE
from mcp import Client

from agml_viewer.display import build_server
from agml_viewer.panels import ViewState


def calls(kb_root, repo, *steps):
    """Run tool calls through a real MCP client; returns the view and each result."""
    view = ViewState()

    async def go():
        async with Client(build_server(view, kb_root, repo)) as c:
            return [json.loads((await c.call_tool(n, a)).content[0].text) for n, a in steps]

    return view, asyncio.run(go())


def test_show_kb_page_is_a_reference_not_the_text(kb_root, repo):
    view, [r] = calls(kb_root, repo, ("show_kb_page", {"url": PAGE, "quotes": ["resistant varieties", "smut", " "]}))
    assert r == {"ok": True, "panel": "p1", "title": "Wheat rust", "highlights": 1, "quotes_not_found": ["smut"]}
    assert view.panels == [{"id": "p1", "type": "kb_page", "title": "Wheat rust", "url": PAGE,
                            "quotes": ["resistant varieties", "smut"], "section": None}]


def test_errors_open_no_panel(kb_root, repo):
    view, out = calls(kb_root, repo, ("show_kb_page", {"url": "https://nowhere.example"}),
                      ("show_kb_page", {"url": PAGE, "section": 9}),
                      ("show_images", {"title": "x", "images": [{"src": "https://evil.example/a.png", "caption": ""}]}),
                      ("show_images", {"title": "x", "images": []}), ("show_markdown", {"title": "x", "text": " "}))
    assert [r["ok"] for r in out] == [False] * 5 and view.panels == []


def test_images_layout_and_state(kb_root, repo):
    im = [{"src": "sim/out/plant.png", "caption": "plant 1"}]
    view, out = calls(kb_root, repo, ("show_images", {"title": "Plants", "images": im}),
                      ("show_markdown", {"title": "Notes", "text": "y" * 900}), ("arrange_view", {"panels": ["p2", "p1"]}),
                      ("view_state", {}), ("close_panel", {"panel": "p1"}), ("clear_view", {}))
    state = out[3]
    assert state["shown"] == ["p2", "p1"] and state["panels"][0]["images"] == im
    assert len(state["panels"][1]["text"]) < 600
    assert out[4]["ok"] and view.panels == []

def test_a_heading_that_repeats_the_title_is_dropped(kb_root, repo):
    view, _ = calls(kb_root, repo, ("show_markdown", {"title": "Tallest", "text": "# Tallest\n\nrows"}),
                    ("show_markdown", {"title": "Tallest", "text": "# Other\nrows"}),
                    ("show_markdown", {"title": "Tallest", "text": "# Tallest"}))
    assert [p["text"] for p in view.panels] == ["rows", "# Other\nrows", "# Tallest"]


def test_run_python_shows_a_panel_and_returns_what_it_made(kb_root, repo):
    import pytest

    from agml_viewer import pysandbox
    if pysandbox.available():
        pytest.skip("bubblewrap is not installed")
    lib = "library/poaceae/triticum_aestivum/v1"
    (repo / lib).mkdir(parents=True)
    (repo / "cards").mkdir(exist_ok=True)
    (repo / "cards/wheat.yaml").write_text("traits:\n- {trait: plant_height, min: 0.5, max: 1.2, unit: m}\n")
    (repo / lib / "manifest.yaml").write_text("variant: v1\ninputs:\n  card: {path: cards/wheat.yaml}\n")
    (repo / lib / "plants.jsonl").write_text("".join(json.dumps({"i": i, "group": "g", "measured": {"plant_height": h}})
                                                     + "\n" for i, h in enumerate([0.9, 1.1, 0.7])))
    code = "df = plants(%r)\nshow_table(df.nlargest(2, 'plant_height'), 'tallest')\nprint(card_ranges(%r)['max'][0])" % (lib, lib)
    view, [ok, bad, missing, quiet, again] = calls(
        kb_root, repo, ("run_python", {"code": code, "title": "Tallest", "libraries": [lib]}),
        ("run_python", {"code": "1/0", "title": "Oops"}),
        ("run_python", {"code": "print(1)", "title": "x", "libraries": ["library/none"]}),
        ("run_python", {"code": "print(len(plants(%r)))" % lib, "title": "Look", "libraries": [lib]}),
        ("run_python", {"code": code, "title": "Tallest", "libraries": [lib]}))
    assert ok["ok"] and not ok["failed"] and "1 | g | 1.1" in ok["result"] and "1.2" in ok["result"]
    assert bad["failed"] and "ZeroDivisionError" in bad["result"] and bad["panel"] is None   # failures open no panel
    assert not missing["ok"]
    assert quiet["result"] == "3" and quiet["panel"] is None          # printing is for the model only
    assert again["panel"] == ok["panel"]                               # the same title takes the old panel's place
    assert [p["type"] for p in view.panels] == ["python"] and view.panels[0]["run"] == again["run"]
    assert (repo / "sim/out/viewer/python" / ok["run"] / "code.py").read_text() == code


def test_show_view_gets_its_data_refuses_ways_out_and_can_redo_a_panel(kb_root, repo, monkeypatch):
    from agml_viewer import display
    monkeypatch.setattr(display, "VIEW_WAIT", 0.2)
    lib = "library/poaceae/triticum_aestivum/v1"
    (repo / lib).mkdir(parents=True)
    (repo / lib / "manifest.yaml").write_text("variant: v1\ninputs:\n  card: {path: cards/w.yaml}\n")
    (repo / "cards").mkdir(exist_ok=True)
    (repo / "cards/w.yaml").write_text("traits: []\n")
    (repo / lib / "plants.jsonl").write_text(json.dumps({"i": 0, "measured": {"plant_height": 1}}) + "\n")
    view, [shown, bad, redo, state] = calls(
        kb_root, repo, ("show_library", {"library": lib}),
        ("show_view", {"title": "x", "html": "<img src='https://evil.example/a'>"}),
        ("show_view", {"title": "Mine", "html": "<p>mine</p>", "from_panel": "p1", "replace": "p1"}),
        ("view_state", {}))
    assert not bad["ok"] and "not allowed" in bad["error"]
    assert redo["ok"] and redo["panel"] == "p1" and redo["errors"] is None
    assert [p["type"] for p in view.panels] == ["view"]
    data = json.loads((repo / "sim/out/viewer/views" / redo["view"] / "data.json").read_text())
    assert data["panel"]["type"] == "library" and data["libraries"][lib]["plants"][0]["i"] == 0
    assert data["libraries"][lib]["card"] == {"traits": []}
    rec = json.loads((repo / "sim/out/viewer/views" / redo["view"] / "inputs.json").read_text())
    assert rec["libraries"][lib]["card_sha256"] and rec["panel"]["library"] == lib
