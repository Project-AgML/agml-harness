"""The Python jail and what the model's code gets. Needs bubblewrap (skipped without it)."""
import json
import shutil
from pathlib import Path

import pytest

from agml_viewer import pysandbox as ps

pytestmark = pytest.mark.skipif(ps.available() is not None, reason="bubblewrap is not installed")
CARD = "traits:\n- {trait: plant_height, min: 0.5, max: 1.5, unit: m, plant_type: tall}\n"


@pytest.fixture
def lib(tmp_path):
    d = tmp_path / "lib"
    d.mkdir()
    rows = [{"i": i, "group": "tall" if i % 2 else "short", "measured": {"plant_height": 0.5 + i / 10, "note": "x"},
             "targets": {"plant_height": 0.5 + i / 10}} for i in range(6)]
    (d / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    (tmp_path / "card.yaml").write_text(CARD)
    pics = tmp_path / "pictures"
    pics.mkdir()
    from PIL import Image
    Image.new("RGB", (30, 50), "white").save(pics / "plant_002.png")
    return {"wheat": {"dir": d, "card": tmp_path / "card.yaml", "pictures": pics}}


def go(code, lib, tmp_path):
    r = ps.run(code, lib, tmp_path / "runs", {"plant_height": "m"})
    assert r["ok"]
    return r["result"], tmp_path / "runs" / r["run"]


def test_the_code_reads_a_library_and_shows_things(lib, tmp_path):
    res, run = go("""
df = plants("wheat")
print(len(df), list(df.columns), units("wheat"))
show_table(df.sort_values("plant_height", ascending=False).head(2), "tallest")
show_chart(df, "target_plant_height", "plant_height", color="plant_type", title="asked and built")
show_chart(df, "plant_height", kind="histogram", bins=3)
import matplotlib.pyplot as plt
plt.plot([1, 2], [3, 4])
print(card_ranges("wheat").to_dict("records")[0]["max"])
show_markdown("md", df.head(2).to_markdown(index=False))
show_markdown("no title")
""", lib, tmp_path)
    assert res["error"] is None
    kinds = [o["type"] for o in res["outputs"]]
    assert kinds == ["text", "table", "chart", "chart", "text", "markdown", "markdown", "figure"]
    assert res["outputs"][5]["text"].startswith("|   plant |") and res["outputs"][5]["title"] == "md"   # tabulate is there
    assert res["outputs"][6] == {"type": "markdown", "title": "", "text": "no title"}
    assert ps.shown(res) and not ps.shown({"outputs": [{"type": "text", "text": "x"}]})
    text, table, scatter, hist = res["outputs"][:4]
    assert text["text"].startswith("6 ['plant', 'plant_type', 'plant_height', 'target_plant_height'] {'plant_height': 'm'}")
    assert [r["plant"] for r in table["rows"]] == [5, 4] and table["columns"][0] == "plant"   # no row-number column
    assert scatter["library"] == "wheat" and scatter["groups"] == ["short", "tall"] and "plant" in scatter["rows"][0]
    assert sum(sum(c) for c in hist["counts"].values()) == hist["n"] == 6 and len(hist["edges"]) == 4
    assert (run / "figure_1.png").stat().st_size > 1000 and (run / "code.py").exists()
    rec = json.loads((run / "inputs.json").read_text())["record"]["wheat"]
    assert len(rec["plants.jsonl"]) == 64 and rec["card"]["sha256"]
    model = ps.for_model(res)
    assert "[table 'tallest']" in model and "scatter chart 'asked and built'" in model and "1.5" in model


@pytest.mark.parametrize("code, says", [
    ("import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)", "Network is unreachable"),
    ("open('/home/earl/.bashrc').read()", "No such file"),
    (f"open('{Path.home()}/.bashrc').read()", "No such file"),
    ("open('/data/0/plants.jsonl', 'a').write('x')", "Read-only file system"),
    ("import os; print(sorted(os.environ))", ""),
    ("plants('barley')", "was not given to this run"),
    ("show_chart(plants('wheat'), 'plant', 'plant_height', color='plant', kind='scatter')", "can show 3"),
])
def test_what_the_code_cannot_do(lib, tmp_path, code, says):
    res, _ = go(code, lib, tmp_path)
    if says:
        assert says in (res["error"] or "")
    else:   # the environment holds no keys: only what the jail sets
        names = eval(res["outputs"][0]["text"])
        assert not [n for n in names if "KEY" in n or "TOKEN" in n] and "HOME" in names


def test_the_repository_is_not_there(lib, tmp_path):
    res, _ = go("import os; print(os.path.exists('/home/earl/Documents/agml-harness/kb'), os.listdir('/'))", lib, tmp_path)
    assert res["outputs"][0]["text"].startswith("False")


def test_time_and_memory_are_limited(lib, tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "TIMEOUT", 3)
    res, _ = go("while True: pass", lib, tmp_path)
    assert "stopped" in res["error"] or "without a result" in res["error"]
    res, _ = go("x = bytearray(4 << 30)", lib, tmp_path)
    assert "MemoryError" in res["error"]


def test_errors_come_back_with_the_line(lib, tmp_path):
    res, _ = go("x = 1\ny = plants('wheat')['nope']", lib, tmp_path)
    assert "code.py\", line 2" in res["error"] and "KeyError" in res["error"]
    assert "error: " in ps.for_model(res)


def test_without_bubblewrap_nothing_runs(lib, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert ps.run("print(1)", lib, tmp_path / "runs")["ok"] is False and not (tmp_path / "runs").exists()


def test_pictures_charts_need_plants_and_a_small_sample(lib, tmp_path):
    res, _ = go("""
df = plants("wheat")
show_chart(df.sample(3, random_state=1), "plant_height", kind="pictures", view="top")
show_chart(df.assign(plant=1).drop(columns="plant"), "plant_height", kind="pictures")
""", lib, tmp_path)
    chart = res["outputs"][0]
    assert chart["kind"] == "pictures" and chart["library"] == "wheat" and chart["view"] == "top" and len(chart["rows"]) == 3
    assert "needs rows from plants(library)" in res["error"]
    res, _ = go("import pandas as pd\nshow_chart(pd.concat([plants('wheat')] * 6), 'plant_height', kind='pictures')", lib, tmp_path)
    assert "at most 30" in res["error"]


def test_the_code_can_open_the_librarys_pictures_but_not_change_them(lib, tmp_path):
    res, run = go("""
im = picture("wheat", 2)
print(im.size)
try:
    picture("wheat", 3)
except FileNotFoundError as e:
    print("missing:", e)
im.save("/data/0/pictures/plant_002.png")
""", lib, tmp_path)
    text = res["outputs"][0]["text"]
    assert text.startswith("(30, 50)") and "no stored side picture of plant 3" in text
    assert "Read-only file system" in res["error"]
    assert json.loads((run / "inputs.json").read_text())["record"]["wheat"]["pictures"]["files"] == 1
