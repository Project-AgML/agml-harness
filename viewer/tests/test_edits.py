import asyncio
import hashlib
import json

import pytest
from mcp import Client
from test_plants import Jobs, root, with_forms  # noqa: F401 (root: a fixture)

from agml_viewer import edits as E
from agml_viewer.display import build_server
from agml_viewer.panels import ViewState
from agml_viewer.plants import RUNNING, Plants


@pytest.fixture
def lib(root):
    """A run's library with organ forms (test_plants.with_forms), its plants given targets and card rows."""
    tmp_path = root
    lib = with_forms(tmp_path)
    f = tmp_path / lib / "plants.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for r in rows:
        r.update(seed=r["i"], targets={"plant_height": 1.2, "awn_length": 0.05},
                 card_rows={"plant_height": {"min": 1, "max": 2}, "awn_length": {"min": 0.005, "max": 0.098,
                                                                                   "organ_form": "awned"}})
    f.write_text("\n".join(map(json.dumps, rows)))
    return tmp_path, lib


def make(root, busy=False):
    jobs = Jobs(root / "jobs")
    plants = Plants(root, start=jobs, jobs=root / "jobs", busy=lambda: busy)
    return E.Edits(plants), jobs


def files(root, lib):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / lib).rglob("*") if p.is_file()}


def test_an_edit_is_a_copy_and_the_library_is_not_changed(lib):
    root, lib = lib
    before = files(root, lib)
    ed, jobs = make(root)
    r = ed.make(lib, 1, "make plant 1's ear clavate and awnless, and taller",
                targets={"plant_height": 1.6}, forms={"spike.shape": "clavate", "spike.awns": "awnless"})
    assert r["ok"], r
    assert r["changes"] == {"targets": {"plant_height": [1.2, 1.6], "awn_length": [0.05, 0]},
                            "forms": {"spike.shape": ["tapering", "clavate"], "spike.awns": ["awned", "awnless"]},
                            "stages": "all"}
    assert any("awn_length set to 0" in n for n in r["notes"])        # the awnless form's own row, its middle
    e = ed.get(r["edit"])
    assert e["record"]["forms"] == {"spike.awns": "awnless", "spike.shape": "clavate"}
    assert e["record"]["card_rows"]["awn_length"] == {"min": 0, "max": 0, "organ_form": "awnless"}
    assert e["original_record_sha256"] == ed.plants.records(lib)[1][1] and e["asked"].startswith("make plant 1")
    assert ed.build(r["edit"])["state"]["state"] == "building" and "--edit" in jobs.started[0]
    assert str(root / lib) in jobs.started[0] and str(ed.dir / r["edit"]) in jobs.started[0]
    (ed.dir / r["edit"] / "plant.glb").write_bytes(b"glb")
    (ed.dir / r["edit"] / "plant.json").write_text(json.dumps({"edit": r["edit"], "plant": 1}))
    assert ed.state(r["edit"])["state"] == "ready"
    assert files(root, lib) == before                                   # byte-identical: the library is only read
    assert [x["edit"] for x in ed.listing(lib)] == [r["edit"]] and ed.listing("library/other") == []


def test_what_an_edit_may_change(lib):
    root, lib = lib
    ed, _ = make(root)
    bad = [({"forms": {"leaf.angle": "erect"}}, "not an organ form aspect"),
           ({"forms": {"spike.shape": "round"}}, "not a form of spike.shape"),
           ({"targets": {"grain_number": 40}}, "has no target for 'grain_number'"),
           ({"targets": {"plant_height": "tall"}}, "must be a number"),
           ({}, "give targets or forms")]
    for kw, why in bad:
        r = ed.make(lib, 0, "x", **kw)
        assert not r["ok"] and why in r["error"], (kw, r)
    assert "asked" in ed.make(lib, 0, " ", targets={"plant_height": 1.5})["error"]
    assert not ed.make(lib, 9, "x", targets={"plant_height": 1.5})["ok"]
    assert list(ed.dir.glob("*")) == [] if ed.dir.exists() else True    # nothing written for a refused edit
    r = ed.make(lib, 2, "a clavate ear on the dwarf plant, 3 m tall", targets={"plant_height": 3.0},
                forms={"spike.shape": "clavate"})
    assert r["ok"] and any("outside the card's range 1 to 2" in n for n in r["notes"])
    assert any("clavate occurs in tall on the card" in n for n in r["notes"])
    assert not any("no plant of this library" in n for n in r["notes"])      # plant 0 has a clavate ear
    r = ed.make(lib, 0, "awnless", forms={"spike.awns": "awnless"})
    assert any("no plant of this library has awnless" in n for n in r["notes"])


def test_nothing_is_built_during_an_agent_run(lib):
    root, lib = lib
    ed, jobs = make(root, busy=True)
    r = ed.make(lib, 0, "taller", targets={"plant_height": 1.8})
    s = ed.build(r["edit"])["state"]
    assert s == {"state": "missing", "error": RUNNING} and jobs.started == []
    assert ed.state("../../etc")["state"] == "failed" and ed.get("nope") is None


def test_edit_plant_tool_shows_the_original_beside_the_edit(lib, kb_root):
    root, lib = lib
    jobs = Jobs(root / "jobs")
    plants = Plants(root, start=jobs, jobs=root / "jobs", busy=lambda: False)
    view = ViewState()

    async def go():
        async with Client(build_server(view, kb_root, root, plants)) as c:
            out = []
            for n, a in (("edit_plant", {"library": lib, "plant": 0, "asked": "strongly clavate ear",
                                         "forms": {"spike.shape": "tapering"}}),
                         ("edit_plant", {"library": lib, "plant": 0, "asked": "x", "forms": {"spike.shape": "round"}}),
                         ("list_edits", {})):
                out.append(json.loads((await c.call_tool(n, a)).content[0].text) if n != "list_edits"
                           else [json.loads(x.text) for x in (await c.call_tool(n, a)).content])
            return out

    r, bad, listed = asyncio.run(go())
    assert r["ok"] and r["state"]["state"] == "building" and not bad["ok"]
    assert view.panels == [{"id": "p1", "type": "plants3d", "title": "Triticum aestivum (r1), plant 0: original and edited",
                            "library": lib, "plants": [0], "edits": [r["edit"]]}]
    assert [x["edit"] for x in (listed[0] if isinstance(listed[0], list) else listed)] == [r["edit"]]

