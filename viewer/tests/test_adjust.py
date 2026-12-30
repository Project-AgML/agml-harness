"""The Adjust drawer's back end: Helios settings recorded by the exporter and overridden by an edit, what a plant can
be adjusted by, and the library listing."""
import json
import sys
from pathlib import Path

from test_edits import files, lib, make  # noqa: F401 (lib: a fixture)
from test_plants import root  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helios"))
import export_plant as ep  # noqa: E402

SP = {"internode_length_max": {"distribution": "constant", "parameters": [0.15]},
      "max_nodes": 12, "tortuosity": 0.5,
      "phytomer_parameters": {"leaf": {"pitch": {"distribution": "uniform", "parameters": [-40.0, -20.0]},
                                       "prototype": {"subdivisions": 20, "leaf_texture_file": {"0": "a.png"},
                                                     "build_petiolule": False}}}}


def test_flat_lists_numeric_settings_with_their_middle():
    f = ep.flat(SP)
    assert f["internode_length_max"] == {"value": 0.15, "distribution": "constant", "parameters": [0.15]}
    assert f["phytomer_parameters.leaf.pitch"]["value"] == -30.0            # the middle of a uniform range
    assert f["max_nodes"]["distribution"] == "int" and f["tortuosity"]["distribution"] == "number"
    assert not any("subdivisions" in k or "texture" in k or "petiolule" in k for k in f)   # meshing, files, flags


def test_apply_fixes_a_distribution_and_keeps_integers():
    sp = json.loads(json.dumps(SP))
    ep.apply(sp, {"phytomer_parameters.leaf.pitch": -75, "max_nodes": 14.6, "tortuosity": 1})
    assert sp["phytomer_parameters"]["leaf"]["pitch"] == {"distribution": "constant", "parameters": [-75.0]}
    assert sp["max_nodes"] == 15 and sp["tortuosity"] == 1.0


def settings(ed, lib, plant=1):
    """Pretend the plant's mesh was built and recorded Helios's settings."""
    glb = ed.plants.mesh(lib, plant)
    glb.parent.mkdir(parents=True, exist_ok=True)
    glb.write_bytes(b"glb")
    glb.with_suffix(".json").write_text(json.dumps({"record_sha256": ed.plants.records(lib)[plant][1],
                                                    "helios_shoots": {"mainstem": ep.flat(SP), "tiller": ep.flat(SP)}}))


def test_an_edit_takes_helios_settings_and_says_they_bypass_the_card(lib):
    root, lib = lib
    before = files(root, lib)
    ed, jobs = make(root)
    r = ed.make(lib, 1, "leaves flatter", helios={"mainstem": {"phytomer_parameters.leaf.pitch": -75}})
    assert not r["ok"] and "not read yet" in r["error"]               # no recorded settings: rebuild first
    settings(ed, lib)
    r = ed.make(lib, 1, "leaves flatter", helios={"mainstem": {"phytomer_parameters.leaf.pitch": -75},
                                                  "tiller": {"phytomer_parameters.leaf.pitch": -75}})
    assert r["ok"], r
    assert r["changes"]["helios"]["mainstem"] == {"phytomer_parameters.leaf.pitch": [-30.0, -75]}
    assert any("bypass the card" in n for n in r["notes"]) and any("uniform" in n for n in r["notes"])
    e = ed.get(r["edit"])
    assert e["helios"] == {"mainstem": {"phytomer_parameters.leaf.pitch": -75},
                           "tiller": {"phytomer_parameters.leaf.pitch": -75}}
    assert e["record"]["targets"] == ed.plants.records(lib)[1][0]["targets"]     # the card targets are untouched
    for bad in ({"mainstem": {"nope": 1}}, {"leaf": {"tortuosity": 1}}, {"mainstem": {"tortuosity": "x"}},
                {"mainstem": {"tortuosity": float("nan")}}):
        assert not ed.make(lib, 1, "x", helios=bad)["ok"]
    assert files(root, lib) == before


def test_adjustable_gives_targets_with_card_ranges_forms_and_helios(lib):
    root, lib = lib
    ed, _ = make(root)
    a = ed.plants.adjustable(lib, 1)
    assert a["ok"] and a["helios"] is None
    h = {t["trait"]: t for t in a["targets"]}
    assert h["plant_height"]["value"] == 1.2 and (h["plant_height"]["min"], h["plant_height"]["max"]) == (1, 2)
    assert {f["slot"] for f in a["forms"]} >= {"spike.shape", "spike.awns"}
    assert all(f["current"] in f["options"] for f in a["forms"])
    settings(ed, lib)
    assert "mainstem" in ed.plants.adjustable(lib, 1)["helios"]
    assert not ed.plants.adjustable(lib, 99)["ok"]


def test_refresh_builds_the_plant_again(lib):
    root, lib = lib
    ed, jobs = make(root)
    settings(ed, lib)
    assert ed.plants.refresh(lib, 1)["ok"] and "--plants" in jobs.started[-1]
    assert not ed.plants.mesh(lib, 1).with_suffix(".json").exists()


def test_libraries_list_crop_family_date_and_stages(lib):
    root, lib = lib
    ed, _ = make(root)
    got = [x for x in ed.plants.libraries() if x["library"] == lib]
    assert got and {"crop", "family", "made", "stages", "plants", "workspace"} <= set(got[0])
    assert got[0]["workspace"] is False
