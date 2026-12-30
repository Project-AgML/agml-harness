"""Custom library versions (versions.py, helios/save_version.py) and edits limited to some growth stages, without
Helios: save_version's Helios part is a stand-in that writes a record and pictures."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml
from test_plants import LIB, Jobs, root, staged, with_forms  # noqa: F401 (root: a fixture)

from agml_viewer import edits as E
from agml_viewer import versions as V
from agml_viewer.plants import Plants

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helios"))
import export_plant as ex  # noqa: E402
import save_version as sv  # noqa: E402


@pytest.fixture
def lib(root):
    """A run's library with organ forms, grown through BBCH 5 and 9, its plants with targets, stages and pictures."""
    lib = with_forms(root)
    d = root / lib
    man = yaml.safe_load((d / "manifest.yaml").read_text())
    man.update(kind="batches", stages={5: 60.0, 9: 120.0}, inputs={**man["inputs"], "foundation": {"path": "x.py", "sha256": "0"}})
    (d / "manifest.yaml").write_text(yaml.safe_dump(man))
    rows = [json.loads(x) for x in (d / "plants.jsonl").read_text().splitlines()]
    for r in rows:
        r.update(seed=r["i"], batch="b01", batch_plant=r["i"], targets={"plant_height": 1.2, "awn_length": 0.05},
                 card_rows={"plant_height": {"min": 1, "max": 2}, "awn_length": {"min": 0.005, "max": 0.098,
                                                                                   "organ_form": "awned"}},
                 settings={"h": 1}, height_knob={"k": 2.0}, measured={"plant_height": 1.2},
                 stages={"5": {"age": 60.0, "measured": {"plant_height": 0.5}},
                         "9": {"age": 120.0, "measured": {"plant_height": 1.2}}})
    (d / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    pics = root / "sim/out" / lib / "plants"
    for i in range(3):
        for name in (f"plant_{i:03d}.png", f"plant_{i:03d}_s5.png", f"plant_{i:03d}_s9.png"):
            (pics / name).write_bytes(f"png {i}".encode())
    return root, lib


def make(root):
    jobs = Jobs(root / "jobs")
    plants = Plants(root, start=jobs, jobs=root / "jobs", busy=lambda: False)
    ed = E.Edits(plants)
    return V.Versions(plants, ed), ed, jobs


def files(d: Path):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob("*") if p.is_file()}


class FakeHelios:
    """save_version's Helios part: each edited plant 'rebuilt' (its height target becomes its measured height at
    the last stage, half of it at BBCH 5) and 'drawn'."""

    def __init__(self):
        self.built = []

    def plant(self, stored, rec, pics):
        self.built.append(rec["i"])
        h = rec["targets"]["plant_height"]
        at5 = ((rec.get("stage_overrides") or {}).get("5") or {}).get("targets", {}).get("plant_height", h) / 2
        new = {**{k: rec[k] for k in sv.DERIVED_KEEP if k in rec}, "settings": {"h": h}, "height_knob": {"k": 2.0},
               "measured": {"plant_height": h},
               "stages": {"5": {"age": 60.0, "measured": {"plant_height": at5}},
                          "9": {"age": 120.0, "measured": {"plant_height": h}}}}
        for name in (f"plant_{rec['i']:03d}.png", f"plant_{rec['i']:03d}_s5.png", f"plant_{rec['i']:03d}_s9.png"):
            (pics / name).write_bytes(b"new png")
        return new, ["BBCH 9 plant_height 3 outside the card's [1, 2]"] if h > 2 else []

    def coverage(self, records):
        return {"tall": {"kept": len(records), "mean_spanned": 0.5, "traits": {}}}


def run_save(v, ed, jobs, r, root, monkeypatch, helios=None):
    """The save's job, run here: save_version.main on the folder versions.py wrote."""
    monkeypatch.setattr(sv, "ROOT", root)
    d = v.folder(r["save"])
    assert jobs.started[-1][1:] == [str(V.SAVE), str(d)]
    code = sv.main(d, helios or FakeHelios())
    jobs.end(v.job[r["save"]], code)
    return v.state(r["save"])


# ---- edits at some stages only

def test_an_edit_for_some_stages_leaves_the_plant_itself_as_it_was(lib):
    root, lib = lib
    _, ed, _ = make(root)
    r = ed.make(lib, 1, "taller at heading only", targets={"plant_height": 1.6}, stages=[5], stage=5)
    assert r["ok"], r
    assert r["changes"] == {"targets": {"plant_height": [1.2, 1.6]}, "stages": [5]}
    assert any("at BBCH 5 only" in n for n in r["notes"])
    e = ed.get(r["edit"])
    rec = e["record"]
    assert rec["targets"]["plant_height"] == 1.2 and rec["height_knob"] == {"k": 2.0}   # calibration kept
    assert rec["stage_overrides"] == {"5": {"targets": {"plant_height": 1.6}}}
    assert list(rec["stages"]) == ["9"]               # BBCH 5 as measured before the change is not kept
    assert e["stages"] == [5] and e["stage"] == 5
    w = ed.make(lib, 1, "whole plant", targets={"plant_height": 1.6})
    rec = ed.get(w["edit"])["record"]
    assert rec["targets"]["plant_height"] == 1.6 and "height_knob" not in rec and "stage_overrides" not in rec
    assert "stages" not in rec
    assert ed.get(w["edit"])["stages"] == "all"


def test_stages_of_an_edit_are_checked(lib):
    root, lib = lib
    _, ed, _ = make(root)
    assert "stage is one of BBCH 5, 9" in ed.make(lib, 1, "x", targets={"plant_height": 1.5}, stages=[7])["error"]
    assert "stage is one of BBCH 5, 9" in ed.make(lib, 1, "x", targets={"plant_height": 1.5}, stage=3)["error"]
    assert "give the BBCH stages" in ed.make(lib, 1, "x", targets={"plant_height": 1.5}, stages=[])["error"]


def test_a_library_at_one_age_takes_no_stages(root):
    lib = with_forms(root)
    d = root / lib
    rows = [dict(json.loads(x), seed=0, targets={"plant_height": 1.2}, card_rows={}) for x in (d / "plants.jsonl").read_text().splitlines()]
    (d / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)))
    _, ed, _ = make(root)
    assert "one age" in ed.make(lib, 1, "x", targets={"plant_height": 1.5}, stages=[5])["error"]


def test_what_a_plant_is_built_from_at_a_stage():
    rec = {"targets": {"h": 1.0, "w": 2.0}, "group": "g", "card_rows": {"h": {"min": 0}}, "forms": {"ear": "a"},
           "helios_overrides": {"shoot": {"len": 3.0}},
           "stage_overrides": {"5": {"targets": {"h": 1.5}, "forms": {"ear": "b"}, "helios": {"shoot": {"wid": 1.0}}}}}
    p, hel = ex.at_stage(rec, 5)
    assert p == {"targets": {"h": 1.5, "w": 2.0}, "group": "g", "card_rows": {"h": {"min": 0}}, "forms": {"ear": "b"}}
    assert hel == {"shoot": {"len": 3.0, "wid": 1.0}}
    p9, hel9 = ex.at_stage(rec, 9)
    assert p9["targets"] == {"h": 1.0, "w": 2.0} and p9["forms"] == {"ear": "a"} and hel9 == {"shoot": {"len": 3.0}}
    assert ex.at_stage(rec, None) == (p9, hel9) and rec["targets"]["h"] == 1.0          # the record not changed
    assert ex.stage_ages({"stages": {"5": 60, "9": 120}}, 1) == {5: 60.0, 9: 120.0}
    assert ex.stage_ages({}, 90) == {0: 90.0}


def test_a_staged_plant_in_3d_at_a_stage(root):
    staged(root)
    jobs = Jobs(root / "jobs")
    crops = Plants(root, start=jobs, jobs=root / "jobs", busy=lambda: False)
    r = crops.build(LIB, [1], stage=1)
    assert r["ok"] and jobs.started[0][-4:] == ["--plants", "1", "--stage", "1"]
    assert crops.mesh(LIB, 1, 1).name == "plant_001_s1.glb" and crops.mesh(LIB, 1).name == "plant_001.glb"
    assert crops.state(LIB, 1, 1)["image"].endswith("plant_001_s1.png")         # its stored picture meanwhile
    assert "stage is one of BBCH 1, 9" in crops.build(LIB, [1], stage=5)["error"]
    assert crops.build(LIB, [1])["ok"] and "--stage" not in jobs.started[1]    # the last stage: as in the library


# ---- saving versions

def test_what_a_save_checks(lib):
    root, lib = lib
    v, ed, _ = make(root)
    e1 = ed.make(lib, 1, "taller", targets={"plant_height": 1.6})["edit"]
    e1b = ed.make(lib, 1, "shorter", targets={"plant_height": 1.1})["edit"]
    for args, why in [((lib, [e1], "Wheat!", "new", "x"), "name: lower-case"),
                      ((lib, [e1], "w", "merge", "x"), "mode: new"),
                      ((lib, [e1], "w", "new", " "), "asked:"),
                      ((lib, [], "w", "new", "x"), "give the edits"),
                      ((lib, ["20991231-000000-abcdef"], "w", "new", "x"), "no edits"),
                      ((LIB, [e1], "w", "new", "x"), "are of another library"),
                      (("runs/nope", [e1], "w", "new", "x"), "no library"),
                      ((lib, [e1, e1b], "w", "new", "x"), "more than one edit of plant [1]"),
                      ((lib, [e1], "w", "replace", "x"), "no custom library 'w'")]:
        r = v.save(*args)
        assert not r["ok"] and why in r["error"], (args, r)
    assert not (root / "runs/custom-w").exists()                        # nothing written for a refused save
    with open(root / lib / "plants.jsonl", "a") as f:                  # the library changed after the edit
        f.write("\n")
    assert "changed since edits" in v.save(lib, [e1], "w", "new", "x")["error"]


def test_a_new_version_and_the_library_it_came_from_is_not_changed(lib, monkeypatch):
    root, lib = lib
    v, ed, jobs = make(root)
    before = files(root / lib) | {"pics/" + k: x for k, x in files(root / "sim/out" / lib).items()}
    e1 = ed.make(lib, 1, "make plant 1 taller", targets={"plant_height": 1.6})["edit"]
    e2 = ed.make(lib, 2, "taller at BBCH 5 only", targets={"plant_height": 1.8}, stages=[5])["edit"]
    r = v.save(lib, [e1, e2], "tall-wheat", "new", "taller plants for the PI", "user")
    assert r["ok"] and r["version"] == 1 and r["plants"] == [1, 2]
    new = "runs/custom-tall-wheat/library/poaceae/triticum_aestivum/v1"
    assert r["library"] == new and not (root / new).exists()            # appears when built
    assert v.state(r["save"])["state"] == "saving"
    s = run_save(v, ed, jobs, r, root, monkeypatch)
    assert s["state"] == "done" and s["library"] == new and s["edited"] == [1, 2]
    after = files(root / lib) | {"pics/" + k: x for k, x in files(root / "sim/out" / lib).items()}
    assert after == before                                              # byte-identical: only read
    recs = [json.loads(x) for x in (root / new / "plants.jsonl").read_text().splitlines()]
    assert [r_["i"] for r_ in recs] == [0, 1, 2]
    assert recs[0]["measured"] == {"plant_height": 1.2} and "edit" not in recs[0]          # as it was
    assert recs[1]["measured"] == {"plant_height": 1.6} and recs[1]["edit"]["id"] == e1
    assert recs[2]["targets"]["plant_height"] == 1.2 and recs[2]["stages"]["5"]["measured"] == {"plant_height": 0.9}
    man = yaml.safe_load((root / new / "manifest.yaml").read_text())
    assert man["kind"] == "custom" and man["version"] == 1 and man["name"] == "tall-wheat"
    assert man["origin"]["library"] == lib and man["batches_from"] == lib and man["derived_from"]["library"] == lib
    assert man["edited"] == {1: e1, 2: e2} and man["stages"] == {5: 60.0, 9: 120.0}
    assert man["plants"]["sha256"] == hashlib.sha256((root / new / "plants.jsonl").read_bytes()).hexdigest()
    ch = yaml.safe_load((root / new / "changes.yaml").read_text())["changes"]
    assert len(ch) == 1 and ch[0]["mode"] == "new" and ch[0]["asked"] == "taller plants for the PI"
    assert [(p["plant"], p["stages"]) for p in ch[0]["plants"]] == [(1, "all"), (2, [5])]
    pics = root / "sim/out" / new / "plants"
    assert (pics / "plant_000_s5.png").read_bytes() == b"png 0" and (pics / "plant_001_s5.png").read_bytes() == b"new png"
    assert (root / new / "coverage.yaml").exists()
    # the viewer sees it as a library, with its change log
    crops = v.plants
    got = next(x for x in crops.libraries() if x["library"] == new)
    assert got["custom"] and got["made_by"] == "custom-tall-wheat" and got["stages"] == {5: 60.0, 9: 120.0}
    assert crops.summary(new)["changes"][0]["version"] == 1


def test_versions_grow_and_replace_keeps_the_old_one(lib, monkeypatch):
    root, lib = lib
    v, ed, jobs = make(root)
    e1 = ed.make(lib, 1, "taller", targets={"plant_height": 1.6})["edit"]
    run_save(v, ed, jobs, v.save(lib, [e1], "w", "new", "first"), root, monkeypatch)
    v1 = "runs/custom-w/library/poaceae/triticum_aestivum/v1"
    # an edit of the custom version, saved as its next version
    e2 = ed.make(v1, 0, "awnless", forms={"spike.awns": "awnless"})["edit"]
    r2 = v.save(v1, [e2], "w", "new", "second")
    assert r2["version"] == 2
    run_save(v, ed, jobs, r2, root, monkeypatch)
    v2 = "runs/custom-w/library/poaceae/triticum_aestivum/v2"
    man = yaml.safe_load((root / v2 / "manifest.yaml").read_text())
    assert man["origin"]["library"] == lib and man["batches_from"] == lib and man["derived_from"]["library"] == v1
    assert man["edited"] == {0: e2, 1: e1}                              # over all versions
    assert [c["version"] for c in yaml.safe_load((root / v2 / "changes.yaml").read_text())["changes"]] == [1, 2]
    # replace: v2 saved over, the old v2 kept under replaced/
    old_v2 = files(root / v2)
    e3 = ed.make(v2, 2, "shorter", targets={"plant_height": 1.0})["edit"]
    r3 = v.save(v2, [e3], "w", "replace", "third, over v2")
    assert r3["version"] == 2 and r3["mode"] == "replace"
    s = run_save(v, ed, jobs, r3, root, monkeypatch)
    assert s["state"] == "done" and s["mode"] == "replace"
    kept = list((root / "runs/custom-w/replaced").glob("v2-*"))
    assert len(kept) == 1 and files(kept[0]) == old_v2
    assert list((root / "sim/out/runs/custom-w/replaced").glob("v2-*/plants/plant_000.png"))
    ch = yaml.safe_load((root / v2 / "changes.yaml").read_text())["changes"]
    assert [(c["version"], c["mode"]) for c in ch] == [(1, "new"), (2, "new"), (2, "replace")]
    assert "kept in runs/custom-w/replaced/v2-" in ch[-1]["replaced"]
    assert [json.loads(x)["measured"]["plant_height"] for x in (root / v2 / "plants.jsonl").read_text().splitlines()] == [1.2, 1.6, 1.0]
    listing = v.listing()
    assert [x["name"] for x in listing] == ["w"] and [x["version"] for x in listing[0]["versions"]] == [1, 2]
    assert listing[0]["versions"][1]["mode"] == "replace" and listing[0]["origin"] == lib


def test_a_failed_save_moves_nothing(lib, monkeypatch):
    root, lib = lib
    v, ed, jobs = make(root)
    e1 = ed.make(lib, 1, "taller", targets={"plant_height": 1.6})["edit"]
    r = v.save(lib, [e1], "w", "new", "x")

    class Broken(FakeHelios):
        def plant(self, stored, rec, pics):
            raise RuntimeError("the build file failed")

    s = run_save(v, ed, jobs, r, root, monkeypatch, Broken())
    assert s["state"] == "failed" and "the build file failed" in s["error"]
    assert not (root / "runs/custom-w/library").exists() and v.listing() == []


def test_a_save_refuses_while_another_is_built(lib):
    root, lib = lib
    v, ed, _ = make(root)
    e1 = ed.make(lib, 1, "taller", targets={"plant_height": 1.6})["edit"]
    e2 = ed.make(lib, 2, "taller", targets={"plant_height": 1.7})["edit"]
    assert v.save(lib, [e1], "w", "new", "x")["ok"]
    assert "a save is being built" in v.save(lib, [e2], "w2", "new", "x")["error"]


# ---- the export's colours

class TexCtx:
    def __init__(self, colour_tex):
        self.colour_tex = colour_tex

    def getPrimitiveColorTextureFile(self, u):
        return self.colour_tex.get(u, "")


def test_a_colour_texture_gives_its_mean_colour(tmp_path):
    from PIL import Image
    png = tmp_path / "ripe.png"
    im = Image.new("RGBA", (2, 1), (200, 180, 100, 255))
    im.putpixel((1, 0), (0, 0, 0, 0))                                  # see-through: not counted
    im.save(png)
    got = ex.colour_textures(TexCtx({11: str(png)}), [10, 11])
    assert list(got) == [1] and [round(float(x) * 255) for x in got[1]] == [200, 180, 100]
    assert ex.colour_textures(object(), [1]) == {}                    # a context without colour textures
