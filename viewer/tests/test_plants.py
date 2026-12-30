import asyncio
import json
import os

import pytest
import yaml

from agml_viewer import plants as P
from agml_viewer.panels import ViewState
from agml_viewer.plants import RUNNING, Plants

LIB = "library/poaceae/triticum_aestivum/v2"


@pytest.fixture
def root(tmp_path):
    for rel in (LIB, "runs/r1/library/poaceae/triticum_aestivum"):
        d = tmp_path / rel
        d.mkdir(parents=True)
        (d / "manifest.yaml").write_text(yaml.safe_dump({"variant": "v2"}))
        rows = [{"i": i, "group": "g", "seed": i, "measured": {"plant_height": 1.0 + i, "note": "x"}} for i in range(3)]
        (d / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    (tmp_path / "runs/r1/library/poaceae/triticum_aestivum/coverage.yaml").write_text("all: {kept: 3, traits: {}}")
    (tmp_path / "runs/r1/secret").mkdir()
    img = tmp_path / "sim/out" / LIB / "plants"
    img.mkdir(parents=True)
    (img / "plant_001.png").write_bytes(b"png")
    return tmp_path


class Jobs:
    """helios_tools.start without Helios: records the command and writes the job folder."""

    def __init__(self, folder):
        self.folder, self.started, self.refuse = folder, [], None

    def __call__(self, kind, argv, out, jobs):
        if self.refuse:
            return {"ok": False, "error": self.refuse}
        job = f"job{len(self.started)}"
        self.started.append(argv)
        (jobs / job).mkdir(parents=True)
        (jobs / job / "job.json").write_text(json.dumps({"job_id": job, "kind": kind, "pid": os.getpid(), "out": out}))
        return {"ok": True, "job_id": job}

    def end(self, job, code, log=""):
        (self.folder / job / "log.txt").write_text(log)
        (self.folder / job / "exit").write_text(str(code))


@pytest.fixture
def crops(root):
    jobs = Jobs(root / "jobs")
    c = Plants(root, start=jobs, jobs=root / "jobs", busy=lambda: False)
    c.fake = jobs
    return c


def finish(crops, plant, sha=None):
    f = crops.mesh(LIB, plant)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"glb")
    f.with_suffix(".json").write_text(json.dumps({"record_sha256": sha or crops.records(LIB)[plant][1]}))


def test_libraries_and_summary(crops):
    libs = crops.libraries()
    assert [(x["library"], x["crop"], x["made_by"], x["plants"]) for x in libs] == [
        (LIB, "Triticum aestivum", "final library", 3),
        ("runs/r1/library/poaceae/triticum_aestivum", "Triticum aestivum", "r1", 3)]
    s = crops.summary(LIB)
    assert s["rows"][1]["measured"] == {"plant_height": 2.0} and s["coverage"] is None
    assert [r["image"] for r in s["rows"]] == [None, f"sim/out/{LIB}/plants/plant_001.png", None]
    assert crops.summary(libs[1]["library"])["coverage"]["all"]["kept"] == 3


@pytest.mark.parametrize("bad", ["", "library", "runs/r1/secret", "runs/r1", "../x", "/etc", f"{LIB}/../../../../jobs"])
def test_only_libraries_can_be_read(crops, bad):
    assert crops.path(bad) is None and crops.summary(bad)["ok"] is False
    assert crops.state(bad, 0)["state"] == "failed" and crops.build(bad, [0])["ok"] is False


def test_build_only_what_is_missing(crops):
    finish(crops, 0)
    r = crops.build(LIB, [0, 2, 2])
    assert {i: x["state"] for i, x in r["plants"].items()} == {0: "ready", 2: "building"}
    [argv] = crops.fake.started
    assert argv[1].endswith("helios/export_plant.py") and argv[-2:] == ["--plants", "2"]
    crops.build(LIB, [2])                                     # still building: no second job
    assert len(crops.fake.started) == 1
    finish(crops, 2)
    assert crops.state(LIB, 2)["state"] == "ready"


def test_a_failed_build_says_why_and_can_be_tried_again(crops):
    crops.build(LIB, [1])
    crops.fake.end("job0", 1, "Traceback\nplant 1: failed: ValueError: no leaf\n")
    s = crops.state(LIB, 1)
    assert s["state"] == "failed" and "no leaf" in s["error"]
    assert crops.build(LIB, [1])["plants"][1]["state"] == "building"


def test_nothing_starts_during_an_agent_run_or_another_job(crops):
    crops.busy = lambda: True
    assert crops.build(LIB, [1])["plants"][1] == {"state": "missing", "error": RUNNING}
    crops.busy, crops.fake.refuse = (lambda: False), "job x is still running; one job at a time"
    assert "one job at a time" in crops.build(LIB, [1])["plants"][1]["error"]
    assert crops.fake.started == []
    crops.fake.refuse = None
    assert crops.build(LIB, [1])["plants"][1]["state"] == "building"


def test_a_mesh_of_another_plants_record_is_not_shown(crops):
    """A library that grew again can give the number 1 to another plant."""
    finish(crops, 1, sha="old")
    assert crops.state(LIB, 1)["state"] == "missing"


def test_limits(crops):
    assert crops.build(LIB, [7])["ok"] is False and crops.build(LIB, [])["ok"] is False
    assert crops.build(LIB, [0] * 7)["ok"] is False


def test_open_shows_a_reference_to_the_plants(crops):
    v = ViewState()
    r = asyncio.run(crops.open(v, LIB, [0, 2]))
    assert r["ok"] and r["plants"][2]["state"] == "building"
    assert v.panels == [{"id": "p1", "type": "plants3d", "title": "Triticum aestivum (v2), plants 0, 2", "library": LIB,
                         "plants": [0, 2]}]
    assert asyncio.run(crops.open(v, "nope", [0]))["ok"] is False and len(v.panels) == 1


def test_run_active_reads_the_process_list(monkeypatch, tmp_path):
    (tmp_path / "12").mkdir()
    (tmp_path / "12/cmdline").write_bytes(b"bash\0scripts/mcp_run/launch_open.sh\0id")
    real = P.Path
    monkeypatch.setattr(P, "Path", lambda p: tmp_path if p == "/proc" else real(p))
    assert P.run_active()
    (tmp_path / "12/cmdline").write_bytes(b"bash\0other.sh")
    assert not P.run_active()


CARD = """
identity: {accepted_name: Triticum aestivum, plant_types: {tall: {description: long straw}, dwarf: {description: short}}}
traits:
- {trait: plant_height, min: 1, max: 2, unit: m, plant_type: tall, sources: [{ref: doi:1/x, quote: q, accessed: 2026-12-16}]}
- {trait: plant_height, min: 0.5, max: 1, unit: m, plant_type: dwarf}
- {trait: leaf_angle, min: 20, max: 60, unit: deg}
- {trait: grain_weight, min: 1, max: 2, unit: g}
- {trait: tillers, min: 1, max: 9, unit: count}
relations:
- {kind: correlation, traits: [plant_height, tillers], r: 0.4}
- {kind: ratio, trait: x, of: [plant_height, grain_weight]}
"""


def with_card(root, kind):
    lib = root / LIB
    (root / "c").mkdir(exist_ok=True)
    (root / "c/card.yaml").write_text(CARD)
    traits = {"leaf_angle": {"status": "fixed", "parameter": "pitch"},
              "grain_weight": {"status": "none", "parameter": "no grain"}}
    (root / "c/foundation.py").write_text(f"LINK = {{'card': 'x', 'traits': {traits!r}}}\nimport nothing")
    man = {"kind": kind, "inputs": {k: {"path": f"c/{f}", "sha256": P._sha(root / "c" / f)}
                                    for k, f in (("card", "card.yaml"), ("foundation", "foundation.py"))}}
    (lib / "manifest.yaml").write_text(yaml.safe_dump(man))
    rows = [{"i": i, "group": g, "targets": {"plant_height": h, "tillers": 3.2}, "measured": {"plant_height": h + .01},
             "card_rows": {"plant_height": {"min": 1, "max": 2}}} for i, (g, h) in enumerate([("tall", 1.5), ("dwarf", .7)])]
    (lib / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)))


def test_the_card_and_what_the_library_used(crops, root):
    with_card(root, "batches")
    c = crops.card(LIB)
    got = [(t["trait"], t["plant_type"], t["use"], t["how"], t["reached"]) for t in c["traits"]]
    assert got == [("plant_height", "tall", "varied", None, [1.51, 1.51]), ("plant_height", "dwarf", "varied", None, [.71, .71]),
                   ("leaf_angle", None, "built", "pitch", None), ("grain_weight", None, "not used", "no grain", None),
                   ("tillers", None, "varied", None, None)]
    assert c["traits"][0]["sources"][0]["accessed"] == "2026-12-16" and c["plant_types"]["tall"] == "long straw"
    assert [(r["used"], r["why_not"]) for r in c["relations"]] == [
        (False, "batches do not apply correlations yet"), (False, "the library does not vary both traits")]
    assert not c["changed"] and c["link"]
    with_card(root, None)
    assert crops.card(LIB)["relations"][0]["used"]


def test_a_changed_or_missing_card_is_said(crops, root):
    with_card(root, "batches")
    (root / "c/card.yaml").write_text(CARD + "\n# edited")
    (root / "c/foundation.py").write_text("LINK = {}")
    c = crops.card(LIB)
    assert c["changed"] and not c["link"] and {t["use"] for t in c["traits"]} == {"varied", "unknown"}
    (root / "c/card.yaml").unlink()
    assert "gone" in crops.card(LIB)["error"]


def test_numbers_of_one_plant(crops, root):
    with_card(root, "batches")
    n = crops.numbers(LIB, 0)
    assert n["plant_type"] == "tall" and n["traits"][0] == {
        "trait": "plant_height", "unit": None, "target": 1.5, "min": 1, "max": 2, "measured": 1.51}
    assert crops.numbers(LIB, 9)["ok"] is False


def test_stored_pictures(crops):
    r = crops.pictures(LIB, [1, 0], ["side"])
    assert r["images"] == [{"src": f"sim/out/{LIB}/plants/plant_001.png", "caption": "Plant 1, side (g, 2.00 m)"}]
    assert r["missing"] == ["plant 0, side"]
    for plants, views in (([0], ["side"]), ([9], ["side"]), ([], ["side"]), ([1], ["back"]), ([1], [])):
        assert crops.pictures(LIB, plants, views)["ok"] is False
    assert crops.state(LIB, 1)["image"].endswith("plant_001.png") and crops.state(LIB, 0)["image"] is None


def test_a_cutout_is_the_plant_on_a_see_through_background(tmp_path):
    import numpy as np
    from PIL import Image

    from agml_viewer.plants import cutout
    a = np.full((100, 60, 3), 255, np.uint8)
    a[70:90, 20:30] = (40, 120, 30)                        # the plant, low in a tall white picture
    Image.fromarray(a).save(tmp_path / "p.png")
    cutout(tmp_path / "p.png", tmp_path / "c/p.png")
    c = np.asarray(Image.open(tmp_path / "c/p.png"))
    assert c.shape == (28, 18, 4) and c[0, 0, 3] == 0 and c[10, 8, 3] == 255


FORMS_CARD = """
identity:
  accepted_name: Triticum aestivum
  plant_types: {tall: {description: long straw}, dwarf: {description: short}}
  organ_forms:
    spike:
      awns:
        awned: {description: long awns, sources: [{ref: doi:1/x, quote: awns present}]}
        awnless: {description: no awns, sources: [{ref: doi:1/x, quote: both absent}]}
      shape:
        tapering: {description: narrows to the tip}
        clavate: {description: club shaped, types: [tall]}
traits:
- {trait: plant_height, min: 1, max: 2, unit: m, plant_type: tall}
- {trait: plant_height, min: 0.5, max: 1, unit: m, plant_type: dwarf}
- {trait: awn_length, organ_form: awned, min: 0.005, max: 0.098, unit: m}
- {trait: awn_length, organ_form: awnless, min: 0, max: 0, unit: m}
form_sizes: {tapering: no width per class, clavate: no width per class}
"""


def with_forms(root):
    """A run's library whose card has organ forms, its plant types file, and a hand edit."""
    run = root / "runs/r1"
    lib = run / "library/poaceae/triticum_aestivum"
    (run / "cards/crops/poaceae").mkdir(parents=True, exist_ok=True)
    (run / "cards/crops/poaceae/triticum_aestivum.yaml").write_text(FORMS_CARD)
    (run / "cards/hand_edits.yaml").write_text(yaml.safe_dump({"edits": [
        {"trait": "awn_length", "organ_form": "awned", "why": "copied from run 11", "date": "2026-12-27"}]}))
    (run / "memory/cards/triticum_aestivum").mkdir(parents=True, exist_ok=True)
    (run / "memory/cards/triticum_aestivum/plant_types.yaml").write_text(yaml.safe_dump({"characteristics": {
        "doi:1/x": [{"name": "Ear: scurs or awns", "form": "spike.awns"}, {"name": "Seed: color", "considered": "seed"}]}}))
    card = "runs/r1/cards/crops/poaceae/triticum_aestivum.yaml"
    (lib / "manifest.yaml").write_text(yaml.safe_dump({"inputs": {"card": {"path": card, "sha256": P._sha(root / card)}}}))
    rows = [{"i": 0, "group": "tall", "forms": {"spike.awns": "awned", "spike.shape": "clavate"}},
            {"i": 1, "group": "tall", "forms": {"spike.awns": "awned", "spike.shape": "tapering"}},
            {"i": 2, "group": "dwarf", "forms": {"spike.awns": "awned", "spike.shape": "fusiform"}}]
    (lib / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)))
    img = root / "sim/out/runs/r1/library/poaceae/triticum_aestivum/plants"
    img.mkdir(parents=True)
    (img / "close_000.png").write_bytes(b"png")
    return "runs/r1/library/poaceae/triticum_aestivum"


def test_plants_by_type_and_form(crops, root):
    lib = with_forms(root)
    r = crops.forms(lib)
    assert r["ok"] and r["types"] == ["tall", "dwarf"] and [a["slot"] for a in r["aspects"]] == ["spike.awns", "spike.shape"]
    awns, shape = r["aspects"]
    assert awns["cells"]["tall"]["awned"] == {"plants": [0, 1], "image": "sim/out/" + lib + "/plants/close_000.png"}
    assert awns["missing"] == [["tall", "awnless"], ["dwarf", "awnless"]]        # the library has no awnless ear
    assert shape["cells"]["tall"]["clavate"]["plants"] == [0] and shape["cells"]["dwarf"]["tapering"]["plants"] == []
    assert shape["other"] == {"fusiform": [2]}            # a form the card does not have
    assert crops.forms(lib, "back")["ok"] is False


def test_the_card_shows_organ_forms_what_sources_grade_and_hand_edits(crops, root):
    lib = with_forms(root)
    c = crops.card(lib)
    assert [(a["slot"], [f["id"] for f in a["forms"]]) for a in c["organ_forms"]] == [
        ("spike.awns", ["awned", "awnless"]), ("spike.shape", ["tapering", "clavate"])]
    assert c["organ_forms"][1]["forms"][1]["types"] == ["tall"] and c["form_sizes"]["tapering"] == "no width per class"
    assert c["characteristics"] == {"doi:1/x": [{"name": "Ear: scurs or awns", "to": "spike.awns"},
                                                {"name": "Seed: color", "to": "considered: seed"}]}
    hand = {(t["trait"], t["organ_form"]): t["by_hand"] for t in c["traits"]}
    assert hand[("awn_length", "awned")] == "copied from run 11" and hand[("awn_length", "awnless")] is None
    assert hand[("plant_height", None)] is None and len(c["hand_edits"]) == 1


def test_a_card_outside_a_run_has_no_hand_edits_or_characteristics(crops, root):
    with_card(root, "batches")
    c = crops.card(LIB)
    assert c["hand_edits"] == [] and c["characteristics"] == {} and c["organ_forms"] == []


def staged(root):
    """The v2 library grown through BBCH 1 and 9: stages in the manifest and the records, pictures per stage."""
    d = root / LIB
    (d / "manifest.yaml").write_text(yaml.safe_dump({"variant": "v2", "stages": {1: 15.0, 9: 120.0}}))
    rows = [{"i": i, "group": "g", "seed": i, "measured": {"plant_height": 1.0},
             "stages": {"1": {"age": 15.0, "measured": {"plant_height": 0.1}},
                        "9": {"age": 120.0, "measured": {"plant_height": 1.0}}}} for i in range(3)]
    (d / "plants.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    img = root / "sim/out" / LIB / "plants"
    for b in (1, 9):
        (img / f"plant_001_s{b}.png").write_bytes(b"png")


def test_pictures_and_growth_of_a_staged_library(crops, root):
    staged(root)
    assert crops.stages(LIB) == {1: 15.0, 9: 120.0}
    r = crops.pictures(LIB, [1], ["side"], stage=1)
    assert r["images"] == [{"src": f"sim/out/{LIB}/plants/plant_001_s1.png", "caption": "Plant 1, BBCH 1, side (g, 0.10 m)"}]
    assert "stage is one of BBCH 1, 9" in crops.pictures(LIB, [1], ["side"], stage=5)["error"]
    g = crops.growth(LIB, 1)
    assert [x["caption"] for x in g["images"]] == ["Plant 1, BBCH 1, 15 days, 0.10 m", "Plant 1, BBCH 9, 120 days, 1.00 m"]
    assert crops.growth(LIB, 0)["ok"] is False                                 # no pictures of its stages


def test_a_library_at_one_age_has_no_stages(crops):
    assert crops.stages(LIB) == {} and "one age" in crops.growth(LIB, 1)["error"]
    assert "one age" in crops.pictures(LIB, [1], ["side"], stage=1)["error"]
    assert crops.pictures(LIB, [1], ["side"])["ok"]

