"""Growth stages (28 Dec): one plant grown through every BBCH stage of the library (build.stage_records), each stage
compared with the card as it is at that stage (batch.card_at, compare_stages), staged batches assembled with their
pictures per stage. No Helios: a fake build file whose plant grows with the age."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

LIB = Path(__file__).parents[1] / "sim" / "library"
sys.path.insert(0, str(LIB))
import batch  # noqa: E402
import build  # noqa: E402

SRC = [{"ref": "https://example.org", "quote": "q", "accessed": "2026-12-28"}]
LEAFY = ["stem", "leaf"]
CARD = {"identity": {"accepted_name": "Triticum aestivum", "form": "tillering_grass"},
        "organs": {"stem": "plant", "leaf": "stem", "inflorescence": "stem"},
        "development": {"stages": [
            {"bbch": 1, "days_after_sowing": {"min": 10, "max": 20}, "organs_present": LEAFY},
            {"bbch": 5, "days_after_sowing": {"min": 50, "max": 70}, "organs_present": LEAFY + ["inflorescence"]},
            {"bbch": 9, "days_after_sowing": {"min": 110, "max": 130}, "organs_present": LEAFY + ["inflorescence"]}]},
        "traits": [{"trait": "plant_height", "min": 0.6, "max": 1.0, "unit": "m", "sources": SRC},
                   {"trait": "plant_height", "min": 0.05, "max": 0.2, "unit": "m", "stage": 1, "sources": SRC},
                   {"trait": "plant_height", "min": 0.4, "max": 0.9, "unit": "m", "stage": 5, "sources": SRC}]}


class Built:
    """What fd.build returns: (ctx, plant architecture, plant id), with the plant's height and age on it."""
    def __init__(self, h, age):
        self.h, self.age = h, age
        self.ctx = SimpleNamespace(getAllUUIDs=lambda: [1], sumPrimitiveSurfaceArea=lambda u: 1.0)
        self.pa = SimpleNamespace(getAllPlantUUIDs=lambda pid: [1])

    def __iter__(self):
        return iter((self.ctx, self.pa, 0))


def fake_fd(grow=lambda age: min(1.0, age / 120)):
    """A build file whose plant is knob * grow(age) tall: the knob is calibrated on the last stage only."""
    calls = []

    def build_(s, k, age, seed, variant):
        calls.append(("build", k, age))
        b = Built(k * grow(age), age)
        return b.ctx, b.pa, b
    fd = SimpleNamespace(
        HEIGHT_KNOB={"parameter": "k", "trials": [1.0, 2.0], "range": [0.1, 5.0]}, SAMPLED={"plant_height": None},
        settings=lambda t, variant: {"t": t["plant_height"]},
        prepare=lambda s, age, seed, variant: dict(s, age=age),
        height_target=lambda t, variant: t["plant_height"],
        height=lambda ctx, pa, b: b.h,
        build=build_,
        measure=lambda ctx, pa, b, s, variant: ({"plant_height": round(b.h, 6)}, {"age_seen": s["age"]}))
    return fd, calls


AGES = {1: 15.0, 5: 60.0, 9: 120.0}
P = {"group": "tall", "targets": {"plant_height": 0.8}, "card_rows": {}}


def test_stage_ages_and_the_card_at_each_stage():
    assert batch.run_stages(CARD, "1,5,9") == AGES and batch.run_stages(CARD, "") == {}
    assert [r["max"] for r in batch.card_at(CARD, 1)["traits"]] == [0.2]
    assert [r["max"] for r in batch.card_at(CARD, 9)["traits"]] == [1.0]         # no stage: ripening and after
    assert batch.card_at(CARD, 3)["traits"] == []                                # no row at 3: nothing compared
    assert batch.mature_card(CARD, AGES)["traits"] == batch.card_at(CARD, 9)["traits"]
    assert batch.mature_card(CARD, {}) is CARD


def test_one_plant_is_grown_through_every_stage_with_the_last_stages_knob():
    fd, calls = fake_fd()
    seen = []
    rec = build.stage_records(fd, {}, P, 0, 7, "tall", AGES, on_built=lambda b, bt, ex: seen.append((b, ex["age_seen"])))
    assert seen == [(9, 120.0), (1, 15.0), (5, 60.0)]                             # the last stage first
    k = rec["height_knob"]["k"]
    assert abs(k - 0.8) < 1e-9 and {c[1] for c in calls[3:]} == {k}              # calibrated once, kept after
    assert list(rec["stages"]) == ["1", "5", "9"]
    assert rec["stages"]["1"] == {"age": 15.0, "measured": {"plant_height": 0.1}, "extra": {"age_seen": 15.0}}
    assert rec["stages"]["9"]["measured"] == rec["measured"] == {"plant_height": 0.8}


def test_each_stage_is_compared_with_its_own_rows():
    fd, _ = fake_fd()
    rec = build.stage_records(fd, {}, P, 0, 7, "tall", AGES)
    r = batch.compare_stages(CARD, rec, {}, "tall", {})
    assert r["kept"] and r["stage_kept"] == {"1": True, "5": True, "9": True}
    fd, _ = fake_fd(grow=lambda age: 1.0)                                         # full height from the seedling
    rec = build.stage_records(fd, {}, P, 0, 7, "tall", AGES)
    r = batch.compare_stages(CARD, rec, {}, "tall", {})
    assert not r["kept"] and r["stage_kept"] == {"1": False, "5": True, "9": True}
    assert r["outside"][0]["stage"] == 1 and r["outside"][0]["range"] == [0.05, 0.2]


def test_an_organ_before_its_stage_is_a_fault():
    org = {"count": 1, "top_z": 0.5, "bottom_z": 0.0, "base_z_med": 0.1, "length_med": 0.05, "angle_med": 60.0,
           "arch_med": 0.0, "beside_med": 0.01, "inside_share": 0.0, "bases": [], "tips": []}
    rec = {"forms": None, "stages": {"1": {"measured": {}, "structure": {"axis": "stem", "organs": {
        "stem": org, "leaf": org, "inflorescence": org}}}}}
    r = batch.compare_stages(CARD, rec, {}, "tall", {})
    assert not r["kept"] and r["faults"] == ["BBCH 1: the plant has a inflorescence, but the card has none at this "
                                             "stage (development.stages organs_present)"]


def test_a_staged_batch_plant_is_rendered_at_every_stage_and_recorded(tmp_path, monkeypatch):
    fd, _ = fake_fd()
    made = []
    monkeypatch.setattr(build, "render", lambda built, path, **k: (made.append(Path(path).name), Path(path).write_text("png")))
    monkeypatch.setattr(batch, "render_top", lambda built, path, *a, **k: (made.append(Path(path).name), Path(path).write_text("png")))
    monkeypatch.setattr(batch, "sharpest_turn", lambda built, link: 10.0)
    monkeypatch.setattr(batch, "top_of", lambda built: 1.0)
    a = argparse.Namespace(stages="1,5,9", type="tall", no_render=False)
    recs = []
    batch.grow_staged(a, fd, {}, CARD, dict(P, aimed=None), 0, 1, tmp_path, recs)
    assert recs[0]["kept"] and recs[0]["sharpest_turn"] == 10.0 and set(recs[0]["stages"]) == {"1", "5", "9"}
    assert {"side_000_s1.png", "top_000_s5.png", "side_000_s9.png"} <= set(made)
    assert (tmp_path / "side_000.png").exists()                                   # the last stage, as one age has


def test_assemble_keeps_the_stages_and_each_stages_pictures(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch.core, "read_link", lambda d: {})
    monkeypatch.setattr(batch, "load_card", lambda p: CARD)
    monkeypatch.setattr(batch, "renders_dir", lambda lib: tmp_path / "renders")
    f = tmp_path / "memory/sim/x/foundation.py"; f.parent.mkdir(parents=True); f.write_text("code")
    c = tmp_path / "card.yaml"; c.write_text("c")
    lib = tmp_path / "library" / "poaceae" / "x"; (lib / "batches").mkdir(parents=True)
    inputs = {"foundation": {"path": "memory/sim/x/foundation.py", "sha256": batch.core.sha256(f)},
              "card": {"path": "card.yaml", "sha256": batch.core.sha256(c)}}
    head = {"id": "b01", "plant_type": "tall", "n": 1, "seed": 1, "design": {"stages": AGES, "aim": {}}, "kept": 1,
            "finished": "now", "inputs": inputs}
    (lib / "batches" / "b01.yaml").write_text(yaml.safe_dump(head))
    fd, _ = fake_fd()
    rec = build.stage_records(fd, {}, P, 0, 1000, "tall", AGES)
    (lib / "batches" / "b01.jsonl").write_text(json.dumps({"j": 0, **rec, "kept": True, "outside": [], "faults": []}) + "\n")
    rd = tmp_path / "renders" / "batches" / "b01"; rd.mkdir(parents=True)
    for b in AGES:
        (rd / f"side_000_s{b}.png").write_text("png")
    man = batch.assemble(lib)
    assert man["stages"] == AGES and (tmp_path / "renders/plants/plant_000_s1.png").exists()
    cov = yaml.safe_load((lib / "coverage.yaml").read_text())
    assert cov["tall"]["traits"]["plant_height"]["range"] == [0.6, 1.0]          # the last stage's rows
    assert cov["stages"][1]["tall"]["traits"]["plant_height"]["range"] == [0.05, 0.2]
    assert batch.summary(lib)["stage_coverage"][1] == {"tall": cov["stages"][1]["tall"]["mean_spanned"]}


def test_strips_take_one_plant_per_type_and_the_middle_test_plant(tmp_path, monkeypatch):
    e = lambda kind, i, g: {"kind": kind, "plant": {"i": i, "group": g}}
    entries = [e("library", 0, "tall"), e("library", 1, "tall"), e("library", 2, "semi_dwarf"),
               e("test_pushed", 0, "tall"), e("test_middle", 3, "tall"), e("library", 4, "semi_dwarf")]
    got = batch.strip_plants(entries, 4)
    assert [(x["kind"], x["plant"]["i"]) for x in got] == [("library", 0), ("library", 2), ("test_middle", 3),
                                                           ("library", 1)]
    fd, _ = fake_fd()
    monkeypatch.setattr(build, "render", lambda built, path, **k: Path(path).write_text("png"))
    monkeypatch.setattr(batch, "sharpest_turn", lambda built, link: 5.0)
    monkeypatch.setattr(batch, "top_of", lambda built: built[2].h)
    p = dict(P, i=0, seed=1000)
    strips = batch.review_strips(fd, {}, CARD, [{"kind": "library", "plant": p}], AGES, tmp_path, lambda q: "tall", 4)
    s = strips[0]
    assert s["label"] == "S1" and s["stage_kept"] == {"1": True, "5": True, "9": True}
    assert s["stages"]["1"]["height_m"] == 0.1 and (tmp_path / "S1_side_s1.png").exists()
    assert batch.stage_frame(0.1) > 0.1 and batch.stage_frame(0.0) == 0.05


def test_review_plants_are_spread_over_stages_in_groups_of_three():
    ages = {b: 10.0 * b for b in range(1, 10)}
    entries = [{"kind": "library"}] * 12 + [{"kind": "test_middle"}, {"kind": "test_pushed"}, {"kind": "test_pushed"}]
    got = batch.review_stages(entries, ages)
    assert got[:12] == [9, 9, 9, 6, 6, 6, 4, 4, 4, 1, 1, 1]       # the first (form-covering) plants at the last stage
    assert got[12:] == [9, 6, 4]                                   # the hidden tests over the same stages
    assert batch.review_stages([{"kind": "library"}] * 2, ages) == [9, 9]   # too few for groups: the last stage


def test_a_plant_rejected_at_the_last_stage_is_not_grown_at_the_earlier_ones(tmp_path, monkeypatch):
    """29 Dec: the last stage is grown and compared first; a plant outside the card there skips the earlier stages."""
    fd, calls = fake_fd()
    seen = []
    rec = build.stage_records(fd, {}, P, 0, 7, "tall", AGES, on_built=lambda b, bt, ex: seen.append(b),
                              last_kept=lambda r: False)
    assert seen == [9] and list(rec["stages"]) == ["9"] and {c[2] for c in calls} == {120.0}
    fd, _ = fake_fd()
    rec = build.stage_records(fd, {}, P, 0, 7, "tall", AGES, last_kept=lambda r: list(r["stages"]) == ["9"])
    assert list(rec["stages"]) == ["1", "5", "9"]                                  # kept at the last: every stage

    monkeypatch.setattr(build, "render", lambda built, path, **k: Path(path).write_text("png"))
    monkeypatch.setattr(batch, "render_top", lambda built, path, *a, **k: Path(path).write_text("png"))
    monkeypatch.setattr(batch, "sharpest_turn", lambda built, link: 10.0)
    monkeypatch.setattr(batch, "top_of", lambda built: 1.0)
    a = argparse.Namespace(stages="1,5,9", type="tall", no_render=False)
    recs = []
    batch.grow_staged(a, fd, {}, CARD, dict(P, targets={"plant_height": 1.3}, aimed=None), 0, 1, tmp_path, recs)
    r = recs[0]                                                                    # 1.3 m: outside 0.6-1.0 at BBCH 9
    assert not r["kept"] and list(r["stages"]) == ["9"] and r["stage_kept"] == {"9": False}
    assert r["outside"][0]["stage"] == 9 and not (tmp_path / "side_000_s1.png").exists()
    recs = []
    batch.grow_staged(a, fd, {}, CARD, dict(P, aimed=None), 1, 1, tmp_path, recs)  # inside at every stage
    assert recs[0]["kept"] and set(recs[0]["stages"]) == {"1", "5", "9"}


def test_batch_numbers_continue_from_the_highest_and_stages_split_libraries():
    """29 Dec: a batch moved out of a library must not make the next batch reuse a number; a batch grown at one age
    is not part of a library whose newest batch was grown through the stages."""
    prev = [({"id": "b01"}, []), ({"id": "b03"}, [])]
    assert batch.next_batch_number(prev) == 4 and batch.next_batch_number([]) == 1
    assert batch.batch_stages({"design": {"stages": {9: 120.0, 1: 15.0}}}) == [1, 9]
    assert batch.batch_stages({"design": {}}) == []
