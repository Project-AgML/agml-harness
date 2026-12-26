"""The batch loop (sim/library/batch.py): wide and aimed targets, the compare step, coverage and its gaps, and the
batch library tools (no Helios: plants are records)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

LIB = Path(__file__).parents[1] / "sim" / "library"
sys.path.insert(0, str(LIB))
import batch  # noqa: E402

SRC = [{"ref": "https://example.org", "quote": "q", "accessed": "2026-12-15"}]
CARD = {"identity": {"accepted_name": "Glycine max", "form": "upright_herb",
                     "groups": {"determinate": "stem ends in a raceme", "indeterminate": "stem keeps growing"}},
        "traits": [{"trait": "plant_height", "min": 0.5, "max": 1.0, "unit": "m", "sources": SRC},
                   {"trait": "plant_height", "min": 0.8, "max": 1.5, "unit": "m", "group": "indeterminate", "sources": SRC},
                   {"trait": "leaflet_length", "min": 0.04, "max": 0.12, "unit": "m", "sources": SRC}],
        "architecture": [{"organ": "pod", "attached_to": "stem", "direction": "pendulous", "sources": SRC}]}
SAMPLED = {"plant_height": "group", "leaflet_length": None}


def test_real_range_prefers_the_plant_types_own_rows():
    assert batch.real_range(CARD, "plant_height", "indeterminate") == (0.8, 1.5)
    assert batch.real_range(CARD, "plant_height", "determinate") == (0.5, 1.0)       # the untyped row
    assert batch.real_range(CARD, "leaflet_length", "indeterminate") == (0.04, 0.12)
    assert batch.real_range(CARD, "pod_length", None) is None


def test_wide_targets_reach_past_both_ends_and_regenerate():
    ps = batch.sample_targets(CARD, SAMPLED, "determinate", 60, seed=3)
    h = [p["targets"]["plant_height"] for p in ps]
    assert min(h) < 0.5 and max(h) > 1.0 and min(h) >= 0.5 - 0.15 * 0.5 - 1e-9 and max(h) <= 1.0 + 0.075 + 1e-9
    assert all(p["group"] == "determinate" and p["aimed"] is None for p in ps)
    again = batch.sample_targets(CARD, SAMPLED, "determinate", 60, seed=3)
    assert [p["targets"] for p in again] == [p["targets"] for p in ps]
    ind = batch.sample_targets(CARD, SAMPLED, "indeterminate", 20, seed=3)
    assert min(p["targets"]["plant_height"] for p in ind) > 0.6                          # its own row, widened


def test_aimed_targets_land_in_the_gaps_and_the_rest_inside():
    aim = {"plant_height": [[0.9, 1.0]], "leaflet_length": [[0.04, 0.05], [0.11, 0.12]]}
    ps = batch.sample_targets(CARD, SAMPLED, "determinate", 40, seed=1, aim=aim)
    for p in ps:
        t = p["targets"]
        if p["aimed"] == "plant_height":
            assert 0.9 <= t["plant_height"] <= 1.0 and 0.04 <= t["leaflet_length"] <= 0.12
        else:
            assert p["aimed"] == "leaflet_length" and 0.5 <= t["plant_height"] <= 1.0
            assert 0.04 <= t["leaflet_length"] <= 0.05 or 0.11 <= t["leaflet_length"] <= 0.12
    assert {p["aimed"] for p in ps} == {"plant_height", "leaflet_length"}


def plant(h, ll, group="determinate", structure=None, **extra):
    return {"group": group, "measured": {"plant_height": h, "leaflet_length": ll, "unranged": 5.0, **extra},
            "structure": structure}


def test_compare_keeps_only_plants_inside_every_range():
    r = batch.compare(CARD, plant(0.7, 0.08), {}, "determinate")
    assert r == {"kept": True, "outside": [], "faults": []}
    r = batch.compare(CARD, plant(1.25, 0.02), {}, "determinate")
    assert not r["kept"] and [o["trait"] for o in r["outside"]] == ["plant_height", "leaflet_length"]   # farthest first
    assert r["outside"][0]["far"] == 0.5
    assert batch.compare(CARD, plant(1.25, 0.08, "indeterminate"), {}, "indeterminate")["kept"]
    link = {"traits": {"plant_height": {"measured_as": "height with the ear"}}}
    assert batch.compare(CARD, plant(9.0, 0.08), link, "determinate")["kept"]          # not the card's quantity
    r = batch.compare(CARD, plant(0.7, 0.08), {}, "determinate", turn=150.0)
    assert not r["kept"] and "fold" in r["faults"][0]


def test_compare_faults_from_architecture_and_general_rules():
    org = {"count": 4, "top_z": 0.5, "bottom_z": 0.2, "base_z_med": 0.3, "length_med": 0.05, "angle_med": 20.0,
           "arch_med": 0.0, "beside_med": 0.01, "inside_share": 0.0, "bases": [], "tips": []}
    st = {"axis": "stem", "organs": {"pod": org, "stem": dict(org, bottom_z=-0.2)}}
    r = batch.compare(CARD, plant(0.7, 0.08, structure=st), {}, "determinate")
    assert not r["kept"] and any("pod points 20 deg" in f for f in r["faults"]) and any("below ground" in f for f in r["faults"])


def test_turn_angles():
    line = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2]], float)
    assert batch.turn_angles(line).tolist() == [0.0]
    fold = np.array([[0, 0, 0], [0, 0, 1], [0.1, 0, 0.2]], float)
    assert batch.turn_angles(fold)[0] > 150


def test_gaps_and_coverage():
    assert batch.gaps_of(0, 10, [0.5, 5.5, 9.9]) == (3, [[1.0, 5.0], [6.0, 9.0]])
    assert batch.gaps_of(0, 10, []) == (0, [[0.0, 10.0]])
    kept = [dict(plant(h, 0.08), i=i) for i, h in enumerate([0.5, 0.6, 0.7])]
    cov = batch.coverage(CARD, {}, kept)["determinate"]
    ph = cov["traits"]["plant_height"]
    assert cov["kept"] == 3 and ph["spanned"] == 0.4 and ph["parts"] == "3 of 10" and ph["gaps"][-1][1] == 1.0
    assert "unranged" not in cov["traits"]
    one = {"traits": [{"trait": "plant_height", "min": 1.0, "max": 1.0, "unit": "count"}]}
    assert batch.coverage(one, {}, [dict(plant(1.0, 0.0), i=0)])["determinate"]["traits"]["plant_height"]["spanned"] == 1.0
    aim = batch.aim_from({"determinate": cov}, "determinate", SAMPLED, CARD)
    assert set(aim) == {"plant_height", "leaflet_length"}


def test_middle_plant_and_push_traits():
    ps = [{"group": "determinate", "targets": {"plant_height": h, "leaflet_length": 0.08}} for h in (0.5, 0.76, 1.0)]
    assert batch.middle_plant(CARD, ps, SAMPLED)["targets"]["plant_height"] == 0.76
    assert batch.push_traits(CARD, {"leaflet_length": None, "plant_height": None, "other": None})[:2] == \
        ["plant_height", "leaflet_length"]                                              # build sizes first


def test_summary_and_library_dir(tmp_path):
    lib = tmp_path / "library" / "fabaceae" / "glycine_max"
    assert batch.library_dir_error(lib) is None
    assert "library/<family>/<genus_species>" in batch.library_dir_error(lib / "v1")
    (lib / "batches").mkdir(parents=True)
    head = {"id": "b01", "plant_type": "determinate", "n": 3, "seed": 1, "design": {"aim": {}}, "kept": 1, "seconds": 2}
    import yaml
    (lib / "batches" / "b01.yaml").write_text(yaml.safe_dump(head))
    recs = [{"j": 0, "kept": True, "outside": [], "faults": []},
            {"j": 1, "kept": False, "outside": [{"trait": "plant_height", "value": 2.0, "range": [0.5, 1.0], "far": 2.0}], "faults": []},
            {"j": 2, "kept": False, "outside": [], "faults": ["pod points 20 deg from horizontal (card: pendulous, -90 to -60)"]}]
    (lib / "batches" / "b01.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    s = batch.summary(lib)
    assert s["kept"] == "1 of 3" and s["farthest_out"][0]["plant"] == 1
    assert set(s["rejected_because"]) == {"plant_height outside its range", "pod points # deg from horizontal"}


def _box(x0, y0, z0, x1, y1, z1):
    return np.array([[x0, y0, z0], [x1, y1, z1], [x0, y1, z1]], float)


def test_main_shoot_keeps_what_is_joined_to_the_stem_above_the_crown():
    axis = np.array([[0.0, 0.0, z] for z in np.arange(0.0, 1.0, 0.002)])         # the main stem, 1 m
    prims = [
        _box(0.0, 0.0, 0.5, 0.2, 0.0, 0.55),     # 0 a leaf on the stem
        _box(0.2, 0.0, 0.55, 0.3, 0.0, 0.6),     # 1 joined to leaf 0: kept
        _box(0.0, 0.0, 0.01, 0.05, 0.0, 0.02),   # 2 at the crown, touching the stem: kept, joins nothing
        _box(0.05, 0.0, 0.02, 0.06, 0.0, 0.6),   # 3 a tiller touching only part 2 at the crown: not kept
        _box(0.06, 0.0, 0.6, 0.2, 0.1, 0.7),     # 4 a leaf of that tiller: not kept
        _box(0.5, 0.5, 0.5, 0.6, 0.6, 0.6),      # 5 far away: not kept
    ]
    keep = batch.joined(prims, axis, crown_z=0.08)
    assert keep == [0, 1, 2]
    assert batch.joined([], axis, 0.08) == [] and batch.joined(prims, None, 0.08) == []


def test_densify_spaces_points_along_a_line():
    d = batch._densify(np.array([[0, 0, 0], [0, 0, 0.1]], float), step=0.01)
    assert len(d) == 11 and np.allclose(d[-1], [0, 0, 0.1])


def test_a_trait_the_build_does_not_set_does_not_reject():
    link = {"traits": {"leaflet_length": {"status": "fixed", "reason": "the Helios leaflet has no length of its own"}}}
    r = batch.compare(CARD, plant(0.7, 0.30), link, "determinate")
    assert r["kept"] and r["outside"] == [] and r["outside_unset"][0]["trait"] == "leaflet_length"
    r = batch.compare(CARD, plant(1.25, 0.30), link, "determinate")          # a set trait still rejects
    assert not r["kept"] and [o["trait"] for o in r["outside"]] == ["plant_height"]


def test_a_tiller_leaning_on_the_main_stem_keeps_its_own_parts():
    main = np.array([[0.0, 0.0, z] for z in np.arange(0.0, 1.0, 0.002)])
    tiller = np.array([[0.0 + 0.2 * z, 0.0, z] for z in np.arange(0.0, 0.8, 0.002)])   # leans away from the base
    prims = [
        _box(-0.1, 0.0, 0.6, 0.0, 0.0, 0.62),    # 0 a leaf on the main stem
        _box(0.002, 0.0, 0.3, 0.06, 0.0, 0.31),  # 1 touches the main stem and the tiller (z 0.3: tiller at x 0.06)
        _box(0.16, 0.0, 0.78, 0.2, 0.0, 0.8),    # 2 the tiller's ear, far from the main stem
        _box(0.10, 0.0, 0.5, 0.16, 0.0, 0.52),   # 3 on the tiller at z 0.5 (x 0.10)
    ]
    own = batch.split(prims, [main, tiller], crown_z=0.08)
    assert own[0] == 0 and own[2] == 1 and own[3] == 1
    assert batch.joined(prims, main, 0.08, others=[tiller]) == [i for i in range(4) if own[i] == 0]
    assert 2 not in batch.joined(prims, main, 0.08, others=[tiller])


def test_assemble_now_takes_the_batches_of_the_files_as_they_are(tmp_path, monkeypatch):
    import yaml
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch.core, "read_link", lambda d: {})
    monkeypatch.setattr(batch, "load_card", lambda p: {})
    monkeypatch.setattr(batch, "coverage", lambda card, link, kept: {})
    monkeypatch.setattr(batch, "renders_dir", lambda lib: tmp_path / "renders")
    f = tmp_path / "memory/sim/x/foundation.py"; f.parent.mkdir(parents=True); c = tmp_path / "card.yaml"; c.write_text("c")
    lib = tmp_path / "library" / "poaceae" / "x"; (lib / "batches").mkdir(parents=True)
    def grow(bid, code):
        f.write_text(code)
        inputs = {"foundation": {"path": "memory/sim/x/foundation.py", "sha256": batch.core.sha256(f)},
                  "card": {"path": "card.yaml", "sha256": batch.core.sha256(c)}}
        head = {"id": bid, "plant_type": "t", "n": 2, "seed": 1, "design": {}, "kept": 1, "finished": "now", "inputs": inputs}
        (lib / "batches" / f"{bid}.yaml").write_text(yaml.safe_dump(head))
        (lib / "batches" / f"{bid}.jsonl").write_text(json.dumps({"j": 0, "kept": True, "outside": [], "faults": []}) + "\n"
                                                    + json.dumps({"j": 1, "kept": False, "outside": [], "faults": []}) + "\n")
    grow("b01", "best"); grow("b02", "best"); grow("b03", "worse")
    assert [b["id"] for b in batch.assemble(lib)["batches"]] == ["b03"]          # the latest batch's inputs
    f.write_text("best")                                                            # the best build file put back
    man = batch.assemble(lib, now=True)
    assert [b["id"] for b in man["batches"]] == ["b01", "b02"] and man["plants"]["count"] == 2
    assert [b["id"] for b in man["superseded"]] == ["b03"]
    f.write_text("something else")
    with pytest.raises(SystemExit, match="no batch"):
        batch.assemble(lib, now=True)


def test_finish_grows_one_batch_per_type_only_when_an_input_changed(tmp_path, monkeypatch):
    """18 Dec night run: grow and fix 1 both ended on an edit no batch had grown, so neither round had a library to
    check. finish grows it (each plant type, from the files as they are now); a current library is left alone."""
    import argparse
    import yaml
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "load_card", lambda p: {})
    monkeypatch.setattr(batch, "_cards", lambda: argparse.Namespace(plant_types=lambda card: {"tall": {}, "semi_dwarf": {}}))
    grown = []
    monkeypatch.setattr(batch, "cmd_grow", lambda a: grown.append((a.type, a.n, a.built_by, a.link_dir)))
    f = tmp_path / "memory/sim/x/foundation.py"; f.parent.mkdir(parents=True); f.write_text("v1")
    c = tmp_path / "card.yaml"; c.write_text("c")
    lib = tmp_path / "library" / "poaceae" / "x"; (lib / "batches").mkdir(parents=True)
    assert batch.stale_inputs(lib) == []                                          # no batches: nothing to finish
    inputs = {"foundation": {"path": "memory/sim/x/foundation.py", "sha256": batch.core.sha256(f)},
              "card": {"path": "card.yaml", "sha256": batch.core.sha256(c)}}
    (lib / "batches" / "b01.yaml").write_text(yaml.safe_dump({"id": "b01", "inputs": inputs}))
    (lib / "batches" / "b01.jsonl").write_text("")
    batch.cmd_finish(argparse.Namespace(library=lib, n=100))
    assert grown == []                                                            # current: no batch grown
    f.write_text("v2, the builder's last edit")
    assert batch.stale_inputs(lib) == ["memory/sim/x/foundation.py"]
    batch.cmd_finish(argparse.Namespace(library=lib, n=100))
    assert [(t, n) for t, n, _, _ in grown] == [("tall", 100), ("semi_dwarf", 100)]
    assert all("launcher" in b for _, _, b, _ in grown) and grown[0][3] == f.parent


def test_stale_is_measured_against_what_the_library_was_assembled_from(tmp_path, monkeypatch):
    """20 Dec: the best round's build file was put back, but its batches predated a card fix, so assembling found none
    and the library stayed the worse round's. Against the manifest the library is stale and finish grows it; after a
    restore that did assemble (manifest = files now) nothing is grown, even though the last batch is the worse round's."""
    import yaml
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    f = tmp_path / "memory/sim/x/foundation.py"; f.parent.mkdir(parents=True); f.write_text("best")
    lib = tmp_path / "library" / "poaceae" / "x"; (lib / "batches").mkdir(parents=True)
    now = {"foundation": {"path": "memory/sim/x/foundation.py", "sha256": batch.core.sha256(f)}}
    worse = {"foundation": {"path": "memory/sim/x/foundation.py", "sha256": "worse"}}
    (lib / "batches" / "b02.yaml").write_text(yaml.safe_dump({"id": "b02", "inputs": worse}))
    (lib / "batches" / "b02.jsonl").write_text("")
    (lib / "manifest.yaml").write_text(yaml.safe_dump({"inputs": worse}))
    assert batch.stale_inputs(lib) == ["memory/sim/x/foundation.py"]            # assembling failed: grow
    (lib / "manifest.yaml").write_text(yaml.safe_dump({"inputs": now}))
    assert batch.stale_inputs(lib) == []                                        # assembled from the best: current


def test_finish_waits_for_a_batch_still_growing_and_then_counts_it(tmp_path, monkeypatch):
    """18 Dec: fix 1 ended with its batch still growing; finish started a second batch into the same library (both
    would write the same bNN). finish now waits for it; that batch makes the library current, so nothing is grown."""
    import argparse
    seen = iter([[123], [123], []])
    monkeypatch.setattr(batch, "growing", lambda lib: next(seen))
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)
    monkeypatch.setattr(batch, "stale_inputs", lambda lib: [])            # the session's batch grew the last edit
    monkeypatch.setattr(batch, "cmd_grow", lambda a: pytest.fail("grew a second batch"))
    batch.cmd_finish(argparse.Namespace(library=tmp_path, n=100, wait=60))
    monkeypatch.setattr(batch, "growing", lambda lib: [123])
    clock = iter(range(0, 10**6, 100))
    monkeypatch.setattr(batch.time, "time", lambda: next(clock))
    with pytest.raises(SystemExit, match="still growing"):
        batch.cmd_finish(argparse.Namespace(library=tmp_path, n=100, wait=60))


def test_growing_ignores_other_libraries_and_itself(tmp_path):
    assert batch.growing(tmp_path / "library" / "poaceae" / "nothing_grows_here") == []


# ---- organ forms ---------------------------------------------------------------------------------------------------

FCARD = {"identity": {"accepted_name": "Triticum aestivum", "form": "tillering_grass",
                      "groups": {"tall": "no Rht", "semi_dwarf": "Rht"},
                      "organ_forms": {"inflorescence": {"awned": {"description": "awns"},
                                                        "awnless": {"description": "none", "types": ["semi_dwarf"]}},
                                      "leaf": {"erect": {"description": "up"}, "drooping": {"description": "down"}}}},
         "traits": [{"trait": "plant_height", "min": 0.5, "max": 1.0, "unit": "m", "sources": SRC},
                    {"trait": "awn_length", "min": 0.03, "max": 0.10, "unit": "m", "organ_form": "awned", "sources": SRC},
                    {"trait": "inflorescence_length", "min": 0.08, "max": 0.12, "unit": "m", "sources": SRC},
                    {"trait": "inflorescence_length", "min": 0.06, "max": 0.09, "unit": "m", "organ_form": "awnless",
                     "sources": SRC}],
         "architecture": [{"organ": "awn", "attached_to": "spikelet", "direction": "upward", "organ_form": "awned",
                           "sources": SRC}]}


def test_forms_are_drawn_in_turn_and_regenerate():
    ps = batch.sample_targets(FCARD, {"plant_height": None}, "semi_dwarf", 8, seed=4)
    combos = [tuple(sorted(p["forms"].items())) for p in ps]
    assert len(set(combos)) == 4 and all(combos.count(c) == 2 for c in set(combos))   # 2 ear x 2 leaf forms
    assert [p["forms"] for p in batch.sample_targets(FCARD, {"plant_height": None}, "semi_dwarf", 8, seed=4)] == \
        [p["forms"] for p in ps]
    tall = batch.sample_targets(FCARD, {"plant_height": None}, "tall", 6, seed=4)
    assert {p["forms"]["inflorescence"] for p in tall} == {"awned"}                   # awnless: semi-dwarf only
    plain = batch.sample_targets(CARD, SAMPLED, "determinate", 5, seed=3)
    assert all("forms" not in p for p in plain)                                         # no forms: records unchanged


ACARD = {"identity": {"accepted_name": "Triticum aestivum", "form": "tillering_grass",
                      "groups": {"tall": "no Rht", "semi_dwarf": "Rht"},
                      "organ_forms": {"inflorescence": {"awns": {"awned": {"description": "awns"},
                                                                 "awnless": {"description": "none"}},
                                                        "wax": {"glaucous": {"description": "wax"},
                                                                "glossy": {"description": "green"}}},
                                      "flag_leaf": {"wax": {"glaucous_flag_leaf": {"description": "wax"},
                                                            "glossy_flag_leaf": {"description": "green"}},
                                                    "angle": {"narrow": {"description": "up"},
                                                              "wide": {"description": "out"}}}}},
         "traits": [{"trait": "plant_height", "min": 0.5, "max": 1.0, "unit": "m", "sources": SRC}]}


def test_each_plant_takes_one_form_of_each_aspect():
    """22 Dec: one form per aspect, so an ear can be awned and glaucous; 16 combinations of 4 aspects. Shuffled,
    a batch smaller than that still varies every aspect; unshuffled (batches drawn before) it is as it was."""
    ps = batch.sample_targets(ACARD, {"plant_height": None}, "tall", 16, seed=5, forms_shuffled=True)
    slots = {"inflorescence.awns", "inflorescence.wax", "flag_leaf.wax", "flag_leaf.angle"}
    assert all(set(p["forms"]) == slots for p in ps)
    assert len({tuple(sorted(p["forms"].items())) for p in ps}) == 16
    assert any(p["forms"]["inflorescence.awns"] == "awned" and p["forms"]["inflorescence.wax"] == "glaucous" for p in ps)
    for seed in range(20):
        six = batch.sample_targets(ACARD, {"plant_height": None}, "tall", 6, seed=seed, forms_shuffled=True)
        assert sum(len({p["forms"][s] for p in six}) == 2 for s in slots) >= 3     # the batch varies most aspects
    old = batch.sample_targets(ACARD, {"plant_height": None}, "tall", 6, seed=5)
    ang = [p["forms"]["flag_leaf.angle"] for p in old]                           # nested order, as before:
    assert sum(a != b for a, b in zip(ang, ang[1:])) <= 1                        # the slowest slot changes once at most


def test_targets_do_not_change_when_forms_are_added():
    nof = {k: v for k, v in FCARD["identity"].items() if k != "organ_forms"}
    a = batch.sample_targets(dict(FCARD, identity=nof), {"plant_height": None}, "tall", 10, seed=9)
    b = batch.sample_targets(FCARD, {"plant_height": None}, "tall", 10, seed=9)
    assert [p["targets"] for p in a] == [p["targets"] for p in b]


def test_a_plant_takes_its_own_forms_rows():
    awnless, awned = {"inflorescence": "awnless", "leaf": "erect"}, {"inflorescence": "awned", "leaf": "erect"}
    assert batch.real_range(FCARD, "inflorescence_length", "semi_dwarf", awnless) == (0.06, 0.09)
    assert batch.real_range(FCARD, "inflorescence_length", "semi_dwarf", awned) == (0.08, 0.12)
    assert batch.real_range(FCARD, "awn_length", "semi_dwarf", awnless) is None
    assert batch.real_range(FCARD, "awn_length", "tall", awned) == (0.03, 0.10)
    ps = batch.sample_targets(FCARD, {"inflorescence_length": None}, "semi_dwarf", 12, seed=2)
    for p in ps:
        lo, hi = (0.06, 0.09) if p["forms"]["inflorescence"] == "awnless" else (0.08, 0.12)
        w = hi - lo
        assert lo - 0.15 * w - 1e-9 <= p["targets"]["inflorescence_length"] <= hi + 0.15 * w + 1e-9


def test_compare_uses_the_plants_forms():
    rec = {"group": "semi_dwarf", "forms": {"inflorescence": "awnless", "leaf": "erect"},
           "measured": {"plant_height": 0.8, "inflorescence_length": 0.07}}
    assert batch.compare(FCARD, rec, {}, "semi_dwarf")["kept"]
    rec["forms"]["inflorescence"] = "awned"
    out = batch.compare(FCARD, rec, {}, "semi_dwarf")
    assert not out["kept"] and out["outside"][0]["trait"] == "inflorescence_length"


def test_form_cells_count_kept_plants_per_type_and_form():
    ps = [{"group": "semi_dwarf", "forms": {"inflorescence": f, "leaf": "erect"}, "measured": {"plant_height": 0.7}}
          for f in ("awned", "awned", "awnless")]
    assert batch.form_cells(FCARD, "semi_dwarf", ps) == {"inflorescence": {"awned": 2, "awnless": 1},
                                                          "leaf": {"erect": 3, "drooping": 0}}
    assert batch.coverage(FCARD, {}, ps)["semi_dwarf"]["forms"]["leaf"]["drooping"] == 0
    assert batch.form_cells(CARD, "determinate", ps) == {}


def test_a_build_file_without_forms_is_told_to_take_them():
    import types
    import build as bld
    fd = types.SimpleNamespace(HEIGHT_KNOB={}, settings=lambda t, variant=None: {})
    with pytest.raises(SystemExit, match="takes no forms"):
        bld.plant_record(fd, {}, {"group": "tall", "targets": {}, "card_rows": {}, "forms": {"leaf": "erect"}},
                         0, 1, "tall", 30)


def test_same_forms_groups_identical_builds():
    assert batch.same_forms({"a": "x", "b": "x", "c": "y"}) == [["a", "b"]]
    assert batch.same_forms({"a": "x", "b": "y"}) == []


def test_form_test_problems():
    test = {"leaf": {"forms": {"erect": "x", "drooping": "x"}, "same": [["drooping", "erect"]]},
            "inflorescence": {"forms": {"awned": "failed: ValueError: no awn", "awnless": "y"}, "same": []}}
    err, warn = batch.form_test_problems(test, {}, "tall")
    assert any("forms drooping, erect build the same plant" in e for e in err)
    assert any("awned: the build fails" in e for e in err)
    link = {"forms": {"drooping": {"status": "not_built", "reason": "no leaf bend parameter and no geometry tried"}}}
    err, warn = batch.form_test_problems(test, link, "tall")
    assert not any("build the same plant" in e for e in err)
    assert warn == ["organ form drooping is not built: no leaf bend parameter and no geometry tried"]
    err, _ = batch.form_test_problems({}, {"forms": {"drooping": {"status": "not_built", "reason": "hard"}}}, "tall")
    assert any("not_built needs a reason" in e for e in err)
    assert batch.form_test_problems(None, {}, "tall") == ([], [])


def test_not_built_forms_are_never_drawn_and_not_counted():
    ps = batch.sample_targets(FCARD, {"plant_height": None}, "semi_dwarf", 8, seed=4, skip_forms=["awnless"])
    assert {p["forms"]["inflorescence"] for p in ps} == {"awned"}
    assert {p["forms"]["leaf"] for p in ps} == {"erect", "drooping"}
    a = batch.sample_targets(FCARD, {"plant_height": None}, "semi_dwarf", 8, seed=4)
    assert [p["targets"] for p in a] == [p["targets"] for p in ps]            # sizes unchanged
    link = {"forms": {"awnless": {"status": "not_built", "reason": "the Helios ear mesh carries its awns"}}}
    plants = [{"group": "semi_dwarf", "forms": p["forms"], "measured": {"plant_height": 0.7}} for p in ps]
    assert batch.coverage(FCARD, link, plants)["semi_dwarf"]["forms"]["inflorescence"] == {"awned": 8}
    assert batch.type_forms(FCARD, "semi_dwarf", ["awnless", "erect"]) == {"inflorescence": ["awned"], "leaf": ["drooping"]}


CORR_CARD = dict(CARD, relations=[{"kind": "correlation", "traits": ["plant_height", "leaflet_length"], "r": 0.8,
                                   "sources": SRC}])


def _rank_r(ps):
    x = np.array([[p["targets"]["plant_height"], p["targets"]["leaflet_length"]] for p in ps])
    rk = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(rk(x[:, 0]), rk(x[:, 1]))[0, 1])


def test_new_batches_draw_with_the_cards_correlations_old_ones_regenerate_as_drawn():
    old = batch.sample_targets(CORR_CARD, SAMPLED, "determinate", 60, seed=3)
    assert old == batch.sample_targets(CARD, SAMPLED, "determinate", 60, seed=3)   # without the flag: as before
    assert abs(_rank_r(old)) < 0.4
    new = batch.sample_targets(CORR_CARD, SAMPLED, "determinate", 60, seed=3, correlated=True)
    assert _rank_r(new) > 0.6
    assert new == batch.sample_targets(CORR_CARD, SAMPLED, "determinate", 60, seed=3, correlated=True)   # seeded
    for t in ("plant_height", "leaflet_length"):          # every value still drawn: only the pairing changes
        assert sorted(p["targets"][t] for p in new) == sorted(p["targets"][t] for p in old)
    assert batch.sample_targets(CARD, SAMPLED, "determinate", 60, seed=3, correlated=True) == old   # no relation


def _plants(pairs, group="tall"):
    return [{"group": group, "measured": {"plant_height": h, "peduncle_length": p}} for h, p in pairs]


REL = {"relations": [{"kind": "correlation", "traits": ["plant_height", "peduncle_length"], "r": 0.79}]}


def test_the_library_must_keep_the_cards_correlations():
    rng = np.random.default_rng(1)
    h = rng.uniform(0.6, 1.0, 30)
    kept = _plants(zip(h, 0.4 * h + rng.normal(0, 0.02, 30)))
    assert batch.correlation_problems(REL, kept) == ([], [])
    lost = _plants(zip(h, rng.uniform(0.2, 0.5, 30)))
    e, _ = batch.correlation_problems(REL, lost)
    assert len(e) == 1 and "the 30 kept plants have r" in e[0] and "card +0.79" in e[0]
    flipped = _plants(zip(h, 1.0 - 0.4 * h))
    assert batch.correlation_problems(REL, flipped)[0]
    few = _plants(zip(h[:5], 0.4 * h[:5]))
    assert batch.correlation_problems(REL, few) == ([], ["correlation plant_height ~ peduncle_length (card r +0.79), "
                                                         "plant type tall: not tested (5 plants)"])
    weak = {"relations": [dict(REL["relations"][0], r=-0.16)]}
    e, w = batch.correlation_problems(weak, lost)
    assert e == [] and "not tested (|r| 0.16 < 0.3)" in w[0]
    flat = _plants([(x, 0.3) for x in h])
    assert "does not vary" in batch.correlation_problems(REL, flat)[0][0]


def test_a_correlation_with_a_trait_no_plant_measures_is_named():
    """24 Dec: run 5's card had 5 of 10 correlations on traits the build does not make (grain weight, leaf
    thickness); they are named as not checkable instead of dropped."""
    h = np.linspace(0.6, 1.0, 30)
    card = {"relations": [{"kind": "correlation", "traits": ["plant_height", "thousand_grain_weight"], "r": 0.8}]}
    e, w = batch.correlation_problems(card, _plants(zip(h, 0.4 * h)))
    assert e == [] and w == ["correlation plant_height ~ thousand_grain_weight (card r +0.80): cannot be checked, "
                             "no plant measures thousand_grain_weight (not built)"]


def test_the_manifest_keeps_what_is_not_drawn_with_the_reasons():
    link = {"not_built": {"leaf_sheath": "the model draws no sheath: the internode runs up to the ligule",
                          "internode": {"drawn_as": "stem", "why": "each internode is a segment of the stem tube"}},
            "forms": {"awnless": {"status": "not_built", "reason": "the ear mesh always draws its awns"},
                      "awned": {"changes": "Helios's ear as it is"}}}
    assert batch.not_drawn(link) == {
        "organs_drawn_as_part_of_another": {"internode": {"drawn_as": "stem",
                                                          "why": "each internode is a segment of the stem tube"}},
        "organs_absent": {"leaf_sheath": "the model draws no sheath: the internode runs up to the ligule"},
        "forms_not_built": {"awnless": "the ear mesh always draws its awns"}}


def test_review_plants_cover_every_types_forms_and_its_shortest_and_tallest():
    """26 Dec: a random 12 could leave a form or a type's extremes unreviewed."""
    rng0 = np.random.default_rng(0)
    plants = []
    for i in range(60):
        t = "semi_dwarf" if i % 2 else "tall"
        awns = ["awned", "awnletted", "awnless"][int(rng0.integers(3))] if i != 41 else "awnletted"
        plants.append({"i": i, "group": t, "measured": {"plant_height": 0.5 + i / 100},
                       "forms": {"inflorescence.awns": awns, "leaf.angle": ["erect", "drooping"][i % 4 // 2]}})
    plants[41]["forms"]["inflorescence.awns"] = "awnletted"
    for p in plants:   # the only awnletted semi-dwarf plant is 41
        if p["group"] == "semi_dwarf" and p["i"] != 41 and p["forms"]["inflorescence.awns"] == "awnletted":
            p["forms"]["inflorescence.awns"] = "awned"
    pick = batch.coverage_pick(plants, np.random.default_rng(1))
    for t in ("semi_dwarf", "tall"):
        mine = [p for p in pick if p["group"] == t]
        pool = [p for p in plants if p["group"] == t]
        assert {(o, f) for p in pool for o, f in p["forms"].items()} == {(o, f) for p in mine for o, f in p["forms"].items()}
        hs = [p["measured"]["plant_height"] for p in pool]
        assert {min(hs), max(hs)} <= {p["measured"]["plant_height"] for p in mine}
    assert any(p["i"] == 41 for p in pick) and len(pick) <= 10 and len({p["i"] for p in pick}) == len(pick)
    assert [p["group"] for p in pick[:2]] == ["semi_dwarf", "tall"]          # types in turn
    assert batch.height_trait([{"measured": {"pseudostem_height": 2.0, "leaf_count": 9}}]) == "pseudostem_height"
    assert batch.coverage_pick([{"i": 0, "group": None, "measured": {}, "forms": {}}], np.random.default_rng(1)) == []
