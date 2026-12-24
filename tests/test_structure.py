"""Step 2b: organ positions recorded on built plants and checked against the card's architecture rows."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/library"))
import library_core as core  # noqa: E402

spec = importlib.util.spec_from_file_location("check_mod3", ROOT / "sim/library/check.py")
ck = importlib.util.module_from_spec(spec); spec.loader.exec_module(ck)


def cylinder(x0, y0, z0, z1, r, n=24, k=30):
    t, z = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(z0, z1, k))
    return np.column_stack([x0 + r * np.cos(t).ravel(), y0 + r * np.sin(t).ravel(), z.ravel()])


def line(a, b, k=40):
    return np.linspace(a, b, k)


def plant(bunch_beside=True, leaves_up=True):
    """A 3 m stem (radius 0.15), a curved stalk from its top, a bunch hanging from the stalk's end, 6 leaves."""
    stem = cylinder(0, 0, 0, 3.0, 0.15)
    if bunch_beside:     # stalk out and down; bunch hangs beside the stem
        stalk = np.vstack([line([0, 0, 3.0], [0.5, 0, 3.0]), line([0.5, 0, 3.0], [0.6, 0, 2.3])])
        bunch = cylinder(0.6, 0, 1.6, 2.3, 0.15)
        bunch = bunch[np.argsort(-bunch[:, 2])]                       # base (nearest the stem) is its top end
    else:                # Qwen 11 Dec: fruit wrapped round the stem itself
        stalk = line([0, 0, 3.0], [0.0, 0.2, 2.95])
        bunch = cylinder(0, 0, 2.0, 2.8, 0.30)
    leaves = [line([0.15 * np.cos(a), 0.15 * np.sin(a), 2.9], [1.5 * np.cos(a), 1.5 * np.sin(a), 3.6 if leaves_up else 2.2])
              for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    return {"pseudostem": [stem], "peduncle": [stalk], "inflorescence": [bunch], "leaf": leaves}


ROWS = [
    {"organ": "pseudostem", "attached_to": "plant", "direction": "erect", "ends_in": "inflorescence"},
    {"organ": "inflorescence", "attached_to": "pseudostem", "position": "top", "direction": "pendulous"},
    {"organ": "leaf", "attached_to": "pseudostem", "position": "top", "direction": "ascending"},
    {"organ": "tendril", "absent": True},
]


def record(**kw):
    return core.structure_record(plant(**kw), "pseudostem")


def test_stats_of_a_hanging_bunch():
    st = record()["organs"]
    assert st["pseudostem"]["angle_med"] > 80 and st["pseudostem"]["top_z"] == 3.0
    assert st["inflorescence"]["angle_med"] < -45 and st["inflorescence"]["beside_med"] > 0.2
    assert st["leaf"]["count"] == 6 and 15 < st["leaf"]["angle_med"] < 40
    assert st["inflorescence"]["inside_share"] == 0


def test_a_good_plant_passes_every_row():
    st = record()
    assert [ck.row_problems(r, st) for r in ROWS] == [[]] * 4
    assert ck.general_problems(st) == []


def test_a_bunch_wrapped_round_the_stem_fails():
    st = record(bunch_beside=False)
    problems = {r["organ"]: ck.row_problems(r, st) for r in ROWS}
    assert problems["inflorescence"] and not any(q.startswith("unchecked") for q in problems["inflorescence"])


def test_drooping_leaves_and_absent_organs_fail():
    st = record(leaves_up=False)
    assert "card: ascending" in ck.row_problems(ROWS[2], st)[0]
    st["organs"]["tendril"] = {"count": 2}
    assert "card: absent" in ck.row_problems(ROWS[3], st)[0]
    assert ck.row_problems({"organ": "hand", "attached_to": "inflorescence", "position": "along"}, st)[0].startswith("unchecked")
    # an unrecorded parent leaves the place unchecked but still checks the direction and the end
    row = {"organ": "pseudostem", "attached_to": "corm", "position": "top", "direction": "pendulous", "ends_in": "inflorescence"}
    qs = ck.row_problems(row, st)
    assert qs[0] == "unchecked: no corm recorded" and "card: pendulous" in qs[1] and len(qs) == 2


def test_ends_in_through_a_peduncle():
    # a wheat-like stem: peduncle on the stem top, spike on the peduncle top
    org = {"stem": [line([0, 0, 0], [0, 0, 0.55])], "peduncle": [line([0, 0, 0.55], [0, 0, 0.70])],
           "inflorescence": [line([0, 0, 0.70], [0, 0, 0.81])]}
    st = core.structure_record(org, "stem", np.array([[0, 0, 0], [0, 0, 0.55]]), np.array([0.003, 0.002]))
    assert ck.row_problems({"organ": "stem", "attached_to": "plant", "ends_in": "inflorescence"}, st) == []
    org["inflorescence"] = [line([0.5, 0, 0.2], [0.5, 0, 0.3])]          # on the side, low: not the stem's end
    st = core.structure_record(org, "stem", np.array([[0, 0, 0], [0, 0, 0.55]]), np.array([0.003, 0.002]))
    assert "does not end in inflorescence" in ck.row_problems({"organ": "stem", "attached_to": "plant", "ends_in": "inflorescence"}, st)[0]


def test_below_ground_and_inside_the_stem():
    org = plant()
    org["fruit"] = [cylinder(0, 0, 1.0, 1.5, 0.05)]                      # inside the 0.15 m stem
    org["leaf"].append(line([0.2, 0, 0.5], [1.0, 0, -0.3]))               # a leaf into the soil
    probs = ck.general_problems(core.structure_record(org, "pseudostem"))
    assert any(p.startswith("fruit:") and "inside the main stem" in p for p in probs)
    assert any(p.startswith("leaf goes") and "below ground" in p for p in probs)


def test_population_rule_and_groups():
    good, bad = record(), record(bunch_beside=False)
    plants = [{"i": i, "group": "g", "structure": good} for i in range(19)] + [{"i": 19, "group": "g", "structure": bad}]
    card = {"architecture": ROWS[:2]}
    assert ck.architecture_check(card, plants)[0] == []                 # 1 of 20 = 5 %: allowed
    plants[18]["structure"] = bad
    err, _ = ck.architecture_check(card, plants)
    assert len(err) == 2 and all("wrong on 2 of 20 plants" in e for e in err)   # its end and its place
    card = {"architecture": [{**ROWS[1], "group": "other"}]}            # a row of another group: not applied
    assert ck.architecture_check(card, plants)[0] == []


def test_unrecorded_axis_is_an_error_and_old_libraries_are_skipped():
    st = core.structure_record({"leaf": [line([0, 0, 0], [1, 0, 1])]}, "stem")
    assert ck.architecture_check({"architecture": ROWS}, [{"i": 0, "group": "g", "structure": st}])[0][0].startswith("plant 0: no stem")
    assert ck.architecture_check({"architecture": ROWS}, [{"i": 0, "group": "g"}]) == ([], [])


def test_unchecked_rows_fail_unless_declared_not_built():
    """11 Dec: both Qwen libraries passed with most rows unchecked. A row naming an organ that is not recorded is an
    error; LINK not_built declares it with a reason (listed in the verdict); a declared organ that is built fails."""
    card = {"organs": {"pseudostem": "plant", "inflorescence": "pseudostem", "leaf": "pseudostem", "corm": "plant"},
            "architecture": [{"organ": "corm", "attached_to": "plant", "position": "base"},
                             {"organ": "leaf", "attached_to": "pseudostem", "position": "top"}]}
    st = core.structure_record(plant(), "pseudostem")
    plants = [{"i": i, "structure": st} for i in range(4)]
    err, warn = ck.architecture_check(card, plants, {})
    assert any("row corm" in e and "not checked, no corm recorded" in e for e in err)
    err, warn = ck.architecture_check(card, plants, {"not_built": {"corm": "underground; the renders show no soil"}})
    assert err == [] and any("not drawn at all (LINK not_built): corm: underground" in w for w in warn)
    err, _ = ck.architecture_check(card, plants, {"not_built": {"leaf": "the model has none of these"}})
    assert any("leaf is declared not built but is recorded" in e for e in err)
    err, _ = ck.architecture_check(card, plants, {"not_built": {"corm": ""}})
    assert any("at least 5 words" in e for e in err)
    err, _ = ck.architecture_check(card, plants, {"not_built": {"corm": "underground"}})
    assert any("at least 5 words" in e for e in err)


def test_not_built_says_drawn_as_part_of_another_organ_or_absent():
    """24 Dec: run 5's LINK not_built mixed organs drawn as part of another (internode as the stem) with organs the
    plants do not have at all (the leaf sheath); the two are told apart, and both are kept in the manifest."""
    card = {"organs": {"pseudostem": "plant", "inflorescence": "pseudostem", "leaf": "pseudostem", "corm": "plant"},
            "architecture": [{"organ": "corm", "attached_to": "plant", "position": "base"}]}
    st = core.structure_record(plant(), "pseudostem")
    plants = [{"i": i, "structure": st} for i in range(4)]
    link = {"not_built": {"corm": {"drawn_as": "pseudostem", "why": "the base of the pseudostem mesh is the corm"}}}
    err, warn = ck.architecture_check(card, plants, link)
    assert err == [] and any("drawn as part of another organ (LINK not_built): corm as part of pseudostem" in w
                             for w in warn)
    err, _ = ck.architecture_check(card, plants, {"not_built": {"corm": {"drawn_as": "rhizome", "why": "a b c d e"}}})
    assert any("drawn_as 'rhizome' is not a card organ" in e for e in err)
    err, _ = ck.architecture_check(card, plants, {"not_built": {"corm": {"why": "the base of the pseudostem mesh"}}})
    assert any("drawn_as names the card organ" in e for e in err)


def test_main_stem_must_be_a_card_organ():
    """A dummy Helios stem as the axis (banana 11 Dec): the axis is not an organ of the card."""
    card = {"organs": {"pseudostem": "plant", "leaf": "pseudostem"}, "architecture": []}
    org = plant(); org["stem"] = org.pop("pseudostem")
    plants = [{"i": 0, "structure": core.structure_record(org, "stem")}]
    err, _ = ck.architecture_check(card, plants, {})
    assert any("main stem 'stem' is not an organ of the card" in e for e in err)


def test_build_sizes_are_set_and_hit():
    """The library check: a build size the build says it sets (LINK parameter or build) must be measured and hit on
    most plants; one it leaves `fixed` is the builder's choice, a warning when LINK says why, an error when not."""
    from agml_agent.cards import BUILD_TRAITS
    card = {"identity": {"form": "tillering_grass"},
            "traits": [{"trait": "plant_height"}, {"trait": "flag_leaf_length"}]}
    plants = [{"i": i, "targets": {"plant_height": 1.0, "flag_leaf_length": 0.2},
               "measured": {"plant_height": 1.0, "flag_leaf_length": 0.2 if i < 7 else 0.4}} for i in range(10)]
    status = {"plant_height": {"status": "build"}, "flag_leaf_length": {"status": "parameter"}}
    assert "flag_leaf_length" in BUILD_TRAITS["tillering_grass"]
    errs, warns = ck.build_size_errors(card, plants, status)
    assert errs == ["build size flag_leaf_length: 3 of 10 plants miss their target by more than 25% "
                    "(e.g. plants [7, 8, 9])"] and warns == []
    status["flag_leaf_length"] = {"status": "fixed"}
    errs, warns = ck.build_size_errors(card, plants, status)
    assert "say why in LINK" in errs[0] and warns == []
    status["flag_leaf_length"] = {"status": "fixed", "reason": "the Helios leaf has no length of its own"}
    errs, warns = ck.build_size_errors(card, plants, status)
    assert errs == [] and "the Helios leaf has no length of its own" in warns[0]


def test_a_place_pooled_over_many_parents_is_unchecked():
    st = record()
    st["organs"]["spikelet"] = {"count": 180, "top_z": 0.64, "bottom_z": 0.37}
    st["organs"]["glume"] = {"count": 360, "top_z": 0.63, "bottom_z": 0.37, "base_z_med": 0.51}
    qs = ck.row_problems({"organ": "glume", "attached_to": "spikelet", "position": "base"}, st)
    assert qs and all(q.startswith("unchecked") for q in qs)
