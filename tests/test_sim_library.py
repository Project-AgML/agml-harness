import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).parents[1]
LIB = ROOT / "sim" / "library"
WHEAT = ROOT / "tests/fixtures/manual/sim/triticum_aestivum"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core = load("library_core", LIB / "library_core.py")
fd = core.load_foundation(WHEAT)                       # pure parts only; Helios is imported inside its functions
spike = load("grass_spike", ROOT / "cards" / "sim" / "prototypes" / "grass_spike.py")
check = load("library_check", LIB / "check.py")
builder = load("library_build", LIB / "build.py")

CARD = {"traits": [
    {"trait": "plant_height", "group": "landrace", "min": 0.76, "typical": 1.32, "max": 1.6},
    {"trait": "plant_height", "group": "modern_cultivar", "min": 0.58, "typical": 0.87, "max": 1.4},
    {"trait": "plant_height", "min": 0.47, "max": 1.53},
    {"trait": "tillers_per_plant", "group": "landrace", "min": 11, "max": 18},
    {"trait": "tillers_per_plant", "min": 2, "typical": 5, "max": 7, "context": "dense field stands"},
]}


def test_pick_row_by_group_then_context_then_ungrouped():
    assert core.pick_row(CARD, "plant_height", group="landrace")["min"] == 0.76
    assert core.pick_row(CARD, "plant_height", group="other")["min"] == 0.47          # no such group: ungrouped row
    assert core.pick_row(CARD, "tillers_per_plant", context="dense field")["max"] == 7
    with pytest.raises(KeyError):
        core.pick_row(CARD, "awn_length")


def test_lhs_one_point_per_stratum():
    u = core.lhs(20, 3, np.random.default_rng(0))
    assert u.shape == (20, 3) and ((u >= 0) & (u < 1)).all()
    for j in range(3):
        assert sorted(np.floor(u[:, j] * 20).astype(int)) == list(range(20))


def test_from_unit_uniform_and_triangular():
    assert core.from_unit(0.5, 2, 4) == 3
    assert core.from_unit(0.0, 2, 4, 3.5) == 2 and core.from_unit(0.999999, 2, 4, 3.5) == pytest.approx(4, abs=1e-2)
    c = (3.5 - 2) / 2
    assert core.from_unit(c, 2, 4, 3.5) == pytest.approx(3.5)                     # the peak sits at the typical value
    xs = [core.from_unit(u, 2, 4, 3.5) for u in np.linspace(0, 0.999, 2000)]
    assert np.median(xs) > 3                                                       # skewed toward the typical value
    assert core.from_unit(0.3, 5, 5) == 5


def test_wheat_settings_v1():
    s = fd.settings({"flag_leaf_length": 0.22, "flag_leaf_width": 0.0165, "peduncle_length": 0.36,
                     "inflorescence_length": 0.10, "awn_length": 0.05, "tillers_per_plant": 5.4}, "v1")
    assert s["leaf_prototype_scale"] == pytest.approx(0.25)
    assert s["leaf_aspect_ratio"] == pytest.approx(0.075)
    assert s["fruit_prototype_scale"] == pytest.approx(0.15 / 1.106)
    assert s["tiller_count"] == 4
    assert s["awn_in_height"] == 0.05
    base = {"flag_leaf_length": 0.2, "flag_leaf_width": 0.01, "peduncle_length": 0.3, "inflorescence_length": 0.1,
            "awn_length": 0, "plant_height": 1.0}
    assert fd.settings({**base, "tillers_per_plant": 12}, "v1")["tiller_count"] == 4
    assert fd.settings({**base, "tillers_per_plant": 1.2}, "v1")["tiller_count"] == 0
    assert fd.height_target({**base, "awn_length": 0.05}, "v1") == 1.05 and fd.height_target({**base, "awn_length": 0.05}, "v2") == 1.0


def test_solve_linear_and_clipped():
    # height = 0.4 + 2.5 * L
    assert core.solve_linear(0.15, 0.775, 0.225, 0.9625, 1.0) == pytest.approx(0.24)
    assert core.solve_linear(0.15, 0.775, 0.225, 0.9625, 9.0) == 0.6
    assert core.solve_linear(0.15, 0.775, 0.15, 0.775, 1.0) == 0.15


def strip(length=0.2, width=0.013, curve=0.0, n=60, m=5):
    """A blade from the origin along +x (bent up in z by `curve` radians over its length), m vertices across."""
    s = np.linspace(0, length, n)
    if curve:
        r = length / curve
        x, z = r * np.sin(s / r), r * (1 - np.cos(s / r))
    else:
        x, z = s, np.zeros_like(s)
    y = np.linspace(-width / 2, width / 2, m)
    return np.array([[xi, yi, zi] for xi, zi in zip(x, z) for yi in y])


def test_blade_length_width_flat_and_curved():
    L, W = core.blade_length_width(strip(), np.zeros(3))
    assert L == pytest.approx(0.2, rel=0.03) and W == pytest.approx(0.013, rel=0.05)
    L, W = core.blade_length_width(strip(curve=1.2), np.zeros(3))
    assert L == pytest.approx(0.2, rel=0.03)                     # along the midrib, not the chord (0.186)
    assert W == pytest.approx(0.013, rel=0.05)


def test_principal_extent():
    v = np.array([[0, 0, 0], [0.1, 0.1, 0.1], [0.05, 0.05, 0.05]])
    assert core.principal_extent(v) == pytest.approx(np.sqrt(3) * 0.1)
    assert core.principal_extent(np.zeros((1, 3))) == 0.0


def test_coverage():
    c = core.coverage(1.0, 2.0, [1.2, 1.5, 2.5, None])
    assert c == {"n": 3, "spanned": 0.8, "inside": pytest.approx(2 / 3, abs=1e-3), "min": 1.2, "max": 2.5}
    assert core.coverage(1, 2, [])["spanned"] == 0.0


def test_reference_link_matches_card_and_vocab():
    root = ROOT / "cards"
    link = yaml.safe_load((WHEAT / "link.yaml").read_text())
    card = yaml.safe_load((ROOT / "tests/fixtures/manual/crops/poaceae/triticum_aestivum.yaml").read_text())
    vocab = yaml.safe_load((root / "vocab" / "traits.yaml").read_text())["traits"]
    statuses = {"parameter", "build", "fixed", "scene", "none"}
    assert {v["status"] for v in link["traits"].values()} <= statuses
    assert set(link["traits"]) <= set(vocab)
    assert {t["trait"] for t in card["traits"]} <= set(link["traits"])  # every card trait has a link entry
    for v in link["variants"]:                                            # variant blocks only refine known traits
        assert v in fd.VARIANTS and set(link.get(v) or {}) <= set(link["traits"])
        assert {e.get("status") for e in check.link_status(link, v).values()} <= statuses
    assert set(fd.SAMPLED) <= set(link["traits"])


def test_wheat_parameters_v2_and_secondary_tillers():
    t = {"flag_leaf_length": 0.22, "flag_leaf_width": 0.0165, "peduncle_length": 0.36, "inflorescence_length": 0.10,
         "awn_length": 0.05, "tillers_per_plant": 6.6, "spikelets_per_inflorescence": 20.4, "florets_per_spikelet": 3.6}
    s = fd.settings(t, "v2")
    assert s["fruit_prototype_scale"] == 0.10 and s["spikelets"] == 20 and s["florets"] == 4
    assert s["tiller_count"] == 4 and s["extra_ears"] == pytest.approx(1.6)
    assert fd.settings({**t, "awn_length": -0.01}, "v2")["awn_length"] == 0
    assert fd.secondary_tiller_probability(1.6, 8) == pytest.approx(0.2)
    assert fd.secondary_tiller_probability(20, 8) == 1.0
    assert fd.secondary_tiller_probability(0, 8) == 0.0 and fd.secondary_tiller_probability(2, 0) == 0.0


def test_spike_layout():
    parts = spike.spike_layout(20, 3, 0.11, 0.5)
    assert len(parts) == 60 and {p["spikelet"] for p in parts} == set(range(20))
    sides = [np.sign(p["tip"][1] - p["base"][1]) for p in parts if p["floret"] == 0]
    assert sides[:4] == [1, -1, 1, -1]                                       # spikelets alternate sides
    assert all(np.linalg.norm(p["tip"] - p["base"]) == pytest.approx(0.11) for p in parts)
    assert all(np.linalg.norm(p["awn_tip"] - p["tip"]) == pytest.approx(0.5) for p in parts)
    assert all(0 < p["base"][0] < 1 for p in parts)                          # along the unit spike
    assert all(p["awn_tip"] is None for p in spike.spike_layout(5, 2, 0.11, 0.0))  # awnless


def test_card_targets_reproducible():
    card = yaml.safe_load((ROOT / "tests/fixtures/manual/crops/poaceae/triticum_aestivum.yaml").read_text())
    a = core.card_targets(card, 12, 1, fd.SAMPLED, fd.GROUPS)
    assert a == core.card_targets(card, 12, 1, fd.SAMPLED, fd.GROUPS)        # same seed, same plants
    assert a != core.card_targets(card, 12, 2, fd.SAMPLED, fd.GROUPS)
    assert [p["group"] for p in a[:3]] == ["landrace", "modern_cultivar", "landrace"]
    assert all(r["min"] <= p["targets"][t] <= r["max"] for p in a for t, r in p["card_rows"].items())
    assert a[1]["card_rows"]["plant_height"]["group"] == "modern_cultivar"
    assert a[0]["card_rows"]["tillers_per_plant"]["context"].startswith("dense field stands")


def test_link_files_lists_the_wheat_inputs():
    f = core.link_files(WHEAT)
    assert f["link"] == "tests/fixtures/manual/sim/triticum_aestivum/link.yaml"
    assert f["foundation"] == "tests/fixtures/manual/sim/triticum_aestivum/foundation.py"
    assert f["prototype:grass_spike"] == "tests/fixtures/manual/sim/prototypes/grass_spike.py"
    assert f["card"] == "tests/fixtures/manual/crops/poaceae/triticum_aestivum.yaml"
    assert all((ROOT / p).exists() for p in f.values())


def test_link_status_per_variant():
    link = yaml.safe_load((WHEAT / "link.yaml").read_text())
    v1, v2 = check.link_status(link, "v1"), check.link_status(link, "v2")
    assert v1["awn_length"]["status"] == "fixed" and v2["awn_length"]["status"] == "parameter"
    assert v1["inflorescence_length"]["measured_as"] == "ear_length_with_awns"
    assert "measured_as" not in v2["inflorescence_length"]


def test_differences():
    a = {"x": 1.0, "y": [1, 2], "z": "a"}
    assert builder.differences(a, {"x": 1.0 + 1e-12, "y": [1, 2], "z": "a"}) == []
    d = builder.differences(a, {"x": 1.01, "y": [1], "w": 0})
    assert any(".x" in s for s in d) and any(".y" in s for s in d) and any("missing" in s for s in d)


def fake_library(tmp_path, variant="v2", n=6, tamper=None):
    """A library directory as build.py writes it, with measured = targets (no Helios needed)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    card_path = ROOT / "tests/fixtures/manual/crops/poaceae/triticum_aestivum.yaml"
    card = yaml.safe_load(card_path.read_text())
    plants = core.card_targets(card, n, 1, fd.SAMPLED, fd.GROUPS)
    lines = []
    for i, p in enumerate(plants):
        m = dict(p["targets"])
        m["tillers_per_plant"] = round(m["tillers_per_plant"])
        m["flag_leaf_length_width_ratio"] = m["flag_leaf_length"] / m["flag_leaf_width"]
        lines.append(json.dumps({"i": i, "seed": 1000 + i, **p, "settings": {}, "measured": m,
                                 "extra": {"ear_length_with_awns": 0.15}}))
    if tamper:
        lines = tamper(lines)
    (tmp_path / "plants.jsonl").write_text("\n".join(lines) + "\n")
    files = core.link_files(WHEAT)
    man = {"library": "x", "variant": variant, "inputs": {k: {"path": p, "sha256": core.sha256(ROOT / p)} for k, p in files.items()},
           "git": {"commit": "0" * 40, "dirty": False},
           "sampling": {"seed": 1, "n": n, "groups": fd.GROUPS, "sampled": fd.SAMPLED},
           "plants": {"file": "plants.jsonl", "count": n, "sha256": core.sha256(tmp_path / "plants.jsonl")}}
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(man, sort_keys=False))
    return tmp_path


def test_check_passes_a_consistent_library(tmp_path):
    err, warn = check.check(fake_library(tmp_path))
    assert err == []


def test_check_catches_changed_targets_hash_and_missing_traits(tmp_path):
    def shift(lines):
        p = json.loads(lines[2]); p["targets"]["plant_height"] += 0.01; lines[2] = json.dumps(p); return lines
    err, _ = check.check(fake_library(tmp_path / "a", tamper=shift))
    assert any("plant 2: targets" in e for e in err)

    lib = fake_library(tmp_path / "b")
    (lib / "plants.jsonl").write_text((lib / "plants.jsonl").read_text() + "\n")
    assert any("hash" in e for e in check.check(lib)[0])

    def drop_awns(lines):
        out = []
        for line in lines:
            p = json.loads(line); p["measured"].pop("awn_length"); out.append(json.dumps(p))
        return out
    lib = fake_library(tmp_path / "c", tamper=drop_awns)
    assert any(e.startswith("awn_length") for e in check.check(lib)[0])
    lib = fake_library(tmp_path / "d", variant="v1", tamper=drop_awns)
    assert check.check(lib)[0] == []                                      # v1: awns are fixed, nothing to measure


SOY = ROOT / "tests/fixtures/manual/sim/glycine_max"
soy = core.load_foundation(SOY)
pod = load("legume_pod", ROOT / "cards" / "sim" / "prototypes" / "legume_pod.py")
SOY_T = {"plant_height": 0.64, "stem_node_number": 15.4, "branches_per_plant": 7.6, "leaflet_length": 0.102,
         "pods_per_plant": 49.6, "fruit_length": 0.05, "seeds_per_fruit": 2.6, "petiole_length": 0.23}


def test_soybean_settings():
    s1, s2 = soy.settings(SOY_T, "v1"), soy.settings(SOY_T, "v2")
    assert s1["max_nodes"] == 14 and s1["branches"] == 5 and s1["pods"] == 50     # unifoliate node + 14 trifoliate
    assert s1["leaf_prototype_scale"] == pytest.approx(0.1) and s1["fruit_prototype_scale"] == pytest.approx(0.05 / 1.1647)
    assert "extra_branches" not in s1 and s1["petiole_length"] == 0.23
    assert s2["fruit_prototype_scale"] == 0.05 and s2["seeds"] == 3 and s2["extra_branches"] == 3
    assert soy.settings({**SOY_T, "stem_node_number": 7}, "v2")["extra_branches"] == 1   # only 1 node above the 5
    assert soy.settings({**SOY_T, "seeds_per_fruit": 6}, "v2")["seeds"] == 4
    assert soy.height_target(SOY_T, "v1") == 0.64


def test_legume_pod_profile():
    secs = pod.pod_profile(3, 0.05)
    assert [s["kind"] for s in secs] == ["seed", "seed", "seed", "beak"] and [s["seed"] for s in secs[:3]] == [0, 1, 2]
    xs = np.concatenate([s["points"][:, 0] for s in secs])
    assert xs.min() == 0 and xs.max() == pytest.approx(1.0)                  # unit-long along +x
    r = secs[1]["radii"]
    assert r.max() * 0.05 == pytest.approx(pod.SEED_RADIUS, rel=0.05)        # absolute width, whatever the length
    assert r[0] * 0.05 == pytest.approx(pod.NECK_RADIUS)                     # narrow between seeds
    assert secs[0]["radii"][0] < secs[0]["radii"].max() / 2                  # tapers to the stalk
    assert len(pod.pod_profile(0, 0.05)) == 2                                # at least one seed


def test_soybean_link_matches_card_and_vocab():
    link = yaml.safe_load((SOY / "link.yaml").read_text())
    card = yaml.safe_load((ROOT / link["card"]).read_text())
    vocab = yaml.safe_load((ROOT / "cards/vocab/traits.yaml").read_text())["traits"]
    assert {t["trait"] for t in card["traits"]} <= set(link["traits"]) <= set(vocab)
    assert set(soy.SAMPLED) <= set(link["traits"]) and set(link["variants"]) == set(soy.VARIANTS)
    assert check.link_status(link, "v1")["seeds_per_fruit"]["status"] == "fixed"
    assert check.link_status(link, "v2")["seeds_per_fruit"]["status"] == "parameter"
    f = core.link_files(SOY)
    assert f["prototype:legume_pod"] == "tests/fixtures/manual/sim/prototypes/legume_pod.py"
    plants = core.card_targets(card, 8, 1, soy.SAMPLED, soy.GROUPS)
    assert all(p["group"] == "field" for p in plants)
    assert all(r["min"] <= p["targets"][t] <= r["max"] for p in plants for t, r in p["card_rows"].items())


def test_card_relations_correlate_and_limit():
    import library_core as core
    card = {"traits": [
        {"trait": "plant_height", "min": 0.2, "typical": 0.6, "max": 1.3, "unit": "m"},
        {"trait": "stem_node_number", "min": 5, "max": 23, "unit": "count"},
        {"trait": "internode_length", "min": 0.02, "max": 0.07, "unit": "m"},
        {"trait": "leaflet_length", "min": 0.05, "max": 0.16, "unit": "m"}],
        "relations": [{"kind": "ratio", "trait": "internode_length", "of": ["plant_height", "stem_node_number"]},
                      {"kind": "correlation", "traits": ["plant_height", "stem_node_number"], "r": 0.7}]}
    sampled = {"plant_height": None, "stem_node_number": None, "leaflet_length": None}
    ps = core.card_targets(card, 200, 3, sampled, ["field"])
    h = np.array([p["targets"]["plant_height"] for p in ps]); n = np.array([p["targets"]["stem_node_number"] for p in ps])
    assert np.corrcoef(h, n)[0, 1] > 0.55
    assert np.all(h / np.round(n) <= 0.07 + 1e-12) and np.all(h / np.round(n) >= 0.02 - 1e-12)   # nodes are whole
    assert all(0.2 <= x <= 1.3 for x in h) and all(5 <= x <= 23 for x in n)
    moved = [p for p in ps if any("limited" in r for r in p["card_rows"].values())]
    assert all(r["limited"]["by"] == "internode_length" for p in moved for r in p["card_rows"].values() if "limited" in r)
    # without relations the sampler draws exactly as before
    plain = {"traits": card["traits"]}
    a = core.card_targets(plain, 20, 3, sampled, ["field"])
    rng = np.random.default_rng(3); u = core.lhs(20, 3, rng)
    assert a[0]["targets"]["plant_height"] == core.from_unit(u[0, 0], 0.2, 1.3, 0.6)
    # leaflet length (no relation) keeps its Latin hypercube strata
    lf = sorted(p["targets"]["leaflet_length"] for p in ps)
    assert all((lf[i] - 0.05) / 0.11 < (i + 1) / 200 + 0.02 for i in range(200))


BAN = ROOT / "tests/fixtures/manual/sim/musa_acuminata"
ban = core.load_foundation(BAN)
import giant_herb as gh  # noqa: E402  (on sys.path once a foundation is loaded)

BAN_T = {"plant_height": 3.5, "pseudostem_diameter": 0.25, "leaf_lamina_length": 2.2, "leaf_lamina_width": 0.7,
         "inflorescence_length": 0.9, "hands_per_inflorescence": 8.6, "fruits_per_inflorescence": 150.4,
         "fruit_length": 0.2, "adult_leaf_number": 10.4}


def test_banana_link_matches_card_and_vocab():
    link = yaml.safe_load((BAN / "link.yaml").read_text())
    card = yaml.safe_load((ROOT / link["card"]).read_text())
    vocab = yaml.safe_load((ROOT / "cards/vocab/traits.yaml").read_text())["traits"]
    assert {t["trait"] for t in card["traits"]} <= set(link["traits"]) <= set(vocab)
    assert set(ban.SAMPLED) <= set(link["traits"]) and set(link["variants"]) == set(ban.VARIANTS)
    assert core.link_files(BAN)["prototype:giant_herb"] == "tests/fixtures/manual/sim/prototypes/giant_herb.py"


def test_banana_settings_and_bunch():
    s = ban.prepare(ban.settings(BAN_T, "v1"), 400, 1, "v1")
    assert (s["hands"], s["fruits"], s["leaves"]) == (9, 150, 10)
    assert ban.settings({**BAN_T, "adult_leaf_number": 12.35}, "v1")["leaves"] == 12
    sizes = gh.hand_sizes(150, 9)
    assert sum(sizes) == 150 and sizes[0] > sizes[-1]
    fingers = [p for p in gh.bunch([0, 0, 2], s["hands"], s["fruits"], s["fruit_length"], s["hand_spacing"])
               if p["part"] == "finger"]
    z = np.concatenate([p["verts"][:, 2] for p in fingers])
    assert len(fingers) == 150 and abs((z.max() - z.min()) - 0.9) < 1e-6        # bunch length hits its target
    assert all(abs(core.principal_extent(p["verts"]) - 0.2) < 1e-9 for p in fingers)


def test_banana_blade_measures_on_mesh():
    s = ban.prepare(ban.settings(BAN_T, "v1"), 400, 1, "v1")
    parts = ban.plant_parts(s, 3.5, seed=4)
    for k in (0, 9):
        left, right = ([p["verts"][p["faces"]].reshape(-1, 3) for p in parts
                        if p["part"] == "blade" and p["leaf"] == k and p["half"] == h][0] for h in (0, 1))
        mid, el, er = ban._blade_rows(left, right)
        length = np.linalg.norm(np.diff(mid, axis=0), axis=1).sum()
        assert abs(length - 2.2) < 0.005                      # along the curved midrib
        assert abs(np.linalg.norm(el - er, axis=1).max() - 0.7) < 0.005
    stem = parts[0]["verts"]
    assert abs(stem[:, 2].max() - 3.5) < 1e-9
    ring = stem[np.abs(stem[:, 2] - 1.0) < 1e-9]
    assert abs(2 * np.linalg.norm(ring[:, :2], axis=1).max() - 0.25) < 1e-9


def test_banana_card_limits_fingers_per_hand():
    card = yaml.safe_load((ROOT / "tests/fixtures/manual/crops/musaceae/musa_acuminata.yaml").read_text())
    ps = core.card_targets(card, 50, 1, ban.SAMPLED, ban.GROUPS)
    for p in ps:
        t = p["targets"]
        assert 12 - 1e-9 <= t["fruits_per_inflorescence"] / round(t["hands_per_inflorescence"]) <= 20 + 1e-9


def test_limit_unitless_ratio_keeps_continuous_denominator():
    card = {"traits": [{"trait": "flag_leaf_length", "min": 0.12, "max": 0.35, "unit": "m"},
                       {"trait": "flag_leaf_width", "min": 0.0087, "max": 0.0228, "unit": "m"},
                       {"trait": "flag_leaf_length_width_ratio", "min": 5.69, "max": 24.0, "unit": "ratio"}],
            "relations": [{"kind": "ratio", "trait": "flag_leaf_length_width_ratio",
                           "of": ["flag_leaf_length", "flag_leaf_width"]}]}
    ps = core.card_targets(card, 100, 2, {"flag_leaf_length": None, "flag_leaf_width": None}, ["g"])
    r = [p["targets"]["flag_leaf_length"] / p["targets"]["flag_leaf_width"] for p in ps]
    assert min(r) >= 5.69 - 1e-9 and max(r) <= 24.0 + 1e-9
    assert any("limited" in p["card_rows"]["flag_leaf_width"] or "limited" in p["card_rows"]["flag_leaf_length"]
               for p in ps)
    assert len({round(p["targets"]["flag_leaf_width"], 6) for p in ps}) > 90      # widths are not rounded


def test_report_uses_the_foundations_height_trait(tmp_path, monkeypatch):
    import importlib.util, json as _json
    spec = importlib.util.spec_from_file_location("report_mod", ROOT / "sim/library/report.py")
    rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"traits": [{"trait": "pseudostem_height", "unit": "m", "min": 1, "max": 3}]}))
    lib = tmp_path / "lib"; lib.mkdir()
    (lib / "plants.jsonl").write_text(_json.dumps({"i": 0, "measured": {"pseudostem_height": 2.5}}) + "\n")
    man = {"variant": "v1", "plants": {"file": "plants.jsonl"}, "renders": {"cache": None},
           "inputs": {"card": {"path": "c.yaml"}}, "build": {"height_trait": "pseudostem_height"}}
    (lib / "manifest.yaml").write_text(yaml.safe_dump(man))
    run = rep.load_run(lib)
    assert run["height"] == "pseudostem_height" and rep.height_label(run, run["lib"][0]["measured"]) == "2.50 m"
    del man["build"]; (lib / "manifest.yaml").write_text(yaml.safe_dump(man))
    assert rep.load_run(lib)["height"] == "plant_height"                     # older manifests


def test_report_takes_any_variant_name(tmp_path, monkeypatch):
    import importlib.util, json as _json
    spec = importlib.util.spec_from_file_location("report_mod2", ROOT / "sim/library/report.py")
    rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"traits": []}))
    out = {}
    for name in ("v1e", "v2", "python"):
        lib = tmp_path / name; lib.mkdir()
        (lib / "plants.jsonl").write_text(_json.dumps({"i": 0, "measured": {"plant_height": 1.0}}) + "\n")
        (lib / "manifest.yaml").write_text(yaml.safe_dump({"variant": name, "plants": {"file": "plants.jsonl"},
                                                           "renders": {"cache": None}, "inputs": {"card": {"path": "c.yaml"}}}))
        out[name] = rep.load_run(lib)
    assert (out["v1e"]["v"], out["v1e"]["name"]) == (1, "v1e") and out["v2"]["v"] == 2 and out["python"]["v"] == 0
