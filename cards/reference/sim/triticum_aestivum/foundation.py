"""Bread wheat on PyHelios: the reference foundation code (Claude, by hand, 2026-12-08), read with link.yaml next to
it. The generic library builder (sim/library/build.py) imports it; a library's manifest records its hash.

Variants (link.yaml `variants`):
  v1  the Helios wheat model as it is; only its parameters are set
  v2  v1 + the Python spike (../prototypes/grass_spike.py) + secondary tillers for ears beyond 5

The contract with the builder:
  MODEL, VARIANTS, SAMPLED, GROUPS, HEIGHT_KNOB
  settings(targets, variant)                      trait targets -> Helios settings (pure)
  height_target(targets, variant)                 what the height calibration aims at (pure)
  prepare(settings, age, seed, variant)           settings completed by trial builds (v2: secondary tillers)
  build(settings, knob, age, seed, variant)       one plant in a fresh Context -> (ctx, pa, pid)
  height(ctx, pa, pid)                            the height the knob is calibrated on
  measure(ctx, pa, pid, settings, variant)        the card's traits on the built plant -> (traits, extra)
Everything Helios is imported inside the functions, so the pure part runs (and is tested) without Helios.
"""

from __future__ import annotations

import numpy as np

import grass_spike
import library_core as core

MODEL = "wheat"
VARIANTS = ("v1", "v2")
GROUPS = ["landrace", "modern_cultivar"]
# trait -> how its card row is chosen: "group" (the plant's group), a context phrase, or None (the ungrouped row).
# The order is the Latin hypercube's column order: keep it, or the sampled targets change.
SAMPLED = {"plant_height": "group", "tillers_per_plant": "dense field stands", "flag_leaf_length": None,
           "flag_leaf_width": None, "peduncle_length": None, "inflorescence_length": None, "awn_length": None,
           "spikelets_per_inflorescence": None, "florets_per_spikelet": None}
# culm internode_length_max: two trial values, then the solved one, clipped to the range
HEIGHT_KNOB = {"parameter": "internode_length_max", "trials": (0.15, 0.225), "range": (0.02, 0.6)}

SPIKE_MESH_LENGTH = 1.106    # WheatSpike.obj, spike + awns along its axis at scale 1 (max - min of its x vertices)
FLAG_BLADE_FRACTION = 0.88   # flag blade / longest blade (wheatBladeLengthFraction)
FLAG_SHEATH_RATIO = 0.78     # flag sheath / flag blade (wheatSheathLength, top rank)
MAX_TILLERS = 4              # build parameter tiller_count range 0-4
PRIMARY_EARS = 1 + MAX_TILLERS


# ---- targets -> settings (pure) ---------------------------------------------------------------------------------


def settings(t: dict, variant: str) -> dict:
    """Helios wheat settings for one plant's trait targets (m and counts)."""
    flag = t["flag_leaf_length"]
    s = {
        "leaf_prototype_scale": flag / FLAG_BLADE_FRACTION,
        "leaf_aspect_ratio": t["flag_leaf_width"] / flag,
        "peduncle_length": t["peduncle_length"],
        "fruit_prototype_scale": (t["inflorescence_length"] + t["awn_length"]) / SPIKE_MESH_LENGTH,
        "tiller_count": int(min(MAX_TILLERS, max(0, round(t["tillers_per_plant"]) - 1))),
    }
    if variant == "v1":  # the Helios spike mesh scales spike and awns together; its awn share is the card target
        s["awn_in_height"] = t["awn_length"]
    if variant == "v2":  # the Python spike is one spike long (awns not included); counts and awns from the card
        s["fruit_prototype_scale"] = t["inflorescence_length"]
        s["spikelets"] = int(max(1, round(t["spikelets_per_inflorescence"])))
        s["florets"] = int(max(1, round(t["florets_per_spikelet"])))
        s["awn_length"] = max(0.0, t["awn_length"])
        s["extra_ears"] = max(0.0, t["tillers_per_plant"] - PRIMARY_EARS)
    return s


def height_target(t: dict, variant: str) -> float:
    """v1's height is the bounding box, which includes the awns; v2 measures without them."""
    return t["plant_height"] + (t["awn_length"] if variant == "v1" else 0.0)


def secondary_tiller_probability(extra_ears: float, capacity: int) -> float:
    """Bud-break probability on the tillers that gives `extra_ears` secondary tillers on average, when `capacity`
    secondary tillers grow at probability 1."""
    if extra_ears <= 0 or capacity <= 0:
        return 0.0
    return float(min(1.0, extra_ears / capacity))


def flag_sheath_length(flag_blade_length: float) -> float:
    return FLAG_SHEATH_RATIO * flag_blade_length


# ---- building (Helios) ------------------------------------------------------------------------------------------


def _shoot_types(pa, s: dict, knob: float, variant: str) -> None:
    """Redefine the wheat main stem and tiller with this plant's settings (everything else stays Helios's). v2 also
    gives the tillers buds (secondary tillers, type tiller2, which bear none) and installs the Python spike."""
    from pyhelios.plant_architecture_params import RandomParameterFloat, RandomParameterInt, ShootParameters

    p_secondary = s.get("secondary_p", 0.0)
    labels = ["mainstem", "tiller"]
    for label in labels:
        sp = ShootParameters.from_dict(pa.getCurrentShootParameters(label))
        ph = sp.phytomer_parameters
        ph.leaf.prototype_scale = RandomParameterFloat.constant(s["leaf_prototype_scale"])
        ph.leaf.prototype.leaf_aspect_ratio = RandomParameterFloat.constant(s["leaf_aspect_ratio"])
        ph.peduncle.length = RandomParameterFloat.constant(s["peduncle_length"])
        ph.inflorescence.fruit_prototype_scale = RandomParameterFloat.constant(s["fruit_prototype_scale"])
        sp.internode_length_max = RandomParameterFloat.constant(knob)
        if variant == "v2" and label == "tiller":
            tiller2 = ShootParameters.from_dict(sp.to_dict())
            tiller2.child_shoot_types = None
            pa.defineShootType("tiller2", tiller2)
            ph.internode.max_vegetative_buds_per_petiole = RandomParameterInt.constant(1 if p_secondary > 0 else 0)
            for k in ("vegetative_bud_break_probability_min", "vegetative_bud_break_probability_max"):
                setattr(sp, k, RandomParameterFloat.constant(p_secondary))
            sp.vegetative_bud_break_probability_decay_rate = RandomParameterFloat.constant(0.0)
            sp.child_shoot_types = {"labels": ["tiller2"], "probabilities": [1.0]}
        pa.defineShootType(label, sp)
    if variant == "v2":  # after defineShootType (redefining a shoot type keeps its prototype function)
        spike = grass_spike.make_spike(s["fruit_prototype_scale"], s["spikelets"], s["florets"], s["awn_length"])
        for label in labels + ["tiller2"]:
            pa.setFruitPrototypeFunction(label, spike)


def build(s: dict | None, knob: float, age: float, seed: int, variant: str = "v1"):
    """One plant in a fresh Context. s None = the model's defaults."""
    from pyhelios import Context, PlantArchitecture
    from pyhelios.types import vec3

    ctx = Context()
    ctx.seedRandomGenerator(seed)
    pa = PlantArchitecture(ctx)
    pa.loadPlantModelFromLibrary(MODEL)
    if s is not None:
        _shoot_types(pa, s, knob, variant)
    params = {"tiller_count": s["tiller_count"]} if s else None
    pid = pa.buildPlantInstanceFromLibrary(vec3(0, 0, 0), age, build_parameters=params)
    return ctx, pa, pid


def prepare(s: dict, age: float, seed: int, variant: str) -> dict:
    """v2: how many secondary tillers grow at bud-break probability 1, and the probability for this plant's extra
    ears. v1: nothing to add."""
    s = {**s, "secondary_p": 0.0, "secondary_capacity": None}
    if variant == "v2" and s["extra_ears"] > 0:
        ctx, pa, pid = build({**s, "secondary_p": 1.0}, HEIGHT_KNOB["trials"][0], age, seed, variant)
        s["secondary_capacity"] = len(pa.getPlantFruitObjectIDs(pid)) - (1 + s["tiller_count"])
        s["secondary_p"] = secondary_tiller_probability(s["extra_ears"], s["secondary_capacity"])
    return s


# ---- measuring (Helios) -----------------------------------------------------------------------------------------


def _verts(ctx, uuids: list[int]) -> np.ndarray:
    if not uuids:
        return np.empty((0, 3))
    flat, _ = ctx.getPrimitiveVertices(list(uuids))
    return np.asarray(flat, float).reshape(-1, 3)


def _nearest(ctx, objs: list[int], point: np.ndarray, label: str | None = None) -> list[int]:
    """Primitive UUIDs of the object with a vertex closest to `point` (only primitives labelled `label` if given)."""
    best_u, best_d = [], np.inf
    for o in objs:
        uu = list(ctx.getObjectPrimitiveUUIDs([o]))
        if label and uu:
            uu = list(ctx.filterPrimitivesByData(uu, "object_label", label))
        v = _verts(ctx, uu)
        if len(v) == 0:
            continue
        d = np.linalg.norm(v - point, axis=1).min()
        if d < best_d:
            best_u, best_d = uu, d
    return best_u


def height(ctx, pa, pid) -> float:
    """Ground to the highest point, awns left out when they are tagged (v2); otherwise the bounding box (v1)."""
    awns = set(grass_spike.parts(ctx, list(ctx.getObjectPrimitiveUUIDs(pa.getPlantFruitObjectIDs(pid))), "awn"))
    if not awns:
        return pa.getPlantHeight(pid)
    uu = list(ctx.getObjectPrimitiveUUIDs(pa.getAllPlantObjectIDs(pid)))
    v = _verts(ctx, [u for u in uu if u not in awns])
    return float(v[:, 2].max() - _verts(ctx, uu)[:, 2].min())


def measure(ctx, pa, pid, s: dict, variant: str) -> tuple[dict, dict]:
    """The card's traits measured on the built plant (keys = card trait ids; see link.yaml for each measure), and
    extra measurements behind them. The main stem's flag leaf, peduncle and ear are those nearest the top of its culm
    (shoot 0's last internode vertex = the flag ligule)."""
    ex = {"plant_height_bbox": pa.getPlantHeight(pid), "plant_height_no_awns": height(ctx, pa, pid)}
    tr = {"tillers_per_plant": len(pa.getPlantFruitObjectIDs(pid))}
    top = np.asarray([[p.x, p.y, p.z] if hasattr(p, "x") else list(p) for p in pa.getShootInternodeVertices(pid, 0)], float)[-1]
    leaf = _nearest(ctx, pa.getPlantLeafObjectIDs(pid), top, "leaf")
    if leaf:
        tr["flag_leaf_length"], tr["flag_leaf_width"] = core.blade_length_width(_verts(ctx, leaf), top)
        tr["flag_leaf_length_width_ratio"] = tr["flag_leaf_length"] / tr["flag_leaf_width"]   # the card's ratio
    pv = _verts(ctx, _nearest(ctx, pa.getPlantPeduncleObjectIDs(pid), top))
    ex["peduncle_visible"] = core.principal_extent(pv) if len(pv) else None
    tr["peduncle_length"] = (ex["peduncle_visible"] or 0) + flag_sheath_length(tr.get("flag_leaf_length") or 0)
    ped_top = pv[np.argmax(np.linalg.norm(pv - top, axis=1))] if len(pv) else top
    ear = _nearest(ctx, pa.getPlantFruitObjectIDs(pid), ped_top)
    ev = _verts(ctx, ear)
    ex["ear_length_with_awns"] = core.principal_extent(ev) if len(ev) else None
    ex["close_up"] = ev.mean(0).tolist() if len(ev) else None
    if variant == "v1":  # the bounding box includes the awns: take the plant's awn length off (link.yaml)
        tr["plant_height"] = ex["plant_height_bbox"] - s["awn_in_height"]
    else:
        tr["plant_height"] = ex["plant_height_no_awns"]
    awn, florets = grass_spike.parts(ctx, ear, "awn"), grass_spike.parts(ctx, ear, "floret")
    if florets:  # the Python spike: count and measure its parts
        tr["inflorescence_length"] = core.principal_extent(_verts(ctx, [u for u in ear if u not in set(awn)]))
        ids = {ctx.getPrimitiveData(u, "part_id", int) for u in florets}
        tr["spikelets_per_inflorescence"] = len({ctx.getPrimitiveData(u, "spikelet", int) for u in florets})
        tr["florets_per_spikelet"] = len(ids) / tr["spikelets_per_inflorescence"]
        by_awn: dict[int, list[int]] = {}
        for u in awn:
            by_awn.setdefault(ctx.getPrimitiveData(u, "part_id", int), []).append(u)
        tr["awn_length"] = max((core.principal_extent(_verts(ctx, g)) for g in by_awn.values()), default=0.0)
    return tr, ex
