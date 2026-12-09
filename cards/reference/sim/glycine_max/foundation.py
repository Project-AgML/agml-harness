"""Soybean on PyHelios: the reference foundation code (Claude, by hand, 2026-12-08), read with link.yaml next to it.
The generic library builder (sim/library/build.py) imports it; a library's manifest records its hash.

Variants (link.yaml `variants`):
  v1  the Helios soybean model as it is; only its parameters are set
  v2  v1 + the Python pod (../prototypes/legume_pod.py: seeds per pod from the card) + branches beyond the model's 5
      (added as child shoots on the next main-stem nodes partway through growth)

The contract with the builder is the same as wheat's (see ../triticum_aestivum/foundation.py). Counts the model
draws at random (branches, pods) are calibrated per plant with trial builds in prepare(), so each plant gets close
to its target count: prepare() guesses at the trial internode length, finish() searches on the final plant.
"""

from __future__ import annotations

import math

import numpy as np

import legume_pod
import library_core as core

MODEL = "soybean"
VARIANTS = ("v1", "v2")
GROUPS = ["field"]          # the card has no groups
SAMPLED = {"plant_height": None, "stem_node_number": None, "branches_per_plant": None, "leaflet_length": None,
           "pods_per_plant": None, "fruit_length": None, "seeds_per_fruit": None, "petiole_length": None}
# main-stem (trifoliate) internode_length_max; branches keep the model's ratio to it (0.035 / 0.045)
HEIGHT_KNOB = {"parameter": "internode_length_max", "trials": (0.045, 0.0675), "range": (0.003, 0.2)}

RENDER_HEIGHT = 1.3             # m framed by the plant renders (the card's tallest plant is 1.28 m)
CLOSE_UP_DISTANCE = 0.3         # m from the highest pod for the close-up
POD_MESH_LENGTH = 1.1647        # SoybeanPod.obj along its principal axis at scale 1
TERMINAL_LEAFLET_RATIO = 1.02   # terminal leaflet base-to-tip / leaf prototype_scale (petiolule included; probed)
BRANCH_INTERNODE_RATIO = 0.035 / 0.045
MODEL_BRANCH_NODES = 5          # SoybeanPhytomerCreationFunction: branches only from the 5 lowest main-stem nodes
UNIFOLIATE_NODES = 1            # the unifoliate node is a separate one-node base shoot, counted on the main stem
FLOWERS_PER_PEDUNCLE_MAX = 40   # raceme size cap when raising it to reach a pod target (not on the card)
EXTRA_BRANCHES_AT = 35          # days: v2 adds its extra branches when the main stem has enough nodes


# ---- targets -> settings (pure) ---------------------------------------------------------------------------------


def settings(t: dict, variant: str) -> dict:
    nodes = max(UNIFOLIATE_NODES + 1, int(round(t["stem_node_number"])))
    branches = max(0, int(round(t["branches_per_plant"])))
    s = {
        "leaf_prototype_scale": t["leaflet_length"] / TERMINAL_LEAFLET_RATIO,
        "max_nodes": nodes - UNIFOLIATE_NODES,                            # trifoliate shoot
        "fruit_prototype_scale": t["fruit_length"] / POD_MESH_LENGTH,
        "branches": min(branches, MODEL_BRANCH_NODES),                    # from the model's 5 branching nodes
        "pods": max(0, int(round(t["pods_per_plant"]))),
        "petiole_length": t["petiole_length"],
    }
    if variant == "v2":
        s["fruit_prototype_scale"] = t["fruit_length"]                     # the Python pod is unit-long
        s["seeds"] = int(min(4, max(1, round(t["seeds_per_fruit"]))))
        room = max(0, s["max_nodes"] - MODEL_BRANCH_NODES)                 # main-stem nodes above the model's 5
        s["extra_branches"] = min(max(0, branches - MODEL_BRANCH_NODES), room)
    return s


def height_target(t: dict, variant: str) -> float:
    return t["plant_height"]


# ---- building (Helios) ------------------------------------------------------------------------------------------


def _shoot_types(pa, s: dict, knob: float, variant: str) -> None:
    from pyhelios.plant_architecture_params import RandomParameterFloat, RandomParameterInt, ShootParameters

    const = RandomParameterFloat.constant
    for label in ("trifoliate", "branch"):
        sp = ShootParameters.from_dict(pa.getCurrentShootParameters(label))
        ph = sp.phytomer_parameters
        ph.leaf.prototype_scale = const(s["leaf_prototype_scale"])
        ph.petiole.length = const(s["petiole_length"])
        ph.inflorescence.fruit_prototype_scale = const(s["fruit_prototype_scale"])
        if "flowers_per_peduncle" in s:
            ph.inflorescence.flowers_per_peduncle = RandomParameterInt.constant(s["flowers_per_peduncle"])
        if "fruit_set" in s:
            sp.fruit_set_probability = const(s["fruit_set"])
        if label == "trifoliate":
            sp.max_nodes = RandomParameterInt.constant(s["max_nodes"])
            sp.internode_length_max = const(knob)
            if "branch_p" in s:
                sp.vegetative_bud_break_probability_min = const(s["branch_p"])
        else:
            sp.internode_length_max = const(knob * BRANCH_INTERNODE_RATIO)
        pa.defineShootType(label, sp)
    if variant == "v2":  # after defineShootType (redefining keeps the prototype function)
        pod = legume_pod.make_pod(s["fruit_prototype_scale"], s["seeds"])
        for label in ("trifoliate", "branch"):
            pa.setFruitPrototypeFunction(label, pod)


def _main_shoot(pa, pid) -> int:
    """The trifoliate main stem: the rank-0 shoot with the most nodes (the unifoliate base shoot has one)."""
    rank0 = [k for k in pa.getAllShootIDs(pid) if pa.getShoot(pid, k)["rank"] == 0]
    return max(rank0, key=lambda k: pa.getShootNodeCount(pid, k))


def build(s: dict | None, knob: float, age: float, seed: int, variant: str = "v1"):
    """One plant in a fresh Context. s None = the model's defaults. v2 with extra branches: grow to
    EXTRA_BRANCHES_AT days, add a branch on each main-stem node above the model's 5, then grow on to `age`."""
    from pyhelios import Context, PlantArchitecture
    from pyhelios.types import AxisRotation, vec3

    ctx = Context()
    ctx.seedRandomGenerator(seed)
    pa = PlantArchitecture(ctx)
    pa.loadPlantModelFromLibrary(MODEL)
    if s is not None:
        _shoot_types(pa, s, knob, variant)
    extra = (s or {}).get("extra_branches", 0) if variant == "v2" else 0
    if not extra or age <= EXTRA_BRANCHES_AT:
        return ctx, pa, pa.buildPlantInstanceFromLibrary(vec3(0, 0, 0), age)
    pid = pa.buildPlantInstanceFromLibrary(vec3(0, 0, 0), EXTRA_BRANCHES_AT)
    main = _main_shoot(pa, pid)
    have = pa.getShootNodeCount(pid, main)
    for j, node in enumerate(range(MODEL_BRANCH_NODES, min(have, MODEL_BRANCH_NODES + extra))):
        # alternate sides, 25 degrees off the stem, like the model's own branches (insertion 20-30 degrees)
        rot = AxisRotation(math.radians(25), math.radians(180 * (j % 2)), 0)
        pa.addChildShoot(pid, main, node, 1, rot, 0.002, knob * BRANCH_INTERNODE_RATIO, 0.1, 0.1, 0, "branch")
    pa.advanceTime(age - EXTRA_BRANCHES_AT, plant_id=pid)
    return ctx, pa, pid


def _branches(pa, pid) -> int:
    return sum(1 for k in pa.getAllShootIDs(pid) if pa.getShoot(pid, k)["rank"] == 1)


def prepare(s: dict, age: float, seed: int, variant: str) -> dict:
    """First guesses for the random counts, at the trial internode length (the builder then solves the height):
    the branch bud-break probability, the raceme size (flowers per peduncle) the pod target needs, and a fruit-set
    probability. finish() then calibrates both counts on the plant as it will be built."""
    knob = HEIGHT_KNOB["trials"][0]
    s = {**s, "branch_p": s["branches"] / MODEL_BRANCH_NODES}

    def pods(**kw) -> int:
        ctx, pa, pid = build({**s, **kw}, knob, age, seed, variant)
        return len(pa.getPlantFruitObjectIDs(pid))

    # pods set (or not) a whole peduncle at a time, so counts move in steps of the raceme size: use the smallest
    # raceme whose capacity reaches the target
    cap1 = pods(flowers_per_peduncle=1, fruit_set=1.0)
    k = int(min(FLOWERS_PER_PEDUNCLE_MAX, max(1, math.ceil(s["pods"] / cap1)))) if cap1 else 4
    cap = pods(flowers_per_peduncle=k, fruit_set=1.0)
    s.update(flowers_per_peduncle=k, pod_capacity=cap, fruit_set=min(1.0, s["pods"] / cap) if cap else 1.0)
    return s


def finish(s: dict, knob: float, age: float, seed: int, variant: str, tries: int = 16) -> dict:
    """Calibrate branches and pods on the plant as it will be built (final internode length, same seed). Each
    change to a probability shifts the model's random draws, so counts are searched, not predicted: branches first
    (bisecting the bud-break probability), then pods (secant on the fruit-set probability, kept inside the bracket
    found so far). The settings of the closest build are kept, so the final build reproduces its counts exactly."""
    s = dict(s)
    want_b, want_p = s["branches"] + s.get("extra_branches", 0), s["pods"]
    b_lo, b_hi, f_lo, f_hi = 0.0, 1.0, 0.0, 1.0
    best, log = None, []
    for _ in range(tries):
        ctx, pa, pid = build(s, knob, age, seed, variant)
        b, c = _branches(pa, pid), len(pa.getPlantFruitObjectIDs(pid))
        log.append([round(s["branch_p"], 4), round(s["fruit_set"], 4), s["flowers_per_peduncle"], b, c])
        score = (abs(b - want_b), abs(c - want_p))
        if best is None or score < best[0]:
            best = (score, s["branch_p"], s["fruit_set"], s["flowers_per_peduncle"])
        if score == (0, 0):
            break
        if b != want_b and s["branches"] not in (0, MODEL_BRANCH_NODES):
            b_lo, b_hi = (s["branch_p"], b_hi) if b < want_b else (b_lo, s["branch_p"])
            s["branch_p"] = (b_lo + b_hi) / 2
            f_lo, f_hi = 0.0, 1.0                                # pods are re-searched for the new branches
            continue
        if c < want_p and s["fruit_set"] >= 0.999 and s["flowers_per_peduncle"] < FLOWERS_PER_PEDUNCLE_MAX:
            # every peduncle already sets: more flowers per raceme (the capacity guess was made on another plant)
            k = s["flowers_per_peduncle"]
            s["flowers_per_peduncle"] = int(min(FLOWERS_PER_PEDUNCLE_MAX, max(k + 1, math.ceil(k * want_p / max(c, 1)))))
            f_lo, f_hi = 0.0, 1.0
            continue
        f_lo, f_hi = (s["fruit_set"], f_hi) if c < want_p else (f_lo, s["fruit_set"])
        guess = s["fruit_set"] * want_p / c if c else 2 * s["fruit_set"] + 0.05
        s["fruit_set"] = guess if f_lo < guess < f_hi else (f_lo + f_hi) / 2
        if f_hi - f_lo < 1e-4:
            break
    s["branch_p"], s["fruit_set"], s["flowers_per_peduncle"] = best[1], best[2], best[3]
    s["count_search"] = log
    return s


# ---- measuring (Helios) -----------------------------------------------------------------------------------------


def _verts(ctx, uuids: list[int]) -> np.ndarray:
    if not uuids:
        return np.empty((0, 3))
    flat, _ = ctx.getPrimitiveVertices(list(uuids))
    return np.asarray(flat, float).reshape(-1, 3)


def height(ctx, pa, pid) -> float:
    """Main-stem height: base to the apex of the main stem, leaves excluded, as the card's source measures it
    (cotyledon node to the apex; Helios has no cotyledon node, so from the ground)."""
    return pa.getPlantStemHeight(pid)


def measure(ctx, pa, pid, s: dict, variant: str) -> tuple[dict, dict]:
    """The card's traits on the built plant (keys = card trait ids; see link.yaml for each measure)."""
    rank0 = [k for k in pa.getAllShootIDs(pid) if pa.getShoot(pid, k)["rank"] == 0]
    main = _main_shoot(pa, pid)
    n = pa.getShootNodeCount(pid, main)
    tr = {"plant_height": height(ctx, pa, pid),
          "stem_node_number": sum(pa.getShootNodeCount(pid, k) for k in rank0),
          "branches_per_plant": _branches(pa, pid)}
    ex = {"plant_height_bbox": pa.getPlantHeight(pid)}
    # the terminal leaflet of the 4th node from the top of the main stem (the card's measure): the longest of its
    # leaflets, base (Helios's leaf base) to tip
    node = max(0, n - 4)
    groups = pa.getPhytomerLeafObjectIDs(pid, main, node)
    if groups and groups[0]:
        objs = list(pa.getPlantLeafObjectIDs(pid))
        bases = [[b.x, b.y, b.z] for b in pa.getPlantLeafBases(pid)]
        lengths = [core.base_to_tip(_verts(ctx, ctx.getObjectPrimitiveUUIDs([o])), bases[objs.index(o)]) for o in groups[0]]
        tr["leaflet_length"] = max(lengths)
        tr["leaflets_per_leaf"] = len(groups[0])
        ex["leaflet_node"] = node
    tr["internode_length"] = tr["plant_height"] / max(tr["stem_node_number"], 1)   # the card's ratio relation
    # the petiole of the 5th node from the top (the card's measure): the petiole nearest that leaf's leaflet bases,
    # its length along its axis (curvature shortens this by 1-4%)
    node5 = max(0, n - 5)
    g5 = pa.getPhytomerLeafObjectIDs(pid, main, node5)
    if g5 and g5[0]:
        objs = list(pa.getPlantLeafObjectIDs(pid))
        lb = np.array([[b.x, b.y, b.z] for b in pa.getPlantLeafBases(pid)])[[objs.index(o) for o in g5[0]]]
        best = min(((np.linalg.norm(_verts(ctx, ctx.getObjectPrimitiveUUIDs([o]))[:, None] - lb[None], axis=2).min(), o)
                    for o in pa.getPlantPetioleObjectIDs(pid)), default=None)
        if best:
            tr["petiole_length"] = core.principal_extent(_verts(ctx, ctx.getObjectPrimitiveUUIDs([best[1]])))
            ex["petiole_node"] = node5
    fruits = list(pa.getPlantFruitObjectIDs(pid))
    tr["pods_per_plant"] = len(fruits)
    if fruits:
        uu = [list(ctx.getObjectPrimitiveUUIDs([o])) for o in fruits]
        lengths = [core.principal_extent(_verts(ctx, u)) for u in uu]
        tr["fruit_length"] = float(np.median(lengths))
        ex["fruit_length_range"] = [min(lengths), max(lengths)]
        if variant == "v2":
            seeds = [legume_pod.seeds_in(ctx, u) for u in uu]
            tr["seeds_per_fruit"] = float(np.median(seeds))
        top = max(range(len(fruits)), key=lambda j: _verts(ctx, uu[j])[:, 2].max())
        ex["close_up"] = _verts(ctx, uu[top]).mean(0).tolist()   # the highest pod, for the close-up render
    return tr, ex
