"""Shared helpers for building on a Helios plant model with Helios's own shoot system: more side shoots (tillers,
branches) than a model's build wrapper allows, placed as child shoots.

Helios's library models cap side shoots in their creation function (the wheat model breaks the buds of at most
`tiller_count` <= 4 crown nodes and kills the rest). The brief's way past a cap is Helios's own shoot system: load
the model, take its shoot types, stop the buds from breaking on their own, then grow the plant by hand
(addPlantInstance, addBaseStemShoot, addChildShoot, advanceTime). Builders kept rediscovering this, at a cost, and
one run fell short (tillers 7 against a card's 8-16); so it is written once here. Nothing in this file is about
one crop: the shoot type names, how many shoots and their angles all come from the caller (the build file, from
the card's targets).

    from helios_shoots import set_param, quiet_buds, add_side_shoots

    pa.loadPlantModelFromLibrary("wheat")
    for t in ("mainstem", "tiller"):
        sp = quiet_buds(pa.getCurrentShootParameters(t))      # no shoots of Helios's own choosing
        set_param(sp, "internode_length_max", knob)            # sizes from the card's targets
        pa.defineShootType(t, sp)
    pid = pa.addPlantInstance(vec3(0, 0, 0), 0.0)
    main = pa.addBaseStemShoot(pid, 4, AxisRotation(0, 0, 0), 0.001, knob, 0.01, 0.01, 0, "mainstem")
    add_side_shoots(pa, pid, main, n=13, shoot_type="tiller", internode_length_max=knob, seed=seed)
    pa.advanceTime(age, plant_id=pid)

build_file imports work because sim/library is on the build's path (library_core.load_foundation).
"""
from __future__ import annotations

import math
import random

BUD_KEYS = ("vegetative_bud_break_probability_min", "vegetative_bud_break_probability_max",
            "vegetative_bud_break_probability_decay_rate")


def set_param(obj: dict, key: str, value) -> None:
    """Set a shoot parameter in its dict form (getCurrentShootParameters), keeping its kind: a distribution becomes
    a constant one, bools, ints and floats stay what they were."""
    cur = obj.get(key) if isinstance(obj, dict) else None
    if isinstance(cur, dict) and "distribution" in cur:
        obj[key] = {"distribution": "constant", "parameters": [float(value)]}
    elif isinstance(cur, bool):
        obj[key] = bool(value)
    elif isinstance(cur, int):
        obj[key] = int(round(value))
    elif isinstance(cur, float):
        obj[key] = float(value)
    else:
        obj[key] = {"distribution": "constant", "parameters": [float(value)]}


def quiet_buds(sp: dict) -> dict:
    """A shoot type whose buds never break on their own: the side shoots are the ones placed with add_side_shoots.
    Returns the same dict (pass it to defineShootType)."""
    for k in BUD_KEYS:
        if k in sp:
            set_param(sp, k, 0.0)
    internode = ((sp.get("phytomer_parameters") or {}).get("internode") or {})
    if "max_vegetative_buds_per_petiole" in internode:
        set_param(internode, "max_vegetative_buds_per_petiole", 0)
    return sp


def add_side_shoots(pa, pid: int, parent: int, n: int, shoot_type: str, internode_length_max: float,
                    seed: int = 0, base_nodes: int = 4, pitch_deg: tuple[float, float] = (5.0, 15.0),
                    yaw_jitter: float = 0.3, internode_radius: float = 0.001, current_nodes: int = 1,
                    on_primaries_node: int = 0) -> list[int]:
    """Place n side shoots of `shoot_type` on a plant, beyond any cap of the model's own build wrapper.

    First on the parent's lowest `base_nodes` nodes (one per node, spread round the stem), then, for the rest,
    second-order shoots on node `on_primaries_node` of those (as tillers grow on tillers), spread round the crown.
    Each starts with `current_nodes` nodes and grows with the plant (advanceTime). Angles: pitch drawn in
    `pitch_deg` (degrees from the parent), azimuth evenly spaced with +-`yaw_jitter` radians. Returns the new
    shoot ids (fewer than n if Helios refused some; the caller measures the plant, so a short count shows)."""
    from pyhelios.types import AxisRotation   # Helios environment only

    rng = random.Random(seed)
    n = max(0, int(n))
    first = []
    for i in range(min(n, base_nodes)):
        az = 2 * math.pi * i / max(1, min(n, base_nodes)) + rng.uniform(-yaw_jitter, yaw_jitter)
        rot = AxisRotation(math.radians(rng.uniform(*pitch_deg)), az, rng.uniform(-0.1, 0.1))
        try:
            first.append(pa.addChildShoot(pid, parent, i, current_nodes, rot, internode_radius,
                                          internode_length_max, 0.01, 0.01, 0, shoot_type))
        except Exception as e:   # noqa: BLE001 - Helios refuses a node it has no bud on; the count shows it
            print(f"[helios_shoots] side shoot on node {i} refused: {e!r}")
    out = list(first)
    rest = n - len(first)
    for j in range(rest if first else 0):
        par = first[j % len(first)]
        az = 2 * math.pi * (j + 0.5) / max(1, rest) + rng.uniform(-yaw_jitter, yaw_jitter)
        rot = AxisRotation(math.radians(rng.uniform(*pitch_deg)), az, rng.uniform(-0.1, 0.1))
        try:
            out.append(pa.addChildShoot(pid, par, on_primaries_node, current_nodes, rot, internode_radius,
                                        internode_length_max, 0.01, 0.01, 0, shoot_type))
        except Exception as e:   # noqa: BLE001
            print(f"[helios_shoots] second-order side shoot {j} refused: {e!r}")
    return out
