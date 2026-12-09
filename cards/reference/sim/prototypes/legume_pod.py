"""Shared organ prototype: a legume pod (soybean now; common bean, cowpea or pea later). Reference copy (Claude, by
hand, 2026-12-08). A crop's foundation.py imports it; a library's manifest records its hash.

The pod is unit-long along +x, base (stalk end) at the origin, as PyHelios expects of a fruit prototype
(PlantArchitecture.setFruitPrototypeFunction scales it by the shoot's fruit_prototype_scale). It is a tube that
swells over each seed and narrows between them, bending slightly, with a short beak at the tip. Each seed's
section is its own tube, tagged with primitive data so seeds can be counted on the built plant:
  pod_part  seed | beak
  seed      seed index within the pod (seed sections)

pod_profile is pure geometry (numpy only, tested without Helios); make_pod needs PyHelios.
"""

from __future__ import annotations

import numpy as np

NAME = "legume_pod"
SEED_RADIUS = 0.0045         # m, pod half-width over a seed (soybean pods are about 1 cm wide); not on the card
NECK_RADIUS = 0.0030         # m, between seeds
TIP_RADIUS = 0.0006          # m, at the stalk end and the beak
BEAK = 0.06                  # fraction of the pod length taken by the beak
BEND = 0.06                  # sideways bow of the pod, fraction of its length
COLOUR = (0.52, 0.56, 0.24)


def pod_profile(seeds: int, length: float, points_per_seed: int = 6) -> list[dict]:
    """The pod as one section per seed plus the beak, unit-long along +x: for each section its kind, seed index,
    centre-line points and radii (radii in m divided by `length`, so the pod keeps its absolute width)."""
    seeds = max(1, int(seeds))
    body = 1.0 - BEAK
    r_seed, r_neck, r_tip = SEED_RADIUS / length, NECK_RADIUS / length, TIP_RADIUS / length

    def centre(x: np.ndarray) -> np.ndarray:
        return np.stack([x, np.zeros_like(x), BEND * np.sin(np.pi * x)], axis=1)

    out = []
    for i in range(seeds):
        a, b = body * i / seeds, body * (i + 1) / seeds
        x = np.linspace(a, b, points_per_seed + 1)
        u = (x - a) / (b - a)                                   # 0..1 across this seed
        r = r_neck + (r_seed - r_neck) * np.sin(np.pi * u)      # swell over the seed
        if i == 0:
            r = np.where(u < 0.5, r_tip + (r - r_tip) * np.sin(np.pi * u), r)   # taper to the stalk
        out.append({"kind": "seed", "seed": i, "points": centre(x), "radii": r})
    x = np.linspace(body, 1.0, 3)
    out.append({"kind": "beak", "seed": None, "points": centre(x), "radii": np.linspace(r_neck, r_tip * 0.5, 3)})
    return out


def make_pod(length: float, seeds: int):
    """A fruit prototype function for pods `length` m long with `seeds` seeds."""
    from pyhelios.types import RGBcolor, vec3

    colour = RGBcolor(*COLOUR)
    sections = pod_profile(seeds, length)

    def pod(ctx, subdivisions: int, build_parameters: dict) -> list[int]:
        uu = []
        for s in sections:
            t = ctx.addTube([vec3(*p) for p in s["points"]], [float(r) for r in s["radii"]], ndivs=8, colors=colour)
            ctx.setPrimitiveDataString(t, "pod_part", s["kind"])
            if s["seed"] is not None:
                ctx.setPrimitiveDataInt(t, "seed", s["seed"])
            uu += t
        return uu

    return pod


def seeds_in(ctx, uuids: list[int]) -> int:
    """Number of seed sections among a pod's primitives."""
    return len({ctx.getPrimitiveData(u, "seed", int) for u in uuids
                if ctx.doesPrimitiveDataExist(u, "pod_part") and ctx.getPrimitiveData(u, "pod_part", str) == "seed"})
