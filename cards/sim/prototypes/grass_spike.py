"""Shared organ prototype: a grass spike (wheat now; barley, triticale or rye later). Reference copy (Claude, by hand,
2026-12-08). A crop's foundation.py imports it; a library's manifest records its hash.

The spike is unit-long along +x, base at the origin, as PyHelios expects of a fruit prototype
(PlantArchitecture.setFruitPrototypeFunction scales it by the shoot's fruit_prototype_scale). Spikelets alternate on
the two sides of the rachis, florets fan within each spikelet, and an awn may grow from each floret tip. Parts are
tagged with primitive data, so they can be measured on the built plant:
  spike_part  rachis | floret | awn
  spikelet    spikelet index (florets)
  part_id     floret index within the spike (florets and their awns)

spike_layout is pure geometry (numpy only, tested without Helios); make_spike needs PyHelios.
"""

from __future__ import annotations

import numpy as np

NAME = "grass_spike"
FLORET_LENGTH = 0.011        # m, one floret (lemma) of a bread-wheat spikelet; fixed, not on the card
AWN_RADIUS = 0.0003          # m
GREEN, AWN_COLOUR = (0.45, 0.52, 0.2), (0.62, 0.6, 0.33)


def spike_layout(spikelets: int, florets: int, floret_unit: float, awn_unit: float) -> list[dict]:
    """The parts of a unit-length spike along +x: spikelets alternating on the two sides of the rachis, florets
    fanned within each spikelet, an awn from each floret tip. Returns one dict per floret: spikelet, floret index,
    base, tip, awn tip (None when awnless)."""
    out = []
    for i in range(spikelets):
        x = 0.04 + 0.92 * (i + 0.5) / spikelets
        side = 1 if i % 2 == 0 else -1
        d = np.array([0.75, 0.66 * side, 0.0])
        d /= np.linalg.norm(d)
        for k in range(florets):
            phi = np.radians(-20 + 40 * (k + 0.5) / florets) if florets > 1 else 0.0
            # fan within the plane of the spikelet axis and z
            axis = np.cos(phi) * d + np.sin(phi) * np.array([0.0, 0.0, 1.0])
            base = np.array([x, 0.0, 0.0]) + d * (0.2 * floret_unit * k)
            tip = base + axis * floret_unit
            awn = None
            if awn_unit > 0:
                a = 0.4 * axis + np.array([1.0, 0.0, 0.0])
                awn = tip + a / np.linalg.norm(a) * awn_unit
            out.append({"spikelet": i, "floret": k, "base": base, "tip": tip, "awn_tip": awn})
    return out


def make_spike(length: float, spikelets: int, florets: int, awn_length: float,
               floret_length: float = FLORET_LENGTH, awn_radius: float = AWN_RADIUS):
    """A fruit prototype function for spikes `length` m long (awns not included), with absolute floret and awn sizes."""
    from pyhelios.types import RGBcolor, vec3

    green, awn_colour = RGBcolor(*GREEN), RGBcolor(*AWN_COLOUR)
    floret_u, awn_u, awn_r = floret_length / length, awn_length / length, awn_radius / length

    def spike(ctx, subdivisions: int, build_parameters: dict) -> list[int]:
        uu = []
        rachis = ctx.addTube([vec3(0, 0, 0), vec3(1, 0, 0)], 0.012, ndivs=5, colors=green)
        ctx.setPrimitiveDataString(rachis, "spike_part", "rachis")
        uu += rachis
        for j, f in enumerate(spike_layout(spikelets, florets, floret_u, awn_u)):
            b, tip = f["base"], f["tip"]
            mid1, mid2 = b + (tip - b) * 0.35, b + (tip - b) * 0.75
            fl = ctx.addTube([vec3(*b), vec3(*mid1), vec3(*mid2), vec3(*tip)],
                             [0.06 * floret_u, 0.2 * floret_u, 0.16 * floret_u, 0.02 * floret_u], ndivs=6, colors=green)
            ctx.setPrimitiveDataString(fl, "spike_part", "floret")
            ctx.setPrimitiveDataInt(fl, "spikelet", f["spikelet"])
            ctx.setPrimitiveDataInt(fl, "part_id", j)
            uu += fl
            if f["awn_tip"] is not None:
                aw = ctx.addTube([vec3(*tip), vec3(*f["awn_tip"])], [awn_r, awn_r * 0.3], ndivs=3, colors=awn_colour)
                ctx.setPrimitiveDataString(aw, "spike_part", "awn")
                ctx.setPrimitiveDataInt(aw, "part_id", j)
                uu += aw
        return uu

    return spike


def parts(ctx, uuids: list[int], name: str) -> list[int]:
    """The primitives of one spike part (rachis, floret, awn) among `uuids`."""
    return [u for u in uuids if ctx.doesPrimitiveDataExist(u, "spike_part") and ctx.getPrimitiveData(u, "spike_part", str) == name]
