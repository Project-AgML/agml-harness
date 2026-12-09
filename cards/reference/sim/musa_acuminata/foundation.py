"""Banana (dessert, Musa acuminata) as plain geometry in a Helios Context: the reference foundation code (Claude, by
hand, 2026-12-08), read with link.yaml next to it. Helios has no banana model, so there is no plant architecture
here: the plant is built at bunch maturity from the card's traits with ../prototypes/giant_herb.py, and measured on
the built mesh like the other crops.

Contract with the builder (sim/library/build.py), as wheat's and soybean's: settings(), height_target(), prepare(),
build() -> (ctx, plant, None), height(), measure(). The height knob is the pseudostem height itself, so the
two-trial solve lands on it exactly.
"""

from __future__ import annotations

import numpy as np

import giant_herb as gh
import library_core as core

MODEL = "python:giant_herb"
VARIANTS = ("v1",)
GROUPS = ["dessert"]        # the card's only group row is fruit length (Cavendish), taken for every plant
SAMPLED = {"plant_height": None, "pseudostem_diameter": None, "leaf_lamina_length": None, "leaf_lamina_width": None,
           "inflorescence_length": None, "hands_per_inflorescence": None, "fruits_per_inflorescence": None,
           "fruit_length": None, "adult_leaf_number": None}
HEIGHT_KNOB = {"parameter": "pseudostem_height", "trials": (2.0, 4.0), "range": (1.0, 9.0)}
RENDER_HEIGHT = 7.0             # m framed by the plant renders (2.6 m Cavendish pseudostem; the 2.3 m leaves spread wide; card v2)
CLOSE_UP_DISTANCE = 2.2         # m from the bunch for the close-up

# model choices, not card values (the card has no source for them; see link.yaml)
LEAVES = 10                     # functional leaves when a target has none (card v1 had no adult leaf count)
PETIOLE_LENGTH = 0.45           # m
DIVERGENCE = np.radians(150)    # azimuth between successive leaves
ELEVATION = (np.radians(75), np.radians(-5))   # petiole angle of the youngest and the oldest leaf
DROOP = (np.radians(25), np.radians(80))       # midrib bend over the blade, youngest and oldest leaf
MIN_HAND_SPACING = 0.05         # m between hands along the rachis


def settings(t: dict, variant: str) -> dict:
    hands = max(1, int(round(t["hands_per_inflorescence"])))
    return {"pseudostem_diameter": t["pseudostem_diameter"], "leaf_length": t["leaf_lamina_length"],
            "leaf_width": t["leaf_lamina_width"], "bunch_length": t["inflorescence_length"], "hands": hands,
            "fruits": max(hands, int(round(t["fruits_per_inflorescence"]))), "fruit_length": t["fruit_length"],
            "leaves": max(2, int(round(t.get("adult_leaf_number", LEAVES))))}


def height_target(t: dict, variant: str) -> float:
    return t["plant_height"]


def prepare(s: dict, age: float, seed: int, variant: str) -> dict:
    """Hand spacing for the bunch length: the bunch is measured from the top of the top hand's fingers to the
    bottom of the bottom hand's, so the fingers' own reach is taken off before spacing the hands."""
    up, down = gh.finger_rise(s["fruit_length"])
    span = s["bunch_length"] - (up - down)
    s["hand_spacing"] = max(MIN_HAND_SPACING, span / (s["hands"] - 1)) if s["hands"] > 1 else 0.0
    if s["hands"] > 1 and s["hand_spacing"] > MIN_HAND_SPACING:
        # one correction on the bunch as built (rows and tilts reach a little further): length is linear in spacing
        z = np.concatenate([p["verts"][:, 2] for p in gh.bunch([0, 0, 0], s["hands"], s["fruits"], s["fruit_length"],
                                                                s["hand_spacing"]) if p["part"] == "finger"])
        s["hand_spacing"] = max(MIN_HAND_SPACING,
                                s["hand_spacing"] + (s["bunch_length"] - (z.max() - z.min())) / (s["hands"] - 1))
    return s


def plant_parts(s: dict, stem_height: float, seed: int) -> list[dict]:
    """All meshes of one plant, in numpy (also used by the tests)."""
    rng = np.random.default_rng(seed)
    stem = gh.pseudostem(stem_height, s["pseudostem_diameter"])
    parts = [stem]
    r0 = stem["top_radius"]
    turn = rng.uniform(0, 2 * np.pi)
    n = s.get("leaves", LEAVES)
    for k in range(n):
        f = k / (n - 1)
        az = turn + k * DIVERGENCE + rng.normal(0, np.radians(8))
        base = np.array([r0 * np.cos(az), r0 * np.sin(az), stem_height - 0.04 * k])
        el = ELEVATION[0] + f * (ELEVATION[1] - ELEVATION[0]) + rng.normal(0, np.radians(4))
        dr = DROOP[0] + f * (DROOP[1] - DROOP[0])
        for p in gh.leaf(base, az, el, dr, s["leaf_length"], s["leaf_width"], PETIOLE_LENGTH):
            p["leaf"] = k
            parts.append(p)
    # the bunch hangs on the side away from the youngest leaf, clear of the pseudostem
    side = turn + np.pi
    out = r0 + 0.12 + s["fruit_length"]
    top = np.array([out * np.cos(side), out * np.sin(side), stem_height - 0.3])
    parts.append(gh.peduncle([0, 0, stem_height], top))
    parts += gh.bunch(top, s["hands"], s["fruits"], s["fruit_length"], s["hand_spacing"], azimuth0=side)
    return parts


class Plant:
    def __init__(self, parts):
        self.parts = parts


def build(s: dict | None, knob: float, age: float, seed: int, variant: str = "v1"):
    from pyhelios import Context
    ctx = Context()
    parts = plant_parts(s, knob, seed)
    gh.add_parts(ctx, parts)
    return ctx, Plant(parts), None


# ---- measurement on the built mesh ------------------------------------------------------------------------------


def _by(ctx, **tags) -> dict:
    """Vertices of the primitives grouped by their tags: {(tag values): (N, 3) array}."""
    groups: dict = {}
    for u in ctx.getAllUUIDs():
        if ctx.getPrimitiveData(u, "part", str) != tags["part"]:
            continue
        key = tuple(ctx.getPrimitiveData(u, k, int) for k in tags.get("keys", ()))
        groups.setdefault(key, []).append(u)
    out = {}
    for key, uu in groups.items():
        flat, _ = ctx.getPrimitiveVertices(uu)
        out[key] = np.asarray(flat, float).reshape(-1, 3)
    return out


def height(ctx, plant, _=None) -> float:
    """Base of the pseudostem to where the two youngest leaves meet (the card's convention): the top of the
    pseudostem, where the leaves leave it."""
    return float(next(iter(_by(ctx, part="pseudostem").values()))[:, 2].max())


def _blade_rows(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From one blade's two halves (vertices as stored in the Context): the midrib points (the vertices both halves
    share) in order from the base, and each one's left and right edge points (the edge vertex lying across the
    blade from it, i.e. perpendicular to the midrib there)."""
    key = lambda v: tuple(np.round(v, 6))
    lk, rk = {key(v): v for v in left}, {key(v): v for v in right}
    shared = lk.keys() & rk.keys()
    pts = np.array([lk[k] for k in shared])
    order = [int(np.argmin(np.linalg.norm(pts[:, :2], axis=1)))]        # nearest the plant's axis
    rest = set(range(len(pts))) - set(order)
    while rest:
        nxt = min(rest, key=lambda i: np.linalg.norm(pts[i] - pts[order[-1]]))
        order.append(nxt)
        rest.remove(nxt)
    mid = pts[order]
    tang = np.gradient(mid, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    le = np.array([lk[k] for k in lk.keys() - shared])
    re = np.array([rk[k] for k in rk.keys() - shared])
    across = lambda e, i: e[np.argmin(np.abs((e - mid[i]) @ tang[i]))]
    el = np.array([across(le, i) for i in range(len(mid))])
    er = np.array([across(re, i) for i in range(len(mid))])
    return mid, el, er


def measure(ctx, plant, _, s: dict, variant: str) -> tuple[dict, dict]:
    """The card's traits on the built plant (keys = card trait ids; see link.yaml for each measure)."""
    stem = next(iter(_by(ctx, part="pseudostem").values()))
    ring = stem[np.abs(stem[:, 2] - 1.0) < 1e-6]
    tr = {"plant_height": height(ctx, plant),
          "pseudostem_diameter": float(2 * np.linalg.norm(ring[:, :2], axis=1).max()) if len(ring) else None}
    # blades: per leaf, the two halves (each built as midrib row then edge row)
    blades = _by(ctx, part="blade", keys=("leaf", "half"))
    leaves = sorted({k[0] for k in blades})
    lengths, widths = [], []
    for k in leaves:
        mid, el, er = _blade_rows(blades[(k, 0)], blades[(k, 1)])
        lengths.append(float(np.linalg.norm(np.diff(mid, axis=0), axis=1).sum()))   # along the midrib
        widths.append(float(np.linalg.norm(el - er, axis=1).max()))                 # straight across, widest
    tr["adult_leaf_number"] = len(leaves)
    tr["leaf_lamina_length"] = float(np.median(lengths))
    tr["leaf_lamina_width"] = float(np.median(widths))
    fingers = _by(ctx, part="finger", keys=("hand", "finger"))
    allf = np.concatenate(list(fingers.values()))
    tr["inflorescence_length"] = float(allf[:, 2].max() - allf[:, 2].min())
    tr["hands_per_inflorescence"] = len({k[0] for k in fingers})
    tr["fruits_per_inflorescence"] = len(fingers)
    tr["fruits_per_hand"] = tr["fruits_per_inflorescence"] / tr["hands_per_inflorescence"]
    tr["fruit_length"] = float(np.median([core.principal_extent(v) for v in fingers.values()]))
    flat, _ = ctx.getPrimitiveVertices(list(ctx.getAllUUIDs()))
    ex = {"top_of_leaves": float(np.asarray(flat).reshape(-1, 3)[:, 2].max()), "leaves": len(leaves),
          "close_up": [float(x) for x in allf.mean(0)]}
    return tr, ex
