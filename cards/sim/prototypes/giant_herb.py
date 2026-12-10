"""Giant-herb (banana-type) plant geometry in plain numpy (Claude, by hand, 2026-12-08), for crops Helios has no
model for. A plant is a pseudostem (a tapered tube), a crown of spirally arranged leaves (petiole + a blade in two
halves along a curved midrib), and one hanging bunch (peduncle, rachis, hands of curved fingers, male bud).

Everything here returns meshes as numpy arrays, so it is testable without Helios; add_parts() puts them in a Helios
Context with each primitive tagged:
    part     "pseudostem" | "petiole" | "blade" | "peduncle" | "rachis" | "finger" | "bud"
    leaf     leaf index (0 = youngest), on petiole and blade
    half     0 | 1 (left, right blade half)
    hand     hand index (0 = top), on fingers
    finger   finger index in the bunch
The foundation (cards/<set>/sim/<species>/foundation.py) chooses the sizes from the card; the shape constants below
are model choices, not card values.
"""

from __future__ import annotations

import numpy as np

COLOURS = {"pseudostem": (0.45, 0.55, 0.25), "petiole": (0.40, 0.55, 0.20), "blade": (0.22, 0.45, 0.12),
           "peduncle": (0.38, 0.45, 0.20), "rachis": (0.38, 0.45, 0.20), "finger": (0.48, 0.62, 0.15),
           "bud": (0.42, 0.10, 0.22)}
BLADE_TILT = np.radians(12)   # each blade half droops this much below the midrib plane (a shallow V)
FINGER_BEND = np.radians(55)  # fingers leave the rachis outwards and curve up through this angle
FINGER_DIAMETER = 0.17        # finger diameter / finger length (Cavendish-like)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tube(points, radii, ndivs: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """A tube through `points` (N, 3) with `radii` (N): rings perpendicular to the local tangent, open ends.
    Ring frames are carried along the curve (parallel transport), so the tube does not twist."""
    p, r = np.asarray(points, float), np.asarray(radii, float)
    t = unit(np.gradient(p, axis=0))
    ref = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(t[0], ref))
    a = 2 * np.pi * np.arange(ndivs) / ndivs
    verts = []
    for i in range(len(p)):
        u = unit(u - np.dot(u, t[i]) * t[i])
        v = np.cross(t[i], u)
        verts.append(p[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))
    verts = np.concatenate(verts)
    faces = []
    for i in range(len(p) - 1):
        for k in range(ndivs):
            a0, a1 = i * ndivs + k, i * ndivs + (k + 1) % ndivs
            b0, b1 = a0 + ndivs, a1 + ndivs
            faces += [(a0, a1, b1), (a0, b1, b0)]
    return verts, np.array(faces, int)


def pseudostem(height: float, diameter_at_1m: float) -> dict:
    """A tapered tube from the ground to `height` (where the youngest leaves meet). Its diameter is
    `diameter_at_1m` at 1 m (where girth is measured in the field), 12% more at the ground and 75% at the top."""
    r1 = diameter_at_1m / 2
    z = np.unique(np.concatenate([np.linspace(0, height, 14), [min(1.0, height)]]))
    top = height
    r = np.where(z <= 1.0, r1 * (1.12 - 0.12 * z), r1 * (1 - 0.25 * (z - 1.0) / max(top - 1.0, 1e-9)))
    v, f = tube(np.column_stack([np.zeros_like(z), np.zeros_like(z), z]), r, ndivs=16)
    return {"part": "pseudostem", "verts": v, "faces": f, "top_radius": float(r[-1])}


def blade_half_width(s: np.ndarray) -> np.ndarray:
    """Half-width profile along the blade (s = 0 base .. 1 tip), as a share of the maximum: oblong, with a rounded
    base and a blunt tip, as banana blades are."""
    return np.sqrt(np.clip(1 - np.abs(2 * s - 1) ** 6, 0, 1))


def leaf(base, azimuth: float, elevation: float, droop: float, length: float, width: float,
         petiole_length: float, segments: int = 24) -> list[dict]:
    """A petiole leaving `base` at `elevation` (radians above horizontal) towards `azimuth`, then a blade whose midrib
    bends down through `droop` radians over its `length`. The blade's flat width (edge to edge, straight across the V)
    is `width` at its widest."""
    base = np.asarray(base, float)
    h = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    lat = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    d0 = np.cos(elevation) * h + np.sin(elevation) * np.array([0, 0, 1.0])
    pet_pts = base + np.linspace(0, petiole_length, 6)[:, None] * d0
    pet_r = np.linspace(0.035, 0.022, 6)
    pv, pf = tube(pet_pts, pet_r, ndivs=8)
    s = np.linspace(0, 1, segments + 1)
    ang = elevation - droop * s
    step = length / segments
    dirs = np.cos(ang)[:, None] * h + np.sin(ang)[:, None] * np.array([0, 0, 1.0])
    mid = pet_pts[-1] + np.concatenate([[np.zeros(3)], np.cumsum(step * 0.5 * (dirs[1:] + dirs[:-1]), axis=0)])
    up = np.cross(lat, dirs)                       # blade normal, in the midrib's vertical plane
    w = width / 2 * blade_half_width(s) / np.cos(BLADE_TILT)
    halves = []
    for side, sign in ((0, -1.0), (1, 1.0)):
        edge = mid + (w[:, None] * (sign * np.cos(BLADE_TILT) * lat - np.sin(BLADE_TILT) * up))
        verts = np.concatenate([mid, edge])
        n = len(s)
        faces = np.array([f for i in range(segments) for f in ((i, i + 1, n + i + 1), (i, n + i + 1, n + i))], int)
        halves.append({"part": "blade", "half": side, "verts": verts, "faces": faces})
    return [{"part": "petiole", "verts": pv, "faces": pf}] + halves


def finger_centreline(n: int = 9) -> np.ndarray:
    """A unit finger (chord 1) leaving the rachis along +x and curving up through FINGER_BEND, in the x-z plane."""
    rc = 1 / (2 * np.sin(FINGER_BEND / 2))
    a = np.linspace(0, FINGER_BEND, n)
    pts = np.column_stack([rc * np.sin(a), np.zeros(n), rc * (1 - np.cos(a))])
    return pts


def finger_profile(n: int = 9) -> np.ndarray:
    """Radii along a unit finger: a thin stalk end, full in the middle, a blunt tip."""
    s = np.linspace(0, 1, n)
    return FINGER_DIAMETER / 2 * np.clip(np.sin(np.pi * (0.12 + 0.8 * s)) ** 0.5, 0.3, 1)


def unit_finger_extent() -> float:
    """Length along its long axis (principal extent of the mesh) of the unit finger, so fingers can be scaled to an
    exact fruit length."""
    v, _ = tube(finger_centreline(), finger_profile(), ndivs=8)
    c = v - v.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    x = c @ axis
    return float(x.max() - x.min())


def finger(attach, outward: float, length: float, tilt: float = 0.0) -> dict:
    """A finger of fruit `length` (along its long axis) attached at `attach`, leaving towards azimuth `outward`."""
    k = length / unit_finger_extent()
    v, f = tube(finger_centreline(), finger_profile(), ndivs=8)
    v = v * k
    c, s_ = np.cos(outward), np.sin(outward)
    rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    ct, st = np.cos(tilt), np.sin(tilt)
    tilt_m = np.array([[ct, 0, -st], [0, 1, 0], [st, 0, ct]])
    return {"part": "finger", "verts": (v @ tilt_m.T) @ rot.T + np.asarray(attach, float), "faces": f}


def hand_sizes(fruits: int, hands: int) -> list[int]:
    """Fingers on each hand, top hand first: the top hands larger (weights 1.15 down to 0.85), summing to `fruits`."""
    w = np.linspace(1.15, 0.85, hands) if hands > 1 else np.ones(1)
    x = fruits * w / w.sum()
    n = np.floor(x).astype(int)
    for j in np.argsort(-(x - n))[: fruits - n.sum()]:
        n[j] += 1
    return [int(v) for v in n]


def bunch(top, hands: int, fruits: int, fruit_length: float, spacing: float, azimuth0: float = 0.0) -> list[dict]:
    """Hands down a vertical rachis from `top`: hand j at `spacing` below hand j-1, turned 100 degrees round the
    rachis from it, its fingers in two rows over a 160-degree arc, pointing out and curving up."""
    top = np.asarray(top, float)
    parts, rr = [], 0.04
    sizes = hand_sizes(fruits, hands)
    fid = 0
    for j, nf in enumerate(sizes):
        z = top[2] - j * spacing
        face = azimuth0 + np.radians(100) * j
        rows = [(nf + 1) // 2, nf // 2]
        for row, m in enumerate(rows):
            for k in range(m):
                a = face + np.radians(160) * ((k + 0.5) / m - 0.5)
                rad = rr + 0.012 * row
                attach = np.array([top[0] + rad * np.cos(a), top[1] + rad * np.sin(a), z - 0.03 * row])
                p = finger(attach, a, fruit_length, tilt=np.radians(10 * row))
                p.update(hand=j, finger=fid)
                parts.append(p)
                fid += 1
    bottom = top[2] - (hands - 1) * spacing
    rv, rf = tube(np.array([top, [top[0], top[1], bottom - 0.35]]), [rr, rr * 0.8], ndivs=10)
    parts.append({"part": "rachis", "verts": rv, "faces": rf})
    bud_top = np.array([top[0], top[1], bottom - 0.35])
    bv, bf = tube(np.array([bud_top, bud_top - [0, 0, 0.12], bud_top - [0, 0, 0.24]]), [0.05, 0.075, 0.01], ndivs=12)
    parts.append({"part": "bud", "verts": bv, "faces": bf})
    return parts


def peduncle(start, end, rise: float = 0.25) -> dict:
    """The bunch stalk: from the top of the pseudostem up and over to `end`, where the rachis hangs down."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    t = np.linspace(0, 1, 10)[:, None]
    ctrl = start + np.array([0, 0, rise]) + 0.4 * np.r_[end[:2] - start[:2], 0]
    pts = (1 - t) ** 2 * start + 2 * (1 - t) * t * ctrl + t ** 2 * end
    v, f = tube(pts, np.linspace(0.05, 0.04, 10), ndivs=10)
    return {"part": "peduncle", "verts": v, "faces": f}


def finger_rise(fruit_length: float) -> tuple[float, float]:
    """How far a finger's mesh reaches above and below its attachment point, for the hand spacing."""
    p = finger([0, 0, 0], 0.0, fruit_length)
    return float(p["verts"][:, 2].max()), float(p["verts"][:, 2].min())


def add_parts(ctx, parts: list[dict]) -> list[int]:
    """Put the meshes in a Helios Context, coloured by part and tagged (see the module docstring)."""
    all_uu = []
    for p in parts:
        colour = np.tile(COLOURS[p["part"]], (len(p["faces"]), 1))
        uu = ctx.addTrianglesFromArrays(p["verts"].astype(float), p["faces"].astype(np.int64), colour)
        ctx.setPrimitiveDataString(uu, "part", p["part"])
        for key in ("leaf", "half", "hand", "finger"):
            if key in p:
                ctx.setPrimitiveDataInt(uu, key, int(p[key]))
        all_uu += list(uu)
    return all_uu
