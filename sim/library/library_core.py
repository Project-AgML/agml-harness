"""Crop library, the parts that need no Helios and no crop: loading a crop's simulation link and foundation code,
sampling trait targets from its card, height calibration, measuring organs from their vertices, coverage of the
card's ranges, and the hashes a library manifest records.

Imported by build.py (Helios environment), check.py and report.py (main environment), and by each crop's
foundation.py; tested in tests/test_sim_library.py. Crop-specific numbers live with the crop:
cards/<set>/sim/<species>/{link.yaml,foundation.py} and cards/<set>/sim/prototypes/.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


# ---- a crop's link and code -------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


VERSION = re.compile(r"^v\d+[a-z]?$")   # library version folders: v1, v2, v1b, ...


def version_key(name: str) -> tuple:
    """Order of version folder names: v1 < v1b < v1c < v2 < v10."""
    m = re.match(r"^v(\d+)([a-z]?)$", name)
    return (int(m.group(1)), m.group(2)) if m else (-1, name)


def read_link(link_dir: Path) -> dict:
    """A crop's simulation link: link.yaml if the folder has one (libraries built before 11 Dec 2026), else the LINK
    dict at the top of its foundation.py. LINK must be a literal (read without importing the code, so no Helios is
    needed): the same keys as link.yaml (card, foundation, helios, build_age_days, prototypes, traits, ...), no
    variants (one library per crop)."""
    link_dir = Path(link_dir).resolve()
    if (link_dir / "link.yaml").exists():
        return yaml.safe_load((link_dir / "link.yaml").read_text())
    f = link_dir / "foundation.py"
    if not f.exists():
        raise FileNotFoundError(f"{link_dir}: no foundation.py (and no link.yaml)")
    for node in ast.parse(f.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LINK" for t in node.targets):
            try:
                link = ast.literal_eval(node.value)
            except ValueError as e:
                raise ValueError(f"{f}: LINK must be a plain literal (strings, numbers, lists, dicts): {e}") from None
            if not isinstance(link, dict):
                raise ValueError(f"{f}: LINK must be a dict")
            if link.get("variants"):
                raise ValueError(f"{f}: LINK has variants; one library per crop (a changed build is a new version)")
            return {"code": "foundation.py", **link, "_from": "LINK"}
    raise ValueError(f"{f}: no LINK = {{...}} at the top level (and no link.yaml)")


MIN_REASON_WORDS = 5   # a reason an organ or form is not drawn: a sentence, not a word


def organs_not_drawn(link: dict) -> tuple[dict, list[str]]:
    """LINK not_built, read: ({card organ: {"drawn_as": <card organ> or None, "why": reason}}, errors).

    Two kinds (24 Dec): an organ drawn as part of another one (internode as part of the stem, blade as the leaf) is
    {"drawn_as": "<card organ>", "why": "..."}; an organ the plants do not have at all is the reason alone, a string.
    Every reason is a sentence of at least MIN_REASON_WORDS words."""
    raw = link.get("not_built") or {}
    if not isinstance(raw, dict):
        return {}, ["LINK not_built: a mapping {card organ: why it is not drawn, or "
                    "{drawn_as: <card organ>, why: ...}}"]
    out, errs = {}, []
    for organ, v in raw.items():
        drawn_as, why = (v.get("drawn_as"), v.get("why")) if isinstance(v, dict) else (None, v)
        if isinstance(v, dict) and not (isinstance(drawn_as, str) and drawn_as.strip()):
            errs.append(f"LINK not_built.{organ}: drawn_as names the card organ it is drawn as part of")
        if not isinstance(why, str) or len(why.split()) < MIN_REASON_WORDS:
            errs.append(f"LINK not_built.{organ}: the reason is a sentence of at least {MIN_REASON_WORDS} words "
                        f"(what the model does in its place, and why it is not built)")
        out[organ] = {"drawn_as": drawn_as.strip() if isinstance(drawn_as, str) else None,
                      "why": why.strip() if isinstance(why, str) else ""}
    return out, errs


def link_dir_of(manifest: dict, root: Path | None = None) -> Path:
    """The link folder a library was built from, from its manifest (link.yaml's folder, else foundation.py's)."""
    inp = manifest["inputs"]
    return (Path(root or ROOT) / (inp["link"] if "link" in inp else inp["foundation"])["path"]).parent


def vocab_hash(vocab_dir: Path) -> str:
    """Content hash of a vocabulary folder; the same as agml_agent.cards.vocab_hash (kept here so the Helios
    environment needs no agml_agent)."""
    h = hashlib.sha256()
    for name in ("organs", "traits", "forms", "stages"):
        h.update(name.encode() + b"\0" + (Path(vocab_dir) / f"{name}.yaml").read_bytes() + b"\0")
    return h.hexdigest()[:16]


def provenance(card_path: Path) -> dict:
    """The frozen layers a library's card was written against (slide 24): inside a run, the run's vocabulary snapshot
    and KB build as run.yaml records them; otherwise cards/vocab and kb/manifest.json as they are now."""
    card_path = Path(card_path).resolve()
    for d in card_path.parents:
        if (d / "run.yaml").exists() and d.parent.name == "runs":
            run = yaml.safe_load((d / "run.yaml").read_text()) or {}
            vocab = run.get("vocab") or ({"hash": vocab_hash(d / "memory/vocab")} if (d / "memory/vocab/organs.yaml").exists() else None)
            return {"run": d.relative_to(ROOT).as_posix(), "vocab": vocab, "kb": run.get("kb")}
    kb = ROOT / "kb/manifest.json"
    return {"run": None,
            "vocab": {"from": "cards/vocab", "hash": vocab_hash(ROOT / "cards/vocab")} if (ROOT / "cards/vocab/organs.yaml").exists() else None,
            "kb": {"built": json.loads(kb.read_text()).get("built"), "manifest_sha256": sha256(kb)[:16]} if kb.exists() else None}


def link_files(link_dir: Path) -> dict:
    """The files a library is built from, for a link directory cards/<set>/sim/<species>/: the link (link.yaml, or
    none when LINK is in foundation.py), the card it names, the foundation code, the prototypes it uses, and this
    module. Paths relative to the repo root."""
    link_dir = Path(link_dir).resolve()
    link = read_link(link_dir)
    files = {"card": ROOT / link["card"], "foundation": link_dir / link["code"]}
    if (link_dir / "link.yaml").exists():
        files = {"link": link_dir / "link.yaml", **files}
    for name in link.get("prototypes") or []:
        files[f"prototype:{name}"] = link_dir.parent / "prototypes" / f"{name}.py"
    files["library_core"] = Path(__file__).resolve()
    return {k: p.relative_to(ROOT).as_posix() for k, p in files.items()}


def load_foundation(link_dir: Path):
    """Import a crop's foundation.py (its prototypes and this module importable by name)."""
    link_dir = Path(link_dir).resolve()
    for d in (Path(__file__).resolve().parent, link_dir.parent / "prototypes"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    link = read_link(link_dir)
    name = f"foundation_{link_dir.name}"
    spec = importlib.util.spec_from_file_location(name, link_dir / link["code"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# ---- sampling ---------------------------------------------------------------------------------------------------


def trait_rows(card: dict, trait: str) -> list[dict]:
    return [t for t in card.get("traits") or [] if t.get("trait") == trait]


def pick_row(card: dict, trait: str, group: str | None = None, context: str | None = None) -> dict:
    """The card row a trait is sampled from: the row of the plant's group if there is one, else a row whose context
    contains `context` if given, else the ungrouped row, else the first row."""
    rows = trait_rows(card, trait)
    if not rows:
        raise KeyError(f"card has no {trait}")
    for ok in (lambda r: group and r.get("group") == group,
               lambda r: context and context in str(r.get("context", "")),
               lambda r: not r.get("group")):
        hit = [r for r in rows if ok(r)]
        if hit:
            return hit[0]
    return rows[0]


def card_targets(card: dict, n: int, seed: int, sampled: dict, groups: list[str]) -> list[dict]:
    """n plants: a group each (alternating), then every sampled trait from its card row by Latin hypercube,
    triangular on the row's typical value when it has one. `sampled`: trait -> "group", a context phrase, or None.
    Pure and seeded, so a library's targets can be regenerated from its manifest and checked."""
    rng = np.random.default_rng(seed)
    u = lhs(n, len(sampled), rng)
    corr = correlations(card, list(sampled))
    if corr is not None and n > len(sampled) + 1:   # only cards with correlations draw more, so other cards sample
        # exactly as before; a correlation needs more plants than traits
        u = correlate(u, corr, rng)
    plants = []
    for i in range(n):
        group = groups[i % len(groups)]
        t, rows = {}, {}
        for j, (trait, how) in enumerate(sampled.items()):
            row = pick_row(card, trait, group=group if how == "group" else None,
                           context=how if how not in (None, "group") else None)
            t[trait] = from_unit(u[i, j], row["min"], row["max"], row.get("typical"))
            rows[trait] = {k: row.get(k) for k in ("group", "context", "min", "typical", "max")}
        limit(card, t, rows, group)
        plants.append({"group": group, "targets": t, "card_rows": rows})
    return plants


def correlations(card: dict, traits: list[str]) -> np.ndarray | None:
    """The card's correlation matrix among `traits` (its `relations` of kind correlation; unlisted pairs 0), or None
    if it lists none among them. A matrix that is not positive definite (pairs from different studies) is moved to
    the nearest one that is."""
    c, found = np.eye(len(traits)), False
    for r in card.get("relations") or []:
        if r.get("kind") == "correlation" and all(t in traits for t in r["traits"]):
            i, j = (traits.index(t) for t in r["traits"])
            c[i, j] = c[j, i] = r["r"]
            found = True
    if not found:
        return None
    w, v = np.linalg.eigh(c)
    if w.min() <= 1e-6:
        c = v @ np.diag(np.maximum(w, 1e-6)) @ v.T
        d = np.sqrt(np.diag(c))
        c = c / d[:, None] / d[None, :]
    return c


def correlate(u: np.ndarray, corr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reorder each column of a Latin hypercube so its rank correlation approaches `corr` (Iman and Conover 1982).
    Every column keeps its values, so each trait still has one value per stratum."""
    from statistics import NormalDist

    n, k = u.shape
    scores = np.array([NormalDist().inv_cdf((i + 1) / (n + 1)) for i in range(n)])
    s = np.column_stack([scores[rng.permutation(n)] for _ in range(k)])
    t = s @ np.linalg.inv(np.linalg.cholesky(np.corrcoef(s, rowvar=False))).T @ np.linalg.cholesky(corr).T
    out = np.empty_like(u)
    for j in range(k):
        out[:, j] = np.sort(u[:, j])[np.argsort(np.argsort(t[:, j]))]
    return out


def limit(card: dict, t: dict, rows: dict, group: str | None = None) -> None:
    """Apply the card's ratio relations to one plant's targets, in place. When of[0] / of[1] falls outside the ratio
    trait's card row (e.g. a 1.08 m plant with 7 nodes needs 15 cm internodes), move whichever of the two needs the
    smaller change (as a share of its card range) to the nearest allowed value, staying in its own row; if neither
    alone can, move both. The change is recorded in rows[trait]["limited"]."""
    for r in card.get("relations") or []:
        if r.get("kind") != "ratio" or r["trait"] in t or not all(x in t for x in r["of"]):
            continue
        a, b = r["of"]
        ratio = pick_row(card, r["trait"], group=group)
        lo, hi = ratio["min"], ratio["max"]
        # a count denominator is built as a whole number: limit with that number
        count = pick_row(card, b, group=group).get("unit") == "count"
        whole = (lambda x: float(np.ceil(x))) if count else float
        down = (lambda x: float(np.floor(x))) if count else float
        nb0 = max(int(round(t[b])), 1) if count else t[b]
        if lo <= t[a] / nb0 <= hi:
            continue
        ra, rb = rows[a], rows[b]
        clip = lambda x, row: min(max(x, row["min"]), row["max"])
        na = min(max(t[a], nb0 * lo), nb0 * hi)
        nb = whole(t[a] / hi) if t[a] / nb0 > hi else down(t[a] / lo)
        options = [(abs(na - t[a]) / (ra["max"] - ra["min"]), {a: na})] if ra["min"] <= na <= ra["max"] else []
        options += [(abs(nb - t[b]) / (rb["max"] - rb["min"]), {b: nb})] if rb["min"] <= nb <= rb["max"] else []
        if options:
            new = min(options, key=lambda o: o[0])[1]
        else:
            na = clip(na, ra)
            new = {a: na, b: clip(whole(na / hi) if na / nb0 > hi else down(na / lo), rb)}
        for x, v in new.items():
            rows[x]["limited"] = {"by": r["trait"], "was": t[x]}
            t[x] = float(v)


def lhs(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Latin hypercube: n points in [0, 1)^k, one per stratum in each dimension."""
    u = (np.arange(n)[:, None] + rng.random((n, k))) / n
    for j in range(k):
        u[:, j] = u[rng.permutation(n), j]
    return u


def from_unit(u: float, lo: float, hi: float, mode: float | None = None) -> float:
    """A value in [lo, hi] from u in [0, 1): triangular with its peak at `mode` (the card's typical) if given,
    else uniform."""
    if hi <= lo:
        return float(lo)
    if mode is None or not lo <= mode <= hi:
        return float(lo + u * (hi - lo))
    c = (mode - lo) / (hi - lo)
    if u < c:
        return float(lo + np.sqrt(u * (hi - lo) * (mode - lo)))
    return float(hi - np.sqrt((1 - u) * (hi - lo) * (hi - mode)))


# ---- height calibration ----------------------------------------------------------------------------------------


def solve_linear(l0: float, h0: float, l1: float, h1: float, target: float, lo: float = 0.02, hi: float = 0.6) -> float:
    """The knob value (e.g. wheat internode_length_max) for a target height, from two trial builds (height is linear
    in the knob), clipped to [lo, hi]."""
    if l1 == l0 or h1 == h0:
        return float(np.clip(l0, lo, hi))
    return float(np.clip(l0 + (target - h0) * (l1 - l0) / (h1 - h0), lo, hi))


# ---- measuring organs from vertices -----------------------------------------------------------------------------


def principal_extent(v: np.ndarray) -> float:
    """Length of a point set along its first principal axis (an ear, a peduncle)."""
    v = np.asarray(v, float).reshape(-1, 3)
    if len(v) < 2:
        return 0.0
    c = v - v.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    p = c @ axis
    return float(p.max() - p.min())


def blade_length_width(v: np.ndarray, base: np.ndarray, bins: int = 25) -> tuple[float, float]:
    """Midrib length and greatest width of a blade from its vertices: slice the blade by distance from its base,
    join the slice centres from the base to the tip, and take the widest slice across the local midrib."""
    v = np.asarray(v, float).reshape(-1, 3)
    base = np.asarray(base, float).reshape(3)
    d = np.linalg.norm(v - base, axis=1)
    edges = np.linspace(0, d.max() + 1e-9, bins + 1)
    idx = np.clip(np.digitize(d, edges) - 1, 0, bins - 1)
    groups = [v[idx == i] for i in range(bins) if np.any(idx == i)]
    centres = np.array([g.mean(0) for g in groups])
    path = np.vstack([base, centres])

    def direction(i: int) -> np.ndarray:  # local midrib direction at slice i, from the slice centres around it
        a, b = path[max(i, 0)], path[min(i + 2, len(path) - 1)]
        t = b - a
        n = np.linalg.norm(t)
        return t / n if n else t

    t_end = direction(len(groups) - 1)
    beyond = max(0.0, float(((groups[-1] - centres[-1]) @ t_end).max()))  # last centre to the tip, along the midrib
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) + beyond
    width = 0.0
    for i, g in enumerate(groups):
        t = direction(i)
        if len(g) < 2 or not t.any():
            continue
        q = g - g.mean(0)
        q = q - np.outer(q @ t, t)            # across the midrib only
        width = max(width, principal_extent(q))
    return length, width


def base_to_tip(v: np.ndarray, base: np.ndarray) -> float:
    """Straight distance from a blade's base to its farthest point (a leaflet laid against a ruler without
    flattening; reads a little short on curved blades)."""
    v = np.asarray(v, float).reshape(-1, 3)
    return float(np.linalg.norm(v - np.asarray(base, float).reshape(3), axis=1).max()) if len(v) else 0.0


# ---- coverage ---------------------------------------------------------------------------------------------------


def coverage(lo: float, hi: float, values: list[float]) -> dict:
    """How the measured values sit against a card range: the part of the range they span, and the share inside."""
    x = np.asarray([v for v in values if v is not None], float)
    if len(x) == 0 or hi <= lo:
        return {"n": int(len(x)), "spanned": 0.0, "inside": 0.0, "min": None, "max": None}
    span = max(0.0, min(hi, x.max()) - max(lo, x.min())) / (hi - lo)
    return {"n": int(len(x)), "spanned": round(float(span), 3), "inside": round(float(np.mean((x >= lo) & (x <= hi))), 3),
            "min": float(x.min()), "max": float(x.max())}


# ---- structure: where each organ sits on the built plant (step 2b) -----------------------------------------------
# Recorded for libraries built from a LINK foundation, from Helios's own organ objects or from tagged Python parts, and
# checked against the card's architecture rows by check.py (as PlantWeaver checks its growth trace).

BELOW_GROUND = {"root", "corm", "rhizome", "tuber", "bulb", "stolon"}
MAX_POINTS = 4000   # per organ instance, taken evenly, so a dense mesh costs no more than a coarse one


def _thin(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float).reshape(-1, 3)
    return v[:: max(1, len(v) // MAX_POINTS)]


def axis_from_points(v: np.ndarray, bins: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Centreline and radius of an upright organ given only its surface (a Python stem): per height slice, the mean of
    its points and their median horizontal distance from it."""
    v = np.asarray(v, float).reshape(-1, 3)
    edges = np.linspace(v[:, 2].min(), v[:, 2].max() + 1e-9, bins + 1)
    idx = np.clip(np.digitize(v[:, 2], edges) - 1, 0, bins - 1)
    c, r = [], []
    for i in range(bins):
        s = v[idx == i]
        if len(s):
            m = s.mean(0)
            c.append(m); r.append(float(np.median(np.linalg.norm(s[:, :2] - m[:2], axis=1))))
    return np.array(c), np.array(r)


def _axis_at(z: np.ndarray, centre: np.ndarray, radius: np.ndarray):
    """The axis centreline (x, y) and radius at heights z, and whether z is within the axis's height."""
    o = np.argsort(centre[:, 2])
    cz = centre[o, 2]
    x, y = np.interp(z, cz, centre[o, 0]), np.interp(z, cz, centre[o, 1])
    return x, y, np.interp(z, cz, radius[o]), (z >= cz[0]) & (z <= cz[-1])


def organ_stats(instances: list, centre: np.ndarray, radius: np.ndarray, is_axis: bool = False) -> dict:
    """Where the instances of one organ sit relative to the plant's main axis. Per instance: its base (the point
    nearest the axis; for the axis itself its lowest point), its tip (the point farthest from the base), the angle of
    base->tip above horizontal, how much it arches (highest point above both ends, per length), and how far its
    centre is outside the axis surface. Medians over instances, plus the share of points inside the axis."""
    ang, arch, length, beside, bases, tips, n_in, n_all = [], [], [], [], [], [], 0, 0
    top, bottom, top_xyz = -np.inf, np.inf, None
    for v in instances:
        v = _thin(v)
        if not len(v):
            continue
        x, y, r, within = _axis_at(v[:, 2], centre, radius)
        d = np.hypot(v[:, 0] - x, v[:, 1] - y)
        if is_axis:
            base = v[np.argmin(v[:, 2])]
        else:
            n_in += int(np.sum(within & (d < 0.9 * r))); n_all += len(v)
            zc = np.clip(v[:, 2], centre[:, 2].min(), centre[:, 2].max())
            base = v[np.argmin(np.hypot(d, v[:, 2] - zc))]
        tip = v[np.argmax(np.linalg.norm(v - base, axis=1))]
        L = float(np.linalg.norm(tip - base))
        length.append(L)
        ang.append(float(np.degrees(np.arcsin(np.clip((tip[2] - base[2]) / L, -1, 1)))) if L > 0 else 0.0)
        arch.append(float((v[:, 2].max() - max(base[2], tip[2])) / L) if L > 0 else 0.0)
        m = v.mean(0)
        cx, cy, cr, _ = _axis_at(np.array([m[2]]), centre, radius)
        beside.append(float(np.hypot(m[0] - cx[0], m[1] - cy[0]) - cr[0]))
        bases.append([round(float(b), 4) for b in base])
        tips.append([round(float(t), 4) for t in tip])
        if v[:, 2].max() > top:
            top, top_xyz = float(v[:, 2].max()), [round(float(b), 4) for b in v[np.argmax(v[:, 2])]]
        bottom = min(bottom, float(v[:, 2].min()))
    if not length:
        return {"count": 0}
    med = lambda a: round(float(np.median(a)), 4)
    return {"count": len(length), "top_z": round(top, 4), "bottom_z": round(bottom, 4), "top_xyz": top_xyz,
            "base_z_med": med([b[2] for b in bases]), "length_med": med(length), "angle_med": med(ang),
            "arch_med": med(arch), "beside_med": med(beside),
            "inside_share": round(n_in / n_all, 4) if n_all else 0.0, "bases": bases[:20], "tips": tips[:20]}


def structure_record(organs: dict, axis: str, centre: np.ndarray | None = None, radius: np.ndarray | None = None) -> dict:
    """Organ positions of one plant: {organ: [point arrays, one per instance]} named as the card names organs, with
    `axis` the organ that is the main stem (its centreline and radius given, as Helios has them, or estimated from
    its surface)."""
    if axis not in organs or not len(organs[axis]):
        return {"axis": axis, "error": f"no {axis} recorded, so positions cannot be checked", "organs": {}}
    if centre is None:
        centre, radius = axis_from_points(np.vstack([np.asarray(v, float).reshape(-1, 3) for v in organs[axis]]))
    centre, radius = np.asarray(centre, float).reshape(-1, 3), np.asarray(radius, float).reshape(-1)
    return {"axis": axis, "organs": {name: organ_stats(inst, centre, radius, is_axis=(name == axis))
                                     for name, inst in sorted(organs.items())}}
