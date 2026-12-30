"""The batch loop: grow, measure, compare. A crop library grown in batches, each plant kept only if every
measured trait is inside its real range (Helios environment for grow, review-set and rebuild; the rest needs only
numpy and yaml).

    sim/.venv-helios/bin/python sim/library/batch.py grow LINK_DIR LIBRARY_DIR --type PLANT_TYPE [--n 150]
        [--seed S] [--wide | --aim] [--no-render]
    sim/.venv-helios/bin/python sim/library/batch.py review-set LIBRARY_DIR OUT_DIR [--n 6] [--tests 3] [--seed 1]
    python sim/library/batch.py coverage LIBRARY_DIR

grow: one batch of N plants of one plant type (the card's identity.plant_types; a card without types: any label).
  Targets: every sampled trait (the foundation's SAMPLED) by Latin hypercube, uniform over its real range widened
  by MARGIN on each side, so the outer bounds are reached and the compare step trims what goes past them; with
  --aim (the default once the type has kept plants), each plant aims one trait at a part of its range no kept plant
  reaches yet (the coverage gaps). Each plant is built (build.plant_record, the plant type passed as the variant),
  measured, and compared: kept when every measured trait with a real range is inside it and it has no fault (an
  architecture row of the card broken, an organ below ground or inside the main stem, a main stem that turns
  sharper than TURN_MAX between two segments). Kept plants are rendered from the side, from above and close up;
  the rejected plants farthest out from the side.
LIBRARY_DIR is library/<family>/<genus_species>/ (no version folders). It holds
  batches/bNN.yaml   each batch: plant type, n, seed, design (margin and aimed gaps), input hashes, software, counts
  batches/bNN.jsonl  every plant grown, kept or not: its build record, kept, outside (trait, value, range), faults
  plants.jsonl       the library: the kept plants of every batch grown from the current inputs, numbered i
  coverage.yaml      per plant type and trait: real range, the part the kept plants span, the gaps
  manifest.yaml      kind: batches; the current inputs, the batches in the library and the ones superseded
Batches are append-only. When the inputs change (a fix to the build file or the card), the earlier batches stay on
disk, listed as superseded, and the library restarts from the next batch: every kept plant was grown by the code
recorded with it, so `check.py --rebuild` can rebuild any of them.

finish: if the build file or card changed after the last batch (a session that ended on an edit), grow one batch
  of each plant type from the files as they are now (the launcher does this before each check).

review-set: the plants the reviewer sees. N library plants (more when coverage needs them: every type's organ forms
and its shortest and tallest plant) spread over the plant types, each rebuilt as recorded,
  plus hidden test plants: one from the middle of the library (should pass) and copies of it with one build size
  pushed far out of its real range (should fail). Shuffled under neutral labels; set.json keeps the key.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import library_core as core  # noqa: E402

ROOT = core.ROOT
MARGIN = 0.15        # wide batches sample each trait over its real range widened by this share on each side
BINS = 10            # coverage: a range is cut into this many equal parts; a part no kept plant reaches is a gap
TURN_MAX = 100.0     # degrees: a main stem turning sharper than this between two segments is a fault (a fold)
WORST_RENDERED = 4   # rejected plants rendered per batch (farthest out first)
MIN_FORM_KEPT = 5    # check: fewer kept plants of an organ form within a plant type is an error
MIN_KEPT = 20        # check: fewer kept plants of a plant type that has batches is an error
LOW_COVERAGE = 0.5   # check: a trait whose kept plants span less of its real range is a warning


def _cards():
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from agml_agent import cards
    return cards


def load_card(path: Path) -> dict:
    """The card, plant_type rows read as the library code reads them (cards.normalise)."""
    return _cards().normalise(yaml.safe_load(Path(path).read_text()))


# ---- real ranges -------------------------------------------------------------------------------------------------

def form_rows(card: dict, trait: str, forms: dict | None) -> list[dict]:
    """A trait's card rows for a plant with organ forms {organ: form_id}: rows of another form are left out, and
    when rows of the plant's own form remain, only those (a plant without forms: every row)."""
    rows = core.trait_rows(card, trait)
    if not forms:
        return rows
    mine = set(forms.values())
    rows = [r for r in rows if not r.get("organ_form") or r["organ_form"] in mine]
    return [r for r in rows if r.get("organ_form")] or rows


def type_rows(card: dict, trait: str, ptype: str | None, forms: dict | None = None) -> list[dict]:
    """The card rows that give a trait's real range for a plant type (and its organ forms, see form_rows): the
    type's own rows, else the rows that name no type, else every row of the trait."""
    rows = form_rows(card, trait, forms)
    own = [r for r in rows if ptype is not None and r.get("group") == ptype]
    if own:
        return own
    untyped = [r for r in rows if not r.get("group")]
    return untyped or rows


def real_range(card: dict, trait: str, ptype: str | None, forms: dict | None = None) -> tuple[float, float] | None:
    rows = [r for r in type_rows(card, trait, ptype, forms) if r.get("min") is not None and r.get("max") is not None]
    if not rows:
        return None
    return float(min(r["min"] for r in rows)), float(max(r["max"] for r in rows))


def ranged_traits(card: dict, link: dict, measured: dict) -> list[str]:
    """Measured traits that have a real range on the card; a LINK trait measured_as something else (not the card's
    quantity, e.g. an ear length with awns) is not compared."""
    skip = {t for t, e in (link.get("traits") or {}).items() if isinstance(e, dict) and e.get("measured_as")}
    return sorted(t for t, v in measured.items()
                  if t not in skip and isinstance(v, (int, float)) and not isinstance(v, bool) and core.trait_rows(card, t))


# ---- sampling ----------------------------------------------------------------------------------------------------

def sample_row(card: dict, trait: str, how, ptype: str | None, forms: dict | None = None) -> dict:
    rows = core.trait_rows(card, trait)
    if forms and any(r.get("organ_form") for r in rows):
        return type_rows(card, trait, ptype, forms)[0]
    own = [r for r in rows if ptype is not None and r.get("group") == ptype]
    if own:
        return own[0]
    return core.pick_row(card, trait, group=ptype if how == "group" else None,
                         context=how if how not in (None, "group") else None)


def type_forms(card: dict, ptype: str | None, skip=()) -> dict[str, list[str]]:
    """The forms each organ may take in a plant type, without the forms the build file does not build (LINK forms
    not_built): those are never drawn, so no plant carries a form it does not show."""
    out = {o: [f for f in fs if f not in set(skip or ())] for o, fs in _cards().forms_for_type(card, ptype).items()}
    return {o: fs for o, fs in out.items() if fs}


def draw_forms(card: dict, ptype: str | None, n: int, seed: int, skip=(), shuffled: bool = False) -> list[dict | None]:
    """The organ forms of n plants of one plant type, {slot: form_id} each, one form of every slot (an organ's
    aspect, cards.form_slots; None when the card gives no forms for the type): every combination of the forms that
    occur in the type, in turn from a seeded start, so a batch of at least as many plants as combinations has each
    one. shuffled: the combinations in a seeded order instead of the nested one, where a batch smaller than the
    number of combinations kept the slowest slot's form for every plant (22 Dec: with aspects, 4 slots of 2 forms
    are 16 combinations); batches drawn before it (no design.forms_shuffled) regenerate as they were drawn. Its own
    generator: the targets do not change."""
    per = type_forms(card, ptype, skip)
    if not per:
        return [None] * n
    organs = sorted(per)
    combos = [{}]
    for o in organs:
        combos = [dict(c, **{o: f}) for c in combos for f in per[o]]
    rng = np.random.default_rng([seed, 7])
    start = int(rng.integers(len(combos)))
    if shuffled:
        combos = [combos[k] for k in rng.permutation(len(combos))]
    return [dict(combos[(start + i) % len(combos)]) for i in range(n)]


def sample_targets(card: dict, sampled: dict, ptype: str | None, n: int, seed: int, margin: float = MARGIN,
                   aim: dict | None = None, skip_forms=None, correlated: bool = False,
                   forms_shuffled: bool = False) -> list[dict]:
    """n plants of one plant type. Each sampled trait by Latin hypercube, uniform over its card row widened by
    `margin` of its width on each side (not below 0 when the row is not). `aim` {trait: [[lo, hi], ...]}: plant j
    aims the j-th aimed trait (in turn) at one of its gaps, a point drawn uniformly in a gap chosen in turn, and the
    other traits inside their rows. correlated: the hypercube's columns reordered to the card's correlations
    (core.correlate, as the one-shot library does); batches grown before 22 Dec were drawn without (their record
    has no design.correlated), and regenerate as they were drawn. Pure and seeded: a batch's targets are
    regenerated from its record."""
    rng = np.random.default_rng(seed)
    traits = list(sampled)
    u = core.lhs(n, len(traits), rng)
    corr = core.correlations(card, traits) if correlated else None
    if corr is not None and n > len(traits) + 1:      # a correlation needs more plants than traits
        u = core.correlate(u, corr, rng)
    aimed = [t for t in traits if (aim or {}).get(t)]
    forms_of = draw_forms(card, ptype, n, seed, skip_forms or (), forms_shuffled)
    plants = []
    for i in range(n):
        t, rows, target, forms = {}, {}, None, forms_of[i]
        if aimed:
            target = aimed[i % len(aimed)]
        for j, trait in enumerate(traits):
            row = sample_row(card, trait, sampled[trait], ptype, forms)
            lo, hi = float(row["min"]), float(row["max"])
            if target == trait:
                gaps = aim[trait]
                g = gaps[(i // len(aimed)) % len(gaps)]
                v = g[0] + u[i, j] * (g[1] - g[0])
            else:
                m = 0.0 if aimed else margin
                w = hi - lo
                a, b = lo - m * w, hi + m * w
                if lo >= 0:
                    a = max(a, 0.0 if lo == 0 else lo * 0.5)
                v = a + u[i, j] * (b - a)
            t[trait] = float(v)
            rows[trait] = {k: row.get(k) for k in ("group", "context", "min", "typical", "max")}
            if row.get("organ_form"):
                rows[trait]["organ_form"] = row["organ_form"]
        core.limit(card, t, rows, ptype)
        plants.append({"group": ptype, **({"forms": forms} if forms else {}), "targets": t, "card_rows": rows,
                       "aimed": target})
    return plants


# ---- compare -----------------------------------------------------------------------------------------------------

def turn_angles(centre: np.ndarray) -> np.ndarray:
    """The angle (degrees) between each two successive segments of a polyline."""
    c = np.asarray(centre, float).reshape(-1, 3)
    seg = np.diff(c, axis=0)
    seg = seg[np.linalg.norm(seg, axis=1) > 1e-6]
    if len(seg) < 2:
        return np.zeros(0)
    a, b = seg[:-1], seg[1:]
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def sharpest_turn(built, link: dict) -> float | None:
    """The sharpest turn of the main stem's centreline between two segments (Helios's own centreline, or one
    estimated from the main stem's points)."""
    import build as bld
    helios, tagged, centre, _ = bld.organ_points(built)
    axis = bld.main_axis(link)
    if centre is None or axis in tagged:
        pts = bld.named_organs(helios, tagged, link).get(axis)
        if not pts:
            return None
        centre, _ = core.axis_from_points(np.vstack([np.asarray(v, float).reshape(-1, 3) for v in pts]))
    a = turn_angles(centre)
    return round(float(a.max()), 2) if len(a) else 0.0


def compare(card: dict, rec: dict, link: dict, ptype: str | None, turn: float | None = None) -> dict:
    """Is one plant inside the real ranges? outside: each measured trait outside its range, farthest first (how far
    as a share of the range's width), except traits LINK says the build does not set (status fixed, scene or none:
    the builder's choice, e.g. to keep Helios's own geometry), which go in outside_unset and do not reject; faults: broken architecture rows (of all plants or this type), the general
    rules (below ground, inside the main stem), a sharp turn of the main stem."""
    import check
    outside, not_set = [], []
    status = check.link_status(link, None)
    forms = rec.get("forms")
    for t in ranged_traits(card, link, rec.get("measured") or {}):
        lo, hi = real_range(card, t, ptype, forms)
        v = float(rec["measured"][t])
        if not lo <= v <= hi:
            far = (lo - v if v < lo else v - hi) / max(hi - lo, 1e-12)
            o = {"trait": t, "value": round(v, 6), "range": [lo, hi], "far": round(far, 3)}
            (not_set if (status.get(t) or {}).get("status") in UNSET else outside).append(o)
    outside.sort(key=lambda o: -o["far"])
    faults = []
    st = rec.get("structure")
    if st and st.get("error"):
        faults.append(st["error"])
    elif st:
        for r in card.get("architecture") or []:
            if isinstance(r, dict) and (not r.get("group") or r.get("group") == ptype) and (
                    not r.get("organ_form") or r["organ_form"] in (forms or {}).values()):
                faults += [q for q in check.row_problems(r, st) if not q.startswith("unchecked")]
        faults += check.general_problems(st)
    if turn is not None and turn > TURN_MAX:
        faults.append(f"main stem turns {turn:.0f} deg between two segments (more than {TURN_MAX:.0f}: a fold)")
    out = {"kept": not outside and not faults, "outside": outside, "faults": faults}
    if not_set:      # outside, but a trait the build says it does not set: reported, not a reason to reject
        out["outside_unset"] = sorted(not_set, key=lambda o: -o["far"])
    return out


# ---- growth stages (28 Dec): the same plant at every stage ------------------------------------------------------

def run_stages(card: dict, text: str | None = None) -> dict[int, float]:
    """{bbch: age in days} of the library's stages (LIBRARY_STAGES, or `text`), each at the middle of its days after
    sowing on the card; {} for a library at one age. A stage the card gives no days for is an error."""
    want = _cards().run_stages(text)
    if not want:
        return {}
    ages = _cards().stage_ages(card, want)
    if missing := [b for b in want if b not in ages]:
        sys.exit(f"the library is grown at BBCH {want}, but the card's development.stages gives no days after sowing "
                 f"for {missing}")
    return ages


def card_at(card: dict, stage: int) -> dict:
    """The card as it is at one BBCH stage: each trait's rows at that stage (cards.stage_rows: a stage's own rows; at
    ripening and after, the rows with no stage too). Everything that reads ranges from a card (compare, coverage,
    sampling) reads a stage this way."""
    return _cards().card_at(card, stage)


def mature_card(card: dict, ages: dict) -> dict:
    """The card a staged library's plants are drawn from and their last stage is compared with (the last stage);
    the card as it is for a library at one age."""
    return card_at(card, max(ages)) if ages else card


def absent_organs(card: dict, stage: int, st: dict | None) -> list[str]:
    """Faults for organs a built plant has at a stage where the card says it has none yet (an ear at tillering)."""
    at = _cards().organs_at(card).get(stage)
    if at is None or not st or st.get("error"):
        return []
    have = set(card.get("organs") or {})
    return [f"BBCH {stage}: the plant has a {o}, but the card has none at this stage (development.stages "
            f"organs_present)" for o in sorted(st.get("organs") or {}) if o in have and o not in at]


def design_ages(design: dict | None) -> dict[int, float]:
    """{bbch: age} a batch (its design) or a library (its manifest's stages) was grown at; {} for one age."""
    return {int(b): float(v) for b, v in ((design or {}).get("stages") or {}).items()}


def at_stage(p: dict, stage: int) -> dict:
    """A staged plant's record as it is at one stage (its measured, extra, structure there)."""
    return {**p, **p["stages"][str(stage)]}


def stage_coverage(card: dict, link: dict, plants: list[dict], ages: dict) -> dict:
    """coverage() at each stage, against the card as it is at that stage: {bbch: {plant type: ...}}."""
    return {b: coverage(card_at(card, b), link, [at_stage(p, b) for p in plants if str(b) in (p.get("stages") or {})])
            for b in sorted(ages)}


def compare_stages(card: dict, rec: dict, link: dict, ptype: str | None, turns: dict) -> dict:
    """compare() at every stage of a plant grown through the stages (rec['stages']), each against the card as it is
    at that stage (card_at), with organs absent where the card says so. The plant is kept when every stage is; the
    reasons of each stage are prefixed with it."""
    per, outside, faults, unset = {}, [], [], []
    for b, st in rec["stages"].items():
        c = card_at(card, int(b))
        res = compare(c, {"forms": rec.get("forms"), **st}, link, ptype, turns.get(int(b)))
        res["faults"] = res["faults"] + absent_organs(card, int(b), st.get("structure"))
        res["kept"] = not res["outside"] and not res["faults"]
        per[b] = res
        outside += [{**o, "stage": int(b)} for o in res["outside"]]
        faults += [q if q.startswith("BBCH") else f"BBCH {b}: {q}" for q in res["faults"]]
        unset += [{**o, "stage": int(b)} for o in res.get("outside_unset") or []]
    outside.sort(key=lambda o: -o["far"])
    out = {"kept": not outside and not faults, "outside": outside, "faults": faults,
           "stage_kept": {b: r["kept"] for b, r in per.items()}}
    if unset:
        out["outside_unset"] = sorted(unset, key=lambda o: -o["far"])
    return out


# ---- organ forms: does each form build a different plant? -------------------------------------------------------

def fingerprint(built) -> str:
    """A hash of a built plant's geometry and colours (vertices to 0.01 mm, colours to 1/1000, the texture of every
    25th primitive): two builds with the same fingerprint are the same plant."""
    import hashlib
    ctx = built[0]
    uu = list(ctx.getAllUUIDs())
    h = hashlib.sha256()
    if not uu:
        return h.hexdigest()[:16]
    flat, _ = ctx.getPrimitiveVertices(uu)
    h.update(np.round(np.asarray(flat, float) * 1e5).astype(np.int64).tobytes())
    h.update(np.round(np.asarray(ctx.getPrimitiveColor(uu), float) * 1e3).astype(np.int64).tobytes())
    for u in uu[::25]:
        try:
            h.update(str(ctx.getPrimitiveTextureFile(u)).encode())
        except Exception:
            pass
    return h.hexdigest()[:16]


def same_forms(prints: dict) -> list[list[str]]:
    """{form: fingerprint} of one organ -> the groups of forms that built the same plant (two or more each)."""
    by: dict = {}
    for f, fp in prints.items():
        by.setdefault(fp, []).append(f)
    return [sorted(g) for g in by.values() if len(g) > 1]


def form_test(fd, link: dict, card: dict, ptype, p: dict, seed: int, age: float) -> dict:
    """One plant of the batch built once per form of each organ, its other forms and its targets kept: {organ:
    {"forms": {form: fingerprint}, "same": [[forms that built the same plant], ...]}}. Empty without forms."""
    import build as bld
    out = {}
    base = dict(p.get("forms") or {})
    for organ, fs in type_forms(card, ptype, not_built(link)).items():
        if len(fs) < 2:
            continue
        prints = {}
        for f in fs:
            q = dict(p, forms={**base, organ: f})
            try:
                _, built = bld.plant_record(fd, link, q, 0, seed, ptype, age)
                prints[f] = fingerprint(built)
            except Exception as e:  # noqa: BLE001 - a form the build cannot make is reported, not a crash
                prints[f] = f"failed: {type(e).__name__}: {str(e)[:120]}"
        out[organ] = {"forms": prints, "same": same_forms({f: v for f, v in prints.items() if not v.startswith("failed")})}
    return out


def not_drawn(link: dict) -> dict:
    """What the library's plants do not show, with the builder's reasons (LINK not_built and LINK forms), kept in the
    manifest so it can be read after the run without the build file: card organs drawn as part of another organ,
    card organs not drawn at all, and organ forms not built (never drawn on any plant)."""
    organs, _ = core.organs_not_drawn(link)
    return {"organs_drawn_as_part_of_another": {o: v for o, v in sorted(organs.items()) if v["drawn_as"]},
            "organs_absent": {o: v["why"] for o, v in sorted(organs.items()) if not v["drawn_as"]},
            "forms_not_built": dict(sorted(not_built(link).items()))}


def not_built(link: dict) -> dict:
    """LINK forms the build says it cannot make: {form: reason}."""
    return {f: str(e.get("reason") or "").strip() for f, e in (link.get("forms") or {}).items()
            if isinstance(e, dict) and e.get("status") == "not_built"}


def form_test_problems(test: dict | None, link: dict, ptype) -> tuple[list[str], list[str]]:
    """Errors: forms that built the same plant (unless the build file's LINK forms says one of them is not_built,
    with a reason), forms whose build failed, a not_built form without a reason. Warnings: each not_built form."""
    err, warn = [], []
    skip = not_built(link)
    for f, why in skip.items():
        if len(why.split()) < 5:
            err.append(f"LINK forms.{f}: not_built needs a reason (what in Helios and in your own geometry you tried)")
        else:
            warn.append(f"organ form {f} is not built: {why}")
    for organ, t in (test or {}).items():
        for f, v in t["forms"].items():
            if str(v).startswith("failed"):
                err.append(f"plant type {ptype}, {organ} form {f}: the build fails ({v[8:]})")
        for g in t["same"]:
            rest = [f for f in g if f not in skip]
            if len(rest) > 1:
                err.append(f"plant type {ptype}, {organ}: forms {', '.join(g)} build the same plant (the same plant "
                           f"built with each form came out identical): make each form change what its card "
                           f"description says, or mark it not_built in LINK forms with the reason")
    return err, warn


# ---- coverage ----------------------------------------------------------------------------------------------------

def gaps_of(lo: float, hi: float, values: list[float], bins: int = BINS) -> tuple[int, list[list[float]]]:
    """How many of `bins` equal parts of [lo, hi] hold a value, and the parts that hold none, merged."""
    if hi <= lo:
        return bins, []
    x = np.asarray([v for v in values if lo <= v <= hi], float)
    edges = np.linspace(lo, hi, bins + 1)
    full = np.zeros(bins, bool)
    if len(x):
        full[np.clip(((x - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)] = True
    gaps, k = [], 0
    while k < bins:
        if not full[k]:
            j = k
            while j + 1 < bins and not full[j + 1]:
                j += 1
            gaps.append([round(float(edges[k]), 6), round(float(edges[j + 1]), 6)])
            k = j + 1
        else:
            k += 1
    return int(full.sum()), gaps


def coverage(card: dict, link: dict, plants: list[dict]) -> dict:
    """Per plant type and measured trait with a real range: the range, how much of it the kept plants span (from
    their lowest to their highest value), how many of BINS parts they reach, and the gaps."""
    out: dict = {}
    for ptype in sorted({p["group"] for p in plants}, key=str):
        mine = [p for p in plants if p["group"] == ptype]
        traits = sorted({t for p in mine for t in ranged_traits(card, link, p["measured"])})
        rows = {}
        for t in traits:
            lo, hi = real_range(card, t, ptype)
            vals = [float(p["measured"][t]) for p in mine if isinstance(p["measured"].get(t), (int, float))]
            c = core.coverage(lo, hi, vals)
            if hi <= lo:   # a single value (e.g. one bunch per plant): covered when a kept plant has it
                c["spanned"] = 1.0 if any(abs(v - lo) <= 1e-9 * max(1.0, abs(lo)) for v in vals) else 0.0
            filled, gaps = gaps_of(lo, hi, vals)
            unit = next((r.get("unit") for r in type_rows(card, t, ptype) if r.get("unit")), "")
            rows[t] = {"range": [lo, hi], "unit": unit, "spanned": c["spanned"], "parts": f"{filled} of {BINS}",
                       "kept_min": c["min"], "kept_max": c["max"], "gaps": gaps}
        out[str(ptype)] = {"kept": len(mine), "traits": rows,
                           "mean_spanned": round(float(np.mean([r["spanned"] for r in rows.values()])), 3) if rows else 0.0}
        cells = form_cells(card, ptype, mine, not_built(link))
        if cells:
            out[str(ptype)]["forms"] = cells
    return out


def form_cells(card: dict, ptype: str | None, plants: list[dict], skip=()) -> dict:
    """{organ: {form_id: plants of this type with that form}} for the forms that occur in the type."""
    return {o: {f: sum((p.get("forms") or {}).get(o) == f for p in plants) for f in fs}
            for o, fs in type_forms(card, ptype, skip).items()}


def aim_from(cov: dict, ptype: str, sampled: dict, card: dict) -> dict:
    """The gaps of the sampled traits of one plant type, in the units of their card rows (what a batch can aim)."""
    rows = (cov.get(str(ptype)) or {}).get("traits") or {}
    return {t: rows[t]["gaps"] for t in sampled if t in rows and rows[t]["gaps"]}


# ---- the library folder ------------------------------------------------------------------------------------------

def batch_files(lib: Path) -> list[Path]:
    return sorted((lib / "batches").glob("b*.yaml"))


def read_batch(f: Path) -> tuple[dict, list[dict]]:
    head = yaml.safe_load(f.read_text())
    plants = [json.loads(x) for x in f.with_suffix(".jsonl").read_text().splitlines() if x.strip()]
    return head, plants


def same_inputs(a: dict, b: dict) -> bool:
    return {k: v["sha256"] for k, v in a.items()} == {k: v["sha256"] for k, v in b.items()}


def batch_stages(h: dict) -> list[int]:
    """The BBCH stages a batch's plants were grown through ([] for one age)."""
    return sorted(int(b) for b in ((h.get("design") or {}).get("stages") or {}))


def next_batch_number(prev: list) -> int:
    """One more than the highest batch number so far (29 Dec: not the count of batch files, which reused b76 when
    two batches were moved out of a library and the new batch overwrote it)."""
    return max((int(h["id"][1:]) for h, _ in prev if str(h.get("id", "")).startswith("b") and h["id"][1:].isdigit()),
               default=0) + 1


def renders_dir(lib: Path) -> Path:
    """The render cache of a library (outside the record: renders can differ by GPU): sim/out/<library path>."""
    lib = lib.resolve()
    return ROOT / "sim/out" / (lib.relative_to(ROOT) if lib.is_relative_to(ROOT) else Path(lib.name))


def inputs_now(inputs: dict) -> dict:
    """The same inputs (paths) with the hashes of the files as they are now."""
    return {k: {"path": v["path"], "sha256": core.sha256(ROOT / v["path"])} for k, v in inputs.items()}


def assemble(lib: Path, now: bool = False) -> dict:
    """Write plants.jsonl, coverage.yaml and manifest.yaml from the batches: the library is the kept plants of the
    batches grown from the latest batch's inputs (now=True: from the input files as they are now, e.g. after an
    earlier build file was put back; batches grown from them still count). Kept plants' renders are copied to
    plants/plant_<i>.png (and top_, close_) in the render cache, where the viewing tools look."""
    lib = lib.resolve()
    heads = [read_batch(f) for f in batch_files(lib)]
    if not heads:
        raise SystemExit(f"{lib}: no batches")
    current = inputs_now(heads[-1][0]["inputs"]) if now else heads[-1][0]["inputs"]
    stages = batch_stages(heads[-1][0])     # 29 Dec: and at the same stages (a one-age batch is not a staged library's)
    use = [(h, ps) for h, ps in heads if same_inputs(h["inputs"], current) and batch_stages(h) == stages]
    if not use:
        raise SystemExit(f"{lib}: no batch was grown from the input files as they are now")
    old = [h for h, _ in heads if not (same_inputs(h["inputs"], current) and batch_stages(h) == stages)]
    kept = []
    for h, ps in use:
        for p in ps:
            if p["kept"]:
                q = {k: v for k, v in p.items() if k not in ("kept", "outside", "faults", "j")}
                kept.append({"i": len(kept), "batch": h["id"], "batch_plant": p["j"], **q})
    with open(lib / "plants.jsonl", "w") as f:
        for p in kept:
            f.write(json.dumps(p) + "\n")
    link = core.read_link((ROOT / current["foundation"]["path"]).parent)
    full = load_card(ROOT / current["card"]["path"])
    ages = design_ages(use[-1][0]["design"])
    card = mature_card(full, ages)
    cov = coverage(card, link, kept)
    scov = stage_coverage(full, link, kept, ages) if ages else {}
    (lib / "coverage.yaml").write_text("# real range of each measured trait, and the part the kept plants reach"
                                       + (" (at the last stage; stages: at each stage)" if ages else "") + "\n"
                                       + yaml.safe_dump({**cov, **({"stages": scov} if scov else {})},
                                                        sort_keys=False, width=120))
    rd = renders_dir(lib)
    (rd / "plants").mkdir(parents=True, exist_ok=True)
    for old_png in (rd / "plants").glob("*.png"):
        old_png.unlink()
    for p in kept:
        for kind, name in (("side", "plant"), ("top", "top"), ("close", "close")):
            src = rd / "batches" / p["batch"] / f"{kind}_{p['batch_plant']:03d}.png"
            if src.exists():
                shutil.copyfile(src, rd / "plants" / f"{name}_{p['i']:03d}.png")
            for b in ages:      # a staged plant: each stage's picture too (plant_<i>_s<bbch>.png)
                src = rd / "batches" / p["batch"] / f"{kind}_{p['batch_plant']:03d}_s{b}.png"
                if src.exists():
                    shutil.copyfile(src, rd / "plants" / f"{name}_{p['i']:03d}_s{b}.png")
    first = use[0][0]
    man = {"library": lib.relative_to(ROOT).as_posix() if lib.is_relative_to(ROOT) else str(lib), "kind": "batches",
           "built_by": first.get("built_by"),
           "inputs": current,
           "batches": [{"id": h["id"], "plant_type": h["plant_type"], "n": h["n"], "seed": h["seed"],
                        "aimed": bool(h["design"].get("aim")), "kept": h["kept"], "finished": h["finished"],
                        "sha256": core.sha256(lib / "batches" / f"{h['id']}.jsonl")} for h, _ in use],
           "superseded": [{"id": h["id"], "kept": h["kept"], "why": "grown from other inputs" if not same_inputs(h["inputs"], current)
                           else "grown at other stages"} for h in old],
           "plants": {"file": "plants.jsonl", "count": len(kept), "sha256": core.sha256(lib / "plants.jsonl")},
           "coverage": {t: {"kept": c["kept"], "mean_spanned": c["mean_spanned"]} for t, c in cov.items()},
           "renders": {"stored": False, "cache": rd.relative_to(ROOT).as_posix() if rd.is_relative_to(ROOT) else str(rd)},
           "not_drawn": not_drawn(link)}
    if ages:
        man["stages"] = ages
    (lib / "manifest.yaml").write_text(
        "# Crop library grown in batches by sim/library/batch.py; every kept plant rebuilds from its batch:\n"
        f"#   sim/.venv-helios/bin/python sim/library/check.py --rebuild 3 {man['library']}\n"
        + yaml.safe_dump(man, sort_keys=False, width=120))
    return man


def library_dir_error(lib: Path) -> str | None:
    parts = lib.parts
    i = max((k for k, x in enumerate(parts) if x == "library"), default=None)
    if i is None or len(parts) - i != 3:
        return f"{lib}: a library is library/<family>/<genus_species> (e.g. library/poaceae/triticum_aestivum)"
    return None


def _software() -> dict:
    try:
        ph = version("pyhelios3d")
    except PackageNotFoundError:
        ph = None
    return {"pyhelios": ph, "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}


# ---- grow --------------------------------------------------------------------------------------------------------

def grow_staged(a, fd, link: dict, card: dict, p: dict, j: int, seed: int, rd: Path, recs: list) -> None:
    """One plant of a staged batch: grown through every stage (build.stage_records), compared at each (compare_stages),
    rendered at each stage when kept (side_<j>_s<bbch>.png, top_, close_; the last stage also as side_<j>.png, what a
    library at one age has), and its record appended to recs. 29 Dec: the last stage is grown and compared first; a
    plant rejected there is not grown at the earlier stages (its record has the last stage only)."""
    import build as bld
    ages = {int(b): v for b, v in run_stages(card, getattr(a, "stages", None)).items()}
    turns, shots = {}, []

    def seen(b, built, extra):
        turns[b] = sharpest_turn(built, link)
        if a.no_render:
            return
        frame = side_frame(fd, top_of(built))     # rendered now (the build is dropped after); kept if the plant is
        side, top = rd / f"side_{j:03d}_s{b}.png", rd / f"top_{j:03d}_s{b}.png"
        bld.render(built, side, height_m=frame)
        render_top(built, top, frame)
        shots.extend([side, top])
        if (extra or {}).get("close_up"):
            close = rd / f"close_{j:03d}_s{b}.png"
            bld.render(built, close, look=extra["close_up"], distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45))
            shots.append(close)

    def last_kept(r):
        return compare_stages(card, r, link, a.type, turns)["kept"]

    try:
        rec = bld.stage_records(fd, link, p, j, seed * 1000 + j, a.type, ages, on_built=seen, last_kept=last_kept)
    except Exception as e:  # a plant the code cannot build is a rejected plant, with the reason
        rec = {"i": j, "seed": seed * 1000 + j, "group": a.type, "targets": p["targets"], "card_rows": p["card_rows"],
               "measured": {}, "extra": {}}
        res = {"kept": False, "outside": [], "faults": [f"build failed: {type(e).__name__}: {str(e)[:200]}"]}
    else:
        res = compare_stages(card, rec, link, a.type, turns)
    rec = {"j": j, **{k: v for k, v in rec.items() if k != "i"}, "aimed": p["aimed"],
           "sharpest_turn": max((t for t in turns.values() if t is not None), default=None), **res}
    recs.append(rec)
    if res["kept"]:
        last = max(ages)
        for kind in ("side", "top", "close"):
            src = rd / f"{kind}_{j:03d}_s{last}.png"
            if src.exists():
                shutil.copyfile(src, rd / f"{kind}_{j:03d}.png")
    else:   # rejected: the first few keep their side views (what was wrong), the rest no pictures
        few = sum(not r["kept"] for r in recs) <= WORST_RENDERED
        for f in shots:
            if not (few and f.name.startswith("side_")):
                f.unlink(missing_ok=True)
    why = "kept" if res["kept"] else (
        f"BBCH {res['outside'][0]['stage']} {res['outside'][0]['trait']} {res['outside'][0]['value']:.3g} outside "
        f"{res['outside'][0]['range']}" if res["outside"] else res["faults"][0][:110])
    form = f" ({', '.join(p['forms'].values())})" if p.get("forms") else ""
    print(f"plant {j:3d} {a.type}{form}: {why}", flush=True)


def cmd_grow(a) -> None:
    import build as bld
    link_dir, lib = a.link_dir.resolve(), a.library.resolve()
    if err := library_dir_error(lib):
        sys.exit(err)
    if (lib / "manifest.yaml").exists() and yaml.safe_load((lib / "manifest.yaml").read_text()).get("kind") != "batches":
        sys.exit(f"{lib} holds a library built by build.py; grow batches in a library folder of their own")
    link = core.read_link(link_dir)
    fd = core.load_foundation(link_dir)
    files = core.link_files(link_dir)
    files["builder"] = Path(__file__).resolve().relative_to(ROOT).as_posix()
    files["plant_builder"] = Path(bld.__file__).resolve().relative_to(ROOT).as_posix()
    full = load_card(ROOT / files["card"])
    ages = run_stages(full, getattr(a, "stages", None))
    card = mature_card(full, ages)     # drawn and (last stage) compared at maturity; each stage below at its own
    types = list(_cards().plant_types(card))
    if types and a.type not in types:
        sys.exit(f"plant type {a.type!r} is not one of the card's plant types {types}")
    if not types and a.type is None:
        a.type = list(getattr(fd, "GROUPS", ["all"]))[0]
    inputs = {k: {"path": p, "sha256": core.sha256(ROOT / p)} for k, p in files.items()}
    (lib / "batches").mkdir(parents=True, exist_ok=True)
    prev = [read_batch(f) for f in batch_files(lib)]
    num = next_batch_number(prev)
    bid = f"b{num:02d}"
    seed = a.seed if a.seed is not None else num
    # aim at the gaps of this type's kept plants grown from the same inputs, unless --wide
    kept_now = [dict(p, group=h["plant_type"]) for h, ps in prev if same_inputs(h["inputs"], inputs)
                and h["plant_type"] == a.type for p in ps if p["kept"]]
    aim = {}
    if not a.wide and kept_now:
        aim = aim_from(coverage(card, link, kept_now), a.type, fd.SAMPLED, card)
    age = max(ages.values()) if ages else a.age if a.age is not None else link["build_age_days"]
    design = {"targets": "Latin hypercube, uniform; wide: each card row widened by margin on each side; aimed: "
                         "plant j aims trait j (in turn) at one of its gaps, the others inside their rows",
              "margin": MARGIN, "aim": aim, "sampled": dict(fd.SAMPLED), "age_days": age,
              "plant_seed": "seed * 1000 + j", "height_knob": fd.HEIGHT_KNOB, "correlated": True,
              "forms_shuffled": True}
    if ages:
        design["stages"] = {int(b): v for b, v in ages.items()}
    rd = renders_dir(lib) / "batches" / bid
    if not a.no_render:
        rd.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    recs, t0 = [], time.perf_counter()
    skip = sorted(not_built(link))
    if skip:
        design["forms_not_built"] = skip
    targets = sample_targets(card, fd.SAMPLED, a.type, a.n, seed, MARGIN, aim, skip, correlated=True,
                             forms_shuffled=True)
    for j, p in enumerate(targets):
        if ages:
            grow_staged(a, fd, link, full, p, j, seed, rd, recs)
            continue
        try:
            rec, built = bld.plant_record(fd, link, p, j, seed * 1000 + j, a.type, age)
            turn = sharpest_turn(built, link)
        except Exception as e:  # a plant the code cannot build is a rejected plant, with the reason
            rec, built, turn = {"i": j, "seed": seed * 1000 + j, "group": a.type, "targets": p["targets"],
                                "card_rows": p["card_rows"], "measured": {}, "extra": {}}, None, None
            res = {"kept": False, "outside": [], "faults": [f"build failed: {type(e).__name__}: {str(e)[:200]}"]}
        else:
            res = compare(card, rec, link, a.type, turn)
        rec = {"j": j, **{k: v for k, v in rec.items() if k != "i"}, "aimed": p["aimed"], "sharpest_turn": turn, **res}
        recs.append(rec)
        why = "kept" if res["kept"] else (
            f"{res['outside'][0]['trait']} {res['outside'][0]['value']:.3g} outside {res['outside'][0]['range']}"
            if res["outside"] else res["faults"][0][:90])
        form = f" ({', '.join(p['forms'].values())})" if p.get("forms") else ""
        print(f"plant {j:3d} {a.type}{form}: {why}", flush=True)
        if built is not None and not a.no_render and res["kept"]:
            frame = side_frame(fd, top_of(built))
            bld.render(built, rd / f"side_{j:03d}.png", height_m=frame)
            render_top(built, rd / f"top_{j:03d}.png", frame)
            if rec["extra"].get("close_up"):
                bld.render(built, rd / f"close_{j:03d}.png", look=rec["extra"]["close_up"],
                           distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45))
    if not a.no_render:   # the rejected plants farthest out, from the side
        worst = sorted([r for r in recs if not r["kept"] and r["outside"]], key=lambda r: -r["outside"][0]["far"])
        for r in worst[:WORST_RENDERED] if not ages else []:   # a staged batch renders them as it grows
            p = targets[r["j"]]
            _, built = bld.plant_record(fd, link, p, r["j"], r["seed"], a.type, age)
            bld.render(built, rd / f"side_{r['j']:03d}.png", height_m=side_frame(fd, top_of(built)))
    ftest = {}
    if type_forms(card, a.type, skip):
        r0 = next((r for r in recs if r["kept"]), recs[0])
        ftest = form_test(fd, link, card, a.type, targets[r0["j"]], r0["seed"], age)
        for organ, t in ftest.items():
            print(f"form test {organ}: " + ("; ".join("same plant: " + ", ".join(g) for g in t["same"])
                                             or "each form builds a different plant"), flush=True)
    changed = [v["path"] for v in inputs.values() if core.sha256(ROOT / v["path"]) != v["sha256"]]
    if changed:
        sys.exit(f"inputs changed during the batch ({', '.join(changed)}): batch not recorded; grow again")
    with open(lib / "batches" / f"{bid}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    head = {"id": bid, "plant_type": a.type, "n": a.n, "seed": seed, "built_by": a.built_by, "design": design,
            "inputs": inputs, "software": _software(), "git": bld.git_state(),
            "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.perf_counter() - t0, 1), "kept": sum(r["kept"] for r in recs),
            "plants_sha256": core.sha256(lib / "batches" / f"{bid}.jsonl"),
            **({"form_test": ftest} if ftest else {})}
    (lib / "batches" / f"{bid}.yaml").write_text(yaml.safe_dump(head, sort_keys=False, width=120))
    man = assemble(lib)
    print("SUMMARY " + json.dumps(summary(lib, bid)))
    print(lib / "manifest.yaml", f"({man['plants']['count']} plants in the library)")


def top_of(built) -> float:
    """The highest point of a built plant (m)."""
    ctx = built[0]
    flat, _ = ctx.getPrimitiveVertices(list(ctx.getAllUUIDs()))
    v = np.asarray(flat, float).reshape(-1, 3)
    return float(v[:, 2].max()) if len(v) else 0.0


def side_frame(fd, top: float) -> float:
    """The side view's frame height: the build file's RENDER_HEIGHT, or more so a taller plant is not cut off."""
    return max(float(getattr(fd, "RENDER_HEIGHT", 1.9)), 1.05 * top)


def stage_frame(top: float) -> float:
    """A stage picture's frame height: fitted to the plant at that stage (a seedling fills its picture; its height is
    given beside it), unlike side_frame, which keeps every plant of the library at one scale."""
    return max(0.05, 1.1 * top)


def render_top(built, path: Path, height_m: float = 1.9, size=(480, 480)) -> None:
    """The plant from above, framed on its spread (the side view, at one scale, compares sizes)."""
    from pyhelios import Visualizer
    from pyhelios.types import RGBcolor, vec3
    ctx = built[0]
    flat, _ = ctx.getPrimitiveVertices(list(ctx.getAllUUIDs()))
    v = np.asarray(flat, float).reshape(-1, 3)
    half = float(np.abs(v[:, :2]).max()) if len(v) else 0.5 * height_m   # framed on the plant's spread
    top = float(v[:, 2].max()) if len(v) else height_m
    vis = Visualizer(size[0], size[1], antialiasing_samples=4, headless=True)
    vis.buildContextGeometry(ctx)
    vis.setBackgroundColor(RGBcolor(1, 1, 1))
    vis.setLightingModel("phong")
    vis.setLightDirection(vec3(0.3, -0.3, 1.0))
    vis.hideWatermark()
    vis.setCameraFieldOfView(40)
    d = 1.15 * half / np.tan(np.radians(20)) + top        # the spread fills about 85 % of the 40-degree view
    vis.setCameraPosition(vec3(0.0, -0.02 * d, d), vec3(0, 0, 0))
    vis.printWindow(str(path))
    vis.closeWindow()


# ---- what the builder agent sees ---------------------------------------------------------------------------------

def summary(lib: Path, bid: str | None = None) -> dict:
    """One batch (default: the last) and the library after it: kept of grown, the rejected plants' commonest and
    farthest reasons, coverage per trait with its gaps, and the batches so far."""
    lib = lib.resolve()
    files = batch_files(lib)
    if not files:
        return {"ok": False, "error": f"{lib}: no batches yet"}
    f = next((x for x in files if x.stem == bid), files[-1]) if bid else files[-1]
    head, plants = read_batch(f)
    reasons: dict = {}
    for p in plants:
        if p["kept"]:
            continue
        for o in p["outside"]:
            reasons.setdefault(f"{o['trait']} outside its range", []).append(p["j"])
        for q in p["faults"]:   # the same fault on many plants, whatever its numbers
            key = re.sub(r"-?\d+(\.\d+)?", "#", q.split(" (")[0].split(":")[0])[:80]
            reasons.setdefault(key, []).append(p["j"])
    worst = sorted([p for p in plants if p["outside"]], key=lambda p: -p["outside"][0]["far"])[:WORST_RENDERED]
    man = yaml.safe_load((lib / "manifest.yaml").read_text()) if (lib / "manifest.yaml").exists() else {}
    cov = yaml.safe_load((lib / "coverage.yaml").read_text()) if (lib / "coverage.yaml").exists() else {}
    cov = cov or {}
    return {"ok": True, "batch": head["id"], "plant_type": head["plant_type"], "aimed_at": head["design"]["aim"] or None,
            "kept": f"{head['kept']} of {head['n']}", "seconds": head.get("seconds"),
            "rejected_because": {k: {"plants": len(v), "e.g.": v[:5]} for k, v in
                                 sorted(reasons.items(), key=lambda kv: -len(kv[1]))[:12]},
            "farthest_out": [{"plant": p["j"], **p["outside"][0]} for p in worst],
            **({"form_test": {o: {"same_plant": t["same"] or "none: each form builds a different plant",
                                  **({"failed": {f: v for f, v in t["forms"].items() if str(v).startswith("failed")}}
                                     if any(str(v).startswith("failed") for v in t["forms"].values()) else {})}
                              for o, t in head["form_test"].items()}} if head.get("form_test") else {}),
            "library": {"plants": (man.get("plants") or {}).get("count"),
                        "batches": [f"{b['id']} {b['plant_type']}: {b['kept']} of {b['n']} kept"
                                    + (" (aimed)" if b["aimed"] else "") for b in man.get("batches") or []],
                        "superseded": [b["id"] for b in man.get("superseded") or []]},
            "coverage": {t: {"kept": c["kept"], "mean_spanned": c["mean_spanned"],
                             "traits": {k: {"range": v["range"], "spanned": v["spanned"], "parts": v["parts"],
                                            "gaps": v["gaps"]} for k, v in c["traits"].items()}}
                         for t, c in cov.items() if t != "stages"},
            **({"stage_coverage": {b: {t: c["mean_spanned"] for t, c in sc.items()}
                                   for b, sc in cov["stages"].items()}} if cov.get("stages") else {})}


# ---- check -------------------------------------------------------------------------------------------------------

CORR_MIN_PLANTS = 10    # kept plants of a type with both traits measured before a correlation is tested
CORR_MIN_R = 0.3        # card correlations weaker than this are not tested: too few plants to tell them from none
CORR_KEEP = 0.5         # the kept plants' correlation must keep its sign and at least this share of the card's


def _ranks(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def correlation_problems(card: dict, plants: list[dict]) -> tuple[list[str], list[str]]:
    """(errors, warnings): each card correlation between two measured traits, tested on the kept plants of each
    plant type (rank correlation of what the plants measure, not of their targets). The batches draw targets with
    the card's correlations, but a build that ignores a target, or rejections that keep one corner of the range,
    can lose them; nobody looking at one plant at a time would see it. Fails when the sign flips or the strength
    falls below CORR_KEEP of the card's; weak card correlations (|r| < CORR_MIN_R) and types with fewer than
    CORR_MIN_PLANTS plants are reported, not tested. A harness rule about libraries and card relations."""
    err, warn = [], []
    for rel in card.get("relations") or []:
        if rel.get("kind") != "correlation" or len(rel.get("traits") or []) != 2 or not isinstance(rel.get("r"), (int, float)):
            continue
        a, b = rel["traits"]
        r_card = float(rel["r"])
        unmeasured = [x for x in (a, b) if plants and not any(isinstance((p.get("measured") or {}).get(x), (int, float))
                                                               for p in plants)]
        if unmeasured:          # named, not dropped silently (24 Dec): a trait the plants do not measure
            warn.append(f"correlation {a} ~ {b} (card r {r_card:+.2f}): cannot be checked, no plant measures "
                        f"{' or '.join(unmeasured)} (not built)")
            continue
        for t in sorted({p["group"] for p in plants}, key=str):
            pts = [(p["measured"][a], p["measured"][b]) for p in plants if p["group"] == t
                   and isinstance((p.get("measured") or {}).get(a), (int, float))
                   and isinstance((p.get("measured") or {}).get(b), (int, float))]
            if not pts:
                continue
            if abs(r_card) < CORR_MIN_R or len(pts) < CORR_MIN_PLANTS:
                why = f"|r| {abs(r_card):.2f} < {CORR_MIN_R}" if abs(r_card) < CORR_MIN_R else f"{len(pts)} plants"
                warn.append(f"correlation {a} ~ {b} (card r {r_card:+.2f}), plant type {t}: not tested ({why})")
                continue
            x = np.array(pts, float)
            if np.ptp(x[:, 0]) <= 1e-9 * max(1.0, abs(x[:, 0]).max()) or np.ptp(x[:, 1]) <= 1e-9 * max(1.0, abs(x[:, 1]).max()):
                err.append(f"correlation {a} ~ {b} (card r {r_card:+.2f}), plant type {t}: one of the two does not "
                           f"vary over the kept plants")
                continue
            r = float(np.corrcoef(_ranks(x[:, 0]), _ranks(x[:, 1]))[0, 1])
            if r * r_card <= 0 or abs(r) < CORR_KEEP * abs(r_card):
                err.append(f"correlation {a} ~ {b}, plant type {t}: the {len(pts)} kept plants have r {r:+.2f}, the "
                           f"card {r_card:+.2f} (needs the same sign and at least {CORR_KEEP:.0%} of its strength): "
                           f"build each plant to both targets, or find what rejects the plants that carry the relation")
    return err, warn


def check_library(lib: Path, rebuild: int = 0) -> tuple[list[str], list[str]]:
    """check.py for a batch library: input and file hashes, every batch's targets regenerate from its record, every
    kept plant inside its ranges and without faults, MIN_KEPT kept plants of each plant type, the card's rows
    checkable on them (architecture_check), the build sizes hit; with rebuild, K kept plants rebuilt and compared."""
    import check
    err, warn = [], []
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    for k, v in man["inputs"].items():
        f = ROOT / v["path"]
        if not f.exists():
            err.append(f"input {k} missing: {v['path']}")
        elif core.sha256(f) != v["sha256"]:
            err.append(f"input {k} changed since the last batch: {v['path']} (grow a batch: the library restarts "
                       "from the new code)")
    if core.sha256(lib / "plants.jsonl") != man["plants"]["sha256"]:
        err.append("plants.jsonl does not match its recorded hash")
    heads = {h["id"]: (h, ps) for h, ps in (read_batch(f) for f in batch_files(lib))}
    for b in man["batches"]:
        if b["id"] not in heads:
            err.append(f"batch {b['id']} missing")
        elif core.sha256(lib / "batches" / f"{b['id']}.jsonl") != b["sha256"]:
            err.append(f"batch {b['id']} does not match its recorded hash")
    if err:
        return err, warn
    full = load_card(ROOT / man["inputs"]["card"]["path"])
    ages = design_ages(man)
    card = mature_card(full, ages)
    link_dir = (ROOT / man["inputs"]["foundation"]["path"]).parent
    link = core.read_link(link_dir)
    plants = [json.loads(x) for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()]
    for b in man["batches"]:
        h, ps = heads[b["id"]]
        again = sample_targets(card, h["design"]["sampled"], h["plant_type"], h["n"], h["seed"],
                               h["design"]["margin"], h["design"]["aim"], h["design"].get("forms_not_built"),
                               h["design"].get("correlated", False), h["design"].get("forms_shuffled", False))
        bad = [p["j"] for p, q in zip(ps, again)
               if any(abs(p["targets"][t] - q["targets"][t]) > 1e-12 for t in q["targets"])
               or p.get("forms") != q.get("forms")]
        if bad or len(ps) != h["n"]:
            err.append(f"batch {b['id']}: targets of plants {bad[:10]} do not regenerate from its seed and design")
    for p in plants:
        if ages and set(map(str, ages)) - set(p.get("stages") or {}):
            err.append(f"plant {p['i']}: not grown at every stage of the library (BBCH {', '.join(map(str, ages))})")
            continue
        r = compare_stages(full, p, link, p["group"], {max(ages): p.get("sharpest_turn")}) if ages \
            else compare(card, p, link, p["group"], p.get("sharpest_turn"))
        if not r["kept"]:
            err.append(f"plant {p['i']} is in the library but fails the compare: "
                       + "; ".join([f"{o['trait']} {o['value']:.3g} outside {o['range']}" for o in r["outside"]] + r["faults"])[:200])
    types = list(_cards().plant_types(card))
    unknown = sorted(set(link.get("forms") or {}) - set(_cards().form_ids(card)))
    if unknown:
        err.append(f"LINK forms: {', '.join(unknown)} not an organ form on the card ({', '.join(_cards().form_ids(card)) or 'none'})")
    grown = {b["plant_type"] for b in man["batches"]}
    for t in types:
        if t not in grown:
            err.append(f"plant type {t}: no batch grown (grow every plant type of the card)")
    for t in sorted(grown, key=str):
        n = sum(p["group"] == t for p in plants)
        if n < MIN_KEPT:
            err.append(f"plant type {t}: {n} kept plants, fewer than {MIN_KEPT} (grow more batches, or fix what "
                       "rejects them)")
        if type_forms(card, t, not_built(link)):
            last = [heads[b["id"]][0] for b in man["batches"] if b["plant_type"] == t][-1:]
            if not last or "form_test" not in last[0]:
                err.append(f"plant type {t}: no form test (the last batch was grown before forms were tested: grow "
                           "a batch)")
            else:
                e, w = form_test_problems(last[0]["form_test"], link, t)
                err += e
                warn += w
        for organ, fs in form_cells(card, t, [p for p in plants if p["group"] == t], not_built(link)).items():
            for f, k in fs.items():
                if k < MIN_FORM_KEPT:
                    err.append(f"plant type {t}, {organ} form {f}: {k} kept plants, fewer than {MIN_FORM_KEPT} (grow "
                               "more batches of the type: each draws every form in turn; or fix what rejects them)")
    cov = coverage(card, link, plants)
    for t, c in cov.items():
        low = [f"{k} {v['spanned']:.0%}" for k, v in c["traits"].items() if v["spanned"] < LOW_COVERAGE]
        if low:
            warn.append(f"plant type {t}: kept plants span less than {LOW_COVERAGE:.0%} of the real range of "
                        + ", ".join(low))
    for b, sc in (stage_coverage(full, link, plants, ages) if ages else {}).items():
        if b == max(ages):
            continue
        for t, c in sc.items():
            low = [f"{k} {v['spanned']:.0%}" for k, v in c["traits"].items() if v["spanned"] < LOW_COVERAGE]
            if low:
                warn.append(f"BBCH {b}, plant type {t}: kept plants span less than {LOW_COVERAGE:.0%} of the stage's "
                            "real range of " + ", ".join(low))
    a_err, a_warn = check.architecture_check(card, plants, link)
    err += [e for e in a_err if "not checked" in e or "LINK" in e or "main stem" in e]
    warn += a_warn
    e, w = check.build_size_errors(card, plants, check.link_status(link, None))
    err += e; warn += w
    e, w = correlation_problems(card, plants)
    err += e; warn += w
    if man.get("superseded"):
        warn.append(f"batches {', '.join(b['id'] for b in man['superseded'])} were grown from earlier inputs and are "
                    "not in the library")
    if rebuild and not err:
        err += rebuild_errors(lib, plants, check.spread(len(plants), rebuild), heads, card, link, full)
    return err, warn


def rebuild_errors(lib: Path, plants: list[dict], which: list[int], heads: dict, card: dict, link: dict,
                   full: dict | None = None) -> list[str]:
    import build as bld
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    fd = core.load_foundation((ROOT / man["inputs"]["foundation"]["path"]).parent)
    err = []
    for i in which:
        p = plants[i]
        h, ps = heads[p["batch"]]
        q = sample_targets(card, h["design"]["sampled"], h["plant_type"], h["n"], h["seed"], h["design"]["margin"],
                           h["design"]["aim"], h["design"].get("forms_not_built"),
                           h["design"].get("correlated", False), h["design"].get("forms_shuffled", False))[p["batch_plant"]]
        if design_ages(h["design"]):     # staged: every stage rebuilds (the turn is the sharpest over the stages)
            turns = []
            rec = bld.stage_records(fd, link, q, p["batch_plant"], p["seed"], h["plant_type"], design_ages(h["design"]),
                                    on_built=lambda b, bt, ex: turns.append(sharpest_turn(bt, link)))
            turn = max((t for t in turns if t is not None), default=None)
        else:
            rec, built = bld.plant_record(fd, link, q, p["batch_plant"], p["seed"], h["plant_type"],
                                          h["design"]["age_days"])
            turn = sharpest_turn(built, link)
        stored = {k: v for k, v in ps[p["batch_plant"]].items() if k in rec and k != "i"}
        d = bld.differences(stored, {k: v for k, v in rec.items() if k in stored})
        if p.get("sharpest_turn") is not None and turn is not None and abs(turn - p["sharpest_turn"]) > 1e-6:
            d.append(f"sharpest_turn {p['sharpest_turn']} vs {turn}")
        if d:
            err.append(f"plant {i} (batch {p['batch']} plant {p['batch_plant']}) does not rebuild to its record "
                       f"({len(d)} differences, first: {'; '.join(d[:3])})")
    return err


# ---- the main shoot alone (a reviewer view) ------------------------------------------------------------------------

UNSET = {"fixed", "scene", "none"}   # LINK statuses of traits the build does not set: they do not reject a plant
REVIEW_SIDE = (720, 1280)   # px: the reviewer's views, twice the library renders (thin parts stay visible)
REVIEW_TOP = (900, 900)
REVIEW_CLOSE = (800, 800)
SHOOT_TOUCH = 0.004   # m: parts closer than this are joined
CROWN = 0.08          # share of the plant's height at its base where shoots meet: nothing is joined through it
AXIS_STEP = 0.005     # m: spacing of points along a centreline


def _densify(line: np.ndarray, step: float = AXIS_STEP) -> np.ndarray:
    if len(line) < 2:
        return line
    out = [line[0]]
    for a, b in zip(line[:-1], line[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, k + 1)[1:]]
    return np.array(out)


def _cell_ids(V: np.ndarray, cs: float, shift: float) -> np.ndarray:
    c = np.floor((V + shift) / cs).astype(np.int64)
    _, inv = np.unique(c, axis=0, return_inverse=True)
    return inv.reshape(-1)


def split(prims: list[np.ndarray], axes: list[np.ndarray], crown_z: float, touch: float = SHOOT_TOUCH) -> list[int]:
    """Which shoot each primitive belongs to: the index of the axis (a point cloud per shoot's stem) whose spread
    reaches it first, or -1. All axes spread at once, one touch at a time, so a tiller that leans on the main stem
    keeps its own leaves and ear: they are reached from its own stem first. A primitive whose centre is below
    crown_z is claimed when touched but passes nothing on (shoots meet at the crown). Two grids, the second shifted
    half a cell, so parts that touch across a cell boundary still join."""
    owner_of = [-1] * len(prims)
    axes = [a for a in axes if a is not None and len(a)]
    if not prims or not axes:
        return owner_of
    src = np.concatenate([np.full(len(v), i) for i, v in enumerate(prims)]
                         + [np.full(len(a), -2 - k) for k, a in enumerate(axes)])
    V = np.vstack(prims + axes)
    low = np.array([float(v[:, 2].mean()) < crown_z for v in prims])
    groups = []      # per grid: cell -> primitives and axes, primitive or axis -> cells
    for shift in (0.0, touch / 2):
        cid = _cell_ids(V, touch, shift)
        cells: dict = {}
        of: dict = {}
        for c, o in zip(cid.tolist(), src.tolist()):
            cells.setdefault(c, set()).add(o)
            of.setdefault(o, set()).add(c)
        groups.append((cells, of))
    frontier = [(-2 - k, k) for k in range(len(axes))]      # (node, shoot)
    while frontier:
        nxt = []
        for o, shoot in frontier:
            for cells, of in groups:
                for c in of.get(o, ()):
                    for q in sorted(x for x in cells[c] if x >= 0):
                        if owner_of[q] == -1:
                            owner_of[q] = shoot
                            if not low[q]:
                                nxt.append((q, shoot))
        frontier = nxt
    return owner_of


def joined(prims: list[np.ndarray], axis: np.ndarray, crown_z: float, touch: float = SHOOT_TOUCH,
           others: list[np.ndarray] | None = None) -> list[int]:
    """Indices of the primitives of the shoot whose stem is `axis` (split, with the other shoots' stems as rivals)."""
    if axis is None or not len(axis):
        return []
    own = split(prims, [axis] + list(others or []), crown_z, touch)
    return [i for i, o in enumerate(own) if o == 0]


SHOOT_ORGANS = ("tiller", "branch")   # Plant Ontology shoot axes besides the main stem; LINK `shoots` replaces them


def shoot_axes(built, link: dict) -> list[np.ndarray]:
    """The stems of the plant's shoots, main stem first. Main stem: Helios's main-shoot centreline, or the tallest
    instance of the organ the card calls the main axis. The other shoots (rivals for split): the other instances of
    that organ, every instance of the shoot organs (LINK `shoots`, default tiller and branch) and Helios's other
    shoot centrelines."""
    import build as bld
    helios, tagged, centre, _ = bld.organ_points(built)
    axis = bld.main_axis(link)
    named = bld.named_organs(helios, tagged, link)
    dense = lambda v: np.asarray(v, float) if len(v) > 2 else _densify(np.asarray(v, float))
    if axis not in tagged and centre is not None and len(centre) > 1:
        main, rest = _densify(np.asarray(centre, float)), []
    else:
        inst = sorted((v for v in named.get(axis) or [] if len(v)), key=lambda v: -float(np.ptp(v[:, 2])))
        if not inst:
            return []
        main, rest = dense(inst[0]), [dense(v) for v in inst[1:]]
    for org in link.get("shoots") or SHOOT_ORGANS:
        if org != axis:
            rest += [dense(v) for v in named.get(org) or [] if len(v) > 1]
    rest += [_densify(np.asarray(v, float)) for v in helios.get("branch") or [] if len(v) > 1]
    return [main] + rest


def main_shoot_axis(built, link: dict) -> np.ndarray | None:
    """Points of the main stem (the first of shoot_axes)."""
    ax = shoot_axes(built, link)
    return ax[0] if ax else None


def render_shoot(built, link: dict, path: Path, height_m: float) -> bool:
    """The main shoot alone, from the side (the same camera as the side view): every primitive that belongs to another
    shoot or to none (split) is deleted, so call this last on a built plant. False when there is no main stem."""
    import build as bld
    ctx = built[0]
    axes = shoot_axes(built, link)
    uu = list(ctx.getAllUUIDs())
    if not axes or not uu:
        return False
    flat, off = ctx.getPrimitiveVertices(uu)
    flat = np.asarray(flat, float)
    off = np.asarray(off, np.int64)
    if off[-1] != len(flat):          # offsets in vertices, not floats
        off = off * 3
    prims = [flat[off[i]:off[i + 1]].reshape(-1, 3) for i in range(len(uu))]
    z = flat.reshape(-1, 3)[:, 2]
    crown = float(z.min() + CROWN * (z.max() - z.min()))
    keep = set(joined(prims, axes[0], crown, others=axes[1:]))
    if not keep:
        return False
    drop = [u for k, u in enumerate(uu) if k not in keep]
    if drop:
        ctx.deletePrimitive(drop)
    bld.render(built, path, height_m=height_m, size=REVIEW_SIDE)
    return True


# ---- the reviewer's plants ---------------------------------------------------------------------------------------

def middle_plant(card: dict, plants: list[dict], sampled: dict) -> dict:
    """The kept plant nearest the middle of its type's ranges over the sampled traits."""
    def score(p):
        s = 0.0
        for t in sampled:
            r = real_range(card, t, p["group"])
            if r and t in p["targets"] and r[1] > r[0]:
                s += ((p["targets"][t] - (r[0] + r[1]) / 2) / (r[1] - r[0])) ** 2
        return s
    return min(plants, key=score)


def push_traits(card: dict, sampled: dict) -> list[str]:
    """The sampled traits a hidden test pushes out of range: the build sizes of the card's growth form first."""
    form = (card.get("identity") or {}).get("form")
    build = [t for t in _cards().BUILD_TRAITS.get(form, []) if t in sampled]
    return build + [t for t in sampled if t not in build]


def height_trait(plants: list[dict]) -> str | None:
    """The measured trait the plants' height is in: plant_height, else the first measured trait named *height*."""
    names = {t for p in plants for t, v in (p.get("measured") or {}).items() if isinstance(v, (int, float))}
    return "plant_height" if "plant_height" in names else next((t for t in sorted(names) if "height" in t), None)


def coverage_pick(plants: list[dict], rng) -> list[dict]:
    """The library plants a review must include (26 Dec: 12 plants drawn at random could leave a form or a type's
    extremes unreviewed): for each plant type, its shortest and tallest plant, and plants until every organ form the
    type has in the library is shown at least once (each next plant the one showing the most forms not yet shown,
    ties at random). Types in turn, so a review cut short still has every type."""
    h = height_trait(plants)
    per_type = []
    for t in sorted({p["group"] for p in plants}, key=str):
        pool = [p for p in plants if p["group"] == t]
        mine = []
        tall = [p for p in pool if isinstance((p.get("measured") or {}).get(h), (int, float))] if h else []
        if tall:
            for p in (min(tall, key=lambda p: p["measured"][h]), max(tall, key=lambda p: p["measured"][h])):
                if p not in mine:
                    mine.append(p)
        shown = {(o, f) for p in mine for o, f in (p.get("forms") or {}).items()}
        todo = {(o, f) for p in pool for o, f in (p.get("forms") or {}).items()} - shown
        while todo:
            gain = [(len(todo & set((p.get("forms") or {}).items())), p) for p in pool if p not in mine]
            best = max((g for g, _ in gain), default=0)
            if not best:
                break
            ties = [p for g, p in gain if g == best]
            p = ties[int(rng.integers(len(ties)))]
            mine.append(p)
            todo -= set((p.get("forms") or {}).items())
        per_type.append(mine)
    out = []
    for k in range(max((len(m) for m in per_type), default=0)):
        out += [m[k] for m in per_type if k < len(m)]
    return out


def cmd_review_set(a) -> None:
    import build as bld
    lib, out = a.library.resolve(), a.out.resolve()
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    batches = man.get("kind") == "batches"
    link_dir = (ROOT / man["inputs"]["foundation"]["path"]).parent
    fd, link = core.load_foundation(link_dir), core.read_link(link_dir)
    full = load_card(ROOT / man["inputs"]["card"]["path"])
    ages = design_ages(man)
    card = mature_card(full, ages)
    changed = [v["path"] for v in man["inputs"].values() if core.sha256(ROOT / v["path"]) != v["sha256"]]
    if changed:
        sys.exit("inputs changed since these plants were grown: " + ", ".join(changed))
    plants = [json.loads(x) for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()]
    if not plants:
        sys.exit("no plants in the library")
    age = (lambda p: yaml.safe_load((lib / "batches" / f"{p['batch']}.yaml").read_text())["design"]["age_days"]) \
        if batches else (lambda p: man["build"]["age_days"])
    variant = (lambda p: p["group"]) if batches else (lambda p: man["variant"])
    # library plants spread over the types, in turn
    by_type: dict = {}
    for p in plants:
        by_type.setdefault(p["group"], []).append(p)
    rng = np.random.default_rng(a.seed)
    pick, k = [], 0
    if a.plants:      # chosen plants (a builder's trial or library plants), in the order given
        want = [int(x) for x in str(a.plants).split(",") if x.strip()]
        pick = [next(p for p in plants if p["i"] == i) for i in want if any(p["i"] == i for p in plants)]
        if not pick:
            sys.exit(f"none of plants {want} in {lib}")
    if not a.plants:      # every type's forms and its shortest and tallest plants first (26 Dec), then a spread
        pick = coverage_pick(plants, rng)
    while not a.plants and len(pick) < min(a.n, len(plants)):
        ts = sorted(by_type, key=str)
        pool = by_type[ts[k % len(ts)]]
        rest = [p for p in pool if p not in pick]
        if rest:
            pick.append(rest[int(rng.integers(len(rest)))])
        k += 1
    entries = [{"kind": "library", "plant": p, "expect": None} for p in pick]
    if a.tests:
        mid = middle_plant(card, plants, fd.SAMPLED)
        entries.append({"kind": "test_middle", "plant": mid, "expect": "pass"})
        for t in push_traits(card, fd.SAMPLED)[:max(0, a.tests - 1)]:
            r = real_range(card, t, mid["group"])
            if not r:
                continue
            q = json.loads(json.dumps(mid))
            q["targets"][t] = r[1] * 2.5 if r[1] > 0 else r[1] + 2.5 * (r[1] - r[0])
            entries.append({"kind": "test_pushed", "plant": q, "expect": "fail", "pushed": t})
    if ages:      # 28 Dec: each plant is reviewed one by one at a stage of its own, in groups (see review_stages)
        for e, b in zip(entries, review_stages(entries, ages)):
            e["stage"] = b
    order = rng.permutation(len(entries))
    out.mkdir(parents=True, exist_ok=True)
    rows, made, at = [], [], {}
    for e_i in order:   # build every plant first: the side views share one frame, so the row view is at one scale
        p = entries[e_i]["plant"]
        q = {"group": p["group"], "targets": p["targets"], "forms": p.get("forms"), "card_rows": p["card_rows"]}
        made.append(bld.plant_record(fd, link, q, p["i"], p["seed"], variant(p), age(p)))
        b = entries[e_i].get("stage")
        if b is not None and b != max(ages):     # the same plant at its review stage (the knob of its last stage)
            k = made[-1][0]["height_knob"][fd.HEIGHT_KNOB["parameter"]]
            at[e_i] = bld.build_at(fd, link, q, p["seed"], variant(p), ages[b], k)
    frame = side_frame(fd, max(top_of(b) for _, b in made))
    frames = {b: stage_frame(max(top_of(at[i][1]) for i in at if entries[i]["stage"] == b))   # one scale per stage
              for b in {entries[i]["stage"] for i in at}}
    for lab_i, e_i in enumerate(order):
        e = entries[e_i]
        label = chr(ord("A") + lab_i)
        p = e["plant"]
        rec, built = made[lab_i]
        bld.render(built, out / f"{label}_side.png", height_m=frame, size=REVIEW_SIDE)
        render_top(built, out / f"{label}_top.png", frame, size=REVIEW_TOP)
        if rec["extra"].get("close_up"):
            bld.render(built, out / f"{label}_close.png", look=rec["extra"]["close_up"],
                       distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45), size=REVIEW_CLOSE)
        res = compare(card, rec, link, p["group"], sharpest_turn(built, link))
        try:              # last: it deletes the rest of the plant
            render_shoot(built, link, out / f"{label}_shoot.png", frame)
        except Exception as ex:
            print(f"{label}: no main-shoot view ({ex})", flush=True)
        row = {"label": label, "kind": e["kind"], "expect": e["expect"], "plant": p["i"], "plant_type": p["group"],
               "forms": p.get("forms") or {}, "measured": rec["measured"], "outside": res["outside"],
               "faults": res["faults"]}
        if e.get("stage") is not None:      # reviewed one by one at this stage: its views there, judged against it
            row.update(stage=e["stage"], age=ages[e["stage"]], measured_last=rec["measured"])
            if e_i in at:
                st, bt = at[e_i]
                v, fr = f"{label}_s{e['stage']}", frames[e["stage"]]
                bld.render(bt, out / f"{v}_side.png", height_m=fr, size=REVIEW_SIDE)
                render_top(bt, out / f"{v}_top.png", fr, size=REVIEW_TOP)
                if st["extra"].get("close_up"):
                    bld.render(bt, out / f"{v}_close.png", look=st["extra"]["close_up"],
                               distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45), size=REVIEW_CLOSE)
                sres = compare_stages(full, {"forms": p.get("forms"), "stages": {str(e["stage"]): st}}, link,
                                      p["group"], {e["stage"]: sharpest_turn(bt, link)})
                try:
                    render_shoot(bt, link, out / f"{v}_shoot.png", fr)
                except Exception as ex:
                    print(f"{v}: no main-shoot view ({ex})", flush=True)
                row.update(views=v, measured=st["measured"], outside=sres["outside"], faults=sres["faults"])
                res = sres
        if e.get("pushed"):
            row["pushed"] = e["pushed"]
            row["valid"] = any(o["trait"] == e["pushed"] for o in res["outside"])   # the push reached the plant
        rows.append(row)
        print(f"{label}: {e['kind']} plant {p['i']}" + (f" ({e['pushed']} pushed)" if e.get("pushed") else "")
              + (f" at BBCH {e['stage']}" if e.get("stage") is not None else ""), flush=True)
    units = {t: next((r.get("unit") for r in core.trait_rows(card, t) if r.get("unit")), "") for r in rows for t in r["measured"]}
    strips = review_strips(fd, link, full, entries, ages, out, variant, a.strips) if ages else []
    (out / "set.json").write_text(json.dumps({"library": man["library"], "units": units, "plants": rows,
                                              **({"stages": ages, "strips": strips} if ages else {})}, indent=1))
    print(out / "set.json")


STRIPS = int(os.environ.get("REVIEW_STRIPS", "4"))   # plants a staged review shows at every stage
GROUP = 3            # plants reviewed one by one at the same stage (the "in a row" view compares them at one scale)


def review_stages(entries: list[dict], ages: dict, group: int = GROUP) -> list[int]:
    """The stage each review-set plant is reviewed at one by one (28 Dec: not only the last stage). The library
    plants are spread over a few stages, evenly from the first to the last, `group` plants each (so the row view
    has neighbours at the same stage); the hidden test plants go over the same stages in turn, so the reviewer is
    checked at early stages too."""
    st = sorted(ages)
    lib = [e for e in entries if e["kind"] == "library"]
    k = max(1, min(len(st), round(len(lib) / group)))
    pick = sorted({st[round(j * (len(st) - 1) / (k - 1))] for j in range(k)}) if k > 1 else [st[-1]]
    out, n_lib, n_test = [], 0, 0
    for e in entries:
        if e["kind"] == "library":
            # the first plants (every type's forms, its shortest and tallest: coverage_pick) at the last stage
            out.append(pick[len(pick) - 1 - min(len(pick) - 1, n_lib * len(pick) // max(1, len(lib)))]); n_lib += 1
        else:
            out.append(pick[(len(pick) - 1 - n_test) % len(pick)]); n_test += 1   # the middle plant at the last
    return out


def strip_plants(entries: list[dict], k: int = STRIPS) -> list[dict]:
    """The review set's plants shown at every stage: one library plant of each plant type, the hidden middle test
    plant, then more library plants, k in all (pushed test plants never: they are out of range on purpose)."""
    lib = [e for e in entries if e["kind"] == "library"]
    out, types = [], []
    for e in lib:
        if e["plant"]["group"] not in types:
            types.append(e["plant"]["group"]); out.append(e)
    out += [e for e in entries if e["kind"] == "test_middle"]
    out += [e for e in lib if e not in out]
    return out[:k]


def review_strips(fd, link: dict, card: dict, entries: list[dict], ages: dict, out: Path, variant, k: int = STRIPS
                  ) -> list[dict]:
    """A few plants of the review set grown through every stage (build.stage_records), each stage from the side
    (S<n>_side_s<bbch>.png, framed on the plant at that stage, so a seedling fills its picture; its height is given)
    and its close-up when it has one; each stage compared with the card as it is at that stage."""
    import build as bld
    strips = []
    for n, e in enumerate(strip_plants(entries, k), 1):
        p, label, shots, turns = e["plant"], f"S{n}", {}, {}

        def seen(b, built, extra):
            turns[b] = sharpest_turn(built, link)
            top = top_of(built)
            side = out / f"{label}_side_s{b}.png"
            bld.render(built, side, height_m=stage_frame(top), size=REVIEW_SIDE)
            shot = {"side": side.name, "height_m": round(top, 3)}
            if (extra or {}).get("close_up"):
                bld.render(built, out / f"{label}_close_s{b}.png", look=extra["close_up"],
                           distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45), size=REVIEW_CLOSE)
                shot["close"] = f"{label}_close_s{b}.png"
            shots[b] = shot
        rec = bld.stage_records(fd, link, {"group": p["group"], "targets": p["targets"], "forms": p.get("forms"),
                                           "card_rows": p["card_rows"]}, p["i"], p["seed"], variant(p), ages,
                                on_built=seen)
        res = compare_stages(card, rec, link, p["group"], turns)
        strips.append({"label": label, "kind": e["kind"], "plant": p["i"], "plant_type": p["group"],
                       "forms": p.get("forms") or {}, "stage_kept": res["stage_kept"],
                       "stages": {str(b): {"age": ages[b], **shots[b],
                                           "measured": rec["stages"][str(b)]["measured"],
                                           "outside": [o for o in res["outside"] if o["stage"] == b],
                                           "faults": [q for q in res["faults"] if q.startswith(f"BBCH {b}:")]}
                                  for b in sorted(ages)}})
        print(f"{label}: plant {p['i']} at BBCH {', '.join(map(str, sorted(ages)))}", flush=True)
    return strips


def stale_inputs(lib: Path) -> list[str]:
    """The input files (build file, card, ...) changed since the library was assembled (its manifest; else its last
    batch): the session ended on an edit no batch has grown yet, or an earlier build file was put back and no batch
    was grown from it with today's card (20 Dec: the best round's file came back, its batches predated a card fix, and
    the library stayed the worse round's). Empty when the library is current (or has no batches)."""
    files = batch_files(lib.resolve())
    if not files:
        return []
    man = lib / "manifest.yaml"
    inputs = (yaml.safe_load(man.read_text()) or {}).get("inputs") if man.is_file() else None
    inputs = inputs or read_batch(files[-1])[0]["inputs"]
    return [v["path"] for k, v in inputs.items() if (ROOT / v["path"]).is_file()
            and core.sha256(ROOT / v["path"]) != v["sha256"]]


def growing(lib: Path) -> list[int]:
    """Process ids of other `batch.py grow` runs into this library (a session's batch job can outlive the session;
    18 Dec: fix 1 ended with its batch still growing and finish started a second one, both writing the same bNN)."""
    lib, out = lib.resolve(), []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        a = [x.decode(errors="replace") for x in args if x]
        if int(d.name) == os.getpid() or not any(x.endswith("batch.py") for x in a) or "grow" not in a:
            continue
        cwd = d / "cwd"
        try:
            base = Path(os.readlink(cwd))
        except OSError:
            base = ROOT
        if any((base / x).resolve() == lib for x in a if "/" in x):
            out.append(int(d.name))
    return out


def cmd_finish(a) -> None:
    """Finish the build: if the build file or card changed after the last batch, grow one batch of each plant type
    from the files as they are now (the builder's last edit, untested by a batch), so the library and its check
    describe the code the session ended with. Grown by the launcher, not the agent (built_by says so)."""
    lib = a.library.resolve()
    t0 = time.time()
    while running := growing(lib):   # a batch the session started may still be growing: it counts, wait for it
        if time.time() - t0 > a.wait:
            sys.exit(f"finish: batches still growing on {lib.name} after {a.wait} s (pids {running}); not finished")
        time.sleep(20)
    changed = stale_inputs(lib)
    if not changed:
        print(f"finish: {lib.name}: the library is current (no input changed since the last batch)")
        return
    link_dir = (ROOT / read_batch(batch_files(lib)[-1])[0]["inputs"]["foundation"]["path"]).parent
    types = list(_cards().plant_types(load_card(ROOT / read_batch(batch_files(lib)[-1])[0]["inputs"]["card"]["path"])))
    print(f"finish: changed since the last batch: {', '.join(changed)}; growing {a.n} plants of each type "
          f"{types or ['(no types)']} from the files as they are now", flush=True)
    for t in types or [None]:
        cmd_grow(argparse.Namespace(link_dir=link_dir, library=lib, type=t, n=a.n, seed=None, wide=False, age=None,
                                    stages=None, built_by="launcher: finish (the builder's last edit)", no_render=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grow")
    g.add_argument("link_dir", type=Path)
    g.add_argument("library", type=Path)
    g.add_argument("--type", help="the plant type (one of the card's plant_types)")
    g.add_argument("--n", type=int, default=150)
    g.add_argument("--seed", type=int, help="default: the batch number")
    g.add_argument("--wide", action="store_true", help="sample wide even when the type has kept plants (no aim)")
    g.add_argument("--age", type=float)
    g.add_argument("--stages", default=None, help="BBCH stages to grow each plant through (e.g. 1-9; default "
                                                  "LIBRARY_STAGES; none: one age)")
    g.add_argument("--built-by", default="builder agent")
    g.add_argument("--no-render", action="store_true")
    r = sub.add_parser("review-set")
    r.add_argument("library", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--n", type=int, default=6)
    r.add_argument("--tests", type=int, default=3, help="hidden test plants: 1 from the middle + pushed copies")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--plants", default=None, help="these plant ids, comma-separated, instead of a spread")
    r.add_argument("--strips", type=int, default=STRIPS, help="a staged library: plants shown at every stage")
    c = sub.add_parser("coverage")
    c.add_argument("library", type=Path)
    s_ = sub.add_parser("assemble", help="rewrite the library from the batches grown from the input files as they are now")
    s_.add_argument("library", type=Path)
    f_ = sub.add_parser("finish", help="grow one batch per plant type if an input changed since the last batch")
    f_.add_argument("library", type=Path)
    f_.add_argument("--n", type=int, default=100)
    f_.add_argument("--wait", type=int, default=7200, help="seconds to wait for batches still growing (default 2 h)")
    a = ap.parse_args()
    if a.cmd == "grow":
        cmd_grow(a)
    elif a.cmd == "review-set":
        cmd_review_set(a)
    elif a.cmd == "finish":
        cmd_finish(a)
    elif a.cmd == "assemble":
        man = assemble(a.library, now=True)
        print(f"{man['library']}: {man['plants']['count']} plants from batches {', '.join(b['id'] for b in man['batches'])}")
    else:
        print(json.dumps(summary(a.library), indent=1))


if __name__ == "__main__":
    main()
