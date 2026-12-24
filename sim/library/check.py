"""Validate crop libraries from their manifests, without Helios (main environment).

    uv run python sim/library/check.py library/            # every manifest.yaml below
    uv run python sim/library/check.py library/poaceae/triticum_aestivum/v2
    uv run python sim/library/check.py --latest runs/<id>/library/   # only each crop's latest version is judged

Errors (exit 1):
- an input file (card, link, foundation, prototypes, shared code, builder) no longer hashes as recorded
- plants.jsonl does not match its recorded hash or count
- the trait targets do not re-sample from the card and seed in the manifest (sampling is pure, so this checks it
  without building anything)
- a plant lacks a trait the link marks settable for this variant (status parameter or build)
- with --rebuild K (needs Helios: sim/.venv-helios): K plants, spread over the library, rebuilt from the recorded
  inputs do not come out the same as their stored records. Hashes alone can be rewritten by whoever can write the
  library; a rebuild cannot be faked that way.
- (libraries built from a LINK foundation) the card's architecture rows do not hold on the built plants: where each
  organ sits, which way it points, how it bends, what the main stem ends in, absent organs; no organ below ground or
  inside the main stem (more than VIOLATING of the plants wrong, as PlantWeaver's population check)
- (cards for a library) a build size of the card's growth form (agml_agent.cards.BUILD_TRAITS) that the card gives
  but the plants do not set and measure, or that more than BUILD_FAR of the plants miss by more than BUILD_MISS
Warnings: measured values outside the card's range; architecture rows that cannot be checked (organ not recorded); large target-vs-measured misses (listed, so outliers stay
visible); a build from an uncommitted tree. All plants: build.py rebuild.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import library_core as core  # noqa: E402

ROOT = core.ROOT
MISS = 0.10   # relative target-vs-measured miss that is listed as a warning
SETTABLE = {"parameter", "build"}
VIOLATING = 0.05     # share of plants that may break an architecture row before it is an error
# direction of an organ's base->tip axis, in degrees above horizontal (the card format's table, with 10-15 degrees slack
# for a measured mesh)
DIRECTION_DEG = {"erect": (50, 90), "ascending": (5, 75), "horizontal": (-30, 30), "descending": (-75, -5),
                 "pendulous": (-90, -45)}
BELOW = -0.05        # m: lowest point allowed for an organ above ground (Helios's grass stems start 2.5 cm down)
INSIDE = 0.25        # share of an organ's points inside the main stem that is an error...
INSIDE_MIN_LENGTH = 0.02   # ... for organs at least this long (Helios's grass petioles are 1 mm, inside the sheath)


def _near(a, b, tol) -> bool:
    return a is not None and b is not None and sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 <= tol


def row_problems(r: dict, st: dict) -> list[str]:
    """What is wrong with one architecture row on one plant's structure record, one entry per aspect (place,
    direction, posture, hanging beside the stem, what the axis ends in); "unchecked: ..." for an aspect the plant does
    not record what it needs for. Empty when the row holds."""
    org = st.get("organs") or {}
    x = org.get(r.get("organ")) or {"count": 0}
    if r.get("absent"):
        return [f"has {x['count']} {r['organ']} (card: absent)"] if x["count"] else []
    if not x["count"]:
        return [f"unchecked: no {r.get('organ')} recorded"]
    out = []
    if r.get("position") in ("top", "base"):
        y = org.get(r.get("attached_to")) if r.get("attached_to") != "plant" else {
            "count": 1, "top_z": max(o["top_z"] for o in org.values() if o.get("count")),
            "bottom_z": min(o["bottom_z"] for o in org.values() if o.get("count"))}
        if not y or not y.get("count"):
            out.append(f"unchecked: no {r.get('attached_to')} recorded")
        elif y["count"] > 1 and x["count"] > 1:
            # positions are pooled over all parents (e.g. 180 spikelets up 6 ears): the pooled spans cannot say
            # whether each glume sits at the base of its own spikelet
            out.append(f"unchecked: {r['organ']} position, pooled over {y['count']} {r['attached_to']}")
        else:
            span = y["top_z"] - y["bottom_z"]
            if r["position"] == "top" and x["base_z_med"] < y["top_z"] - 0.25 * span:
                out.append(f"{r['organ']} base at {x['base_z_med']:.2f} m, below the top quarter of "
                           f"{r['attached_to']} ({y['bottom_z']:.2f}-{y['top_z']:.2f} m)")
            if r["position"] == "base" and x["base_z_med"] > y["bottom_z"] + 0.25 * span:
                out.append(f"{r['organ']} base at {x['base_z_med']:.2f} m, above the bottom quarter of "
                           f"{r['attached_to']} ({y['bottom_z']:.2f}-{y['top_z']:.2f} m)")
    if r.get("direction") in DIRECTION_DEG:
        lo, hi = DIRECTION_DEG[r["direction"]]
        if not lo <= x["angle_med"] <= hi:
            out.append(f"{r['organ']} points {x['angle_med']:.0f} deg from horizontal (card: {r['direction']}, {lo} to {hi})")
    post = r.get("posture")
    if post == "erect" and x["angle_med"] < DIRECTION_DEG["erect"][0]:
        out.append(f"{r['organ']} points {x['angle_med']:.0f} deg from horizontal (card: posture erect)")
    if post == "nodding" and x["angle_med"] > -10:
        out.append(f"{r['organ']} tip is not below its base ({x['angle_med']:.0f} deg; card: posture nodding)")
    if post == "arching" and x["arch_med"] < 0.1:
        out.append(f"{r['organ']} does not arch (its highest point is only {x['arch_med']:.2f} of its length above its ends)")
    if (r.get("direction") == "pendulous" or post == "nodding") and r.get("organ") != st.get("axis") \
            and x["beside_med"] <= 0:
        out.append(f"{r['organ']} hangs inside or around the main stem (its centre is {-x['beside_med']:.2f} m inside "
                   "the stem surface), not beside it")
    end = r.get("ends_in")
    if end and end != "dormant":
        z = org.get(end) or {"count": 0}
        if not z["count"]:
            out.append(f"unchecked: no {end} recorded")
        else:
            # the axis's tip; z starts there, or at the tip of an organ that starts there (a peduncle between them)
            tol = lambda o: 0.15 * o["length_med"] + 0.05
            ends = x.get("tips") or [x.get("top_xyz")]
            starts = lambda o, pts, t: any(_near(b, p, t) for b in o.get("bases", []) for p in pts)
            via = [o for o in org.values() if o.get("count") and o is not x and o is not z and starts(o, ends, tol(x))]
            if not starts(z, ends, tol(x)) and not any(starts(z, o.get("tips", []), tol(o)) for o in via):
                out.append(f"{r['organ']} does not end in {end} (no {end} starts at its tip {ends[0]})")
    return out


def general_problems(st: dict) -> list[str]:
    """Problems on any plant, whatever the card says: an organ below ground, an organ inside the main stem."""
    out = []
    for name, o in (st.get("organs") or {}).items():
        if not o.get("count"):
            continue
        if name not in core.BELOW_GROUND and o["bottom_z"] < BELOW:
            out.append(f"{name} goes {-o['bottom_z']:.2f} m below ground")
        if name != st.get("axis") and o["length_med"] >= INSIDE_MIN_LENGTH and o["inside_share"] > INSIDE:
            out.append(f"{name}: {o['inside_share']:.0%} of it is inside the main stem ({st.get('axis')})")
    return out


def architecture_check(card: dict, plants: list[dict], link: dict | None = None) -> tuple[list[str], list[str]]:
    """The card's architecture rows (and the general rules) on every plant that records its structure. A row is an
    error when more than VIOLATING of the plants it applies to (its group, or all) break it, and when it cannot be
    checked because an organ it names is not recorded: every organ is built and recorded (tagged part=<organ>, or a
    Helios organ named in LINK `organs`), or declared in LINK `not_built` with the reason, which the verdict lists.
    Before 12 Dec an unchecked row was a warning, and both Qwen libraries passed with most rows untested."""
    plants = [p for p in plants if p.get("structure")]
    if not plants:
        return [], []
    err, warn = [], []
    for p in plants:
        if p["structure"].get("error"):
            return [f"plant {p['i']}: {p['structure']['error']}"], []
    link = link or {}
    not_built, nb_errs = core.organs_not_drawn(link)
    err += nb_errs
    card_organs = set(card.get("organs") or {})
    axis = plants[0]["structure"].get("axis")
    if card_organs and axis not in card_organs:
        err.append(f"the main stem {axis!r} is not an organ of the card: set LINK axis to the card organ that is the "
                   f"main stem (one of {sorted(card_organs)})")
    for organ in sorted(not_built):
        if organ not in card_organs:
            err.append(f"LINK not_built: {organ!r} is not an organ of the card")
        has = [p["i"] for p in plants if ((p["structure"].get("organs") or {}).get(organ) or {}).get("count")]
        if has:
            err.append(f"LINK not_built: {organ} is declared not built but is recorded on plants {has[:10]}")
        part = not_built[organ]["drawn_as"]
        if part and (part not in card_organs or part in not_built):
            err.append(f"LINK not_built.{organ}: drawn_as {part!r} is not a card organ the plants are built with")
    drawn_as = {o: v for o, v in not_built.items() if v["drawn_as"]}
    absent = {o: v for o, v in not_built.items() if not v["drawn_as"]}
    if drawn_as:
        warn.append("drawn as part of another organ (LINK not_built): "
                    + "; ".join(f"{o} as part of {v['drawn_as']}: {v['why']}" for o, v in sorted(drawn_as.items())))
    if absent:
        warn.append("not drawn at all (LINK not_built): "
                    + "; ".join(f"{o}: {v['why']}" for o, v in sorted(absent.items())))
    checks = [(f"architecture row {r.get('organ')} ({', '.join(f'{k} {r[k]}' for k in ('absent', 'attached_to', 'position', 'direction', 'posture', 'ends_in') if r.get(k))})",
               r) for r in card.get("architecture") or [] if isinstance(r, dict)]
    for label, r in checks:
        mine = [p for p in plants if not r.get("group") or p.get("group") == r["group"]]
        probs = [(p["i"], row_problems(r, p["structure"])) for p in mine]
        unchecked = sorted({q[11:] for _, qs in probs for q in qs if q.startswith("unchecked")})
        bad = [(i, real[0]) for i, qs in probs if (real := [q for q in qs if not q.startswith("unchecked")])]
        missing = sorted({u.split(" ")[1] for u in unchecked if u.startswith("no ")})
        undeclared = [m for m in missing if m not in not_built]
        if undeclared:
            err.append(f"{label}: not checked, no {', '.join(undeclared)} recorded (tag the parts part=<organ>, map a "
                       f"Helios organ to it in LINK organs, or declare it in LINK not_built with the reason)")
        if mine and len(bad) > VIOLATING * len(mine):
            err.append(f"{label}: wrong on {len(bad)} of {len(mine)} plants, e.g. plant {bad[0][0]}: {bad[0][1]}")
    gen: dict = {}
    for p in plants:
        for q in general_problems(p["structure"]):
            gen.setdefault(q.split(" ")[0].rstrip(":"), []).append((p["i"], q))
    for name, items in gen.items():
        if len(items) > VIOLATING * len(plants):
            err.append(f"{name}: wrong on {len(items)} of {len(plants)} plants, e.g. plant {items[0][0]}: {items[0][1]}")
    return err, warn


def link_status(link: dict, variant: str) -> dict:
    """Each trait's link entry for a variant: the base entry, overridden by the variant's block if it has one."""
    out = {t: dict(v) for t, v in (link.get("traits") or {}).items()}
    for t, v in (link.get(variant) or {}).items():
        out[t] = {**out.get(t, {}), **v}
        if "measure" in v or "status" in v:
            out[t].pop("measured_as", None)
    return out


def value(plant: dict, trait: str, entry: dict):
    if trait in plant["measured"]:
        return plant["measured"][trait]
    return plant.get("extra", {}).get(entry.get("measured_as", "")) if entry.get("measured_as") else None


def spread(n: int, k: int) -> list[int]:
    """k plant indices spread evenly over 0..n-1 (first and last included)."""
    k = min(k, n)
    if k <= 0:
        return []
    if k == 1:
        return [0]
    return sorted({round(j * (n - 1) / (k - 1)) for j in range(k)})


def rebuild_errors(man: dict, stored: list[dict], which: list[int], bld=None) -> list[str]:
    """Rebuild the plants `which` from the manifest's inputs and compare them with their stored records."""
    if bld is None:
        import build as bld  # Helios: only imported when a rebuild is asked for
    link_dir = core.link_dir_of(man, ROOT)
    fd = core.load_foundation(link_dir)
    link = core.read_link(link_dir)
    card = yaml.safe_load((ROOT / man["inputs"]["card"]["path"]).read_text())
    plants = bld.plants_from(man, fd, card)
    err = []
    for i in which:
        rec, _ = bld.plant_record(fd, link, plants[i], i, man["sampling"]["seed"] * 1000 + i, man["variant"],
                                  man["build"]["age_days"])
        d = bld.differences(stored[i], rec)
        if d:
            err.append(f"plant {i} does not rebuild to its stored record ({len(d)} differences, first: {'; '.join(d[:3])})")
    return err


def check(lib: Path, rebuild: int = 0) -> tuple[list[str], list[str]]:
    err, warn = [], []
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    if man.get("kind") == "batches":   # grown in batches (batch.py): its own checks
        import batch
        return batch.check_library(lib, rebuild)
    for k, v in man["inputs"].items():
        f = ROOT / v["path"]
        if not f.exists():
            err.append(f"input {k} missing: {v['path']}")
        elif core.sha256(f) != v["sha256"]:
            err.append(f"input {k} changed since the build: {v['path']}")
    pf = lib / man["plants"]["file"]
    if core.sha256(pf) != man["plants"]["sha256"]:
        err.append("plants.jsonl does not match its recorded hash")
    plants = [json.loads(x) for x in pf.read_text().splitlines() if x.strip()]
    if len(plants) != man["plants"]["count"]:
        err.append(f"{len(plants)} plants, manifest says {man['plants']['count']}")
    if man["git"].get("dirty"):
        warn.append(f"built from an uncommitted tree (commit {man['git']['commit'][:7]}); the input hashes are the record")
    if err:
        return err, warn

    card = yaml.safe_load((ROOT / man["inputs"]["card"]["path"]).read_text())
    link = core.read_link(core.link_dir_of(man, ROOT))
    smp = man["sampling"]
    again = core.card_targets(card, smp["n"], smp["seed"], smp["sampled"], smp["groups"])
    for p, q in zip(plants, again):
        if p["group"] != q["group"] or any(abs(p["targets"][t] - q["targets"][t]) > 1e-12 for t in q["targets"]):
            err.append(f"plant {p['i']}: targets do not re-sample from the card and seed")
    status = link_status(link, man["variant"])
    for trait, entry in status.items():
        if entry.get("status") not in SETTABLE:
            continue
        missing = [p["i"] for p in plants if value(p, trait, entry) is None]
        if missing:
            err.append(f"{trait} ({entry['status']}) not measured on plants {missing[:10]}")
            continue
        if entry.get("measured_as"):
            continue  # not the card's quantity (e.g. ear with awns), so no range or target comparison
        rows = core.trait_rows(card, trait)
        if rows:
            lo, hi = min(r["min"] for r in rows), max(r["max"] for r in rows)
            out = [p["i"] for p in plants if not lo <= value(p, trait, entry) <= hi]
            if out:
                warn.append(f"{trait}: plants {out[:10]} outside the card's range {lo:g}-{hi:g}")
        far = [(p["i"], round(value(p, trait, entry) / p["targets"][trait] - 1, 3)) for p in plants
               if p["targets"].get(trait) and abs(value(p, trait, entry) / p["targets"][trait] - 1) > MISS]
        if far:
            warn.append(f"{trait}: {len(far)} plants miss their target by more than {MISS:.0%}: {far[:6]}")
    e, w = build_size_errors(card, plants, status)
    err += e; warn += w
    a_err, a_warn = architecture_check(card, plants, link)
    err += a_err; warn += a_warn
    if rebuild and not err:
        err += rebuild_errors(man, plants, spread(len(plants), rebuild))
    return err, warn


BUILD_MISS, BUILD_FAR = 0.25, 0.2


def build_size_errors(card: dict, plants: list[dict], status: dict) -> tuple[list[str], list[str]]:
    """The sizes the plant is built from (its growth form's BUILD_TRAITS that the card gives): (errors, warnings).
    How each is reached is the builder's choice: a Helios parameter, its own geometry, or none (LINK `fixed` with a
    reason, when nothing it can build varies it) is a warning, not an error. A size the build says it sets must be
    measured on every plant and mostly hit its target: the plant's shape rests on it."""
    if str(ROOT / "src") not in sys.path:          # check.py runs in the Helios environment too; cards.py needs yaml only
        sys.path.insert(0, str(ROOT / "src"))
    from agml_agent.cards import BUILD_TRAITS
    err, warn = [], []
    given = {v.get("trait") for v in card.get("traits") or []}
    for trait in BUILD_TRAITS.get((card.get("identity") or {}).get("form"), []):
        if trait not in given:
            continue
        entry = status.get(trait) or {}
        if entry.get("status") not in SETTABLE:
            why = entry.get("reason") or entry.get("parameter") or entry.get("why")
            (warn if why else err).append(
                f"build size {trait}: the card gives it but LINK does not set it (status {entry.get('status')!r}"
                + (f": {why})" if why else "; say why in LINK, e.g. a `reason`)"))
            continue
        vals = [(p, value(p, trait, entry)) for p in plants]
        far = [p["i"] for p, v in vals if v is not None and p["targets"].get(trait)
               and abs(v / p["targets"][trait] - 1) > BUILD_MISS]
        if len(far) > BUILD_FAR * len(plants):
            err.append(f"build size {trait}: {len(far)} of {len(plants)} plants miss their target by more than "
                       f"{BUILD_MISS:.0%} (e.g. plants {far[:6]})")
    return err, warn


def latest_only(libs: list[Path]) -> tuple[list[Path], list[Path]]:
    """Each crop's latest version (v1 < v1b < v2), and the earlier versions it supersedes."""
    by: dict = {}
    for lib in libs:
        by.setdefault(lib.parent, []).append(lib)
    keep, old = [], []
    for vs in by.values():
        vs = sorted(vs, key=lambda p: core.version_key(p.name))
        keep.append(vs[-1]); old += vs[:-1]
    return sorted(keep), sorted(old)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--rebuild", type=int, default=0, metavar="K",
                    help="also rebuild K plants spread over each library and compare them (needs Helios)")
    ap.add_argument("--latest", action="store_true",
                    help="judge only each crop's latest version; earlier versions are listed as superseded")
    a = ap.parse_args()
    libs = sorted({m.parent for p in a.paths for m in ([p / "manifest.yaml"] if (p / "manifest.yaml").exists()
                                                       else p.rglob("manifest.yaml"))})
    if not libs:
        sys.exit("no manifest.yaml found")
    if a.latest:
        libs, old = latest_only(libs)
        for lib in old:
            print(f"{lib}: superseded (not judged)")
    bad = 0
    for lib in libs:
        err, warn = check(lib, a.rebuild)
        bad += bool(err)
        print(f"{lib}: {'FAIL' if err else 'ok'}")
        for e in err:
            print(f"  error: {e}")
        for w in warn:
            print(f"  warning: {w}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
