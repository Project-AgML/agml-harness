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
Warnings: measured values outside the card's range; large target-vs-measured misses (listed, so outliers stay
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
    if rebuild and not err:
        err += rebuild_errors(man, plants, spread(len(plants), rebuild))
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
