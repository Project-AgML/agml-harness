"""Save edited plants into a custom library version (29 Dec, user: "the library gets updated with a new version ...
the user has control over to replace the same custom library or create a new version"; the original is never changed).

    sim/.venv-helios/bin/python viewer/helios/save_version.py SAVE_DIR

Started as a Helios job by the viewer (viewer/src/agml_viewer/versions.py), which wrote SAVE_DIR/version.json: the
library saved from, its files' sha256 when the edits were made, the edits (each with its edited record), the custom
library's name, the mode (new: the next version vN; replace: its latest version, kept under replaced/) and the
version's folder.

Each edited plant is rebuilt by the library's own build file at every stage (export_plant.grow: calibrated at the last
stage from its own targets, each stage at its age with the plant's Helios overrides and any change made for that stage
only), measured, compared with the card (notes, not a rejection: the person asked for it) and drawn as the library's
pictures are (side, top, close-up; per stage). The other plants are the library's records as they are, their pictures
linked. The version holds:
  plants.jsonl    every plant, edited ones with their new record (and `edit`: the edit's id and the words asked)
  manifest.yaml   kind custom; origin (the agent-built library it all started from) and batches_from (where its
                  plants' batches are); derived_from (the library saved from, with its files' sha256); inputs (the
                  card and build file, as the origin's); edited {plant: edit id}, over all versions; stages
  coverage.yaml   the real range each trait covers, as batch.py writes it
  changes.yaml    the change log: the library saved from's entries, then this save's (when, who, what was asked,
                  each plant's changes and stages, the card ranges it falls outside)
SAVE_DIR/result.json is written last: {ok, library, version, ...} or {ok: false, error}. Nothing is moved into the
custom library until every edited plant has been built.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "sim/library")]

DERIVED_KEEP = ("i", "batch", "batch_plant", "seed", "group", "forms", "targets", "card_rows", "helios_overrides",
                "stage_overrides")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def pictures_dir(lib: Path) -> Path:
    """Where a library's pictures are (batch.renders_dir): sim/out/<library path>/plants."""
    return ROOT / "sim/out" / lib.resolve().relative_to(ROOT) / "plants"


def link_pictures(src: Path, dest: Path, skip: set[int]) -> int:
    """The library's stored pictures of the plants not in `skip`, linked (hard links; copies across disks)."""
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob("*.png")) if src.is_dir() else []:
        try:
            i = int(f.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if i in skip:
            continue
        try:
            os.link(f, dest / f.name)
        except OSError:
            shutil.copyfile(f, dest / f.name)
        n += 1
    return n


def assemble(v: dict, man: dict, records: list[dict], rebuilt: dict[int, dict], plant_notes: dict[int, list]) \
        -> tuple[list[dict], dict, list[dict]]:
    """The version's records, manifest and change log (no files written): the library saved from's records with the
    rebuilt ones in their place; its manifest made a custom library's; its change log with this save's entry."""
    src = v.get("recorded_source") or v["source"]     # a workspace copy is read; what it was copied from is recorded
    out = [rebuilt.get(r["i"], r) for r in records]
    origin = man.get("origin") or {"library": src, "kind": man.get("kind"), "built_by": man.get("built_by")}
    edited = {**{int(k): e for k, e in (man.get("edited") or {}).items()},
              **{e["plant"]: e["edit"] for e in v["edits"]}}
    new = {"library": v["target"], "kind": "custom", "name": v["name"], "version": v["version"],
           "built_by": "the viewer, from edits a person asked for (viewer/helios/save_version.py)",
           "origin": origin,
           "batches_from": man.get("batches_from") or src,
           "derived_from": {"library": src, **v["source_files"]},
           "inputs": man["inputs"],
           "edited": dict(sorted(edited.items())),
           **({"stages": man["stages"]} if man.get("stages") else {}),
           **({"variant": man["variant"], "build": man["build"]} if man.get("variant") else {}),
           "renders": {"stored": False, "cache": rel(ROOT / "sim/out" / v["target"])},
           "not_drawn": man.get("not_drawn")}
    entry = {"version": v["version"], "mode": v["mode"], "saved": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "by": v["by"], "asked": v["asked"], "from": src,
             **({"replaced": f"v{v['version']} as it was (kept in {v['replaced_to']})"} if v["mode"] == "replace"
                else {}),
             "plants": [{"plant": e["plant"], "edit": e["edit"], "asked": e["asked"], "changes": e["changes"],
                         "stages": e.get("stages") or "all", **({"notes": plant_notes[e["plant"]]}
                                                                 if plant_notes.get(e["plant"]) else {})}
                        for e in v["edits"]]}
    return out, new, [*v.get("source_changes", []), entry]


def write_version(work: Path, records: list[dict], man: dict, changes: list[dict], cov: dict | None) -> None:
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "plants.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    man = {**man, "plants": {"file": "plants.jsonl", "count": len(records), "sha256": sha256(work / "plants.jsonl")}}
    if cov is not None:
        (work / "coverage.yaml").write_text("# real range of each measured trait, and the part the plants reach\n"
                                            + yaml.safe_dump(cov, sort_keys=False, width=120))
        man["coverage"] = {t: {"kept": c.get("kept"), "mean_spanned": c.get("mean_spanned")} for t, c in cov.items()
                           if isinstance(c, dict) and "kept" in c}
    (work / "changes.yaml").write_text("# what changed in this custom library, version by version\n"
                                       + yaml.safe_dump({"changes": changes}, sort_keys=False, width=120))
    (work / "manifest.yaml").write_text(
        f"# Custom library version made in the viewer from {man['derived_from']['library']}; the library it came from\n"
        "# is never changed. Its plants rebuild with viewer/helios/export_plant.py (edited plants carry their changes).\n"
        + yaml.safe_dump(man, sort_keys=False, width=120))


def move_in(v: dict, work: Path, pics: Path) -> None:
    """The built version into the custom library: a new version's folder, or in place of the latest (moved to
    replaced/ with its pictures)."""
    target, tpics = ROOT / v["target"], ROOT / "sim/out" / v["target"] / "plants"
    if v["mode"] == "new":
        if target.exists():
            raise RuntimeError(f"{v['target']} exists already (saved meanwhile?): nothing moved")
    else:
        if not (target / "manifest.yaml").is_file():
            raise RuntimeError(f"{v['target']} to replace is gone: nothing moved")
        old = ROOT / v["replaced_to"]
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(target), str(old))
        if tpics.is_dir():
            (ROOT / "sim/out" / v["replaced_to"]).mkdir(parents=True, exist_ok=True)
            shutil.move(str(tpics), str(ROOT / "sim/out" / v["replaced_to"] / "plants"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(work), str(target))
    tpics.parent.mkdir(parents=True, exist_ok=True)
    if tpics.exists():
        shutil.rmtree(tpics)
    shutil.move(str(pics), str(tpics))


class Helios:
    """What needs Helios: the build file, the card and the rebuild of one edited plant with its pictures."""

    def __init__(self, man: dict, src: Path):
        import export_plant as ex
        import library_core as core
        import batch
        self.ex, self.batch, self.man, self.src = ex, batch, man, src
        link_dir = core.link_dir_of(man)
        self.fd, self.link = core.load_foundation(link_dir), core.read_link(link_dir)
        self.full = batch.load_card(ROOT / man["inputs"]["card"]["path"])
        self.hook = ex.ShootHook()
        self.hook.install()

    def plant(self, stored: dict, rec: dict, pics: Path) -> tuple[dict, list[str]]:
        """One edited plant rebuilt at every stage, drawn into `pics`: its new record and the card's notes."""
        import build as bld
        ex, batch, fd = self.ex, self.batch, self.fd
        kind, age, index = ex.growth(self.src, self.man, stored)
        staged = bool(self.man.get("stages"))
        ages = ex.stage_ages(self.man, age)
        last, i, turns = max(ages), rec["i"], {}

        def seen(b, built, extra):
            turns[b] = batch.sharpest_turn(built, self.link)
            s = f"_s{b}" if staged else ""
            frame = batch.side_frame(fd, batch.top_of(built))
            bld.render(built, pics / f"plant_{i:03d}{s}.png", height_m=frame)
            batch.render_top(built, pics / f"top_{i:03d}{s}.png", frame)
            if (extra or {}).get("close_up"):
                bld.render(built, pics / f"close_{i:03d}{s}.png", look=extra["close_up"],
                           distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45))
            if staged and b == last:
                for k in ("plant", "top", "close"):
                    if (pics / f"{k}_{i:03d}_s{b}.png").exists():
                        shutil.copyfile(pics / f"{k}_{i:03d}_s{b}.png", pics / f"{k}_{i:03d}.png")

        base, sts = ex.grow(fd, self.link, rec, kind, index, ages, self.hook, list(ages), seen)
        new = {k: rec[k] for k in DERIVED_KEEP if k in rec}
        new.update({k: v for k, v in base.items() if k not in DERIVED_KEEP})
        new.update({k: sts[last][k] for k in ("measured", "extra", "structure") if k in sts[last]})
        if staged:
            new["stages"] = {str(b): sts[b] for b in sorted(sts)}
            res = batch.compare_stages(self.full, new, self.link, kind, turns)
        else:
            res = batch.compare(self.full, new, self.link, kind, turns.get(last))
        new["sharpest_turn"] = max((t for t in turns.values() if t is not None), default=None)
        notes = [f"{'BBCH ' + str(o['stage']) + ' ' if 'stage' in o else ''}{o['trait']} {o['value']:.3g} outside the "
                 f"card's {o['range']}" for o in res["outside"]] + list(res["faults"])
        return json.loads(json.dumps(new)), notes

    def coverage(self, records: list[dict]) -> dict:
        ages = {int(b): d for b, d in (self.man.get("stages") or {}).items()}
        card = self.batch.mature_card(self.full, ages)
        cov = self.batch.coverage(card, self.link, records)
        scov = self.batch.stage_coverage(self.full, self.link, records, ages) if ages else {}
        return {**cov, **({"stages": scov} if scov else {})}


def main(save_dir: Path, helios=None) -> int:
    v = json.loads((save_dir / "version.json").read_text())
    result = save_dir / "result.json"
    work, pics = save_dir / "library", save_dir / "pictures"
    try:
        src = ROOT / v["source"]
        now = {f: sha256(src / f) for f in ("plants.jsonl", "manifest.yaml")}
        if now != v["source_files"]:
            raise RuntimeError(f"{v['source']} changed since the edits were made: nothing saved")
        man = yaml.safe_load((src / "manifest.yaml").read_text())
        records = [json.loads(x) for x in (src / "plants.jsonl").read_text().splitlines() if x.strip()]
        by_i = {r["i"]: r for r in records}
        for d in (work, pics):
            if d.exists():
                shutil.rmtree(d)
        pics.mkdir(parents=True)
        edited = {e["plant"] for e in v["edits"]}
        linked = link_pictures(pictures_dir(src), pics, edited)
        h = helios or Helios(man, src)
        rebuilt, notes = {}, {}
        for e in v["edits"]:
            t0 = time.perf_counter()
            rec = {**e["record"], "i": e["plant"]}
            if e.get("helios") and "helios_overrides" not in rec:
                rec["helios_overrides"] = e["helios"]
            new, notes[e["plant"]] = h.plant(by_i[e["plant"]], rec, pics)
            rebuilt[e["plant"]] = {**new, "edit": {"id": e["edit"], "asked": e["asked"]}}
            print(f"plant {e['plant']}: rebuilt at {len(new.get('stages') or [0])} stage(s), "
                  f"{len(notes[e['plant']])} note(s), {time.perf_counter() - t0:.0f} s", flush=True)
        out, new_man, changes = assemble(v, man, records, rebuilt, notes)
        try:
            cov = h.coverage(out)
        except Exception as err:     # the version is still the plants; coverage is a summary
            cov = None
            print(f"coverage not worked out: {type(err).__name__}: {err}", flush=True)
        write_version(work, out, new_man, changes, cov)
        move_in(v, work, pics)
        r = {"ok": True, "library": v["target"], "version": v["version"], "mode": v["mode"],
             "edited": sorted(edited), "pictures_linked": linked, "notes": {str(k): n for k, n in notes.items() if n}}
        print(f"saved {v['target']} ({v['mode']})", flush=True)
    except Exception as err:
        traceback.print_exc()
        r = {"ok": False, "error": f"{type(err).__name__}: {err}"}
        print(f"save failed: {r['error']}", flush=True)
    result.write_text(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]).resolve()))
