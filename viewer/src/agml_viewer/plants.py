"""Crop libraries for the viewer: which there are, their plants, and a 3D mesh of a plant built on request.

Libraries are only read: the final ones in library/ (none yet) and those in runs/<id>/library/, which are the agents'
own and the hand-made reference set. A mesh is made by
rebuilding the plant in Helios from its record (viewer/helios/export_plant.py), as a job, into
sim/out/viewer/meshes/<library>/. Nothing is built while an agent run is active: one Helios job at a time is allowed
on this computer, so a job from here could make the run's own build be refused.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Callable

import yaml

from agml_agent import helios_tools as ht
from agml_agent.cards import form_slots, plant_types

EXPORT = Path(__file__).resolve().parents[2] / "helios/export_plant.py"
MAX_PLANTS = 6       # in one 3D panel
MAX_PICTURED = 12    # in one panel of pictures
VIEWS = {"side": "plant", "top": "top", "close-up": "close"}     # name: start of the picture's file name
RUNNING = "An agent run is using Helios. Plants can be built in 3D when it has finished."
# The viewer's Helios jobs, and those of an agent working with it (viewer/helios/agml_server.py, workshop.py), have
# a folder of their own, so they never refuse, or are refused by, an agent run's jobs (sim/out/jobs): one job at a
# time among themselves (user, 28 Dec: the viewer works beside a run).
VIEWER_JOBS = ht.ROOT / "sim/out/viewer/jobs"


def run_active() -> bool:
    """An agent run's launcher (scripts/mcp_run/launch*.sh) is running on this computer."""
    for f in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if b"mcp_run/launch" in f.read_bytes():
                return True
        except OSError:
            pass
    return False


@lru_cache(maxsize=64)
def _records(path: str, mtime: float) -> dict[int, tuple[dict, str]]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["i"]] = (r, hashlib.sha256(line.strip().encode()).hexdigest())
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cutout(src: Path, dest: Path, pad: int = 4) -> None:
    """The plant on a see-through background, cropped to it (the renders are on white)."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(src).convert("RGBA")).copy()
    ink = 255 - a[..., :3].min(axis=2).astype(int)            # 0 on white
    a[..., 3] = np.clip(ink * 12, 0, 255).astype(np.uint8)    # white fades out, the plant stays solid
    ys, xs = np.nonzero(ink > 15)
    if len(ys):
        a = a[max(ys.min() - pad, 0):ys.max() + pad + 1, max(xs.min() - pad, 0):xs.max() + pad + 1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part.png")
    Image.fromarray(a).save(tmp)
    tmp.replace(dest)


def crop_name(library: Path) -> str:
    """library/poaceae/triticum_aestivum/v2 -> Triticum aestivum"""
    parts = library.parts[library.parts.index("library") + 1:]
    return parts[min(1, len(parts) - 1)].replace("_", " ").capitalize()


def short_name(library: Path) -> str:
    """The crop, and which of its libraries: Triticum aestivum (v2), Triticum aestivum (open-... v1)"""
    parts = library.parts
    which = [parts[1]] if parts[0] == "runs" else []
    which += parts[parts.index("library") + 3:]
    return crop_name(library) + (f" ({' '.join(which)})" if which else "")


def organ_forms(card: dict) -> list[dict]:
    """The card's organ forms by aspect: [{slot, organ, aspect, forms: [{id, description, types, sources}]}]."""
    slots, _ = form_slots(((card.get("identity") or {}).get("organ_forms")) or {})
    return [{"slot": s, "organ": s.split(".")[0], "aspect": s.split(".", 1)[1] if "." in s else "",
             "forms": [{"id": f, "description": (e or {}).get("description", ""), "types": (e or {}).get("types"),
                        "sources": (e or {}).get("sources") or []} for f, e in fs.items()]} for s, fs in slots.items()]


def run_of(root: Path, card_path: str) -> Path | None:
    """The run folder a card belongs to (runs/<id>/...), or None for a card outside runs/."""
    parts = Path(card_path).parts
    return root / parts[0] / parts[1] if len(parts) > 2 and parts[0] == "runs" else None


def hand_edits(root: Path, card_path: str) -> list[dict]:
    """What a person changed on a run's card after its reader wrote it, from <run>/cards/hand_edits.yaml:
    [{trait, organ_form, plant_type, why, by, date, from}]. Such a card is not the reader's alone."""
    run = run_of(root, card_path)
    f = run / "cards" / "hand_edits.yaml" if run else None
    if not f or not f.is_file():
        return []
    doc = yaml.safe_load(f.read_text()) or {}
    return [e for e in doc.get("edits") or [] if isinstance(e, dict)]


def characteristics(root: Path, card_path: str, crop: str) -> dict:
    """{source ref: [{name, to}]}: what each source an organ form cites grades, from the run's plant types file."""
    run = run_of(root, card_path)
    if not run or not crop:
        return {}
    from agml_agent.plant_types import types_path
    f = types_path(run, crop)
    doc = yaml.safe_load(f.read_text()) if f.is_file() else None
    ch = (doc or {}).get("characteristics") or {}
    return {str(ref): [{"name": str(c.get("name")), "to": c.get("form") or f"considered: {c.get('considered')}"}
                       for c in items if isinstance(c, dict)] for ref, items in ch.items() if isinstance(items, list)}


class Plants:
    def __init__(self, root: Path = ht.ROOT, start: Callable = ht.start, jobs: Path = VIEWER_JOBS,
                 busy: Callable[[], bool] = lambda: False):
        self.root, self.start, self.jobs, self.busy = Path(root).resolve(), start, jobs, busy
        self.job: dict[tuple, str] = {}      # the last job started for a plant (library, plant, stage)
        self.error: dict[tuple, str] = {}    # why the last request could not start one

    # ---- libraries

    def libraries(self) -> list[dict]:
        found = [*self.root.glob("library/**/manifest.yaml"), *self.root.glob("runs/*/library/**/manifest.yaml")]
        out = []
        for m in sorted(found):
            lib = m.parent
            if not (lib / "plants.jsonl").exists():
                continue
            rel = lib.relative_to(self.root)
            try:
                man = yaml.safe_load(m.read_text()) or {}
            except yaml.YAMLError:
                man = {}
            done = [str(b.get("finished")) for b in man.get("batches") or [] if b.get("finished")]
            out.append({"library": rel.as_posix(), "crop": crop_name(rel),
                        "made_by": rel.parts[1] if rel.parts[0] == "runs" else "final library",
                        "plants": len(self.records(rel.as_posix())),
                        "family": rel.parts[-2] if len(rel.parts) >= 2 else "",
                        "made": max(done)[:16] if done else
                        __import__("time").strftime("%Y-%m-%d %H:%M", __import__("time").localtime(m.stat().st_mtime)),
                        "stages": man.get("stages") or None,
                        "workspace": rel.parts[0] == "runs" and rel.parts[1].startswith("viewer-"),
                        "custom": man.get("kind") == "custom", **self.role(rel, man)})
        return out

    def role(self, rel: Path, man: dict) -> dict:
        """What a library is (user, 29 Dec: "an indicator showing which is the original source and which is not"):
        original (an agent run's library, or a final one), version (a custom version saved from edits, with what it
        was saved from) or copy (a temporary workspace copy, deleted at the end of the session unless saved)."""
        if rel.parts[0] == "runs" and rel.parts[1].startswith("viewer-"):
            ws = self.root / rel.parts[0] / rel.parts[1]
            info = yaml.safe_load((ws / "workspace.yaml").read_text()) if (ws / "workspace.yaml").is_file() else {}
            src = (info or {}).get("source")
            return {"role": "copy", "role_label": "Temporary copy" + (f" of {src}" if src else "")
                    + (": deleted at the end of the session unless saved" if (info or {}).get("temporary") else ""),
                    "source": src}
        if man.get("kind") == "custom":
            frm = (man.get("derived_from") or {}).get("library")
            return {"role": "version", "role_label": f"Saved version v{man.get('version')} of {man.get('name')}"
                    f" (from {frm})", "source": (man.get("origin") or {}).get("library")}
        return {"role": "original", "role_label": "Original source", "source": None}

    def path(self, library: str) -> Path | None:
        """The folder of a library, or None if `library` is not one (nothing else on disk can be read this way)."""
        p = (self.root / library).resolve()
        if not p.is_relative_to(self.root):
            return None
        parts = p.relative_to(self.root).parts
        ok = parts[:1] == ("library",) or (parts[:1] == ("runs",) and parts[2:3] == ("library",))
        return p if ok and (p / "plants.jsonl").is_file() and (p / "manifest.yaml").is_file() else None

    def records(self, library: str) -> dict[int, tuple[dict, str]]:
        f = self.root / library / "plants.jsonl"
        return _records(str(f), f.stat().st_mtime)

    def problem(self, library: str, plants: list[int] | None = None) -> str | None:
        if self.path(library) is None:
            return f"no library {library!r} (use a `library` that list_libraries gives)"
        if plants is not None:
            if not 1 <= len(plants) <= MAX_PLANTS:
                return f"give 1 to {MAX_PLANTS} plants"
            missing = [i for i in plants if i not in self.records(library)]
            if missing:
                return f"no plant {missing} in {library}"
        return None

    def summary(self, library: str) -> dict:
        """What the library panel shows: every plant with its measured traits and render, and the coverage."""
        if err := self.problem(library):
            return {"ok": False, "error": err}
        lib = self.path(library)
        head = next(x for x in self.libraries() if x["library"] == lib.relative_to(self.root).as_posix())
        rows = [{"i": i, "group": r.get("group"), "measured": {k: v for k, v in (r.get("measured") or {}).items()
                                                              if isinstance(v, (int, float))},
                 "image": self._render(lib, i)} for i, (r, _) in sorted(self.records(library).items())]
        cov = lib / "coverage.yaml"
        units = self.units()
        traits = sorted({t for r in rows for t in r["measured"]})
        ch = lib / "changes.yaml"          # a custom library's change log (versions.py)
        return {"ok": True, **head, "rows": rows, "units": {t: units.get(t) for t in traits},
                "coverage": yaml.safe_load(cov.read_text()) if cov.exists() else None,
                "changes": json.loads(json.dumps((yaml.safe_load(ch.read_text()) or {}).get("changes") or [],
                                                 default=str)) if ch.exists() else []}

    def stages(self, library: str) -> dict[int, float]:
        """{bbch: age in days} of a library grown through growth stages (its manifest), {} for one age."""
        lib = self.path(library)
        man = yaml.safe_load((lib / "manifest.yaml").read_text()) if lib and (lib / "manifest.yaml").exists() else {}
        return {int(b): float(d) for b, d in ((man or {}).get("stages") or {}).items()}

    def stage_problem(self, library: str, stage: int | None) -> str | None:
        if stage is None:
            return None
        st = self.stages(library)
        if not st:
            return "this library was grown at one age: it has no growth stages"
        return None if stage in st else f"stage is one of BBCH {', '.join(map(str, st))}"

    def _render(self, lib: Path, i: int, view: str = "plant", stage: int | None = None) -> str | None:
        """The plant's stored picture (view: plant = from the side, top, close), as a path /api/image serves; at a
        growth stage of a staged library (plant_<i>_s<bbch>.png), else as it is in the library (its last stage)."""
        rel = lib.relative_to(self.root)
        base = self.root / "sim/out" / rel / "plants" / f"{view}_{i:03d}{'' if stage is None else f'_s{stage}'}.png"
        return base.relative_to(self.root).as_posix() if base.exists() else None

    def pictures(self, library: str, plants: list[int], views: list[str], stage: int | None = None) -> dict:
        """The stored pictures of plants (at a growth stage, for a staged library), captioned with plant type and
        height, and those that don't exist."""
        if not 1 <= len(plants) <= MAX_PICTURED:
            return {"ok": False, "error": f"give 1 to {MAX_PICTURED} plants"}
        if err := self.problem(library) or next((e for i in plants if (e := self.problem(library, [i]))), None):
            return {"ok": False, "error": err}
        if bad := [v for v in views if v not in VIEWS] or not views:
            return {"ok": False, "error": f"views are {list(VIEWS)}, not {bad if views else 'empty'}"}
        if err := self.stage_problem(library, stage):
            return {"ok": False, "error": err}
        lib, images, missing = self.path(library), [], []
        for i in dict.fromkeys(plants):
            r = self.records(library)[i][0]
            if stage is not None:
                r = {**r, **((r.get("stages") or {}).get(str(stage)) or {})}
            h = (r.get("measured") or {}).get("plant_height")
            about = ", ".join([*([str(r["group"]).replace("_", " ")] if r.get("group") else []),
                               *([f"{h:.2f} m"] if isinstance(h, (int, float)) else [])])
            at = "" if stage is None else f", BBCH {stage}"
            for v in dict.fromkeys(views):
                src = self._render(lib, i, VIEWS[v], stage)
                if src:
                    images.append({"src": src, "caption": f"Plant {i}{at}, {v}" + (f" ({about})" if about else "")})
                else:
                    missing.append(f"plant {i}{at}, {v}")
        if not images:
            return {"ok": False, "error": "this library has no stored pictures of those plants"}
        return {"ok": True, "images": images, "missing": missing}

    def growth(self, library: str, plant: int, view: str = "side") -> dict:
        """One plant of a staged library at every stage, in order: its stored pictures, captioned with the stage, the
        age and its height there."""
        if err := self.problem(library, [plant]):
            return {"ok": False, "error": err}
        if view not in VIEWS:
            return {"ok": False, "error": f"view is one of {list(VIEWS)}"}
        st = self.stages(library)
        if not st:
            return {"ok": False, "error": "this library was grown at one age: it has no growth stages"}
        lib, r = self.path(library), self.records(library)[plant][0]
        images, missing = [], []
        for b, d in st.items():
            h = (((r.get("stages") or {}).get(str(b)) or {}).get("measured") or {}).get("plant_height")
            src = self._render(lib, plant, VIEWS[view], b)
            cap = f"Plant {plant}, BBCH {b}, {d:g} days" + (f", {h:.2f} m" if isinstance(h, (int, float)) else "")
            (images.append({"src": src, "caption": cap}) if src else missing.append(f"BBCH {b}"))
        if not images:
            return {"ok": False, "error": f"plant {plant} has no stored pictures of its stages"}
        return {"ok": True, "images": images, "missing": missing, "stages": list(st)}

    def picture_files(self, library: str, plants: list[int], view: str = "side") -> dict[int, str]:
        """{plant: a cut-out of its stored picture} for the plants that have one (for pictures charts): cropped to
        the plant, white made see-through, kept in sim/out/viewer/cutouts/ and remade when the picture changes."""
        if self.problem(library) or view not in VIEWS:
            return {}
        lib, recs, out = self.path(library), self.records(library), {}
        for i in dict.fromkeys(plants):
            if i in recs and (src := self._render(lib, i, VIEWS[view])):
                cut = self.root / "sim/out/viewer/cutouts" / Path(src).relative_to("sim/out")
                if not cut.exists() or cut.stat().st_mtime < (self.root / src).stat().st_mtime:
                    cutout(self.root / src, cut)
                out[i] = cut.relative_to(self.root).as_posix()
        return out

    # ---- the crop card behind a library

    def units(self) -> dict:
        vocab = self.root / "cards/vocab/traits.yaml"
        return {k: (v.get("units") or [None])[0] for k, v in yaml.safe_load(vocab.read_text())["traits"].items()} \
            if vocab.exists() else {}

    def card(self, library: str) -> dict:
        """The card a library was grown from and what the library took from it. Each trait row has `use`: varied (each
        plant gets its own target), built (the build file makes it, without a target per plant), not used (the build
        file leaves it out, or keeps it for field scenes) or unknown (the build file changed since)."""
        if err := self.problem(library):
            return {"ok": False, "error": err}
        lib = self.path(library)
        man = yaml.safe_load((lib / "manifest.yaml").read_text())
        src = man["inputs"]["card"]
        path = (self.root / src["path"]).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            return {"ok": False, "error": f"the card of this library is gone ({src['path']})"}
        card = yaml.safe_load(path.read_text())
        recs = [r for r, _ in self.records(library).values()]
        varied = {t for r in recs for t in r.get("targets") or {}}
        link = self._link(man)
        built = link.get("traits") or {}
        types = plant_types(card)
        traits, hand = [], hand_edits(self.root, src["path"])
        for row in card.get("traits") or []:
            t, kind = row["trait"], row.get("plant_type") or row.get("group")
            got = [r["measured"][t] for r in recs if kind in (None, r.get("group"))
                   and isinstance((r.get("measured") or {}).get(t), (int, float))]
            how = built.get(t) if isinstance(built.get(t), dict) else {}
            if how.get("status") in ("none", "scene") or (link and t not in built and t not in varied):
                use = "not used"
            else:
                use = "varied" if t in varied else "built" if t in built else "unknown"
            traits.append({**{k: row.get(k) for k in ("trait", "min", "typical", "max", "unit", "context")},
                           "plant_type": kind, "organ_form": row.get("organ_form"), "use": use,
                           "by_hand": next((h.get("why") or "edited by hand" for h in hand if h.get("trait") == t
                                            and h.get("organ_form") == row.get("organ_form")
                                            and h.get("plant_type") == kind), None),
                           "how": how.get("parameter"), "measure": how.get("measure"),
                           "reached": [min(got), max(got)] if got else None, "sources": row.get("sources") or []})
        relations = []
        for r in card.get("relations") or []:
            names = r.get("of") if r.get("kind") == "ratio" else r.get("traits")
            both = all(t in varied for t in names or []) and r.get("trait") not in varied
            # batch.py applies the ratios only (library_core.limit); build.py's sampling also applies correlations
            used = both and (r.get("kind") == "ratio" or man.get("kind") != "batches")
            why = None if used else "the library does not vary both traits" if not both else \
                "batches do not apply correlations yet"
            relations.append({**{k: r.get(k) for k in ("kind", "trait", "of", "traits", "r", "context")},
                              "used": used, "why_not": why, "sources": r.get("sources") or []})
        ident = card.get("identity") or {}
        out = {"ok": True, "library": library, "card": src["path"], "changed": _sha(path) != src["sha256"],
                "link": bool(link), "name": ident.get("accepted_name"), "common_names": ident.get("common_names") or [],
                "plant_types": types, "traits": traits, "relations": relations,
                "architecture": [a for a in card.get("architecture") or [] if isinstance(a, dict)],
                "gaps": card.get("build_gaps") or {},
                "organ_forms": organ_forms(card), "form_sizes": card.get("form_sizes") or {},
                "characteristics": characteristics(self.root, src["path"], ident.get("accepted_name") or ""),
                "hand_edits": hand}
        return json.loads(json.dumps(out, default=str))         # YAML reads some dates as dates

    def forms(self, library: str, view: str = "close-up", stage: int | None = None) -> dict:
        """The library's plants by plant type and organ form: for each aspect of the card's organ_forms, a cell per
        type and form with its plants and the stored picture of the first (at a growth stage, for a staged library).
        Empty cells are forms the library lacks."""
        if view not in VIEWS:
            return {"ok": False, "error": f"view is one of {list(VIEWS)}"}
        if err := self.stage_problem(library, stage):
            return {"ok": False, "error": err}
        c = self.card(library)
        if not c["ok"]:
            return c
        lib, recs = self.path(library), [r for r, _ in self.records(library).values()]
        types = list(c["plant_types"]) or sorted({str(r.get("group")) for r in recs})
        aspects = []
        for a in c["organ_forms"]:
            cells = {t: {f["id"]: [] for f in a["forms"]} for t in types}
            other = {}
            for r in sorted(recs, key=lambda r: r["i"]):
                f, t = (r.get("forms") or {}).get(a["slot"]), str(r.get("group"))
                if t in cells and f in cells[t]:
                    cells[t][f].append(r["i"])
                elif f is not None:
                    other.setdefault(f, []).append(r["i"])
            aspects.append({**a, "cells": {t: {f: {"plants": ids, "image": self._render(lib, ids[0], VIEWS[view], stage)
                                                   if ids else None} for f, ids in row.items()} for t, row in cells.items()},
                            "other": other,
                            "missing": [[t, f] for t, row in cells.items() for f, ids in row.items() if not ids]})
        return {"ok": True, "library": library, "card": c["card"], "changed": c["changed"], "view": view,
                "types": types, "plants": len(recs), "aspects": aspects, "stage": stage,
                "stages": list(self.stages(library))}

    def _link(self, man: dict) -> dict:
        """The build file's LINK (which card traits it makes, and how), if the file is still the recorded one."""
        src = man["inputs"].get("link") or man["inputs"].get("foundation") or {}
        path = self.root / src.get("path", "")
        if not path.is_file() or _sha(path) != src.get("sha256"):
            return {}
        try:
            return ht._core().read_link(path.parent) or {}
        except (ValueError, FileNotFoundError):
            return {}

    def inputs(self, libraries: list[str]) -> dict:
        """For a Python run: each library's folder and card file, or {error}."""
        out = {}
        for name in dict.fromkeys(libraries):
            if err := self.problem(name):
                return {"error": err}
            lib = self.path(name)
            card = yaml.safe_load((lib / "manifest.yaml").read_text())["inputs"].get("card", {}).get("path")
            path = (self.root / card).resolve() if card else None
            pics = self.root / "sim/out" / lib.relative_to(self.root) / "plants"
            out[name] = {"dir": lib, "card": path if path and path.is_relative_to(self.root) else None,
                         "pictures": pics if pics.is_dir() else None}
        return out

    def numbers(self, library: str, plant: int) -> dict:
        """One plant's traits: the card row it was drawn from, the value asked for and the value measured."""
        if err := self.problem(library, [plant]):
            return {"ok": False, "error": err}
        r, units = self.records(library)[plant][0], self.units()
        rows, asked, got = r.get("card_rows") or {}, r.get("targets") or {}, r.get("measured") or {}
        return {"ok": True, "plant": plant, "plant_type": r.get("group"), "traits": [
            {"trait": t, "unit": units.get(t), "target": asked.get(t),
             **{k: (rows.get(t) or {}).get(k) for k in ("min", "max")},
             "measured": got.get(t) if isinstance(got.get(t), (int, float)) else None}
            for t in dict.fromkeys([*asked, *got])]}

    # ---- meshes

    def mesh(self, library: str, plant: int, stage: int | None = None) -> Path:
        """A plant's mesh: as in the library (its last stage), or at a growth stage of a staged library."""
        lib = self.path(library)
        return self.root / "sim/out/viewer/meshes" / lib.relative_to(self.root) / \
            f"plant_{plant:03d}{'' if stage is None else f'_s{stage}'}.glb"

    def state(self, library: str, plant: int, stage: int | None = None) -> dict:
        """ready (with what it was made from), building, failed, or missing (with why it was not started). Until it
        is ready, the plant's stored picture comes with it."""
        if err := self.problem(library, [plant]) or self.stage_problem(library, stage):
            return {"state": "failed", "error": err}
        s = self._state(library, plant, stage)
        return s if s["state"] == "ready" else {**s, "image": self._render(self.path(library), plant, stage=stage)}

    def _state(self, library: str, plant: int, stage: int | None = None) -> dict:
        glb = self.mesh(library, plant, stage)
        if glb.exists() and glb.with_suffix(".json").exists():
            meta = json.loads(glb.with_suffix(".json").read_text())
            if meta["record_sha256"] == self.records(library)[plant][1]:   # a grown library can renumber its plants
                return {"state": "ready", "meta": meta}
        key = (library, plant, stage)
        if key in self.job:
            s = ht.status(self.job[key], tail=200, jobs=self.jobs)
            if s.get("state") == "running":
                return {"state": "building"}
            why = [x for x in s.get("log_tail", []) if x.startswith(f"plant {plant}: failed")] or \
                s.get("log_tail", [])[-1:]
            return {"state": "failed", "error": why[0] if why else f"the Helios job ended ({s.get('state')})"}
        return {"state": "missing", "error": self.error.get(key)}

    def build(self, library: str, plants: list[int], stage: int | None = None) -> dict:
        """Start one job for those of `plants` that have no mesh yet (at a growth stage, for a staged library).
        Returns every plant's state."""
        if err := self.problem(library, plants) or self.stage_problem(library, stage):
            return {"ok": False, "error": err}
        todo = [i for i in dict.fromkeys(plants) if self.state(library, i, stage)["state"] in ("missing", "failed")]
        if todo:
            out = self.mesh(library, todo[0]).parent
            r = {"ok": False, "error": RUNNING} if self.busy() else self.start(
                "mesh", [str(ht.HELIOS_PY), str(EXPORT), str(self.path(library)), str(out),
                         "--plants", ",".join(map(str, todo)), *(["--stage", str(stage)] if stage is not None else [])],
                str(out), self.jobs)
            for i in todo:
                self.job.pop((library, i, stage), None)
                self.error.pop((library, i, stage), None)
                if r["ok"]:
                    self.job[library, i, stage] = r["job_id"]
                else:
                    self.error[library, i, stage] = r["error"]
        return {"ok": True, "plants": {i: {k: v for k, v in self._state(library, i, stage).items() if k != "meta"}
                                       for i in plants}}

    # ---- adjusting a plant (the 3D panel's Adjust drawer; edits.py builds the result)

    def helios_settings(self, library: str, plant: int) -> dict | None:
        """Helios's shoot settings as the plant's mesh recorded them ({shoot type: {path: {value, distribution,
        parameters}}}), or None if its mesh is missing or was built before they were recorded."""
        s = self._state(library, plant)
        return (s.get("meta") or {}).get("helios_shoots") if s["state"] == "ready" else None

    def adjustable(self, library: str, plant: int) -> dict:
        """What the Adjust drawer offers for a plant: its card targets (value and the card's range for it), its organ
        forms (current and the card's choices) and Helios's own settings (None until read)."""
        if err := self.problem(library, [plant]):
            return {"ok": False, "error": err}
        rec, units = self.records(library)[plant][0], self.units()
        rows = rec.get("card_rows") or {}
        targets = [{"trait": t, "value": v, "unit": units.get(t), **{k: (rows.get(t) or {}).get(k)
                                                                     for k in ("min", "typical", "max")}}
                   for t, v in (rec.get("targets") or {}).items() if isinstance(v, (int, float))]
        card = self.card(library)
        forms = []
        if card.get("ok"):
            raw = yaml.safe_load((self.root / card["card"]).read_text())
            have = rec.get("forms") or {}
            forms = [{"slot": a["slot"], "current": have.get(a["slot"]), "options": [f["id"] for f in a["forms"]]}
                     for a in organ_forms(raw) if a["slot"] in have]
        return {"ok": True, "library": library, "plant": plant, "targets": targets, "forms": forms,
                "helios": self.helios_settings(library, plant)}

    def refresh(self, library: str, plant: int) -> dict:
        """Build a plant's mesh again (e.g. one made before Helios's settings were recorded)."""
        if err := self.problem(library, [plant]):
            return {"ok": False, "error": err}
        if self._state(library, plant)["state"] == "building":
            return {"ok": True}
        self.mesh(library, plant).with_suffix(".json").unlink(missing_ok=True)
        return self.build(library, [plant])

    async def open(self, view, library: str, plants: list[int], replace: str = "", stage: int | None = None) -> dict:
        """Show plants in 3D (at a growth stage, for a staged library): the panel opens at once and fills in when the
        meshes are ready."""
        r = await asyncio.to_thread(self.build, library, plants, stage)
        if not r["ok"]:
            return r
        ids = ", ".join(map(str, plants))
        title = f"{short_name(Path(library))}, plant{'s' * (len(plants) > 1)} {ids}" + \
            (f", BBCH {stage}" if stage is not None else "")
        shown = view.show({"type": "plants3d", "title": title, "library": library,
                           "plants": list(dict.fromkeys(plants)), **({"stage": stage} if stage is not None else {}),
                           **({"stages": list(st)} if (st := self.stages(library)) else {})}, replace)
        return {**shown, **({"plants": r["plants"]} if shown["ok"] else {})}
