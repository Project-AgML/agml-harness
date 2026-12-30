"""Custom library versions: edits saved into a library of their own (user, 29 Dec).

"If a user updates a few plants from the library at specific growth stages, the library gets updated with a new
version (mcp or save button), and the user has control over to replace the same custom library or create a new
version." The library an edit was made from is never written: a save makes

    runs/custom-<name>/library/<family>/<species>/v<N>/    plants.jsonl, manifest.yaml, coverage.yaml, changes.yaml
    sim/out/runs/custom-<name>/library/<family>/<species>/v<N>/plants/    its pictures (as any library's)
    runs/custom-<name>/saves/<save id>/                    version.json (what was asked), result.json (what came of it)
    runs/custom-<name>/replaced/v<N>-<time>/               a version as it was before a save replaced it

A save from a temporary workspace's copy (workspaces.py) records the library the copy was made from.
mode "new" adds the next version (v1 for a new name); mode "replace" saves over the custom library's latest version,
which is kept under replaced/. A save is built by viewer/helios/save_version.py as a Helios job (the edited plants
rebuilt at every stage, drawn, compared with the card); the version appears when the job has finished. Edits of a
custom version are saved the same way, so a custom library can grow version by version; its changes.yaml carries the
whole history, back to the agent-built library it started from (manifest `origin`).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import yaml

from agml_agent import helios_tools as ht
from agml_viewer.edits import Edits
from agml_viewer.plants import RUNNING, Plants
from agml_viewer.workspaces import Workspaces

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
SAVE_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
SAVE = Path(__file__).resolve().parents[2] / "helios/save_version.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Versions:
    def __init__(self, plants: Plants, edits: Edits):
        self.plants, self.edits, self.root = plants, edits, plants.root
        self.workspaces = Workspaces(self.root)
        self.job: dict[str, str] = {}       # save id: its Helios job

    def home(self, name: str) -> Path:
        return self.root / "runs" / f"custom-{name}"

    @staticmethod
    def species(lib_rel: str) -> tuple[str, str]:
        """(family, species) of a library path: the two folders after `library`."""
        parts = Path(lib_rel).parts
        k = parts.index("library")
        return parts[k + 1], parts[k + 2]

    def numbers(self, name: str, family: str, species: str) -> list[int]:
        d = self.home(name) / "library" / family / species
        return sorted(int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdecimal()
                      and (p / "manifest.yaml").is_file()) if d.is_dir() else []

    def saving(self) -> bool:
        return any(ht.status(j, jobs=self.plants.jobs).get("state") == "running" for j in self.job.values())

    # ---- saving

    def save(self, library: str, edits: list[str], name: str, mode: str = "new", asked: str = "",
             by: str = "user") -> dict:
        """Start saving `edits` (of `library`) into custom library `name`: mode new (its next version) or replace
        (its latest version). Checks everything first; nothing is written when a check fails."""
        if mode not in ("new", "replace"):
            return {"ok": False, "error": "mode: new (the next version) or replace (the latest version)"}
        if not NAME.fullmatch(name or ""):
            return {"ok": False, "error": "name: lower-case letters, digits and dashes, up to 40 (e.g. wheat-tall-ears)"}
        if not asked.strip():
            return {"ok": False, "error": "asked: say what this version is for, in the user's words"}
        if err := self.plants.problem(library):
            return {"ok": False, "error": err}
        if not edits:
            return {"ok": False, "error": "edits: give the edits to save (list_edits)"}
        got = {e: self.edits.get(e) for e in dict.fromkeys(edits)}
        if unknown := [e for e, g in got.items() if g is None]:
            return {"ok": False, "error": f"no edits {unknown}"}
        lib = self.plants.path(library)
        rel = lib.relative_to(self.root).as_posix()
        if other := [e for e, g in got.items() if g["library"] != library]:
            return {"ok": False, "error": f"edits {other} are of another library: save the edits of one library at a time"}
        plants = [g["plant"] for g in got.values()]
        if twice := sorted({p for p in plants if plants.count(p) > 1}):
            return {"ok": False, "error": f"more than one edit of plant {twice}: keep one per plant (each edit starts "
                                          f"from the library's plant, so make one edit with all its changes)"}
        now = {f: _sha(lib / f) for f in ("plants.jsonl", "manifest.yaml")}
        if stale := [e for e, g in got.items() if g.get("library_files") != now]:
            return {"ok": False, "error": f"{library} changed since edits {stale} were made: make them again"}
        family, species = self.species(rel)
        have = self.numbers(name, family, species)
        if mode == "replace" and not have:
            return {"ok": False, "error": f"there is no custom library {name!r} of this crop yet: save with mode new"}
        n = max(have, default=0) + (mode == "new")
        target = (self.home(name) / "library" / family / species / f"v{n}").relative_to(self.root).as_posix()
        if self.saving():
            return {"ok": False, "error": "a save is being built: wait for it to finish (library_save_state)"}
        if self.plants.busy():
            return {"ok": False, "error": RUNNING}
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sid = f"{stamp}-{hashlib.sha256(json.dumps([library, sorted(got), name, mode]).encode()).hexdigest()[:6]}"
        d = self.home(name) / "saves" / sid
        src_changes = []
        if (lib / "changes.yaml").is_file():
            src_changes = (yaml.safe_load((lib / "changes.yaml").read_text()) or {}).get("changes") or []
        recorded = self.workspaces.source_of(rel) or rel   # a temporary copy goes: the version names what it copied
        v = {"save": sid, "source": rel, "recorded_source": recorded, "source_files": now, "name": name, "mode": mode, "version": n,
             "target": target, "asked": asked.strip(), "by": by, "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             **({"replaced_to": (self.home(name) / "replaced" / f"v{n}-{stamp}").relative_to(self.root).as_posix()}
                if mode == "replace" else {}),
             "source_changes": src_changes,
             "edits": [{k: g.get(k) for k in ("edit", "asked", "plant", "changes", "record", "helios", "stages",
                                              "original_record_sha256")} for g in got.values()]}
        d.mkdir(parents=True, exist_ok=True)
        (d / "version.json").write_text(json.dumps(v, indent=1))
        r = self.plants.start("save", [str(ht.HELIOS_PY), str(SAVE), str(d)], str(d), self.plants.jobs)
        if not r["ok"]:
            (d / "result.json").write_text(json.dumps({"ok": False, "error": f"not started: {r['error']}"}))
            return r
        self.job[sid] = r["job_id"]
        return {"ok": True, "save": sid, "library": target, "version": n, "mode": mode, "plants": sorted(plants),
                "note": ("replaces " if mode == "replace" else "adds ") + f"v{n} of custom library {name!r} when "
                        f"built (each edited plant rebuilt at every stage: a minute or so per plant); {library} "
                        f"is not changed"}

    def folder(self, sid: str) -> Path | None:
        if not SAVE_ID.fullmatch(sid or ""):
            return None
        return next(iter(self.root.glob(f"runs/custom-*/saves/{sid}")), None)

    def state(self, sid: str) -> dict:
        """saving, done (with the new version's library) or failed (with why)."""
        d = self.folder(sid)
        if d is None:
            return {"state": "failed", "error": f"no save {sid!r}"}
        if (d / "result.json").is_file():
            r = json.loads((d / "result.json").read_text())
            return {"state": "done", **r} if r.get("ok") else {"state": "failed", "error": r.get("error")}
        if sid in self.job:
            s = ht.status(self.job[sid], tail=20, jobs=self.plants.jobs)
            if s.get("state") == "running":
                return {"state": "saving", "log": s.get("log_tail", [])[-3:]}
            return {"state": "failed", "error": (s.get("log_tail") or ["the job ended without a result"])[-1]}
        return {"state": "failed", "error": "the save's job is not known (the viewer restarted?) and left no result"}

    # ---- reading

    def changes(self, library: str) -> list[dict]:
        """A custom library's change log (changes.yaml), oldest first; [] for an agent-built library."""
        lib = self.plants.path(library)
        f = lib / "changes.yaml" if lib else None
        return ((yaml.safe_load(f.read_text()) or {}).get("changes") or []) if f and f.is_file() else []

    def listing(self) -> list[dict]:
        """Every custom library: its versions, each with when and why it was saved and the plants it changed."""
        out = []
        for home in sorted(self.root.glob("runs/custom-*")):
            for d in sorted(home.glob("library/*/*"), key=lambda p: p.as_posix()):
                versions = []
                for vd in sorted((p for p in d.glob("v*") if p.name[1:].isdecimal()), key=lambda p: int(p.name[1:])):
                    if not (vd / "manifest.yaml").is_file():
                        continue
                    lib = vd.relative_to(self.root).as_posix()
                    last = (self.changes(lib) or [{}])[-1]
                    man = yaml.safe_load((vd / "manifest.yaml").read_text()) or {}
                    versions.append({"version": int(vd.name[1:]), "library": lib, "saved": last.get("saved"),
                                     "mode": last.get("mode"), "asked": last.get("asked"), "by": last.get("by"),
                                     "from": last.get("from"), "plants_changed": [p["plant"] for p in last.get("plants") or []],
                                     "edited_in_all": sorted(int(k) for k in (man.get("edited") or {}))})
                if versions:
                    out.append({"name": home.name.removeprefix("custom-"), "crop": d.name.replace("_", " ").capitalize(),
                                "origin": (yaml.safe_load((d / f"v{versions[-1]['version']}" / "manifest.yaml")
                                                          .read_text()).get("origin") or {}).get("library"),
                                "versions": versions})
        return out
