"""Viewer workspaces are temporary copies (user, 29 Dec): "it should copy it to a workspace and then if it's not saved,
just delete it at the end of the session. And when saved, it can be seen from the library."

A workspace runs/viewer-<name>/ made by viewer/helios/workspace.sh holds a copy of a library (an agent-built one or a
saved custom version) and its card and build folder, with workspace.yaml saying it is temporary and what it was
copied from. Edits of its plants are saved like any edits (versions.py): the saved version records the library the
copy was made from (never the copy, which goes), and is listed among the libraries. At the end of the session (the
viewer stopping, or `workspace.sh end <name>`) every temporary workspace is deleted with its pictures and meshes,
and so are the session's edits (a saved edit's record is kept in its save's version.json). A folder without
workspace.yaml (temporary: true) is never deleted here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import yaml

MARK = "workspace.yaml"
POINTER = "sim/out/viewer/workspace.json"     # the session's current workspace, which the workshop tools follow
SCRIPT = Path(__file__).resolve().parents[2] / "helios/workspace.sh"


class Workspaces:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def info(self, ws: Path) -> dict | None:
        f = ws / MARK
        if not f.is_file():
            return None
        d = yaml.safe_load(f.read_text()) or {}
        return d if d.get("temporary") is True else None

    def temporary(self) -> list[Path]:
        return [w for w in sorted(self.root.glob("runs/viewer-*")) if self.info(w)]

    def source_of(self, library: str) -> str | None:
        """The library a temporary workspace's copy was made from (runs/viewer-x/library/... -> <source>/library/...),
        or None if `library` is not in a temporary workspace."""
        parts = Path(library).parts
        if len(parts) < 3 or parts[0] != "runs" or not parts[1].startswith("viewer-"):
            return None
        info = self.info(self.root / parts[0] / parts[1])
        if not info or not info.get("source"):
            return None
        return Path(info["source"], *parts[2:]).as_posix()

    def end(self, ws: Path) -> bool:
        """Delete one temporary workspace with its pictures and meshes. False if it is not one."""
        ws = ws.resolve()
        if not ws.is_relative_to(self.root / "runs") or not ws.name.startswith("viewer-") or not self.info(ws):
            return False
        rel = ws.relative_to(self.root)
        for d in (self.root / "sim/out" / rel, self.root / "sim/out/viewer/meshes" / rel, ws):
            if d.exists():
                shutil.rmtree(d)
        return True

    def end_all(self) -> list[str]:
        (self.root / POINTER).unlink(missing_ok=True)
        return [w.name for w in self.temporary() if self.end(w)]

    def current(self) -> str | None:
        try:
            rel = json.loads((self.root / POINTER).read_text()).get("workspace")
        except (OSError, ValueError):
            return None
        return rel if rel and self.info(self.root / rel) else None

    def open(self, library: str, run=subprocess.run) -> dict:
        """A temporary workspace with a copy of the run (or custom library) `library` belongs to, made the session's
        current one; the one already open is reused when it copies the same."""
        parts = Path(library).parts
        if len(parts) < 3 or parts[0] != "runs" or parts[2] != "library" or parts[1].startswith("viewer-"):
            return {"ok": False, "error": "library: a library under runs/ (an agent run's or a custom one), as "
                                          "list_libraries gives it"}
        source = f"runs/{parts[1]}"
        if (cur := self.current()) and self.info(self.root / cur).get("source") == source:
            return {"ok": True, "workspace": cur, "library": Path(cur, *parts[2:]).as_posix(), "reused": True}
        name = time.strftime("s%m%d-%H%M%S")
        r = run(["bash", str(SCRIPT), name, parts[1]], cwd=self.root, capture_output=True, text=True, timeout=600)
        ws = f"runs/viewer-{name}"
        if r.returncode != 0 or not self.info(self.root / ws):
            return {"ok": False, "error": f"the workspace was not made: {(r.stderr or r.stdout).strip()[-400:]}"}
        (self.root / POINTER).parent.mkdir(parents=True, exist_ok=True)
        (self.root / POINTER).write_text(json.dumps({"workspace": ws, "source": source,
                                                     "opened": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        return {"ok": True, "workspace": ws, "library": Path(ws, *parts[2:]).as_posix(), "reused": False}
