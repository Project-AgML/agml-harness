"""The session's current workspace, followed at every tool call (user, 30 Dec: Claude Code on the subscription is the
agent; asking it for a field should open a workspace by itself, with no script to run or session to restart).

The viewer's open_workspace tool makes a temporary workspace (workspace.sh) and writes its folder to
sim/out/viewer/workspace.json. agml_server.py and workshop.py call follow() before each call: AGML_RUN_DIR becomes that
workspace, or, with none open, what the server was started with (or nothing)."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POINTER = ROOT / "sim/out/viewer/workspace.json"
LAUNCH = os.environ.get("AGML_RUN_DIR")      # what the server was started with (use_workspace.sh), if anything


_set = False      # whether follow() changed AGML_RUN_DIR (to the viewer's workspace)


def _usable(rel: str | None) -> bool:
    if not rel:
        return False
    d = (Path(rel) if Path(rel).is_absolute() else ROOT / rel).resolve()
    return d.parent == (ROOT / "runs").resolve() and d.name.startswith("viewer-") and (d / "run.yaml").is_file()


def current() -> str | None:
    """The workspace the viewer opened (open_workspace), if it still exists."""
    try:
        rel = json.loads(POINTER.read_text()).get("workspace")
    except (OSError, ValueError):
        rel = None
    return rel if _usable(rel) else None


def follow() -> str | None:
    """AGML_RUN_DIR for this call: the viewer's workspace when one is open; otherwise what the server was started with
    (left as it is)."""
    global _set
    rel = current()
    if rel:
        os.environ["AGML_RUN_DIR"], _set = rel, True
    elif _set:                       # the viewer's workspace has gone (the session ended): back to the start
        if LAUNCH:
            os.environ["AGML_RUN_DIR"] = LAUNCH
        else:
            os.environ.pop("AGML_RUN_DIR", None)
        _set = False
    return os.environ.get("AGML_RUN_DIR")
