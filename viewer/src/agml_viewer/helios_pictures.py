"""Helios's own drawing of what a 3D panel shows: a picture from the panel's camera (a short Helios job in the viewer's
own job folder), or Helios's interactive window on this computer's screen.

Both load the panel's 3D files (GLB) into a Helios context with viewer/helios/helios_view.py, so they work for every
kind of 3D panel: library plants, edited plants and meshes an agent made. Nothing is built or changed; a picture is
written to sim/out/viewer/helios/.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Callable

from agml_agent import helios_tools as ht

from .edits import Edits
from .made import MAX_MESHES, Made
from .plants import VIEWER_JOBS, Plants

SCRIPT = ht.ROOT / "viewer/helios/helios_view.py"
OUT = "sim/out/viewer/helios"
WAIT = 180            # seconds a picture may take
WIDTH = 1200
HEIGHT, WIDE = 720, 3.0      # a camera's picture: this tall, and at least this wide for its height


def camera_args(camera: dict | None) -> list[str] | str:
    """helios_view.py's camera options from a panel's camera {position, target, fov, aspect}; an error as a string.
    None: Helios's standard oblique side view."""
    if camera is None:
        return ["--size", f"{WIDTH}x900"]
    try:
        pos, tgt = [float(x) for x in camera["position"]], [float(x) for x in camera["target"]]
        fov, aspect = float(camera.get("fov", 35)), float(camera.get("aspect", 4 / 3))
    except (KeyError, TypeError, ValueError):
        return "camera: give position [x, y, z], target [x, y, z], fov and aspect"
    if len(pos) != 3 or len(tgt) != 3 or not all(math.isfinite(x) for x in pos + tgt + [fov, aspect]):
        return "camera: position and target are three numbers each"
    if not 5 <= fov <= 120 or not 0.2 <= aspect <= 5 or pos == tgt:
        return "camera: fov 5-120 degrees, aspect 0.2-5, and the camera away from its target"
    # drawn wider than the panel (WIDE at least): its picture panel opens beside it and narrows it, and the view then
    # loses its sides (the same vertical view); the picture panel shows the middle part in the 3D view's own shape
    a = max(aspect, WIDE)
    w = min(2400, round(HEIGHT * a))
    return ["--camera", ",".join(f"{x:.4f}" for x in pos + tgt), "--fov", f"{fov:g}", "--size", f"{w}x{round(w / a)}"]


class HeliosPictures:
    def __init__(self, plants: Plants, edits: Edits, root: Path = ht.ROOT, start: Callable = ht.start,
                 jobs: Path = VIEWER_JOBS, popen: Callable = subprocess.Popen):
        self.plants, self.edits, self.root, self.made = plants, edits, root, Made(root)
        self.start, self.jobs, self.popen = start, jobs, popen
        self.window_proc = None

    def files(self, spec: dict) -> list[Path] | str:
        """The GLB files a 3D panel shows, in its order (library plants, meshes an agent made, edited plants); an
        error as a string if the panel is not a 3D one or a file is not ready yet."""
        if spec.get("type") != "plants3d":
            return "Helios draws 3D panels of plants only"
        out, waiting = [], []
        for i in spec.get("plants") or []:
            s = self.plants.state(spec["library"], i, spec.get("stage"))
            (out.append(self.plants.mesh(spec["library"], i, spec.get("stage"))) if s["state"] == "ready"
             else waiting.append(f"plant {i}"))
        for m in spec.get("meshes") or []:
            g = self.made.mesh(m["path"])
            (out.append(self.root / g["path"]) if g["ok"] else waiting.append(g["error"]))
        for e in spec.get("edits") or []:
            (out.append(self.edits.mesh(e)) if self.edits.state(e)["state"] == "ready" else waiting.append(f"edit {e}"))
        if waiting:
            return "not ready yet: " + ", ".join(waiting)
        if not 1 <= len(out) <= MAX_MESHES:
            return f"a panel of 1 to {MAX_MESHES} plants"
        return out

    def picture(self, spec: dict, camera: dict | None = None, wait: float = WAIT, exact: bool = False) -> dict:
        """Helios's picture of the panel from `camera` (the panel's own, or None: Helios's oblique side view);
        exact: Helios's exact colour mode (no colour boost or tone mapping).
        Blocks until the job ends: run it off the event loop. {ok, image: path under sim/out/, job} or {ok, error}."""
        cam = camera_args(camera)
        if isinstance(cam, str):
            return {"ok": False, "error": cam}
        rel = f"{OUT}/{time.strftime('%Y%m%d-%H%M%S')}-{spec.get('id', 'panel')}.png"
        if spec.get("type") == "field3d":
            # the field as the viewer checked it, with absolute paths, for helios_view.py --field
            if camera is None:
                return {"ok": False, "error": "a field's Helios picture needs the panel's camera"}
            f = self.made.field(spec.get("field", ""))
            if not f["ok"]:
                return {"ok": False, "error": f["error"]}
            for x in f["plants"]:
                x["mesh"] = str(self.root / x["mesh"])
            for part in ("sky", "ground"):
                if f["scene"].get(part, {}).get("image"):
                    f["scene"][part]["image"] = str(self.root / f["scene"][part]["image"])
            side = self.root / rel.replace(".png", ".field.json")
            side.parent.mkdir(parents=True, exist_ok=True)
            side.write_text(json.dumps(f))
            files = ["--field", side]
        else:
            files = self.files(spec)
            if isinstance(files, str):
                return {"ok": False, "error": files}
        job = self.start("helios-picture", [str(ht.HELIOS_PY), str(SCRIPT), *map(str, files), "--png",
                                            str(self.root / rel), *cam, *(["--exact"] if exact else [])],
                           None, self.jobs)
        if not job.get("ok"):
            return {"ok": False, "error": job.get("error", "the Helios job did not start")}
        s = ht.status(job["job_id"], tail=5, jobs=self.jobs, wait=wait * (4 if spec.get("type") == "field3d" else 1),
                      poll=0.5)
        if s.get("state") != "done" or not (self.root / rel).is_file():
            return {"ok": False, "error": f"Helios did not draw it ({s.get('state')}): "
                    + " | ".join(s.get("log_tail", [])[-3:])[:500], "job": job["job_id"]}
        return {"ok": True, "image": rel, "job": job["job_id"]}

    def window(self, spec: dict) -> dict:
        """Open the panel's plants in Helios's own interactive window on this computer's screen. One at a time;
        it stays open until closed there, and nothing waits for it."""
        files = self.files(spec)
        if isinstance(files, str):
            return {"ok": False, "error": files}
        if self.window_proc is not None and self.window_proc.poll() is None:
            return {"ok": False, "error": "a Helios window is already open: close it first"}
        env = ht.clean_env()
        if not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
            return {"ok": False, "error": "the viewer's server has no screen to open a window on (no DISPLAY)"}
        log = self.root / OUT / f"window-{time.strftime('%Y%m%d-%H%M%S')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            self.window_proc = self.popen([str(ht.HELIOS_PY), str(SCRIPT), *map(str, files), "--window"],
                                          stdout=f, stderr=subprocess.STDOUT, cwd=self.root, env=env,
                                          start_new_session=True)
        return {"ok": True, "log": str(log.relative_to(self.root))}
