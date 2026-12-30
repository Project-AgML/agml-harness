"""What is on screen: an ordered list of panels, each a small JSON spec (panel type + data references, never HTML).

    markdown  {title, text}
    images    {title, images: [{src, caption}]}     src: an AgML website image, or an image file under sim/out/
    kb_page   {title, url, quotes, section}         the browser loads the page itself from /api/kb/page
    library   {title, library}                      the plants of a crop library, from /api/library
    (images may have `small`: true, for pictures to compare side by side)
    python    {title, run}                          a run_python result, from /api/python (pysandbox.py)
    card      {title, library}                      the crop card a library was grown from, from /api/card
    forms     {title, library, view}                plants by plant type and organ form, from /api/forms
    plants3d  {title, library, plants, edits}       meshes from /api/plant3d and /api/mesh (plants.py); edits: edited
                                                    plants (edits.py) shown after the library's, from ?edit=<id>
              {title, meshes: [{path, label}]}      or meshes an agent made (made.py), from ?made=<path>
    field3d   {title, field}                        a field an agent made (made.py): from /api/field?path=, its
                                                    meshes from /api/mesh?made=, each repeated at its spots
    view      {title, view}                         a view the model designed, in a locked frame from /view/<id> (views.py)

ViewState is only touched from the event loop (the viewer server's tools are async for this reason)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from agml_agent.helios_tools import ROOT

# Images load from these hosts only: a web address chosen by the model is a way to send data out of this computer.
IMAGE_HOSTS = ("project-agml.github.io",)
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_PANELS = 12


def local_image(path: str, root: Path = ROOT) -> Path | None:
    """The image file at `path` (repository-relative or absolute) if it is an image under sim/out/, else None."""
    base = (root / "sim/out").resolve()
    p = (root / path).resolve()          # an absolute `path` replaces root
    return p if p.is_relative_to(base) and p.suffix.lower() in IMAGE_TYPES and p.is_file() else None


def image_error(src: str, root: Path = ROOT) -> str | None:
    if "://" in src:
        u = urlsplit(src)
        if u.scheme == "https" and u.netloc in IMAGE_HOSTS:
            return None
        return f"{src}: images load only from {', '.join(IMAGE_HOSTS)} or from files under sim/out/"
    return None if local_image(src, root) else f"{src}: no such image under sim/out/"


class ViewState:
    def __init__(self) -> None:
        self.panels: list[dict] = []
        self.shown: list[str] = []       # the ids on screen, side by side in this order; the rest are only tabs
        self.status: dict[str, dict] = {}  # view panels: what the page reported (errors), not part of the spec
        self.listeners: list[Callable[[dict], None]] = []
        self._n = 0

    def snapshot(self) -> dict:
        return {"shown": list(self.shown), "panels": [dict(p) for p in self.panels]}

    def _changed(self) -> None:
        snap = self.snapshot()
        for f in list(self.listeners):
            f(snap)

    def _index(self, panel_id: str) -> int | None:
        return next((i for i, p in enumerate(self.panels) if p["id"] == panel_id), None)

    def show(self, spec: dict, replace: str = "") -> dict:
        """Open a panel, or put it in the place of panel `replace`. It joins panels standing side by side, and takes
        the place of a single one. Past MAX_PANELS the oldest panel closes."""
        out: dict = {"ok": True}
        if replace:
            i = self._index(replace)
            if i is None:
                return {"ok": False, "error": f"no panel {replace!r}; open: {[p['id'] for p in self.panels]}"}
            panel = {"id": replace, **spec}
            self.panels[i] = panel
        else:
            self._n += 1
            panel = {"id": f"p{self._n}", **spec}
            self.panels.append(panel)
        if panel["id"] not in self.shown:
            self.shown = [*(self.shown if len(self.shown) > 1 else []), panel["id"]]
        if len(self.panels) > MAX_PANELS:
            out["closed"] = self.panels.pop(0)["id"]
            self.shown = [p for p in self.shown if p != out["closed"]]
        self._changed()
        return {**out, "panel": panel["id"]}

    def close(self, panel_id: str) -> bool:
        i = self._index(panel_id)
        if i is None:
            return False
        del self.panels[i]
        self.shown = [p for p in self.shown if p != panel_id]
        if not self.shown and self.panels:
            self.shown = [self.panels[min(i, len(self.panels) - 1)]["id"]]
        self._changed()
        return True

    def clear(self) -> None:
        self.panels, self.shown = [], []
        self._changed()

    def arrange(self, panels: list[str]) -> str | None:
        """Put these panels on screen, side by side in this order; returns an error message or None."""
        unknown = [p for p in panels if self._index(p) is None]
        if unknown or not panels:
            return f"no panel {unknown}; open: {[p['id'] for p in self.panels]}" if unknown else "panels is empty"
        self.shown = list(dict.fromkeys(panels))
        self._changed()
        return None
