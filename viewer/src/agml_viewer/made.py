"""Files an agent made, for the viewer to show: 3D meshes (GLB) and fields. The viewer builds none of them.

An agent (Claude Code or the chat model, with the agml server's tools and helios_run: viewer/helios/WORKSHOP.md)
writes them in a workspace, a run folder runs/viewer-*/ that is not an agent run of the loop. The viewer reads only
files under those folders.

    a mesh     any .glb, e.g. one plant at one growth stage; a .json beside it with the same name may say what it is
               ({"label", "height", "made_from", ...}): shown under the panel
    a field    a .json: {"plants": [{"mesh": "<.glb>", "label": "..."}],          (1 to MAX_KINDS meshes)
                         "layout": [[x, z, turn, k], ...],     x along the rows, z across them (m), turn (degrees
                                                               about the vertical), k: which of "plants"
                         "plot": {"length": m, "width": m},
                         "notes": "how it was made: spacing and where it came from, which plants, seed, ...",
                         "scene": {...}}                optional: how the field looks, the agent's choice (SCENE)
               mesh and image paths are relative to the field file's folder (or repository paths)

The scene (every part optional; without one: a pale sky, plain soil, a sun from the default direction, no shadows):
    "sky":     {"image": "<.jpg/.png>"} an equirectangular panorama (e.g. Poly Haven's tonemapped JPG), or
               {"color": "#rrggbb"}
    "ground":  {"image": "<.jpg/.png>", "tile": m (one image's size on the ground), "color": "#rrggbb" (tint, or the
               colour without an image), "size": m (the ground's width and length, centred on the field)}
    "sun":     {"elevation": degrees above the horizon, "azimuth": degrees from +x (along the rows) toward +z,
               "intensity": 0-10, "color": "#rrggbb"}
    "ambient": 0-5 (sky and ground light)
    "shadows": true/false
    "haze":    {"near": m, "far": m, "color": "#rrggbb"}     fades the distance
    "start":   {"x": m, "z": m, "height": m (eye height), "heading": degrees from +x toward +z, "walk": true/false}
               where the viewer puts you; walk: start walking (eye level) rather than looking from above
"""

from __future__ import annotations

import json
from pathlib import Path

MAX_KINDS = 12          # meshes in one field (each drawn once, repeated at its spots)
MAX_SPOTS = 20000
MAX_MESHES = 9          # side by side in one 3D panel
MAX_FILE = 200 * 2**20  # bytes of one GLB
IMAGES = (".jpg", ".jpeg", ".png")
MAX_IMAGE = 150 * 2**20
# each scene part: its numbers, (min, max)
SCENE_NUMBERS = {"ground": {"tile": (0.01, 1000), "size": (1, 100000)},
                 "sun": {"elevation": (-10, 90), "azimuth": (-360, 360), "intensity": (0, 10)},
                 "haze": {"near": (0, 100000), "far": (0.1, 100000)},
                 "start": {"x": (-100000, 100000), "z": (-100000, 100000), "height": (0.05, 1000),
                           "heading": (-360, 360)}}


class Made:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def allowed(self) -> list[Path]:
        return [p for p in sorted((self.root / "runs").glob("viewer-*")) if p.is_dir()]

    def path(self, rel: str, suffix: str, base: Path | None = None) -> Path | None:
        """The file, if it is under a workspace and has the suffix; rel may be relative to `base`."""
        if not isinstance(rel, str) or not rel:
            return None
        for start in ([base] if base else []) + [self.root]:
            p = (start / rel).resolve()
            if p.suffix == suffix and p.is_file() and any(p.is_relative_to(w) for w in self.allowed()):
                return p
        return None

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def image(self, rel: str, base: Path | None = None) -> Path | None:
        """A JPG or PNG under a workspace (rel may be relative to `base`)."""
        for suffix in IMAGES:
            if isinstance(rel, str) and rel.lower().endswith(suffix):
                p = self.path(rel, Path(rel).suffix, base)
                return p if p and p.stat().st_size <= MAX_IMAGE else None
        return None

    def scene(self, sc, base: Path) -> tuple[dict | None, str]:
        """The field's scene checked, with image paths as repository paths; (None, error) if it is wrong."""
        if sc is None:
            return {}, ""
        if not isinstance(sc, dict):
            return None, "scene: an object (sky, ground, sun, ambient, shadows, haze, start)"
        known = {"sky", "ground", "sun", "ambient", "shadows", "haze", "start"}
        if set(sc) - known:
            return None, f"scene: unknown {sorted(set(sc) - known)} (known: {sorted(known)})"
        out = {}
        is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        is_color = lambda v: isinstance(v, str) and len(v) == 7 and v[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in v[1:])
        for part in ("sky", "ground", "sun", "haze", "start"):
            if part not in sc:
                continue
            d = sc[part]
            if not isinstance(d, dict):
                return None, f"scene.{part}: an object"
            nums = SCENE_NUMBERS.get(part, {})
            allowed = set(nums) | {"color"} | ({"image"} if part in ("sky", "ground") else set()) | (
                {"walk"} if part == "start" else set())
            if set(d) - allowed:
                return None, f"scene.{part}: unknown {sorted(set(d) - allowed)} (known: {sorted(allowed)})"
            o = {}
            for k, (lo, hi) in nums.items():
                if k in d:
                    if not is_num(d[k]) or not lo <= d[k] <= hi:
                        return None, f"scene.{part}.{k}: a number from {lo} to {hi}"
                    o[k] = float(d[k])
            if "color" in d:
                if not is_color(d["color"]):
                    return None, f"scene.{part}.color: \"#rrggbb\""
                o["color"] = d["color"]
            if "image" in d:
                img = self.image(d["image"], base)
                if img is None:
                    return None, (f"scene.{part}.image: no JPG or PNG {d['image']!r} (up to {MAX_IMAGE >> 20} MB) in a "
                                  f"workspace; download one with asset_fetch")
                o["image"] = self.rel(img)
            if "walk" in d:
                if not isinstance(d["walk"], bool):
                    return None, "scene.start.walk: true or false"
                o["walk"] = d["walk"]
            if part == "haze" and o.get("far", 1e9) <= o.get("near", 0):
                return None, "scene.haze: far beyond near"
            out[part] = o
        if "ambient" in sc:
            if not is_num(sc["ambient"]) or not 0 <= sc["ambient"] <= 5:
                return None, "scene.ambient: a number from 0 to 5"
            out["ambient"] = float(sc["ambient"])
        if "shadows" in sc:
            if not isinstance(sc["shadows"], bool):
                return None, "scene.shadows: true or false"
            out["shadows"] = sc["shadows"]
        return out, ""

    def mesh(self, rel: str) -> dict:
        """{ok, path, meta} of a GLB, meta from the .json beside it if there is one."""
        p = self.path(rel, ".glb")
        if p is None:
            return {"ok": False, "error": f"no .glb {rel!r} in a workspace ({', '.join(self.rel(w) for w in self.allowed()) or 'none: runs/viewer-*/'})"}
        if p.stat().st_size > MAX_FILE:
            return {"ok": False, "error": f"{rel} is over {MAX_FILE >> 20} MB"}
        side = p.with_suffix(".json")
        meta = {}
        if side.is_file():
            try:
                meta = json.loads(side.read_text())
            except ValueError:
                meta = {}
        return {"ok": True, "path": self.rel(p), "meta": meta if isinstance(meta, dict) else {}}

    def field(self, rel: str) -> dict:
        """The field file, checked, with each mesh as a repository path; or {ok: False, error}."""
        p = self.path(rel, ".json")
        if p is None:
            return {"ok": False, "error": f"no .json {rel!r} in a workspace (runs/viewer-*/)"}
        try:
            f = json.loads(p.read_text())
        except ValueError as e:
            return {"ok": False, "error": f"{rel} is not JSON: {e}"}
        plants, layout, plot = f.get("plants"), f.get("layout"), f.get("plot")
        if not isinstance(plants, list) or not 1 <= len(plants) <= MAX_KINDS:
            return {"ok": False, "error": f"plants: a list of 1 to {MAX_KINDS} {{mesh, label}}"}
        meshes = []
        for k, x in enumerate(plants):
            m = self.path(x.get("mesh", "") if isinstance(x, dict) else "", ".glb", p.parent)
            if m is None:
                return {"ok": False, "error": f"plants[{k}].mesh: no .glb {x.get('mesh') if isinstance(x, dict) else x!r} "
                                              f"in a workspace"}
            meshes.append({"mesh": self.rel(m), "label": str(x.get("label") or m.stem)})
        if not isinstance(layout, list) or not 1 <= len(layout) <= MAX_SPOTS:
            return {"ok": False, "error": f"layout: a list of 1 to {MAX_SPOTS} [x, z, turn, k]"}
        for j, s in enumerate(layout):
            if not (isinstance(s, list) and len(s) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                for v in s) and int(s[3]) == s[3]
                    and 0 <= s[3] < len(meshes)):
                return {"ok": False, "error": f"layout[{j}]: [x, z, turn, k] with numbers and k from 0 to {len(meshes) - 1}"}
        if not (isinstance(plot, dict) and all(isinstance(plot.get(k), (int, float)) and plot[k] > 0
                                               for k in ("length", "width"))):
            return {"ok": False, "error": "plot: {length, width} in m"}
        scene, err = self.scene(f.get("scene"), p.parent)
        if scene is None:
            return {"ok": False, "error": err}
        counts = [0] * len(meshes)
        for s in layout:
            counts[int(s[3])] += 1
        return {"ok": True, "path": self.rel(p), "plants": meshes, "layout": layout,
                "plot": {"length": float(plot["length"]), "width": float(plot["width"])},
                "notes": str(f.get("notes") or ""), "counts": counts, "scene": scene}
