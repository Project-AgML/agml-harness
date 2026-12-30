"""Show 3D files (GLB) the way Helios draws them: a picture from a camera, or Helios's own interactive window.

    sim/.venv-helios/bin/python viewer/helios/helios_view.py A.glb [B.glb ...] --png OUT.png [--camera ...]
    sim/.venv-helios/bin/python viewer/helios/helios_view.py A.glb [B.glb ...] --window

The files are loaded into one Helios context side by side as the viewer's 3D panel places them (left to right, on
the same ground, a gap of 12 % of the wider one), with the colours and leaf outlines they carry: a texture used only
as an outline (glb.py's mask) is coloured by the part's own colour (overridePrimitiveTextureColor), as Helios does.
Lighting is the one the library's renders use (sim/library/build.py render: Phong, light from (0.6, -0.4, 0.7),
white background).

--camera px,py,pz,tx,ty,tz is the camera's position and the point it looks at in the viewer's frame (three.js: y up),
as the panel sends it; --fov is its vertical field of view in degrees. --exact: Helios's exact colour mode (no 1.5x
colour boost, no tone mapping; light and shading as usual). Without --camera: build.render's oblique side
view of the whole group. Nothing is written but the picture.

    helios_view.py --field SPEC.json --png OUT.png --camera ...      a field, as the field panel shows it

SPEC is the field as the viewer checked it (made.py field: plants with their GLB paths, layout, scene), written by
helios_pictures.py. Helios draws the plants inside the camera's view, nearest first, up to --max-triangles (each plant is tens of
thousands of triangles: a whole field is too much for one Helios context), on the scene's ground (its texture tiled,
or its colour), under its sky panorama (setBackgroundSkyTexture), lit from its sun, with Helios's shadows
(phong_shadowed) when the scene asks for them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glb  # noqa: E402

GAP = 0.12
LIGHT = (0.6, -0.4, 0.7)


def place(files: list[Path]) -> list[tuple[list[dict], float]]:
    """Each file's parts and the x shift that puts it right of the one before (the 3D panel's layout)."""
    out, x = [], 0.0
    for f in files:
        parts = glb.read(f)
        v = np.concatenate([p["vertices"] for p in parts])
        lo, hi = v[:, 0].min(), v[:, 0].max()
        out.append((parts, x - lo))
        x += (hi - lo) + GAP * max(hi - lo, 0.1)
    return out


def load(ctx, placed, tmp: Path) -> np.ndarray:
    """Add every part to the context; returns all vertices (Helios frame) for framing the camera."""
    from pyhelios.types import RGBcolor
    every = []
    for k, (parts, dx) in enumerate(placed):
        for j, p in enumerate(parts):
            v = p["vertices"] + [dx, 0, 0]
            every.append(v)
            faces = p["faces"].astype(np.int64)
            face_rgb = p["colors"][faces[:, 0]] if p["colors"] is not None else None
            if p["texture"] is not None:
                png = tmp / f"tex_{k}_{j}.png"
                png.write_bytes(p["texture"])
                uuids = ctx.addTrianglesFromArraysTextured(v, faces, p["uv"], str(png))
                if p["mask"] and face_rgb is not None:
                    rounded = np.round(face_rgb, 3)
                    for c in np.unique(rounded, axis=0):
                        ids = [u for u, keep in zip(uuids, (rounded == c).all(1)) if keep]
                        ctx.setPrimitiveColor(ids, RGBcolor(*map(float, c)))
                    ctx.overridePrimitiveTextureColor(list(uuids))
            else:
                ctx.addTrianglesFromArrays(v, faces, face_rgb if face_rgb is not None else np.full((len(faces), 3), 0.5))
    return np.concatenate(every)


def to_helios(x: float, y: float, z: float) -> tuple[float, float, float]:
    """The viewer's frame (y up) to Helios's (z up): the inverse of glb.write's turn."""
    return x, -z, y


def turned(v: np.ndarray, deg: float, x: float, z: float) -> np.ndarray:
    """Vertices (Helios frame) of a plant turned `deg` about the vertical and set at (x, z) of the viewer's frame,
    as the field panel places it (three.js makeRotationY then a translation)."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    out = np.empty_like(v)
    out[:, 0] = v[:, 0] * c - v[:, 1] * s + x
    out[:, 1] = v[:, 0] * s + v[:, 1] * c - z
    out[:, 2] = v[:, 2]
    return out


def seen(layout: list, camera: list[float], fov: float, aspect: float, tallest: float, sizes: list[int],
         budget: int, most: int) -> list:
    """The spots inside the camera's view (a point up its stem, widened by its leaves' reach, inside the view's
    frustum), nearest first: (those drawn in full, while their triangles (sizes[kind]) fit in `budget` and up to `most`
    plants; the farther ones, drawn as cut-outs as the field panel draws far plants)."""
    if not layout:
        return []
    p, t = np.array(camera[:3]), np.array(camera[3:])
    f = (t - p) / max(np.linalg.norm(t - p), 1e-9)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([1.0, 0.0, 0.0])
    u = np.cross(r, f)
    tv = math.tan(math.radians(fov) / 2)
    th = tv * aspect
    a = np.asarray(layout, dtype=float)
    reach = 0.3                                          # how far a plant's leaves reach round its stem
    inside = np.zeros(len(a), bool)
    for y in np.linspace(0, tallest, 5):                 # points up the plant: any one in view puts it in
        d = np.stack([a[:, 0], np.full(len(a), y), a[:, 1]], 1) - p
        depth, ahead = d @ f, np.maximum(d @ f, 0)
        inside |= ((depth > -reach) & (np.abs(d @ r) <= ahead * th + reach)
                   & (np.abs(d @ u) <= ahead * tv + reach))
    d = np.stack([a[:, 0], np.full(len(a), tallest / 2), a[:, 1]], 1) - p
    order = np.argsort(np.linalg.norm(d, axis=1))
    keep, far, used, full = [], [], 0, True
    for i in order:
        if not inside[i]:
            continue
        n = sizes[int(a[i, 3])]
        if full and (used + n > budget or len(keep) >= most):
            full = False
        if full:
            keep.append(layout[i])
            used += n
        else:
            far.append(layout[i])
    return keep, far


def load_field(ctx, spec: dict, camera: list[float], fov: float, aspect: float, budget: int, most: int,
               tmp: Path) -> tuple[int, float]:
    """Add the seen plants and the ground of a field to the context; returns how many plants and how far they reach
    from the camera (m)."""
    from pyhelios.types import RGBcolor, vec2, vec3
    kinds = [glb.read(Path(x["mesh"])) for x in spec["plants"]]
    tallest = max(float(np.concatenate([q["vertices"] for q in parts])[:, 2].max()) for parts in kinds)
    sizes = [sum(len(q["faces"]) for q in parts) for parts in kinds]
    chosen, far = seen(spec["layout"], camera, fov, aspect, tallest, sizes, budget, most)
    reach = max((math.hypot(s[0] - camera[0], s[1] - camera[2]) for s in chosen), default=0.0)
    textures = {}
    for n, (x, z, deg, k) in enumerate(chosen):
        for j, q in enumerate(kinds[int(k)]):
            v = turned(q["vertices"], deg, x, z)
            faces = q["faces"].astype(np.int64)
            rgb = q["colors"][faces[:, 0]] if q["colors"] is not None else None
            if q["texture"] is not None:
                png = textures.get((k, j))
                if png is None:
                    png = textures[(k, j)] = tmp / f"tex_{int(k)}_{j}.png"
                    png.write_bytes(q["texture"])
                uuids = ctx.addTrianglesFromArraysTextured(v, faces, q["uv"], str(png))
                if q["mask"] and rgb is not None:
                    rounded = np.round(rgb, 3)
                    for c in np.unique(rounded, axis=0):
                        ctx.setPrimitiveColor([u for u, keep in zip(uuids, (rounded == c).all(1)) if keep],
                                              RGBcolor(*map(float, c)))
                    ctx.overridePrimitiveTextureColor(list(uuids))
            else:
                ctx.addTrianglesFromArrays(v, faces, rgb if rgb is not None else np.full((len(faces), 3), 0.5))
    # the farther plants in view: two crossed cut-outs each (pictures of the plant from two sides), as the panel does
    if far:
        from pyhelios.types import SphericalCoord
        cuts = {}
        for x, z, deg, k in far:
            k = int(k)
            if k not in cuts:
                cuts[k] = cut_outs(kinds[k], tmp / f"cut_{k}")
            (r, h), pngs = cuts[k]
            t = math.radians(deg)
            for png, az in zip(pngs, (-t, -t - math.pi / 2)):
                ctx.addPatchTextured(vec3(x, -z, h / 2), vec2(2 * r, h), str(png), rotation=SphericalCoord(1, -math.pi / 2, az))
    # the ground: the scene's texture (or colour) tiled finely under the field and the camera, and in coarse tiles out
    # to the scene's ground size, as the panel's ground reaches
    g = spec.get("scene", {}).get("ground", {})
    pts = np.array([[s[0], s[1]] for s in spec["layout"]] or [[0.0, 0.0]])
    lo, hi = pts.min(0) - 6, pts.max(0) + 6
    lo, hi = np.minimum(lo, [camera[0] - 4, camera[2] - 4]), np.maximum(hi, [camera[0] + 4, camera[2] + 4])
    size = float(g.get("size", 400))
    mid = (pts.min(0) + pts.max(0)) / 2
    c = g.get("color", "#7a5c3e")
    rgb = RGBcolor(*[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    if g.get("image"):
        tile = max(float(g.get("tile", 2.0)), float(max(hi - lo)) / 40)          # at most 40 x 40 fine tiles
        for i in range(int(math.ceil((hi[0] - lo[0]) / tile))):
            for j in range(int(math.ceil((hi[1] - lo[1]) / tile))):
                cx, cz = lo[0] + (i + 0.5) * tile, lo[1] + (j + 0.5) * tile
                ctx.addPatchTextured(vec3(cx, -cz, -0.002), vec2(tile, tile), str(g["image"]))
        big = max(20.0, size / 20)                                               # 20 x 20 coarse tiles, just below
        n = int(math.ceil(size / big))
        for i in range(n):
            for j in range(n):
                cx, cz = mid[0] - size / 2 + (i + 0.5) * big, mid[1] - size / 2 + (j + 0.5) * big
                ctx.addPatchTextured(vec3(cx, -cz, -0.02), vec2(big, big), str(g["image"]))
    else:
        ctx.addPatch(vec3(mid[0], -mid[1], -0.002), vec2(size, size), color=rgb)
    return len(chosen), reach, len(far)


def cut_outs(parts: list[dict], base: Path, height_px: int = 512) -> tuple[tuple[float, float], list[Path]]:
    """Two pictures of a plant (its own colours, unlit, on a see-through background), from the viewer's +z and +x as
    the field panel's cut-outs are, drawn by Helios's visualizer from far away with a narrow view (almost no
    perspective). Returns ((half width, height) in m, [png from +z, png from +x])."""
    from PIL import Image
    from pyhelios import Context, Visualizer
    from pyhelios.types import RGBcolor, vec3
    v = np.concatenate([q["vertices"] for q in parts])          # Helios's frame (z up), as glb.read gives
    r = max(0.02, float(np.abs(v[:, :2]).max()))
    h = max(0.02, float(v[:, 2].max()))
    w = max(64, min(1024, round(height_px * 2 * r / h)))
    ctx = Context()
    base.mkdir(parents=True, exist_ok=True)                     # its textures apart from the field's
    load(ctx, [(parts, 0.0)], base)
    out = []
    for name, eye in (("z", (0.0, -60.0, h / 2)), ("x", (60.0, 0.0, h / 2))):
        png = base / f"from_{name}.png"
        vis = Visualizer(w, height_px, antialiasing_samples=1, headless=True)
        vis.buildContextGeometry(ctx)
        vis.setBackgroundColor(RGBcolor(1, 0, 1))
        vis.setLightingModel("none")
        vis.hideWatermark()
        vis.setCameraFieldOfView(math.degrees(2 * math.atan(h / 2 / 60.0)))
        vis.setCameraPosition(vec3(*eye), vec3(0.0, 0.0, h / 2))
        vis.printWindow(str(png))
        vis.closeWindow()
        a = np.asarray(Image.open(png).convert("RGBA")).copy()
        key = (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] > 200)          # the magenta background
        a[..., 3] = np.where(key, 0, 255).astype(np.uint8)
        Image.fromarray(a).save(png)
        out.append(png)
    return (r, h), out


BYTES_PER_TRIANGLE = 1100      # measured: 632 plants, 25 M triangles took 25 GB in Helios's context and visualizer


def triangles_that_fit(share: float = 0.3) -> int:
    """How many triangles fit in `share` of the memory available now (Linux /proc/meminfo; 4 M if unknown), so a
    field picture never pushes the computer out of memory while other work runs."""
    try:
        kb = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()
                  if x.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return 4_000_000
    return max(500_000, int(kb * 1024 * share / BYTES_PER_TRIANGLE))


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("files", nargs="*", type=Path)
    a.add_argument("--field", type=Path, help="a field as the viewer checked it (JSON)")
    a.add_argument("--max-plants", type=int, default=20000)
    a.add_argument("--max-triangles", type=float, default=6e6,
                   help="the field's plants in view, nearest first, up to this many triangles in all (lowered further "
                        "to fit the memory free now: Helios takes about 1 kB per triangle)")
    a.add_argument("--png", type=Path)
    a.add_argument("--window", action="store_true")
    a.add_argument("--camera", help="px,py,pz,tx,ty,tz in the viewer's frame (y up)")
    a.add_argument("--fov", type=float, default=35.0)
    a.add_argument("--size", default="1200x900")
    a.add_argument("--exact", action="store_true")
    a = a.parse_args()
    if bool(a.png) == a.window:
        a.error("give --png or --window")
    if bool(a.files) == bool(a.field):
        a.error("give GLB files or --field")
    if a.field and not a.camera:
        a.error("a field needs --camera")
    from pyhelios import Context, Visualizer
    from pyhelios.types import RGBcolor, vec3
    ctx = Context()
    with tempfile.TemporaryDirectory() as t:
        w, h = (int(x) for x in a.size.split("x"))
        scene = {}
        if a.field:
            spec = json.loads(a.field.read_text())
            scene = spec.get("scene", {})
            cam = [float(x) for x in a.camera.split(",")]
            budget = min(int(a.max_triangles), triangles_that_fit())
            n, reach, nfar = load_field(ctx, spec, cam, a.fov, w / h, budget, a.max_plants, Path(t))
            print(f"field: {n} of {len(spec['layout'])} plants in full (those in view, nearest first, out to "
                  f"{reach:.1f} m), {nfar} farther ones as cut-outs", flush=True)
            v = np.array([to_helios(*cam[:3]), to_helios(*cam[3:])])
        else:
            v = load(ctx, place(a.files), Path(t))
        vis = Visualizer(w, h, antialiasing_samples=8, headless=not a.window)
        vis.buildContextGeometry(ctx)
        sun = LIGHT
        if "sun" in scene:
            e, z = math.radians(scene["sun"].get("elevation", 45)), math.radians(scene["sun"].get("azimuth", 30))
            sun = to_helios(math.cos(e) * math.cos(z), math.sin(e), math.cos(e) * math.sin(z))
        if scene.get("sky", {}).get("image"):
            vis.setBackgroundSkyTexture(str(scene["sky"]["image"]), 100)
        elif scene.get("sky", {}).get("color"):
            c = scene["sky"]["color"]
            vis.setBackgroundColor(RGBcolor(*[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]))
        else:
            vis.setBackgroundColor(RGBcolor(1, 1, 1))
        vis.setLightingModel("phong_shadowed" if scene.get("shadows") else "phong")
        vis.setLightDirection(vec3(*sun))
        vis.hideWatermark()
        if a.exact:
            vis.enableExactColorMode()
        lo, hi = v.min(0), v.max(0)
        centre = (lo + hi) / 2
        if a.camera:
            c = [float(x) for x in a.camera.split(",")]
            vis.setCameraFieldOfView(a.fov)
            vis.setCameraPosition(vec3(*to_helios(*c[:3])), vec3(*to_helios(*c[3:])))
        else:                                    # build.render's oblique side view, widened to the whole group
            height = max(hi[2], 0.1)
            far = 1.45 * max(height, (hi[0] - lo[0]) * h / w)
            vis.setCameraFieldOfView(40)
            vis.setCameraPosition(vec3(centre[0] - 0.45 * far, centre[1] - 0.9 * far, height * 0.5),
                                  vec3(centre[0], centre[1], height * 0.5))
        if a.window:
            vis.plotInteractive()
        else:
            a.png.parent.mkdir(parents=True, exist_ok=True)
            vis.printWindow(str(a.png))
            print(f"wrote {a.png}", flush=True)
        vis.closeWindow()
    return 0


if __name__ == "__main__":
    sys.exit(main())
