"""Pictures for the builder agent that are not part of any library record.

Kept apart from build.py and batch.py on purpose: those two are recorded inputs of every batch (their hashes are in the
batch header), so a change to them makes a library stale and `batch.py finish` regrows it. A change here changes
pictures only.

  organs   whole-plant side views with every organ in its own flat colour and a legend (organ, colour, how many):
           which surface Helios or the build file made into which card organ
  organ    close-ups framed on one card organ (as `build.py view`), for batch libraries as well as trials

A view first rebuilds the plant from its own record (a batch library: its row in plants.jsonl and its batch header; a
trial: its manifest) and compares the rebuilt measurements with the stored ones. A plant that no longer rebuilds to
its record (its build file or card changed since) is not drawn: the picture would show another plant.

Usage (Helios venv):
  views.py organs <library or trial> --plants 0,3 --out DIR
  views.py organ  <library or trial> --organ inflorescence --plants 0,3 --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import library_core as core  # noqa: E402

ROOT = core.ROOT

# flat colours, far apart in hue and lightness; given out in order (the main stem first, then by name)
PALETTE = [(0.12, 0.30, 0.70), (0.85, 0.20, 0.15), (0.20, 0.65, 0.25), (0.95, 0.70, 0.10), (0.55, 0.25, 0.70),
           (0.10, 0.70, 0.75), (0.95, 0.45, 0.70), (0.55, 0.40, 0.20), (0.60, 0.85, 0.30), (0.40, 0.40, 0.40),
           (0.95, 0.55, 0.20), (0.30, 0.15, 0.45)]
OTHER = (0.85, 0.85, 0.85)   # surfaces no organ claims (drawn pale grey, listed as "unnamed")
MAIN = "main stem"
SIZE = (720, 1280)           # px: the reviewer's side-view size (batch.REVIEW_SIDE), so thin stalks stay visible           # legend name of the main shoot's tube when the card's axis is Helios's stem


# ---- which primitive is which organ --------------------------------------------------------------------------------

def _nearest(points: np.ndarray, lines: list[np.ndarray]) -> int:
    """Index of the centreline closest (mean nearest-point distance) to a set of points."""
    pts = points[:: max(1, len(points) // 200)]
    best, which = np.inf, 0
    for k, line in enumerate(lines):
        if line is None or not len(line):
            continue
        d = np.sqrt(((pts[:, None, :] - line[None, :, :]) ** 2).sum(-1)).min(1).mean()
        if d < best:
            best, which = d, k
    return which


def organ_uuids(built, link: dict) -> tuple[dict, dict]:
    """{legend name: [primitive uuids]} and {legend name: how many objects or instances}, named as the check names
    organs (build.named_organs): Helios's organ objects under the card names LINK `organs` gives them, its shoot
    tubes as the main stem and the other shoots, then every primitive tagged part=<organ> in place of whatever it
    was (the tag is the build file's own statement of what the geometry is). The rest: "unnamed"."""
    import build as bld
    ctx, pa, pid = built
    names = link.get("organs") or {}
    who: dict = {}      # uuid -> legend name
    objs: dict = {}     # legend name -> [[uuids of one object]]
    if pid is not None and hasattr(pa, "getAllShootIDs"):
        shoots = pa.getAllShootIDs(pid)
        rank0 = [k for k in shoots if pa.getShoot(pid, k)["rank"] == 0]
        main = max(rank0, key=lambda k: pa.getShootNodeCount(pid, k)) if rank0 else None
        lines = [bld._xyz(pa.getShootInternodeVertices(pid, k)) for k in shoots]
        stem, branch = names.get("stem", "stem"), names.get("branch", "branch")
        axis_is_stem = bld.main_axis(link) == stem
        for obj in pa.getPlantInternodeObjectIDs(pid):
            uu = list(ctx.getObjectPrimitiveUUIDs(obj))
            flat, _ = ctx.getPrimitiveVertices(uu)
            k = shoots[_nearest(np.asarray(flat, float).reshape(-1, 3), lines)]
            name = (MAIN if axis_is_stem else stem) if k == main else branch
            objs.setdefault(name, []).append(uu)
            for u in uu:
                who[u] = name
        for organ, getter in bld.HELIOS_ORGANS.items():
            name = names.get(organ, organ)
            for obj in getattr(pa, getter)(pid):
                uu = list(ctx.getObjectPrimitiveUUIDs(obj))
                objs.setdefault(name, []).append(uu)
                for u in uu:
                    who[u] = name
    tagged: dict = {}
    for u in ctx.getAllUUIDs():
        part = ctx.getPrimitiveData(u, "part", str) if ctx.doesPrimitiveDataExist(u, "part") else None
        if part:
            who[u] = part
            key = tuple(ctx.getPrimitiveData(u, t, int) for t in bld.INSTANCE_TAGS if ctx.doesPrimitiveDataExist(u, t))
            tagged.setdefault(part, set()).add(key)
    # objects count under a name only while some of their surface still has it (a leaf tagged flag_leaf by the
    # build file counts as a flag leaf, not also as a leaf)
    count = {name: sum(any(who.get(u) == name for u in uu) for uu in lst) for name, lst in objs.items()}
    count.update({part: len(keys) for part, keys in tagged.items()})
    out: dict = {}
    for u in ctx.getAllUUIDs():
        out.setdefault(who.get(u, "unnamed"), []).append(u)
    count = {k: v for k, v in count.items() if k in out}
    count["unnamed"] = 0
    return out, count


def colours_for(names, axis: str | None = None) -> dict:
    """A fixed colour per legend name: the main stem (or the card's axis) first, then the others by name; past the
    palette, names repeat colours in order. "unnamed" is always pale grey."""
    first = [n for n in (MAIN, axis) if n and n in names]
    rest = sorted(n for n in names if n not in first and n != "unnamed")
    col = {n: PALETTE[k % len(PALETTE)] for k, n in enumerate(first + rest)}
    if "unnamed" in names:
        col["unnamed"] = OTHER
    return col


def paint(built, groups: dict, colours: dict) -> None:
    """Every primitive in its organ's flat colour (textures switched off)."""
    from pyhelios.types import RGBcolor
    ctx = built[0]
    for name, uu in groups.items():
        if not uu:
            continue
        ctx.overridePrimitiveTextureColor(uu)
        ctx.setPrimitiveColor(uu, RGBcolor(*colours[name]))


def legend_rows(groups: dict, count: dict, colours: dict, area=None) -> list[tuple]:
    """(name, colour, how many, share of the plant's surface area), in the order of `colours`. area(uuids) -> m2;
    without it the share is of primitives."""
    size = {n: (area(uu) if area else len(uu)) for n, uu in groups.items()}
    total = sum(size.values()) or 1
    return [(n, colours[n], count.get(n, 0), size[n] / total) for n in colours if n in groups]


def surface_area(ctx):
    """m2 of a list of primitives (one call when the Context has it)."""
    if hasattr(ctx, "sumPrimitiveSurfaceArea"):
        return lambda uu: float(ctx.sumPrimitiveSurfaceArea(uu)) if uu else 0.0
    return lambda uu: float(sum(ctx.getPrimitiveArea(u) for u in uu))


def _pad(im, width: int):
    from PIL import Image
    out = Image.new("RGB", (width, im.height), "white")
    out.paste(im, ((width - im.width) // 2, 0))
    return out


def draw_legend(path: Path, rows: list[tuple], title: str) -> None:
    """The legend under the picture: a swatch, the organ, how many objects (or tagged instances), share of the
    surface primitives."""
    from PIL import Image, ImageChops, ImageDraw, ImageFont
    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).convert("L").point(lambda v: 255 * (v > 8)).getbbox()
    if box:   # the plant and a margin, not the whole frame
        m = 20
        im = im.crop((max(0, box[0] - m), max(0, box[1] - m), min(im.width, box[2] + m), min(im.height, box[3] + m)))
        im = im if im.width >= 460 else _pad(im, 460)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    line = 30
    out = Image.new("RGB", (im.width, im.height + 36 + line * len(rows) + 8), "white")
    out.paste(im, (0, 36))
    d = ImageDraw.Draw(out)
    d.text((8, 6), title, fill=(20, 20, 20), font=font)
    y = im.height + 44
    for name, c, n, share in rows:
        d.rectangle([8, y + 3, 30, y + 25], fill=tuple(int(255 * v) for v in c), outline=(60, 60, 60))
        label = name if name == "unnamed" else f"{name}: {n}"
        d.text((40, y + 2), f"{label}  ({share:.0%} of the surface)", fill=(20, 20, 20), font=font)
        y += line
    out.save(path)


# ---- rebuilding a plant as recorded --------------------------------------------------------------------------------

def is_batch_library(lib: Path) -> bool:
    return (lib / "batches").is_dir()


def plant_row(lib: Path, spec: str) -> tuple[str, dict, dict | None]:
    """The stored record of a plant: a number is a plant of the library (its plants.jsonl, as everywhere else);
    `b24:3` is plant 3 of batch b24 (kept or not, in the library or superseded). Returns (name, row, batch header or
    None for a trial)."""
    spec = str(spec).strip()
    if ":" in spec:
        bid, j = spec.split(":", 1)
        f = lib / "batches" / f"{bid}.jsonl"
        if not f.is_file():
            raise ValueError(f"no batch {bid} in {lib.name}")
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        j = int(j)
        if not 0 <= j < len(rows):
            raise ValueError(f"batch {bid} has plants 0 to {len(rows) - 1}")
        row = {**rows[j], "batch": bid, "batch_plant": j}
        return f"{bid}:{j}", row, yaml.safe_load((lib / "batches" / f"{bid}.yaml").read_text())
    i = int(spec)
    rows = [json.loads(x) for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()]
    if not 0 <= i < len(rows):
        raise ValueError(f"no plant {i} (the library has {len(rows)}: 0 to {len(rows) - 1})")
    row = rows[i]
    head = yaml.safe_load((lib / "batches" / f"{row['batch']}.yaml").read_text()) if is_batch_library(lib) else None
    return str(i), row, head


def build_file_for(link_dir: Path, sha: str | None) -> Path:
    """The build file with the recorded hash: the current foundation.py, else a copy the launcher kept of an earlier
    round (rounds/<round>.py next to it). Falls back to the current file (the record check then decides)."""
    cur = link_dir / "foundation.py"
    for f in [cur, *sorted((link_dir / "rounds").glob("*.py"))]:
        if sha and f.is_file() and core.sha256(f) == sha:
            return f
    return cur


def load_build_file(link_dir: Path, f: Path):
    """(module, LINK) of a build file that may be a round copy: LINK read from that file, the module imported from
    it, with the same import paths as library_core.load_foundation."""
    import importlib.util
    import shutil
    import tempfile
    if f.resolve() == (link_dir / "foundation.py").resolve():
        return core.load_foundation(link_dir), core.read_link(link_dir)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(f, Path(tmp) / "foundation.py")
        link = core.read_link(Path(tmp))
    for d in (Path(core.__file__).resolve().parent, link_dir.parent / "prototypes"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    name = f"foundation_{link_dir.name}_{core.sha256(f)[:12]}"
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, link


def rebuild(lib: Path, spec):
    """(name, record, built, link, foundation, plant type) of one plant rebuilt as recorded (plant_row names it),
    with the build file it was grown from (build_file_for); raises ValueError with the reason if it cannot be, or if
    it does not rebuild to its record."""
    import build as bld
    name, row, head = plant_row(lib, spec)
    if head is not None:
        inp = head["inputs"]["foundation"]
        ptype, age, j = head["plant_type"], head["design"]["age_days"], row["batch_plant"]
    else:
        man = yaml.safe_load((lib / "manifest.yaml").read_text())
        inp = man["inputs"].get("foundation") or {}
        ptype, age, j = man["variant"], man["build"]["age_days"], row.get("i", int(name))
    link_dir = (ROOT / inp["path"]).parent if inp.get("path") else core.link_dir_of(man)
    fd, link = load_build_file(link_dir, build_file_for(link_dir, inp.get("sha256")))
    p = {"group": row["group"], "targets": row["targets"], "card_rows": row.get("card_rows", {}),
         "forms": row.get("forms")}
    rec, built = bld.plant_record(fd, link, p, j, row["seed"], ptype, age)
    skip = ("i", "j", "card_rows", "batch", "batch_plant")
    d = bld.differences({k: v for k, v in row.items() if k in rec and k not in skip},
                        {k: v for k, v in rec.items() if k in row and k not in skip})
    if d:
        raise ValueError(f"plant {name} does not rebuild to its record (its build file or card changed since and no "
                         f"copy of the old one is kept; {len(d)} differences, first: {'; '.join(d[:2])})")
    return name, rec, built, link, fd, ptype


def file_tag(name: str) -> str:
    """A plant's name in file names: library plants as 003, batch plants as b24_3."""
    return f"{int(name):03d}" if name.isdigit() else name.replace(":", "_")


def side_height(fd, built) -> float:
    import batch
    return batch.side_frame(fd, batch.top_of(built))


# ---- commands ------------------------------------------------------------------------------------------------------

def cmd_organs(a) -> None:
    import build as bld
    lib = a.library.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in a.plants.split(","):
        try:
            i, rec, built, link, fd, ptype = rebuild(lib, spec)
        except ValueError as e:
            print(f"plant {spec}: {e}", flush=True)
            continue
        groups, count = organ_uuids(built, link)
        colours = colours_for(groups, bld.main_axis(link))
        paint(built, groups, colours)
        f = a.out / f"organs_{file_tag(i)}.png"
        bld.render(built, f, height_m=side_height(fd, built), size=SIZE)
        h = rec.get("measured", {}).get("plant_height")
        draw_legend(f, legend_rows(groups, count, colours, surface_area(built[0])),
                    f"plant {i} ({ptype})" + (f", {h:.2f} m" if h else ""))
        print(f"plant {i}: {f} " + ", ".join(f"{n} {count.get(n, 0)}" for n in colours), flush=True)


def cmd_organ(a) -> None:
    import build as bld
    lib = a.library.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in a.plants.split(","):
        try:
            i, _, built, link, _, _ = rebuild(lib, spec)
        except ValueError as e:
            print(f"plant {spec}: {e}", flush=True)
            continue
        pts = bld.organ_instance(built, link, a.organ)     # one instance: the largest
        if pts is None or not len(pts):
            print(f"plant {i}: no {a.organ} (no primitive tagged part={a.organ}, and no Helios organ mapped to it)")
            continue
        look, dist = bld.organ_close_up(pts)
        f = a.out / f"organ_{a.organ}_{file_tag(i)}.png"
        bld.render(built, f, look=look, distance=dist)
        print(f"plant {i}: {f} ({len(pts)} points, box {np.round(pts.max(0) - pts.min(0), 3).tolist()} m)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("organs", help="whole-plant side views, each organ in its own colour, with a legend")
    o.add_argument("library", type=Path)
    o.add_argument("--plants", default="0,1,2")
    o.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("organ", help="close-ups framed on one card organ")
    c.add_argument("library", type=Path)
    c.add_argument("--organ", required=True)
    c.add_argument("--plants", default="0,1,2")
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"organs": cmd_organs, "organ": cmd_organ}[a.cmd](a)


if __name__ == "__main__":
    main()
