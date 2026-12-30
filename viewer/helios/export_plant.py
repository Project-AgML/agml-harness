"""Rebuild plants of a crop library in Helios from their records and save each as a GLB for the viewer.

    sim/.venv-helios/bin/python viewer/helios/export_plant.py LIBRARY OUT_DIR --plants 0,3
    sim/.venv-helios/bin/python viewer/helios/export_plant.py LIBRARY EDIT_DIR --edit EDIT_ID

Each plant is built by the library's own code (sim/library/build.py plant_record) from the targets, seed, plant type
and age in its record, then compared with that record as `check.py --rebuild` does. OUT_DIR gets, per plant:
  plant_000.glb    the mesh, one node per organ
  plant_000.json   what it was made from: the record's hash, whether the rebuilt plant matches the record, the inputs
                   and which of them changed since the library was grown, software versions
With --edit, the plant is built from the edited record in EDIT_DIR/edit.json (the viewer's edits.py) instead of the
library's, and saved as EDIT_DIR/plant.glb and plant.json; its differences are from the edited record.
Every plant's JSON also lists Helios's shoot settings as its build file left them (`helios_shoots`: per shoot type,
each numeric setting; ShootHook). An edit may override some (edit.json `helios`: {shoot type: {path: value}}): the
plant is calibrated as usual without them, then built once more with them on top of the build file's own settings,
and measured again. Those overrides bypass the card and the build file.
--stage B builds a staged library's plants at BBCH B (plant_000_sB.glb): calibrated at the last stage as the library
grew them, then built at B's age (export.grow). A record may carry its own changes (a custom library's, or an edit's):
`helios_overrides` (on every stage) and `stage_overrides` {bbch: {targets, forms, card_rows, helios}} (at that stage
only). Blades a build file coloured with a colour texture (ripening, wax) keep that colour (colour_textures).
The library is only read. Run by the viewer as a job (helios_tools.start: one Helios job at a time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "sim/library")]
import glb  # noqa: E402

TAGS = ("part", "spike_part", "pod_part")     # string tags the build files put on their own geometry, first one wins


def organ_of(built, link: dict, uuids: list[int]) -> np.ndarray:
    """The organ of every primitive: its tag if it has one, else the Helios organ it belongs to under the name LINK
    `organs` gives it. Helios's internodes all count as the stem (tillers and branches are not told apart)."""
    import build as bld
    ctx, pa, pid = built
    names = link.get("organs") or {}
    organ: dict = {}
    if pid is not None and hasattr(pa, "getPlantInternodeObjectIDs"):
        getters = {"stem": "getPlantInternodeObjectIDs", **bld.HELIOS_ORGANS}
        for name, getter in getters.items():
            for obj in getattr(pa, getter)(pid):
                organ.update(dict.fromkeys(ctx.getObjectPrimitiveUUIDs(obj), names.get(name, name)))
    for u in uuids:
        tag = next((ctx.getPrimitiveData(u, t, str) for t in TAGS if ctx.doesPrimitiveDataExist(u, t)), None)
        if tag:
            organ[u] = tag
    return np.array([organ.get(u, "other") for u in uuids], object)


def texture_file(name: str) -> Path | None:
    """The file of a Helios texture path (absolute, or relative to the folders Helios looks in)."""
    for p in (Path(name), ROOT / name):
        if p.is_file():
            return p
    package = Path(find_spec("pyhelios").origin).parent
    for p in (package / name, package / "assets/build" / name):
        if p.is_file():
            return p
    return next(package.rglob(Path(name).name), None)


_MEAN: dict = {}


def mean_colour(path: Path) -> np.ndarray:
    """The mean colour (0-1) of a colour texture's opaque pixels."""
    if path not in _MEAN:
        from PIL import Image
        im = np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255
        a = im[..., 3] > 0.5
        _MEAN[path] = im[..., :3][a].mean(0) if a.any() else im[..., :3].reshape(-1, 3).mean(0)
    return _MEAN[path]


def colour_textures(ctx, uuids: list[int]) -> dict[int, np.ndarray]:
    """{index in uuids: colour} of primitives a build file coloured with Context.setPrimitiveColorTexture (29 Dec:
    ripening and wax blades). The shape texture alone (what resolveMaterialTextures gives) would leave them green:
    they are exported as that shape's outline in the colour texture's mean colour."""
    get = getattr(ctx, "getPrimitiveColorTextureFile", None)
    out = {}
    if get is None:
        return out
    for k, u in enumerate(uuids):
        f = get(u)
        path = (Path(f) if Path(f).is_file() else texture_file(f)) if f else None
        if path is not None:
            out[k] = mean_colour(path)
    return out


def mesh_groups(built, link: dict) -> tuple[list[dict], dict]:
    """The plant's primitives grouped by organ and texture, for glb.write; and what could not be exported."""
    ctx = built[0]
    uuids = list(ctx.getAllUUIDs())
    flat, off = ctx.getPrimitiveVertices(uuids)
    verts, counts = np.asarray(flat, np.float32).reshape(-1, 3), np.diff(np.asarray(off, np.int64)) // 3
    vstart = np.asarray(off, np.int64)[:-1] // 3
    colors = np.array(ctx.getPrimitiveColor(uuids), np.float32).reshape(-1, 3)
    # Helios's own rule for export: a name starting "mask:" uses the texture's outline only, with the given colour
    textures = list(ctx.resolveMaterialTextures(uuids, colors))
    for k, rgb in colour_textures(ctx, uuids).items():    # ripening or wax colour: the outline, in its mean colour
        colors[k] = rgb
        if textures[k]:
            textures[k] = "mask:" + textures[k].removeprefix("mask:")
    uflat, uoff = ctx.getPrimitiveTextureUV(uuids)
    uflat, uoff = np.asarray(uflat, np.float32).reshape(-1, 2), np.asarray(uoff, np.int64) // 2
    organs = organ_of(built, link, uuids)
    files: dict = {"": None}
    groups: dict = {}
    skipped = 0
    for i, (organ, tex) in enumerate(zip(organs, textures)):
        if counts[i] not in (3, 4):
            skipped += 1
            continue
        name = tex.removeprefix("mask:")
        if name not in files:
            files[name] = texture_file(name)
        usable = files[name] is not None and (uoff[i + 1] - uoff[i] == counts[i] or counts[i] == 4)
        groups.setdefault((organ, name if usable else "", usable and tex.startswith("mask:")), []).append(i)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)      # a patch without its own UVs
    out = []
    for (organ, name, mask), idx in groups.items():
        take = np.concatenate([np.arange(vstart[i], vstart[i] + counts[i]) for i in idx])
        g = {"organ": organ, "vertices": verts[take], "counts": counts[idx], "colors": colors[idx],
             "texture": files[name], "mask": mask}
        if name:
            g["uv"] = np.concatenate([uflat[uoff[i]:uoff[i + 1]] if uoff[i + 1] - uoff[i] == counts[i] else corners
                                      for i in idx])
        out.append(g)
    return out, {"primitives": len(uuids), "skipped": skipped,
                 "textures_not_found": sorted(n for n, f in files.items() if n and f is None)}


# Helios shoot settings that are not shapes or sizes: how finely a part is meshed, prototype counts, file names
SKIP = ("unique_prototypes", "subdivisions", "radial_subdivisions", "length_segments", "petioles_per_internode")


def flat(sp: dict, prefix: str = "") -> dict:
    """The numeric settings of a shoot type: {path: {value, distribution, parameters}}; value is a distribution's
    middle (constant: its value; uniform: the mean of its bounds; others: their first parameter)."""
    out = {}
    for k, v in sp.items():
        path = f"{prefix}.{k}" if prefix else k
        if k in SKIP or k.endswith("_file"):
            continue
        if isinstance(v, dict) and "distribution" in v:
            ps = [float(x) for x in v.get("parameters") or [] if isinstance(x, (int, float))]
            if ps:
                mid = sum(ps[:2]) / 2 if v["distribution"] == "uniform" and len(ps) >= 2 else ps[0]
                out[path] = {"value": mid, "distribution": v["distribution"], "parameters": ps}
        elif isinstance(v, dict):
            out.update(flat(v, path))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[path] = {"value": float(v), "distribution": "int" if isinstance(v, int) else "number",
                         "parameters": [float(v)]}
    return out


def apply(sp: dict, overrides: dict) -> dict:
    """Set settings by path: a distribution becomes constant at the value, a plain number takes it."""
    for path, value in overrides.items():
        *head, last = path.split(".")
        d = sp
        for k in head:
            d = d[k]
        if isinstance(d[last], dict) and "distribution" in d[last]:
            d[last] = {**d[last], "distribution": "constant", "parameters": [float(value)]}
        elif isinstance(d[last], bool) or not isinstance(d[last], (int, float)):
            raise ValueError(f"{path} is not a numeric Helios setting")
        else:
            d[last] = int(round(value)) if isinstance(d[last], int) else float(value)
    return sp


class ShootHook:
    """Watches Helios's PlantArchitecture while a build file builds: records each shoot type's settings as they are
    defined, and (when active) applies overrides on top of whatever the build file set."""

    def __init__(self, overrides: dict | None = None):
        self.overrides, self.active, self.shoots = overrides or {}, False, {}

    def install(self) -> None:
        import copy
        from pyhelios import PlantArchitecture as PA
        load, define, hook = PA.loadPlantModelFromLibrary, PA.defineShootType, self

        def loaded(pa, label, *a, **k):
            out = load(pa, label, *a, **k)
            hook.shoots = {}
            for t in pa.listShootTypeLabels():
                sp = pa.getCurrentShootParameters(t)
                if hook.active and t in hook.overrides:
                    define(pa, t, apply(sp, hook.overrides[t]))
                hook.shoots[t] = flat(sp)
            return out

        def defined(pa, label, parameters, *a, **k):
            if isinstance(parameters, dict):
                parameters = copy.deepcopy(parameters)
                if hook.active and label in hook.overrides:
                    apply(parameters, hook.overrides[label])
                hook.shoots[label] = flat(parameters)
            return define(pa, label, parameters, *a, **k)

        PA.loadPlantModelFromLibrary, PA.defineShootType = loaded, defined


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def growth(lib: Path, man: dict, rec: dict) -> tuple[str, float, int]:
    """(plant type or variant, age in days, index the plant was built with) for either kind of library. A custom
    library (a version saved in the viewer, viewer/src/agml_viewer/versions.py) reads its plants' batches in the
    library it was first made from (`batches_from`)."""
    if man.get("kind") in ("batches", "custom"):
        home = ROOT / man["batches_from"] if man.get("kind") == "custom" else lib
        head = yaml.safe_load((home / "batches" / f"{rec['batch']}.yaml").read_text())
        return head["plant_type"], head["design"]["age_days"], rec["batch_plant"]
    return man["variant"], man["build"]["age_days"], rec["i"]


def stage_ages(man: dict, age: float) -> dict[int, float]:
    """{bbch: age in days} of a staged library; {0: age} for a library grown at one age (0: its only 'stage')."""
    return {int(b): float(d) for b, d in man["stages"].items()} if man.get("stages") else {0: float(age)}


def at_stage(rec: dict, b: int | None) -> tuple[dict, dict]:
    """What a plant is built from at stage b: (targets, group, card_rows, forms) and Helios overrides. A plant's own
    (its record's targets, forms, `helios_overrides`), with a change made for that stage only on top
    (`stage_overrides` {bbch: {targets, forms, card_rows, helios}}, from an edit limited to some stages). b None:
    the plant's own, without any stage's change."""
    p = {k: rec[k] for k in ("targets", "group", "card_rows")}
    p["forms"] = rec.get("forms")
    hel = {sh: dict(v) for sh, v in (rec.get("helios_overrides") or {}).items()}
    o = (rec.get("stage_overrides") or {}).get(str(b)) if b is not None else None
    if o:
        p["targets"] = {**p["targets"], **(o.get("targets") or {})}
        p["card_rows"] = {**(p["card_rows"] or {}), **(o.get("card_rows") or {})}
        p["forms"] = {**(p["forms"] or {}), **(o.get("forms") or {})} or None
        for sh, st in (o.get("helios") or {}).items():
            hel.setdefault(sh, {}).update(st)
    return p, hel


def grow(fd, link: dict, rec: dict, kind: str, index: int, ages: dict, hook, stages, on_built=None):
    """A plant built at some of its stages, as its library grew it. It is calibrated at the last stage from its own
    targets, without stage-only changes or Helios overrides (build.plant_record: the height knob); each stage asked
    for is then built at its age with that knob, its targets and forms at that stage and its Helios overrides
    (build.build_at), except the last stage when it has none of those, which is the calibrated build itself.
    Returns (plant_record's record, {bbch: {age, measured, extra, structure}}). on_built(bbch, built, extra) is called
    for each stage's build, the last stage first."""
    import build as bld
    last = max(ages)
    own, _ = at_stage(rec, None)
    hook.overrides, hook.active = {}, False
    base, built = bld.plant_record(fd, link, own, index, rec["seed"], kind, ages[last])
    k = base["height_knob"][fd.HEIGHT_KNOB["parameter"]]
    out = {}
    for b in sorted(stages, reverse=True):
        p, hel = at_stage(rec, b)
        if b == last and p == own and not hel:
            st, bt = {"age": ages[last], **{x: base[x] for x in ("measured", "extra", "structure") if x in base}}, built
        else:
            hook.overrides, hook.active = hel, True
            try:
                st, bt = bld.build_at(fd, link, p, rec["seed"], kind, ages[b], k)
            finally:
                hook.overrides, hook.active = {}, False
        out[b] = st
        if on_built:
            on_built(b, bt, st.get("extra"))
        del bt
    return base, out


def export(lib: Path, out: Path, plants: list[int], edit: dict | None = None, stage: int | None = None) -> int:
    import build as bld
    import library_core as core
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    now = {k: sha256(ROOT / v["path"]) if (ROOT / v["path"]).exists() else None for k, v in man["inputs"].items()}
    changed = [k for k, v in man["inputs"].items() if now[k] != v["sha256"]]
    link_dir = core.link_dir_of(man)
    fd, link = core.load_foundation(link_dir), core.read_link(link_dir)
    lines = {json.loads(x)["i"]: x for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()}
    if edit is not None:                     # the edited record in place of the library's, the library only read
        rec = dict(edit["record"])
        if edit.get("helios") and "helios_overrides" not in rec:      # an edit made before records carried them
            rec["helios_overrides"] = edit["helios"]
        lines = {edit["plant"]: json.dumps(rec)}
        plants = [edit["plant"]]
        stage = edit.get("stage", stage)
    out.mkdir(parents=True, exist_ok=True)
    hook = ShootHook()
    hook.install()
    failed = 0
    for i in plants:
        t0 = time.perf_counter()
        suffix = "" if stage is None or not man.get("stages") else f"_s{stage}"
        base = out / ("plant" if edit is not None else f"plant_{i:03d}{suffix}")
        base.with_suffix(".json").unlink(missing_ok=True)      # written last: its presence means the GLB is complete
        try:
            stored = json.loads(lines[i])
            kind, age, index = growth(lib, man, stored)
            ages = stage_ages(man, age)
            b = max(ages) if stage is None or not man.get("stages") else int(stage)
            if b not in ages:
                raise ValueError(f"stage {b} is not one of the library's (BBCH {', '.join(map(str, ages))})")
            kept = {}
            rec, sts = grow(fd, link, stored, kind, index, ages, hook, [b], lambda _, bt, __: kept.update(built=bt))
            built = kept["built"]
            own, hel = at_stage(stored, b)
            if b == max(ages) and own == at_stage(stored, None)[0] and not hel:   # as the library grew it
                same = [k for k in rec if k in stored and k != "i"]
                diff = bld.differences({k: stored[k] for k in same}, {k: rec[k] for k in same})
            else:            # a younger stage, or changes on top: compared with what the record says of that stage
                want = ((stored.get("stages") or {}).get(str(b)) or {}).get("measured") if man.get("stages") \
                    else stored.get("measured")
                diff = bld.differences({"measured": want}, {"measured": sts[b]["measured"]}) if want else []
            groups, notes = mesh_groups(built, link)
            meta = {"library": lib.relative_to(ROOT).as_posix(), "plant": i, "plant_type": kind,
                    "age_days": ages[b], **({"stage": b} if man.get("stages") else {}),
                    "seed": stored["seed"], "record_sha256": hashlib.sha256(lines[i].strip().encode()).hexdigest(),
                    **({"edit": edit["edit"], "original_record_sha256": edit["original_record_sha256"]} if edit else {}),
                    "matches_record": not diff, "differences": diff[:5], "inputs": man["inputs"],
                    "inputs_changed": changed, "inputs_now": now, "helios_shoots": hook.shoots,
                    "measured": sts[b]["measured"],
                    **({"helios_overrides": hel} if hel else {}),
                    **({"stage_change": stored["stage_overrides"][str(b)]}
                       if str(b) in (stored.get("stage_overrides") or {}) else {}),
                    "exporter": {f: sha256(HERE / f) for f in ("export_plant.py", "glb.py")},
                    "software": {"pyhelios": version("pyhelios3d"), "python": platform.python_version(),
                                 "numpy": np.__version__}, **notes}
            glb.write(base.with_suffix(".glb"), groups, {k: meta[k] for k in (
                "library", "plant", "seed", "record_sha256", "matches_record")})
            top = np.concatenate([g["vertices"] for g in groups])
            meta.update(height=float(top[:, 2].max()), organs=sorted({g["organ"] for g in groups}),
                        glb_sha256=sha256(base.with_suffix(".glb")), seconds=round(time.perf_counter() - t0, 1))
            base.with_suffix(".json").write_text(json.dumps(meta, indent=1))
            print(f"plant {i}{f' at BBCH {b}' if man.get('stages') else ''}: "
                  f"{'matches its record' if not diff else f'{len(diff)} differences from its record'}, "
                  f"{notes['primitives']} parts, {meta['seconds']} s", flush=True)
        except Exception as e:
            failed += 1
            traceback.print_exc()
            print(f"plant {i}: failed: {type(e).__name__}: {e}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plants", help="plant ids, comma-separated")
    p.add_argument("--edit", help="an edit's id: build its edited record (edit.json in OUT_DIR)")
    p.add_argument("--stage", type=int, help="a staged library's plants at this BBCH stage (default: the last)")
    a = p.parse_args()
    if bool(a.plants) == bool(a.edit):
        p.error("give --plants or --edit")
    e = json.loads((a.out / "edit.json").read_text()) if a.edit else None
    if e is not None and e["edit"] != a.edit:
        p.error(f"{a.out}/edit.json is edit {e['edit']}, not {a.edit}")
    sys.exit(export(a.library.resolve(), a.out.resolve(), [int(x) for x in a.plants.split(",")] if a.plants else [], e,
                  a.stage))
