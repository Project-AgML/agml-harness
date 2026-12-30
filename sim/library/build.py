"""Build a crop library from a simulation link, or rebuild one to check it is reproducible (Helios environment).

    sim/.venv-helios/bin/python sim/library/build.py build LINK_DIR LIBRARY_DIR [--variant v2] [--n 50] [--seed 1]
        [--age DAYS] [--built-by WHO] [--renders DIR | --no-render] [--timelapse]
    sim/.venv-helios/bin/python sim/library/build.py rebuild LIBRARY_DIR [--plants 0,1,2]

build: LINK_DIR is cards/<set>/sim/<species>/: foundation.py with its LINK table (or, before 11 Dec 2026, link.yaml
+ foundation.py with variants, chosen by --variant). LIBRARY_DIR's last folder is the version (v1, v2, v1b, ...).
Trait targets are sampled from the card
the link names, each plant is built with the foundation code, its height calibrated, its traits measured and
(optionally) rendered. LIBRARY_DIR (e.g. library/poaceae/triticum_aestivum/v2) gets:
  manifest.yaml  every input with its sha256, software versions, git commit, sampling design, seed, plants' hash
  plants.jsonl   per plant: seed, group, targets, card rows, settings, height calibration, measured traits, extra
Versions are append-only: an existing LIBRARY_DIR is never overwritten. Renders go to --renders (default
sim/out/library/<LIBRARY_DIR relative to library/>), outside git; they can differ by GPU and driver, so they are not
part of the record.

rebuild: checks the inputs still hash as recorded, rebuilds the plants from the manifest alone (targets
re-sampled from the card and seed) and compares them with plants.jsonl. Exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import library_core as core  # noqa: E402

ROOT = core.ROOT
TOLERANCE = 1e-9   # relative, for numbers compared on rebuild


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def height_trait(fd) -> str:
    """The card trait a foundation's height is: HEIGHT_TRAIT if it sets one (e.g. pseudostem_height), else
    plant_height. Only for the progress line, the manifest and the report; the height solve uses height_target()."""
    return getattr(fd, "HEIGHT_TRAIT", "plant_height")


def _num(v) -> str:
    return f"{v:.3g}" if isinstance(v, (int, float)) else "?"   # in the card's unit for that trait


HELIOS_ORGANS = {"leaf": "getPlantLeafObjectIDs", "petiole": "getPlantPetioleObjectIDs",
                 "peduncle": "getPlantPeduncleObjectIDs", "flower": "getPlantFlowerObjectIDs",
                 "fruit": "getPlantFruitObjectIDs"}
INSTANCE_TAGS = ("instance", "leaf", "hand", "finger", "half")   # int tags that tell instances of a Python part apart


def _xyz(points) -> np.ndarray:
    return np.array([[p.x, p.y, p.z] if hasattr(p, "x") else list(p)[:3] for p in points], float).reshape(-1, 3)


def tagged_points(ctx) -> dict:
    """The primitives tagged part=<card organ> as {organ: [points of each instance]}, one instance per value of the
    int tags in INSTANCE_TAGS."""
    groups: dict = {}
    for u in ctx.getAllUUIDs():
        part = ctx.getPrimitiveData(u, "part", str) if ctx.doesPrimitiveDataExist(u, "part") else None
        if not part:
            continue
        key = tuple(ctx.getPrimitiveData(u, t, int) for t in INSTANCE_TAGS if ctx.doesPrimitiveDataExist(u, t))
        groups.setdefault(part, {}).setdefault(key, []).append(u)
    organs: dict = {}
    for part, inst in groups.items():
        for key in sorted(inst):
            flat, _ = ctx.getPrimitiveVertices(inst[key])
            organs.setdefault(part, []).append(np.asarray(flat, float).reshape(-1, 3))
    return organs


def organ_points(built) -> tuple[dict, dict, np.ndarray | None, np.ndarray | None]:
    """The organs of a built plant from both sources: (Helios organs, tagged organs, main-stem centreline, radius).
    Helios organs: a Helios plant's organ objects (leaf, petiole, peduncle, flower, fruit), its main shoot as `stem`
    (the rank-0 shoot with most nodes, with Helios's own radii) and other shoots as `branch`. Tagged organs: every
    primitive tagged part=<card organ>, Python geometry or tags added to a Helios plant. Both are always read (before
    12 Dec a Helios plant hid every tag, so an empty Helios plant hid the real geometry from the check)."""
    ctx, pa, pid = built
    helios: dict = {}
    centre = radius = None
    if pid is not None and hasattr(pa, "getAllShootIDs"):
        shoots = pa.getAllShootIDs(pid)
        rank0 = [k for k in shoots if pa.getShoot(pid, k)["rank"] == 0]
        main = max(rank0, key=lambda k: pa.getShootNodeCount(pid, k)) if rank0 else None
        for k in shoots:
            v = _xyz(pa.getShootInternodeVertices(pid, k))
            helios.setdefault("stem" if k == main else "branch", []).append(v)
            if k == main:
                centre, radius = v, np.asarray(pa.getShootInternodeRadii(pid, k), float)
        for name, getter in HELIOS_ORGANS.items():
            for obj in getattr(pa, getter)(pid):
                flat, _ = ctx.getPrimitiveVertices(list(ctx.getObjectPrimitiveUUIDs(obj)))
                helios.setdefault(name, []).append(np.asarray(flat, float).reshape(-1, 3))
    return helios, tagged_points(ctx), centre, radius


def named_organs(helios: dict, tagged: dict, link: dict) -> dict:
    """Card-named organs: Helios's names mapped by LINK `organs`, then each tagged organ in place of whatever Helios
    organs map to the same name (the tag is the agent's own statement of what the geometry is)."""
    names = link.get("organs") or {}
    named: dict = {}
    for k, v in helios.items():
        named.setdefault(names.get(k, k), []).extend(v)
    for k, v in tagged.items():
        named[k] = list(v)
    return named


def main_axis(link: dict) -> str:
    """The card organ that is the main stem: LINK `axis`, else the card name LINK `organs` gives Helios's stem."""
    return link.get("axis") or (link.get("organs") or {}).get("stem", "stem")


def structure(built, link: dict) -> dict:
    """Organ positions for the record (LINK foundations), named as the card names them (named_organs): Helios's
    organs mapped by LINK `organs`, tagged organs as tagged. The main stem is main_axis(link); Helios's own
    centreline and radii are used only when that organ is Helios's stem, otherwise they are estimated from its points."""
    helios, tagged, centre, radius = organ_points(built)
    named = named_organs(helios, tagged, link)
    axis = main_axis(link)
    from_helios_stem = axis not in tagged and "stem" in helios and (link.get("organs") or {}).get("stem", "stem") == axis
    rec = core.structure_record(named, axis, centre if from_helios_stem else None, radius if from_helios_stem else None)
    rec["tagged"] = sorted(tagged)
    return rec


def organ_cloud(built, link: dict, organ: str) -> np.ndarray | None:
    """Every point of one card organ on a built plant, as the check names it (named_organs: tags first, then the
    Helios organs LINK `organs` maps to it). None if the plant has none."""
    helios, tagged, _, _ = organ_points(built)
    pts = named_organs(helios, tagged, link).get(organ)
    return np.vstack(pts) if pts else None


def organ_instance(built, link: dict, organ: str) -> np.ndarray | None:
    """The points of one instance of a card organ, the largest (by the longest side of its box): what a close-up of
    a form frames. 24 Dec: framed on every instance at once, a close-up of the flag leaf of a plant with 12 tillers
    showed the whole top of the plant, and the reviewer could not judge the flag leaf's form."""
    helios, tagged, _, _ = organ_points(built)
    inst = [v for v in named_organs(helios, tagged, link).get(organ) or [] if len(v)]
    return max(inst, key=lambda v: float((v.max(0) - v.min(0)).max())) if inst else None


def organ_close_up(points: np.ndarray) -> tuple[list, float]:
    """Camera target and distance that frame an organ's points: the centre of their bounding box, far enough that
    the box's largest side fills about three quarters of the 30-degree close-up view."""
    lo, hi = points.min(0), points.max(0)
    return ((lo + hi) / 2).tolist(), max(0.12, 2.4 * float((hi - lo).max()))


MIN_HELIOS_SHARE = 0.75  # when Helios has the crop: Helios's own plant must be at least this share of the surface


def helios_model_for(fd) -> str | None:
    """The Helios plant model this crop must be built from, or None. In a run, the launcher records it from the
    checked Helios map of the study session (traces/helios_model_<crop>.txt, which the builder cannot write); else
    the map next to the build file (memory/sim/<crop>/helios_map.yaml). No map: no rule (hand-made builds)."""
    link_dir = Path(getattr(fd, "__file__", "") or ".").resolve().parent
    lock = link_dir.parents[2] / "traces" / f"helios_model_{link_dir.name}.txt" if len(link_dir.parents) > 2 else None
    if lock is not None and lock.is_file():
        name = lock.read_text().strip()
    elif (link_dir / "helios_map.yaml").is_file():
        try:
            name = str((yaml.safe_load((link_dir / "helios_map.yaml").read_text()) or {}).get("helios_model") or "")
        except yaml.YAMLError:
            name = ""
    else:
        return None
    name = name.strip()
    return None if name.lower() in ("", "none") else name


def helios_share(built) -> float:
    """Share of the plant's surface area that is Helios's own plant (its organs, tagged or not); the rest is the
    build file's own geometry."""
    ctx, pa, pid = built
    total = ctx.sumPrimitiveSurfaceArea(list(ctx.getAllUUIDs()))
    if pid is None or not total:
        return 0.0
    return float(ctx.sumPrimitiveSurfaceArea(list(pa.getAllPlantUUIDs(pid))) / total)


def helios_rule(fd, share: float, model: str | None) -> str | None:
    """Why this plant breaks the rule for crops Helios has (start from Helios's model; Python only for small
    parts), or None."""
    if not model:
        return None
    src = Path(fd.__file__).read_text() if getattr(fd, "__file__", None) else ""
    loads = "loadPlantModelFromLibrary" in src or "buildPlantInstanceFromLibrary" in src
    if loads and share >= MIN_HELIOS_SHARE:
        return None
    return (f"Helios has a model of this crop ({model!r}, from your Helios map), so the plant is built from it: "
            f"load it (loadPlantModelFromLibrary / buildPlantInstanceFromLibrary), set and extend its shoots "
            f"(child shoots for more tillers or branches), and draw in Python only small parts Helios cannot vary "
            f"(at most one organ). This plant: "
            + ("the build file does not load a Helios plant model; " if not loads else "")
            + f"Helios's own plant is {share:.0%} of its surface (at least {MIN_HELIOS_SHARE:.0%}). "
            f"Traits the Helios model cannot reach go in LINK as fixed or not built, with the reason.")


def plant_record(fd, link: dict, p: dict, i: int, seed: int, variant: str, age: float) -> tuple[dict, object]:
    """Build, calibrate and measure one plant. Returns its record and the final build (for rendering)."""
    knob = fd.HEIGHT_KNOB
    forms = p.get("forms")
    if forms and "forms" not in inspect.signature(fd.settings).parameters:
        sys.exit("the card gives organ forms, but the build file's settings(t, variant) takes no forms: write "
                 "settings(t, variant=None, forms=None), forms {organ: form_id} of the plant")
    s = fd.prepare(fd.settings(p["targets"], variant, forms=forms) if forms else fd.settings(p["targets"], variant),
                   age, seed, variant)
    target = fd.height_target(p["targets"], variant)
    (k0, k1), (lo, hi) = knob["trials"], knob["range"]
    h = []
    for k in (k0, k1):
        h.append(fd.height(*fd.build(s, k, age, seed, variant)))
    k = core.solve_linear(k0, h[0], k1, h[1], target, lo, hi)
    if hasattr(fd, "finish"):  # optional: settings that need the final knob (e.g. counts calibrated on the real plant)
        s = fd.finish(s, k, age, seed, variant)
    built = fd.build(s, k, age, seed, variant)
    share = helios_share(built)
    if why := helios_rule(fd, share, helios_model_for(fd)):
        sys.exit(why)
    traits, extra = fd.measure(*built, s, variant)
    rec = {"i": i, "seed": seed, "group": p["group"], **({"forms": forms} if forms else {}),
           "targets": p["targets"], "card_rows": p["card_rows"],
           "helios_share": round(share, 3),
           "settings": s, "height_knob": {knob["parameter"]: k, "trial_heights": h, "target": target},
           "measured": traits, "extra": extra}
    if link.get("_from") == "LINK":   # organ positions, checked against the card's architecture rows by check.py
        rec["structure"] = structure(built, link)
    return json.loads(json.dumps(rec)), built


def build_at(fd, link: dict, p: dict, seed: int, variant: str, age: float, k: float) -> tuple[dict, object]:
    """One plant built at an age with a given height knob (calibrated at the last stage): its stage entry {age,
    measured, extra, structure} and the build."""
    forms = p.get("forms")
    s = fd.prepare(fd.settings(p["targets"], variant, forms=forms) if forms else fd.settings(p["targets"], variant),
                   age, seed, variant)
    if hasattr(fd, "finish"):
        s = fd.finish(s, k, age, seed, variant)
    bt = fd.build(s, k, age, seed, variant)
    traits, extra = fd.measure(*bt, s, variant)
    st = {"age": age, "measured": traits, "extra": extra}
    if link.get("_from") == "LINK":
        st["structure"] = structure(bt, link)
    return json.loads(json.dumps(st)), bt


def stage_records(fd, link: dict, p: dict, i: int, seed: int, variant: str, ages: dict, on_built=None,
                  last_kept=None) -> dict:
    """One plant grown through the library's stages (28 Dec: the same plant at every stage). ages {bbch: days}. The
    plant is built, calibrated and measured at the last stage (plant_record: its targets are the mature plant's);
    the earlier stages are the same settings and height knob at their own ages (build_at), so a stage differs from
    the last only by what the build file does with the age. The record is plant_record's (the last stage) plus
    stages {bbch: {age, measured, extra, structure}}. on_built(bbch, built, extra) is called for each stage's build
    (to render it), the last stage first. last_kept(rec) (29 Dec): called with the record at the last stage (stages
    holding only it); when it says no, the earlier stages are not grown (a plant rejected at the last stage is
    rejected whatever its earlier stages are; run 13: 92% of rejected plants failed at the last stage)."""
    last = max(ages)
    rec, built = plant_record(fd, link, p, i, seed, variant, ages[last])
    if on_built:
        on_built(last, built, rec["extra"])
    del built
    at_last = {"age": ages[last], "measured": rec["measured"], "extra": rec["extra"],
               **({"structure": rec["structure"]} if "structure" in rec else {})}
    if last_kept is not None and not last_kept({**rec, "stages": {str(last): at_last}}):
        rec["stages"] = {str(last): at_last}
        return rec
    k = rec["height_knob"][fd.HEIGHT_KNOB["parameter"]]
    stages = {}
    for b in sorted(ages):
        if b == last:
            stages[str(b)] = at_last
            continue
        stages[str(b)], bt = build_at(fd, link, p, seed, variant, ages[b], k)
        if on_built:
            on_built(b, bt, stages[str(b)]["extra"])
        del bt
    rec["stages"] = stages
    return rec


def render(built, path: Path, look=None, distance: float = 0.45, height_m: float = 1.9, size=None) -> None:
    """Oblique side view, the same camera for every plant so their sizes compare; or a close-up at `look`.
    size: (width, height) in pixels (default 360x640 for a side view, 480x480 for a close-up)."""
    from pyhelios import Visualizer
    from pyhelios.types import RGBcolor, vec3

    ctx = built[0]
    w, h = size or ((360, 640) if look is None else (480, 480))
    vis = Visualizer(w, h, antialiasing_samples=4 if look is None else 8, headless=True)
    vis.buildContextGeometry(ctx)
    vis.setBackgroundColor(RGBcolor(1, 1, 1))
    vis.setLightingModel("phong")
    vis.setLightDirection(vec3(0.6, -0.4, 0.7))
    vis.hideWatermark()
    if look is None:
        vis.setCameraFieldOfView(40)
        h = height_m * 1.45
        vis.setCameraPosition(vec3(-0.45 * h, -0.9 * h, height_m * 0.5), vec3(0, 0, height_m * 0.5))
    else:
        vis.setCameraFieldOfView(30)
        c = vec3(*look)
        vis.setCameraPosition(vec3(c.x - 0.3 * distance, c.y - distance, c.z + 0.1 * distance), c)
    vis.printWindow(str(path))
    vis.closeWindow()


def plants_from(manifest: dict, fd, card: dict) -> list[dict]:
    smp = manifest["sampling"]
    return core.card_targets(card, smp["n"], smp["seed"], smp["sampled"], smp["groups"])


def cmd_build(a) -> None:
    link_dir, lib = a.link_dir.resolve(), a.library.resolve()
    if (lib / "manifest.yaml").exists():
        sys.exit(f"{lib} already has a manifest: library versions are append-only, build a new version instead")
    if "library" in lib.parts and not core.VERSION.match(lib.name):   # trials (sim/out/try/<time>) are not versions
        sys.exit(f"{lib.name}: a library version folder is named v<number>[letter], e.g. v1, v2, v1b")
    try:
        link = core.read_link(link_dir)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    if (link_dir / "link.yaml").exists():
        if a.variant not in (link.get("variants") or {}):
            sys.exit(f"variant {a.variant} not in {link_dir / 'link.yaml'}: {list(link.get('variants') or {})}")
    elif a.variant not in (None, lib.name):
        sys.exit(f"--variant {a.variant}: a LINK foundation has no variants (one library per crop); leave it out")
    else:
        a.variant = lib.name   # recorded as the variant, so code written for variants still gets a name
    fd = core.load_foundation(link_dir)
    files = core.link_files(link_dir)
    files["builder"] = Path(__file__).resolve().relative_to(ROOT).as_posix()
    card = yaml.safe_load((ROOT / files["card"]).read_text())
    age = a.age if a.age is not None else link["build_age_days"]
    pyhelios = version("pyhelios3d")
    if str(link.get("helios", {}).get("pyhelios")) != pyhelios:
        print(f"note: link pins pyhelios {link.get('helios', {}).get('pyhelios')}, installed {pyhelios}", file=sys.stderr)
    renders = None if a.no_render else (a.renders or ROOT / "sim/out/library" / lib.relative_to(ROOT / "library")).resolve()
    if renders:
        (renders / "plants").mkdir(parents=True, exist_ok=True)
    # hash the inputs now, as they are when the code is loaded; they are checked again at the end, so an edit made
    # during the build cannot be recorded against code that did not run
    inputs = {k: {"path": p, "sha256": core.sha256(ROOT / p)} for k, p in files.items()}
    lib.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S")

    if a.timelapse and renders:  # the model's defaults by age (development as the model has it); not in the record
        (renders / "timelapse").mkdir(exist_ok=True)
        with open(renders / "timelapse.jsonl", "w") as f:
            for d in (20, 35, 50, 65, 80, 90, 110):
                built = fd.build(None, fd.HEIGHT_KNOB["trials"][0], d, a.seed, a.variant)
                render(built, renders / "timelapse" / f"age_{d:03d}.png", height_m=getattr(fd, "RENDER_HEIGHT", 1.9))
                ctx, pa, pid = built
                f.write(json.dumps({"age": d, "height": pa.getPlantHeight(pid), "fruits": len(pa.getPlantFruitObjectIDs(pid))}) + "\n")

    manifest = {"library": lib.relative_to(ROOT).as_posix(), "variant": a.variant, "built_by": a.built_by,
                "sampling": {"design": "Latin hypercube over the sampled traits, one column per trait in order",
                             "distribution": "triangular on the card row's typical value when it has one, else uniform",
                             "seed": a.seed, "n": a.n, "groups": list(fd.GROUPS), "sampled": dict(fd.SAMPLED),
                             "plant_seed": "seed * 1000 + i"},
                "build": {"age_days": age, "height_knob": fd.HEIGHT_KNOB, "height_trait": height_trait(fd)}}
    timing = []
    with open(lib / "plants.jsonl", "w") as f:
        for i, p in enumerate(plants_from(manifest, fd, card)):
            t0 = time.perf_counter()
            rec, built = plant_record(fd, link, p, i, a.seed * 1000 + i, a.variant, age)
            if renders:
                frame = getattr(fd, "RENDER_HEIGHT", 1.9)
                render(built, renders / "plants" / f"plant_{i:03d}.png", height_m=frame)
                if i < 8 and rec["extra"].get("close_up"):
                    render(built, renders / "plants" / f"close_{i:03d}.png", look=rec["extra"]["close_up"],
                           distance=getattr(fd, "CLOSE_UP_DISTANCE", 0.45))
            f.write(json.dumps(rec) + "\n")
            timing.append(round(time.perf_counter() - t0, 2))
            m = rec["measured"]
            counts = ", ".join(f"{t} {p['targets'][t]:.1f} -> {m[t]}" for t in p["targets"]
                               if t.endswith(("_per_plant", "_number")) and t in m)
            ht = height_trait(fd)
            print(f"plant {i:3d} {p['group']:15s} {ht} {_num(p['targets'].get(ht))} -> {_num(m.get(ht))}, "
                  f"{counts}, {timing[-1]} s", flush=True)

    changed = [v["path"] for v in inputs.values() if core.sha256(ROOT / v["path"]) != v["sha256"]]
    if changed:
        sys.exit(f"inputs changed during the build ({', '.join(changed)}): no manifest written; build again")
    manifest = {
        **{k: manifest[k] for k in ("library", "variant", "built_by")},
        "built": {"started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
        "inputs": inputs,
        "software": {"pyhelios": pyhelios, "helios_core": link.get("helios", {}).get("core"),
                     "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "git": git_state(),
        **({"provenance": core.provenance(ROOT / files["card"])} if "link" not in files else {}),
        "sampling": manifest["sampling"], "build": manifest["build"],
        "plants": {"file": "plants.jsonl", "count": a.n, "sha256": core.sha256(lib / "plants.jsonl")},
        "renders": {"stored": False, "cache": renders.relative_to(ROOT).as_posix() if renders else None,
                    "median_seconds_per_plant": float(np.median(timing)) if timing else None},
    }
    (lib / "manifest.yaml").write_text(
        f"# Crop library manifest, written by {files['builder']}. Rebuild and compare:\n"
        f"#   sim/.venv-helios/bin/python {files['builder']} rebuild {manifest['library']}\n"
        + yaml.safe_dump(manifest, sort_keys=False, width=120))
    print(lib / "manifest.yaml")


def differences(a, b, path="") -> list[str]:
    """Where two JSON values differ (numbers to TOLERANCE, relative)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}.{k}: missing on one side" for k in set(a) ^ set(b)]
        return out + [d for k in a.keys() & b.keys() for d in differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for k, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{k}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b)) else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def cmd_rebuild(a) -> None:
    lib = a.library.resolve()
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    changed = [f"{k} ({v['path']})" for k, v in man["inputs"].items() if core.sha256(ROOT / v["path"]) != v["sha256"]]
    if changed:
        sys.exit("inputs changed since the library was built, so it cannot be reproduced from them: " + ", ".join(changed))
    if core.sha256(lib / "plants.jsonl") != man["plants"]["sha256"]:
        sys.exit("plants.jsonl does not match the hash in its manifest")
    if version("pyhelios3d") != man["software"]["pyhelios"]:
        print(f"note: built with pyhelios {man['software']['pyhelios']}, installed {version('pyhelios3d')}", file=sys.stderr)
    link_dir = core.link_dir_of(man)
    fd = core.load_foundation(link_dir)
    link = core.read_link(link_dir)
    card = yaml.safe_load((ROOT / man["inputs"]["card"]["path"]).read_text())
    stored = [json.loads(x) for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()]
    plants = plants_from(man, fd, card)
    which = [int(x) for x in a.plants.split(",")] if a.plants else range(len(stored))
    bad = 0
    for i in which:
        rec, _ = plant_record(fd, link, plants[i], i, man["sampling"]["seed"] * 1000 + i, man["variant"], man["build"]["age_days"])
        d = differences(stored[i], rec)
        bad += bool(d)
        print(f"plant {i:3d}: " + ("same" if not d else f"{len(d)} differences, first: " + "; ".join(d[:3])), flush=True)
    print(f"{len(list(which)) - bad} of {len(list(which))} plants rebuilt the same (numbers to {TOLERANCE:g} relative)")
    sys.exit(1 if bad else 0)


def cmd_view(a) -> None:
    """Rebuild plants of a library (or trial) exactly as recorded and render a close-up framed on one card organ."""
    lib = a.library.resolve()
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    changed = [v["path"] for v in man["inputs"].values() if core.sha256(ROOT / v["path"]) != v["sha256"]]
    if changed:
        sys.exit("inputs changed since these plants were built, so the view would show other plants: "
                 + ", ".join(changed) + " (try or build again, then view)")
    link_dir = core.link_dir_of(man)
    fd, link = core.load_foundation(link_dir), core.read_link(link_dir)
    card = yaml.safe_load((ROOT / man["inputs"]["card"]["path"]).read_text())
    plants = plants_from(man, fd, card)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in [int(x) for x in a.plants.split(",")]:
        _, built = plant_record(fd, link, plants[i], i, man["sampling"]["seed"] * 1000 + i, man["variant"],
                                man["build"]["age_days"])
        pts = organ_cloud(built, link, a.organ)
        if pts is None or not len(pts):
            print(f"plant {i}: no {a.organ} (no primitive tagged part={a.organ}, and no Helios organ mapped to it)")
            continue
        look, dist = organ_close_up(pts)
        f = a.out / f"organ_{a.organ}_{i:03d}.png"
        render(built, f, look=look, distance=dist)
        print(f"plant {i}: {f} ({len(pts)} points, box {np.round(pts.max(0) - pts.min(0), 3).tolist()} m)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("link_dir", type=Path)
    b.add_argument("library", type=Path)
    b.add_argument("--variant", help="only for a link.yaml foundation (before 11 Dec 2026); a LINK foundation has none")
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--age", type=float)
    b.add_argument("--built-by", default="claude (reference, by hand)")
    b.add_argument("--renders", type=Path)
    b.add_argument("--no-render", action="store_true")
    b.add_argument("--timelapse", action="store_true")
    r = sub.add_parser("rebuild")
    r.add_argument("library", type=Path)
    r.add_argument("--plants", help="comma-separated plant indices (default: all)")
    v = sub.add_parser("view", help="close-ups framed on one card organ (rebuilds the plants as recorded)")
    v.add_argument("library", type=Path)
    v.add_argument("--organ", required=True, help="a card organ id, e.g. berry_fruit")
    v.add_argument("--plants", default="0,1,2", help="comma-separated plant indices")
    v.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"build": cmd_build, "rebuild": cmd_rebuild, "view": cmd_view}[a.cmd](a)


if __name__ == "__main__":
    main()
