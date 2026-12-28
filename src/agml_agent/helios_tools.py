"""Crop library tools for the builder agent, shared by the MCP server and tests.

Each tool runs the same command a person runs (sim/library/build.py, check.py, report.py), so an agent and a person get
the same result. Builds take minutes to an hour, longer than a tool call, so they run as jobs: a tool starts the
command in the background and returns a job id; `job_status` reports it. One job at a time (two heavy builds at once
ran 3-5x slower), so starting a second job while one runs is refused.

Jobs live in sim/out/jobs/<job_id>/ (outside git): job.json (command, start, kind, output dir), log.txt, exit (the
exit code, written when the command ends).

Trial plants (`plant_try`) are built with the same builder into sim/out/try/<job_id>/, never into library/, so an agent
can test a foundation on a few plants before building 50.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELIOS_PY = ROOT / "sim/.venv-helios/bin/python"   # the Helios environment (pyhelios3d)
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)


def clean_env() -> dict:
    """The environment for subprocesses that run the agent's own code (builds, trials, views, checks): without API
    keys or tokens, which the MCP server's environment may carry but agent code must not see."""
    return {k: v for k, v in os.environ.items() if not SECRET.search(k)}
LIB = ROOT / "sim/library"
JOBS = ROOT / "sim/out/jobs"
TRY = ROOT / "sim/out/try"
RENDERS = ROOT / "sim/out/library"


def _rel(p: Path | str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _inside(p: Path, *bases: Path) -> bool:
    p = p.resolve()
    return any(p == b.resolve() or b.resolve() in p.parents for b in bases)


# ------------------------------------------------------------------------------------------------------------ jobs

def _state(d: Path) -> dict:
    info = json.loads((d / "job.json").read_text())
    ex = d / "exit"
    if ex.exists():
        code = int(ex.read_text().strip() or 1)
        return {**info, "state": "done" if code == 0 else "failed", "exit": code}
    alive = True
    try:
        os.kill(info["pid"], 0)
    except (ProcessLookupError, PermissionError):
        alive = False
    return {**info, "state": "running" if alive else "lost", "exit": None}


def running(jobs: Path | None = None) -> list[dict]:
    jobs = jobs or JOBS
    if not jobs.exists():
        return []
    return [s for d in sorted(jobs.iterdir()) if (d / "job.json").exists() for s in [_state(d)] if s["state"] == "running"]


def stop(job_id: str, jobs: Path | None = None) -> dict:
    """Stop a running job (its whole process group: the job runs in a session of its own); its exit is recorded as
    -15 (stopped). A stopped batch is not recorded."""
    import signal
    jobs = jobs or JOBS
    d = jobs / job_id
    if not (d / "job.json").exists():
        return {"ok": False, "error": f"no job {job_id}"}
    st = _state(d)
    if st["state"] != "running":
        return {"ok": False, "error": f"job {job_id} is {st['state']}, not running"}
    try:
        os.killpg(st["pid"], signal.SIGTERM)
    except (ProcessLookupError, PermissionError) as e:
        return {"ok": False, "error": f"could not stop job {job_id}: {e}"}
    (d / "exit").write_text("-15\n")
    return {"ok": True, "job_id": job_id, "state": "stopped"}


def start(kind: str, argv: list[str], out: str | None = None, jobs: Path | None = None) -> dict:
    """Start `argv` in the background as a job. Refused while another job runs."""
    jobs = jobs or JOBS
    busy = running(jobs)
    if busy:
        return {"ok": False, "error": f"job {busy[0]['job_id']} ({busy[0]['kind']}) is still running; one job at a time"}
    job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{kind}"
    d = jobs / job_id
    d.mkdir(parents=True)
    cmd = " ".join(shlex.quote(a) for a in argv)
    # the exit code is written by the shell, so a job's end is known even if this process is gone
    p = subprocess.Popen(["bash", "-c", f"{cmd} > {shlex.quote(str(d / 'log.txt'))} 2>&1; echo $? > {shlex.quote(str(d / 'exit'))}"],
                         cwd=ROOT, start_new_session=True, env=clean_env())
    info = {"job_id": job_id, "kind": kind, "command": cmd, "pid": p.pid, "out": out,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (d / "job.json").write_text(json.dumps(info, indent=1))
    return {"ok": True, **info}


def plant_summary(rows: list[dict]) -> dict:
    """Per trait over the plants: how many have a target, median and largest |miss|, how many miss by > 10 %."""
    out = {}
    for t in sorted({t for r in rows for t in r["traits"]}):
        miss = [abs(r["traits"][t]["miss"]) for r in rows if t in r["traits"] and r["traits"][t]["miss"] is not None]
        meas = [r["traits"][t]["measured"] for r in rows if isinstance(r["traits"].get(t, {}).get("measured"), (int, float))]
        e = {"measured_min": min(meas) if meas else None, "measured_max": max(meas) if meas else None}
        if miss:
            miss.sort()
            e.update(n=len(miss), median_abs_miss=round(miss[len(miss) // 2], 4), max_abs_miss=round(miss[-1], 4),
                     over_10pct=sum(m > 0.1 for m in miss))
        out[t] = e
    return {"plants": len(rows), "traits": out}


def status(job_id: str, tail: int = 30, jobs: Path | None = None, wait: float = 0, poll: float = 5,
           per_plant: bool = False) -> dict:
    """A job's state (running | done | failed | lost), the end of its log and, for a finished build or trial, the
    plants' targets against measured values. With wait > 0, first waits up to `wait` seconds for the job to end."""
    d = (jobs or JOBS) / job_id
    if not (d / "job.json").exists():
        return {"ok": False, "error": f"no job {job_id}"}
    s = _state(d)
    t_end = time.monotonic() + max(0.0, min(wait, 600))
    while s["state"] == "running" and time.monotonic() < t_end:
        time.sleep(min(poll, max(0.0, t_end - time.monotonic())))
        s = _state(d)
    log = (d / "log.txt").read_text(errors="replace").splitlines() if (d / "log.txt").exists() else []
    if s.get("kind") == "batch":   # the build file's own prints are noise next to the plants' verdicts
        log = [x for x in log if not x.startswith(("[measure]", "SUMMARY ")) and "Advancing" not in x]
    s["log_tail"] = log[-tail:]
    if s["state"] == "done" and s["kind"] in ("build", "try") and s.get("out"):
        rows = plants(s["out"])
        s["plants"] = rows if per_plant else plant_summary(rows)
    if s["state"] == "done" and s["kind"] == "batch" and s.get("out"):
        s["batch"] = coverage(s["out"])
    return s


# ---------------------------------------------------------------------------------------------- library commands

def _core():
    """sim/library/library_core.py (needs numpy and yaml only, so the main environment can import it)."""
    if str(LIB) not in sys.path:
        sys.path.insert(0, str(LIB))
    import library_core
    return library_core


def _build_argv(link_dir: str, out: str, variant: str | None, n: int, seed: int, age: float | None, built_by: str,
                render: bool, renders: str | None = None) -> list[str]:
    argv = [str(HELIOS_PY), str(LIB / "build.py"), "build", link_dir, out, *(["--variant", variant] if variant else []),
            "--n", str(n), "--seed", str(seed), "--built-by", built_by]
    if age is not None:
        argv += ["--age", str(age)]
    if not render:
        argv += ["--no-render"]
    elif renders:
        argv += ["--renders", renders]
    return argv


def _renders_for(library_dir: str) -> str | None:
    """The render cache of a library: build.py's default for library/..., else sim/out/<path> (e.g. a run's)."""
    lib = _rel(library_dir).resolve()
    return None if _inside(lib, ROOT / "library") else str(ROOT / "sim/out" / lib.relative_to(ROOT))


def _link_card_error(link_dir: str) -> str | None:
    """Inside a run, the card a link names (repo-relative) must be the run's own, not the shared reference."""
    from agml_agent import runs
    run = runs.active()
    if run is None:
        return None
    try:
        card = (_core().read_link(_rel(link_dir)) or {}).get("card")
    except (FileNotFoundError, ValueError) as e:
        return str(e)
    if not card or not _inside(ROOT / card, run):
        return (f"LINK card: {card!r} is outside this run; give it repo-relative, inside the run "
                f"({run.relative_to(ROOT).as_posix()}/cards/crops/<family>/<genus_species>.yaml)")
    return None


def _library_dir_error(library_dir: str) -> str | None:
    """A library version lives at library/<family>/<genus_species>/<version>/ (in a run: under its library/), never
    inside another library: a refresh of the outer one would replace every library inside it."""
    p = Path(library_dir)
    parts = p.parts
    i = max((k for k, x in enumerate(parts) if x == "library"), default=None)
    if i is None or len(parts) - i != 4:
        return (f"{library_dir}: a library version goes in library/<family>/<genus_species>/<version> "
                "(e.g. library/fabaceae/glycine_max/v1)")
    if not _core().VERSION.match(parts[-1]):
        return f"{library_dir}: the version folder is v<number>[letter] (v1, v2, v1b), got {parts[-1]!r}"
    for k in range(i + 1, len(parts)):
        if (_rel(str(Path(*parts[:k]))) / "manifest.yaml").exists():
            return f"{library_dir} is inside the library {Path(*parts[:k])}: build each version in its own folder"
    return None


def build(link_dir: str, library_dir: str, variant: str | None = None, n: int = 50, seed: int = 1, age: float | None = None,
          built_by: str = "agent", render: bool = True, jobs: Path | None = None) -> dict:
    """Start building a crop library version (append-only: an existing LIBRARY_DIR is refused by the builder)."""
    if _rel(library_dir).exists():
        return {"ok": False, "error": f"{library_dir} exists; versions are append-only, use a new version directory"}
    if err := _library_dir_error(library_dir):
        return {"ok": False, "error": err}
    if err := _link_card_error(link_dir):
        return {"ok": False, "error": err}
    argv = _build_argv(link_dir, library_dir, variant, n, seed, age, built_by, render, _renders_for(library_dir))
    return start("build", argv, library_dir, jobs)


def rebuild(library_dir: str, plant_ids: list[int] | None = None, jobs: Path | None = None) -> dict:
    """Start the reproducibility check: rebuild plants from the manifest alone and compare with plants.jsonl."""
    argv = [str(HELIOS_PY), str(LIB / "build.py"), "rebuild", library_dir]
    if plant_ids:
        argv += ["--plants", ",".join(map(str, plant_ids))]
    return start("rebuild", argv, library_dir, jobs)


def refresh(library_dir: str, jobs: Path | None = None) -> dict:
    """Start a refresh: rebuild a library from its recorded settings with the current code, kept only if every plant
    is the same (sim/library/refresh.py)."""
    return start("refresh", [str(HELIOS_PY), str(LIB / "refresh.py"), library_dir], library_dir, jobs)


def try_plants(link_dir: str, variant: str | None = None, n: int = 1, seed: int = 1, age: float | None = None,
               render: bool = True, jobs: Path | None = None) -> dict:
    """Start building a few trial plants (same builder) into sim/out/try/ (inside a run: its try/), not library/."""
    from agml_agent import runs
    if err := _link_card_error(link_dir):
        return {"ok": False, "error": err}
    run = runs.active()
    job_id_hint = time.strftime("%Y%m%d-%H%M%S")
    out = (run / "try" if run else TRY) / job_id_hint
    rd = str(out / "renders")
    return start("try", _build_argv(link_dir, str(out), variant, n, seed, age, "agent (trial)", render, rd),
                 str(out), jobs)


def check(library_dir: str, rebuild: int = 0) -> dict:
    argv = [str(HELIOS_PY) if HELIOS_PY.exists() else sys.executable, str(LIB / "check.py"), library_dir]
    if rebuild:
        argv += ["--rebuild", str(rebuild)]
    r = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, env=clean_env())
    report = "\n".join(x for x in (r.stdout + r.stderr).splitlines()
                       if not x.startswith(("[measure]", "plant ")) and "Advancing" not in x)
    return {"ok": r.returncode == 0, "report": report}


# ------------------------------------------------------------------------------------------- the batch loop

def _batch_library_error(library_dir: str) -> str | None:
    """A batch library is library/<family>/<genus_species> (in a run: under its library/), not a version folder."""
    parts = Path(library_dir).parts
    i = max((k for k, x in enumerate(parts) if x == "library"), default=None)
    if i is None or len(parts) - i != 3:
        return (f"{library_dir}: the library is library/<family>/<genus_species> (e.g. library/fabaceae/glycine_max); "
                "batches go inside it")
    m = _rel(library_dir) / "manifest.yaml"
    if m.exists() and "kind: batches" not in m.read_text():
        return f"{library_dir} holds a library built another way; grow batches in a library of their own"
    return None


def grow(link_dir: str, library_dir: str, plant_type: str | None = None, n: int = 150, seed: int | None = None,
         wide: bool = False, age: float | None = None, built_by: str = "builder agent", render: bool = True,
         jobs: Path | None = None) -> dict:
    """Start one batch (sim/library/batch.py grow): grow, measure and compare n plants of one plant type."""
    if err := _batch_library_error(library_dir):
        return {"ok": False, "error": err}
    if err := _link_card_error(link_dir):
        return {"ok": False, "error": err}
    argv = [str(HELIOS_PY), str(LIB / "batch.py"), "grow", link_dir, library_dir, "--n", str(n),
            "--built-by", built_by]
    for flag, v in (("--type", plant_type), ("--seed", seed), ("--age", age)):
        if v is not None:
            argv += [flag, str(v)]
    if wide:
        argv += ["--wide"]
    if not render:
        argv += ["--no-render"]
    return start("batch", argv, library_dir, jobs)


def coverage(library_dir: str) -> dict:
    """The last batch and the library after it (batch.summary): kept of grown, why plants were rejected, the
    farthest out, coverage of each real range and its gaps, the batches so far."""
    if str(LIB) not in sys.path:
        sys.path.insert(0, str(LIB))
    import batch
    if not (_rel(library_dir) / "batches").exists():
        return {"ok": False, "error": f"{library_dir}: no batches yet (library_batch)"}
    return batch.summary(_rel(library_dir))


def report(out_dir: str, library_dirs: list[str]) -> dict:
    """Figures and the coverage table for libraries side by side (sim/library/report.py, main environment)."""
    if not _inside(_rel(out_dir), ROOT / "sim/out", ROOT / "runs"):
        return {"ok": False, "error": "out_dir must be under sim/out/ or runs/"}
    r = subprocess.run([sys.executable, str(LIB / "report.py"), out_dir, *library_dirs],
                       capture_output=True, text=True, cwd=ROOT, env=clean_env())
    md = _rel(out_dir) / "coverage.md"
    return {"ok": r.returncode == 0, "log": (r.stdout + r.stderr)[-4000:],
            "coverage_md": md.read_text() if md.exists() else None,
            "figures": sorted(str(p.relative_to(ROOT)) for p in _rel(out_dir).glob("*.png"))}


# ------------------------------------------------------------------------------------------------- reading results

def plants(library_dir: str, ids: list[int] | None = None, traits: list[str] | None = None) -> list[dict]:
    """Per plant: id, group, and for each trait target, measured and the miss (measured/target - 1)."""
    f = _rel(library_dir) / "plants.jsonl"
    if not f.exists():
        return []
    rows = []
    for line in f.read_text().splitlines():
        p = json.loads(line)
        if ids is not None and p["i"] not in ids:
            continue
        tr = {}
        for t in sorted(set(p.get("targets", {})) | set(p.get("measured", {}))):
            if traits and t not in traits:
                continue
            tg, m = p.get("targets", {}).get(t), p.get("measured", {}).get(t)
            miss = (m / tg - 1) if isinstance(tg, (int, float)) and isinstance(m, (int, float)) and tg else None
            tr[t] = {"target": tg, "measured": m, "miss": None if miss is None else round(miss, 4)}
        rows.append({"i": p["i"], "group": p.get("group"), **({"forms": p["forms"]} if p.get("forms") else {}),
                     "traits": tr})
    return rows


def render_path(library_dir: str, plant: int, close: bool = False, view: str | None = None) -> Path | None:
    """The render of one plant: a trial's own renders, or the library's render cache. view: the render's name
    ("plant" side, "close", "top" from above); default from close."""
    lib = _rel(library_dir)
    name = f"{view or ('close' if close else 'plant')}_{plant:03d}.png"
    lib = lib.resolve()
    for base in (lib / "renders" / "plants",
                 RENDERS / lib.relative_to(ROOT / "library") / "plants" if _inside(lib, ROOT / "library") else None,
                 ROOT / "sim/out" / lib.relative_to(ROOT) / "plants" if _inside(lib, ROOT) else None):
        if base is not None and (base / name).exists():
            return base / name
    return None


def stage_paths(library_dir: str, plant: int) -> dict[int, dict]:
    """A staged library's pictures of one plant at each stage: {bbch: {"side": path, "close": path or None}}
    (plants/plant_<i>_s<bbch>.png, close_<i>_s<bbch>.png); {} when the plant has none."""
    side = render_path(library_dir, plant)
    if side is None:
        return {}
    out = {}
    for f in sorted(side.parent.glob(f"plant_{plant:03d}_s*.png")):
        b = int(f.stem.rsplit("_s", 1)[1])
        c = f.parent / f"close_{plant:03d}_s{b}.png"
        out[b] = {"side": f, "close": c if c.exists() else None}
    return dict(sorted(out.items()))


def stages_sheet(library_dir: str, plant: int, out: Path | None = None) -> Path | None:
    """One plant of a staged library at every stage, left to right (28 Dec): side views, each framed as the library
    renders it (one scale for every stage, so the plant's growth shows), with the close-up below where there is one.
    None when the plant has no stage pictures."""
    from PIL import Image as PImage, ImageDraw
    st = stage_paths(library_dir, plant)
    if not st:
        return None
    W, H, LAB = 220, 400, 22
    has_close = any(v["close"] for v in st.values())
    sheet = PImage.new("RGB", (W * len(st), LAB + H + (W if has_close else 0)), "white")
    d = ImageDraw.Draw(sheet)
    for k, (b, v) in enumerate(st.items()):
        im = PImage.open(v["side"]).convert("RGB"); im.thumbnail((W, H))
        sheet.paste(im, (k * W + (W - im.width) // 2, LAB))
        d.text((k * W + 4, 4), f"plant {plant} BBCH {b}", fill=(20, 20, 20))
        if v["close"]:
            ci = PImage.open(v["close"]).convert("RGB"); ci.thumbnail((W, W))
            sheet.paste(ci, (k * W + (W - ci.width) // 2, LAB + H))
    out = out or next(iter(st.values()))["side"].parent / f"stages_{plant:03d}.png"
    sheet.save(out)
    return out


def view_sheet(library_dir: str, ids: list[int] | None = None, close: bool = True, out: Path | None = None) -> Path | None:
    """One image of a library's (or a trial's) plants for the agent to look at: up to 6 side views in a row, labelled
    with plant id, group and measured height, and their close-ups below when they exist. Written next to the renders
    (view_<ids>.png); None if no plant has a render."""
    from PIL import Image as PImage, ImageDraw
    rows = {p["i"]: p for p in plants(library_dir)}
    if ids is None:   # close-ups exist for the first 8 plants only; otherwise spread over the library
        ids = sorted(rows)[:6] if close else sorted(rows)[:: max(1, len(rows) // 6)][:6]
    ids = list(ids or [0])[:6]
    side = [(i, render_path(library_dir, i)) for i in ids]
    side = [(i, p) for i, p in side if p]
    if not side:
        return None
    W, H, LAB = 300, 420, 22
    near = [render_path(library_dir, i, True) if close else None for i, _ in side]
    has_close = any(near)
    sheet = PImage.new("RGB", (W * len(side), LAB + H + (W if has_close else 0)), "white")
    d = ImageDraw.Draw(sheet)
    for k, ((i, p), c) in enumerate(zip(side, near)):
        im = PImage.open(p).convert("RGB"); im.thumbnail((W, H))
        sheet.paste(im, (k * W + (W - im.width) // 2, LAB))
        r = rows.get(i, {})
        h = next((v["measured"] for t, v in r.get("traits", {}).items() if t.endswith("height") and v.get("measured")), None)
        form = " " + "/".join((r.get("forms") or {}).values()) if r.get("forms") else ""
        d.text((k * W + 4, 4), f"plant {i} {r.get('group') or ''}{form}" + (f" h {h:.2f} m" if h else ""),
               fill=(20, 20, 20))
        if c:
            ci = PImage.open(c).convert("RGB"); ci.thumbnail((W, W))
            sheet.paste(ci, (k * W + (W - ci.width) // 2, LAB + H))
    out = out or side[0][1].parent / f"view_{'_'.join(str(i) for i, _ in side)}{'_close' if has_close else ''}.png"
    sheet.save(out)
    return out


STANDARD = ROOT / "sim/out/standard"


def _standard_dir(library_dir: str) -> Path:
    """sim/out/standard/<run id>/ for a library or trial inside runs/<id>/, else sim/out/standard/_/."""
    lib = _rel(library_dir).resolve()
    parts = lib.relative_to(ROOT).parts if _inside(lib, ROOT) else ()
    return STANDARD / (parts[1] if len(parts) > 1 and parts[0] == "runs" else "_")


def standard_plant(library_dir: str) -> dict | None:
    """Helios's own plant of the crop (sim/library/helios_anchor.py, the reviewer's standard: the model unchanged,
    count parameters at their maximum), built once per run into sim/out/standard/<run id>/; None when the crop has
    no Helios model or it failed. From the build file the library or trial was grown from (its manifest)."""
    from agml_agent import reviewer
    lib = _rel(library_dir).resolve()
    out = _standard_dir(library_dir)
    if (out / "anchor.json").exists() and (out / "anchor_side.png").exists():
        return json.loads((out / "anchor.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    return reviewer.make_anchor(lib, out)


def standard_sheet(library_dir: str, ids: list[int] | None = None) -> dict:
    """Helios's own plant beside up to 5 of the library's (or trial's) plants: side views in the top row, the same
    plants from above below, so what the build changed in the plant's shape shows directly (25 Dec: the reviewer's
    faults "flat star from above", "bare stalks" stayed for five rounds while nothing showed the builder the model it
    started from)."""
    from PIL import Image as PImage, ImageDraw
    std = standard_plant(library_dir)
    if not std:
        return {"ok": False, "error": "no standard plant: the crop has no Helios model, or building it failed"}
    sd = _standard_dir(library_dir)
    rows = {p["i"]: p for p in plants(library_dir)}
    if ids is None:
        ids = sorted(rows)[:: max(1, len(rows) // 5)][:5]
    ids = [i for i in list(ids)[:5] if render_path(library_dir, i)]
    if not ids:
        return {"ok": False, "error": "no renders for those plants (built with render=False?)"}
    W, H, LAB = 300, 420, 22
    cols = [("Helios's own plant (the standard)", sd / "anchor_side.png", sd / "anchor_top.png")]
    for i in ids:
        r = rows.get(i, {})
        form = " " + "/".join((r.get("forms") or {}).values()) if r.get("forms") else ""
        cols.append((f"plant {i} {r.get('group') or ''}{form}", render_path(library_dir, i),
                     render_path(library_dir, i, view="top")))
    sheet = PImage.new("RGB", (W * len(cols), LAB + H + W), "white")
    d = ImageDraw.Draw(sheet)
    for k, (label, side, top) in enumerate(cols):
        im = PImage.open(side).convert("RGB"); im.thumbnail((W, H))
        sheet.paste(im, (k * W + (W - im.width) // 2, LAB))
        if top and Path(top).exists():
            ti = PImage.open(top).convert("RGB"); ti.thumbnail((W, W))
            sheet.paste(ti, (k * W + (W - ti.width) // 2, LAB + H))
        d.text((k * W + 4, 4), label[:48], fill=(20, 20, 20))
    out = Path(cols[1][1]).parent / f"standard_{'_'.join(str(i) for i in ids)}.png"
    sheet.save(out)
    return {"ok": True, "sheet": str(out), "standard": std}


# --------------------------------------------------------------------------------------------- the Helios source

VIEWS = ROOT / "sim/out/views"


def _plant_tag(i) -> str:
    """As views.file_tag: library plants 003, batch plants b24_3."""
    i = str(i)
    return f"{int(i):03d}" if i.isdigit() else i.replace(":", "_")


def _views(cmd: list[str], library_dir: str, ids: list, out: Path, timeout: int) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run sim/library/views.py (rebuilds each plant as recorded) and keep the lines worth showing."""
    lib = _rel(library_dir).resolve()
    r = subprocess.run([str(HELIOS_PY), str(LIB / "views.py"), cmd[0], str(lib), *cmd[1:],
                        "--plants", ",".join(map(str, ids)), "--out", str(out)],
                       capture_output=True, text=True, timeout=timeout, cwd=ROOT, env=clean_env())
    log = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith(("plant ", "Traceback", "Error"))
           or "Error" in x][-12:]
    return r, log


def _sheet(shots: list, path: Path, box: tuple[int, int], label) -> Path:
    """One image of the pictures side by side, each with a line of text above it."""
    from PIL import Image as PImage, ImageDraw
    W, H = box
    LAB = 22
    sheet = PImage.new("RGB", (W * len(shots), LAB + H), "white")
    d = ImageDraw.Draw(sheet)
    for k, (i, f) in enumerate(shots):
        im = PImage.open(f).convert("RGB"); im.thumbnail((W, H))
        sheet.paste(im, (k * W + (W - im.width) // 2, LAB))
        d.text((k * W + 4, 4), label(i), fill=(20, 20, 20))
    sheet.save(path)
    return path


def _out_dir(library_dir: str, what: str) -> Path:
    lib = _rel(library_dir).resolve()
    return VIEWS / (lib.relative_to(ROOT) if _inside(lib, ROOT) else Path(lib.name)) / what


def organ_view(library_dir: str, organ: str, ids: list | None = None, timeout: int = 900) -> dict:
    """Close-ups framed on one card organ (e.g. berry_fruit, inflorescence), for up to 4 plants of a library or a
    trial: views.py rebuilds each plant as recorded and aims the camera at the primitives tagged with that organ (or
    the Helios organs LINK maps to it). Plants: library numbers, or `b24:3` for plant 3 of batch b24. Returns the
    sheet (one labelled close-up per plant) and the log."""
    ids = list(ids or [0, 1, 2])[:4]
    out = _out_dir(library_dir, organ)
    r, log = _views(["organ", "--organ", organ], library_dir, ids, out, timeout)
    shots = [(i, out / f"organ_{organ}_{_plant_tag(i)}.png") for i in ids]
    shots = [(i, f) for i, f in shots if f.exists()]
    if r.returncode != 0 or not shots:
        return {"ok": False, "error": "; ".join(log) or f"no close-up of {organ}", "sheet": None}
    path = _sheet(shots, out / f"view_{organ}_{'_'.join(_plant_tag(i) for i, _ in shots)}.png", (400, 400),
                  lambda i: f"plant {i}: {organ}")
    return {"ok": True, "sheet": path, "log": log}


def organs_view(library_dir: str, ids: list | None = None, timeout: int = 900) -> dict:
    """Side views of up to 4 plants with every organ in its own flat colour and a legend (organ, how many, share of
    the surface): which surface is which card organ, Helios's own organs named as LINK `organs` maps them and
    tagged parts as tagged. Plants: library numbers, or `b24:3` for plant 3 of batch b24 (kept or rejected)."""
    ids = list(ids or [0, 1, 2])[:4]
    out = _out_dir(library_dir, "organs")
    r, log = _views(["organs"], library_dir, ids, out, timeout)
    shots = [(i, out / f"organs_{_plant_tag(i)}.png") for i in ids]
    shots = [(i, f) for i, f in shots if f.exists()]
    if r.returncode != 0 or not shots:
        return {"ok": False, "error": "; ".join(log) or "no organ view", "sheet": None}
    path = _sheet(shots, out / f"organs_{'_'.join(_plant_tag(i) for i, _ in shots)}.png", (480, 1100),
                  lambda i: f"plant {i}: organs")
    return {"ok": True, "sheet": path, "log": log}


_BUILD_PARAMS = """import json, sys
from pyhelios import Context, PlantArchitecture
pa = PlantArchitecture(Context())
print(json.dumps(list(pa.getPlantModelBuildParameterNames(sys.argv[1]))))
"""


def build_parameter_names(model: str, timeout: int = 300) -> list[str] | None:
    """The build parameters a Helios plant model accepts (PlantArchitecture.getPlantModelBuildParameterNames): the
    per-plant values given when the plant is built, structure first (tiller_count, trunk_height), then organ ones
    (berry_diameter, panicle_compactness). These are how Helios varies one organ between plants. None if Helios
    could not be asked (no such model, or no Helios environment)."""
    if not str(model or "").strip() or str(model).strip().lower() == "none":
        return None
    try:
        r = subprocess.run([str(HELIOS_PY), "-c", _BUILD_PARAMS, str(model).strip()], capture_output=True, text=True,
                           timeout=timeout, cwd="/", env=clean_env())
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    except Exception:
        return None


def helios_src() -> Path | None:
    p = os.environ.get("HELIOS_SRC")
    return Path(p) if p and Path(p).is_dir() else None


def source_search(pattern: str, glob: str = "*.cpp", limit: int = 20, root: Path | None = None) -> dict:
    """Lines matching a regex in the Helios source (read-only), as file:line: text."""
    root = root or helios_src()
    if root is None:
        return {"ok": False, "error": "HELIOS_SRC is not set to a Helios checkout"}
    rx = re.compile(pattern)
    hits = []
    for f in sorted(root.rglob(glob)):
        if not f.is_file():
            continue
        for n, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{f.relative_to(root)}:{n}: {line.strip()[:200]}")
                if len(hits) >= limit:
                    return {"ok": True, "hits": hits, "truncated": True}
    return {"ok": True, "hits": hits, "truncated": False}


def source_read(path: str, start: int = 1, lines: int = 120, root: Path | None = None) -> dict:
    root = root or helios_src()
    if root is None:
        return {"ok": False, "error": "HELIOS_SRC is not set to a Helios checkout"}
    f = (root / path)
    if not _inside(f, root) or not f.is_file():
        return {"ok": False, "error": f"no file {path} in the Helios source"}
    text = f.read_text(errors="replace").splitlines()
    return {"ok": True, "path": path, "start": start, "total": len(text),
            "text": "\n".join(f"{i}: {t}" for i, t in enumerate(text[start - 1:start - 1 + lines], start))}
