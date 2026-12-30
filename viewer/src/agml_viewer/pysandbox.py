"""Run the model's Python in a jail (bubblewrap) and keep the run: code, inputs, outputs.

The jail (`bwrap`): its own network (none), processes, users and temp; the filesystem holds only the system's
/usr, this Python and the viewer's packages (read-only), the libraries the call names and their stored pictures (read-only, under /data) and
the run's own folder (/work, the only place it can write). Not the home folder, the repository, the knowledge base or
any key: the environment is emptied. Limits: TIMEOUT seconds, MEMORY_MB of memory, FILE_MB per file, NPROC processes.

Each run is kept in sim/out/viewer/python/<run>/: code.py, inputs.json (each library's files with their sha256),
result.json (what the panel shows) and the figures, so what a panel shows can be traced and run again.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from itertools import count
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMEOUT = 60
MEMORY_MB = 2048
FILE_MB = 50
NPROC = 64
MAX_LIBRARIES = 6
FOR_MODEL = 4000         # characters of the result the model reads
RUN_ID = re.compile(r"\d{8}-\d{6}-\d+-\d+")
_n = count(1)

BOOT = """import resource
for r, v in ((resource.RLIMIT_AS, {mem}), (resource.RLIMIT_FSIZE, {fsize}), (resource.RLIMIT_NPROC, {nproc}),
             (resource.RLIMIT_CPU, {cpu})):
    resource.setrlimit(r, (v, v))
import sys
sys.path.insert(0, "/work")
import viewer
viewer.main()
"""


def available() -> str | None:
    """None if the jail can run here, else why not."""
    if not shutil.which("bwrap"):
        return "bubblewrap (bwrap) is not installed, so Python cannot run safely here"
    return None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jail(work: Path, data: list[tuple[Path, str]]) -> list[str]:
    """The bwrap command: what the code can see. data: (host path, path inside) pairs, read-only."""
    py_home = Path(sys.base_prefix).resolve()
    venv = Path(sys.prefix).resolve()
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", str(py_home), str(py_home), "--ro-bind", str(venv), str(venv),
            # the venv's python points at the Python home by its unresolved name (uv links the minor version)
            *(["--ro-bind", str(py_home), sys.base_prefix] if Path(sys.base_prefix) != py_home else []),
            "--dir", "/data", "--bind", str(work), "/work", "--chdir", "/work"]
    for host, inside in data:
        argv += ["--ro-bind", str(host), inside]
    env = {"HOME": "/work", "MPLCONFIGDIR": "/work/.matplotlib", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "LANG": "C.UTF-8"}
    for k, v in env.items():
        argv += ["--setenv", k, v]
    return argv + [str(venv / "bin/python"), "-I", "-c", BOOT.format(
        mem=MEMORY_MB << 20, fsize=FILE_MB << 20, nproc=NPROC, cpu=TIMEOUT)]


def run(code: str, libraries: dict[str, dict], runs: Path, units: dict | None = None) -> dict:
    """Run `code` with `libraries` ({name: {"dir": library folder, "card": card file}}). Returns {ok, run, result}
    or {ok: False, error}."""
    if why := available():
        return {"ok": False, "error": why}
    if len(libraries) > MAX_LIBRARIES:
        return {"ok": False, "error": f"at most {MAX_LIBRARIES} libraries per run"}
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}-{next(_n)}"
    work = Path(runs) / run_id
    work.mkdir(parents=True)
    (work / "code.py").write_text(code)
    shutil.copyfile(HERE / "sandbox_lib.py", work / "viewer.py")
    data, inside, record = [], {}, {}
    for k, (name, lib) in enumerate(libraries.items()):
        d, c = Path(lib["dir"]), Path(lib["card"]) if lib.get("card") else None
        data.append((d / "plants.jsonl", f"/data/{k}/plants.jsonl"))
        inside[name] = {"plants": f"/data/{k}/plants.jsonl", "units": units or {}}
        record[name] = {"plants.jsonl": _sha(d / "plants.jsonl")}
        if lib.get("pictures"):                  # the stored pictures of its plants, read-only
            data.append((Path(lib["pictures"]), f"/data/{k}/pictures"))
            inside[name]["pictures"] = f"/data/{k}/pictures"
            record[name]["pictures"] = {"path": str(lib["pictures"]), "files": sum(1 for _ in Path(lib["pictures"]).iterdir())}
        if c and c.is_file():
            data.append((c, f"/data/{k}/card.yaml"))
            inside[name]["card"] = f"/data/{k}/card.yaml"
            record[name]["card"] = {"path": str(c), "sha256": _sha(c)}
    fonts = Path(runs) / ".matplotlib"          # matplotlib's font list, made by the first run that drew a figure
    if fonts.is_dir():
        shutil.copytree(fonts, work / ".matplotlib")
    (work / "inputs.json").write_text(json.dumps({"libraries": inside, "record": record,
                                                  "python": sys.version.split()[0]}, indent=1))
    try:
        p = subprocess.run(_jail(work, data), capture_output=True, text=True, timeout=TIMEOUT + 5)
    except subprocess.TimeoutExpired:
        result = {"outputs": [], "error": f"the code ran longer than {TIMEOUT} s and was stopped", "notes": []}
    else:
        try:
            result = json.loads((work / "result.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            why = (p.stderr or "").strip().splitlines()[-3:]
            result = {"outputs": [], "notes": [], "error": "the Python process stopped without a result (too "
                      "much memory or time?)" + (": " + " ".join(why) if why else "")}
    (work / "result.json").write_text(json.dumps(result))
    (work / "viewer.py").unlink(missing_ok=True)
    made = work / ".matplotlib"
    if made.is_dir():
        if not fonts.is_dir() and list(made.glob("fontlist-*.json")):
            shutil.copytree(made, fonts, ignore=lambda d, names: [n for n in names if not n.startswith("fontlist-")])
        shutil.rmtree(made)
    return {"ok": True, "run": run_id, "result": result}


def for_model(result: dict) -> str:
    """What the model reads back: the printed text, each table's first rows, what each chart holds, the error."""
    parts = []
    for o in result.get("outputs") or []:
        if o["type"] == "text":
            parts.append(o["text"].rstrip())
        elif o["type"] == "table":
            head = [" | ".join(o["columns"])] + [" | ".join(_short(r.get(c)) for c in o["columns"])
                                                 for r in o["rows"][:15]]
            more = f" (first 15 of {o['total']} rows)" if o["total"] > 15 else ""
            parts.append(f"[table {o['title']!r}{more}]\n" + "\n".join(head))
        elif o["type"] == "chart":
            n = o.get("n") if o["kind"] == "histogram" else len(o.get("rows") or [])
            parts.append(f"[{o['kind']} chart {o['title']!r}: {o['x']}" + (f" vs {o['y']}" if o.get("y") else "")
                         + f", {n} rows" + (f", colour by {o['color']}: {o['groups']}" if o.get("color") else "")
                         + "]")
        elif o["type"] == "figure":
            parts.append(f"[figure {o['title']!r}]")
        elif o["type"] == "markdown":
            parts.append(f"[markdown {o['title']!r}, {len(o['text'])} characters]")
    parts += [f"note: {n}" for n in result.get("notes") or []]
    if result.get("error"):
        parts.append("error: " + result["error"])
    text = "\n".join(p for p in parts if p) or "(no output: print, show_table or show_chart something)"
    return text[:FOR_MODEL] + ("\n[cut]" if len(text) > FOR_MODEL else "")


def shown(result: dict) -> bool:
    """The run made something for the user: a table, chart, figure or Markdown (printed text is for the model)."""
    return any(o["type"] != "text" for o in result.get("outputs") or [])


def _short(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)
