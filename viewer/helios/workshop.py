"""The workshop MCP server: what an agent working with the viewer needs beyond the agml server's tools, to make
what the viewer shows (fields, a plant at each growth stage, a changed plant) with its own code.

    helios_run   run a Python file of the workspace in the Helios environment, as a job in sim/out/viewer/jobs
                 (job_status of agml_server.py reads it); viewer/helios and sim/library are importable (glb.py,
                 export_plant.py's mesh_groups, build.py), the workspace is its working folder
    image_view   look at an image the agent's code made (PNG/JPEG in the workspace)
    asset_browse read a texture site's catalogue (JSON API) to find a sky or a ground texture
    asset_fetch  download a texture or sky image into the workspace's assets/, recorded in assets/lock.yaml (address,
                 site, licence, date, sha256), so anyone rebuilding the scene gets the same files
                 Sites (ASSET_SITES; viewer/helios/ASSET_SOURCES.md): Poly Haven and ambientCG, both CC0.

    viewer/.venv/bin/python viewer/helios/workshop.py       (the workspace: the viewer's open_workspace, current.py)

How to make meshes and fields: viewer/helios/WORKSHOP.md. The workspace is AGML_RUN_DIR: scripts and outputs stay in
it, and nothing here writes elsewhere (libraries, runs and cards are only read)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import shlex
import time
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from mcp.server.mcpserver import Image, MCPServer

from agml_agent import helios_tools as ht

sys.path.insert(0, str(Path(__file__).resolve().parent))  # current.py beside this file, however it is loaded
import current  # viewer/helios/current.py: the session's workspace, opened by the viewer's open_workspace

JOBS = ht.ROOT / "sim/out/viewer/jobs"
HERE = Path(__file__).resolve().parent
# Given to the client with the tools (Claude Code puts it in its system prompt while this server is connected).
INSTRUCTIONS = """You are working with a crop library in a viewer workspace (runs/viewer-*/), and a
person watches what you show at http://127.0.0.1:8504.
- When the task needs your own code (a field, meshes at each stage, a changed plant), first open a workspace with the
  viewer's open_workspace(library): a temporary copy of that library, deleted when the viewer stops. These tools follow
  it at once. Edits the person wants to keep are saved with save_library_version; nothing else in the workspace stays.
- Work only through the MCP tools (agml-work, agml-workshop, agml-viewer), not your own shell or file tools: your
  tool calls are the record of the work (traced, and used to train open models that have only these tools).
- Read WORKSHOP.md first (file_read("WORKSHOP.md"): the workspace's copy of viewer/helios/WORKSHOP.md): what the
  workspace holds, what your scripts can import, and the files the viewer opens.
- Write code with file_write into code/ and run it with helios_run; outputs go in out/; show them with the viewer's
  show_* tools (show_meshes, show_field). Libraries, runs and cards outside the workspace are only read.
- Say where each value came from (the card, the person, or your own choice) and what is not from the card.
- Sky and ground images for a field's scene: find them with asset_browse and download them with asset_fetch (Poly
  Haven and ambientCG, CC0); say which you used."""
server = MCPServer("agml-workshop", instructions=INSTRUCTIONS)


def workspace() -> Path | None:
    w = current.follow()
    p = (ht.ROOT / w).resolve() if w else None
    return p if p and p.is_dir() and p.parent == (ht.ROOT / "runs").resolve() and p.name.startswith("viewer-") else None


def trace(tool: str, arguments: dict, result) -> None:
    """Each call to this server, in the workspace's traces/workshop.jsonl (the agml server keeps traces/mcp.jsonl)."""
    w = workspace()
    if w is None:
        return
    (w / "traces").mkdir(exist_ok=True)
    out = result if isinstance(result, dict) else {"image": arguments.get("path")}
    with open(w / "traces/workshop.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": tool, "arguments": arguments,
                            "result": out}) + "\n")


def inside(path: str, w: Path) -> Path | None:
    p = (w / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
    if not p.is_relative_to(w):
        p = (ht.ROOT / path).resolve()
    return p if p.is_relative_to(w) else None


@server.tool()
def helios_run(script: str, args: list[str] = []) -> dict:
    """Run a Python file of the workspace (path relative to it, e.g. "code/field.py") with the Helios environment,
    as a background job: its working folder is the workspace, and it may import pyhelios, the viewer's glb.py and
    export_plant.py (mesh_groups), and sim/library (build.py: plant_record, build_at). Write outputs into the
    workspace (e.g. out/). One job at a time among the viewer's; an agent run's jobs don't count. Returns the job's
    id: job_status(job_id) gives its state and log."""
    r = _helios_run(script, args)
    trace("helios_run", {"script": script, "args": args}, r)
    return r


def _helios_run(script: str, args: list[str]) -> dict:
    w = workspace()
    if w is None:
        return {"ok": False, "error": "not a workspace: none is open; open one with the viewer's open_workspace(library)"}
    p = inside(script, w)
    if p is None or p.suffix != ".py" or not p.is_file():
        return {"ok": False, "error": f"no Python file {script!r} in the workspace {w.relative_to(ht.ROOT)}"}
    if not all(isinstance(a, str) for a in args):
        return {"ok": False, "error": "args are strings"}
    path = os.pathsep.join(map(str, [HERE, ht.LIB]))
    argv = ["cd", shlex.quote(str(w)), "&&", f"PYTHONPATH={shlex.quote(path)}", shlex.quote(str(ht.HELIOS_PY)),
            shlex.quote(str(p)), *map(shlex.quote, args)]
    return _start(argv, w)


def _start(words: list[str], w: Path) -> dict:
    """helios_tools.start quotes every word; this command needs `cd ... &&`, so it goes through bash -c."""
    return ht.start("workshop", ["bash", "-c", " ".join(words)], str(w), JOBS)


@server.tool()
def image_view(path: str):
    """Look at an image (PNG or JPEG) in the workspace, e.g. a render your code wrote."""
    r = _image_view(path)
    trace("image_view", {"path": path}, r)
    return r


def _image_view(path: str):
    w = workspace()
    p = inside(path, w) if w else None
    if p is None or p.suffix.lower() not in (".png", ".jpg", ".jpeg") or not p.is_file():
        return {"ok": False, "error": f"no PNG or JPEG {path!r} in the workspace"}
    return Image(path=str(p))


# ---------------------------------------------------------------------------------------------------- scene images

# Where scene images may come from: free CC0 texture and sky sites (user, 28 Dec). Each: the hosts its catalogue and
# files are on, its licence and where that licence is stated. Listed for docs in viewer/helios/ASSET_SOURCES.md.
ASSET_SITES = {
    "Poly Haven": {"hosts": ["api.polyhaven.com", "dl.polyhaven.org"], "licence": "CC0 1.0",
                   "licence_url": "https://polyhaven.com/license",
                   "catalogue": "https://api.polyhaven.com/assets?t=hdris (skies) or ?t=textures&c=terrain; "
                                "https://api.polyhaven.com/files/<id> lists an asset's files"},
    "ambientCG": {"hosts": ["ambientcg.com", "acg-download.struffelproductions.com"], "licence": "CC0 1.0",
                  "licence_url": "https://docs.ambientcg.com/license/",
                  "catalogue": "https://ambientcg.com/api/v2/full_json?q=<words>&include=downloadData; files are "
                               "zips (https://ambientcg.com/get?file=<id>_2K-JPG.zip)"},
}
AGENT = "agml-viewer-workshop/1.0"          # a generic client name: nothing about the user goes to these sites
MAX_BYTES = 150_000_000
IMAGES = (".jpg", ".jpeg", ".png")


def site_of(url: str) -> str | None:
    u = urlsplit(url)
    if u.scheme != "https":
        return None
    return next((name for name, s in ASSET_SITES.items() if u.hostname in s["hosts"]), None)


class _Stay(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another host of the allowed sites."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if site_of(newurl) is None:
            raise urllib.error.URLError(f"redirected outside the allowed sites: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(url: str, limit: int) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.build_opener(_Stay).open(req, timeout=60) as r:
        data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"larger than {limit // 1_000_000} MB")
        return data, r.geturl()


def sites_text() -> str:
    return "; ".join(f"{n} ({', '.join(s['hosts'])})" for n, s in ASSET_SITES.items())


@server.tool()
def asset_browse(url: str, find: str = "") -> dict:
    """Read a texture site's catalogue (a JSON API page) to find a sky panorama or a ground texture: Poly Haven
    (https://api.polyhaven.com/assets?t=hdris, ?t=textures&c=terrain, /info/<id>, /files/<id>: the files with their
    addresses; for a sky use the "tonemapped" JPG) or ambientCG (https://ambientcg.com/api/v2/full_json?q=soil&
    include=downloadData). A Poly Haven list comes compact (each asset's name, categories and tags); `find`: words
    that keep only the entries naming all of them (e.g. "farm", "soil dry"). Returns the JSON (cut at 40,000
    characters)."""
    r = _asset_browse(url, find)
    trace("asset_browse", {"url": url, "find": find},
          {k: v for k, v in r.items() if k != "json"} | {"chars": len(r.get("json", ""))})
    return r


def _compact(d, find: str):
    """A catalogue made shorter: Poly Haven's asset list as {id: {name, categories, tags}}, ambientCG's foundAssets
    without previews and statistics; with `find`, only the entries whose text has every word."""
    words = find.lower().split()
    has = lambda key, v: all(x in (key + " " + json.dumps(v)).lower() for x in words)  # noqa: E731
    if isinstance(d, dict) and d and all(isinstance(v, dict) and "name" in v for v in d.values()):
        d = {k: {f: v.get(f) for f in ("name", "categories", "tags")} for k, v in d.items()}
        return {k: v for k, v in d.items() if has(k, v)}
    if isinstance(d, dict) and isinstance(d.get("foundAssets"), list):
        drop = ("previewImage", "statisticsData", "displayCategory", "shortLink")
        found = [{k: v for k, v in a.items() if k not in drop} for a in d["foundAssets"] if isinstance(a, dict)]
        return {"numberOfResults": d.get("numberOfResults"), "nextPageHttp": d.get("nextPageHttp"),
                "foundAssets": [a for a in found if has(str(a.get("assetId", "")), a)]}
    return d


def _asset_browse(url: str, find: str = "") -> dict:
    if site_of(url) is None:
        return {"ok": False, "error": f"only these sites: {sites_text()}"}
    try:
        data, _ = _get(url, 20_000_000)
        d = _compact(json.loads(data), find)
        text = json.dumps(d, separators=(",", ":"))
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    return {"ok": True, "site": site_of(url), "entries": len(d.get("foundAssets", d)) if isinstance(d, dict) else None,
            "json": text[:40_000], "cut": len(text) > 40_000}


@server.tool()
def asset_fetch(url: str, name: str = "", why: str = "") -> dict:
    """Download a sky or ground image from Poly Haven or ambientCG into the workspace's assets/ folder: a JPG or PNG,
    or an ambientCG zip (its JPG/PNG maps are unpacked into assets/<zip name>/). `name`: the file name to save as
    (default: the address's). `why`: what it is for (e.g. "field sky"). Each file is recorded in assets/lock.yaml
    with its address, site, licence, date and sha256. Returns the saved files (paths to use in a field's scene)."""
    r = _asset_fetch(url, name, why)
    trace("asset_fetch", {"url": url, "name": name, "why": why}, r)
    return r


def _asset_fetch(url: str, name: str, why: str) -> dict:
    w = workspace()
    if w is None:
        return {"ok": False, "error": "not a workspace: none is open; open one with the viewer's open_workspace(library)"}
    site = site_of(url)
    if site is None:
        return {"ok": False, "error": f"only these sites: {sites_text()}"}
    try:
        data, final = _get(url, MAX_BYTES)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    base = Path(urlsplit(final).path).name
    out = w / "assets"
    out.mkdir(exist_ok=True)
    saved = []
    if base.lower().endswith(".zip") or data[:2] == b"PK":
        sub = out / Path(name or base).stem
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():
                if m.lower().endswith(IMAGES) and not m.startswith(("/", "..")) and ".." not in m:
                    f = sub / Path(m).name
                    f.parent.mkdir(exist_ok=True)
                    f.write_bytes(z.read(m))
                    saved.append(f)
        if not saved:
            return {"ok": False, "error": "the zip has no JPG or PNG images"}
    else:
        f = out / Path(name or base).name
        if f.suffix.lower() not in IMAGES:
            return {"ok": False, "error": f"{f.name}: only JPG or PNG images (a sky: Poly Haven's tonemapped JPG)"}
        f.write_bytes(data)
        saved.append(f)
    lock = out / "lock.yaml"
    entries = (yaml.safe_load(lock.read_text()) or []) if lock.exists() else []
    s = ASSET_SITES[site]
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for f in saved:
        rel = f.relative_to(w).as_posix()
        entries = [e for e in entries if e.get("file") != rel]
        entries.append({"file": rel, "url": url, **({"downloaded_from": final} if final != url else {}),
                        "site": site, "licence": s["licence"], "licence_url": s["licence_url"], "fetched": now,
                        "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                        **({"why": why} if why else {})})
    lock.write_text("# Scene images downloaded by the agent (workshop asset_fetch): where each came from, its licence\n"
                    "# and its sha256, so the same files can be fetched again.\n"
                    + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True))
    return {"ok": True, "site": site, "licence": s["licence"],
            "files": [{"path": f.relative_to(w).as_posix(), "bytes": f.stat().st_size} for f in saved]}


if __name__ == "__main__":
    server.run()
