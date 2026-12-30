"""Views the model designs itself: its own HTML and JavaScript, shown in a locked frame (the `view` panel).

The lock, in layers:
  - the frame is sandboxed (`allow-scripts` only): its origin is opaque, so it cannot read or change the viewer page,
    the chat, cookies or storage, open windows, submit forms or move the viewer page elsewhere;
  - the page it loads (/view/<id>) has its own Content-Security-Policy: no connections at all (fetch, WebSocket,
    beacons), scripts only inline or the viewer's own vendored files (three.js), images only from this server or
    data:/blob:, and `sandbox` again in case the page is opened in a tab of its own;
  - the HTML is refused if it names another site or reaches for the usual ways to leave the page (EXITS), and the
    viewer closes a frame that loads a second page anyway (it would have to navigate itself);
  - it sees only what the call gives it: the libraries' plants and cards, a run_python result, an open panel's spec,
    and pictures from /api/image (files under sim/out/).
Each view is kept in sim/out/viewer/views/<id>/: view.html as the model wrote it and inputs.json (what it was given,
with sha256), so it can be traced and shown again.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from itertools import count
from pathlib import Path

MAX_HTML = 300_000
VIEW_ID = re.compile(r"\d{8}-\d{6}-\d+-\d+")
_n = count(1)

# Another site, or a way to leave the page. Not a proof (code can build strings), a guard: the CSP, the sandbox and
# the second-load check stand behind it.
EXITS = re.compile(r"\b(?:https?|wss?|ftp|file):|[\"'(=]\s*//[a-z0-9-]+\.|"
                   r"\blocation\s*(?:=|\.\s*(?:href|assign|replace))|\bwindow\s*\.\s*open\s*\(|\bdocument\s*\.\s*domain\b|"
                   r"<\s*base\b|<\s*meta[^>]*http-equiv|\bsendBeacon\b|\bWebSocket\b|\bEventSource\b|"
                   r"\bRTCPeerConnection\b|\bserviceWorker\b|\bimportScripts\b", re.I)
# XML namespace names look like addresses but load nothing (document.createElementNS needs them for SVG)
NAMESPACES = ("http://www.w3.org/2000/svg", "http://www.w3.org/1999/xhtml", "http://www.w3.org/1999/xlink")

CSP = ("default-src 'none'; script-src 'unsafe-inline' 'self'; style-src 'unsafe-inline'; img-src 'self' data: blob:; "
       "font-src data:; media-src 'none'; connect-src 'none'; worker-src 'none'; frame-src 'none'; form-action 'none'; "
       "base-uri 'none'; frame-ancestors 'self'; sandbox allow-scripts")

# What every view gets before the model's HTML: `viewer` with the data, picture addresses, and the two messages it may
# send to the viewer (show a plant's pictures; its size and errors, so the panel fits and the model hears of errors).
PRELUDE = """<script id="viewer-data" type="application/json">%s</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById("viewer-data").textContent);
  const errors = [];
  const send = (m) => parent.postMessage({ ...m, view: data.id }, "*");
  const report = () => send({ type: "view_status", errors: errors.slice(0, 5),
    height: Math.ceil(Math.max(document.documentElement.scrollHeight, document.body?.scrollHeight ?? 0)) });
  addEventListener("error", (e) => { errors.push(String(e.message || e.target?.src || e.type)); report(); }, true);
  addEventListener("unhandledrejection", (e) => { errors.push("unhandled promise: " + String(e.reason)); report(); });
  const views = { side: "plant", top: "top", "close-up": "close" };
  window.viewer = {
    data,
    theme: data.theme,
    picture: (library, plant, view = "side", cutout = false) => cutout
      ? "/api/cutout?" + new URLSearchParams({ library, plant, view })
      : "/api/image?" + new URLSearchParams({ path: `sim/out/${library}/plants/${views[view] ?? view}_${String(plant).padStart(3, "0")}.png` }),
    image: (path) => "/api/image?" + new URLSearchParams({ path }),
    showPlants: (library, plants) => send({ type: "show_plant_pictures", library, plants: [].concat(plants) }),
    resize: report,
  };
  addEventListener("load", () => { report(); setTimeout(report, 400); new ResizeObserver(report).observe(document.documentElement); });
})();
</script>
"""


def check(html: str) -> str | None:
    """Why this HTML can't be shown, or None."""
    if not html.strip():
        return "html is empty"
    if len(html) > MAX_HTML:
        return f"html is {len(html)} characters; at most {MAX_HTML}"
    bare = html
    for ns in NAMESPACES:
        bare = bare.replace(ns, "")
    if m := EXITS.search(bare):
        return (f"{m.group(0)!r} is not allowed: a view runs locked, with no other sites and no way out of its frame "
                "(data comes in viewer.data, pictures from viewer.picture)")
    return None


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def save(html: str, data: dict, record: dict, views: Path) -> str:
    """Keep a view: its HTML, the data it is given, and the record of where that came from. Returns its id."""
    vid = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}-{next(_n)}"
    d = Path(views) / vid
    d.mkdir(parents=True)
    (d / "view.html").write_text(html)
    (d / "data.json").write_text(json.dumps({**data, "id": vid}))
    (d / "inputs.json").write_text(json.dumps({**record, "html_sha256": _sha(html.encode())}, indent=1))
    return vid


def page(views: Path, vid: str, theme: str = "light") -> str | None:
    """The page the frame loads: the prelude with the data, then the model's HTML."""
    d = Path(views) / vid
    if not VIEW_ID.fullmatch(vid) or not (d / "view.html").is_file():
        return None
    data = json.loads((d / "data.json").read_text())
    data["theme"] = theme if theme in ("light", "dark") else "light"
    blob = json.dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = (d / "view.html").read_text()
    head = f"<!doctype html><meta charset=utf-8><meta name=color-scheme content='light dark'>{PRELUDE % blob}"
    return head + html
