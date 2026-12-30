"""The viewer's server: the page, the chat and the viewer MCP endpoint, on this computer only.

    cd viewer && uv run agml-viewer [--port 8504] [--kb ../kb] [--models my_models.yaml]

    /              the page (web/)
    /ws            the page's WebSocket: chat messages in, chat events and view changes out
    /api/kb/page   one knowledge base page with the quotes' positions
    /api/image     an image file under sim/out/
    /api/library   a crop library's plants and coverage
    /api/card      the crop card a library was grown from; /api/plant the numbers of one plant
    /api/plant3d   whether a plant's 3D mesh is ready, and what it was made from; /api/mesh is the mesh (GLB)
    /mcp           the viewer MCP server (display.py), for other MCP clients

It listens on 127.0.0.1 only and has no login, so requests another web page could send are refused: the Host header
and the WebSocket's Origin must be this server's own address.

Full conversations are written to sim/out/viewer/chats/ (outside git).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from mcp import Client, StdioServerParameters
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from agml_agent import runs
from agml_agent.helios_tools import ROOT, clean_env
from agml_viewer import kb_page, views
from agml_viewer.chat import PROVIDERS, READ_ONLY, SYSTEM, Conversation, Tools, load_models
from agml_viewer.display import build_server
from agml_viewer.panels import IMAGE_HOSTS, IMAGE_TYPES, ViewState, local_image
from agml_viewer.edits import Edits
from agml_viewer.versions import Versions
from agml_viewer.workspaces import Workspaces
from agml_viewer.helios_pictures import HeliosPictures
from agml_viewer.made import Made
from agml_viewer.plants import Plants, short_name

WEB = Path(__file__).with_name("web")
HOSTS = ("127.0.0.1", "localhost")


def _import_map_hash() -> str:
    """The page's one inline script, its import map (where `three` is), allowed by its hash; any other is refused."""
    text = re.search(r'<script type="importmap">(.*?)</script>', (WEB / "index.html").read_text(), re.S).group(1)
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


RUN_ID = re.compile(r"\d{8}-\d{6}-\d+-\d+")

HEADERS = {
    "Content-Security-Policy": "default-src 'self'; connect-src 'self' blob:; script-src 'self' " + _import_map_hash()
                               + "; img-src 'self' blob: " + " ".join(f"https://{h}" for h in IMAGE_HOSTS)
                               + "; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}


def agml_server(kb_root: Path) -> StdioServerParameters:
    """The existing agml MCP server as a subprocess: no API keys in its environment, and never inside a run (its
    calls are traced to sim/out/traces/, not to an agent run's folder)."""
    env = {k: v for k, v in clean_env().items() if k not in ("AGML_RUN_DIR", "AGML_ROLE", "AGML_SESSION")}
    return StdioServerParameters(command=sys.executable, args=["-m", "agml_agent.mcp_server"], cwd=str(ROOT),
                                 env={**env, "AGML_KB": str(kb_root)})


class PageFiles(StaticFiles):
    """The page's files, which the browser must check for a newer copy each time: an update shows on a reload."""

    def file_response(self, *args, **kwargs) -> Response:
        r = super().file_response(*args, **kwargs)
        r.headers["Cache-Control"] = "no-cache"
        if "/vendor/" in str(args[0]):          # three.js for views: their frames have no origin, so modules need CORS
            r.headers["Access-Control-Allow-Origin"] = "*"
        return r


class Session:
    """The one user's chat, shared by every open browser tab."""

    def __init__(self, view: ViewState, tools: Tools, models: list[dict], chats: Path, providers: dict,
                 plants: Plants, kb_root: Path, edits: Edits | None = None, helios: HeliosPictures | None = None,
                 versions: Versions | None = None):
        self.view, self.tools, self.models, self.chats, self.providers = view, tools, models, chats, providers
        self.plants, self.kb_root = plants, kb_root
        self.edits = edits or Edits(plants)
        self.versions = versions or Versions(plants, self.edits)
        self.saves: set = set()               # saves being watched (tasks): the new version opens when done
        self.helios = helios or HeliosPictures(plants, self.edits)
        self.drawing: set = set()             # Helios pictures being drawn (tasks, so the socket keeps reading)
        self.picked: dict[str, str] = {}      # chart panel -> the pictures panel its clicks fill
        self.source = ""                         # the panel the last clicked source opened in
        self.model = next((m for m in models if not m["missing"]), models[0])
        self.tabs: set[asyncio.Queue] = set()
        self.events: list[dict] = []             # the chat so far, for a tab opened later
        self.conv: Conversation | None = None
        self.task: asyncio.Task | None = None
        view.listeners.append(lambda snap: self.push({"type": "view", "view": snap}))

    def push(self, msg: dict) -> None:
        for q in self.tabs:
            q.put_nowait(msg)

    def emit(self, ev: dict) -> None:
        last = self.events[-1] if self.events else None
        if ev["kind"] in ("text", "think") and last and last["kind"] == ev["kind"]:
            last["text"] += ev["text"]           # streamed pieces are kept as one
        else:
            self.events.append(dict(ev))
        self.push({"type": "chat", "event": ev})

    @property
    def busy(self) -> bool:
        return self.task is not None and not self.task.done()

    def hello(self) -> dict:
        return {"type": "hello", "models": [{k: m[k] for k in ("id", "label", "missing")} for m in self.models],
                "model": self.model["id"], "busy": self.busy, "view": self.view.snapshot(),
                "chat": [dict(e) for e in self.events]}

    def _start(self) -> Conversation:
        m = self.model
        self.chats.mkdir(parents=True, exist_ok=True)
        path = self.chats / f"{dt.datetime.now():%Y-%m-%d_%H%M%S_%f}_{m['id']}.jsonl"

        def log(ev: dict) -> None:
            with open(path, "a") as f:
                f.write(json.dumps({"ts": dt.datetime.now().isoformat(timespec="milliseconds"), **ev},
                                   ensure_ascii=False) + "\n")

        log({"type": "start", "source": "viewer", "model": m, "git": runs._git(), "system": SYSTEM,
             "tools": self.tools.specs})
        return Conversation(self.providers[m["api"]](m, SYSTEM, self.tools.specs, log), self.tools.call, self.emit,
                            m.get("prices"))

    async def _send(self, text: str) -> None:
        try:
            if self.conv is None:
                self.conv = self._start()
            await self.conv.send(text)
        except Exception as e:                   # e.g. the model's client could not be made
            self.emit({"kind": "error", "text": f"{type(e).__name__}: {e}"[:1000]})

    async def stop(self) -> None:
        if self.busy:
            self.task.cancel()
            await asyncio.wait([self.task])

    async def show_source(self, ref: str, quote: str, panel: str) -> None:
        """The page of a source with its quote highlighted, next to the panel it was clicked in. One page panel is
        reused, so going through a card's sources does not pile up panels."""
        page = await asyncio.to_thread(kb_page.page, self.kb_root, ref, [quote] if quote else [])
        here = [p["id"] for p in self.view.panels]
        spec = {"type": "kb_page", "title": page.get("title") or ref, "url": page.get("url") or ref,
                "quotes": [quote] if quote else [], "section": None}
        self.source = self.view.show(spec, self.source if self.source in here else "")["panel"]
        if panel in here:
            self.view.arrange([panel, self.source])

    async def handle(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "send":
            text = str(msg.get("text", "")).strip()
            if not text or self.busy:
                return
            if self.model["missing"]:
                self.emit({"kind": "error", "text": f"{self.model['label']}: {self.model['missing']}"})
                return
            self.emit({"kind": "user", "text": text})
            self.task = asyncio.create_task(self._send(text))
            self.task.add_done_callback(lambda _: self.push({"type": "busy", "busy": self.busy}))
            self.push({"type": "busy", "busy": True})
        elif kind == "stop":
            await self.stop()
        elif kind == "new_chat":                 # also how the model is switched
            await self.stop()
            self.model = next((m for m in self.models if m["id"] == msg.get("model")), self.model)
            self.conv, self.events = None, []
            self.push(self.hello())
        elif kind == "close_panel":
            self.view.close(str(msg.get("panel")))
        elif kind == "build_edits":              # "Try again" in a 3D panel with edited plants
            for e in [str(x) for x in msg.get("edits") or []][:6]:
                await asyncio.to_thread(self.edits.build, e)
        elif kind == "show_plants":              # a click on a plant, or "Build" in a 3D panel (replace: that panel)
            ids = [i for i in msg.get("plants") or [] if isinstance(i, int)]
            st = msg.get("stage") if isinstance(msg.get("stage"), int) else None
            await self.plants.open(self.view, str(msg.get("library")), ids, str(msg.get("replace") or ""), st)
        elif kind == "show_plant_pictures":      # a click on a plant's point in a chart
            lib, ids = str(msg.get("library")), [i for i in msg.get("plants") or [] if isinstance(i, int)]
            r = await asyncio.to_thread(self.plants.pictures, lib, ids[:12], ["side"])
            if r["ok"]:
                chart, open_ = str(msg.get("panel")), [p["id"] for p in self.view.panels]
                old = self.picked.get(chart, "")          # one pictures panel per chart, reused
                pid = self.view.show({"type": "images", "small": True, "images": r["images"],
                                      "title": f"{short_name(Path(lib))}, plant{'s' * (len(ids) > 1)} "
                                               + ", ".join(map(str, ids))}, old if old in open_ else "")["panel"]
                self.picked[chart] = pid
                if chart in open_:
                    self.view.arrange([chart, pid])
        elif kind == "view_status":              # what a view's frame reported: its errors, for the model
            pid = str(msg.get("panel"))
            if any(p["id"] == pid and p.get("view") == msg.get("view") for p in self.view.panels):
                self.view.status[pid] = {"view": msg.get("view"), "errors": [str(e)[:300] for e in msg.get("errors") or []][:5]}
        elif kind == "show_card":
            lib = str(msg.get("library"))
            if not self.plants.problem(lib):
                self.view.show({"type": "card", "title": f"Crop card of {short_name(Path(lib))}", "library": lib})
        elif kind == "show_forms":
            lib, v = str(msg.get("library")), str(msg.get("view") or "close-up")
            old = str(msg.get("replace") or "")
            st = msg.get("stage") if isinstance(msg.get("stage"), int) else None
            if not self.plants.problem(lib) and v in ("side", "top", "close-up") \
                    and not self.plants.stage_problem(lib, st):
                self.view.show({"type": "forms", "title": f"Types and organ forms of {short_name(Path(lib))}"
                                + (f", BBCH {st}" if st is not None else ""), "library": lib, "view": v,
                                **({"stage": st} if st is not None else {})},
                               old if any(p["id"] == old for p in self.view.panels) else "")
        elif kind == "show_source":              # a click on a card's source: its page beside the card
            await self.show_source(str(msg.get("ref")), str(msg.get("quote") or ""), str(msg.get("panel")))
        elif kind == "arrange":
            self.view.arrange([str(p) for p in msg.get("panels") or []])
        elif kind == "show_libraries":           # the header's Libraries button
            old = next((p["id"] for p in self.view.panels if p["type"] == "libraries"), "")
            self.view.show({"type": "libraries", "title": "Crop libraries on this computer"}, old)
        elif kind == "show_library":             # a row of the libraries panel
            lib = str(msg.get("library"))
            if not self.plants.problem(lib):
                self.view.show({"type": "library", "title": f"Library: {short_name(Path(lib))}", "library": lib})
        elif kind == "read_helios":              # the Adjust drawer's "Read Helios settings": rebuild that plant
            lib, i = str(msg.get("library")), msg.get("plant")
            if isinstance(i, int):
                r = await asyncio.to_thread(self.plants.refresh, lib, i)
                if not r["ok"]:
                    self.emit({"kind": "error", "text": f"Read Helios settings: {r['error']}"})
        elif kind == "adjust":                   # the Adjust drawer's Build: an edit, shown in the same panel
            await self.adjust(msg)
        elif kind == "save_version":             # a 3D panel's "Save to a library version"
            await self.save_version(msg)
        elif kind in ("helios_picture", "helios_window"):   # the Helios buttons of a 3D panel
            spec = next((p for p in self.view.panels if p["id"] == str(msg.get("panel"))), None)
            if spec is None:
                return
            if kind == "helios_window":
                r = await asyncio.to_thread(self.helios.window, spec)
                if not r["ok"]:
                    self.emit({"kind": "error", "text": f"Open in Helios: {r['error']}"})
                return
            t = asyncio.create_task(self.helios_picture(spec, msg.get("camera"), msg.get("exact") is True))
            self.drawing.add(t)
            t.add_done_callback(self.drawing.discard)

    async def save_version(self, msg: dict) -> None:
        """The edits of a 3D panel saved into a custom library version (the latest edit of each plant), watched until
        built; the new version's library panel then opens."""
        lib, name, mode = str(msg.get("library")), str(msg.get("name") or "").strip(), str(msg.get("mode") or "new")
        latest = {}
        for e in [str(x) for x in msg.get("edits") or []]:
            if (g := self.edits.get(e)) is not None:
                latest[g["plant"]] = e                 # the panel lists edits oldest first
        asked = str(msg.get("asked") or "").strip() or "saved in the viewer"
        r = await asyncio.to_thread(self.versions.save, lib, list(latest.values()), name, mode, asked, "user (Save button)")
        if not r["ok"]:
            self.emit({"kind": "error", "text": f"Save: {r['error']}"})
            return
        self.emit({"kind": "note", "text": f"Saving plants {', '.join(map(str, r['plants']))} as {r['library']}: "
                                           + r["note"]})
        t = asyncio.create_task(self.watch_save(r["save"]))
        self.saves.add(t)
        t.add_done_callback(self.saves.discard)

    async def watch_save(self, sid: str, every: float = 3.0) -> None:
        while (s := await asyncio.to_thread(self.versions.state, sid))["state"] == "saving":
            await asyncio.sleep(every)
        if s["state"] == "failed":
            self.emit({"kind": "error", "text": f"Save failed (nothing saved): {s['error']}"})
            return
        notes = "; ".join(f"plant {p}: {', '.join(n)}" for p, n in (s.get("notes") or {}).items())
        self.emit({"kind": "note", "text": f"Saved {s['library']} ({s['mode']})." + (f" Outside the card: {notes}"[:1500]
                                                                                   if notes else "")})
        self.view.show({"type": "library", "title": f"Library: {short_name(Path(s['library']))}", "library": s["library"]})

    async def adjust(self, msg: dict) -> None:
        """An edit from the Adjust drawer's sliders, built and added to the panel it came from."""
        lib, i, pid = str(msg.get("library")), msg.get("plant"), str(msg.get("panel"))
        if not isinstance(i, int):
            return
        pick = lambda k: msg.get(k) if isinstance(msg.get(k), dict) else {}  # noqa: E731
        targets, forms, helios = pick("targets"), pick("forms"), pick("helios")
        said = "; ".join([*(f"{t} {v:g}" for t, v in targets.items() if isinstance(v, (int, float))),
                          *(f"{s} {f}" for s, f in forms.items()),
                          *(f"Helios {sh} {p} {v:g}" for sh, st in helios.items() if isinstance(st, dict)
                            for p, v in st.items() if isinstance(v, (int, float)))])
        st = msg.get("stage") if isinstance(msg.get("stage"), int) else None
        only = [st] if st is not None and msg.get("only_stage") is True else None
        said += f" (at BBCH {st} only)" if only else ""
        r = await asyncio.to_thread(self.edits.make, lib, i, f"adjusted in the viewer: {said}", targets, forms, helios,
                                    only, st)
        if not r["ok"]:
            self.emit({"kind": "error", "text": f"Adjust: {r['error']}"})
            return
        await asyncio.to_thread(self.edits.build, r["edit"])
        spec = next((p for p in self.view.panels if p["id"] == pid), None)
        if spec and spec.get("type") == "plants3d":
            new = {k: v for k, v in spec.items() if k != "id"}
            new["edits"] = [*(spec.get("edits") or []), r["edit"]][-4:]
            self.view.show(new, pid)
        else:
            self.view.show({"type": "plants3d", "title": f"{short_name(Path(lib))}, plant {i}, adjusted",
                            "library": lib, "plants": [i], "edits": [r["edit"]],
                            **({"stage": st} if st is not None else {})})
        if r["notes"]:
            self.emit({"kind": "note", "text": "Adjusted plant " + str(i) + ": " + "; ".join(r["notes"])[:1500]})

    async def helios_picture(self, spec: dict, camera, exact: bool = False) -> None:
        """Helios's picture of a 3D panel from its camera (exact: Helios's exact colours), opened beside it."""
        r = await asyncio.to_thread(self.helios.picture, spec, camera if isinstance(camera, dict) else None,
                                    exact=exact)
        if not r["ok"]:
            self.emit({"kind": "error", "text": f"Helios picture: {r['error']}"})
            return
        pid = self.view.show({"type": "images", "title": f"Helios's picture{' (exact colours)' * exact}: "
                              f"{spec.get('title', '')}",
                              "images": [{"src": r["image"], "match": spec["id"], "caption": (
                                  "drawn by Helios's visualizer from the panel's camera, in the 3D view's shape (click for the whole "
                                  "wider picture): the plants nearest the camera in full, the farther ones as cut-outs "
                                  "as the panel draws them, on the field's ground, lit by its sun (with Helios's shadows "
                                  "if the scene has them)"
                                  if spec.get("type") == "field3d" else
                                  "drawn by Helios's visualizer from the panel's camera, in the 3D view's shape (click for the whole "
                                  "wider picture), with the library renders' light"
                                  + (", in its exact colour mode" if exact else ""))}]})["panel"]
        if any(p["id"] == spec["id"] for p in self.view.panels):
            self.view.arrange([spec["id"], pid])


def own_origin(ws: WebSocket) -> bool:
    """The page that opened this WebSocket is this server's own."""
    u = urlsplit(ws.headers.get("origin", ""))
    return u.scheme == "http" and u.hostname in HOSTS and u.netloc == ws.headers.get("host")


def create_app(*, kb_root: Path, models: list[dict] | None = None, agml=None, providers: dict | None = None,
               root: Path = ROOT, plants: Plants | None = None) -> Starlette:
    """agml: what the agml MCP client connects to (default: the agml server as a subprocess)."""
    view = ViewState()
    crops = plants or Plants(root)
    edits = Edits(crops)
    helios = HeliosPictures(crops, edits, root)
    versions = Versions(crops, edits)
    display = build_server(view, kb_root, root, crops, edits, helios, versions)
    mcp_app = display.streamable_http_app()      # serves /mcp; refuses foreign Host and Origin headers itself
    models = load_models() if models is None else models

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        async with mcp_app.router.lifespan_context(mcp_app), Client(agml or agml_server(kb_root)) as data, \
                Client(display) as screen:
            tools = Tools()
            await tools.add(data, READ_ONLY)
            await tools.add(screen)
            app.state.session = Session(view, tools, models, root / "sim/out/viewer/chats", providers or PROVIDERS,
                                        crops, kb_root, edits, helios, versions)
            yield
            await app.state.session.stop()
            # the end of the session (user, 29 Dec): unsaved scratch goes, saved versions stay in the libraries
            gone = Workspaces(root).end_all()
            n = edits.discard_session()
            print(f"session ended: {n} scratch edit(s) deleted" + (f", temporary workspaces {gone} deleted" if gone
                                                                  else ""), flush=True)

    async def index(request) -> Response:
        return FileResponse(WEB / "index.html", headers=HEADERS)

    async def kb(request) -> Response:
        q = request.query_params
        p = await asyncio.to_thread(kb_page.page, kb_root, q.get("url", ""), q.getlist("quote"))
        return JSONResponse(p, status_code=200 if p["ok"] else 404, headers=HEADERS)

    async def image(request) -> Response:
        p = local_image(request.query_params.get("path", ""), root)
        if p is None:
            return JSONResponse({"error": "no such image under sim/out/"}, status_code=404)
        return FileResponse(p, media_type=IMAGE_TYPES[p.suffix.lower()], headers=HEADERS)

    async def libraries(request) -> Response:
        return JSONResponse({"ok": True, "libraries": await asyncio.to_thread(crops.libraries)}, headers=HEADERS)

    async def adjust(request) -> Response:
        r = await asyncio.to_thread(crops.adjustable, *plant_of(request))
        return JSONResponse(r, status_code=200 if r["ok"] else 404, headers=HEADERS)

    async def library(request) -> Response:
        r = await asyncio.to_thread(crops.summary, request.query_params.get("library", ""))
        return JSONResponse(r, status_code=200 if r["ok"] else 404, headers=HEADERS)

    def plant_of(request) -> tuple[str, int]:
        q = request.query_params
        return q.get("library", ""), int(q["plant"]) if q.get("plant", "").isdecimal() else -1

    def stage_of(request) -> int | None:
        st = request.query_params.get("stage", "")
        return int(st) if st.isdecimal() else None

    async def card(request) -> Response:
        r = await asyncio.to_thread(crops.card, request.query_params.get("library", ""))
        return JSONResponse(r, status_code=200 if r["ok"] else 404, headers=HEADERS)

    async def forms(request) -> Response:
        q = request.query_params
        st = q.get("stage", "")
        r = await asyncio.to_thread(crops.forms, q.get("library", ""), q.get("view", "close-up"),
                                    int(st) if st.lstrip("-").isdigit() else None)
        return JSONResponse(r, status_code=200 if r["ok"] else 404, headers=HEADERS)

    async def plant(request) -> Response:
        r = await asyncio.to_thread(crops.numbers, *plant_of(request))
        return JSONResponse(r, status_code=200 if r["ok"] else 404, headers=HEADERS)

    async def python(request) -> Response:
        run = request.query_params.get("run", "")
        f = root / "sim/out/viewer/python" / run
        if not RUN_ID.fullmatch(run) or not (f / "result.json").is_file():
            return JSONResponse({"error": "no such run"}, status_code=404)
        out = {**json.loads((f / "result.json").read_text()), "code": (f / "code.py").read_text(),
               "inputs": json.loads((f / "inputs.json").read_text()).get("record", {})}
        for o in out["outputs"]:
            if o["type"] == "figure":
                o["src"] = f"sim/out/viewer/python/{run}/{o['file']}"
            elif o["type"] == "chart" and o["kind"] == "pictures" and o.get("library"):
                ids = [r["plant"] for r in o["rows"] if isinstance(r.get("plant"), int)]
                o["pictures"] = await asyncio.to_thread(crops.picture_files, o["library"], ids, o.get("view", "side"))
        return JSONResponse(out, headers=HEADERS)

    async def view_page(request) -> Response:
        html = views.page(root / "sim/out/viewer/views", request.path_params["vid"], request.query_params.get("theme", ""))
        if html is None:
            return JSONResponse({"error": "no such view"}, status_code=404)
        return HTMLResponse(html, headers={"Content-Security-Policy": views.CSP, "X-Content-Type-Options": "nosniff",
                                           "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"})

    async def cutout(request) -> Response:
        q = request.query_params
        i = int(q["plant"]) if q.get("plant", "").isdecimal() else -1
        got = await asyncio.to_thread(crops.picture_files, q.get("library", ""), [i], q.get("view", "side"))
        p = local_image(got[i], root) if i in got else None
        if p is None:
            return JSONResponse({"error": "no stored picture of that plant"}, status_code=404)
        return FileResponse(p, media_type="image/png", headers=HEADERS)

    made = Made(root)

    def made_meta(info: dict) -> dict:
        """A made mesh as the 3D panel reads a library plant's: what its .json says, and nothing to warn about."""
        m = info["meta"]
        return {"plant": m.get("label") or Path(info["path"]).stem, "height": m.get("height"),
                "matches_record": True, "differences": [], "inputs_changed": [], "skipped": m.get("skipped", 0),
                "textures_not_found": m.get("textures_not_found", []), "made": m}

    async def plant3d(request) -> Response:
        if p := request.query_params.get("made"):
            info = await asyncio.to_thread(made.mesh, p)
            return JSONResponse({"state": "ready", "meta": made_meta(info)} if info["ok"] else
                                {"state": "failed", "error": info["error"]}, headers=HEADERS)
        if e := request.query_params.get("edit"):
            return JSONResponse(await asyncio.to_thread(edits.state, e), headers=HEADERS)
        return JSONResponse(await asyncio.to_thread(crops.state, *plant_of(request), stage_of(request)), headers=HEADERS)

    async def mesh(request) -> Response:
        if p := request.query_params.get("made"):
            info = await asyncio.to_thread(made.mesh, p)
            if not info["ok"]:
                return JSONResponse({"error": info["error"]}, status_code=404)
            return FileResponse(root / info["path"], media_type="model/gltf-binary", headers=HEADERS,
                                filename=Path(info["path"]).name)
        if e := request.query_params.get("edit"):
            if (await asyncio.to_thread(edits.state, e))["state"] != "ready":
                return JSONResponse({"error": "no mesh yet"}, status_code=404)
            return FileResponse(edits.mesh(e), media_type="model/gltf-binary", headers=HEADERS, filename=f"edit_{e}.glb")
        (lib, i), st = plant_of(request), stage_of(request)
        if (await asyncio.to_thread(crops.state, lib, i, st))["state"] != "ready":
            return JSONResponse({"error": "no mesh yet"}, status_code=404)
        return FileResponse(crops.mesh(lib, i, st), media_type="model/gltf-binary", headers=HEADERS,
                            filename=f"{Path(lib).name}_plant_{i:03d}{'' if st is None else f'_s{st}'}.glb")

    async def field(request) -> Response:
        f = await asyncio.to_thread(made.field, request.query_params.get("path", ""))
        return JSONResponse(f, status_code=200 if f["ok"] else 404, headers=HEADERS)

    async def asset(request) -> Response:
        """A scene image (sky, ground) a field names: a JPG or PNG under a workspace."""
        p = await asyncio.to_thread(made.image, request.query_params.get("path", ""))
        if p is None:
            return JSONResponse({"error": "no such image in a workspace"}, status_code=404)
        return FileResponse(p, headers=HEADERS)

    async def socket(ws: WebSocket) -> None:
        if not own_origin(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        ses: Session = ws.app.state.session
        out: asyncio.Queue = asyncio.Queue()
        out.put_nowait(ses.hello())
        ses.tabs.add(out)

        async def sender() -> None:
            while True:
                await ws.send_json(await out.get())

        sending = asyncio.create_task(sender())
        try:
            while True:
                msg = await ws.receive_json()
                if isinstance(msg, dict):
                    await ses.handle(msg)
        except (WebSocketDisconnect, ValueError):
            pass
        finally:
            ses.tabs.discard(out)
            sending.cancel()

    return Starlette(
        routes=[Route("/", index), Route("/api/kb/page", kb), Route("/api/image", image),
                Route("/api/library", library), Route("/api/libraries", libraries), Route("/api/adjust", adjust), Route("/api/card", card), Route("/api/forms", forms), Route("/api/python", python), Route("/api/cutout", cutout), Route("/view/{vid}", view_page), Route("/api/plant", plant),
                Route("/api/plant3d", plant3d), Route("/api/mesh", mesh), Route("/api/field", field), Route("/api/asset", asset),
                WebSocketRoute("/ws", socket), *mcp_app.routes, Mount("/web", PageFiles(directory=WEB))],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=list(HOSTS), www_redirect=False)],
        lifespan=lifespan)


def main() -> None:
    import uvicorn
    p = argparse.ArgumentParser(description="Local chat + viewer for AgML data, the knowledge base and crop models.")
    p.add_argument("--port", type=int, default=8504)
    p.add_argument("--kb", type=Path, default=Path(os.environ.get("AGML_KB") or ROOT / "kb"))
    p.add_argument("--models", type=Path, default=None, help="another models.yaml")
    a = p.parse_args()
    app = create_app(kb_root=a.kb.resolve(), models=load_models(a.models))
    print(f"viewer: http://127.0.0.1:{a.port}")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
