"""The viewer MCP server: tools that change what is on screen. It holds no data: the agml server finds things, these
tools show them. The chat uses it in-process; other MCP clients (Claude Code, a script) at http://127.0.0.1:8504/mcp."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal, TypedDict

from mcp.server.mcpserver import MCPServer

from agml_agent.helios_tools import ROOT
import hashlib
import json

import yaml

from agml_viewer import kb_page, pysandbox, views
from agml_viewer.edits import Edits
from agml_viewer.helios_pictures import HeliosPictures
from agml_viewer.made import MAX_MESHES, Made
from agml_viewer.panels import ViewState, image_error
from agml_viewer.plants import Plants, short_name
from agml_viewer.versions import Versions
from agml_viewer.workspaces import Workspaces


VIEW_WAIT = 4.0          # seconds show_view waits for the open page to report on a new view


class ImageRef(TypedDict):
    src: str
    caption: str


def build_server(state: ViewState, kb_root: Path, root: Path = ROOT, plants: Plants | None = None,
                 edits: Edits | None = None, helios: HeliosPictures | None = None,
                 versions: Versions | None = None) -> MCPServer:
    crops = plants or Plants(root)
    edited = edits or Edits(crops)
    saved = versions or Versions(crops, edited)
    pictures = helios or HeliosPictures(crops, edited, root)
    made = Made(root)
    server = MCPServer("agml-viewer")

    @server.tool()
    async def show_markdown(title: str, text: str, replace: str = "") -> dict:
        """Show a text panel: headings, lists, tables, links, bold, italic and code in Markdown (no HTML, no images).
        Use it for comparisons and summaries worth keeping on screen. `replace`: the id of a panel to put it in
        the place of. Returns the panel's id."""
        if not text.strip():
            return {"ok": False, "error": "text is empty"}
        first, _, rest = text.lstrip().partition("\n")
        if first.startswith("#") and first.strip("# ").casefold() == title.strip().casefold() and rest.strip():
            text = rest.lstrip()             # the panel already has its title on top
        return state.show({"type": "markdown", "title": title, "text": text}, replace)

    @server.tool()
    async def show_images(title: str, images: list[ImageRef], replace: str = "") -> dict:
        """Show a grid of images with captions. `src` is a dataset's examples_image_url as search_agml returns it, or
        the repository path of an image under sim/out/ (a render). To compare datasets, put one image of each in the
        same grid with the dataset's name as its caption."""
        if not images:
            return {"ok": False, "error": "images is empty"}
        errors = [e for im in images if (e := await asyncio.to_thread(image_error, im["src"], root))]
        if errors:
            return {"ok": False, "error": "; ".join(errors)}
        return state.show({"type": "images", "title": title, "images": [dict(im) for im in images]}, replace)

    @server.tool()
    async def show_kb_page(url: str, quotes: list[str] | None = None, section: int | None = None,
                           replace: str = "") -> dict:
        """Open a page of the local knowledge base (a paper, fact sheet or article) by the url kb_search gave (or
        doi:X). `quotes`: passages copied exactly from the page, one entry for each passage that matters (a sentence
        or a distinctive phrase, not a single common word). Every match is highlighted and the user steps through
        them; quotes_not_found lists those that are not on the page. `section`: the section number from kb_read to
        open at when there are no quotes."""
        quotes = [q for q in quotes or [] if q.strip()]
        p = await asyncio.to_thread(kb_page.page, kb_root, url, quotes)
        if not p["ok"]:
            return p
        if section is not None and not 0 <= section < len(p["sections"]):
            return {"ok": False, "error": f"section must be 0-{len(p['sections']) - 1}"}
        shown = state.show({"type": "kb_page", "title": p["title"], "url": p["url"], "quotes": quotes,
                            "section": section}, replace)
        return {**shown, "title": p["title"], "highlights": p["highlights"],
                "quotes_not_found": p["quotes_not_found"]}

    @server.tool()
    async def list_libraries() -> list[dict]:
        """The crop libraries on this computer: `library` (its path, the argument the other library tools take), crop,
        made_by (the run that grew it; reference-manual-* were made by hand) and number of plants."""
        return await asyncio.to_thread(crops.libraries)

    @server.tool()
    async def show_library(library: str, replace: str = "") -> dict:
        """Show a crop library: a picture and the measured traits of every plant, and how much of each trait's real
        range the plants cover. The user can click a plant to see it in 3D."""
        if err := await asyncio.to_thread(crops.problem, library):
            return {"ok": False, "error": err}
        return state.show({"type": "library", "title": f"{short_name(Path(library))} library", "library": library},
                          replace)

    @server.tool()
    async def show_card(library: str, replace: str = "") -> dict:
        """Show the crop card a library was grown from: plant types, organ forms (each with its sources, and everything
        each cited source grades), every trait range with its sources (a click opens the quote in the knowledge
        base), which of them the library used and how, what its plants reach, how traits go together, and any rows a
        person edited by hand. The result sums up what was used."""
        c = await asyncio.to_thread(crops.card, library)
        if not c["ok"]:
            return c
        shown = state.show({"type": "card", "title": f"Crop card of {short_name(Path(library))}", "library": library},
                           replace)
        use = {u: sorted({t["trait"] for t in c["traits"] if t["use"] == u})
               for u in ("varied", "built", "not used", "unknown")}
        return {**shown, "plant_types": list(c["plant_types"]), "traits": use,
                "organ_forms": {a["slot"]: [f["id"] for f in a["forms"]] for a in c["organ_forms"]},
                "edited_by_hand": [f"{h.get('trait')} ({h.get('organ_form') or h.get('plant_type') or 'all'})"
                                   for h in c["hand_edits"]],
                "relations_used": sum(r["used"] for r in c["relations"]), "relations": len(c["relations"])}

    @server.tool()
    async def show_forms(library: str, view: Literal["side", "top", "close-up"] = "close-up",
                         stage: int | None = None, replace: str = "") -> dict:
        """Show a library's plants by plant type and organ form: for each aspect of the card's organ forms (ear shape,
        awns, colour, ...), a grid with the plant types as rows and the forms as columns, each cell with how many
        plants have that form and a stored picture of one. Empty cells are forms the library has no plant of. Use it
        to see whether every type shows every form, and what each form looks like. The result lists the empty cells.
        stage: for a library grown through growth stages, the pictures at that BBCH stage (default: the last)."""
        r = await asyncio.to_thread(crops.forms, library, view, stage)
        if not r["ok"]:
            return r
        shown = state.show({"type": "forms", "title": f"Types and organ forms of {short_name(Path(library))}"
                            + (f", BBCH {stage}" if stage is not None else ""),
                            "library": library, "view": view, **({"stage": stage} if stage is not None else {})}, replace)
        return {**shown, "types": r["types"], "aspects": [a["slot"] for a in r["aspects"]],
                "missing": {a["slot"]: a["missing"] for a in r["aspects"] if a["missing"]},
                "plants_with_forms_not_on_card": {a["slot"]: a["other"] for a in r["aspects"] if a["other"]}}

    @server.tool()
    async def show_plant_pictures(library: str, plants: list[int],
                                  views: list[Literal["side", "top", "close-up"]] = ["side"], title: str = "",
                                  stage: int | None = None, replace: str = "") -> dict:
        """Show the stored pictures of 1 to 12 plants of a library, in the order given, captioned with plant type and
        height. Ready at once: use this when the user asks for images or pictures of plants, and show_plants_3d when
        they ask for 3D or want to turn or inspect a plant. stage: for a library grown through growth stages, the
        pictures at that BBCH stage (default: the plants as in the library, at their last stage)."""
        r = await asyncio.to_thread(crops.pictures, library, plants, views, stage)
        if not r["ok"]:
            return r
        shown = state.show({"type": "images", "title": title or f"{short_name(Path(library))}, plants "
                            + ", ".join(map(str, plants)) + (f", BBCH {stage}" if stage is not None else ""),
                            "images": r["images"], "small": True}, replace)
        return {**shown, "pictures": len(r["images"]), "missing": r["missing"]}

    @server.tool()
    async def show_growth(library: str, plant: int, view: Literal["side", "top", "close-up"] = "side",
                          replace: str = "") -> dict:
        """Show one plant of a library grown through growth stages at every stage, in order (seedling to ripening),
        each picture captioned with its BBCH stage, age and height. Use it when the user asks how a plant grows or
        wants to see its stages. A library grown at one age has no stages (the error says so)."""
        r = await asyncio.to_thread(crops.growth, library, plant, view)
        if not r["ok"]:
            return r
        shown = state.show({"type": "images", "title": f"{short_name(Path(library))}, plant {plant} through its stages",
                            "images": r["images"], "small": True}, replace)
        return {**shown, "stages": r["stages"], "missing": r["missing"]}

    @server.tool()
    async def show_meshes(title: str, meshes: list[ImageRef], replace: str = "") -> dict:
        """Show 1 to 9 3D meshes an agent made (.glb files in a workspace runs/viewer-*/, e.g. one plant at each
        growth stage, or a plant before and after a change), side by side at one scale. Each item: {src: the .glb's
        path, caption: its label}. A .json beside a .glb (same name) may give its height and what it was made
        from."""
        if not 1 <= len(meshes) <= MAX_MESHES:
            return {"ok": False, "error": f"give 1 to {MAX_MESHES} meshes"}
        got = [await asyncio.to_thread(made.mesh, m["src"]) for m in meshes]
        if bad := [g["error"] for g in got if not g["ok"]]:
            return {"ok": False, "error": "; ".join(bad)}
        return state.show({"type": "plants3d", "title": title,
                           "meshes": [{"path": g["path"], "label": m["caption"]} for g, m in zip(got, meshes)]}, replace)

    @server.tool()
    async def show_field(path: str, title: str = "", replace: str = "") -> dict:
        """Show a field an agent made, in 3D: a .json in a workspace (runs/viewer-*/) with {"plants": [{"mesh":
        .glb path (relative to the file's folder), "label"}], "layout": [[x, z, turn, k], ...] (x along the rows, z
        across, metres; turn in degrees; k: which plant), "plot": {"length", "width"} (m), "notes": how it was made}.
        Each mesh is drawn once and repeated at its spots. Cameras: oblique from 2 m, from above, along the rows."""
        f = await asyncio.to_thread(made.field, path)
        if not f["ok"]:
            return f
        shown = state.show({"type": "field3d", "title": title or f"Field {Path(f['path']).parent.name}: "
                            f"{f['plot']['length']:g} x {f['plot']['width']:g} m, {len(f['layout'])} plants",
                            "field": f["path"]}, replace)
        return {**shown, "plants": len(f["layout"]), "kinds": f["counts"]}

    @server.tool()
    async def show_helios_picture(panel: str, exact: bool = False, replace: str = "") -> dict:
        """Helios's own picture of a 3D plants panel (show_plants_3d, show_edits or show_meshes; its id from
        view_state), drawn by Helios's visualizer from its standard oblique side view, with the light the library's
        renders use: how Helios itself shows those plants. exact: Helios's exact colour mode (the stored colours
        without its 1.5x boost and tone mapping: deeper, less washed out). Takes seconds; opens as a picture beside the panel. The
        user can also press "Helios picture" in the panel for its current camera."""
        spec = next((p for p in state.panels if p["id"] == panel), None)
        if spec is None:
            return {"ok": False, "error": f"no panel {panel} on screen"}
        r = await asyncio.to_thread(pictures.picture, spec, None, exact=exact)
        if not r["ok"]:
            return r
        shown = state.show({"type": "images", "title": f"Helios's picture{' (exact colours)' * exact}: "
                            f"{spec.get('title', '')}",
                            "images": [{"src": r["image"], "caption": "drawn by Helios's visualizer"}]}, replace)
        if not replace and panel in [p["id"] for p in state.panels]:
            state.arrange([panel, shown["panel"]])
        return {**shown, "image": r["image"]}

    @server.tool()
    async def show_plants_3d(library: str, plants: list[int], stage: int | None = None, replace: str = "") -> dict:
        """Show 1 to 6 plants of a library in 3D, standing side by side at one scale, coloured by organ. Use
        library_plants to find the ids (e.g. the shortest and the tallest). A plant not shown before is first rebuilt
        in Helios from its record, which takes seconds to a minute. `plants` in the result gives each one's state:
        "building" fills in by itself, so don't wait or call again; "missing" was not started, for the reason given,
        and stays so until the user presses Try again in the panel (it shows the stored pictures meanwhile).
        stage: for a library grown through growth stages, the plants at that BBCH stage (default: the last, as in
        the library)."""
        return await crops.open(state, library, plants, replace, stage)

    @server.tool()
    async def edit_plant(library: str, plant: int, asked: str, targets: dict[str, float] = {},
                         forms: dict[str, str] = {}, helios: dict[str, dict[str, float]] = {},
                         stages: list[int] | None = None, stage: int | None = None, replace: str = "") -> dict:
        """Change a library plant as the user asks and show the original and the edited plant side by side in 3D.
        The library is never changed: the edit is a copy (scratch, in sim/out/viewer/edits/), rebuilt in Helios by the
        library's own build file. `asked`: the user's request in their words. `targets`: {trait: value} for traits
        the plant has a target for, in the card's units (library_plant or show_card give them, e.g. plant_height in m).
        `forms`: {"<organ>.<aspect>": form_id} from the card's organ forms (show_forms or show_card list them), e.g.
        {"spike_inflorescence.shape": "strongly_clavate"}. A form the card sizes with its own row (awn length of
        awned ears) gets that row, and its middle value unless you give one. Plant type cannot be changed: pick a
        plant of the type instead. The result has the edit's id, what changed, and notes (a value outside the card's
        range, a form the card gives for another type: built as asked, and say so to the user). Building takes
        seconds to a minute and fills in by itself; while an agent run is going, nothing is built (the panel says so).
        `helios` (only when the user asks for Helios's own settings): {shoot type: {setting path: value}}, from
        plant_helios_settings; these bypass the card and the build file, so say so.
        For a library grown through growth stages: `stages` leave it out to change the whole plant (every stage is
        rebuilt from the change: the same plant growing; the default), or give BBCH stages to change the plant at
        those stages only (ask the user which they mean when it is not clear); `stage`: the stage the original and
        the edited plant are shown at (e.g. the one the user is looking at; default the last).
        An edit stays scratch until saved into a library version (save_library_version)."""
        r = await asyncio.to_thread(edited.make, library, plant, asked, targets, forms, helios, stages, stage)
        if not r["ok"]:
            return r
        b = await asyncio.to_thread(edited.build, r["edit"])
        shown = state.show({"type": "plants3d", "title": f"{short_name(Path(library))}, plant {plant}: original and edited"
                            + (f", BBCH {stage}" if stage is not None else ""),
                            "library": library, "plants": [plant], "edits": [r["edit"]],
                            **({"stage": stage} if stage is not None else {})}, replace)
        await asyncio.to_thread(crops.build, library, [plant], stage)
        return {**shown, **r, "state": b.get("state")}

    @server.tool()
    async def plant_helios_settings(library: str, plant: int) -> dict:
        """What a library plant can be adjusted by: its card targets (value and the card's range), its organ forms,
        and Helios's own shoot settings as its build file left them ({shoot type: {path: {value, distribution,
        parameters}}}; null until the plant's mesh is rebuilt, which the 3D panel's Adjust drawer offers)."""
        return await asyncio.to_thread(crops.adjustable, library, plant)

    @server.tool()
    async def list_edits(library: str = "") -> list[dict]:
        """The plants edited so far (newest first), of one library or all: id, what was asked, the changes, the
        stages changed, state. An edit joins no library until it is saved (save_library_version)."""
        return await asyncio.to_thread(edited.listing, library)

    @server.tool()
    async def save_library_version(library: str, edits: list[str], name: str, asked: str,
                                   mode: Literal["new", "replace"] = "new") -> dict:
        """Save edited plants (ids from list_edits, all of `library`, one per plant) into a custom library of their
        own, when the user asks to keep their changes. The library they were made from is never changed (an
        agent-built library, or a custom one: both are only read). `name`: the custom library's name (lower-case,
        dashes), e.g. "wheat-short-awns"; ask the user for one if they gave none. mode "new" (the default) adds the
        next version v1, v2, ... of that custom library; mode "replace" saves over its latest version instead (the
        old one is kept under replaced/): only when the user asks to replace or overwrite it. `asked`: what the
        version is for, in the user's words. The other plants are copied as they are; each edited plant is rebuilt at
        every growth stage and drawn, which takes about a minute per plant: follow it with library_save_state, then
        show the new library (show_library) and its change log (list_custom_libraries)."""
        return await asyncio.to_thread(saved.save, library, edits, name, mode, asked, "agent for the user")

    @server.tool()
    async def open_workspace(library: str) -> dict:
        """Open a workspace for work that needs your own code (a field, meshes at each growth stage, a changed plant
        built your way): a temporary copy of the library (and its card and build folder) in runs/viewer-*/, which the
        agml-work and agml-workshop tools then use at once. It is deleted when the viewer stops (the end of the
        session); edits the user wants to keep are saved with save_library_version. Takes a few seconds; opening the
        same library again reuses the open one. Not needed for looking at, editing or saving plants."""
        return await asyncio.to_thread(Workspaces(root).open, library)

    @server.tool()
    async def library_save_state(save: str) -> dict:
        """How a save_library_version is going: saving, done (with the new version's `library`, and notes for edited
        plants outside the card's ranges), or failed (with why; nothing was saved)."""
        return await asyncio.to_thread(saved.state, save)

    @server.tool()
    async def list_custom_libraries() -> list[dict]:
        """The custom libraries saved from edits: each with its versions (library path, when, by whom, what was asked,
        the plants changed in that version and in all) and the agent-built library it started from."""
        return await asyncio.to_thread(saved.listing)

    @server.tool()
    async def show_edits(edits: list[str], replace: str = "") -> dict:
        """Show 1 to 6 edited plants (ids from list_edits) in 3D, each beside the plant it was made from."""
        got = [await asyncio.to_thread(edited.get, e) for e in edits[:6]]
        if not edits or None in got:
            return {"ok": False, "error": f"unknown edits: {[e for e, g in zip(edits, got) if g is None] or 'none given'}"}
        libs = {g["library"] for g in got}
        if len(libs) > 1:
            return {"ok": False, "error": "edits of one library at a time"}
        lib = libs.pop()
        for e in edits[:6]:
            await asyncio.to_thread(edited.build, e)
        plants = list(dict.fromkeys(g["plant"] for g in got))
        await asyncio.to_thread(crops.build, lib, plants)
        return state.show({"type": "plants3d", "title": f"{short_name(Path(lib))}: edited plants", "library": lib,
                           "plants": plants, "edits": edits[:6]}, replace)

    @server.tool()
    async def run_python(code: str, title: str, libraries: list[str] = [], replace: str = "") -> dict:
        """Run Python you write and show what it makes in a panel. Use it for any counting, ranking, statistics,
        comparison or chart over library data, rather than working numbers out yourself. In the code:
          plants(library)       DataFrame: plant, plant_type, each measured trait, target_<trait> (asked for)
          card_ranges(library)  DataFrame of the card's rows: trait, plant_type, min, typical, max, unit
          card(library)         the crop card (dict); units(library): {trait: unit}
          picture(library, plant, view="side"|"top"|"close-up")   the stored picture, a PIL image
          show_table(df, title)
          show_chart(df, x, y, kind="scatter"|"line"|"bar"|"histogram"|"pictures", color=None, title="", x_label="",
                     y_label="", tooltip=[columns], bins=20)    interactive; a click on a plant shows its
                     pictures; color: up to 3 groups on scatter and histogram, 8 on line and bar
                     kind="pictures": each plant's picture at its x (and y), up to 30 plants, view="side"|
                     "top"|"close-up": use it to show what plants look like along a trait
          show_markdown(title, text)   Markdown (df.to_markdown() makes a table)
          show_figure(fig)      a matplotlib figure, for what show_chart can't draw
          print(...)            for you only: you read it back, the user does not see it
        Only show_* calls open a panel: look around with print() first, then show the answer. Prefer show_chart to
        matplotlib (the user can hover, hide groups and click a plant). A run that fails opens no panel: fix it and run
        again. A run with the title of an open Python panel takes its place. pandas (pd), numpy (np), scipy,
        matplotlib and tabulate are there. `libraries`: the library paths list_libraries gives, that the code reads.
        No network, no other files; 60 s and 2 GB at most. Returns what was printed, the first rows of each table and
        the error, if any."""
        if not code.strip():
            return {"ok": False, "error": "code is empty"}
        given = await asyncio.to_thread(crops.inputs, libraries)
        if "error" in given:
            return {"ok": False, "error": given["error"]}
        r = await asyncio.to_thread(pysandbox.run, code, given, root / "sim/out/viewer/python", crops.units())
        if not r["ok"]:
            return r
        res, title = r["result"], title or "Python"
        out = {"ok": True, "run": r["run"], "result": pysandbox.for_model(res), "failed": bool(res.get("error"))}
        if out["failed"] or not pysandbox.shown(res):
            return {**out, "panel": None, "note": "no panel opened: the run " + (
                "failed" if out["failed"] else "showed nothing (print is for you; use show_table, show_chart, "
                "show_markdown or show_figure for the user)")}
        same = next((p["id"] for p in state.panels if p["type"] == "python" and p.get("title") == title), "")
        return {**out, **state.show({"type": "python", "title": title, "run": r["run"]}, replace or same)}

    def view_data(libraries: list[str], python_run: str, panel: dict | None) -> dict:
        """What a view is given, and the record of it: plants and cards of the libraries, a run_python result, a panel's
        spec. Or {error}."""
        libs = list(dict.fromkeys(libraries + ([panel["library"]] if panel and panel.get("library") else [])))
        run = python_run or (panel.get("run", "") if panel else "")
        given = crops.inputs(libs) if libs else {}
        if "error" in given:
            return given
        data, record = {"libraries": {}, "run": None, "panel": panel}, {"libraries": {}, "panel": panel}
        for name, lib in given.items():
            rows = [json.loads(l) for l in (lib["dir"] / "plants.jsonl").read_text().splitlines() if l.strip()]
            card = yaml.safe_load(lib["card"].read_text()) if lib["card"] else None
            data["libraries"][name] = {"plants": rows, "card": card, "units": crops.units()}
            record["libraries"][name] = {"plants.jsonl": hashlib.sha256((lib["dir"] / "plants.jsonl").read_bytes()).hexdigest(),
                                         "card": str(lib["card"]) if lib["card"] else None,
                                         "card_sha256": hashlib.sha256(lib["card"].read_bytes()).hexdigest() if lib["card"] else None}
        if run:
            f = root / "sim/out/viewer/python" / run / "result.json"
            if not pysandbox.RUN_ID.fullmatch(run) or not f.is_file():
                return {"error": f"no run_python run {run!r}"}
            res = json.loads(f.read_text())
            for o in res["outputs"]:
                if o["type"] == "figure":
                    o["src"] = f"sim/out/viewer/python/{run}/{o['file']}"
            data["run"], record["run"] = res, run
        return {"data": data, "record": record}

    @server.tool()
    async def show_view(title: str, html: str, libraries: list[str] = [], python_run: str = "", from_panel: str = "",
                        replace: str = "") -> dict:
        """Show a view you design yourself: your own HTML, CSS and JavaScript, for anything the other panels don't do
        (your own charts, layouts, pictures placed as you like, sliders, comparisons, three.js scenes). It runs in a
        locked frame: no network and no other sites, only what you pass it. In your script:
          viewer.data.libraries[library] = {plants: [plant records: i, group, targets, measured, ...], card, units}
          viewer.data.run      a run_python result (python_run): {outputs: [text, table, chart, markdown, figure]}
          viewer.data.panel    the spec of the panel from_panel names (to redo that panel in your own design)
          viewer.picture(library, plant, view="side"|"top"|"close-up", cutout=false)   an image address; cutout:
                               cropped to the plant on a see-through background
          viewer.showPlants(library, [plants])   opens their pictures beside your view
          viewer.theme         "light" or "dark": style for it
        three.js: <script type="importmap">{"imports": {"three": "/web/vendor/three/three.module.js",
        "three/addons/": "/web/vendor/three/addons/"}}</script>. To change an open panel: from_panel and replace set
        to its id. The result lists errors your page raised (fix and show again); view_state shows them later too."""
        if err := views.check(html):
            return {"ok": False, "error": err}
        panel = None
        if from_panel:
            panel = next((dict(p) for p in state.panels if p["id"] == from_panel), None)
            if panel is None:
                return {"ok": False, "error": f"no panel {from_panel!r}; open: {[p['id'] for p in state.panels]}"}
        got = await asyncio.to_thread(view_data, libraries, python_run, panel)
        if "error" in got:
            return {"ok": False, "error": got["error"]}
        vid = await asyncio.to_thread(views.save, html, got["data"], got["record"], root / "sim/out/viewer/views")
        shown = state.show({"type": "view", "title": title or "View", "view": vid}, replace)
        if not shown["ok"]:
            return shown
        pid = shown["panel"]
        for _ in range(int(VIEW_WAIT * 10)):   # the open page reports once the view has loaded
            if state.status.get(pid, {}).get("view") == vid:
                errs = state.status[pid]["errors"]
                return {**shown, "view": vid, "errors": errs,
                        "note": "the page reported errors: fix the code and show it again" if errs else "loaded without errors"}
            await asyncio.sleep(0.1)
        return {**shown, "view": vid, "errors": None, "note": "no open page reported on it yet; view_state shows its errors later"}

    @server.tool()
    async def view_state() -> dict:
        """Every open panel, and `shown`: the ids on screen now, side by side (the user may have changed either)."""
        snap = state.snapshot()
        for p in snap["panels"]:
            if p["type"] == "view" and state.status.get(p["id"], {}).get("view") == p["view"]:
                p["errors"] = state.status[p["id"]]["errors"]
            if len(p.get("text", "")) > 500:
                p["text"] = p["text"][:500] + " …"
        return snap

    @server.tool()
    async def arrange_view(panels: list[str]) -> dict:
        """Choose which open panels are on screen: these ids, side by side in this order (one id: that panel alone).
        The others stay open as tabs. Use it to compare two or three panels."""
        err = state.arrange(panels)
        return {"ok": False, "error": err} if err else {"ok": True}

    @server.tool()
    async def close_panel(panel: str) -> dict:
        """Close one panel by its id."""
        return {"ok": True} if state.close(panel) else {"ok": False, "error": f"no panel {panel!r}"}

    @server.tool()
    async def clear_view() -> dict:
        """Close every panel."""
        state.clear()
        return {"ok": True}

    return server
