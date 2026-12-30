# AgML viewer

Chat on the left, a viewer on the right. The chat model finds things with the agml MCP server's read-only tools and
shows them with the viewer's own tools. Plan: `docs/viewer_plan.md`. So far: text, images, knowledge base
pages, crop libraries and their plants in 3D. Plants can be edited as copies; libraries themselves are never changed.

```bash
cd viewer
uv sync                  # its own environment (viewer/.venv); the repository's is not touched
uv run agml-viewer       # http://127.0.0.1:8504
uv run pytest            # tests: no network, no model calls, no Helios
node --test tests/*.mjs  # tests of the page's Markdown reader
```

- **Models** (`src/agml_viewer/models.yaml`): DeepSeek Flash, Claude Opus 5.5, or a local OpenAI-compatible server.
  Keys come from the environment. Switching models starts a new chat and keeps what is on screen.
- **Tools:** from the agml server only the names in `READ_ONLY` (`chat.py`); from the viewer server `show_markdown`,
  `show_images`, `show_kb_page`, `list_libraries`, `show_library`, `show_card`, `show_forms`, `show_plant_pictures`, `edit_plant`, `list_edits`, `show_edits`,
  `show_plants_3d`, `run_python`, `show_view`, `view_state`, `arrange_view`, `close_panel`, `clear_view` (`display.py`).
- **Other MCP clients** can drive the open page: `claude mcp add --transport http agml-viewer http://127.0.0.1:8504/mcp`.
- **Crop card of a library:** every trait range with its sources (a click opens the quote in the knowledge base), whether
  the library varied it, built it or left it out, and the same for relations. Read from the card the library's manifest
  names; the panel says so if the card changed since.
- **Plants by type and organ form** (`show_forms`, also a button on the library and card panels): for each aspect of
  the card's organ forms (ear shape, awns, colour, ...), a grid with the plant types as rows and the forms as columns;
  each cell has how many plants have that form and a stored picture of one (close-up, side or top); a click shows
  their pictures. An empty cell is a form the library has no plant of; plants with a form not on the card are listed.
  Read from stored files only: no Helios.
- **Organ forms on the card panel:** each form with its description, plant types, size (its rows, or why it has none
  from `form_sizes`) and sources; and, from the run's plant types file, everything each cited source grades and where
  the reader put it.
- **Hand edits:** rows a person changed on a run's card after its reader wrote it are listed in
  `runs/<id>/cards/hand_edits.yaml` (`edits: [{trait, organ_form, plant_type, date, by, why}]`); the card panel marks
  them "edited by hand" and says the card is not the reader's alone.
- **Editing plants by asking** (`edit_plant`, `list_edits`, `show_edits`, `edits.py`): "make plant 12's ear strongly
  clavate", "1.6 m tall". The chat model changes the plant's targets (in the card's units) or organ forms (from the
  card) in a **copy** of its record; the library is only read and never changes. The copy is rebuilt by the library's
  own build file (`helios/export_plant.py --edit`) and shown beside the original in 3D. Each edit is a folder
  `sim/out/viewer/edits/<id>/`: `edit.json` (what was asked, the changes, the new record, the original record's
  sha256 and the library files' sha256), `plant.glb`, `plant.json`. A form the card sizes with its own row (awn
  length of awned ears) takes that row, and its middle unless a value is given. Notes say when a value is outside the
  card's range, a form is given for another plant type, or no plant of the library has the form (its build file may
  not make it). Plant type can't be changed. Edits are scratch: they join no library and never go into a run.
- **Plants in 3D:** `helios/export_plant.py` rebuilds a library plant in Helios from its record, with the library's own
  code, and writes a GLB (one node per organ) and a JSON of what it was made from to `sim/out/viewer/meshes/`. Each is
  built once. The panel says so when a plant comes out different from its record. Saved GLBs also open in F3D.
- **What an agent made** (`show_meshes`, `show_field`, `made.py`, `web/field3d.js`): the viewer builds no fields,
  growth stages or changed plants itself. An agent makes them with its own code (Claude Code or another MCP client,
  with the agml server's tools and the workshop's `helios_run`: `helios/WORKSHOP.md`) in a workspace
  `runs/viewer-<name>/` (`helios/workspace.sh` copies a run's library, card and build folder there; the run is only
  read), and the viewer opens its `.glb` files and field files (layout + a few meshes, each drawn once and repeated at
  its spots; cameras oblique from 2 m, from above, along the rows). Only files under `runs/viewer-*/` are served.
- **Walkable fields** (28 Dec): a field file may carry a `scene` the agent chose (sky panorama, ground texture and
  tile size, sun elevation/azimuth, ambient, shadows, haze, where the person starts and whether walking: `made.py`,
  `helios/WORKSHOP.md`); without one, the field keeps Helios's look on plain soil. **Walk** (drag to look, W A S D or
  arrows, Shift to run, Esc stops) at an eye height (ground, cart 1 m, standing, drone). Near plants are full meshes,
  far ones crossed cut-outs made in the page once per plant, by square cells around the eye; **Detail** sets how many
  full plants (low/medium/high: about 250/700/1800). A 24-plot, 9,600-plant test field
  (`runs/viewer-run12/out/walktest/field.json`) ran at about 21 frames a second walking, headless on the RTX 3060.
  The sun's shadow box follows the view. **Helios picture** on a field: Helios draws the same camera with the up to
  100 plants nearest it sees, the scene's ground tiles, sky (`setBackgroundSkyTexture`) and sun, and its own
  shadows (`phong_shadowed`); about a minute. Scene images come only from Poly Haven and ambientCG (CC0) through the
  workshop's `asset_browse`/`asset_fetch`, each recorded in the workspace's `assets/lock.yaml`
  (`helios/ASSET_SOURCES.md`); `/api/asset` serves them from workspaces only.
- **Helios's look** (28 Dec): 3D panels draw "Helios colours" with Helios's own visualizer shading
  (`web/helios_look.js`, a port of `plugins/visualizer/shaders/primaryShader.frag` with its default values and the
  library renders' light), so they look like Helios's pictures. "Helios exact colours" is Helios's exact colour mode (no 1.5x colour
  boost, no tone mapping), deeper and less washed out. Each plant panel has two buttons that use Helios
  itself (`helios_pictures.py`, `helios/helios_view.py`, which loads the panel's GLB files into a Helios context):
  **Helios picture** (Helios draws the panel's current view, a job in the viewer's job folder, and the picture opens
  beside the panel; the tool `show_helios_picture` does the same from Helios's oblique side view) and **Open in
  Helios** (Helios's interactive window on this computer's screen, one at a time; page only).
- **Libraries** (header button, 28 Dec): every crop library on this computer (`/api/libraries`), grouped by
  species (subspecies and named variants under it): run, plants, date, stages; Open shows its library panel. A new
  crop appears once a run grows its library; a library still growing shows 0 plants.
- **Adjust** (3D plant panels, `web/adjust.js`, 28 Dec): sliders for a library plant's card targets (over the card's
  range for each, widened to take in the plant's own value), its organ forms, and under **Advanced** Helios's own
  shoot settings (about 85 per shoot type: leaf pitch, curvature, flexibility, peduncle length, ...). Build makes an
  edit (`edits.py`, scratch) built by the library's own build file and shown beside the original. Helios settings
  come from the plant's mesh: `export_plant.py` records them (`helios_shoots`, a hook on Helios's
  `defineShootType`) and applies an edit's overrides on top of the build file's own, after the plant's height is
  calibrated, then measures again (`measured_with_overrides`). They bypass the card and the build file, and the
  edit's notes say so. A mesh made before 28 Dec has no recorded settings: "Read Helios settings" rebuilds it once.
  Agents: `plant_helios_settings`, and `edit_plant` takes `helios`. Nothing reshapes while dragging: each Build is a
  Helios rebuild (about 40 s).
- **Its own Helios jobs** (28 Dec): the viewer's builds and those of an agent working with it go to
  `sim/out/viewer/jobs`, one at a time among themselves; an agent run's jobs (`sim/out/jobs`) neither refuse them
  nor are refused by them, so the viewer works while a run goes on (both share the CPU).
- **Organ names** come from the tags the crop's build file sets, else from Helios. Helios's internodes all show as the
  stem, tillers and branches included.
- **Python the model writes** (`run_python`, `pysandbox.py`): for counts, rankings, statistics and charts over library
  data. The code gets `plants(library)` (a pandas table), `card(library)`, `card_ranges(library)`, `show_table`,
  `picture(library, plant, view)` (the stored pictures, read-only), `show_chart` (scatter, line, bar, histogram, or pictures: each plant's stored picture at its x, and y if given, as
  a cut-out kept in `sim/out/viewer/cutouts/`; drawn by the page: hover for values, the legend hides a group, a Table
  button, a click on a plant's point shows its picture), `show_markdown(title, text)` and `show_figure`
  (matplotlib) (`sandbox_lib.py`). Only those open a panel: printed text is for the model (folded away in the panel),
  a failed run opens none, and a run with the title of an open Python panel replaces it. It runs
  in bubblewrap (`bwrap`, which must be installed): no network, no home folder, repository, knowledge base or keys,
  only the libraries the call names (read-only) and its own folder; 60 s, 2 GB. Each run is kept in
  `sim/out/viewer/python/<run>/`: the code, the libraries' sha256, the result and figures. The panel shows the code.
- **Views the model designs** (`show_view`, `views.py`): its own HTML, CSS and JavaScript, for anything the panels
  don't do; `from_panel` + `replace` redo an open panel. It runs in a sandboxed frame (scripts only, no origin) whose
  page has its own CSP (no connections, images only from this server, scripts inline or the vendored three.js); HTML
  naming another site or a way out of the frame is refused, and a frame that loads a page not of its own is closed.
  It gets only `viewer.data` (the libraries' plants and cards, a run_python result, a panel's spec) and
  `viewer.picture(...)`. Errors its page raises go back to the model. Each view is kept in
  `sim/out/viewer/views/<id>/` (HTML, data, sha256 of its inputs).
- **three.js** 0.187.0 is in `src/agml_viewer/web/vendor/three/`, so the page loads no code from other sites.
- **Panels are specs**, not HTML (`panels.py`). Images load only from the AgML website or from `sim/out/`.
- **Local only:** it listens on 127.0.0.1 and has no login. What you type and what the tools return goes to the API
  of the chat model you pick.
- **Record:** each chat is written in full to `sim/out/viewer/chats/*.jsonl` (model, system prompt, tool definitions,
  every message); the agml server's calls are also traced in `sim/out/traces/`.
