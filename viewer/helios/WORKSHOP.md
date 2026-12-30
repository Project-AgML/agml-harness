# Workshop: making what the viewer shows

You work in a **workspace**: a folder `runs/viewer-<name>/` (your `AGML_RUN_DIR`). It is not an agent run of the
loop. It holds a copy of the library you work with (`library/`), its card (`cards/`) and its build folder
(`memory/sim/`), copied from the run that made them. That run is only read. Write your code in `code/` and your
outputs in `out/`.

The workspace is **temporary**: it is deleted at the end of the session (the viewer stopping, or
`workspace.sh end <name>`). Edits of its plants that the person wants to keep are saved with `save_library_version`
(viewer server) as a version of a custom library (`runs/custom-<name>/`), which stays and is listed among the libraries;
the version records the library this copy was made from. Anything else in the workspace (code/, out/) goes with it.

## Tools
- **agml server** (`agml_server.py`): the tools the loop's agents use, for example `library_plants`, `library_view`,
  `plant_try`, `plant_render`, `helios_build_parameters`, `helios_source_search` and `helios_source_read`, `file_read`,
  `file_write`, `file_edit` and `job_status`. Their Helios jobs go to the viewer's own job folder, so they never wait
  for an agent run or hold one up.
- **workshop** (`workshop.py`): `helios_run(script, args)` runs a Python file of the workspace with Helios as a job
  (read it with `job_status`), and `image_view(path)` shows you an image your code wrote.
- **viewer** (`http://127.0.0.1:8504/mcp`): `show_meshes`, `show_field`, `show_images`, `show_library`,
  `show_card` and the other `show_*` tools put your results on screen for the person.

## What your code can import (`helios_run` sets the path)
- `pyhelios`.
- `build` (`sim/library/build.py`):
  - `plant_record(fd, link, p, i, seed, variant, age)` builds a library plant from its record as the library did;
  - `build_at(fd, link, p, seed, variant, age, k)` builds it at another age with a given height knob.
- `library_core`: `link_dir_of(manifest)`, `load_foundation(link_dir)`, `read_link(link_dir)`.
- `export_plant`:
  - `growth(lib, manifest, record)` gives the plant type, age and index a record was built with;
  - `mesh_groups(build, link)` gives the built plant's parts grouped by organ, for `glb.write`.
- `glb`: `write(path, groups)` writes a GLB with one node per organ, which `show_meshes` and `show_field` open.

`export_plant.export` shows the whole path from a record to a GLB.

## What the viewer opens
- **A mesh:** any `.glb` in the workspace. A `.json` beside it with the same name may give `label`, `height` (m) and
  `made_from` (what you built it from: the record's sha256, the age, your script and its sha256).
- **A field:** a `.json` with
  ```json
  {"plants": [{"mesh": "plant_6.glb", "label": "plant 6 (semi_dwarf, awned)"}],
   "layout": [[x, z, turn, k]],
   "plot": {"length": 2.0, "width": 1.0},
   "notes": "row spacing 0.2 m (given by the user: the card has none), 250 plants/m2, seed 1, ..."}
  ```
  - `x` is along the rows and `z` across them, in metres. `turn` is in degrees about the vertical. `k` is the
    index of the plant in `plants`.
  - Mesh paths are relative to the field file.
  - Each mesh is drawn once and repeated at its spots, so a few plants can fill thousands of spots. Up to 12 meshes
    and 20,000 spots in one field.
  - `scene` (optional) is how the field looks: all of it is your choice, so say what you chose and why.
    ```json
    "scene": {"sky": {"image": "../../assets/sky.jpg"},
              "ground": {"image": "../../assets/soil/Ground054_2K_Color.jpg", "tile": 2.0, "size": 400},
              "sun": {"elevation": 35, "azimuth": 200, "intensity": 2.6, "color": "#fff1dc"},
              "ambient": 0.9, "shadows": true,
              "haze": {"near": 40, "far": 400, "color": "#c9c6b8"},
              "start": {"x": -1.5, "z": 6.0, "height": 1.0, "heading": 0, "walk": true}}
    ```
    - `sky.image`: an equirectangular panorama (Poly Haven's "tonemapped" JPG of an HDRI), or `sky.color`.
    - `ground.image` is tiled every `tile` metres over a square `size` metres wide; or `ground.color`.
    - `sun`: `elevation` above the horizon and `azimuth` from +x (along the rows) toward +z, in degrees.
    - `start`: where the person stands (`x`, `z`, eye `height` in m) and looks (`heading`, from +x toward +z);
      `walk: true` starts them walking at eye level, as from a cart in an alley.
    - Image paths are relative to the field file, like mesh paths.
  - The viewer draws near plants in full and far plants as flat cut-outs, so the person can walk through the field
    (W A S D, drag to look). Its "Helios picture" button draws the same view in Helios, with Helios's shadows.

## Sky and ground images
- `asset_browse(url)` reads the catalogue of Poly Haven (`https://api.polyhaven.com/assets?t=hdris`,
  `?t=textures`, `/files/<id>`) or ambientCG (`https://ambientcg.com/api/v2/full_json?q=soil&include=downloadData`).
- `asset_fetch(url, name, why)` downloads a JPG/PNG (or an ambientCG zip, unpacked) into `assets/` and records its
  address, licence and sha256 in `assets/lock.yaml`.
- Only these two sites (both CC0). Say which images you used.

## Rules
- Libraries, runs and cards outside the workspace are only read. A changed plant is a new file in `out/`, never a
  change to a library.
- Say where each value came from: the card (which row), the person (their words), or your own choice.
- Keep what you made reproducible: write the inputs' sha256 and your script's path next to each output.
