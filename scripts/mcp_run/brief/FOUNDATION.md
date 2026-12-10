# Simulation link and foundation (for a run)

A crop library is 50 plants sampled from the crop card's ranges, each built in Helios (pyhelios 0.1.44, Helios core
v1.3.100), measured on the built mesh and compared with its targets. The builder is fixed (`library_build`,
`plant_try`); what a run writes is the crop's **link** and **foundation**:

    memory/sim/<genus_species>/link.yaml       which card, which code, each card trait's status
    memory/sim/<genus_species>/foundation.py   builds one plant from trait targets, measures it
    memory/sim/prototypes/<name>.py            optional: geometry reusable across crops of one growth form

Helios has plant models for some crops (`PlantArchitecture.loadPlantModelFromLibrary`, e.g. "wheat", "soybean");
others need geometry written in Python and added to a Helios Context. Read the Helios source with
`helios_source_search` / `helios_source_read` to see what a model's parameters can and cannot change.

## link.yaml

```yaml
foundation: helios:<model> | python:<prototype>
helios: {core: v1.3.100, pyhelios: 0.1.44}
card: runs/<run_id>/cards/crops/<family>/<genus_species>.yaml   # repo-relative, inside the run (checked)
code: foundation.py
prototypes: [<name>, ...]          # files in memory/sim/prototypes/, importable by name
variants:
  v1: what this variant builds
build_age_days: <days>             # the age the library is built at
traits:                            # every trait on the card, each with a status:
  <trait id>:
    status: parameter | build | fixed | scene | none
    parameter: what in the model sets it          # parameter / build
    measure: how it is measured on the mesh, matching the card's convention
```

status: `parameter` a foundation parameter sets it, sampled from the card and measured; `build` set by the build
from other traits; `fixed` a model constant; `scene` set when a field is laid out; `none` no counterpart.

## foundation.py

Imported by the builder with `library_core` and the prototypes importable by name. Module attributes:

| name | meaning |
|---|---|
| `MODEL` | e.g. `"wheat"` or `"python:<prototype>"` |
| `VARIANTS` | tuple of variant names: `("v1", "v2")` (v1 Helios as it is, v2 with Python geometry); `("v2",)` when Helios has no model of the crop |
| `GROUPS` | crop groups plants alternate through (card `identity.groups` ids, or one label if none) |
| `SAMPLED` | `{trait: None \| "group" \| "<context phrase>"}`: traits sampled from the card; the value picks the card row (the plant's group row, a row whose context contains the phrase, or the ungrouped row) |
| `HEIGHT_KNOB` | `{"parameter": name, "trials": (k0, k1), "range": (lo, hi)}`: one model setting the builder solves so the plant's height hits its target (two trial builds, linear solve, clipped to range) |
| `HEIGHT_TRAIT` | optional, the card trait the plant's height is (default `plant_height`; e.g. `pseudostem_height`): used by the build log, the manifest and the report |
| `RENDER_HEIGHT` | optional, m framed by the plant renders (default 1.9) |
| `CLOSE_UP_DISTANCE` | optional, m from `extra["close_up"]` for the close-up render |

Functions (`t` = the plant's targets `{trait: value}`, `s` = settings dict, JSON-serialisable):

```python
def settings(t: dict, variant: str) -> dict            # targets -> model settings
def height_target(t: dict, variant: str) -> float      # the height the knob is solved for (m)
def prepare(s: dict, age: float, seed: int, variant: str) -> dict   # anything fixed before the knob solve
def finish(s, knob, age, seed, variant) -> dict        # optional: settings that need the final knob
def build(s: dict | None, knob: float, age: float, seed: int, variant: str) -> tuple  # (ctx, plant, plant_id)
def height(*built) -> float                            # the plant's height by the card's convention
def measure(ctx, plant, plant_id, s: dict, variant: str) -> tuple[dict, dict]
    # (measured {card trait id: value}, extra {e.g. "close_up": [x, y, z] of the main organ})
```

`build` must be deterministic for a given (s, knob, age, seed): a library is reproduced from its manifest alone
(`library_rebuild`). Tag primitives (`ctx.setPrimitiveData(uuid, "part", ...)`) so `measure` can find each organ.
Constants that are model choices rather than card values are named at the top of the file with a comment saying so.

## Workflow

1. v1: `plant_try` (variant v1, 1-3 plants) → `job_status` → `plant_render` to look → fix → repeat.
2. `library_build` (n=50, a NEW directory `library/<family>/<genus_species>/v1`) → `job_status`.
3. `library_check`, `library_rebuild` (must be 50 of 50 the same), `library_report` (out_dir in the run).
4. v2: the same with variant v2 and `library/<family>/<genus_species>/v2`, same n and seed.
5. `library_refresh` on v1 (the v2 code changed `foundation.py`; all plants must come out the same), then
   `library_check` on both. A directory that exists cannot be built again: build a new one (e.g. `v2b`) and say
   in the notes which is final.
