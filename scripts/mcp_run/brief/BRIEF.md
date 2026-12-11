# Task: a crop card and a crop library for {crops}

You work inside run `{run_id}` through the agml-agent MCP tools only. Paths are relative to the run folder
(`run_info`). Your tool calls are recorded.

## What is fixed, what you write
Each layer is built only from the layers before it, which are frozen while you work:

| layer | who changes it | in this run |
|---|---|---|
| knowledge base (`kb_search`, `kb_read`, `kb_name`, `papers_coverage`) | rebuilt between runs | read only |
| vocabulary `memory/vocab/` (339 organs from the Plant Ontology, 210 traits from the Trait Ontology, 12 forms, BBCH stages: one name each, how to measure it) | a person, between runs | `vocab_search` (too large to read whole); a missing term goes in the card's `new_terms` |
| Helios source (`helios_source_search`, `helios_source_read`; pinned v1.3.100) | nobody | read only |
| **card** `cards/crops/<family>/<genus_species>.yaml` | you (step 1) | write, `validate_card` |
| **build file** `memory/sim/<genus_species>/foundation.py` | you (step 2) | write, try, build |
| library `library/<family>/<genus_species>/v1` (plants, manifest, renders) | the library tools only | append-only versions |
| independent check | the launcher, after your session | rebuilds plants, tests the card's rows on them |

The run has two sessions per crop; the prompt says which: step 1 (card), or steps 2 and 3 (library, notes).

## Step 1: the card
Find the accepted name with `kb_name`. Find each organ, trait and form id with `vocab_search` ("fruit length",
"corm"); a trait whose `measure_from` is `template` was added from its ontology definition: say in the row's
`context` how the source measured it. Search the knowledge base for the crop's organs, how they are put together,
its development and measurable traits (sizes, counts, angles, and how each was measured); `kb_read` with `contains`
finds the rows of a table; `papers_coverage` finds papers that give a trait next to a number. Every value needs a
source whose quote is in the knowledge base (url or `doi:`, the sentence, the date read). Run `validate_card`
until it has no errors.

```yaml
new_terms: {traits: {<id>: {organ: <organ>, category: size, units: [m], measure: <how, on the plant>, definition: ...,
                            sources: [...], added_by: <you>, added: <date>}}}   # only what memory/vocab lacks
identity: {accepted_name: Genus species, common_names: [...], synonyms: [], family: Familyaceae, eppo_code: XXXXX,
           gbif_id: null, form: <forms id>, groups: {<group_id>: what sets it apart}}
organs: {<organ>: plant, <organ>: <parent organ>}                 # vocab organ ids
architecture:                                                     # how the plant is put together (below)
  - {organ: <organ>, attached_to: <organ or plant>, position: top, direction: pendulous, posture: nodding,
     arrangement: tiers, ends_in: <organ or dormant>, group: <group_id>, context: ..., sources: [...]}
  - {organ: <vocab organ the crop lacks>, absent: true, sources: [...]}
development: {scale: <the crop's scale>, stages: [{bbch: <0-9>, local: <stage>, days_after_sowing: {min: , max: }, sources: [...]}]}
traits:
  - {trait: <vocab trait>, min: , typical: , max: , unit: m, stage: <bbch>, group: <group_id>, context: <which plants, where>,
     sources: [{ref: https://..., quote: "the sentence", accessed: <date>}]}
relations:                                                        # optional, sourced
  - {kind: ratio, trait: <a>, of: [<b>, <c>], sources: [...]}     # a = b / c, bounded by a's own row
  - {kind: correlation, traits: [<b>, <c>], r: , context: , sources: [...]}   # all pairs from one table
conditions: [{id: , kind: nutrient | water | temperature | disease | pest | mechanical | weed, visible: ,
              effects: [{trait: , change: increase | decrease, by: }], sources: [...]}]
notes: what the knowledge base lacks
```

**Which plants.** A card describes the cultivated crop. Values from wild plants, subspecies or other species go only
in a `group` named for them, never in the crop's own rows; a hybrid has its own card. A maximum ("up to 2.7 m") is
only a `max`, never `min` or `typical`; with no source for the low end, leave the trait out and say so in `notes`.
Ranges describe the crop as the literature reports it (not one cultivar); say in `context` what plants they describe.

**Architecture.** One sourced row per fact the sources state ("emerges at the top", "a hanging cluster"); leave out
what they do not say. The library is checked against these rows on every built plant, so write each one you find.
- `position` on `attached_to`: `base`, `along`, `top` (upper end of a stem), `tip` (far end of an organ that is not
  upright), `axil`.
- `direction`, the organ's axis from base to tip: erect (within 30° of vertical), ascending (20-60° above
  horizontal), horizontal (within 20°), descending (20-60° below), pendulous (more than 60° below).
- `posture`, how an axis bends along its length: `erect`, `arching` (rises, then bends down), `nodding` (its end
  hangs, beside its parent).
- `ends_in`, for a stem or branch: what its tip becomes (an organ of the card, e.g. the inflorescence, or `dormant`).
- `arrangement` of several: single, spiral, alternate, opposite, whorled, distichous, tiers.
- `absent: true`: an organ of the vocabulary the crop (or a `group`) does not have, e.g. no awns.

## Step 2: the library
Write `memory/sim/<genus_species>/foundation.py`. It builds one plant from trait targets and measures it; the
builder samples 50 plants from the card, solves each plant's height, measures it, renders it, and records which
organ sits where. **Every plant is built with Helios's plant structure**: a stem is a chain of phytomers (internode,
node with leaf and axillary bud), and each shoot tip keeps growing, ends in an inflorescence or goes dormant.

- **Helios has a model of the crop** (`PlantArchitecture.loadPlantModelFromLibrary`, e.g. wheat, soybean): use it as
  it is. Read its source for every parameter that varies a card trait (organ sizes, e.g. a per-shoot scale for an
  ear or fruit mesh; leaf size and shape; counts the model allows) and set each from the targets. Traits the model
  cannot vary are `fixed` in LINK, with the reason from the source.
- **Helios has no model of the crop**: define the crop's shoots with Helios's own shoot model, following the card's
  architecture rows: `getCurrentShootParameters` of a model with a similar habit, change it, `defineShootType`,
  then `addPlantInstance`, `addBaseStemShoot` (and `addChildShoot`), `advanceTime`. For example, a stem that ends in
  a hanging inflorescence: `max_terminal_floral_buds` 1, the peduncle's `length`, `pitch` and negative `curvature`
  (it bends over and hangs beside the stem). Write Python geometry only for an organ shape Helios lacks (a fruit
  prototype), and tag each part: primitive data `part` = the card's organ id, `instance` = an int per instance.

```python
LINK = {                                   # a plain literal: read by the tools without running your code
    "card": "runs/{run_id}/cards/crops/<family>/<genus_species>.yaml",
    "foundation": "helios:<model>" or "helios-shoots: <what you defined>",
    "helios": {"core": "v1.3.100", "pyhelios": "0.1.44"},
    "build_age_days": <days>,
    "organs": {"stem": "<card organ>", "peduncle": "<card organ>"},   # Helios's organ names -> the card's, if they differ
    "traits": {"<trait>": {"status": "parameter | build | fixed | scene | none",
                           "parameter": "what sets it", "measure": "how it is measured, as the card's source does"}},
}
GROUPS = [...]            # card group ids the plants alternate through (one label if none)
SAMPLED = {"<trait>": None | "group" | "<context phrase>"}   # traits sampled from the card; picks the card row
HEIGHT_KNOB = {"parameter": "<name>", "trials": (k0, k1), "range": (lo, hi)}   # solved so height hits its target
RENDER_HEIGHT = <m>       # the whole plant must be in the frame; CLOSE_UP_DISTANCE = <m> for the close-up
def settings(t, variant=None) -> dict          # targets {trait: value} -> settings (JSON-serialisable)
def height_target(t, variant=None) -> float
def prepare(s, age, seed, variant=None) -> dict
def build(s, knob, age, seed, variant=None)    # -> (ctx, plant_architecture, plant_id); deterministic per seed
def height(ctx, pa, pid) -> float              # by the card's convention
def measure(ctx, pa, pid, s, variant=None)     # -> ({card trait: value}, {"close_up": [x, y, z] of the main organ})
```
Model choices that are not card values are named constants at the top, each with a comment. Organ colours: set
them on anything you add (the default is plain green).

**Work in this order.**
1. `plant_try` (1-3 plants) → `job_status` → `library_view` on the trial folder → `library_check` on it (it tests
   every architecture row on the plants) → fix → repeat. Look at every view: the plant must look like the crop and
   follow every row (each organ on its parent, in its position, pointing its direction; what hangs, hangs beside
   the stem).
2. `library_build` into `library/<family>/<genus_species>/v1` (50 plants) → `job_status`.
3. `library_check` (no errors), `library_rebuild` (50 of 50 the same), `library_view` of the final library: look
   at it before you call it final. A library folder is never rebuilt: a change is a new version (`v1b`, `v2`); the
   latest version is the one judged.
4. `library_report` into `reports/<genus_species>`.

## Step 3: notes
`notes/<genus_species>.md`: what you found, what the knowledge base lacked, how each architecture row is built, what
the model could not do, which version is final, and what you would do next.

Read what is already in the run before searching again. One build job runs at a time (`job_status` waits for it).
Stop when the session's step is done.
