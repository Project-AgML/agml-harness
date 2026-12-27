# Task: a crop card and a crop library for {crops}

The loop has three agents, each with one job: the **reader agent** reads the knowledge base and writes the crop's
card (the real range of every trait, with its source); the **builder agent** writes the build file and grows the
library in batches (grow, measure, compare: a plant is kept only if every measured trait is inside its real range);
the **reviewer agent**, a vision model that is not you, inspects the kept plants at every scale. What the reviewer
finds goes back to the builder to fix. The prompt says which agent you are in this session.

**Your own log.** Each agent keeps its own log, `logs/<you>.md`, across all its sessions; no other agent reads it,
and you cannot read theirs. A session starts with the end of your log; `log_read` shows more. Add to it with
`log_add` as you go, not only at the end (a session can stop at its turn limit): what you changed and why, what a
trial or batch showed, what the reviewer said and what you will do about it, what is still open. It is all you will
remember next session.

You work inside run `{run_id}` through the agml-agent MCP tools only. Paths are relative to the run folder
(`run_info`). Your tool calls are recorded.

## What is fixed, what you write
Each layer is built only from the layers before it, which are frozen while you work:

| layer | who changes it | in this run |
|---|---|---|
| knowledge base (`kb_search`, `kb_read`, `kb_name`, `papers_coverage`) | rebuilt between runs | read only |
| vocabulary `memory/vocab/` (339 organs from the Plant Ontology, 210 traits from the Trait Ontology, 12 forms, BBCH stages: one name each, how to measure it) | a person, between runs | `vocab_search` (too large to read whole); a missing term goes in the card's `new_terms` |
| Helios source (`helios_source_search`, `helios_source_read`; pinned v1.3.100) | nobody | read only |
| **plant types** `memory/cards/<genus_species>/plant_types.yaml` | you (types session) | write, `plant_types_check`; the card uses exactly these types |
| **card** `cards/crops/<family>/<genus_species>.yaml` | you (step 1) | write, `validate_card` |
| **Helios map** `memory/sim/<genus_species>/helios_map.yaml` | you (study session) | write, `helios_map_check`; given to you in full in later sessions |
| **build file** `memory/sim/<genus_species>/foundation.py` | you (step 2) | write, try, build |
| rounds `memory/sim/<genus_species>/rounds/` | the launcher, after each check and review | each round's build file and result (`rounds.yaml`); read only |
| library `library/<family>/<genus_species>/` (batches, kept plants, coverage, manifest) | `library_batch` only | batches append-only |
| independent check | the launcher, after your session | kept plants inside their ranges, rebuilds 3 of them, the card's rows on every plant |
| reviewer agent | the launcher, after the check (whether or not it passed); the builder any time with `plant_review` | views of each plant (side, above, in a row, close-up, its main shoot alone), hidden test plants, blind: what plant is it?, what is missing; the whole plant at a glance first, at most three faults, better or worse than its previous review; it remembers the faults it named and says when they are fixed |
| questions about the card `handoff/card_questions.jsonl` | the builder asks (`card_question`), the reader answers (`card_answer`) | read with `card_questions` |

Sessions per crop; the prompt says which: types (the reader chooses the plant types; no card yet), read (step 1, the card), study (the builder reads Helios and writes the
Helios map; nothing is built), grow (steps 2 and 3, library and notes), fix sessions when the check or the reviewer
finds faults, and, before a fix session, a reader session that answers the builder's questions about the card
(`card_question`, `card_answer`).

## The types session: the plant types
Before the card, decide which forms the crop is grown in, and write them to
`memory/cards/<genus_species>/plant_types.yaml`:

```yaml
crop: <Genus species>
types:                       # each a form the crop is grown in that changes the plant's structure
  <type_id>:                 # snake_case, e.g. semi_dwarf
    description: what sets it apart in the plant's structure
    sources: [{ref: <KB url or doi>, quote: <exact text at that source>, accessed: <date>}]
organ_forms:                 # optional: the forms one organ takes, the rest of the plant the same
  <organ>:                   # vocab organ id, e.g. inflorescence, leaf
    <aspect>:                # what the forms vary, e.g. awns, wax, angle; a plant takes one form of each aspect
      <form_id>:             # e.g. awned, awnless; at least two per aspect, ids unique
        description: what this form of the organ looks like
        types: [<type_id>, ...]    # the plant types it occurs in, from the sources; leave out for all
        sources: [...]
considered:                  # every other split you found in the sources, and why it is not a type
  <name>: {why: <reason>, sources: [...]}
characteristics:             # with organ_forms: every source an organ form cites, and everything it grades
  <ref>:                     # the ref as cited in organ_forms
    - {name: <the characteristic in the source's own words>, form: <organ>.<aspect>}   # or considered: <name>
```

Search for height classes, growth habit, branching, how the stem or shoot ends, and leaf, flower, ear or fruit forms.
**A form of one organ is not a plant type** (awned or awnless ear, erect or drooping leaves, waxy or green leaves):
put it in `organ_forms`, with a quote for each form and the plant types it occurs in where a source says so. The
library then grows every form within each type. **Forms that vary different things go under different aspects of
the organ**: an ear that is awned or awnless, and also glaucous or glossy, has two aspects (`awns`, `wax`), so a
plant can have an ear that is both awned and glaucous, as real ones do. Put only forms that exclude each other in
one aspect.
**Graded classes are forms too**: where sources score how an organ looks in named classes (a fruit shape scored as
round, oblong or pear-shaped; a leaf margin from entire to deeply lobed; hairiness from absent to dense), put the
classes the crop itself shows under one aspect, each with a quote, even when a measurement underneath is
continuous: the library grows each class, and ranges stay the card's work. Leave out classes the sources give only
for other taxa.
**Each form needs a quote that shows it in this crop**, not only the scale or list that names the classes ("1 =
tapering; 3 = parallel side; ..." names five shapes but shows none in a plant): cultivars, accessions or plants of
the crop that have the form. A source about related subspecies or wild relatives does not show a form in the crop;
a panel that mixes them shows it only where the source says which have it. A form whose only quote is shared by
every form of its aspect fails `plant_types_check`. Write each description from the sources, and keep your own
words to what the quotes say.
**Go through each source you cite for a form, all of it.** A descriptor list, scoring scale or trait table usually
grades more of the crop's organs than the one you came for. Under `characteristics`, list every characteristic each
cited source grades for the crop's organs (in its own words, so `plant_types_check` finds them in its text), each
going to an aspect of `organ_forms` or to a `considered` entry saying why it is not a form of the library (for
example not seen at the library's stage). Open the source with kb_read to see all of it, not only the sections a
search returned.
**Decide a type by whether the form exists, not by whether the knowledge base gives it its own ranges.** Ranges are
the card's work: where no source separates the types, the card gives one shared row and says why in
`same_for_types`. One type is a claim that the crop has no structural forms: then `considered` must say which splits
you looked for and why none is one. `plant_types_check` checks the file (every quote is looked up in the knowledge
base); the card session is given it in full.

## Step 1: the card
Find the accepted name with `kb_name`. Find each organ, trait and form id with `vocab_search` ("fruit length",
"corm"); a trait whose `measure_from` is `template` was added from its ontology definition: say in the row's
`context` how the source measured it. Search the knowledge base for the crop's organs, how they are put together,
its development and measurable traits (sizes, counts, angles, and how each was measured); `kb_read` with `contains`
finds the rows of a table; `papers_coverage` finds papers that give a trait next to a number. Every value needs a
source whose quote is in the knowledge base (url or `doi:`, the sentence, the date read). Run `validate_card`
until it has no errors.

**Build sizes first.** A plant is built from a few sizes and counts that set its shape; for each growth form
`validate_card` names them (a giant herb: plant height, pseudostem diameter, adult leaf number, leaf blade length
and width, petiole length, bunch length, hands, fingers per hand, finger length). Find these before anything else.

**Plant types.** A crop is grown as a few structurally different plants, as a vine is trained in different systems:
determinate and indeterminate soybean, tall and semi-dwarf wheat, dwarf and tall banana cultivars. Each type is
built and grown as its own part of the library, with its own ranges where the sources give them. The types are
chosen before the card, in the types session (above), and the card uses exactly those (`identity.plant_types`: the
same ids, what sets each apart in the plant's structure, and a source); rows that hold for one type only say so with
`plant_type`. Sowing season, region or a single cultivar is `context`, not a type.

**Many traits.** A plant is kept only if every measured trait with a range on the card is inside it, and the library
is judged by how much of each real range its kept plants cover; so give every trait you can source a range (sizes,
counts, angles, ratios; 20 or more is good), not only the build sizes.
Each needs a range from the crop as grown, from two sources (one stressed or one-cultivar trial can be far off:
a banana built from a stressed trial's 3-4 leaves has a third of its crown). If the knowledge base truly has only
one source, say why in `single_source`; if it has none, say why in `build_gaps`; the builder then uses a named
constant, and the plant may look wrong.
**Plant types differ: so do their parts.** A range belongs to the plants it was measured on. When the plant types
differ in height, give each length (peduncle, internode, leaf, ear) a row per plant type from sources about that
type, or say in `same_for_types` why one range holds for all. A range of regional or cultivar means from tall
accessions, put on a short type, makes a plant no real one is. Check that the parts fit the whole: the lengths
along one stem must fit inside that type's height.

```yaml
new_terms: {traits: {<id>: {organ: <organ>, category: size, units: [m], measure: <how, on the plant>, definition: ...,
                            sources: [...], added_by: <you>, added: <date>}}}   # only what memory/vocab lacks
identity: {accepted_name: Genus species, common_names: [...], synonyms: [], family: Familyaceae, eppo_code: XXXXX,
           gbif_id: null, form: <forms id>,
           plant_types: {<type_id>: {description: what sets it apart in the plant's structure, sources: [...]}},
           organ_forms: {<organ>: {<aspect>: {<form_id>: {description: , types: [...], sources: [...]}}}}}   # as in plant_types.yaml
organs: {<organ>: plant, <organ>: <parent organ>}                 # vocab organ ids
architecture:                                                     # how the plant is put together (below)
  - {organ: <organ>, attached_to: <organ or plant>, position: top, direction: pendulous, posture: nodding,
     arrangement: tiers, ends_in: <organ or dormant>, shape: <one sentence>, plant_type: <type_id>, context: ...,
     sources: [...]}
  - {organ: <vocab organ the crop lacks>, absent: true, sources: [...]}
development: {scale: <the crop's scale>, stages: [{bbch: <0-9>, local: <stage>, days_after_sowing: {min: , max: }, sources: [...]}]}
traits:
  - {trait: <vocab trait>, min: , typical: , max: , unit: m, stage: <bbch>, plant_type: <type_id>, context: <which plants, where>,
     sources: [{ref: https://..., quote: "the sentence", accessed: <date>}]}
     # min and max each a number the quotes give (any length unit, or a quoted mean ± 1-3 SD); a row computed from
     # quoted values adds derived: "<how>" (area = length x width x 0.75; weeks x 7; girth / pi)
relations:                                                        # optional, sourced
  - {kind: ratio, trait: <a>, of: [<b>, <c>], sources: [...]}     # a = b / c, bounded by a's own row
  - {kind: correlation, traits: [<b>, <c>], r: , context: , sources: [...]}   # all pairs from one table
                    # batches draw plants with these correlations, and library_check tests that the kept plants
                    # keep them (same sign, at least half the strength); with none, every trait is drawn alone
build_gaps: {<trait>: why the knowledge base has no value for it}   # only build sizes truly missing
single_source: {<trait>: why the knowledge base has no second source}   # only build sizes with one source
same_for_types: {<trait>: why one range holds for every plant type}    # lengths with no row per plant type
wide_ranges: {<trait>: why the max holds for the plants the row describes}   # only a max far above the other sources
form_sizes: {<form_id>: why no row gives this form a size}   # a colour; or what you searched and did not find
```
A trait or architecture row that holds for one organ form only names it, `organ_form: <form_id>` (e.g. awn length
only on awned ears); a plant then takes its own form's rows, and rows of its other forms never apply to it.
**Size every organ form.** A form the builder must make needs the numbers that make it, not words alone: for each
form search the knowledge base for what sets it apart (a part's length or width, where the organ is widest, how dense
its parts are, how long its awns or hairs) and add those rows with `organ_form`. A form with none (a colour, or a
size no source gives) goes in `form_sizes` with why, and what you searched; the card check fails on a form that
has neither.
```yaml
conditions: [{id: , kind: nutrient | water | temperature | disease | pest | mechanical | weed, visible: ,
              effects: [{trait: , change: increase | decrease, by: }], sources: [...]}]
notes: what the knowledge base lacks
```

**Which plants.** A card describes the cultivated crop. Values from wild plants, subspecies or other species never go
in the crop's rows (leave them out and say so in `notes`); a hybrid has its own card. A maximum ("up to 2.7 m") is
only a `max`, never `min` or `typical`; with no source for the low end, leave the trait out and say so in `notes`.
An extreme from another context ("winter crops may have up to 35 tillers", a record plant, a pot trial) is not the
max of the plants a row describes: plants are drawn from the whole range, so one such max makes many plants no field
plant is. Take min and max from measured populations and put the extreme in the row's `context`. The card check
fails a max that one source gives and that is more than twice every value of the row's other sources, unless
`wide_ranges` says why it holds for those plants.
**Min and max are numbers the sources give.** The card check looks for each in the row's quotes (in m, cm, mm,
inches or feet, the ends of a quoted range, numbers in words, or a quoted mean ± 1, 1.96, 2 or 3 SD). A band you set
around one value ("about 150 cm", so 1.4-1.6 m) is not a range: plants are drawn evenly over it, so it decides the
library with nobody's measurement. With one value only, look for a measured range; if there is none, the trait is a
build gap (or one row of `single_source` with a measured range). A row computed from quoted values says how in
`derived`.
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
- `absent: true`: an organ of the vocabulary the crop (or a `plant_type`) does not have, e.g. no awns.
- `shape`: one sentence (3-40 words) on what the organ looks like, from the row's sources, for every organ that
  makes the crop recognisable (its fruit, ear or head, its leaves): outline, curvature, how its parts sit, e.g.
  "fingers curved, turning upward, in two rows per hand". The rows above say where an organ is and which way it
  points; only `shape` says what it is. The reviewer compares the close-ups with it.

## The study session: the Helios map
Before building, learn what Helios can do for this crop, once, and write it down where your later sessions will see
it: `memory/sim/<genus_species>/helios_map.yaml`. Read the card first, then the Helios source of the plant model you
will start from (`helios_source_search`, `helios_source_read`). Every claim about Helios cites the line it comes
from, as `<path>:<line>` (or `<path>:<first>-<last>`) in the Helios source; `helios_map_check` opens each line.

```yaml
crop: <Genus species>
card: cards/crops/<family>/<genus_species>.yaml
helios_model: wheat          # the model in Helios's plant library you start from, or none
summary: >-
  what Helios's model grows and how, in a few sentences
organs:                      # every organ on the card
  leaf: {helios: drawn, how: "one blade per phytomer, ...", source: "<path>:<line>"}
  <organ>: {helios: not_drawn, how: "what Helios does in its place, and why it is not built"}
parameters:                  # the Helios parameters a build can set for this crop
  - {name: internode_length_max, shoot: mainstem, default: 0.15, sets: "length of each internode", source: "<path>:<line>"}
build_parameters:            # every build parameter the model accepts (helios_build_parameters)
  tiller_count: {sets: "tillers per plant", source: "<path>:<line>"}
organ_forms:                 # every organ form on the card: what will show it
  <organ>.<aspect>.<form_id>: {by: helios_parameter | build_parameter | colour | own_geometry | own_organ | not_built,
                      parameter: <name, for the two parameter kinds>, how: "..."}
traits:                      # every trait on the card
  plant_height: {status: parameter, parameter: internode_length_max, how: "...", source: "<path>:<line>"}
  flag_leaf_angle: {status: fixed, value: "33 deg", source: "<path>:<line>"}
  grain_number: {status: not_in_helios, how: "how your build will make it"}
```

**Build parameters** are values given per plant when it is built (`buildPlantInstanceFromLibrary(model, ...,
build_parameters={...})`): structure ones (tillers, trunk height) and organ ones (a grape cluster's berry size and
count, a panicle's length and compactness). They are how Helios itself varies one organ between plants, so an organ
form that a build parameter can show is built with it before anything else; list every one the model accepts, with
what it sets. A parameter's name must appear within a few lines of the source it cites. When Helios has no model of the crop,
`helios_model: none`, every organ `not_drawn` and every trait `not_in_helios`. The map is a record of what you know,
not a plan you must follow: when a build shows it wrong, correct the map and say so in your log.

## Step 2: the library
Write `memory/sim/<genus_species>/foundation.py`, the build file. It builds one plant of a plant type from trait
targets and measures it. `library_batch` grows a batch of plants of one type: it draws each plant's targets from the
card (the first batch widely, past both ends of each range; later batches aimed at the parts of each range no kept
plant reaches yet), builds each with your file, solves its height, measures it, compares it (kept only if every
measured trait is inside its real range and no architecture row is broken), renders the kept plants and records
which organ sits where. The plants must look like the crop: that, more than numbers in range, decides the library.
The reviewer sees them from the side, from above, in a row, close up and as the main shoot alone, and is first asked,
without the crop's name, what plant they are. When Helios has a model of the crop, the reviewer also sees Helios's own
plant of it (the model unchanged, its count parameters such as tillers at their maximum) as the standard: a plant
passes when it looks at least as much like the crop as that one. Helios is the standard; your changes should match it
or improve on it, never look less like the crop than Helios alone. `library_view` with `standard: true` puts that
plant beside yours, from the side and from above: look at it after each change to the plant's shape (how the shoots
stand and spread, where the leaves are), and before calling a library final.

How each trait is reached is yours to decide: a Helios parameter, your own geometry for an organ, or neither
(`fixed` in LINK with the reason, when nothing you can build varies it). Say in LINK which it is, truthfully: a trait
set by your own geometry is `build`, not `parameter`. A `fixed` trait does not reject plants (its values are
reported, not judged): keeping Helios's own organ, which looks like the crop, is better than replacing it with
geometry of your own that hits a number but looks wrong. Replace a Helios organ only when the reviewer finds the
Helios one wrong.

**When the card seems wrong.** If a row cannot be met by any plant that looks like the crop (two lengths that do not
fit in the plant's height, a range that seems to come from another kind of plant), ask the reader: `card_question`
with the row and what conflicts. Do not bend the plant out of shape to fit it; the reader answers before your next
session and may change the card.

- **Helios has a model of the crop** (`PlantArchitecture.loadPlantModelFromLibrary`, e.g. wheat, soybean): start
  from it. This is enforced: when your checked Helios map names a model, every plant built (`plant_try`,
  `library_batch`) must load it, and Helios's own plant must be at least 75% of the plant's surface; otherwise the
  build stops with the reason. Python geometry is for one small part Helios cannot vary (an ear, a pod), never the
  whole plant and never a layer over every stem or leaf. Read its source for every parameter that varies a card trait (organ sizes, e.g. a per-shoot scale for an
  ear or fruit mesh; leaf size and shape; counts) and set each from the targets. Where the model cannot reach a
  card value, go further, in this order:
  1. **Helios's own shoot system** (always allowed): change any shoot or phytomer parameter, add shoot types and
     child shoots. More side shoots than the model allows (e.g. the wheat model caps `tiller_count` at 4) is
     already written: `sim/library/helios_shoots.py` (import it in the build file: `from helios_shoots import
     set_param, quiet_buds, add_side_shoots`). Load the model, `quiet_buds` each shoot type so no bud breaks on its
     own, `defineShootType`, `addPlantInstance` + `addBaseStemShoot`, then `add_side_shoots(pa, pid, main, n=...,
     shoot_type=...)` places exactly n child shoots (on the lowest nodes, then on those shoots), and
     `advanceTime`. Read its docstring; n, the shoot type and the angles come from your targets.
  2. **One organ in Python geometry** (only when the Helios organ cannot vary a card trait, e.g. the ear mesh has
     no spikelet count or awn length): build that organ's parts yourself, tag them (primitive data `part` = the
     card's organ id, `instance` = an int per instance), keep everything else Helios's, and say in LINK which card
     traits the Helios organ could not vary.
  A trait still out of reach after that is `fixed` in LINK, with the reason from the source.
- **Helios has no model of the crop**: choose what builds the crop's form best, and say why in the notes.
  - **Helios's shoot model**, when the crop is built like one of Helios's (stems of phytomers with leaves on
    petioles): `getCurrentShootParameters` of a model with a similar habit, change it, `defineShootType`, then
    `addPlantInstance`, `addBaseStemShoot` (and `addChildShoot`), `advanceTime`; Python geometry for organ shapes
    Helios lacks.
  - **The whole plant in Python geometry** in a Helios `Context`, when the crop's form is not Helios's (a
    pseudostem of rolled leaf sheaths with a crown of huge leaves, a rosette, a palm): write each organ as a
    triangle mesh from the build sizes (numpy: vertices and faces), put it in with
    `ctx.addTrianglesFromArrays(verts, faces, colours)` (colours: one RGB row per face, 0-1) and tag it
    (`ctx.setPrimitiveDataString(uuids, "part", "<card organ>")`, `ctx.setPrimitiveDataInt(uuids, "instance", i)`).
    `build` returns `(ctx, None, None)`; `height` and `measure` read the tagged parts. LINK `foundation`:
    `"python: <what you built>"`.
  Either way: every organ of the card in its place and size, leaves the size and number the card gives, held as the
  architecture rows say. **Plant types**: `variant` is the plant type (a card `plant_types` id) the plant is built
  as; build each type's structure (e.g. a determinate stem ends in a raceme, an indeterminate one keeps growing).
  **Measure** every card trait you can on the built plant, as the card's source measured it: a plant is compared on
  every trait you measure. Tag each Python part: primitive data `part` = the card's organ id, `instance` = an int per
  instance.

**How the plants are checked.** The builder records every organ from both sources: Helios's own organs (stem,
branch, leaf, petiole, peduncle, flower, fruit, renamed by LINK `organs`) and every primitive tagged `part`; a tag
wins over a Helios organ of the same card name. Every architecture row is tested on every plant. A row that names an
organ nobody built or recorded **fails**, unless LINK `not_built` declares that organ with the reason; the verdict
lists what is not built, and the library's manifest keeps it with your reasons. A Helios plant that only
stands in for the real geometry is pointless: its organs are recorded and checked like any other.

```python
LINK = {                                   # a plain literal: read by the tools without running your code
    "card": "runs/{run_id}/cards/crops/<family>/<genus_species>.yaml",
    "foundation": "helios:<model>" or "helios-shoots: <what you defined>",
    "helios": {"core": "v1.3.100", "pyhelios": "0.1.44"},
    "build_age_days": <days>,
    "organs": {"stem": "<card organ>", "peduncle": "<card organ>"},   # Helios's organ names -> the card's, if they differ
    "axis": "<card organ>",                # the main stem, an organ of the card (default: what "stem" maps to)
    "not_built": {"<card organ>": "why the plants do not have it at all (a sentence)",
                  "<card organ>": {"drawn_as": "<card organ>", "why": "how it is drawn as part of that organ"}},
                  # only organs not built as their own part: drawn as part of another organ, or not drawn at all
    "traits": {"<trait>": {"status": "parameter | build | fixed | scene | none",
                           "parameter": "what sets it", "measure": "how it is measured, as the card's source does",
                           "reason": "for fixed: why nothing you build varies it"}},
    "forms": {"<form_id>": {"changes": "what this form changes on the plant, and how (Helios parameter, colour, "
                                       "your own geometry)"}},   # every organ form of the card
    "gaps": {"<trait>": "what the build uses for it instead (a value or a rule) and why"},
             # each build size in the card's build_gaps your plants need: the reader is asked whether a source
             # gives a value or a relation; if none, your choice stands and the reviewer judges the look
              # or {"status": "not_built", "reason": "what you tried in Helios and in your own geometry"}
}
GROUPS = [...]            # the card's plant type ids (one label if it has none)
SAMPLED = {"<trait>": None | "group" | "<context phrase>"}   # traits drawn from the card; a plant type's own row wins
HEIGHT_KNOB = {"parameter": "<name>", "trials": (k0, k1), "range": (lo, hi)}   # solved so height hits its target
RENDER_HEIGHT = <m>       # the whole plant must be in the frame; CLOSE_UP_DISTANCE = <m> for the close-up
def settings(t, variant=None, forms=None) -> dict   # targets {trait: value} of a plant of type `variant` -> settings
                                               # (JSON); forms {"<organ>.<aspect>": form_id} when the card has organ_forms: keep
                                               # what build needs to draw that form in the settings
def height_target(t, variant=None) -> float
def prepare(s, age, seed, variant=None) -> dict
def build(s, knob, age, seed, variant=None)    # -> (ctx, plant_architecture, plant_id); deterministic per seed
def height(ctx, pa, pid) -> float              # by the card's convention
def measure(ctx, pa, pid, s, variant=None)     # -> ({card trait: value}, {"close_up": [x, y, z] of the main organ})
```
**Organ forms must show on the plant.** Each form must change the plant the way its card description says. Start
from what Helios offers: a parameter, a colour, a small piece of your own geometry added to a Helios organ. **When
Helios's organ cannot show a form** (its mesh always draws a part the form lacks, or its shape cannot be changed to the
form's), build that organ yourself for the plants of that form: your own geometry in place of Helios's organ, at
Helios's organ's place, size and colour, so the rest of the plant stays Helios's. Look at Helios's organ closely first
(its mesh, its parts, how it attaches) so yours is as good; try a few plants and ask `plant_review` before growing, and
keep it only if the reviewer finds it right. Your organ is judged like Helios's: against the Helios standard, in the
blind form test, and against the form's description. Never shrink or hide a part out of sight to make a form. A form
goes in LINK `forms` as `not_built`, with the reason, only when you tried and could not make an organ the reviewer
accepts; the plain Helios organ is never a form it does not show (a form "without X" when Helios's organ draws X).
A not_built form is never
drawn on a plant, so no plant carries a form it does not show. A form that is only a label is not a form: each batch
builds one plant once per form (`form_test` in its summary), and forms that build the identical plant fail
library_check. The reviewer is shown one plant of each form, unlabelled, and must tell them apart.
Model choices that are not card values are named constants at the top, each with a comment. Organ colours: set
them on anything you add (the default is plain green).

**Work in this order.** Try a first plant early (within about 30 tool calls of starting step 2): a rough plant you
look at teaches more than more source reading.
1. **Try.** `plant_try` (1-3 plants) → `job_status` → `library_view` on the trial folder → `library_check` on it
   (it tests every architecture row on the plants) → fix → repeat. Look at every view: the plant must look like the
   crop as a whole (habit, proportions, leaf size and number, how the fruit or ear is held, as a photo of the crop
   would show it) and follow every row. For each row with a `shape`, `library_view` with `organ: <that organ>`.
   Then ask the reviewer: `plant_review` on the trial. It is not you: it sees what you may have stopped seeing.
   It first judges the whole plant at a glance, names at most three faults, most important first, and compares
   your plants with those of its previous review (better, same, worse): if it says worse, undo your last change
   before anything else. Grow batches only when it finds the plants possible or unusual.
2. **Grow, measure, compare.** `library_batch` into `library/<family>/<genus_species>` for each plant type (the
   first batch of a type: 60-150 plants, drawn widely) → `job_status` (it waits for the batch) shows how many were
   kept, why the others were rejected, and the coverage of each real range with its gaps.
3. **Read the rejections.** Plants drawn past the ends of a range are meant to be rejected. A trait that rejects
   plants drawn inside its range, a broken architecture row, or a trait that never reaches part of its range is a
   fault of the build file: fix it (the library restarts from the next batch, since every kept plant must be grown
   by the recorded code), then grow again.
4. **Aim.** Grow more batches of each type (they aim at the gaps by themselves) until each type has 20 or more kept
   plants and `library_coverage` shows no gap you can close; a gap the model cannot reach goes in the notes with
   the reason.
5. **Check and look.** `library_check` with `rebuild: 3` (no errors), `library_view` of the library, and
   `library_view` with `organ` for every row with a `shape`: look at them before you stop. In the notes, for each
   such organ, write the card's `shape` sentence, then what the close-up shows, part by part (outline, curvature,
   how the parts sit), then match or mismatch. A mismatch is a fault of the build file: fix it and grow again, or
   say the model cannot build it and why.
6. `library_report` into `reports/<genus_species>`.

**Fix sessions.** The reviewer grades each plant's views possible, unusual, doubtful or wrong and says why; a fault
it names (a part missing, too large, held wrongly) is a fault of the build file, like a rejection. The prompt gives
its review and the faults it still has open.
To see which organ a named part is (a bare stalk: the peduncle or the stem? a stub: which leaf?), `library_view`
with `organs: true` on the plants it graded doubtful or wrong (the review lists them by number) draws each organ in its own colour.
Put them in your log, change how the plant is built, try a few plants
and ask `plant_review` whether each fault is fixed, and only then grow again. A fault stays open until the reviewer
finds it fixed. Fix the cause, not the words: a fault such as "no visible nodes" or "no crown" is rarely fixed by
adding a ring or a cone; ask what a real plant looks like there, and whether your geometry hides or replaces
something Helios already draws. A size the card does not give (a stem's thickness, say) is not a free choice: keep
Helios's, or find the real value in the knowledge base. One change at a time, then look and ask.

**The best round is kept.** After each check and review the launcher records the round's build file and how many
library plants the reviewer passed (`memory/sim/<genus_species>/rounds/rounds.yaml`). If your last round was worse
than an earlier one, the earlier build file is put back (with its library) before your next session, and the prompt
says so; your later file stays in `rounds/` to take from. At the end, the crop's library is the best round's.

## Step 3: notes
`notes/<genus_species>.md`: what you found, what the knowledge base lacked, how each architecture row is built, the
shape comparison for each organ with a `shape`, the batches (kept of grown, what you fixed between them), the coverage
gaps left and why, what the model could not do, and what you would do next.

Read what is already in the run before searching again. One job runs at a time (`job_status` waits for it). The build file cannot be changed while a batch grows from it (the
batch would not be recorded): wait for the batch, or stop it with `job_stop` when you have found a fault it would
only repeat.
Stop when the session's step is done.
