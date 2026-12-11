# Crop card format (for a run)

A crop card is one sourced YAML record per crop at `cards/crops/<family>/<genus_species>.yaml` (lower case,
underscores). It uses ids from the shared vocabulary in `memory/vocab/` (organs, traits, forms, stages), which is
fixed: read it, do not write it. An organ, trait or form the card needs that the vocabulary lacks goes in the card's
own `new_terms` section, in the vocabulary's entry format (definition, ontology id where the KB has one, sources,
`added_by`, `added`; a trait also its organ, category, units and `measure`). A person reviews new terms and adds
accepted ones to the shared vocabulary. Check a card with the `validate_card` tool (it also checks every quote against the knowledge base).

## A card
Every number is a range with at least one source. A source is a url (KB page or paper) or `doi:...`, the sentence
it was taken from, and the date it was read. Ranges describe the crop as the literature reports it, not one
cultivar; use `group` for types below species and `context` for conditions.

```yaml
new_terms:                              # optional: only what memory/vocab lacks; same entry format as the vocab files
  traits:
    <new trait id>: {organ: <organ id>, category: size, units: [m], measure: <how, on the plant>, definition: ...,
                     sources: [...], added_by: <you>, added: <date>}
identity:
  accepted_name: Genus species          # from kb_name (EPPO / GBIF)
  common_names: [common name]
  synonyms: []
  family: Familyaceae
  eppo_code: XXXXX
  gbif_id: null
  form: <form id>                       # memory/vocab/forms.yaml
  groups:                               # types below species, used by traits[].group
    <group_id>: what sets it apart
organs:                                 # organ: parent (vocab/organs.yaml ids; parent = plant or another organ here)
  <organ>: plant
  <organ>: <organ>
architecture:                           # where each organ sits and which way it points (see "Architecture" below)
  - organ: <organ id>                   # an organ of this card
    attached_to: <organ id or plant>    # what it is attached to
    position: top                       # where on `attached_to`: base | along | top | tip | axil
    direction: pendulous                # its axis, base to tip: erect | ascending | horizontal | descending | pendulous
    arrangement: tiers                  # several of it: single | spiral | alternate | opposite | whorled | distichous | tiers
    group: <group_id>                   # optional, as in traits
    context: <which plants, at what stage>
    sources: [...]
development:
  scale: <the crop's own scale>                         # the crop's own scale, mapped onto BBCH
  stages:
    - {bbch: <0-9>, local: <stage>, days_after_sowing: {min: <n>, max: <n>}, sources: [...]}
traits:
  - trait: <trait id>                   # memory/vocab/traits.yaml
    min: <n>
    typical: <n>
    max: <n>
    unit: m                             # one of the trait's units
    stage: 8                            # optional BBCH stage
    group: <group_id>                   # optional
    context: <where, how, which plants> # optional free text
    sources:
      - ref: https://...
        quote: "the sentence the values come from"
        accessed: <date>
relations:                              # optional: how traits go together, each sourced
  - kind: ratio                         # trait = of[0] / of[1]; the trait's own row above bounds it, so
    trait: <trait a>                     # independently sampled traits cannot make an impossible plant
    of: [<trait b>, <trait c>]
    sources: [...]
  - kind: correlation                   # Pearson r from one study; pairs not listed are independent.
    traits: [<trait b>, <trait c>]           # take all pairs among a set of traits from one table,
    r: <r>                              # so the matrix stays consistent
    context: <population, place>
    sources: [...]
conditions:
  - id: <condition id>
    kind: nutrient                      # nutrient | water | temperature | disease | pest | mechanical | weed
    visible: <what it looks like>
    effects:
      - {trait: <trait>, change: increase | decrease, by: <how much, sourced>}
    sources: [...]
notes: free text
```

## Which plants a card describes
A card describes the cultivated crop. Wild plants, subspecies and other species are not the crop: a value or a
description from them goes only in a `group` that names them (e.g. `wild_truncata`), never in the crop's own rows.
A hybrid cultivar of two species belongs to the hybrid's own card. A maximum ("may grow up to 2.7 m") is only a
row's `max`: never use it as `min` or `typical`. If no source gives the low end, leave the trait out rather than
make one up, and say in `notes` what the knowledge base lacks.

## Architecture
How the plant is put together: which organ sits where on which, which way it points, how several are arranged.
Needed for every crop Helios has no model of (the library builds it from these rows); useful for every crop. Each
row is sourced like a trait: a sentence that says it ("the inflorescence ... emerges at the top", "a large hanging
cluster"). Directions are the organ's axis from its base to its tip:

| direction | angle of the axis |
|---|---|
| erect | within 30° of straight up |
| ascending | pointing up, 20-60° above horizontal |
| horizontal | within 20° of horizontal |
| descending | pointing down, 20-60° below horizontal |
| pendulous | hanging, more than 60° below horizontal |

Positions on `attached_to`: `base`, `along` (spread along it), `top` (its upper end, for a stem), `tip` (its far end,
for an organ that is not upright), `axil` (where a leaf meets the stem). Write one row per fact the sources give;
leave out what they do not say.

The validator checks structure and references only. Whether a quote supports the numbers is checked by reading.
