# Crop card format (for a run)

A crop card is one sourced YAML record per crop at `cards/crops/<family>/<genus_species>.yaml` (lower case,
underscores). It uses only ids from the run's vocabularies in `memory/vocab/` (organs, traits, forms, stages); a new
organ, trait or form is added there first, sourced, with `added_by` and `added`. Each vocabulary file's header gives
its rules. Check a card with the `validate_card` tool (it also checks every quote against the knowledge base).

## A card
Every number is a range with at least one source. A source is a url (KB page or paper) or `doi:...`, the sentence
it was taken from, and the date it was read. Ranges describe the crop as the literature reports it, not one
cultivar; use `group` for types below species and `context` for conditions.

```yaml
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

The validator checks structure and references only. Whether a quote supports the numbers is checked by reading.
