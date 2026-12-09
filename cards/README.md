# Crop cards

One sourced YAML record per crop. Together the cards are the organised knowledge base that the botanist agent
writes and the Helios agent reads to build the crop library. Plan and notes: Obsidian vault,
`agentic_systems_notes/Botanist_cards/`.

```
cards/
  vocab/            shared by every crop; every entry sourced, with added_by and added date
    stages.yaml     BBCH principal stages 0-9 (seeded, fixed)
    organs.yaml     organ ids, part_of, Plant Ontology ids (seeded with `plant` only)
    traits.yaml     trait dictionary: organ, category, units, how it is measured (starts empty)
    forms.yaml      growth forms (which plant foundation a crop needs) (starts empty)
  crops/<family>/<genus_species>.yaml   one card per crop (botanist)
  sim/<genus_species>.yaml              simulation links (Helios agent, later)
```

Check: `uv run python -m agml_agent.cards validate` (all cards) or `... validate cards/crops/poaceae/triticum_aestivum.yaml`.

## A card
Every number is a range with at least one source. A source is a url (KB page or paper) or `doi:...`, the sentence
it was taken from, and the date it was read. Ranges describe the crop as the literature reports it, not one
cultivar; use `group` for types below species and `context` for conditions.

```yaml
identity:
  accepted_name: Triticum aestivum      # from names lookup (EPPO / GBIF)
  common_names: [bread wheat]
  synonyms: []
  family: Poaceae
  eppo_code: TRZAX
  gbif_id: null
  form: tillering_grass                 # vocab/forms.yaml
  groups:                               # types below species, used by traits[].group
    semi_dwarf: carries Rht dwarfing alleles
organs:                                 # organ: parent (vocab/organs.yaml ids; parent = plant or another organ here)
  stem: plant
  leaf: stem
development:
  scale: Zadoks                         # the crop's own scale, mapped onto BBCH
  stages:
    - {bbch: 5, local: Z50-59, days_after_sowing: {min: 55, max: 70}, sources: [...]}
traits:
  - trait: plant_height                 # vocab/traits.yaml
    min: 0.6
    typical: 0.85
    max: 1.1
    unit: m                             # one of the trait's units
    stage: 8                            # optional BBCH stage
    group: semi_dwarf                   # optional
    context: irrigated, Mexico          # optional free text
    sources:
      - ref: https://...
        quote: "the sentence the values come from"
        accessed: 2026-12-07
relations:                              # optional: how traits go together, each sourced
  - kind: ratio                         # trait = of[0] / of[1]; the trait's own row above bounds it, so
    trait: internode_length             # independently sampled traits cannot make an impossible plant
    of: [plant_height, stem_node_number]
    sources: [...]
  - kind: correlation                   # Pearson r from one study; pairs not listed are independent.
    traits: [plant_height, stem_node_number]   # take all pairs among a set of traits from one table,
    r: 0.69                             # so the matrix stays consistent
    context: 30 accessions, Shanghai
    sources: [...]
conditions:
  - id: nitrogen_deficiency
    kind: nutrient                      # nutrient | water | temperature | disease | pest | mechanical | weed
    visible: pale lower leaves, yellowing from the tip
    effects:
      - {trait: leaf_chlorophyll, change: decrease}
    sources: [...]
notes: free text
```

The validator checks structure and references only. Whether a quote supports the numbers is checked by reading.
