# Kept for provenance: regenerated the reference vocabulary (then cards/reference/vocab, now cards/vocab) from the KB,
# starting from the seed (then cards/vocab, now cards/seed). Run from the repo root.
"""Writes cards/vocab/{organs,traits,forms}.yaml: entries chosen by hand (Claude), definitions and quotes
taken from the local KB ontology sections (PO, TO) so every quote is found at its url."""
import re, sqlite3, yaml, shutil
from pathlib import Path
R = Path("cards/vocab"); KB = sqlite3.connect("file:kb/kb.sqlite?mode=ro", uri=True)
DAY = "2026-12-08"; BY = "claude (reference, by hand)"

def onto(tid):
    text, = KB.execute("SELECT text FROM docs WHERE site='ontologies' AND heading=?", (tid,)).fetchone()
    head = re.split(r" (?:Synonyms|Is a|Part of): ", text)[0]          # "<id> <name>. Definition: <def>"
    definition = head.split("Definition: ", 1)[1]
    url = "http://purl.obolibrary.org/obo/" + tid.replace(":", "_")
    return definition, {"ref": url, "quote": head, "accessed": DAY}

def wiki(title, quote):
    return {"ref": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"), "quote": quote, "accessed": DAY}

def paper(doi, quote):
    return {"ref": "doi:" + doi, "quote": quote, "accessed": DAY}

ORGANS = [  # id, PO id, part_of
    ("stem", "PO:0009047", "plant"), ("tiller", "PO:0005001", "plant"), ("internode", "PO:0020142", "stem"),
    ("leaf", "PO:0025034", "stem"), ("leaf_lamina", "PO:0020039", "leaf"), ("leaf_sheath", "PO:0020104", "leaf"),
    ("flag_leaf", "PO:0020103", "stem"), ("peduncle", "PO:0009053", "stem"), ("inflorescence", "PO:0009049", "stem"),
    ("spikelet", "PO:0009051", "inflorescence"), ("floret", "PO:0009082", "spikelet"), ("awn", "PO:0025349", "floret"),
    ("fruit", "PO:0009001", "floret"),
    # soybean
    ("branch", "PO:0025073", "stem"), ("node", "PO:0005004", "stem"), ("petiole", "PO:0020038", "leaf"),
    ("leaflet", "PO:0020049", "leaf"),
    # banana
    ("pseudostem", "PO:0025248", "plant"),
    ("hand", "PO:0025241", "inflorescence"),
]
organs = yaml.safe_load(Path("cards/seed/organs.yaml").read_text())["organs"]
for oid, po, parent in ORGANS:
    d, src = onto(po)
    organs[oid] = {"part_of": parent, "po": po, "definition": d, "sources": [src], "added_by": BY, "added": DAY}

T = [  # id, organ, category, units, TO id, measure, extra sources
    ("plant_height", "plant", "size", ["m"], "TO:0000207",
     "the plant's height as its sources measure it: for grasses, ground to the highest point in natural posture, "
     "excluding awns; for erect dicots such as soybean, cotyledon node to the apex of the main stem (leaves excluded). "
     "for bananas, base of the pseudostem to where the two youngest leaves meet. "
     "A card row states its convention in its context",
     [paper("10.3390/plants15111670", "Plant height was measured using a ruler from the cotyledon node to the highest point of the growing point"),
      paper("10.3389/fmicb.2023.1216018", "The measurement of plant height was the range from the base of the pseudostem to the intersection of the newest two leaves.")]),
    ("tillers_per_plant", "tiller", "count", ["count"], "TO:0000346",
     "number of shoots on one plant that carry an inflorescence (productive tillers), the main shoot included", []),
    ("flag_leaf_length", "flag_leaf", "size", ["m"], "TO:0002757",
     "flag leaf lamina base (ligule) to tip, along the midrib", []),
    ("flag_leaf_width", "flag_leaf", "size", ["m"], "TO:0002758",
     "widest point of the flag leaf lamina, perpendicular to the midrib", []),
    ("peduncle_length", "peduncle", "size", ["m"], "TO:0002691",
     "flag leaf node to the base of the inflorescence, along the peduncle", []),
    ("inflorescence_length", "inflorescence", "size", ["m"], "TO:0000271",
     "base of the lowest spikelet (or flower) to the tip of the top one, excluding awns",
     [paper("10.1186/s12870-024-05698-x", "The length of a spike was calculated from its base to the tip of the last spikelet, excluding awns.")]),
    ("spikelets_per_inflorescence", "spikelet", "count", ["count"], "TO:0000456",
     "number of spikelets on one inflorescence", []),
    ("florets_per_spikelet", "floret", "count", ["count"], "TO:0006033", "number of florets in one spikelet", []),
    ("awn_length", "awn", "size", ["m"], "TO:0000072", "base to tip of the longest awn of a spikelet (0 = awnless)", []),
    ("leaf_chlorophyll", "leaf_lamina", "optics", ["ug_cm2"], "TO:0012002",
     "chlorophyll a+b per leaf area (µg/cm²), the PROSPECT input", []),
]
T += [
    ("branches_per_plant", "branch", "count", ["count"], None, "number of branches arising from the main stem", [
        paper("10.3389/fpls.2026.1922888", "Number of branches | 2.89 | 1.86 | 0 | 10.2")]),
    ("stem_node_number", "node", "count", ["count"], "TO:0000634", "number of nodes on the main stem", []),
    ("leaf_lamina_length", "leaf_lamina", "size", ["m"], "TO:0002690", "base to tip of the leaf blade along the midrib, petiole excluded", []),
    ("leaf_lamina_width", "leaf_lamina", "size", ["m"], "TO:0002720", "widest point of the leaf blade, across the midrib", []),
    ("pseudostem_diameter", "pseudostem", "size", ["m"], "TO:0000811",
     "diameter of the pseudostem; a card row states the height it is taken at (girth / pi when a source gives girth)", []),
    ("hands_per_inflorescence", "hand", "count", ["count"], "TO:0003006",
     "number of hands (clusters of fruits at one node of the bunch axis) on one bunch",
     [paper("10.3389/fmicb.2025.1659278", "The mean number of fingers per hand was calculated by counting the number of fingers in each hand and dividing by the total number of hands.")]),
    ("fruits_per_hand", "fruit", "count", ["count"], "TO:0000894", "number of fruits (fingers) in one hand of a bunch", []),
    ("flag_leaf_length_width_ratio", "flag_leaf", "size", ["ratio"], "TO:0000542",
     "flag leaf blade length divided by its width at the widest point (a ratio relation on the card)",
     [paper("10.1186/s12870-026-08859-2", "The FLA and the FLR were calculated by the formulas FLA = (FLL × FLW) × 0.75 and FLR = FLL/FLW.")]),
    ("internode_length", "internode", "size", ["m"], "TO:0000145",
     "mean length of the main-stem internodes: plant height divided by the main-stem node number "
     "(a ratio relation on the card)",
     [paper("10.3390/ijms27125598", "Average internode length (AIL) was calculated as the average length of main stem internodes, determined by dividing plant height by number of nodes (cm).")]),
    ("pods_per_plant", "fruit", "count", ["count"], "TO:0001125", "number of pods (legume fruits) on one plant", []),
    ("seeds_per_fruit", "fruit", "count", ["count"], "TO:0000445", "number of seeds in one fruit (pod)", []),
    ("fruit_length", "fruit", "size", ["m"], "TO:0002626", "length of one fruit along its long axis, stalk excluded", []),
    ("leaflet_length", "leaflet", "size", ["m"], "TO:0001115", "base to tip of the terminal leaflet, along the midrib", []),
    ("petiole_length", "petiole", "size", ["m"], "TO:0000766",
     "stem attachment of the petiole to where its leaflets attach (petiolule excluded)", []),
    ("leaflets_per_leaf", "leaflet", "count", ["count"], None, "number of leaflets in one compound leaf", [
        {"ref": "https://www.feedipedia.org/node/753", "quote": "Leaves are trifoliate and leaflets are oval to lanceolate", "accessed": DAY}]),
    ("fruits_per_inflorescence", "fruit", "count", ["count"], "TO:0000894", "number of fruits (banana fingers) on one inflorescence (bunch)", []),
]
traits = {}
for tid, organ, cat, units, to, measure, extra in T:
    d, src = onto(to) if to else (None, None)
    traits[tid] = {"organ": organ, "category": cat, "units": units, "measure": measure, "co": to, **({"definition": d} if d else {}),
                   "sources": ([src] if src else []) + extra, "added_by": BY, "added": DAY}
traits["row_spacing"] = {"organ": "plant", "category": "field", "units": ["m"], "co": None,
    "measure": "distance between the centres of two neighbouring rows",
    "sources": [wiki("Wheat", "The seeds are then scattered on the surface, or drilled into the soil in rows.")],
    "added_by": BY, "added": DAY}
traits["plant_density"] = {"organ": "plant", "category": "field", "units": ["plants_m2"], "co": None,
    "measure": "established plants per square metre (plant counts after emergence)",
    "sources": [paper("10.1002/csc2.21115", "Plant establishment (plant counts in an area of 0.40 m2 in beds and 0.40 m2 in flats 28 days after emergence)")],
    "added_by": BY, "added": DAY}

organs["sucker"] = {"part_of": "plant", "po": None,
    "definition": "lateral shoot from the base (rhizome) of a banana plant, the next fruiting plant",
    "sources": [wiki("Musa (plant)", "Musa species reproduce by both sexual (seed) and asexual (suckers) processes")],
    "added_by": BY, "added": DAY}
forms = {"upright_herb": {
    "description": "erect annual herb with a main stem that branches above ground",
    "sources": [{"ref": "https://www.feedipedia.org/node/753", "quote": "is an erect leguminous plant, up to 1 m high. A fast growing herbaceous annual", "accessed": DAY}],
    "added_by": BY, "added": DAY},
  "giant_herb": {
    "description": "tree-sized herb whose apparent stem is a pseudostem of rolled leaf sheaths",
    "sources": [wiki("Musa (plant)", "Though they grow as high as trees, banana and plantain plants are not woody and their apparent \"stem\" is made up of the bases of the huge leaf stalks. Thus, they are technically gigantic herbaceous plants.")],
    "added_by": BY, "added": DAY},
  "tillering_grass": {
    "description": "grass whose shoots branch at the base into tillers, each with its own stem and inflorescence",
    "sources": [wiki("Tiller (botany)", "This enables them to produce multiple stems (tillers) starting from the initial single seedling.")],
    "added_by": BY, "added": DAY}}

hdr = "# Reference vocab (Claude, by hand, 2026-12-08), used only to score the botanist. Quotes are from the local KB.\n"
shutil.copy("cards/seed/stages.yaml", R / "stages.yaml")
for name, d in (("organs", organs), ("traits", traits), ("forms", forms)):
    (R / f"{name}.yaml").write_text(hdr + yaml.safe_dump({name: d}, sort_keys=False, allow_unicode=True, width=120))
print({k: len(v) for k, v in (("organs", organs), ("traits", traits), ("forms", forms))})
