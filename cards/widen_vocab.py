"""Widen the shared vocabulary (cards/vocab) from the Plant Ontology and Trait Ontology in the local KB.

    uv run python cards/widen_vocab.py [--kb kb/kb.sqlite] [--vocab cards/vocab] [--dry-run]

Terms are only added: every entry already in cards/vocab keeps its id and text, so cards written against it stay
valid. Deterministic: the same KB gives the same vocabulary. What is added (11 Dec 2026):

- organs: PO terms for structures of a seed plant that can be seen on a plant (organs, organ parts, shoot axes,
  inflorescence types, fruits, seeds; not cells, tissues, internal zones, embryo or seedling parts, moss and fern
  structures, or maize-only glume and floret positions). id = the PO name in snake case; part_of from PO's
  `part of` (or the nearest `is a` ancestor's), else plant.
- traits: TO plant morphology traits that are a size, count, angle or colour of an organ in the vocabulary (the PO
  id in the TO definition); not ratios, hairs, or traits of harvested grain (milled, hulled, dry). Category and units from the trait's name; `measure` from a template on the
  definition, marked `measure_from: template`, to be reviewed before a library measures it that way.
- forms: growth forms quoted from the KB's Wikipedia pages (FORMS below).

Each entry quotes its ontology definition (or Wikipedia sentence) as it is in the KB, so the quote check finds it.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-11"
BY = "cards/widen_vocab.py (PO and TO in the local KB)"

ORGAN_ROOTS = ["PO:0009008", "PO:0025001", "PO:0025029", "PO:0025269", "PO:0025497",   # organ, organ part, shoot axis,
               "PO:0009001", "PO:0009010"]                                             # collective structures; fruit, seed
EXCLUDE = re.compile(
    r"antheridi|archegoni|gametoph|gametang|sporangi|sporophyll|sporophyte|spore capsule|sorus|peristome|^seta$|"
    r"calyptra|perichaetal|perigonial|pseudopodium|^venter$|strobilus|ovuliferous|"           # mosses, ferns, conifers
    r"wall$|zone|stele|cambial|nucellus|egg apparatus|funicle|raphe|connective|theca|ovule|septum|hydathode|"
    r"pollen sac|areole|crena|margin|distal end|proximal end|"                                 # internal or too fine
    r"embryo|seedling|plumule|radicle|coleorhiza|scutellar|"                                    # embryo and seedling
    r"(third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|higher) order|"
    r" of (pedicellate|sessile|ear|tassel) spikelet|(pedicellate|sessile) spikelet of|"        # maize-only positions
    r"^collective|^cardinal organ part$|^plant organ|^plant axis|^phyllome|^hyperphyll$")
TRAIT_ROOT = "TO:0000017"                                                                      # plant morphology trait
TRAIT_EXCLUDE = re.compile(r"ratio|uniformity|hair|pubescence|milled|hulled|\bdry\b")   # not a measure on the living plant

# name word -> (category, units, measure template); {organ} is the organ's name, {definition} TO's definition
QUANTITIES = [
    ("angle", ("angle", ["deg"], "the angle the definition names, in degrees, measured on the {organ}'s axis "
                                 "against its parent axis (or the vertical when the definition says so): {definition}")),
    ("height", ("size", ["m"], "vertical distance from the {organ}'s base (the ground for a whole plant) to its "
                               "highest point in natural posture: {definition}")),
    ("length", ("size", ["m"], "length of the {organ} from its base to its tip along its axis (along the midline "
                               "for a blade): {definition}")),
    ("width", ("size", ["m"], "greatest width of the {organ}, perpendicular to its length axis: {definition}")),
    ("diameter", ("size", ["m"], "greatest diameter of the {organ} across its axis: {definition}")),
    ("thickness", ("size", ["m"], "thickness of the {organ}, across its surface or axis: {definition}")),
    ("area", ("size", ["m2"], "one-sided surface area of the {organ}: {definition}")),
    ("number", ("count", ["count"], "the number the definition names, counted on the plant: {definition}")),
    ("count", ("count", ["count"], "the number the definition names, counted on the plant: {definition}")),
    ("color", ("optics", ["colour"], "colour of the {organ}'s visible surface as seen in daylight: {definition}")),
    ("colour", ("optics", ["colour"], "colour of the {organ}'s visible surface as seen in daylight: {definition}")),
]

FORMS = {   # id: (description, Wikipedia title, sentence as it is in the KB)
    "vine": ("plant with trailing or climbing stems that need support or spread on the ground", "Vine",
             "A vine is any plant with a growth habit of trailing or scandent (that is, climbing) stems, lianas, or runners."),
    "woody_vine": ("long-stemmed woody climber rooted in the soil", "Liana",
                   "is a long-stemmed woody vine that is rooted in the soil at ground level and uses trees, as well as other means of vertical support, to climb up to the canopy in search of direct sunlight."),
    "shrub": ("small to medium-sized woody perennial with several persistent woody stems", "Shrub",
              "A shrub or bush is a small to medium-sized perennial woody plant."),
    "tree": ("woody perennial with one elongated stem (trunk) carrying branches and leaves", "Tree",
             "In botany, a tree is a perennial plant with an elongated stem, or trunk, usually supporting branches and leaves."),
    "palm": ("palm: an unbranched stem with a crown of large leaves, or stemless", "Arecaceae",
             "Their growth form can be climbers, shrubs, tree-like and stemless plants, all commonly known as palms."),
    "rosette_herb": ("herb whose leaves form a circular cluster near the soil", "Rosette (botany)",
                     "In botany, a rosette is a circular arrangement of leaves or of structures resembling leaves."),
    "tuberous_herb": ("herb with an enlarged underground storage stem or root (tuber)", "Tuber",
                      "Tubers are a type of enlarged structure that plants use as storage organs for nutrients, derived from stems or roots."),
    "bulbous_herb": ("herb with a short underground stem of fleshy leaf bases (bulb)", "Bulb",
                     "In botany, a bulb is a short underground stem with fleshy leaves or leaf bases that function as food storage organs during dormancy."),
    "rhizomatous_herb": ("herb spreading by an underground stem that sends out roots and shoots (rhizome)", "Rhizome",
                         "is a modified subterranean plant stem that sends out roots and shoots from its nodes."),
}


# ---- the ontologies as the KB holds them ------------------------------------------------------------------------

def load_ontologies(kb: Path) -> dict:
    """{id: {name, definition, head, isa, partof, synonyms}} from the KB's ontology sections ("<id> <name>.
    Definition: ... Synonyms: ... Is a: ... Part of: ...")."""
    con = sqlite3.connect(f"file:{kb}?mode=ro", uri=True)
    out = {}
    for h, t in con.execute("SELECT heading, text FROM docs WHERE site='ontologies' ORDER BY heading"):
        head = re.split(r" (?:Synonyms|Is a|Part of|Has part|Develops from): ", t)[0]
        m = re.match(re.escape(h) + r" (.*?)\. Definition: (.*)$", head)
        if not m:
            continue

        def rel(key):
            r = re.search(key + r": (.*?)(?= (?:Synonyms|Is a|Part of|Has part|Develops from): |$)", t)
            return re.findall(r"\b(?:PO|TO):\d{7}\b", r.group(1)) if r else []
        syn = re.search(r"Synonyms: (.*?)(?= (?:Is a|Part of|Has part|Develops from): |$)", t)
        out[h] = {"name": m.group(1), "definition": m.group(2), "head": head, "isa": rel("Is a"),
                  "partof": rel("Part of"),
                  "synonyms": [s.split(" (")[0] for s in syn.group(1).rstrip(".").split("; ") if s.endswith("(exact)")] if syn else []}
    return out


def descendants(onto: dict, root: str) -> set:
    kids: dict = {}
    for k, v in onto.items():
        for p in v["isa"]:
            kids.setdefault(p, set()).add(k)
    out, stack = set(), [root]
    while stack:
        for c in kids.get(stack.pop(), ()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def source(tid: str, head: str) -> dict:
    return {"ref": "http://purl.obolibrary.org/obo/" + tid.replace(":", "_"), "quote": head, "accessed": DAY}


# ---- organs, traits, forms --------------------------------------------------------------------------------------

def organ_terms(onto: dict) -> set:
    keep = set()
    for r in ORGAN_ROOTS:
        keep |= descendants(onto, r) | {r}
    return {t for t in keep if t in onto and t.startswith("PO:") and "obsolete" not in onto[t]["name"]
            and not EXCLUDE.search(onto[t]["name"])}


def widen_organs(onto: dict, organs: dict) -> dict:
    """The vocabulary's organs plus the selected PO terms (existing entries and ids untouched)."""
    by_po = {e.get("po"): k for k, e in organs.items() if isinstance(e, dict) and e.get("po")}
    terms = organ_terms(onto)
    ids = dict(by_po)
    for t in sorted(terms):
        if t not in ids:
            i = slug(onto[t]["name"])
            ids[t] = i if i not in organs and i not in ids.values() else f"{i}_{t.split(':')[1]}"

    def parent(t, seen=()):
        for p in onto[t]["partof"]:
            if p in ids:
                return ids[p]
        for p in onto[t]["isa"]:
            if p in onto and p not in seen:
                q = parent(p, seen + (t,))
                if q:
                    return q
        return None

    out = dict(organs)
    for t in sorted(terms):
        if ids[t] in out:
            continue
        e = {"part_of": parent(t) or "plant", "po": t, "definition": onto[t]["definition"]}
        if onto[t]["synonyms"]:
            e["synonyms"] = onto[t]["synonyms"]
        out[ids[t]] = {**e, "sources": [source(t, onto[t]["head"])], "added_by": BY, "added": DAY}
    return out


def widen_traits(onto: dict, traits: dict, organs: dict) -> dict:
    """The vocabulary's traits plus TO morphology traits of a vocabulary organ that are a size, count, angle or
    colour (existing entries and ids untouched)."""
    have = {e.get("co") for e in traits.values() if isinstance(e, dict)}
    by_po = {e.get("po"): k for k, e in organs.items() if isinstance(e, dict) and e.get("po")}
    out = dict(traits)
    for t in sorted(descendants(onto, TRAIT_ROOT)):
        if t in have or t not in onto or "obsolete" in onto[t]["name"]:
            continue
        name, d = onto[t]["name"], onto[t]["definition"]
        if TRAIT_EXCLUDE.search(name):
            continue
        q = next((v for w, v in QUANTITIES if re.search(rf"\b{w}\b", name)), None)
        po = next((p for p in re.findall(r"\bPO:\d{7}\b", d) if p in by_po), None)
        if q is None or po is None:
            continue
        organ = by_po[po]
        i = re.sub(r"_trait$", "", slug(name))
        i = i if i not in out else f"{i}_{t.split(':')[1]}"
        cat, units, measure = q
        oname = onto[po]["name"] if po in onto else organ
        out[i] = {"organ": organ, "category": cat, "units": units,
                  "measure": measure.format(organ=oname, definition=d), "measure_from": "template",
                  "co": t, "definition": d, "sources": [source(t, onto[t]["head"])], "added_by": BY, "added": DAY}
    return out


def widen_forms(forms: dict, kb: Path) -> dict:
    con = sqlite3.connect(f"file:{kb}?mode=ro", uri=True)
    out = dict(forms)
    for fid, (desc, title, quote) in FORMS.items():
        if fid in out:
            continue
        text = " ".join(r[0] for r in con.execute("SELECT text FROM docs WHERE site='wikipedia' AND title=?", (title,)))
        if quote not in text:
            raise ValueError(f"forms.{fid}: quote not in the KB's {title} page")
        out[fid] = {"description": desc, "sources": [{"ref": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                                                      "quote": quote, "accessed": DAY}],
                    "added_by": BY, "added": DAY}
    return out


HEADER = ("# Shared vocabulary (fixed in a run). Hand-picked reference entries (Claude, 2026-12-07/08) and terms added from\n"
          "# the Plant Ontology and Trait Ontology in the local KB by cards/widen_vocab.py (2026-12-11; terms are only added).\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb", type=Path, default=ROOT / "kb/kb.sqlite")
    ap.add_argument("--vocab", type=Path, default=ROOT / "cards/vocab")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    onto = load_ontologies(a.kb)
    load = lambda n: yaml.safe_load((a.vocab / f"{n}.yaml").read_text())[n]
    organs0, traits0, forms0 = load("organs"), load("traits"), load("forms")
    organs = widen_organs(onto, organs0)
    traits = widen_traits(onto, traits0, organs)
    forms = widen_forms(forms0, a.kb)
    print(f"organs {len(organs0)} -> {len(organs)}, traits {len(traits0)} -> {len(traits)}, forms {len(forms0)} -> {len(forms)}")
    if a.dry_run:
        return
    for n, d in (("organs", organs), ("traits", traits), ("forms", forms)):
        (a.vocab / f"{n}.yaml").write_text(HEADER + yaml.safe_dump({n: d}, sort_keys=False, allow_unicode=True, width=120))


if __name__ == "__main__":
    main()
