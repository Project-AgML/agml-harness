"""Crop cards: one sourced YAML record per crop, checked against shared vocabularies (cards/README.md).

    python -m agml_agent.cards validate [CARD_OR_DIR ...] [--vocab cards/vocab] [--kb kb/kb.sqlite]

validate_card() returns a list of problems (empty = valid). It checks structure and references only: that ids exist
in the vocabularies, ranges are ordered, units are allowed and every value has a source. Whether a source says what
the card claims is read by a person; --kb checks that each quote is found in the local KB under its url.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path("cards")
SECTIONS = {"identity", "new_terms", "organs", "architecture", "development", "traits", "relations", "conditions",
            "build_gaps", "single_source", "same_for_types", "wide_ranges", "form_sizes", "stage_sizes", "stage_looks",
            "notes"}

# The sizes and counts a plant of each growth form is built from (a harness rule, not botany): a card for a library
# must give each one as a trait, or say in build_gaps why the knowledge base has no value for it. Without them the
# plant's shape is a guess (an agent's banana had no leaf blade or finger size and came out a pole with grass leaves).
BUILD_TRAITS = {
    "giant_herb": ["plant_height", "pseudostem_diameter", "adult_leaf_number", "leaf_lamina_length",
                   "leaf_lamina_width", "petiole_length", "inflorescence_length", "hands_per_inflorescence",
                   "fruits_per_hand", "fruit_length"],
    "tillering_grass": ["plant_height", "tillers_per_plant", "flag_leaf_length", "flag_leaf_width",
                        "inflorescence_length"],
    "upright_herb": ["plant_height", "branches_per_plant", "leaflet_length", "leaflet_width", "internode_length"],
}
# architecture: where each organ sits and which way it points, in words a check can test on built plants.
# direction is the organ's axis from its base to its tip, against the vertical (the brief, BRIEF.md, gives the angles).
POSITIONS = {"base", "along", "top", "tip", "axil"}
DIRECTIONS = {"erect", "ascending", "horizontal", "descending", "pendulous"}
ARRANGEMENTS = {"single", "spiral", "alternate", "opposite", "whorled", "distichous", "tiers"}
POSTURES = {"erect", "arching", "nodding"}   # how an axis bends along its length (PlantWeaver's inflorescence posture)
DORMANT = "dormant"                          # ends_in: the axis tip stops growing and bears nothing
RELATION_KINDS = {"ratio", "correlation"}
CONDITION_KINDS = {"nutrient", "water", "temperature", "disease", "pest", "mechanical", "weed"}
CHANGES = {"increase", "decrease", "change"}


@dataclass
class Vocab:
    organs: dict
    stages: dict
    traits: dict
    forms: dict


def load_vocab(vocab_dir: Path = ROOT / "vocab") -> Vocab:
    def load(name):
        return yaml.safe_load((vocab_dir / f"{name}.yaml").read_text())[name]
    return Vocab(load("organs"), {int(k): v for k, v in load("stages").items()}, load("traits"), load("forms"))


TRAIT_CATEGORIES = {"size", "count", "angle", "development", "optics", "field"}


def _entry_errs(kind: str, key: str, e, organs: dict, w: str) -> list[str]:
    """One vocab entry (stage, organ, trait or form): sourced, dated, its organ references resolve."""
    if not isinstance(e, dict):
        return [f"{w}: must be a mapping"]
    errs = _sources(e.get("sources"), w)
    if not e.get("added_by"):
        errs.append(f"{w}: added_by missing")
    if not _is_date(e.get("added")):
        errs.append(f"{w}: added must be YYYY-MM-DD")
    if kind == "organs" and e.get("part_of") is not None and e["part_of"] not in organs:
        errs.append(f"{w}: part_of {e['part_of']!r} is not an organ")
    if kind == "traits":
        if e.get("organ") not in organs:
            errs.append(f"{w}: organ {e.get('organ')!r} is not an organ")
        if e.get("category") not in TRAIT_CATEGORIES:
            errs.append(f"{w}: category must be one of {sorted(TRAIT_CATEGORIES)}")
        if not e.get("units"):
            errs.append(f"{w}: units missing")
        if not str(e.get("measure", "")).strip():
            errs.append(f"{w}: measure missing")
    return errs


def validate_vocab(vocab: Vocab) -> list[str]:
    """Every vocab entry is sourced and dated; organ and trait references resolve."""
    errs = []
    if set(vocab.stages) != set(range(10)):
        errs.append("stages: must be BBCH 0-9")
    for kind in ("stages", "organs", "traits", "forms"):
        for key, e in getattr(vocab, kind).items():
            errs += _entry_errs(kind, key, e, vocab.organs, f"{kind}.{key}")
    return errs


def search_vocab(vocab: Vocab, query: str, kind: str | None = None, limit: int = 15) -> list[dict]:
    """Vocabulary entries whose id, synonyms or definition contain every word of `query` (case ignored), ids first.
    Each result is short: kind, id, definition, and for an organ its part_of and PO id, for a trait its organ,
    category, units, measure and TO id."""
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w]
    hits = []
    for k in ([kind] if kind else ["organs", "traits", "forms", "stages"]):
        for key, e in (getattr(vocab, k) or {}).items():
            e = e if isinstance(e, dict) else {}
            name = str(key).replace("_", " ")
            text = " ".join([name, " ".join(e.get("synonyms") or []), str(e.get("definition") or e.get("description") or e.get("name") or "")]).lower()
            if words and all(w in text for w in words):
                keep = {"part_of", "po", "synonyms"} if k == "organs" else \
                       {"organ", "category", "units", "measure", "co"} if k == "traits" else set()
                hits.append((not all(w in name for w in words), len(name), {
                    "kind": k, "id": key, "definition": e.get("definition") or e.get("description") or e.get("name"),
                    **{x: e[x] for x in sorted(keep) if e.get(x) is not None}}))
    return [h for *_, h in sorted(hits, key=lambda h: (h[0], h[1]))][:limit]


NEW_TERM_KINDS = ("organs", "traits", "forms")


def with_new_terms(vocab: Vocab, card: dict) -> tuple[Vocab, list[str]]:
    """The vocab plus the card's own `new_terms` (organs, traits, forms it needs that the shared vocab lacks), and
    the problems with those terms. The shared vocab is fixed in a run; a person promotes accepted terms into it."""
    nt = card.get("new_terms") if isinstance(card, dict) else None
    if nt is None:
        return vocab, []
    if not isinstance(nt, dict) or set(nt) - set(NEW_TERM_KINDS):
        return vocab, [f"new_terms: a mapping with any of {list(NEW_TERM_KINDS)}"]
    merged = {k: dict(getattr(vocab, k)) for k in NEW_TERM_KINDS}
    errs = []
    for kind in NEW_TERM_KINDS:
        for key, e in (nt.get(kind) or {}).items():
            have = getattr(vocab, kind).get(key)
            if have is not None:
                promoted = {k: v for k, v in have.items() if k not in ("promoted_from", "promoted_by", "promoted")}
                if not (isinstance(have, dict) and _norm_entry(promoted) == _norm_entry(e)):
                    errs.append(f"new_terms.{kind}.{key}: already in the vocabulary; use it as it is")
                continue                                     # promoted from this card: the vocab's entry stands
            merged[kind][key] = e
    for kind in NEW_TERM_KINDS:
        for key, e in (nt.get(kind) or {}).items():
            errs += _entry_errs(kind, key, e, merged["organs"], f"new_terms.{kind}.{key}")
    return Vocab(merged["organs"], vocab.stages, merged["traits"], merged["forms"]), errs


def _norm_entry(e) -> str:
    return yaml.safe_dump(e, sort_keys=True, default_flow_style=True) if isinstance(e, dict) else repr(e)


def vocab_hash(vocab_dir: Path) -> str:
    """Content hash of a vocabulary folder (its four files), so a card check and a library say which vocab they used."""
    import hashlib
    h = hashlib.sha256()
    for name in ("organs", "traits", "forms", "stages"):
        h.update(name.encode() + b"\0" + (vocab_dir / f"{name}.yaml").read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _is_date(v) -> bool:
    if isinstance(v, dt.date):
        return True
    try:
        dt.date.fromisoformat(str(v))
        return True
    except ValueError:
        return False


def _relations(card: dict, vocab: Vocab) -> list[str]:
    """relations: how the card's traits go together, each sourced.
    - ratio: `trait` is `of[0]` / `of[1]`, per count (internode_length = plant_height / stem_node_number) or a
      unitless ratio of two traits in one unit (flag leaf length / width); the trait's own
      card row bounds the ratio, which keeps independently sampled traits from making an impossible plant.
    - correlation: Pearson r between two traits, from one study; pairs not listed are taken as independent."""
    errs, pairs = [], set()
    unit = {v.get("trait"): v.get("unit") for v in card.get("traits") or []}
    for i, r in enumerate(card.get("relations") or []):
        w = f"relations[{i}]"
        if not isinstance(r, dict) or r.get("kind") not in RELATION_KINDS:
            errs.append(f"{w}: kind must be one of {sorted(RELATION_KINDS)}")
            continue
        names = [r.get("trait")] + list(r.get("of") or []) if r["kind"] == "ratio" else list(r.get("traits") or [])
        need = 3 if r["kind"] == "ratio" else 2
        if len(names) != need or len(set(names)) != need:
            errs.append(f"{w}: needs " + ("trait and of: [numerator, denominator]" if need == 3 else "traits: [a, b]"))
            continue
        bad = [t for t in names if t not in unit]
        if bad:
            errs.append(f"{w}: {bad} not traits of this card")
            continue
        if r["kind"] == "ratio":
            per_count = unit[names[0]] == unit[names[1]] and unit[names[2]] == "count"      # e.g. m per node
            pure = unit[names[0]] == "ratio" and unit[names[1]] == unit[names[2]]          # e.g. m / m
            if not (per_count or pure):
                errs.append(f"{w}: {names[0]} ({unit[names[0]]}) must be {names[1]} ({unit[names[1]]}) per "
                            f"{names[2]} ({unit[names[2]]}, a count), or a ratio of two traits in the same unit")
        else:
            rv = r.get("r")
            if not isinstance(rv, (int, float)) or isinstance(rv, bool) or not -1 < rv < 1:
                errs.append(f"{w}: r must be a number between -1 and 1, got {rv!r}")
            if frozenset(names) in pairs:
                errs.append(f"{w}: {names} listed twice")
            pairs.add(frozenset(names))
        errs += _sources(r.get("sources"), w)
    return errs


def _architecture(card: dict, present: set, groups: set, known: set | None = None) -> list[str]:
    """Rows: where an organ sits (attached_to, position), which way it points (direction), how it bends (posture),
    what an axis's tip becomes (ends_in), how several are arranged, what it looks like (shape: one sourced sentence,
    for the organs that make the crop recognisable); or that an organ is absent (absent: true, for an
    organ of the vocab the crop, or a group, does not have). `known`: organ ids of the vocab and new_terms."""
    errs = []
    rows = card.get("architecture")
    if rows is None:
        return errs
    if not isinstance(rows, list):
        return ["architecture: must be a list of rows"]
    for i, r in enumerate(rows):
        w = f"architecture[{i}] ({r.get('organ') if isinstance(r, dict) else r})"
        if not isinstance(r, dict):
            errs.append(f"{w}: must be a mapping")
            continue
        if r.get("absent") is not None:
            if r["absent"] is not True:
                errs.append(f"{w}: absent must be true (leave the row out otherwise)")
            if known is not None and r.get("organ") not in known:
                errs.append(f"{w}: organ {r.get('organ')!r} is not in the organs vocab or new_terms")
            if r.get("organ") in present and not r.get("group"):
                errs.append(f"{w}: {r.get('organ')!r} is an organ of this card, so it cannot be absent (give the "
                            "plant_type that lacks it)")
            extra = {k for k in r if k is not True} - {"organ", "absent", "group", "context", "sources"}
            if extra:
                errs.append(f"{w}: an absent organ has only organ, group, context, sources; not {sorted(extra)}")
            if r.get("group") is not None and r["group"] not in groups:
                errs.append(f"{w}: plant type {r['group']!r} not in identity.plant_types")
            errs += _sources(r.get("sources"), w)
            continue
        if r.get("organ") not in present - {"plant"}:
            errs.append(f"{w}: organ {r.get('organ')!r} is not an organ of this card")
        if r.get("attached_to") not in present:
            errs.append(f"{w}: attached_to {r.get('attached_to')!r} must be plant or an organ of this card")
        for key, allowed in (("position", POSITIONS), ("direction", DIRECTIONS), ("arrangement", ARRANGEMENTS),
                             ("posture", POSTURES)):
            if r.get(key) is not None and r[key] not in allowed:
                errs.append(f"{w}: {key} must be one of {sorted(allowed)}, got {r[key]!r}")
        if r.get("ends_in") is not None and r["ends_in"] not in (present - {"plant"}) | {DORMANT}:
            errs.append(f"{w}: ends_in must be an organ of this card or {DORMANT!r}, got {r['ends_in']!r}")
        if not any(r.get(k) for k in ("position", "direction", "arrangement", "posture", "ends_in")):
            errs.append(f"{w}: give at least one of position, direction, arrangement, posture, ends_in")
        if r.get("group") is not None and r["group"] not in groups:
            errs.append(f"{w}: plant type {r['group']!r} not in identity.plant_types")
        if r.get("shape") is not None and not (isinstance(r["shape"], str) and 3 <= len(r["shape"].split()) <= 40):
            errs.append(f"{w}: shape is one sentence of 3-40 words on what the organ looks like (from the row's sources)")
        if True in r:                       # YAML 1.1 reads a bare `on:` key as true
            errs.append(f"{w}: write attached_to:, not on: (YAML reads on: as true)")
        unknown = {k for k in r if k is not True} - {"organ", "attached_to", "position", "direction", "arrangement",
                                                     "posture", "ends_in", "shape", "group", "organ_form", "context",
                                                     "sources"}
        if unknown:
            errs.append(f"{w}: unknown keys {sorted(unknown)}")
        errs += _sources(r.get("sources"), w)
    return errs


def card_path(card: dict) -> str:
    """Where a card belongs: crops/<family>/<genus_species>.yaml."""
    ident = card.get("identity") or {}
    slug = re.sub(r"[^a-z0-9]+", "_", str(ident.get("accepted_name", "")).lower()).strip("_")
    return f"crops/{str(ident.get('family', '')).lower()}/{slug}.yaml"


def _sources(srcs, where: str) -> list[str]:
    if not srcs:
        return [f"{where}: no sources"]
    errs = []
    for i, s in enumerate(srcs):
        w = f"{where}.sources[{i}]"
        if not isinstance(s, dict):
            errs.append(f"{w}: must be a mapping with ref, quote, accessed")
            continue
        ref = str(s.get("ref", ""))
        if not (ref.startswith(("http://", "https://", "doi:"))):
            errs.append(f"{w}: ref must be a url or doi:..., got {ref!r}")
        if not str(s.get("quote", "")).strip():
            errs.append(f"{w}: empty quote")
        if not _is_date(s.get("accessed")):
            errs.append(f"{w}: accessed must be YYYY-MM-DD, got {s.get('accessed')!r}")
    return errs


def _range(v: dict, where: str) -> list[str]:
    nums = {k: v[k] for k in ("min", "typical", "max") if v.get(k) is not None}
    if "min" not in nums or "max" not in nums:
        return [f"{where}: needs min and max"]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in nums.values()):
        return [f"{where}: min/typical/max must be numbers"]
    order = [nums[k] for k in ("min", "typical", "max") if k in nums]
    return [] if order == sorted(order) else [f"{where}: needs min <= typical <= max, got {nums}"]


OUTLIER = 2.0      # a row's max more than this many times every value its other sources give
SCALES = (1.0, 0.01, 0.001, 100.0, 1000.0)   # a quote in cm or mm for a row in m, or the other way round
_NUM = re.compile(r"(?<![\w.\-±])(\d+(?:\.\d+)?)")
_UP_TO = re.compile(r"\b(up to|as many as|as high as|as much as|can reach|reaching|maximum|max\.?|record)\b", re.I)


def quote_numbers(quote: str) -> list[float]:
    """The numbers a quote gives as values: not years (1900-2100), sample sizes (n = 62), cultivar or line codes
    (NR-514, Rht-D1b) or the spread after a ±."""
    out = []
    for m in _NUM.finditer(str(quote or "")):
        before = quote[max(0, m.start() - 4):m.start()].replace(" ", "").lower()
        v = float(m.group(1))
        if before.endswith(("n=", "±")) or (v.is_integer() and 1900 <= v <= 2100):
            continue
        out.append(v)
    return out


def outlier_max_problems(card: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings): a trait row whose max comes from one source (its quote gives that number) and is more than
    OUTLIER times every value its other sources give. An extreme from another context ("winter crops may have up to
    35 tillers", a record plant) is not the range of the plants the row describes, and the library draws plants from
    the whole range: 22 Dec, a wheat card took 8-35 tillers from such a sentence while its measured sources gave
    8-16, and the crowded plants failed every review. The max stays only with a reason in wide_ranges (a warning).
    A harness rule about ranges and their sources, not about any crop."""
    wide = card.get("wide_ranges") or {}
    if not isinstance(wide, dict) or any(not isinstance(v, str) or len(v.split()) < 3 for v in wide.values()):
        return ["wide_ranges: a mapping {trait: why the range's max holds for the plants the row describes (a "
                "sentence)}"], []
    errs, warns = [], []
    for r in card.get("traits") or []:
        if not isinstance(r, dict) or not isinstance(r.get("max"), (int, float)) or r["max"] <= 0:
            continue
        srcs = [s for s in r.get("sources") or [] if isinstance(s, dict)]
        nums = [quote_numbers(s.get("quote", "")) for s in srcs]
        low = r["min"] / 2 if isinstance(r.get("min"), (int, float)) and r["min"] > 0 else 0
        for sc in SCALES:     # values on the row's own scale only: a figure number or a ratio in a quote is not one
            top = [k for k, ns in enumerate(nums) if any(abs(v * sc - r["max"]) <= 0.01 * r["max"] for v in ns)]
            refs = {srcs[k].get("ref") for k in top}          # other sources: other papers, not the max's own
            rest = [v * sc for k, ns in enumerate(nums) if srcs[k].get("ref") not in refs for v in ns if v * sc >= low]
            if top and rest:
                break
        else:
            continue
        if r["max"] <= OUTLIER * max(rest):
            continue
        t, k = r.get("trait"), _row_type(r)
        up_to = any(_UP_TO.search(srcs[j].get("quote", "")) for j in top)
        what = (f"{t}{f' ({k})' if k else ''}: max {r['max']} comes from {srcs[top[0]].get('ref')}"
                f"{' (an up-to statement)' if up_to else ''}, more than {OUTLIER:g} times every value the row's other "
                f"sources give (at most {max(rest):.4g})")
        if t in wide:
            warns.append(f"{what}: kept, {wide[t]}")
        else:
            errs.append(f"{what}. An extreme from another context or an up-to sentence is not the range of the plants "
                        f"the row describes, and plants are drawn from the whole range: put it in the row's context "
                        f"or notes and take the max from the measured sources, or say in wide_ranges why it holds")
    return errs, warns


UNIT_FACTORS = (1.0, 0.1, 0.01, 0.001, 10.0, 100.0, 1000.0,      # m, cm, mm and the other way round
                0.0254, 0.3048, 2.54, 25.4, 30.48, 1 / 0.0254, 1 / 2.54)   # inches and feet
SD_TIMES = (1.0, 1.96, 2.0, 3.0)      # a range as mean ± k SD, from a quoted "mean ± SD"
_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_DASHED = re.compile(r"(?<=\d)\s?[-–—]\s?(\d+(?:\.\d+)?)")          # the upper end of "26-40"
_PM = re.compile(r"(\d+(?:\.\d+)?)\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)")


def range_numbers(quote: str) -> tuple[set[float], list[tuple[float, float]]]:
    """The values a quote gives (quote_numbers, the upper end of a dashed range "26-40", numbers in words "two to
    six") and its mean ± SD pairs."""
    q = str(quote or "")
    vals = set(quote_numbers(q)) | {float(m.group(1)) for m in _DASHED.finditer(q)}
    vals |= {float(_WORDS[w]) for w in re.findall(r"[a-z]+", q.lower()) if w in _WORDS}
    return vals, [(float(a), float(b)) for a, b in _PM.findall(q)]


LENGTH_UNITS = {"m", "cm", "mm", "in", "ft"}


def unit_factors(unit) -> tuple:
    """The conversions a row's quotes may need, by the row's unit: lengths (m, cm, mm, inches, feet), areas (m2,
    cm2, mm2), masses (g, mg, kg), per length (per m, per cm), fractions and percentages; counts and days as quoted."""
    u = re.sub(r"\s+", "", str(unit or "").lower()).replace("^", "")
    if u in LENGTH_UNITS:
        return UNIT_FACTORS
    if u in {"m2", "cm2", "mm2"}:
        return (1.0, 1e-4, 1e-6, 1e-2, 1e2, 1e4, 1e6)
    if u in {"g", "mg", "kg"}:
        return (1.0, 1e-3, 1e3)
    if "/m" in u or "/cm" in u or "per" in u or "cm-1" in u or "m-1" in u:
        return (1.0, 10.0, 100.0, 1000.0, 0.1, 0.01, 0.001)
    if u in {"ratio", "1", "none", "fraction", "%", "percent", ""}:
        return (1.0, 0.01, 100.0)                     # a fraction quoted as a percentage, or the other way round
    return (1.0,)


def _in_quotes(v: float, vals: set, pms: list, factors=UNIT_FACTORS) -> bool:
    tol = max(0.01 * abs(v), 0.5 if float(v).is_integer() and abs(v) >= 1 else 0.0, 1e-9)   # a count rounded
    near = lambda x: abs(x - v) <= tol
    return any(near(n * f) for n in vals for f in factors) or \
        any(near((m + sign * k * sd) * f) for m, sd in pms for k in SD_TIMES for sign in (-1, 1) for f in factors)


def range_source_problems(card: dict) -> list[str]:
    """A trait row's min and max must each be a number its quotes give, in any length unit (m, cm, mm, inches,
    feet) for a row in one (other rows as quoted), the upper end of a quoted range, a number in words, or a quoted mean ± 1, 1.96, 2 or 3 SD. A row
    computed from other values names the computation in `derived` (a sentence), and is then not checked. 22 Dec:
    a wheat card made tall height 1.4-1.6 m as a ±10 cm band around one "usual" 150 cm; plants are drawn evenly
    over the range, so a range nobody measured decides the library. A harness rule about ranges and their
    sources, not about any crop."""
    errs = []
    for i, r in enumerate(card.get("traits") or []):
        if not isinstance(r, dict) or not all(isinstance(r.get(k), (int, float)) for k in ("min", "max")):
            continue
        d = r.get("derived")
        if d is not None:
            if not (isinstance(d, str) and len(d.split()) >= 3):
                errs.append(f"traits[{i}] {r.get('trait')}: derived is a sentence on how min and max are computed "
                            f"from quoted values")
            continue
        vals, pms = set(), []
        for s in r.get("sources") or []:
            if isinstance(s, dict):
                v, p = range_numbers(s.get("quote", ""))
                vals |= v
                pms += p
        fac = unit_factors(r.get("unit"))
        miss = [f"{k} {r[k]}" for k in ("min", "max") if not _in_quotes(r[k], vals, pms, fac)]
        if miss:
            t, k = r.get("trait"), _row_type(r)
            errs.append(f"{t}{f' ({k})' if k else ''}: {' and '.join(miss)} not in the row's quotes (in any length "
                        f"unit, or as a quoted mean ± SD): take min and max from measured values and quote them; a "
                        f"band you set around one value is not a range. If they are computed from quoted values "
                        f"(a product, a ratio, a unit the factors miss), say how in the row's derived")
    return errs


def build_problems(card: dict, vocab: Vocab | None = None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the build sizes of the card's growth form (BUILD_TRAITS): each must be a trait row or
    a build_gaps entry {trait: why the KB has no value}. A build size needs two sources (one trial or one cultivar
    can be far off: an agent's banana took 3-4.7 leaves from a stressed trial and had a third of the crown), or a
    single_source entry {trait: why the KB has no second source}, which is then a warning."""
    errs, warns = outlier_max_problems(card)
    errs = type_split_problems(card) + range_source_problems(card) + errs
    if len({r.get("trait") for r in card.get("traits") or [] if isinstance(r, dict)}) >= 2 \
            and not any(isinstance(r, dict) and r.get("kind") == "correlation" for r in card.get("relations") or []) \
            and "correlation" not in str(card.get("notes") or "").lower():
        warns.append("no correlations: the library draws every trait independently, so a short plant can get the "
                     "longest peduncle or leaves; look for correlation tables among the build sizes (breeding and "
                     "panel papers often give one) and add them as relations, or say in notes that the knowledge base "
                     "has none")
    gaps = card.get("build_gaps") or {}
    single = card.get("single_source") or {}
    for key, val in (("build_gaps", gaps), ("single_source", single)):
        if not isinstance(val, dict) or any(not isinstance(v, str) or len(v.split()) < 3 for v in val.values()):
            what = "has no value for it" if key == "build_gaps" else "has no second source for it"
            return [f"{key}: a mapping {{trait: why the knowledge base {what} (a sentence)}}"], []
    form = (card.get("identity") or {}).get("form")
    need = BUILD_TRAITS.get(form, [])
    rows: dict = {}
    for v in card.get("traits") or []:
        rows.setdefault(v.get("trait"), []).append(v)
    for t in single:
        if t not in need:
            errs.append(f"single_source.{t}: only for build sizes of the form ({', '.join(need) or 'none'})")
    for t in gaps:
        if vocab is not None and t not in vocab.traits:
            errs.append(f"build_gaps.{t}: not in traits vocab")
        if t in rows:
            errs.append(f"build_gaps.{t}: the card has a value for it; remove it from build_gaps")
    for t in need:
        if t not in rows and t not in gaps:
            errs.append(f"build size {t} missing: a plant of form {form} is built from it; give its range with "
                        f"sources, or say in build_gaps why the knowledge base has none")
        elif t in rows:
            refs = {s.get("ref") for v in rows[t] for s in v.get("sources") or []}
            if len(refs) == 1 and t in single:
                warns.append(f"build size {t}: one source only ({next(iter(refs))}): {single[t]}")
            elif len(refs) == 1:
                errs.append(f"build size {t}: one source only ({next(iter(refs))}); a plant built from one trial or "
                            f"one cultivar can be far off: find a second source (the crop as grown, not stressed), or "
                            f"say in single_source why the knowledge base has none")
    return errs, warns


def _row_type(r: dict):
    return r.get("plant_type", r.get("group"))


def type_split_problems(card: dict) -> list[str]:
    """When the card's plant types differ in height, a length that has one range for every type must say why it
    holds for all of them (same_for_types: {trait: why, a sentence}), or be given per type. A range taken from one
    kind of plant (tall accessions, a regional mean) and applied to a shorter type can make a plant no real one is:
    a semi-dwarf wheat 0.60-0.73 m tall cannot carry a 0.47-0.54 m peduncle above its leafy stem. A harness rule
    about lengths and heights, not about any crop."""
    same = card.get("same_for_types") or {}
    if not isinstance(same, dict) or any(not isinstance(v, str) or len(v.split()) < 3 for v in same.values()):
        return ["same_for_types: a mapping {trait: why one range holds for every plant type (a sentence)}"]
    rows: dict = {}
    for r in card.get("traits") or []:
        if isinstance(r, dict):
            rows.setdefault(r.get("trait"), []).append(r)
    hrows = [r for r in rows.get("plant_height", []) if r.get("min") is not None and r.get("max") is not None]
    shared = [r for r in hrows if not _row_type(r)]
    heights = {}
    for k in plant_types(card):           # a type's own height row, else the rows for every type
        own = [r for r in hrows if _row_type(r) == k] or shared
        if own:
            heights[k] = (min(r["min"] for r in own), max(r["max"] for r in own))
    if len(heights) < 2 or len(set(heights.values())) < 2:
        return []
    errs = []
    for t, rs in sorted(rows.items(), key=lambda kv: str(kv[0])):
        if t == "plant_height" or not all(r.get("unit") == "m" for r in rs) or any(_row_type(r) for r in rs):
            continue
        if t in same:
            continue
        hs = ", ".join(f"{k} {v[0]}-{v[1]} m" for k, v in sorted(heights.items(), key=lambda kv: str(kv[0])))
        errs.append(f"{t}: one range for every plant type, but the types differ in height ({hs}); give a row per "
                    f"plant type from sources about that type, or say in same_for_types why one range holds for all")
    return errs


AXIS = ("stem", "pseudostem")             # organs the plant's height is made of, with their parts below
LATERAL = ("leaf", "flag_leaf", "branch")  # parts of the stem that grow out from it, not along it
PART_OF_HEIGHT = 0.5                       # a segment that can reach this share of the shortest plant needs a relation


def stem_part_problems(card: dict, vocab: Vocab) -> list[str]:
    """A length along the stem (the stem, the pseudostem, or a part of the stem that is not a leaf or branch:
    internode, peduncle, inflorescence...) whose max reaches half the shortest plant of its type, with no relation
    (ratio or correlation) to plant_height. The library draws traits independently unless the card relates them,
    so such a card makes short plants with a segment that takes most of their height (20 Dec: semi-dwarf wheat
    0.58 m tall with 0.43 m peduncles; the reviewer read every one as ears on bare whips). A harness rule about
    lengths and heights, not about any crop."""
    organs = vocab.organs
    def on_axis(o):
        return o in AXIS or ((organs.get(o) or {}).get("part_of") in AXIS and o not in LATERAL)
    linked = set()
    for r in card.get("relations") or []:
        ts = list(r.get("traits") or []) + list(r.get("of") or []) + ([r["trait"]] if r.get("trait") else [])
        if "plant_height" in ts:
            linked |= set(ts)
    rows = [r for r in card.get("traits") or [] if isinstance(r, dict)]
    hrows = [r for r in rows if r.get("trait") == "plant_height" and r.get("min") is not None]
    errs = []
    for r in rows:
        t = r.get("trait")
        if t == "plant_height" or t in linked or r.get("unit") != "m" or r.get("max") is None:
            continue
        if not t.endswith("_length") or not on_axis((vocab.traits.get(t) or {}).get("organ")):
            continue
        k = _row_type(r)
        hs = [h for h in hrows if k is None or _row_type(h) in (k, None)] or hrows
        if not hs:
            continue
        low = min(h["min"] for h in hs)
        if r["max"] >= PART_OF_HEIGHT * low:
            errs.append(f"{t}{f' ({k})' if k else ''}: up to {r['max']} m along the stem, but the shortest plant"
                        f"{f' of {k}' if k else ''} is {low} m, and the two are drawn independently: give a "
                        f"relation between {t} and plant_height from sources (ratio or correlation), or ranges that "
                        f"come from the same plants")
    return errs


TYPE_ROWS = ("traits", "architecture")


def plant_types(card: dict) -> dict:
    """The card's plant types {id: description}: identity.plant_types (each {description, sources}), or the
    older identity.groups ({id: description}) of cards written before 15 Dec 2026."""
    ident = card.get("identity") or {}
    types = ident.get("plant_types") or ident.get("groups") or {}
    return {k: (v.get("description", "") if isinstance(v, dict) else v) for k, v in types.items()}


def normalise(card: dict) -> dict:
    """A copy of the card in the form the library code reads: each row's plant_type also as `group`, and
    identity.groups = the plant types. Cards with the older groups/group keys come back as they are."""
    import copy
    c = copy.deepcopy(card)
    ident = c.setdefault("identity", {}) if isinstance(c, dict) else {}
    if ident.get("plant_types") is not None:
        ident["groups"] = plant_types(c)
    for sec in TYPE_ROWS:
        for r in c.get(sec) or []:
            if isinstance(r, dict) and r.get("plant_type") is not None:
                r["group"] = r.pop("plant_type")
    return c


def _is_form(v) -> bool:
    return isinstance(v, dict) and any(k in v for k in ("description", "sources", "types"))


def form_slots(raw) -> tuple[dict, list[str]]:
    """organ_forms as written -> ({slot: {form_id: {description, types, sources}}}, format errors).

    The forms of one organ are grouped by what they vary, its aspects (22 Dec: an ear is awned or awnless and, apart
    from that, glaucous or glossy; one list of four forms gave each plant one of the four, so no ear was both awned
    and glaucous):
        inflorescence: {awns: {awned: {...}, awnless: {...}}, wax: {glaucous: {...}, glossy: {...}}}
    Each aspect is a slot "<organ>.<aspect>", and a plant takes one form of each slot. A plain list of forms
    {organ: {form_id: {...}}} (cards before 22 Dec) is one slot named after the organ."""
    if not isinstance(raw, dict):
        return {}, []
    out, errs = {}, []
    for organ, val in raw.items():
        if not isinstance(val, dict) or not val:
            errs.append(f"organ_forms.{organ}: its aspects, each with its forms ({{<aspect>: {{<form_id>: "
                        f"{{description, types, sources}}}}}})")
            continue
        forms = {k: v for k, v in val.items() if _is_form(v)}
        if forms and len(forms) == len(val):
            out[str(organ)] = forms
        elif forms:
            errs.append(f"organ_forms.{organ}: mixes forms ({', '.join(map(str, forms))}) with aspects; put every form "
                        f"under the aspect it varies ({{<aspect>: {{<form_id>: ...}}}})")
        else:
            for aspect, fs in val.items():
                if not isinstance(fs, dict) or not fs or not all(_is_form(v) for v in fs.values()):
                    errs.append(f"organ_forms.{organ}.{aspect}: an aspect is a mapping of its forms {{<form_id>: "
                                f"{{description, types, sources}}}}")
                    continue
                out[f"{organ}.{aspect}"] = fs
    return out, errs


def slot_organ(slot: str) -> str:
    """The organ of a form slot ("inflorescence.awns" -> "inflorescence")."""
    return str(slot).split(".", 1)[0]


def slot_label(slot: str) -> str:
    """A form slot in words: "inflorescence.awns" -> "inflorescence (awns)", "flag_leaf" -> "flag leaf"."""
    o, _, a = str(slot).partition(".")
    return o.replace("_", " ") + (f" ({a.replace('_', ' ')})" if a else "")


def organ_forms(card: dict) -> dict:
    """identity.organ_forms by slot: {slot: {form_id: {description, types, sources}}}, the forms one organ takes
    within the crop (awned or awnless ear, erect or drooping leaves) while the rest of the plant stays the same,
    one slot per aspect of an organ (form_slots). Unlike a plant type, a form changes one organ; it occurs in the
    plant types `types` names (all of them when it names none). A plant takes one form of each slot."""
    return form_slots((card.get("identity") or {}).get("organ_forms"))[0]


def forms_for_type(card: dict, ptype: str | None) -> dict[str, list[str]]:
    """The forms each slot may take in plants of one plant type: {slot: [form_id, ...]} (slots with forms only)."""
    out = {}
    for organ, forms in organ_forms(card).items():
        ok = [f for f, v in (forms or {}).items()
              if isinstance(v, dict) and (not v.get("types") or ptype is None or ptype in v["types"])]
        if ok:
            out[organ] = ok
    return out


def form_ids(card: dict) -> dict[str, str]:
    """{form_id: slot} over every slot's forms."""
    return {f: organ for organ, forms in organ_forms(card).items() if isinstance(forms, dict) for f in forms}


def _quotes(v) -> set[str]:
    return {" ".join(str(x.get("quote") or "").split()).lower() for x in (v or {}).get("sources") or []
            if isinstance(x, dict) and x.get("quote")}


def scale_only_forms(forms: dict) -> list[str]:
    """Forms of one aspect whose every quote is also quoted by every other form of the aspect: the source lists the
    classes (a scoring scale, "1 = tapering; 3 = parallel side; ...") but shows none of them in the crop. 27 Dec, run
    9: five ear shapes rested on one scale from a panel of mostly other subspecies."""
    qs = {f: _quotes(v) for f, v in forms.items() if isinstance(v, dict)}
    if len(qs) < 2:
        return []
    return [f for f, q in qs.items() if q and all(q <= o for g, o in qs.items() if g != f)]


SCALE_ONLY = ("{w}: its only quote is shared by every form of the aspect (a scale or list of the classes); give a "
              "quote of its own that shows this form in the crop itself (cultivars, accessions or plants of it that "
              "have it), or leave the form out and say why under considered")


def form_size_errs(card: dict) -> list[str]:
    """Each organ form is either named by a row (organ_form: <form_id>, e.g. awn length on awned ears) or listed in
    form_sizes with why it has none (a colour; or which searches found no size). 27 Dec, run 9: no row gave an ear
    width, an awn length or anything else for any form, so the forms reached the builder as words only."""
    named = {r.get("organ_form") for sec in TYPE_ROWS for r in card.get(sec) or [] if isinstance(r, dict)}
    fs = card.get("form_sizes") or {}
    if not isinstance(fs, dict):
        return ["form_sizes: a mapping {form_id: why no row gives this form a size (a colour; or what was searched)}"]
    errs = [f"form_sizes.{f}: not a form in identity.organ_forms" for f in fs if f not in form_ids(card)]
    for f, slot in form_ids(card).items():
        if f not in named and not (isinstance(fs.get(f), str) and len(fs[f].split()) >= 3):
            errs.append(f"identity.organ_forms.{slot}.{f}: no row gives this form a size; search the knowledge base for "
                        f"what makes it (a part's length, width or count, where it is widest, how dense) and add rows "
                        f"with organ_form: {f}, or say in form_sizes why it has none")
    return errs


def _organ_form_errs(card: dict, present: set, groups: set) -> list[str]:
    """identity.organ_forms and the rows that name one (organ_form: <form_id>): each organ an organ of the card
    with at least two forms (one form is no variation), form ids unique across organs, each form with a
    description and a source, its types among the plant types, every plant type with at least one form of each
    organ; a row's organ_form a known form that occurs in the row's plant type."""
    ident = card.get("identity") or {}
    raw = ident.get("organ_forms")
    if raw is None:
        bad = [f"{sec}[{i}]" for sec in TYPE_ROWS for i, r in enumerate(card.get(sec) or [])
               if isinstance(r, dict) and r.get("organ_form") is not None]
        return [f"{w}: organ_form names a form, but identity.organ_forms gives none" for w in bad]
    if not isinstance(raw, dict) or not raw:
        return ["identity.organ_forms: a mapping {organ: {aspect: {form_id: {description, types, sources}}}} (leave "
                "it out when no organ takes forms)"]
    slots, fmt = form_slots(raw)
    errs, seen = [f"identity.{e}" for e in fmt], {}
    for slot, forms in slots.items():
        organ = slot_organ(slot)
        w = f"identity.organ_forms.{slot}"
        if organ not in present - {"plant"}:
            errs.append(f"{w}: {organ!r} is not an organ of this card")
        if "." in slot and not re.fullmatch(r"[a-z][a-z0-9_]*", slot.split(".", 1)[1]):
            errs.append(f"{w}: the aspect is lower_case_with_underscores (awns, wax, angle)")
        if len(forms) < 2:
            errs.append(f"{w}: give at least two forms ({{form_id: {{description, types, sources}}}}); one form is "
                        "no variation")
            continue
        for f, v in forms.items():
            fw = f"{w}.{f}"
            if not re.fullmatch(r"[a-z][a-z0-9_]*", str(f)):
                errs.append(f"{fw}: the id is lower_case_with_underscores")
            if f in seen:
                errs.append(f"{fw}: form id also used for {seen[f]}; form ids are unique across organs and aspects")
            seen[f] = slot
            if not isinstance(v, dict):
                errs.append(f"{fw}: a mapping with description, types and sources")
                continue
            if not (isinstance(v.get("description"), str) and len(v["description"].split()) >= 3):
                errs.append(f"{fw}: description, a sentence on what this form of the {organ} looks like")
            ts = v.get("types")
            if ts is not None and (not isinstance(ts, list) or not ts):
                errs.append(f"{fw}: types is a list of the plant types it occurs in (leave it out for all)")
            elif ts and groups and (unknown := [t for t in ts if t not in groups]):
                errs.append(f"{fw}: types {unknown} not in identity.plant_types")
            errs += _sources(v.get("sources"), fw)
        errs += [SCALE_ONLY.format(w=f"{w}.{f}") for f in scale_only_forms(forms)]
        for g in sorted(groups):
            if not forms_for_type(card, g).get(slot):
                errs.append(f"{w}: no form occurs in plant type {g!r}; every plant type needs at least one form of "
                            f"the {slot_label(slot)}")
    for sec in TYPE_ROWS:
        for i, r in enumerate(card.get(sec) or []):
            if not isinstance(r, dict) or r.get("organ_form") is None:
                continue
            f, w = r["organ_form"], f"{sec}[{i}]"
            if f not in seen:
                errs.append(f"{w}: organ_form {f!r} is not a form in identity.organ_forms")
            elif r.get("group") and r["group"] not in (slots[seen[f]][f].get("types") or [r["group"]]):
                errs.append(f"{w}: organ_form {f!r} does not occur in plant type {r['group']!r}")
    return errs + form_size_errs(card)


def _plant_type_errs(card: dict) -> list[str]:
    """identity.plant_types: the plant's structural types (like a vine's training systems: determinate and
    indeterminate soybean, tall and semi-dwarf wheat), each with what sets it apart and a source; rows name
    theirs in plant_type. The older groups/group keys may not be mixed with them."""
    ident = card.get("identity") or {}
    errs = []
    if ident.get("plant_types") is not None and ident.get("groups") is not None:
        errs.append("identity: give plant_types only (groups is the older name)")
    for sec in TYPE_ROWS:
        for i, r in enumerate(card.get(sec) or []):
            if isinstance(r, dict) and r.get("plant_type") is not None and r.get("group") is not None:
                errs.append(f"{sec}[{i}]: give plant_type only (group is the older name)")
    types = ident.get("plant_types")
    if types is None:
        return errs
    if not isinstance(types, dict) or not types:
        return errs + ["identity.plant_types: a mapping {type_id: {description, sources}}"]
    for k, v in types.items():
        w = f"identity.plant_types.{k}"
        if not re.fullmatch(r"[a-z][a-z0-9_]*", str(k)):
            errs.append(f"{w}: the id is lower_case_with_underscores")
        if not isinstance(v, dict):
            errs.append(f"{w}: a mapping with description (what sets this type apart in the plant's structure) and sources")
            continue
        if not (isinstance(v.get("description"), str) and len(v["description"].split()) >= 3):
            errs.append(f"{w}: description, a sentence on what sets this type apart in the plant's structure")
        errs += _sources(v.get("sources"), w)
    return errs


# ---- growth stages (28 Dec): a run whose library shows each plant at several BBCH stages (LIBRARY_STAGES) ----------
MATURE_FROM = 8     # a trait row with no stage gives the size at ripening and after (BBCH 8 and 9), as before stages
NO_LOOK = {"plant", "root"}   # organs a stage look is not asked for (the whole plant; underground)


def run_stages(text: str | None = None) -> list[int]:
    """The BBCH stages of the run's library, from LIBRARY_STAGES ("1-9", "1,3,5-9"); [] when the run has none."""
    text = os.environ.get("LIBRARY_STAGES", "") if text is None else text
    out: set[int] = set()
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        out.update(range(lo, hi + 1))
    if any(not 0 <= x <= 9 for x in out):
        raise ValueError(f"LIBRARY_STAGES must be BBCH 0-9, got {text!r}")
    return sorted(out)


def stage_ages(card: dict, stages: list[int]) -> dict[int, float]:
    """{bbch: age in days} for the run's stages: the middle of each stage's days_after_sowing on the card."""
    out = {}
    for st in (card.get("development") or {}).get("stages") or []:
        d = st.get("days_after_sowing") or {}
        if st.get("bbch") in stages and isinstance(d.get("min"), (int, float)) and isinstance(d.get("max"), (int, float)):
            out[int(st["bbch"])] = round((d["min"] + d["max"]) / 2, 1)
    return dict(sorted(out.items()))


def organs_at(card: dict, vocab: Vocab | None = None) -> dict[int, set]:
    """{bbch: organs present} from development.stages[].organs_present. An organ the card's organs leave out (a
    vocabulary organ such as flag_leaf) follows its nearest ancestor that the card has."""
    have = set(card.get("organs") or {})
    out = {}
    for st in (card.get("development") or {}).get("stages") or []:
        if isinstance(st, dict) and isinstance(st.get("organs_present"), list):
            out[st.get("bbch")] = set(st["organs_present"]) | {"plant"}
    if vocab is None:
        return out

    def present(organ: str, at: set) -> bool:
        seen = set()
        while organ and organ not in have and organ != "plant" and organ not in seen:
            seen.add(organ)
            organ = (vocab.organs.get(organ) or {}).get("part_of")
        return organ in at or not organ
    return {b: {o for o in set(vocab.organs) | at if present(o, at)} for b, at in out.items()}


def stage_rows(card: dict, trait: str, stage: int) -> list[dict]:
    """A trait's card rows at a BBCH stage: rows with that stage; at ripening and after (MATURE_FROM), rows with no
    stage too (the sizes the card gave before stages)."""
    rows = [r for r in card.get("traits") or [] if isinstance(r, dict) and r.get("trait") == trait]
    own = [r for r in rows if r.get("stage") == stage]
    return own or ([r for r in rows if r.get("stage") is None] if stage >= MATURE_FROM else [])


def card_at(card: dict, stage: int | None) -> dict:
    """The card as it is at one BBCH stage: each trait's rows at that stage (stage_rows); the card itself for None."""
    if stage is None:
        return card
    names = list(dict.fromkeys(r.get("trait") for r in card.get("traits") or [] if isinstance(r, dict)))
    return {**card, "traits": [r for t in names for r in stage_rows(card, t, stage)]}


def stage_problems(card: dict, vocab: Vocab, stages: list[int]) -> list[str]:
    """A card for a library shown at several stages: every stage of the run in development.stages with its days
    after sowing, the organs present and a source; each build size given at every stage where its organ is there
    (or stage_sizes saying why not: which searches found nothing); no row at a stage before its organ exists; and
    stage_looks: per stage, how each organ present looks (colour, state), with a source or why there is none."""
    errs = []
    dev = {st.get("bbch"): st for st in (card.get("development") or {}).get("stages") or [] if isinstance(st, dict)}
    have = set(card.get("organs") or {}) | {"plant"}
    for b in stages:
        st, w = dev.get(b), f"development.stages (BBCH {b})"
        if st is None:
            errs.append(f"{w}: missing; the library shows the plants at BBCH {', '.join(map(str, stages))}: give "
                        f"each stage its days after sowing, the organs present and a source")
            continue
        if not isinstance(st.get("days_after_sowing"), dict):
            errs.append(f"{w}: days_after_sowing {{min, max}} missing (the plants are built at its middle)")
        op = st.get("organs_present")
        if not isinstance(op, list) or not op:
            errs.append(f"{w}: organs_present missing: the card's organs a plant at this stage has (no ear before "
                        f"heading)")
        else:
            errs += [f"{w}.organs_present: {o!r} is not an organ of this card" for o in op if o not in have]
    ages = stage_ages(card, stages)
    if list(ages.values()) != sorted(ages.values()):
        errs.append(f"development.stages: days after sowing must grow with the stage, got {ages}")
    at = organs_at(card, vocab)
    form = (card.get("identity") or {}).get("form")
    ss = card.get("stage_sizes") or {}
    if not isinstance(ss, dict) or any(not isinstance(v, str) or len(v.split()) < 3 for v in ss.values()):
        errs.append("stage_sizes: a mapping {trait: why the knowledge base gives it at no other stage (what was "
                    "searched)}")
        ss = {}
    rows = [r for r in card.get("traits") or [] if isinstance(r, dict)]
    for i, r in enumerate(rows):
        t, b = r.get("trait"), r.get("stage")
        organ = (vocab.traits.get(t) or {}).get("organ")
        if b in at and organ and organ not in at[b]:
            errs.append(f"traits[{i}] ({t}): a row at BBCH {b}, but the card has no {organ} at that stage "
                        f"(development.stages organs_present)")
    for t in BUILD_TRAITS.get(form, []):
        if not any(r.get("trait") == t for r in rows):
            continue        # missing altogether: build_problems says so
        organ = (vocab.traits.get(t) or {}).get("organ")
        lack = [b for b in stages if b < MATURE_FROM and b in at and organ in at[b] and not stage_rows(card, t, b)]
        if lack and t not in ss:
            errs.append(f"build size {t}: no row at BBCH {', '.join(map(str, lack))}, where the plant has its "
                        f"{organ}; give rows with stage: <bbch> (a stage's own range, sourced), or say in "
                        f"stage_sizes why the knowledge base has none")
    looks = card.get("stage_looks") or {}
    if not isinstance(looks, dict):
        return errs + ["stage_looks: a mapping {bbch: {organ: {look, sources or why}}}"]
    for b in stages:
        need = sorted(o for o in (at.get(b) or set()) if o in have and o not in NO_LOOK)
        got = looks.get(b) or looks.get(str(b)) or {}
        for o in need:
            e, w = got.get(o) if isinstance(got, dict) else None, f"stage_looks.{b}.{o}"
            if not isinstance(e, dict) or not str(e.get("look", "")).strip():
                errs.append(f"{w}: how the {o} looks at BBCH {b} (colour, state: green, yellowing, straw, dead) is "
                            f"missing; give look with sources, or look with why no source gives it")
            elif e.get("sources"):
                errs += _sources(e["sources"], w)
            elif len(str(e.get("why", "")).split()) < 3:
                errs.append(f"{w}: give sources for the look, or why no source gives it (a sentence)")
    return errs


def validate_card(card: dict, vocab: Vocab, path: Path | None = None, build: bool = False,
                  stages: list[int] | None = None) -> list[str]:
    if not isinstance(card, dict):
        return ["card must be a mapping"]
    errs = _plant_type_errs(card)
    card = normalise(card)
    errs += [f"unknown section {k!r}" for k in card if k not in SECTIONS]
    vocab, nt_errs = with_new_terms(vocab, card)
    errs += nt_errs

    ident = card.get("identity") or {}
    for k in ("accepted_name", "family", "form"):
        if not ident.get(k):
            errs.append(f"identity.{k}: missing")
    if ident.get("form") and ident["form"] not in vocab.forms:
        errs.append(f"identity.form: unknown form {ident['form']!r}")
    groups = set((ident.get("groups") or {}).keys())
    if path is not None and not path.as_posix().endswith(card_path(card)):
        errs.append(f"file should be at {card_path(card)}")

    organs = card.get("organs") or {}
    if not organs:
        errs.append("organs: missing")
    for organ, parent in organs.items():
        if organ not in vocab.organs:
            errs.append(f"organs.{organ}: not in organs vocab")
        if parent != "plant" and parent not in organs:
            errs.append(f"organs.{organ}: parent {parent!r} is not an organ of this card")
    present = set(organs) | {"plant"}

    errs += _architecture(card, present, groups, set(vocab.organs))
    if build:
        errs += build_problems(card, vocab)[0] + stem_part_problems(card, vocab)
        stages = run_stages() if stages is None else stages
        if stages:
            errs += stage_problems(card, vocab, stages)

    dev = card.get("development") or {}
    for i, st in enumerate(dev.get("stages") or []):
        w = f"development.stages[{i}]"
        if st.get("bbch") not in vocab.stages:
            errs.append(f"{w}: bbch must be one of 0-9, got {st.get('bbch')!r}")
        if "days_after_sowing" in st:
            errs += _range(st["days_after_sowing"] or {}, f"{w}.days_after_sowing")
        errs += _sources(st.get("sources"), w)

    for i, v in enumerate(card.get("traits") or []):
        w = f"traits[{i}] ({v.get('trait')})"
        t = vocab.traits.get(v.get("trait"))
        if t is None:
            errs.append(f"{w}: not in traits vocab")
            continue
        if t["organ"] not in present:
            errs.append(f"{w}: organ {t['organ']!r} is not an organ of this card")
        if v.get("unit") not in t["units"]:
            errs.append(f"{w}: unit {v.get('unit')!r} not one of {t['units']}")
        errs += _range(v, w)
        if v.get("stage") is not None and v["stage"] not in vocab.stages:
            errs.append(f"{w}: stage must be BBCH 0-9")
        if v.get("group") is not None and v["group"] not in groups:
            errs.append(f"{w}: plant type {v['group']!r} not in identity.plant_types")
        errs += _sources(v.get("sources"), w)

    errs += _organ_form_errs(card, present, groups)
    errs += _relations(card, vocab)

    for i, c in enumerate(card.get("conditions") or []):
        w = f"conditions[{i}] ({c.get('id')})"
        if c.get("kind") not in CONDITION_KINDS:
            errs.append(f"{w}: kind must be one of {sorted(CONDITION_KINDS)}")
        for j, e in enumerate(c.get("effects") or []):
            if e.get("trait") not in vocab.traits:
                errs.append(f"{w}.effects[{j}]: trait {e.get('trait')!r} not in traits vocab")
            if e.get("change") not in CHANGES:
                errs.append(f"{w}.effects[{j}]: change must be one of {sorted(CHANGES)}")
        errs += _sources(c.get("sources"), w)
    return errs


def kb_url(ref: str) -> str:
    """The KB url a source points to: doi:X is stored as https://doi.org/X (papers)."""
    return "https://doi.org/" + ref[4:] if ref.startswith("doi:") else ref


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def all_sources(obj, where: str = "") -> list[tuple[str, dict]]:
    """Every source in a card or vocab mapping, with where it is."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "sources" and isinstance(v, list):
                out += [(where, s) for s in v if isinstance(s, dict)]
            else:
                out += all_sources(v, f"{where}.{k}" if where else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += all_sources(v, f"{where}[{i}]")
    return out


def check_quotes(obj, kb_path: Path) -> list[str]:
    """Each quote must appear (whitespace and case aside) in the KB text stored under its url: the card cites the
    local KB only."""
    import sqlite3

    con = sqlite3.connect(f"file:{kb_path}?mode=ro", uri=True)
    sources = list(all_sources(obj))
    urls = sorted({kb_url(str(s.get("ref", ""))) for _, s in sources})
    texts: dict = {u: [] for u in urls}
    for i in range(0, len(urls), 500):   # url is not indexed (FTS5 column): one scan for all pages, not one per page
        chunk = urls[i:i + 500]
        for u, t in con.execute(f"SELECT url, text FROM docs WHERE url IN ({','.join('?' * len(chunk))})", chunk):
            texts[u].append(t)
    errs, cache = [], {u: _norm(" ".join(t)) for u, t in texts.items()}
    for where, s in sources:
        url = kb_url(str(s.get("ref", "")))
        if not cache[url]:
            errs.append(f"{where}: {s.get('ref')} is not in the KB")
        elif _norm(str(s.get("quote", ""))) not in cache[url]:
            errs.append(f"{where}: quote not found at {s.get('ref')}: {str(s.get('quote'))[:80]!r}")
    return errs


def kb_release_of(kb_path: Path) -> str:
    """The release id of the KB holding kb_path (its manifest.json), noting changes since the release."""
    import json

    m = Path(kb_path).parent / "manifest.json"
    r = (json.loads(m.read_text()) if m.exists() else {}).get("release")
    if not r:
        return "none (run agml-agent-kb release)"
    st = (Path(kb_path).parent / "docs.jsonl.gz").stat()
    changed = {"bytes": st.st_size, "mtime": int(st.st_mtime)} != r.get("docs")
    return r["id"] + (" (KB changed since this release)" if changed else "")


def card_files(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        out += sorted(q for q in p.rglob("*.yaml") if not q.name.startswith("_")) if p.is_dir() else [p]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check the vocabularies, then the cards against them")
    v.add_argument("paths", nargs="*", type=Path, default=[ROOT / "crops"])
    v.add_argument("--vocab", type=Path, default=ROOT / "vocab")
    v.add_argument("--kb", type=Path, default=None, help="also check every quote against this kb.sqlite")
    v.add_argument("--build", action="store_true", help="also require the build sizes of the card's growth form")
    v.add_argument("--stages", default=None, help="the library's BBCH stages (e.g. 1-9; default LIBRARY_STAGES)")
    a = ap.parse_args(argv)
    vocab = load_vocab(a.vocab)
    verrs = validate_vocab(vocab)
    if a.kb:
        print("quotes checked against KB release:", kb_release_of(a.kb))
    if a.kb:
        for f in sorted(a.vocab.glob("*.yaml")):
            verrs += [f"{f.name}: {e}" for e in check_quotes(yaml.safe_load(f.read_text()), a.kb)]
    print(f"{'ok  ' if not verrs else 'FAIL'} {a.vocab} (vocab {vocab_hash(a.vocab)})")
    for e in verrs:
        print(f"     - {e}")
    bad = int(bool(verrs))
    for f in card_files(a.paths):
        card = yaml.safe_load(f.read_text())
        errs = validate_card(card, vocab, f, build=a.build, stages=None if a.stages is None else run_stages(a.stages)) \
            + (check_quotes(card, a.kb) if a.kb else [])
        print(f"{'ok  ' if not errs else 'FAIL'} {f}")
        for e in errs:
            print(f"     - {e}")
        for w in (build_problems(card)[1] if a.build else []):
            print(f"     warning: {w}")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
