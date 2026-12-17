"""The plant types of a crop, chosen by the reader agent in a session of its own before it writes the card.

A crop is grown as a few structurally different plants, as a vine is trained in different systems (the PI's
grapevine library: one library part per training system). Whether a crop has such types is a separate question
from whether the knowledge base gives each type its own ranges: the 17 Dec wheat card merged tall and semi-dwarf
wheat into one type because it found no per-type ranges for most traits. So the types are decided first, here,
and the card must then use exactly these types (a range with no per-type source is shared, with the reason in the
card's same_for_types).

The file: memory/cards/<genus_species>/plant_types.yaml in the run

    crop: Triticum aestivum
    types:                      # each a form the crop is grown in that changes the plant's structure
      <type_id>:
        description: what sets it apart in the plant's structure
        sources: [{ref: <KB url or doi>, quote: <exact text at that source>, accessed: <date>}]
    considered:                 # every other split found in the sources, and why it is not a type
      <name>: {why: <reason>, sources: [...]}      # sources optional

Checked here: at least one type; ids are snake_case; every type has a description and a source; every quote is
found at its source in the knowledge base; every considered split has a reason; and a crop with one type must say
which splits it considered (one type is a claim that the crop has no structural forms, not a default).

    python -m agml_agent.plant_types RUN "Triticum aestivum"      # the check, as text; exit 1 if it fails
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ID = re.compile(r"^[a-z][a-z0-9_]*$")


def slug(crop: str) -> str:
    return crop.strip().lower().replace(" ", "_")


def types_path(run: Path, crop: str) -> Path:
    return run / "memory" / "cards" / slug(crop) / "plant_types.yaml"


def load(run: Path, crop: str) -> dict | None:
    p = types_path(run, crop)
    if not p.is_file():
        return None
    try:
        d = yaml.safe_load(p.read_text())
    except yaml.YAMLError:
        return None
    return d if isinstance(d, dict) else None


def problems(doc: dict) -> list[str]:
    """What is wrong with a plant types file, without the knowledge base (see check for the quotes)."""
    errs = []
    if not isinstance(doc, dict):
        return ["the file must be a mapping with crop, types and considered"]
    types = doc.get("types")
    if not isinstance(types, dict) or not types:
        errs.append("types: give at least one plant type ({<type_id>: {description, sources}})")
        types = {}
    for t, e in types.items():
        if not ID.match(str(t)):
            errs.append(f"types.{t}: the id must be snake_case (letters, digits, _), e.g. semi_dwarf")
        if not isinstance(e, dict):
            errs.append(f"types.{t}: give description and sources")
            continue
        if not str(e.get("description") or "").strip():
            errs.append(f"types.{t}: description: what sets this type apart in the plant's structure")
        src = e.get("sources")
        if not isinstance(src, list) or not any(isinstance(s, dict) and s.get("ref") and s.get("quote") for s in src):
            errs.append(f"types.{t}: sources: at least one {{ref, quote, accessed}} from the knowledge base that "
                        f"shows this form of the crop")
    considered = doc.get("considered") or {}
    if not isinstance(considered, dict):
        errs.append("considered: a mapping {<split>: {why: ..., sources: [...]}}")
        considered = {}
    for k, e in considered.items():
        if not isinstance(e, dict) or not str(e.get("why") or "").strip():
            errs.append(f"considered.{k}: why: the reason this split is not a plant type")
    if len(types) == 1 and not considered:
        errs.append("one plant type: say in considered which splits of the crop you looked for in the sources "
                    "(height classes, growth habit, branching, flower or fruit forms, ...) and why none is a "
                    "structural type; one type is a claim, not a default")
    return errs


def check(run: Path, crop: str, kb_path: Path | None) -> dict:
    """The check of the crop's plant types file: ok, errors, the types."""
    from agml_agent import cards

    p = types_path(run, crop)
    rel = p.relative_to(run).as_posix()
    if not p.is_file():
        return {"ok": False, "file": rel, "errors": [f"no plant types file at {rel}"], "types": []}
    try:
        doc = yaml.safe_load(p.read_text())
    except yaml.YAMLError as e:
        return {"ok": False, "file": rel, "errors": [f"not valid YAML (quote strings that contain ': '): {e}"],
                "types": []}
    errs = problems(doc)
    if kb_path is not None and isinstance(doc, dict) and isinstance(doc.get("types"), dict):
        errs += cards.check_quotes({"types": doc["types"], "considered": doc.get("considered") or {}}, kb_path)
    types = list(doc["types"]) if isinstance(doc, dict) and isinstance(doc.get("types"), dict) else []
    return {"ok": not errs, "file": rel, "errors": errs, "types": types,
            "considered": list((doc or {}).get("considered") or {}) if isinstance(doc, dict) else []}


def card_mismatch(card: dict, doc: dict | None) -> list[str]:
    """The card must use exactly the plant types chosen in the types session (none chosen: nothing to match)."""
    if not doc or not isinstance(doc.get("types"), dict):
        return []
    want = list(doc["types"])
    ident = (card or {}).get("identity") or {}
    have = list((ident.get("plant_types") or ident.get("groups") or {}))
    errs = []
    missing = [t for t in want if t not in have]
    extra = [t for t in have if t not in want]
    if missing:
        errs.append(f"identity.plant_types: missing {', '.join(missing)}: the card must use the plant types chosen "
                    f"in the types session ({', '.join(want)}); a range with no source for one type is shared, with "
                    f"the reason in same_for_types")
    if extra:
        errs.append(f"identity.plant_types: {', '.join(extra)} is not one of the chosen plant types "
                    f"({', '.join(want)}); change memory/cards/<genus_species>/plant_types.yaml only with a source, "
                    f"and say why in your log")
    return errs


def text(r: dict) -> str:
    head = f"plant types: {'PASS' if r['ok'] else 'FAIL'} ({r.get('file')}; types: {', '.join(r.get('types') or []) or 'none'}"
    head += f"; considered: {', '.join(r.get('considered') or []) or 'none'})"
    return "\n".join([head] + [f"  error: {e}" for e in r.get("errors") or []])


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        return 2
    run = Path(a[0]).resolve()
    kb = Path(a[2]) if len(a) > 2 else Path(__file__).resolve().parents[2] / "kb" / "kb.sqlite"
    r = check(run, a[1], kb if kb.is_file() else None)
    print(text(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
