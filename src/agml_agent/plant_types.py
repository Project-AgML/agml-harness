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
    organ_forms:                # optional: forms of one organ within the crop, the rest of the plant the same
      <organ>:                  # an organ id of the vocabulary, e.g. inflorescence
        <aspect>:               # what the forms vary, e.g. awns, wax, angle: a plant takes one form of each aspect
          <form_id>:            # e.g. awned, awnless; ids unique across organs and aspects
            description: what this form of the organ looks like
            types: [<type_id>, ...]                # the plant types it occurs in; leave out for all
            sources: [{ref, quote, accessed}]
    considered:                 # every other split found in the sources, and why it is not a type
      <name>: {why: <reason>, sources: [...]}      # sources optional

A form of one organ (awned or awnless ear, erect or drooping leaves) is not a plant type: the plant's structure is
the same. It goes in organ_forms, which the card copies to identity.organ_forms and the library varies within each
type. Forms that vary different things go under different aspects (an ear awned or awnless, and glaucous or
glossy: two aspects, so an ear can be both awned and glaucous); a plain list of forms under the organ (files before
22 Dec) is one aspect. Checked for organ_forms: each organ in the vocabulary, at least two forms per aspect, ids
unique, a description and a source for each form (quotes looked up), its types among the plant types, and every
type with a form of each aspect.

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
    errs += form_problems(doc.get("organ_forms"), set(types))
    if len(types) == 1 and not considered:
        errs.append("one plant type: say in considered which splits of the crop you looked for in the sources "
                    "(height classes, growth habit, branching, flower or fruit forms, ...) and why none is a "
                    "structural type; one type is a claim, not a default")
    return errs


def form_problems(forms, types: set, organs: set | None = None) -> list[str]:
    """organ_forms of a plant types file (None: the crop has none, which is allowed)."""
    if forms is None:
        return []
    if not isinstance(forms, dict) or not forms:
        return ["organ_forms: a mapping {<organ>: {<aspect>: {<form_id>: {description, types, sources}}}}; leave it "
                "out when no organ of the crop takes forms"]
    from agml_agent import cards
    slots, errs = cards.form_slots(forms)
    seen = {}
    for slot, fs in slots.items():
        organ = cards.slot_organ(slot)
        w = f"organ_forms.{slot}"
        if organs is not None and organ not in organs:
            errs.append(f"{w}: {organ!r} is not an organ of the vocabulary (vocab_search kind organs)")
        if "." in slot and not ID.match(slot.split(".", 1)[1]):
            errs.append(f"{w}: the aspect must be snake_case, e.g. awns")
        if len(fs) < 2:
            errs.append(f"{w}: give at least two forms; one form is no variation")
            continue
        for f, e in fs.items():
            fw = f"{w}.{f}"
            if not ID.match(str(f)):
                errs.append(f"{fw}: the id must be snake_case, e.g. awnless")
            if f in seen:
                errs.append(f"{fw}: id also used under {seen[f]}; form ids are unique across organs and aspects")
            if f in types:
                errs.append(f"{fw}: id is also a plant type; use another name")
            seen[f] = slot
            if not isinstance(e, dict):
                errs.append(f"{fw}: give description, types and sources")
                continue
            if not str(e.get("description") or "").strip():
                errs.append(f"{fw}: description: what this form of the {organ} looks like")
            ts = e.get("types")
            if ts is not None and (not isinstance(ts, list) or not ts or any(t not in types for t in ts)):
                errs.append(f"{fw}: types: a list of plant types it occurs in ({', '.join(sorted(types))}); leave it "
                            "out when it occurs in all of them")
            src = e.get("sources")
            if not isinstance(src, list) or not any(isinstance(x, dict) and x.get("ref") and x.get("quote") for x in src):
                errs.append(f"{fw}: sources: at least one {{ref, quote, accessed}} that shows this form in the crop")
        errs += [cards.SCALE_ONLY.format(w=f"{w}.{f}") for f in cards.scale_only_forms(fs)]
        for t in sorted(types):
            if not any(isinstance(e, dict) and (not e.get("types") or t in (e.get("types") or [])) for e in fs.values()):
                errs.append(f"{w}: no form occurs in plant type {t!r}; every type needs a form of each aspect "
                            f"(give the form's types, or leave types out when it occurs in all)")
    return errs


def vocab_organs(run: Path) -> set | None:
    from agml_agent import cards
    for d in (run / "memory" / "vocab", Path(__file__).resolve().parents[2] / "cards" / "vocab"):
        if (d / "organs.yaml").is_file():
            return set(cards.load_vocab(d).organs)
    return None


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
    organs = vocab_organs(run)
    if organs is not None and isinstance(doc, dict) and isinstance(doc.get("organ_forms"), dict):
        errs += [e for e in form_problems(doc["organ_forms"], set(doc.get("types") or {}), organs)
                 if "not an organ of the vocabulary" in e]
    if kb_path is not None and isinstance(doc, dict) and isinstance(doc.get("types"), dict):
        errs += cards.check_quotes({"types": doc["types"], "considered": doc.get("considered") or {},
                                    "organ_forms": doc.get("organ_forms") or {}}, kb_path)
    types = list(doc["types"]) if isinstance(doc, dict) and isinstance(doc.get("types"), dict) else []
    forms = doc.get("organ_forms") if isinstance(doc, dict) and isinstance(doc.get("organ_forms"), dict) else {}
    return {"ok": not errs, "file": rel, "errors": errs, "types": types,
            "organ_forms": {o: list(f) for o, f in cards.form_slots(forms)[0].items()},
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
    from agml_agent import cards
    want_f = {o: sorted(f) for o, f in cards.form_slots(doc.get("organ_forms"))[0].items()}
    have_f = {o: sorted(f) for o, f in cards.organ_forms(card).items()}
    if want_f != have_f:
        errs.append(f"identity.organ_forms: must be the organ forms chosen in the types session ("
                    f"{'; '.join(f'{o}: {chr(44).join(f)}' for o, f in want_f.items()) or 'none'}), each with its "
                    f"description, types and sources; the card has "
                    f"{'; '.join(f'{o}: {chr(44).join(f)}' for o, f in have_f.items()) or 'none'}")
    return errs


def text(r: dict) -> str:
    head = f"plant types: {'PASS' if r['ok'] else 'FAIL'} ({r.get('file')}; types: {', '.join(r.get('types') or []) or 'none'}"
    of = r.get("organ_forms") or {}
    if of:
        head += "; organ forms: " + "; ".join(f"{o}: {', '.join(f)}" for o, f in of.items())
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
