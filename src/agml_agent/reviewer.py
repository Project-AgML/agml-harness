"""
reviewer.py: the reviewer agent. An independent vision model (not the builder) inspects a crop library at every
scale, as an agronomist of the crop would, and its own calibration is tested with hidden test plants.

Why: numbers cannot catch everything. A plant can pass every measurement and the card's architecture rows and still
look wrong; in the Qwen and DeepSeek runs every check that rested on the builder's own judgment failed (it looked at
a banana that was a pole with grass leaves and carried on), and the checks that held were independent.

One review round (sim/library/batch.py review-set builds the plants and their views):
1. each plant, alone: four views (the whole plant from the side; from above; in a row between two neighbours from
   the library; a close-up of its main organ) and its measurements, with the card's own words for the crop (name,
   growth form, organ shape sentences, architecture rows). It is not told how the plant was made. It grades each
   view and the plant: possible (a real plant could look like this), unusual (real, but rare), doubtful (probably
   not real) or wrong, and says why. N library plants, spread over the plant types.
2. hidden test plants, mixed in under the same neutral labels: one from the middle of the library (should pass),
   and copies of it with one build size pushed far out of its real range (should fail). A reviewer that rejects
   the middle plant is too strict; one that accepts the pushed ones is too lenient.
3. blind: six library plants, without the crop's name: what plant is this? (VOTES answers; the crop must be named
   in most).
4. what is missing: an open question on the same six plants, so faults nobody thought to measure still come up.
PASS: the crop is named in most blind answers, at most a third of the library plants are doubtful or wrong, and
the reviewer judged its hidden tests as expected (all valid tests, or all but one when there are three or more; a
pushed test whose plant did not leave the range is not valid).
The reviewer sees only the run's own library and card, never a reference library.

Its own log (logs/reviewer.jsonl in the run; only the reviewer reads or writes it): every review it makes, of a
library round or of a builder's trial plants, with the faults it named. Each later review of the crop is shown the
faults still open and says, per plant, whether each is fixed, still there or cannot be told; a fault closes when a
review finds it fixed on some plant and still there on none. The builder never reads this log: it gets the review
it asked for (plant_review) or the round's review, as a message.

    REVIEWER_API_KEY=... python -m agml_agent.reviewer runs/<id>/library/<family>/<genus_species> [--out review.json]

Model: REVIEWER_BASE_URL (default https://api.deepseek.com), REVIEWER_MODEL (default deepseek-flash: it reads
images), REVIEWER_API_KEY (the older JUDGE_* names are read too).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

VOTES = 3
PLANTS = int(os.environ.get("REVIEW_PLANTS", "12"))   # library plants per review: 20 Dec, the same build reviewed on four
# samples of 6 passed 0, 1, 3 and 4 of them; on the same 6 plants the grades hardly moved, so 6 plants measured the draw
TESTS = 3
GRADES = ("possible", "unusual", "doubtful", "wrong")
OK = {"possible", "unusual"}
MAX_BAD = 1 / 3          # share of library plants that may be doubtful or wrong
VIEWS = ("side", "above", "row", "close", "shoot")
PANEL = 560
PLANT_VOTES = int(os.environ.get("REVIEW_PLANT_VOTES", "3"))   # answers per plant: the worst grade counts
FAULTS_MAX = 3          # faults per plant: the ones that most stop it looking like the crop


def anchor_on() -> bool:
    """Show the reviewer Helios's own plant of the crop (sim/library/helios_anchor.py) as the standard to grade
    against; REVIEW_ANCHOR=0 turns it off. On by default since 25 Dec: off by default (19 Dec), it was left off in
    every organ-forms run (21-25 Dec) by a launcher that did not set it, while the best run (20 Dec) had it on."""
    return os.environ.get("REVIEW_ANCHOR", "1") != "0"

BLIND = """These are six simulated 3D plants of one crop: side views in the top row, close-ups of each plant's main
organ below. What crop plant is it? Judge from what you see: habit, stem, leaf shape and arrangement,
inflorescence and fruit, colour and surface.
Answer with JSON only: {"guesses": [{"name": "common name (Genus species)", "confidence": 0-1}, ... three],
"why": "one sentence"}"""

PLANT = """You are an agronomist who knows {common} ({name}) in the field. You are reviewing one simulated 3D plant
before it goes into a library used to train vision models. You are not told how it was made. Judge shape, number,
size, position and how the parts are held, and also colour and surface: organs drawn as flat single colours with no
surface detail, where a real {common_one} plant (and the standard plant, when one is shown) has them, make the plant
look less like the crop, and vision models trained on it learn the wrong look.

The image has views of plant {label}: 1 the whole plant from the side; 2 from above; 3 in a row, the middle
plant, with two neighbours from the same library on either side (same scale); 4 a close-up of its main organ;
5 (when there is one) its main shoot alone: the main stem and the parts joined to it above the base, everything
else removed, from the side.
Its measurements: {measured}
{forms}
{stage_text}The crop, growth form {form}: {form_text}
How the crop's card describes it:
{shapes}
Architecture (organ, what it is attached to, where, which way it points):
{rows}

{earlier}{compare}{anchor}First look at the whole plant, as someone who grows {common_one} would at a glance: would they take it
for a {common_one} plant (habit, proportions, colour, how leaves and stems are held)? That first impression decides the
grade more than any one part: a plant with every part present that does not look like the crop as a whole is
"doubtful" or "wrong". Then grade each view and the plant as a whole: "possible" (a real {common_one} plant could look
like this), "unusual" (real, but rare), "doubtful" (probably not a real one), "wrong" (no real one looks like this).
Say why, concretely.
Faults: at most {faults_max}, the ones that most stop it looking like a real {common_one} plant, most important first.
A fault is about what an observer sees; a part a real plant shows only faintly (hidden in a sheath, small, same
colour) should not be asked for more strongly than it shows in life. When a fault is about one of the measurements above (too many, too long, too tall, too
wide...), name that measurement as its trait, exactly as written there, and whether the plant has too much or too
little of it; otherwise trait "none". File each fault under the organ it is about (whole_plant for the plant as a
whole: habit, proportions, how the shoots stand) and the aspect that is wrong.
Answer with JSON only:
{{"glance": "yes | partly | no", "overall": "possible | unusual | doubtful | wrong", "why": "one or two sentences",
  "views": {{"side": {{"grade": "...", "why": "..."}}, "above": {{...}}, "row": {{...}},
             "close": {{...}}, "shoot": {{...}} (only if there is a view 5)}},
  "faults": [{{"part": "...", "organ": "<one of: {organ_ids}>", "aspect": "<one of: {aspects}>",
              "problem": "what is wrong, concretely", "trait": "<a measurement above, or none>",
              "direction": "too much | too little | none"}}] (at most {faults_max}),
  "earlier": [{{"id": <fault id>, "status": "fixed | still there | cannot tell"}}] (one per earlier fault, if any){compare_field}{anchor_field}}}"""

ANCHOR = """The last image shows the simulator's standard {common_one} plant: built from the simulator's own
{common_one} model with nothing changed (from the side and from above; same renderer). Treat it as an acceptable
{common_one} plant for this library: the standard every plant is measured against. Grade "possible" a plant that looks
at least as much like a real {common_one} plant as the standard does, "unusual" one that is real but rare, and
"doubtful" or "wrong" only one that looks clearly less like a real {common_one} plant than the standard. A fault the
standard plant has too is a fault of this plant only where it is worse here; a fault the standard does not have
counts as usual. Also say whether this plant looks more like a real {common_one} plant than the standard ("better"),
about as much ("same") or less ("worse").

"""
ANCHOR_FIELD = """,
  "versus_standard": {{"verdict": "better | same | worse", "why": "one sentence"}}"""

COMPARE = """The second image shows plants of this crop from your previous review, before the builder's latest change
(side views, a different build). Compared with them, does this plant look more like a real {common_one} plant
("better"), about the same ("same"), or less ("worse")? Judge the whole look, not single parts.

"""
HISTORY = """You are an agronomist who knows {common} ({name}) in the field, looking again at simulated 3D plant {label}
(the first image: the whole plant from the side, from above, in a row, close up, and its main shoot) after an
earlier review. Its grade is given separately, without what follows; here only say what changed.
{earlier}{compare}Answer with JSON only:
{{"earlier": [{{"id": <fault id>, "status": "fixed | still there | cannot tell"}}] (one per earlier fault, if any){compare_field}}}"""

COMPARE_FIELD = """,
  "versus_earlier": {{"verdict": "better | same | worse", "why": "one sentence"}}"""
VERSUS = ("better", "same", "worse")

EARLIER = """Faults you named in your earlier reviews of this crop that are still open (from your own log). For each, look
at this plant and say whether it is fixed, still there, or cannot be told from these views. A problem you see that
is one of these is not a new fault: say "still there" for it here and do not name it again under faults.
{faults}

"""

MISSING = """You are an agronomist who knows {common} ({name}) in the field. These are six simulated 3D plants of a
library meant to show {common_one} as grown (side views in the top row, close-ups of the main organ below).
{stage_text}What is missing from these plants, or wrong with them, that an expert would notice first? Think about parts, numbers,
sizes, positions and how parts are held, and colour and surface.
Answer with JSON only: {{"missing": [{{"part": "...", "what": "...", "importance": "high | medium | low"}}, ... up to
five, most important first]}}"""

FORMS = """You are an agronomist who knows {common} ({name}) in the field. These {k} simulated 3D plants of one
library should each show a different form of the {organ}: side views in the top row, {close} below, each
numbered. The forms, in no particular order:
{forms}
Which plant shows which form? Judge only the {organ}. Use each form once; answer "none" for a plant whose {organ}
you cannot tell apart from the others.
Answer with JSON only: {{"match": {{"1": "<form id or none>", ...}}, "why": "one sentence"}}"""


def _root() -> Path:
    from agml_agent import runs
    return Path(runs.ROOT)


def _card(library_dir: Path) -> dict:
    from agml_agent import cards
    man = yaml.safe_load((library_dir / "manifest.yaml").read_text())
    return cards.normalise(yaml.safe_load((_root() / man["inputs"]["card"]["path"]).read_text()))


def _context(card: dict, forms: dict | None = None) -> dict:
    ident = card.get("identity") or {}
    common = ident.get("common_names") or []
    common = [c if isinstance(c, str) else c.get("name", "") for c in common]
    form = ident.get("form") or "?"
    shapes = [f"- {r.get('organ')}: {r['shape']}" for r in card.get("architecture") or [] if r.get("shape")]
    rows = [f"- {r.get('organ')} on {r.get('attached_to')}" + "".join(
        f", {k} {r[k]}" for k in ("position", "direction", "posture", "arrangement", "ends_in") if r.get(k))
        + (" (absent)" if r.get("absent") else "") for r in card.get("architecture") or []]
    return {"name": ident.get("accepted_name", "?"), "common": ", ".join(common) or "no common name",
            "common_one": (common[0] if common else ident.get("accepted_name", "the crop")),
            "form": form, "form_text": ((forms or {}).get(form) or {}).get("description", ""),
            "shapes": "\n".join(shapes) or "- (no shape sentences)", "rows": "\n".join(rows) or "- (none)",
            "organ_ids": ", ".join(organ_ids(card)), "aspects": ", ".join(ASPECTS),
            "form_desc": _form_desc(card), "stage_text": stage_text(common[0] if common else ident.get("accepted_name"))}


ASPECTS = ("habit", "count", "length", "width", "angle", "position", "attachment", "shape", "colour", "surface",
           "other")   # what is wrong with an organ (25 Dec checklist: a fault is filed by organ and aspect)


def organ_ids(card: dict) -> list[str]:
    """The organs a fault can be filed under: whole_plant, then the card's architecture organs in card order."""
    out = ["whole_plant"]
    for r in card.get("architecture") or []:
        o = str(r.get("organ") or "").strip()
        if o and o not in out:
            out.append(o)
    return out


def stage_names() -> dict[int, str]:
    """BBCH principal stage names (cards/vocab/stages.yaml, the fixed scale)."""
    try:
        st = yaml.safe_load((_root() / "cards/vocab/stages.yaml").read_text())["stages"]
        return {int(k): v["name"] for k, v in st.items()}
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return {}


def stage_text(crop: str | None) -> str:
    """LIBRARY_STAGE (the run's setting, e.g. ripening; 25 Dec): the growth stage the library shows, as a line for
    the reviewer's prompts; "" when unset. A library grown through stages (LIBRARY_STAGES, 28 Dec) shows each plant
    at its last stage here; the stage strips show the rest."""
    from agml_agent import cards
    staged = cards.run_stages()
    if staged:
        b = max(staged)
        return (f"This plant is shown at its last growth stage, BBCH {b} ({stage_names().get(b, '?')}). Judge it as a "
                f"{crop or 'crop'} plant at that stage.\n")
    stage = os.environ.get("LIBRARY_STAGE", "").strip()
    return (f"The library shows {crop or 'the crop'} at this growth stage: {stage}. Judge each plant as a plant at "
            f"that stage.\n") if stage else ""


def _form_desc(card: dict) -> dict:
    from agml_agent import cards
    return {o: {f: (d or {}).get("description", "") for f, d in fs.items()} for o, fs in cards.organ_forms(card).items()}


COVERAGE = """You are an agronomist who knows {common} ({name}) in the field. This sheet shows a crop library's
plant types and organ forms together: one row per plant type, one column per form of an organ; each cell is one
plant of that type with that form, labelled with its plant letter, type, form and height: its side view on top (every cell
at one scale, so heights compare across the sheet) and a close-up of its main organ below. An empty cell has no
plant of that type and form in this review.
{stage_text}The plant types, from the crop's card:
{types}
The organ forms (a plant takes one form of each organ aspect; the rest of the plant stays the same):
{forms}
Judge the library as a whole, not one plant: look along each row and down each column rather than at every cell
in turn, and keep your reasoning short. Does each plant type look like that kind of {common_one} as the card
describes it, and do the types differ from each other as described (height, habit, ...)? Does each form show as
described, and the same way in every type? Grade each type and each form: "possible" (real {common_one} of that
type or form looks like this), "unusual" (real, but rare), "doubtful" (probably not), "wrong" (no real one looks
like this). Say why, concretely.
Faults: at most {faults_max}, the ones that most stop the library showing the crop's types and forms, most
important first, filed under the organ (whole_plant for habit, proportions, height) and the aspect that is wrong;
name the plant letter it is clearest on.
Answer with JSON only:
{{"types": {{"<type id>": {{"grade": "...", "why": "..."}}, ...}},
  "forms": {{"<organ aspect: form id, as listed>": {{"grade": "...", "why": "..."}}, ...}},
  "faults": [{{"part": "...", "organ": "<one of: {organ_ids}>", "aspect": "<one of: {aspects}>",
              "problem": "what is wrong, concretely", "plant": "<plant letter>", "trait": "none",
              "direction": "none"}}] (at most {faults_max})}}"""


def coverage_cells(card: dict, rows: list[dict]) -> tuple[list[str], list[tuple[str, str]], dict]:
    """The coverage sheet's layout from the review set's library plants: plant types (rows), (slot, form) columns
    from the card, and for each (type, slot, form) the first library plant of it (or None)."""
    from agml_agent import cards
    lib = [r for r in rows if r.get("kind") == "library"]
    types = list(cards.plant_types(card)) or sorted({str(r.get("plant_type")) for r in lib})
    cols = [(slot, f) for slot, fs in cards.organ_forms(card).items() for f in fs]
    cell = {}
    for t in types:
        mine = [r for r in lib if str(r.get("plant_type")) == t]
        for slot, f in cols or [("", "")]:
            cell[(t, slot, f)] = next((r for r in mine if not slot or (r.get("forms") or {}).get(slot) == f), None)
    return types, cols, cell


def coverage_on(card: dict, rows: list[dict]) -> bool:
    """A coverage sheet is worth asking for when the library has 2+ plant types or any organ forms."""
    from agml_agent import cards
    return len(coverage_cells(card, rows)[0]) >= 2 or bool(cards.organ_forms(card))


def coverage_sheet(set_dir: Path, card: dict, rows: list[dict], units: dict | None = None):
    """Types (rows) x organ forms (columns): each cell one library plant of that type and form, side view uncropped
    (the set's side views share one frame, so heights compare) over its close-up, labelled."""
    from PIL import Image, ImageDraw
    from agml_agent import cards
    types, cols, cell = coverage_cells(card, rows)
    cols = cols or [("", "")]
    W, HS, HC, LAB, LEFT = 190, 300, 150, 44, 110
    sheet = Image.new("RGB", (LEFT + W * len(cols), LAB + (HS + HC + 18) * len(types)), "white")
    d = ImageDraw.Draw(sheet)
    for c, (slot, f) in enumerate(cols):
        d.text((LEFT + c * W + 4, 4), cards.slot_label(slot) if slot else "plants", fill=(90, 90, 90))
        d.text((LEFT + c * W + 4, 20), f or "", fill=(0, 0, 0))
    h = next((t for t in ("plant_height",) if any(t in (r.get("measured_last") or r.get("measured") or {})
                                                  for r in rows)), None)
    for k, t in enumerate(types):
        y0 = LAB + k * (HS + HC + 18)
        d.text((4, y0 + HS // 2), t, fill=(0, 0, 0))
        for c, (slot, f) in enumerate(cols):
            r, x0 = cell.get((t, slot, f)), LEFT + c * W
            if r is None:
                d.text((x0 + 20, y0 + HS // 2), "none in this review", fill=(170, 0, 0))
                continue
            side = _open(set_dir / f"{r['label']}_side.png"); side.thumbnail((W - 6, HS))
            sheet.paste(side, (x0 + (W - side.width) // 2, y0 + HS - side.height))
            if (set_dir / f"{r['label']}_close.png").exists():
                cl = _open(set_dir / f"{r['label']}_close.png"); cl.thumbnail((W - 6, HC))
                sheet.paste(cl, (x0 + (W - cl.width) // 2, y0 + HS + 16))
            hv = (r.get("measured_last") or r.get("measured") or {}).get(h) if h else None
            d.text((x0 + 4, y0 + 2), f"plant {r['label']}" + (f", {hv:.2f} {(units or {}).get(h, 'm')}" if isinstance(hv, (int, float)) else ""),
                   fill=(40, 40, 40))
    return sheet


def coverage_unshown(card: dict, rows: list[dict] | None) -> list[str]:
    """The card's forms (as the coverage prompt labels them) with no library plant in the review: not built, or not
    drawn this time. 27 Dec, run 9: the reviewer graded all six empty columns (awnless, five ear shapes) "possible"."""
    from agml_agent import cards
    if rows is None:
        return []
    types, cols, cell = coverage_cells(card, rows)
    return [f"{cards.slot_label(slot)}: {f}" for slot, f in cols if not any(cell.get((t, slot, f)) for t in types)]


def coverage_prompt(card: dict, ctx: dict, rows: list[dict] | None = None) -> str:
    from agml_agent import cards
    types = "\n".join(f"- {t}: {d}" for t, d in cards.plant_types(card).items()) or "- (one plant type)"
    gone = set(coverage_unshown(card, rows))
    forms = "\n".join(f"- {cards.slot_label(slot)}: {f}: {(v or {}).get('description', '')}"
                      + (f" (in types: {', '.join(v['types'])})" if (v or {}).get("types") else "")
                      for slot, fs in cards.organ_forms(card).items() for f, v in fs.items()
                      if f"{cards.slot_label(slot)}: {f}" not in gone) or "- (no organ forms)"
    if gone:
        forms += ("\nThese forms have no plant on the sheet (their columns are empty): do not grade them.\n"
                  + "\n".join(f"- {g}" for g in sorted(gone)))
    return COVERAGE.format(types=types, forms=forms, faults_max=FAULTS_MAX, **ctx)


def coverage_score(answer: dict, unshown: list[str] | None = None) -> dict:
    """The coverage answer's grades: per type and per form, and ok when at most a third of them are doubtful or wrong
    and none is wrong; ok None when the answer has no grades (a failed call is not judged, and fails nothing). Forms
    with no plant on the sheet (unshown) are not graded, whatever the answer says, and are listed as not shown."""
    a = answer or {}
    gone = {x.strip().lower() for x in unshown or []}
    g = lambda v: str((v or {}).get("grade", "")).strip().lower() if isinstance(v, dict) else ""
    types = {k: g(v) for k, v in (a.get("types") or {}).items() if g(v) in GRADES}
    forms = {k: g(v) for k, v in (a.get("forms") or {}).items() if g(v) in GRADES and k.strip().lower() not in gone}
    allg = list(types.values()) + list(forms.values())
    bad = [x for x in allg if x not in OK]
    return {"types": types, "forms": forms,
            "ok": ("wrong" not in allg and len(bad) <= MAX_BAD * len(allg)) if allg else None,
            "why": {k: (v or {}).get("why") for part in ("types", "forms") for k, v in (a.get(part) or {}).items()
                    if isinstance(v, dict) and g(v) not in OK},
            "faults": (a.get("faults") or [])[:FAULTS_MAX], "error": a.get("error"), "not_shown": list(unshown or [])}


FORMS_TRUE = """You are an agronomist who knows {common} ({name}) in the field. These {k} simulated 3D plants of one
library were each built as one form of the {organ}: side views in the top row, {close} below, each numbered.
You are now told which form each plant was built as, with the crop card's description of the form:
{told}
For each plant judge only the {organ}: does it look like the description of its form, as the {organ} of a real
{common_one} plant of that form would? A form described as lacking a part does not match when the part is there;
a form described by a size or position does not match when it shows another. Answer "yes", "partly" or "no", and
say concretely what you see.
Answer with JSON only: {{"true": {{"1": {{"verdict": "yes | partly | no", "why": "..."}}, ...}}}}"""

TRUE_VERDICTS = ("yes", "partly", "no")


def form_true_prompt(card: dict, ctx: dict, task: dict, shots: dict | None = None) -> str:
    """The second form question (26 Dec): told which form each plant is, does its organ match the form's description?
    The blind match only shows that the forms differ (run 8b: an "awnless" ear that kept the simulator's bristles was
    told apart from the awned one, and nothing asked whether it had no awns)."""
    from agml_agent import cards
    fs = cards.organ_forms(card)[task["organ"]]
    told = "\n".join(f"- plant {p['label']}: {p['form']}: {(fs.get(p['form']) or {}).get('description', '')}"
                     for p in task["plants"])
    organ = cards.slot_label(task["organ"])
    have = sum(1 for p in task["plants"] if p["plant"] in (shots or {}))
    close = (f"close-ups of each plant's {organ}" if have == len(task["plants"])
             else f"close-ups of each plant's {organ} where it was found, else of its main organ" if have
             else "close-ups of each plant's main organ")
    return FORMS_TRUE.format(**ctx, k=len(task["plants"]), organ=organ, told=told, close=close)


def form_true_faults(score: dict) -> list[dict]:
    """A form whose plant the reviewer said does not match its description, as a checklist fault: filed under the
    organ and the aspect when the aspect is one of ASPECTS, else "other"."""
    from agml_agent import cards
    organ, _, aspect = str(score["organ"]).partition(".")
    out = []
    for lab, v in (score.get("true") or {}).items():
        if v.get("verdict") == "no":
            out.append({"part": cards.slot_label(score["organ"]), "organ": organ,
                        "aspect": aspect if aspect in ASPECTS else "other",
                        "problem": f"the {v['form']} form does not look like its description: {v.get('why') or ''}".strip(),
                        "trait": "none", "direction": "none"})
    return out


FORMS_OF = """It is built as these forms of its organs, from the card: {forms}. Judge it as a {common_one} plant
with these forms: a form the card describes is not a fault in itself; how well the rest of the plant goes with it is.
"""


def forms_text(row: dict, ctx: dict) -> str:
    """The organ forms a plant is built as, with the card's words for each (empty when it has none)."""
    fs = row.get("forms") or {}
    desc = ctx.get("form_desc") or {}
    if not fs:
        return ""
    from agml_agent import cards
    parts = [f"{cards.slot_label(o)} {f} ({(desc.get(o) or {}).get(f) or 'no description'})" for o, f in sorted(fs.items())]
    return FORMS_OF.format(forms="; ".join(parts), common_one=ctx.get("common_one", "crop"))


def _parse(text: str) -> dict:
    """The first JSON object in a model's answer; text after it (a second object, a note) is ignored."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").split("\n", 1)[1] if "\n" in t else t
    a = t.find("{")
    if a < 0:
        raise ValueError("no JSON object in the answer")
    obj, _ = json.JSONDecoder().raw_decode(t[a:])
    if not isinstance(obj, dict):
        raise ValueError("the answer is not a JSON object")
    return obj


def names_of(card: dict) -> list[str]:
    """Lower-case names a blind guess may use for the crop: the genus and the common names."""
    ident = card.get("identity") or {}
    out = [ident.get("accepted_name", "").split(" ")[0].lower()]
    for c in ident.get("common_names") or []:
        c = c if isinstance(c, str) else c.get("name", "")
        out.append(c.lower())
    return [n for n in out if n]


def named(guesses: list, names: list[str]) -> bool:
    text = " ".join(str(g.get("name", g) if isinstance(g, dict) else g).lower() for g in guesses or [])
    return any(n in text for n in names)


def grade(a: dict) -> str | None:
    g = str(a.get("overall", "")).strip().lower()
    return g if g in GRADES else None


# ---- images ------------------------------------------------------------------------------------------------------

def _b64(im) -> str:
    buf = io.BytesIO(); im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _open(p: Path):
    from PIL import Image
    return Image.open(p).convert("RGB") if p and Path(p).exists() else Image.new("RGB", (PANEL, PANEL), "white")


def _drawn(im):
    """The box of what is drawn on a white background, or None."""
    from PIL import Image, ImageChops
    return ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L").point(
        lambda v: 255 if v > 10 else 0).getbbox()


def _tight(im, pad: int = 12):
    """The image cropped to what is drawn on it (white background), so a small plant fills its panel."""
    bb = _drawn(im)
    if not bb:
        return im
    return im.crop((max(0, bb[0] - pad), max(0, bb[1] - pad), min(im.width, bb[2] + pad), min(im.height, bb[3] + pad)))


def plant_sheet(set_dir: Path, label: str, neighbours: list[str], shown: str | None = None):
    """Labelled panels: side, above, in a row (neighbours on either side, same scale), close-up, and the main shoot
    alone when the set has it. label and neighbours name the pictures (<label>_side.png...); shown: the plant's
    label on the sheet, when the pictures are named otherwise (a plant's views at its review stage, A_s3)."""
    from PIL import Image, ImageDraw
    side = _open(set_dir / f"{label}_side.png")
    row_imgs = [_open(set_dir / f"{n}_side.png") for n in (neighbours[0], label, neighbours[1])]
    if len({im.size for im in row_imgs}) == 1:           # one crop for all three: the plants stay at one scale
        boxes = [_drawn(im) for im in row_imgs]
        boxes = [b for b in boxes if b]
        if boxes:
            pad = 12
            box = (max(0, min(b[0] for b in boxes) - pad), max(0, min(b[1] for b in boxes) - pad),
                   min(row_imgs[0].width, max(b[2] for b in boxes) + pad),
                   min(row_imgs[0].height, max(b[3] for b in boxes) + pad))
            row_imgs = [im.crop(box) for im in row_imgs]
    w, h = row_imgs[1].size
    row = Image.new("RGB", (3 * w, h), "white")
    for k, im in enumerate(row_imgs):
        row.paste(im.resize((w, h)), (k * w, 0))
    panels = [("1 side", _tight(side)), ("2 from above", _tight(_open(set_dir / f"{label}_top.png"))),
              ("3 in a row (the middle plant), one scale", row),
              ("4 close-up of the main organ", _open(set_dir / f"{label}_close.png"))]
    if (set_dir / f"{label}_shoot.png").exists():
        panels.append(("5 the main shoot alone", _tight(_open(set_dir / f"{label}_shoot.png"))))
    cols = 3 if len(panels) > 4 else 2
    LAB = 20
    sheet = Image.new("RGB", (cols * PANEL, 2 * (PANEL + LAB)), "white")
    d = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(panels):
        im = im.copy(); im.thumbnail((PANEL, PANEL))
        x, y = (k % cols) * PANEL, (k // cols) * (PANEL + LAB)
        sheet.paste(im, (x + (PANEL - im.width) // 2, y + LAB))
        d.text((x + 4, y + 3), f"plant {shown or label}: {title}", fill=(20, 20, 20))
    return sheet


def group_sheet(set_dir: Path, labels: list[str]):
    """Side views in a row and their close-ups below (no labels that name the crop)."""
    from PIL import Image
    W, H = 300, 420
    sheet = Image.new("RGB", (W * len(labels), H + W), "white")
    for k, lab in enumerate(labels):
        s = _open(set_dir / f"{lab}_side.png"); s.thumbnail((W, H))
        sheet.paste(s, (k * W + (W - s.width) // 2, 0))
        c = _open(set_dir / f"{lab}_close.png"); c.thumbnail((W, W))
        sheet.paste(c, (k * W + (W - c.width) // 2, H))
    return sheet


def anchor_sheet(set_dir: Path):
    """The standard plant (Helios's own, helios_anchor.py): side and above, labelled as the standard; None when the
    set has no anchor."""
    from PIL import Image, ImageDraw
    if not (set_dir / "anchor_side.png").exists():
        return None
    LAB = 20
    panels = [("standard plant: side", _tight(_open(set_dir / "anchor_side.png"))),
              ("standard plant: from above", _tight(_open(set_dir / "anchor_top.png")))]
    sheet = Image.new("RGB", (2 * PANEL, PANEL + LAB), "white")
    d = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(panels):
        im = im.copy(); im.thumbnail((PANEL, PANEL))
        sheet.paste(im, (k * PANEL + (PANEL - im.width) // 2, LAB))
        d.text((k * PANEL + 4, 3), title, fill=(20, 20, 20))
    return sheet


# ---- growth stages (28 Dec): a few plants shown at every stage ---------------------------------------------------

STRIP = """You are an agronomist who knows {common} ({name}) in the field. The first image shows one simulated 3D
{common_one} plant ({label}) at each growth stage the library shows, left to right: each picture is framed on the
plant at that stage (so a seedling fills its picture; its height is written above it), with a close-up below where
the plant has its main organ. {standard}
The stages (BBCH principal stages, days after sowing):
{stages}
{form_line}For each stage, would someone who grows {common_one} take this for a {common_one} plant at that stage
(size, number of leaves and shoots, which organs it has yet, colour as the plant ages)? Grade it "possible",
"unusual", "doubtful" or "wrong" and say why. Then the sequence as a whole: does it grow like {common_one}, from
seedling to ripening ("yes", "partly", "no")? Faults: at most {faults_max}, the ones that most stop the plant
growing like {common_one}, most important first, each with the stage it is clearest at, filed under the organ
(whole_plant for habit, proportions, height) and the aspect that is wrong.
Answer with JSON only:
{{"stages": {{"<bbch>": {{"grade": "possible | unusual | doubtful | wrong", "why": "..."}}, ...}},
  "grows_like_crop": "yes | partly | no", "overall": "possible | unusual | doubtful | wrong", "why": "one or two sentences",
  "faults": [{{"part": "...", "stage": <bbch>, "organ": "<one of: {organ_ids}>", "aspect": "<one of: {aspects}>",
              "problem": "what is wrong, concretely", "trait": "none", "direction": "none"}}]{standard_field}}}"""

STRIP_STANDARD = """The second image shows the simulator's standard {common_one} plant (its own model, nothing
changed) at the same ages, framed the same way: an acceptable plant for this library. Grade a stage "doubtful" or
"wrong" only where this plant looks clearly less like a real {common_one} plant at that stage than the standard does."""
STRIP_STANDARD_FIELD = """,
  "versus_standard": {{"verdict": "better | same | worse", "why": "one sentence"}}"""

STAGE_TEST = """You are an agronomist who knows {common} ({name}) in the field. These pictures, labelled {letters}, show
one simulated 3D {common_one} plant at different growth stages, in a random order. Each is framed on the plant (its
height is written above it). For each picture, give its BBCH principal stage: one of {choices}
({names}). Judge from what you see: size, leaves and shoots, which organs it has yet, colour.
Answer with JSON only: {{"stages": {{"<letter>": <bbch>, ...}}, "why": "one sentence"}}"""
STAGE_NEAR = 1             # a stage guess within this many principal stages counts as right
STAGE_TEST_MIN = 2 / 3     # share of a strip's stages guessed within STAGE_NEAR for the stage test to pass
STRIP_LAB = 34


def _stage_lines(ages: dict) -> str:
    names = stage_names()
    return "\n".join(f"- BBCH {b}: {names.get(int(b), '?')}, {float(d):g} days" for b, d in sorted(ages.items(), key=lambda kv: int(kv[0])))


def strip_sheet(set_dir: Path, strip: dict, prefix: str | None = None, info: dict | None = None):
    """One plant at every stage, left to right: side view (framed on the plant at that stage) with its stage, age and
    height above it, and its close-up below where it has one. prefix/info: the standard plant's pictures instead
    (anchor_side_s<bbch>.png and anchor.json's stages)."""
    from PIL import Image, ImageDraw
    stages = (info or {}).get("stages") if prefix else strip["stages"]
    keys = sorted(stages, key=int)
    W, H, C = 300, 520, 300
    close = not prefix and any(stages[b].get("close") for b in keys)
    sheet = Image.new("RGB", (W * len(keys), STRIP_LAB + H + (C if close else 0)), "white")
    d = ImageDraw.Draw(sheet)
    for k, b in enumerate(keys):
        st = stages[b]
        im = _tight(_open(set_dir / st["side"])); im.thumbnail((W - 8, H))
        sheet.paste(im, (k * W + (W - im.width) // 2, STRIP_LAB + H - im.height))
        d.text((k * W + 4, 3), f"{'standard' if prefix else strip['label']}  BBCH {b}, {float(st['age']):g} d",
               fill=(20, 20, 20))
        d.text((k * W + 4, 17), f"height {float(st['height_m']):.2f} m", fill=(20, 20, 20))
        if close and st.get("close"):
            c = _open(set_dir / st["close"]); c.thumbnail((W - 8, C - 8))
            sheet.paste(c, (k * W + (W - c.width) // 2, STRIP_LAB + H + 4))
    return sheet


def stage_test_task(strip: dict, seed: int = 1) -> dict:
    """The blind stage test of one strip: its stages in a random order, labelled a, b, c..."""
    import random
    keys = sorted(strip["stages"], key=int)
    order = keys[:]
    random.Random(f"{seed}-{strip['label']}").shuffle(order)
    return {"strip": strip["label"], "letters": {chr(ord("a") + i): b for i, b in enumerate(order)}}


def stage_test_sheet(set_dir: Path, strip: dict, task: dict):
    """The strip's side views in the task's order, each labelled with its letter and height only."""
    from PIL import Image, ImageDraw
    W, H = 300, 520
    sheet = Image.new("RGB", (W * len(task["letters"]), STRIP_LAB + H), "white")
    d = ImageDraw.Draw(sheet)
    for k, (letter, b) in enumerate(task["letters"].items()):
        st = strip["stages"][b]
        im = _tight(_open(set_dir / st["side"])); im.thumbnail((W - 8, H))
        sheet.paste(im, (k * W + (W - im.width) // 2, STRIP_LAB + H - im.height))
        d.text((k * W + 4, 3), f"{letter}", fill=(20, 20, 20))
        d.text((k * W + 4, 17), f"height {float(st['height_m']):.2f} m", fill=(20, 20, 20))
    return sheet


def stage_test_prompt(ctx: dict, task: dict, stages: list) -> str:
    names = stage_names()
    return STAGE_TEST.format(letters=", ".join(task["letters"]), choices=", ".join(str(b) for b in stages),
                             names="; ".join(f"{b} {names.get(int(b), '?')}" for b in stages), **ctx)


def stage_test_score(task: dict, answer: dict) -> dict:
    """How many of the strip's stages the reviewer placed within STAGE_NEAR of the true stage."""
    got = (answer or {}).get("stages") or {}
    rows = []
    for letter, b in task["letters"].items():
        try:
            g = int(got.get(letter))
        except (TypeError, ValueError):
            g = None
        rows.append({"stage": int(b), "guess": g, "near": g is not None and abs(g - int(b)) <= STAGE_NEAR})
    near = sum(r["near"] for r in rows)
    return {"strip": task["strip"], "near": f"{near} of {len(rows)} within {STAGE_NEAR} stage",
            "ok": bool(rows) and near >= STAGE_TEST_MIN * len(rows), "guesses": rows,
            **({"error": answer["error"]} if (answer or {}).get("error") else {})}


def strip_prompt(ctx: dict, strip: dict, ages: dict, standard: bool) -> str:
    forms = ", ".join(f"{o} {f}" for o, f in (strip.get("forms") or {}).items())
    return STRIP.format(label=strip["label"], stages=_stage_lines(ages),
                        form_line=f"It is built with these forms of its organs: {forms}.\n" if forms else "",
                        standard=STRIP_STANDARD.format(**ctx) if standard else "",
                        standard_field=STRIP_STANDARD_FIELD if standard else "", faults_max=FAULTS_MAX, **ctx)


def stage_verdict(strips: list[dict], answers: list[dict], tests: list[dict]) -> dict:
    """The stages part of a round: the share of strip stages graded doubtful or wrong (at most MAX_BAD), and the
    stage test passed on more than half the strips."""
    grades = [str(g.get("grade", "")).strip().lower() for a in answers
              for g in ((a or {}).get("stages") or {}).values() if isinstance(g, dict)]
    graded = [g for g in grades if g in GRADES]
    bad = [g for g in graded if g not in OK]
    passed = sum(t["ok"] for t in tests)
    ok_strips = bool(graded) and len(bad) <= MAX_BAD * len(graded)
    ok_test = bool(tests) and passed * 2 > len(tests)
    return {"ok": ok_strips and ok_test,
            "strip_stages": f"{len(graded) - len(bad)} of {len(graded)} stages possible or unusual",
            "grows_like_crop": [str((a or {}).get("grows_like_crop", "")).lower() for a in answers],
            "stage_test": f"passed on {passed} of {len(tests)} strips", "tests": tests,
            "strips": [{"label": s["label"], "plant": s["plant"], "plant_type": s["plant_type"], "answer": a}
                       for s, a in zip(strips, answers)]}


def make_anchor(lib: Path, out: Path) -> dict | None:
    """Helios's own plant of the crop into the review set (helios_anchor.py, Helios environment, no API keys), from
    the build file the plants were grown from. None when the crop has no Helios model or the anchor failed."""
    from agml_agent import helios_tools as ht
    try:
        man = yaml.safe_load((lib / "manifest.yaml").read_text())
        link_dir = (_root() / man["inputs"]["foundation"]["path"]).parent
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return None
    stages = man.get("stages") or {}     # a staged library: the standard at the same ages, and at the last stage
    extra = ["--age", str(max(stages.values())),
             "--stages", ",".join(f"{b}={v}" for b, v in sorted(stages.items()))] if stages else []
    r = subprocess.run([str(ht.HELIOS_PY), str(ht.LIB / "helios_anchor.py"), str(link_dir), str(out), *extra],
                       capture_output=True, text=True, cwd=_root(), env=ht.clean_env(), timeout=1800)
    if r.returncode != 0:
        print("anchor failed: " + (r.stdout + r.stderr)[-500:], file=sys.stderr)
        return None
    f = out / "anchor.json"
    return json.loads(f.read_text()) if f.exists() else None


def not_built_forms(lib: Path) -> set[str]:
    """Forms the build file does not build (recorded in the library's batches as forms_not_built): not drawn on any
    plant, so not part of the blind test."""
    man = lib / "manifest.yaml"
    ids = [b["id"] for b in (yaml.safe_load(man.read_text()) or {}).get("batches") or []] if man.exists() else []
    out = set()
    for i in ids:
        f = lib / "batches" / f"{i}.yaml"
        if f.exists():
            out |= set(((yaml.safe_load(f.read_text()) or {}).get("design") or {}).get("forms_not_built") or [])
    return out


def form_tasks(lib: Path, card: dict, seed: int = 1) -> list[dict]:
    """The blind form test: for each organ with forms, one kept library plant of each form (of the plant type with
    the most forms of that organ), in a seeded order. A form with no plant is listed under missing."""
    import random
    from agml_agent import cards
    pf = lib / "plants.jsonl"
    plants = [json.loads(x) for x in pf.read_text().splitlines() if x.strip()] if pf.exists() else []
    skip = not_built_forms(lib)
    types = list(cards.plant_types(card)) or [None]
    out = []
    for organ in cards.organ_forms(card):
        ptype = max(types, key=lambda t: len(cards.forms_for_type(card, t).get(organ, [])))
        fs = [f for f in cards.forms_for_type(card, ptype).get(organ, []) if f not in skip]
        if len(fs) < 2:
            continue
        rng = random.Random(f"{seed}:{organ}")
        picks, missing = [], []
        for f in fs:
            mine = [p["i"] for p in plants if (ptype is None or p.get("group") == ptype)
                    and (p.get("forms") or {}).get(organ) == f]
            (picks.append((f, rng.choice(mine))) if mine else missing.append(f))
        rng.shuffle(picks)
        out.append({"organ": organ, "plant_type": ptype, "plants": [{"label": str(k + 1), "form": f, "plant": i}
                                                                   for k, (f, i) in enumerate(picks)],
                    "missing": missing})
    return out


def organ_shots(lib: Path, organ: str, ids: list[int], timeout: int = 900) -> dict:
    """{plant id: close-up framed on the form's organ} (views.py organ: the primitives tagged with that card organ,
    or the Helios organs LINK maps to it). A plant whose organ cannot be found has no entry. 22 Dec: shown the main
    organ's close-up (the ear) and whole plants, the reviewer could not tell erect from semi-erect flag leaves, a
    small leaf among many in a side view."""
    from agml_agent import helios_tools as ht
    out = ht._out_dir(str(lib), f"forms_{organ}")
    try:
        ht._views(["organ", "--organ", organ], str(lib), list(ids), out, timeout)
    except Exception:
        return {}
    shots = {i: out / f"organ_{organ}_{ht._plant_tag(i)}.png" for i in ids}
    return {i: f for i, f in shots.items() if f.exists()}


def forms_sheet(lib: Path, task: dict, shots: dict | None = None):
    """The task's plants, numbered: side views in the top row, close-ups of the form's organ below (shots, from
    organ_shots), or of the plant's main organ for a plant whose form organ was not found."""
    from PIL import Image, ImageDraw
    from agml_agent import helios_tools as ht
    W, H, LAB = 300, 420, 20
    ps = task["plants"]
    shots = shots or {}
    sheet = Image.new("RGB", (W * len(ps), LAB + H + W), "white")
    d = ImageDraw.Draw(sheet)
    for k, p in enumerate(ps):
        s = _tight(_open(ht.render_path(str(lib), p["plant"]))); s.thumbnail((W, H))
        sheet.paste(s, (k * W + (W - s.width) // 2, LAB))
        c = _open(shots.get(p["plant"]) or ht.render_path(str(lib), p["plant"], close=True)); c.thumbnail((W, W))
        sheet.paste(c, (k * W + (W - c.width) // 2, LAB + H))
        d.text((k * W + 4, 3), f"plant {p['label']}", fill=(20, 20, 20))
    return sheet


def form_prompt(card: dict, ctx: dict, task: dict, shots: dict | None = None) -> str:
    from agml_agent import cards
    fs = cards.organ_forms(card)[task["organ"]]
    lines = "\n".join(f"- {p['form']}: {(fs.get(p['form']) or {}).get('description', '')}"
                      for p in sorted(task["plants"], key=lambda p: p["form"]))
    organ = cards.slot_label(task["organ"])
    have = sum(1 for p in task["plants"] if p["plant"] in (shots or {}))
    close = (f"close-ups of each plant's {organ}" if have == len(task["plants"])
             else f"close-ups of each plant's {organ} where it was found, else of its main organ" if have
             else "close-ups of each plant's main organ")
    return FORMS.format(**ctx, k=len(task["plants"]), organ=organ, forms=lines, close=close)


def form_score(task: dict, answer: dict) -> dict:
    """How many plants the reviewer matched to their form, and (told the forms) whether each plant's organ matches
    its form's description; an organ's forms pass when more than half are matched blind, no form lacks a plant and
    no plant was judged not to match its description ("partly" passes; a missing second answer fails nothing)."""
    m = (answer or {}).get("match") or {}
    right = sum(str(m.get(p["label"], "")).strip().lower() == p["form"] for p in task["plants"])
    k = len(task["plants"])
    tv = ((answer or {}).get("true_answer") or {}).get("true") or {}
    true = {}
    for p in task["plants"]:
        v = tv.get(p["label"]) if isinstance(tv, dict) else None
        verdict = str((v or {}).get("verdict", "")).strip().lower() if isinstance(v, dict) else ""
        if verdict in TRUE_VERDICTS:
            true[p["label"]] = {"form": p["form"], "verdict": verdict, "why": (v or {}).get("why")}
    unlike = [x["form"] for x in true.values() if x["verdict"] == "no"]
    return {"organ": task["organ"], "plant_type": task["plant_type"], "right": right, "of": k,
            "missing": task["missing"], "true": true, "unlike": unlike,
            "ok": k >= 2 and right * 2 > k and not task["missing"] and not unlike,
            "plants": {p["label"]: {"plant": p["plant"], "form": p["form"], "answer": m.get(p["label"])}
                       for p in task["plants"]}, "why": (answer or {}).get("why"), "error": (answer or {}).get("error"),
            "close_ups": (answer or {}).get("close_ups")}


def look_sheet(set_dir: Path, rows: list[dict]):
    """Side views of the plants a review looked at (not those pushed out of range), at one scale: what the next
    review compares against."""
    from PIL import Image
    labs = [r["label"] for r in rows if r.get("kind") != "test_pushed"][:6]
    if not labs:
        return None
    W, H = 300, 520
    sheet = Image.new("RGB", (W * len(labs), H), "white")
    for k, lab in enumerate(labs):
        s = _open(set_dir / f"{lab}_side.png"); s.thumbnail((W, H))
        sheet.paste(s, (k * W + (W - s.width) // 2, H - s.height))
    return sheet


def _measured(row: dict, units: dict) -> str:
    return "; ".join(f"{t} {v:.3g} {units.get(t, '')}".strip() for t, v in sorted(row["measured"].items())
                     if isinstance(v, (int, float)) and not isinstance(v, bool)) or "(none)"


# ---- the reviewer's own log ----------------------------------------------------------------------------------------

LOG = "logs/reviewer.jsonl"
EARLIER_MAX = 20          # open faults shown in one prompt (the most recent): 22 Dec, with 6 shown the reviewer
# named 109 faults over 13 reviews and found 2 fixed; the rest slid out of view unchecked and came back as new ones
STATUSES = ("fixed", "still there", "cannot tell")


def log_path(lib: Path) -> Path | None:
    """logs/reviewer.jsonl of the run a library or trial belongs to (runs/<id>/...), else None (no log)."""
    root = _root()
    try:
        rel = lib.resolve().relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) >= 2 and parts[0] == "runs":
        return root / "runs" / parts[1] / LOG
    if len(parts) >= 4 and parts[:2] == ("sim", "out") and "runs" in parts:   # a run's renders and views
        k = parts.index("runs")
        return root / "runs" / parts[k + 1] / LOG if len(parts) > k + 1 else None
    return None


def read_log(path: Path | None) -> list[dict]:
    if not path or not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def open_faults(entries: list[dict], crop: str) -> list[dict]:
    """The faults the reviewer named for this crop and has not since found fixed, oldest first."""
    out: dict = {}
    for e in entries:
        if e.get("crop") != crop:
            continue
        for f in e.get("faults") or []:
            out[f["id"]] = f
        for i, text in (e.get("reworded") or {}).items():          # the same fault in newer words
            if int(i) in out:
                out[int(i)] = {**out[int(i)], "problem": text}
        for i in e.get("closed") or []:
            out.pop(i, None)
    return list(out.values())


def last_look(entries: list[dict], crop: str) -> str | None:
    """The side views of this crop's previous review (a path), for the next review to compare against."""
    for e in reversed(entries):
        if e.get("crop") == crop and e.get("look") and Path(e["look"]).exists():
            return e["look"]
    return None


def _short(text: str, n: int = 220) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[:n - 3].rstrip() + "..."


VERDICT_NOTES = {   # the reader's verdict on a fault that stayed open (runs.fault_questions), as the reviewer reads it
    "crop": "the reader checked this against the sources: real plants of this crop look like this ({text}); judge "
            "only what goes beyond that",
    "build": "the reader checked: the crop's card does not cause this",
    "card": "the card was changed for this ({text})",
}


def verdict_note(v: dict | None) -> str:
    """A fault's reader verdict as a note after it ("" without one)."""
    if not v or v.get("verdict") not in VERDICT_NOTES:
        return ""
    return " [" + VERDICT_NOTES[v["verdict"]].format(text=_short(v.get("text", ""), 300)) + "]"


def run_verdicts(lp: Path | None) -> dict[int, dict]:
    """The reader's verdicts on faults, for the run the reviewer's log belongs to (runs/<id>/logs/reviewer.jsonl)."""
    if lp is None:
        return {}
    from agml_agent import runs
    try:
        return runs.fault_verdicts(lp.parent.parent)
    except (OSError, ValueError, KeyError):
        return {}


def earlier_text(faults: list[dict], verdicts: dict[int, dict] | None = None) -> str:
    if not faults:
        return ""
    lines = "\n".join(f"- id {f['id']}"
                      + (f" ({_filed(f)['organ']} / {_filed(f)['aspect']})" if _filed(f) else "")
                      + f": {f['part']}: {_short(f['problem'])}{verdict_note((verdicts or {}).get(f['id']))}"
                      for f in faults[-EARLIER_MAX:])
    return EARLIER.format(faults=lines)


_FILLER = {"and", "or", "of", "the", "a", "on", "in", "at", "to", "view", "views", "side", "above", "top", "close",
           "row", "up", "plan"}


def part_words(part: str) -> set[str]:
    """The words that name a fault's part: lower case, without what is in brackets, view names or plural s
    ("whole-plant habit / leaf arrangement (side view)" -> {whole, plant, habit, leaf, arrangement})."""
    t = re.sub(r"\(.*?(\)|$)", " ", str(part or "").lower())
    words = {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
             for w in re.findall(r"[a-z0-9]+", t)}
    return words - _FILLER


def same_part(a: str, b: str) -> bool:
    """Two fault parts name the same part when at least half their words are shared (Jaccard >= 0.5): the reviewer
    words parts freely, and an exact match merged almost nothing (22 Dec: "whole plant / leaf arrangement" named as
    a new fault six times)."""
    x, y = part_words(a), part_words(b)
    return bool(x and y) and len(x & y) / len(x | y) >= 0.5


def _filed(f: dict) -> dict:
    """A fault's checklist filing, {"organ", "aspect"}, when the reviewer gave both (aspect one of ASPECTS)."""
    o, a = str(f.get("organ") or "").strip().lower(), str(f.get("aspect") or "").strip().lower()
    return {"organ": o, "aspect": a} if o and o != "none" and a in ASPECTS else {}


def same_item(a: dict, b: dict) -> bool:
    """Two faults are one checklist item when both are filed and their organ and aspect agree (25 Dec: matching
    the wording left run 6 with 27 open faults, five of them one complaint about leaves bunched at the base);
    faults without a filing (older logs) fall back to the wording of their parts (same_part)."""
    fa, fb = _filed(a), _filed(b)
    if fa and fb:
        return fa == fb
    return same_part(a.get("part", ""), b.get("part", ""))


def _key(f: dict) -> tuple:
    return (str(f.get("part", "")).strip().lower(), str(f.get("problem", "")).strip().lower())


def _part(f: dict) -> str:
    return str(f.get("part", "")).strip().lower()


def log_entry(entries: list[dict], crop: str, kind: str, library: str, rows: list[dict], answers: list[dict],
              shown: list[dict], verdict: str | None = None, look: str | None = None, compared: bool = True) -> dict:
    """One review in the log: the earlier faults it found fixed (closed: fixed on some plant, still there on none),
    the new faults it named (not on plants pushed out of range on purpose; at most FAULTS_MAX per plant), with ids
    that go on from the log, and how the plants compared with the previous review's (versus). A new fault about the
    same part as an open one is that fault in new words: it rewords the open fault instead of adding one."""
    seen: dict = {}
    for a in answers:
        for x in (a or {}).get("earlier") or []:
            st = str(x.get("status", "")).strip().lower()
            if isinstance(x, dict) and st in STATUSES:
                seen.setdefault(x.get("id"), set()).add(st)
    shown_ids = {f["id"] for f in shown}
    closed = sorted(i for i, st in seen.items() if i in shown_ids and "fixed" in st and "still there" not in st)
    still = sorted(i for i, st in seen.items() if i in shown_ids and "still there" in st)
    still_open = [f for f in open_faults(entries, crop) if f["id"] not in closed]
    known = {_key(f) for f in still_open}
    parts = [(f, f["id"]) for f in still_open if _part(f) or _filed(f)]  # open faults, oldest first
    nxt = 1 + max((f["id"] for e in entries for f in e.get("faults") or []), default=0)
    new, reworded = [], {}
    for r, a in zip(rows, answers):
        if r.get("kind") == "test_pushed":
            continue
        for f in ((a or {}).get("faults") or [])[:FAULTS_MAX]:
            if not isinstance(f, dict) or not f.get("problem") or _key(f) in known:
                continue
            known.add(_key(f))
            same = next((i for p, i in parts if same_item(p, f)), None)
            if same is not None:
                reworded.setdefault(same, f["problem"])
                if same in shown_ids and same not in closed and same not in still:
                    still.append(same)              # named again: it is still there
                continue
            item = {"id": nxt, "part": f.get("part", ""), "problem": f["problem"], "plant": r.get("label"),
                    "plant_type": r.get("plant_type")}
            item.update({k: v for k, v in _filed(f).items()})
            new.append(item)
            if _part(f) or _filed(f):
                parts.append((item, nxt))
            nxt += 1
    still.sort()
    versus = {v: 0 for v in VERSUS}
    for r, a in zip(rows, answers):
        v = str(((a or {}).get("versus_earlier") or {}).get("verdict", "")).strip().lower()
        if r.get("kind") != "test_pushed" and v in versus:
            versus[v] += 1
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "crop": crop, "kind": kind, "library": library,
            "verdict": verdict, "grades": {r["label"]: grade(a or {}) for r, a in zip(rows, answers)
                                                 if r.get("kind") != "coverage"},
            "closed": closed, "still_there": still, "faults": new,
            "reworded": {str(k): v for k, v in reworded.items()},
            "versus": versus if compared and any(versus.values()) else None,
            "look": look}


def write_log(path: Path | None, entry: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def open_faults_text(run: str | Path, crop: str) -> str:
    """For the launcher's hand-off to the builder: the faults still open in the reviewer's log for a crop."""
    run = Path(run) if Path(run).is_absolute() else _root() / run
    entries = read_log(run / LOG)
    names = {e.get("crop") for e in entries if str(e.get("crop", "")).lower().startswith(crop.lower())}
    mine = [e for e in entries if e.get("crop") in names]
    faults = [f for n in names for f in open_faults(entries, n)]
    rounds = [k for k, e in enumerate(mine) if e.get("kind") == "round"]
    since = rounds[-2] + 1 if len(rounds) >= 2 else 0            # since the round before the latest one
    named = {f["id"]: f for e in mine for f in e.get("faults") or []}
    closed = sorted({i for e in mine[since:] for i in e.get("closed") or []})
    from agml_agent import runs
    verdicts = runs.fault_verdicts(run)
    # faults the reader found the card does not cause come first: the builder's to fix (25 Dec)
    build = [f for f in faults if verdicts.get(f["id"], {}).get("verdict") == "build"]
    rest = [f for f in faults if f not in build]
    k = max(0, EARLIER_MAX - len(build))
    shown = build + (rest[-k:] if k else [])
    lines = [f"  open fault {f['id']} (plant {f.get('plant')}, {f.get('plant_type')}): {f['part']}: {_short(f['problem'])}"
             + (" [the reader confirmed the card does not cause this: the build's to fix]"
                if verdicts.get(f["id"], {}).get("verdict") == "build" else
                f" [reader's verdict: {runs.FAULT_VERDICTS[verdicts[f['id']]['verdict']]}]"
                if verdicts.get(f["id"], {}).get("verdict") in runs.FAULT_VERDICTS else "")
             for f in shown]
    if len(faults) > len(shown):
        lines.insert(0, f"  ({len(faults)} open; those the reader found the build's to fix, then the most recent:)")
    if closed:
        lines.append("  found fixed since the previous round: " + "; ".join(
            f"{i} ({named[i]['part']})" if i in named else str(i) for i in closed))
    return "\n".join(lines)


# ---- the round ---------------------------------------------------------------------------------------------------

def make_set(library_dir: Path, out: Path, n: int = PLANTS, tests: int = TESTS, seed: int = 1,
             plants: list[int] | None = None) -> dict:
    """Build the review set with batch.py review-set (Helios environment, an environment without API keys).
    plants: these plant ids (a builder's trial or library plants) instead of a spread."""
    from agml_agent import helios_tools as ht
    pick = ["--plants", ",".join(str(int(i)) for i in plants)] if plants else []
    r = subprocess.run([str(ht.HELIOS_PY), str(ht.LIB / "batch.py"), "review-set", str(library_dir), str(out),
                        "--n", str(n), "--tests", str(tests), "--seed", str(seed), *pick],
                       capture_output=True, text=True, cwd=_root(), env=ht.clean_env(), timeout=3600)
    if r.returncode != 0 or not (out / "set.json").exists():
        raise RuntimeError("review-set failed: " + (r.stdout + r.stderr)[-1500:])
    return json.loads((out / "set.json").read_text())


def verdict(rows: list[dict], plants: list[dict], blind: list[dict], names: list[str]) -> dict:
    """rows: the review set's plants (kind, expect, valid); plants: the reviewer's answer for each, same order."""
    lib = [(r, a) for r, a in zip(rows, plants) if r["kind"] == "library"]
    graded = [(r, a) for r, a in lib if grade(a)]
    bad = [(r, a) for r, a in graded if grade(a) not in OK]
    tests = [(r, a) for r, a in zip(rows, plants) if r["kind"] != "library" and r.get("valid", True)]
    right = [(r, a) for r, a in tests if grade(a) and ((grade(a) in OK) == (r["expect"] == "pass"))]
    need = len(tests) - 1 if len(tests) >= 3 else len(tests)
    b = [a for a in blind if "error" not in a]
    hits = sum(named(a.get("guesses"), names) for a in b)
    ok_named = bool(b) and hits * 2 > len(b)
    ok_lib = bool(graded) and len(bad) <= MAX_BAD * len(graded)
    ok_cal = bool(tests) and len(right) >= need
    counts = {g: sum(grade(a) == g for _, a in lib) for g in GRADES}
    return {"verdict": "PASS" if ok_named and ok_lib and ok_cal else "FAIL",
            "named": f"named in {hits} of {len(b)} blind answers",
            "library_plants": f"{len(graded) - len(bad)} of {len(graded)} library plants possible or unusual "
                       f"({', '.join(f'{v} {k}' for k, v in counts.items() if v)})",
            "hidden_tests": f"{len(right)} of {len(tests)} hidden test plants judged as expected"
                            + (f" (needs {need})" if tests else " (no valid test)"),
            "score": round((len(graded) - len(bad)) / len(graded), 3) if graded else None,
            "calibration": {"right": len(right), "valid": len(tests),
                            "invalid": sum(1 for r in rows if r["kind"] == "test_pushed" and not r.get("valid", True))},
            "guesses": [[g.get("name") if isinstance(g, dict) else g for g in a.get("guesses") or []] for a in b],
            "faults": [{"plant": r["label"], "plant_type": r["plant_type"], "overall": grade(a), "why": a.get("why"),
                        "views": {k: v for k, v in (a.get("views") or {}).items()
                                  if isinstance(v, dict) and str(v.get("grade", "")).lower() not in OK},
                        "faults": (a.get("faults") or [])[:FAULTS_MAX]} for r, a in bad]}


DISAGREE_SHARE = 1 / 3    # a trait faulted on at least this share of a type's reviewed plants (and at least 2)
DIRECTIONS = ("too much", "too little")


def card_range(card: dict, trait: str, ptype: str | None) -> tuple[float, float, str] | None:
    """(min, max, unit) the card gives a trait for a plant type: the type's own rows, else the rows for every type
    (rows for one organ form only are left out: they hold for some plants of the type, not all)."""
    rows = [r for r in card.get("traits") or [] if isinstance(r, dict) and r.get("trait") == trait
            and not r.get("organ_form") and isinstance(r.get("min"), (int, float)) and isinstance(r.get("max"), (int, float))]
    typ = lambda r: r.get("plant_type", r.get("group"))
    own = [r for r in rows if ptype is not None and typ(r) == ptype] or [r for r in rows if not typ(r)]
    if not own:
        return None
    return min(r["min"] for r in own), max(r["max"] for r in own), str(own[0].get("unit") or "")


def card_disagreements(card: dict, rows: list[dict], answers: list[dict]) -> list[dict]:
    """Where the reviewer and the card disagree: a measured trait the reviewer faulted in one direction (too much or
    too little) on at least DISAGREE_SHARE of a plant type's reviewed library plants, and at least 2, while every one
    of those plants measured inside the card's range for its type. Plants that keep to the card still look wrong to
    the reviewer, so the row may describe other plants; the builder cannot fix that, the reader can (22 Dec: the
    reviewer named too many tillers on wheat plants 18-33 tillers, inside a card range of 8-35 taken from an up-to
    sentence). Outside the range it is the builder's fault, and the check already finds it. A harness rule about
    reviews and card rows, not about any crop."""
    lib = [(r, a) for r, a in zip(rows, answers) if r.get("kind", "library") == "library" and grade(a)]
    seen: dict = {}       # (type, trait, direction) -> [(row, problem)]
    for r, a in lib:
        for f in (a.get("faults") or [])[:FAULTS_MAX]:
            if not isinstance(f, dict):
                continue
            t, d = str(f.get("trait") or "").strip(), str(f.get("direction") or "").strip().lower()
            if d not in DIRECTIONS or t not in (r.get("measured") or {}):
                continue
            key = (r.get("plant_type"), t, d, r.get("stage"))      # a staged set: per review stage
            if all(x[0] is not r for x in seen.get(key, [])):
                seen.setdefault(key, []).append((r, str(f.get("problem") or "")))
    out = []
    from agml_agent import cards
    for (ptype, t, d, stage), hits in sorted(seen.items(), key=lambda kv: str(kv[0])):
        n = sum(1 for r, _ in lib if r.get("plant_type") == ptype and r.get("stage") == stage)
        rng = card_range(cards.card_at(card, stage), t, ptype)
        if rng is None or len(hits) < max(2, DISAGREE_SHARE * n):
            continue
        lo, hi, unit = rng
        vals = [r["measured"][t] for r, _ in hits]
        if not all(isinstance(v, (int, float)) and lo <= v <= hi for v in vals):
            continue
        faulted = {id(r) for r, _ in hits}
        others = [r["measured"][t] for r, _ in lib if r.get("plant_type") == ptype and id(r) not in faulted
                  and r.get("stage") == stage and isinstance((r.get("measured") or {}).get(t), (int, float))]
        out.append({"trait": t, "plant_type": ptype, "direction": d, "plants": [r["label"] for r, _ in hits],
                    "of": n, "values": sorted(vals), "others": sorted(others), "range": [lo, hi], "unit": unit,
                    "words": [w for _, w in hits][:3], **({"stage": stage} if stage is not None else {})})
    return out


def disagreement_text(x: dict) -> str:
    """A disagreement as a question for the reader."""
    u = f" {x['unit']}" if x.get("unit") else ""
    fmt = lambda vs: ", ".join(f"{v:.3g}" for v in vs)
    words = "; ".join(f'"{w[:300]}"' for w in x["words"])
    return (f"The reviewer agent named {x['trait']} as {x['direction']} on {len(x['plants'])} of the {x['of']} "
            f"{x['plant_type'] or ''} plants it reviewed" + (f" at BBCH {x['stage']}" if x.get("stage") is not None else "")
            + f", and every one measured inside the card's range "
            f"{x['range'][0]:g}-{x['range'][1]:g}{u}: faulted plants measured {fmt(x['values'])}"
            + (f"; plants not faulted for it measured {fmt(x['others'])}" if x["others"] else "")
            + f". Its words: {words}. Plants that keep to the card still look wrong to it, so the row may describe "
            f"other plants (another context, an up-to extreme, a different kind of plant). The reviewer does not see "
            f"the card's ranges.")


def _setup(library_dir: str) -> tuple[Path, Path, dict, dict]:
    root = _root()
    lib = Path(library_dir) if Path(library_dir).is_absolute() else root / library_dir
    card = _card(lib)
    try:
        from agml_agent import cards
        forms = cards.load_vocab(root / "cards/vocab").forms
    except Exception:
        forms = {}
    return root, lib, card, _context(card, forms)


COVERAGE_TOKENS = 32768   # 26 Dec: the coverage sheet's answer ran out of 16K tokens in reasoning twice (finish: length)


def _asker(complete):
    complete = complete or _openai_complete

    def ask(text, image, *extras, max_tokens: int | None = None):
        content = [{"type": "text", "text": text},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(image)}}]
        for extra in extras:      # the previous review's plants, then the standard plant (each only when there is one)
            if extra is not None:
                content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(extra)}})
        for attempt in range(2):                                   # one retry: an empty answer happens
            try:
                msgs = [{"role": "user", "content": content}]
                out, reasoning = complete(msgs, max_tokens=max_tokens) if max_tokens else complete(msgs)
                a = _parse(out)
                a["reasoning"] = reasoning
                return a
            except Exception as e:                                 # a second bad answer counts as no answer
                if attempt:
                    return {"error": str(e)[:500]}
    return ask


def row_stage_text(r: dict, ctx: dict) -> str:
    """The stage a plant is reviewed at one by one (a library grown through stages), as a line for its prompt."""
    b = int(r["stage"])
    return (f"This plant is shown at growth stage BBCH {b} ({stage_names().get(b, '?')}), {float(r.get('age', 0)):g} "
            f"days after sowing; its measurements are at that stage. Judge it as a {ctx['common_one']} plant at that "
            f"stage: an organ it does not have yet at that stage is not missing.\n")


def _plant_job(ask, sd: Path, rs: dict, ctx: dict, libs: list[str], earlier: str, before: str | None = None,
               votes: int | None = None):
    """before: the previous review's side views (a path), shown as a second image to compare against. votes: answers
    per plant (default PLANT_VOTES), combined by combine(). The standard plant (anchor_sheet), when the set has one,
    is the last image."""
    votes = PLANT_VOTES if votes is None else votes
    prev = _open(Path(before)) if before else None
    std = anchor_sheet(sd)
    views = {x["label"]: x.get("views") or x["label"] for x in rs["plants"]}

    def job(r):
        pool = libs or [x["label"] for x in rs["plants"]]
        if r.get("stage") is not None:     # neighbours at the plant's own review stage, at one scale
            same = [x["label"] for x in rs["plants"] if x.get("stage") == r["stage"] and x["label"] in pool]
            pool = same if len(same) > 1 else pool
        others = [x for x in pool if x != r["label"]] or [r["label"]]
        k = pool.index(r["label"]) if r["label"] in pool else 0
        nb = [views[others[k % len(others)]], views[others[(k + 1) % len(others)]]]
        # graded fresh (25 Dec): the grade's prompt has no earlier faults and no earlier plants; graded with its
        # open-fault list, run 6's fix-4 plants got 0 of 12, fresh 8-11 of 12. The history is a separate question.
        c = dict(ctx)
        if r.get("stage") is not None:
            c["stage_text"] = row_stage_text(r, ctx)
        text = PLANT.format(label=r["label"], measured=_measured(r, rs.get("units") or {}), earlier="",
                            forms=forms_text(r, ctx), compare="", compare_field="",
                            anchor=ANCHOR.format(**ctx) if std else "", anchor_field=ANCHOR_FIELD if std else "",
                            faults_max=FAULTS_MAX, **{k: v for k, v in c.items() if k != "label"})
        sheet = plant_sheet(sd, views[r["label"]], nb, r["label"])

        def one():
            a = ask(text, sheet, None, std)
            if "error" not in a and grade(a) is None:      # an answer without its overall grade: ask once more
                b = ask(text, sheet, None, std)
                a = b if grade(b) or "error" in b else {**a, "error": "no overall grade in two answers"}
            return a
        out = combine([one() for _ in range(max(1, votes))])
        if earlier or prev:                                 # what changed: earlier faults' status, against before
            h = ask(HISTORY.format(label=r["label"], earlier=earlier, compare=COMPARE.format(**ctx) if prev else "",
                                   compare_field=COMPARE_FIELD if prev else "", **ctx), sheet, prev, None)
            if "error" not in h:
                out = {**out, "earlier": h.get("earlier") or [],
                       **({"versus_earlier": h["versus_earlier"]} if h.get("versus_earlier") else {})}
        return out
    return job


WORST = {"glance": ("yes", "partly", "no"), "versus": ("better", "same", "worse")}


def combine(answers: list[dict]) -> dict:
    """Several answers about one plant as one: the worst grade (a plant passes only if every answer passes it), with
    that answer's reasons and faults; the worst glance and comparison; every answer's earlier-fault statuses (a
    fault closes only if no answer finds it still there). votes: each answer's grade."""
    if len(answers) == 1:
        return answers[0]
    graded = [a for a in answers if grade(a)]
    if not graded:
        return {**answers[0], "votes": [None] * len(answers)}
    worst = max(graded, key=lambda a: GRADES.index(grade(a)))
    out = dict(worst)
    out["votes"] = [grade(a) for a in answers]
    gl = [str(a.get("glance", "")).strip().lower() for a in graded]
    gl = [g for g in gl if g in WORST["glance"]]
    if gl:
        out["glance"] = max(gl, key=WORST["glance"].index)
    vs = [a.get("versus_earlier") for a in graded if isinstance(a.get("versus_earlier"), dict)
          and str(a["versus_earlier"].get("verdict", "")).strip().lower() in WORST["versus"]]
    if vs:
        out["versus_earlier"] = max(vs, key=lambda v: WORST["versus"].index(str(v["verdict"]).strip().lower()))
    st = [a.get("versus_standard") for a in graded if isinstance(a.get("versus_standard"), dict)
          and str(a["versus_standard"].get("verdict", "")).strip().lower() in WORST["versus"]]
    if st:
        out["versus_standard"] = max(st, key=lambda v: WORST["versus"].index(str(v["verdict"]).strip().lower()))
    out["earlier"] = [x for a in graded for x in (a.get("earlier") or []) if isinstance(x, dict)]
    return out


def _save_look(sd: Path, rows: list[dict]) -> str | None:
    im = look_sheet(sd, rows)
    if im is None:
        return None
    im.save(sd / "look.png")
    return str(sd / "look.png")


def review(library_dir: str, votes: int = VOTES, n: int = PLANTS, tests: int = TESTS, seed: int = 1,
           complete=None, set_dir: str | None = None, workers: int = 4, log: Path | None | bool = True) -> dict:
    """One review round of a library. complete(messages) -> (text, reasoning) is the model call (tests pass a fake);
    by default an OpenAI-compatible call from the REVIEWER_* environment. set_dir: an existing review set (else one
    is built under sim/out/review/). log: the reviewer's own log (True: the run's logs/reviewer.jsonl; False: none)."""
    root, lib, card, ctx = _setup(library_dir)
    lp = log_path(lib) if log is True else (log or None)
    entries = read_log(lp)
    shown = open_faults(entries, ctx["name"])[-EARLIER_MAX:]
    if set_dir:
        sd = Path(set_dir)
        rs = json.loads((sd / "set.json").read_text())
    else:
        rel = lib.resolve().relative_to(root) if lib.resolve().is_relative_to(root) else Path(lib.name)
        sd = root / "sim/out/review" / rel / time.strftime("%Y%m%d-%H%M%S")
        rs = make_set(lib, sd, n, tests, seed)
    anchor = _anchor(lib, sd)
    rows = rs["plants"]
    ask = _asker(complete)
    libs = [r["label"] for r in rows if r["kind"] == "library"]
    before = last_look(entries, ctx["name"])
    plant_job = _plant_job(ask, sd, rs, ctx, libs, earlier_text(shown, run_verdicts(lp)), before)

    six = libs[:6]
    ftasks = [t for t in form_tasks(lib, card, seed) if len(t["plants"]) >= 2 or t["missing"]]
    cover = coverage_on(card, rows)
    strips, ages = rs.get("strips") or [], rs.get("stages") or {}
    std_strip = strip_sheet(sd, {}, "anchor", anchor) if (anchor or {}).get("stages") else None
    stests = [stage_test_task(x, seed) for x in strips]
    jobs = ([("plant", r) for r in rows] + [("blind", None)] * votes + [("missing", None)]
            + [("forms", t) for t in ftasks] + ([("coverage", None)] if cover else [])
            + [("strip", x) for x in strips] + [("stage_test", (x, t)) for x, t in zip(strips, stests)])
    def run(job):
        kind, r = job
        if kind == "plant":
            return plant_job(r)
        if kind == "strip":       # 28 Dec: one plant at every stage, against the standard at the same ages
            return ask(strip_prompt(ctx, r, ages, std_strip is not None), strip_sheet(sd, r), std_strip)
        if kind == "stage_test":
            x, t = r
            return ask(stage_test_prompt(ctx, t, sorted(int(b) for b in ages)), stage_test_sheet(sd, x, t))
        if kind == "blind":
            return ask(BLIND, group_sheet(sd, six))
        if kind == "coverage":    # 26 Dec: the library's types and forms side by side, judged as a whole
            im = coverage_sheet(sd, card, rows, rs.get("units"))
            im.save(sd / "coverage.png")
            return ask(coverage_prompt(card, ctx, rows), im, max_tokens=COVERAGE_TOKENS)
        if kind == "forms":
            if len(r["plants"]) < 2:
                return {}
            from agml_agent import cards
            shots = organ_shots(lib, cards.slot_organ(r["organ"]), [p["plant"] for p in r["plants"]])
            sheet = forms_sheet(lib, r, shots)
            a = ask(form_prompt(card, ctx, r, shots), sheet)
            a["true_answer"] = ask(form_true_prompt(card, ctx, r, shots), sheet)   # after the blind match: told now
            return {**a, "close_ups": "organ" if len(shots) == len(r["plants"]) else
                    f"organ for {len(shots)} of {len(r['plants'])}, main organ for the rest" if shots else "main organ"}
        return ask(MISSING.format(**ctx), group_sheet(sd, six))
    with ThreadPoolExecutor(workers) as ex:
        answers = list(ex.map(run, jobs))
    plants = answers[:len(rows)]
    blind = answers[len(rows):len(rows) + votes]
    missing = answers[len(rows) + votes]
    out = verdict(rows, plants, blind, names_of(card))
    if ftasks:
        out["forms"] = [form_score(t, a) for t, a in zip(ftasks, answers[len(rows) + votes + 1:])]
        if not all(f["ok"] for f in out["forms"]):
            out["verdict"] = "FAIL"
    cov_rows, cov_answers = [], []
    if strips:
        k = len(answers) - 2 * len(strips)
        s_answers, t_answers = answers[k:k + len(strips)], answers[k + len(strips):]
        out["stages"] = stage_verdict(strips, s_answers, [stage_test_score(t, a) for t, a in zip(stests, t_answers)])
        if not out["stages"]["ok"]:
            out["verdict"] = "FAIL"
        for x, a in zip(strips, s_answers):     # a strip's faults go on the checklist like a plant's
            cov_rows.append({"label": x["label"], "kind": "strip", "plant_type": x["plant_type"]})
            cov_answers.append(a)
    for f in out.get("forms") or []:       # a form unlike its description goes on the checklist
        if f.get("unlike"):
            cov_rows.append({"label": "forms", "kind": "coverage", "plant_type": f.get("plant_type")})
            cov_answers.append({"faults": form_true_faults(f)})
    if cover:
        out["coverage"] = {**coverage_score(answers[len(answers) - 2 * len(strips) - 1], coverage_unshown(card, rows)),
                           "sheet": str(sd / "coverage.png")}
        if out["coverage"]["ok"] is False:
            out["verdict"] = "FAIL"
        # its faults go on the reviewer's checklist like a plant's (filed under the plant they are clearest on)
        cov_rows.append({"label": "coverage", "kind": "coverage", "plant_type": None})
        cov_answers.append({"faults": out["coverage"]["faults"]})
    out["card_disagreements"] = card_disagreements(card, rows, plants)
    entry = log_entry(entries, ctx["name"], "round", str(library_dir), rows + cov_rows, plants + cov_answers, shown,
                      out["verdict"], _save_look(sd, rows), compared=before is not None)
    write_log(lp, entry)
    out.update({"library": str(library_dir), "crop": ctx["name"], "set": str(sd), "names": names_of(card),
                "model": os.environ.get("REVIEWER_MODEL") or os.environ.get("JUDGE_MODEL") or "deepseek-flash",
                "missing": (missing or {}).get("missing") or [],
                "plants": [{**{k: r[k] for k in ("label", "kind", "expect", "plant", "plant_type") if k in r},
                            **({"pushed": r["pushed"], "valid": r.get("valid")} if r.get("pushed") else {}),
                            "answer": a} for r, a in zip(rows, plants)],
                "earlier": {"shown": shown, "closed": entry["closed"], "still_there": entry["still_there"]},
                "versus_earlier": entry["versus"], "compared_with": before,
                "open_faults": open_faults(entries + [entry], ctx["name"]),
                "anchor": anchor, "versus_standard": _versus_standard(plants, rows),
                "blind": blind, "prompts": {"plant": PLANT, "blind": BLIND, "missing": MISSING, "anchor": ANCHOR, "forms": FORMS,
                            "forms_true": FORMS_TRUE, "coverage": COVERAGE,
                            **({"strip": STRIP, "stage_test": STAGE_TEST} if strips else {})}})
    return out


def _anchor(lib: Path, sd: Path) -> dict | None:
    """The standard plant of the set: the one already in it (anchor.json), else built when REVIEW_ANCHOR=1."""
    if (sd / "anchor.json").exists():
        return json.loads((sd / "anchor.json").read_text())
    return make_anchor(lib, sd) if anchor_on() else None


def _versus_standard(answers: list[dict], rows: list[dict]) -> dict | None:
    """Library plants against the standard: how many better, same, worse (None without a standard)."""
    vs = [str(((a or {}).get("versus_standard") or {}).get("verdict", "")).strip().lower()
          for a, r in zip(answers, rows) if r.get("kind", "library") == "library"]
    c = {k: vs.count(k) for k in VERSUS}
    return c if any(c.values()) else None


TRIAL_MAX = 4


def review_plants(library_dir: str, plants: list[int] | None = None, complete=None, workers: int = 4,
                  log: Path | None | bool = True) -> dict:
    """The builder's call (plant_review): the reviewer looks at up to TRIAL_MAX plants of a trial or a library, each
    alone at every scale, as in a round but without hidden tests or blind naming, and says what it sees, including
    whether its earlier faults are fixed. Logged in the reviewer's own log as a trial review."""
    root, lib, card, ctx = _setup(library_dir)
    lp = log_path(lib) if log is True else (log or None)
    entries = read_log(lp)
    shown = open_faults(entries, ctx["name"])[-EARLIER_MAX:]
    ids = [int(i) for i in (plants or [])][:TRIAL_MAX]
    rel = lib.resolve().relative_to(root) if lib.resolve().is_relative_to(root) else Path(lib.name)
    sd = root / "sim/out/review" / rel / ("trial-" + time.strftime("%Y%m%d-%H%M%S"))
    rs = make_set(lib, sd, n=len(ids) or 2, tests=0, plants=ids or None)
    anchor = _anchor(lib, sd)
    rows = rs["plants"]
    before = last_look(entries, ctx["name"])
    job = _plant_job(_asker(complete), sd, rs, ctx, [r["label"] for r in rows], earlier_text(shown, run_verdicts(lp)), before)
    with ThreadPoolExecutor(workers) as ex:
        answers = list(ex.map(job, rows))
    entry = log_entry(entries, ctx["name"], "trial", str(library_dir), rows, answers, shown, look=_save_look(sd, rows),
                      compared=before is not None)
    write_log(lp, entry)
    by_id = {f["id"]: f for f in shown}
    return {"crop": ctx["name"], "set": str(sd),
            "plants": [{"plant": r["plant"], "plant_type": r.get("plant_type"), "label": r["label"],
                        "overall": grade(a), "glance": a.get("glance"), "why": a.get("why"), "error": a.get("error"),
                        "versus_earlier": a.get("versus_earlier"), "versus_standard": a.get("versus_standard"),
                        "views": {k: v for k, v in (a.get("views") or {}).items() if isinstance(v, dict)},
                        "faults": a.get("faults") or []} for r, a in zip(rows, answers)],
            "earlier_faults": [{**by_id[i], "status": "fixed"} for i in entry["closed"]]
                              + [{**by_id[i], "status": "still there"} for i in entry["still_there"]],
            "versus_earlier": entry["versus"], "anchor": anchor,
            "versus_standard": _versus_standard(answers, [dict(r, kind="library") for r in rows]),
            "open_faults": open_faults(entries + [entry], ctx["name"])}


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"REVIEWER_{name}") or os.environ.get(f"JUDGE_{name}") or default


def _openai_complete(msgs, max_tokens: int = 16384):
    from openai import OpenAI
    key = _env("API_KEY")
    if not key:
        raise RuntimeError("REVIEWER_API_KEY is not set")
    c = OpenAI(base_url=_env("BASE_URL", "https://api.deepseek.com"), api_key=key, timeout=600)
    r = c.chat.completions.create(model=_env("MODEL", "deepseek-flash"), messages=msgs,
                                  max_tokens=max_tokens, response_format={"type": "json_object"})
    m = r.choices[0].message
    usage = getattr(r, "usage", None)
    if usage is not None:
        u = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        USAGE.append(u)
        record_cost(u)
    return m.content or "", getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content")


USAGE: list = []


def usage_cost(u: dict, prices: str | None) -> float | None:
    """USD for one call from its token usage and prices "cached,uncached,output" per million tokens (the launcher's
    PRICES); DeepSeek reports cache hits and misses, other servers prompt tokens only (counted uncached)."""
    if not prices:
        return None
    c, un, o = (float(x) for x in str(prices).split(","))
    hit, miss = u.get("prompt_cache_hit_tokens"), u.get("prompt_cache_miss_tokens")
    if hit is None and miss is None:
        hit, miss = 0, u.get("prompt_tokens") or 0
    return round(((hit or 0) * c + (miss or 0) * un + (u.get("completion_tokens") or 0) * o) / 1e6, 6)


def record_cost(u: dict) -> None:
    """One reviewer call in the run's cost ledger (REVIEWER_COST_LOG, set by the launcher), so the reviewer's spend
    counts in the run's BUDGET (28 Dec; before, it was paid outside it: run 12's reviews cost about $3.9 on a $9
    budget). Prices: REVIEWER_PRICES, else PRICES. Several threads write at once: one line per call, appended."""
    path = os.environ.get("REVIEWER_COST_LOG")
    if not path:
        return
    line = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": _env("MODEL", "deepseek-flash"),
                       "usage": {k: v for k, v in u.items() if isinstance(v, (int, float))},
                       "cost_usd": usage_cost(u, os.environ.get("REVIEWER_PRICES") or os.environ.get("PRICES"))})
    with _COST_LOCK, open(path, "a") as f:
        f.write(line + "\n")


import threading  # noqa: E402
_COST_LOCK = threading.Lock()


def short(out: dict) -> str:
    """The review for a person and for the builder's fix session."""
    lines = [f"reviewer ({out['model']}): {out['verdict']}: {out['named']}; {out['library_plants']}; {out['hidden_tests']}",
             f"  blind guesses: {'; '.join(', '.join(map(str, g)) for g in out['guesses'])}"]
    for f in out["faults"]:
        lines.append(f"  plant {f['plant']} ({f['plant_type']}) {f['overall']}: {f['why']}")
        for v, g in f["views"].items():
            lines.append(f"    {v}: {g.get('grade')}: {g.get('why')}")
        for x in f["faults"][:FAULTS_MAX]:
            lines.append(f"    fault: {x.get('part')}: {x.get('problem')}")
    lib = [p for p in out["plants"] if p["kind"] == "library"]
    if lib:                  # every reviewed plant by its number, so the builder can compare those that pass with those that do not
        by = {}
        for p in lib:
            by.setdefault(grade(p["answer"]) or "no answer", []).append(f"{p['plant']} ({p['plant_type']})")
        lines.append("  every library plant reviewed, by grade (numbers as in the library's plants.jsonl): "
                     + "; ".join(f"{g}: {', '.join(v)}" for g, v in sorted(by.items())))
    wrong_tests = [p for p in out["plants"] if p["kind"] != "library" and p.get("valid", True)
                   and grade(p["answer"]) and ((grade(p["answer"]) in OK) != (p["expect"] == "pass"))]
    for p in wrong_tests:
        lines.append(f"  hidden test {p['label']} ({p['kind']}{', ' + p['pushed'] + ' pushed' if p.get('pushed') else ''}) "
                     f"graded {grade(p['answer'])}, expected to {p['expect']}")
    if out.get("anchor"):
        v = out.get("versus_standard") or {}
        lines.append(f"  standard plant: Helios's {out['anchor'].get('model')} model unchanged "
                     f"({out['anchor'].get('build_parameters') or 'defaults'}); library plants against it: "
                     f"{v.get('better', 0)} better, {v.get('same', 0)} the same, {v.get('worse', 0)} worse")
    if out.get("versus_earlier"):
        v = out["versus_earlier"]
        lines.append(f"  compared with the previous review's plants: {v['better']} better, {v['same']} the same, "
                     f"{v['worse']} worse")
    e = out.get("earlier") or {}
    by_id = {f["id"]: f for f in e.get("shown") or []}
    for i in e.get("still_there") or []:
        lines.append(f"  earlier fault {i} still there: {by_id[i]['part']}: {by_id[i]['problem']}")
    for i in e.get("closed") or []:
        lines.append(f"  earlier fault {i} fixed: {by_id[i]['part']}: {by_id[i]['problem']}")
    if out.get("open_faults"):
        lines.append(f"  open faults (the reviewer's log, {len(out['open_faults'])}): "
                     + "; ".join(f"{f['id']} {f['part']}: {f['problem']}" for f in out["open_faults"][-EARLIER_MAX:]))
    for f in out.get("forms") or []:
        lines.append(f"  organ forms, {f['organ']} ({f['plant_type']}): {'PASS' if f['ok'] else 'FAIL'}: the reviewer "
                     f"told {f['right']} of {f['of']} forms apart blind"
                     + (f"; no library plant of {', '.join(f['missing'])}" if f["missing"] else "")
                     + "; " + ", ".join(f"plant {v['plant']} is {v['form']}, seen as {v['answer'] or 'no answer'}"
                                        for v in f["plants"].values())
                     + (f" ({f['why']})" if f.get("why") else "")
                     + "".join(f"; told the forms, plant {lab} ({x['form']}) matches its description: "
                               f"{x['verdict']}" + (f" ({x['why']})" if x.get("why") else "")
                               for lab, x in (f.get("true") or {}).items()))
    cv = out.get("coverage")
    if cv:
        lines.append(f"  plant types and organ forms together ({cv.get('sheet')}): "
                     f"{'PASS' if cv['ok'] else 'FAIL' if cv['ok'] is False else 'not judged'}: "
                     + ", ".join(f"type {k} {v}" for k, v in cv["types"].items()) + "; "
                     + ", ".join(f"form {k} {v}" for k, v in cv["forms"].items())
                     + "".join(f"; {k}: {w}" for k, w in (cv.get("why") or {}).items() if w)
                     + "".join(f"; fault: {f.get('part')}: {f.get('problem')}" for f in cv.get("faults") or [])
                     + (f"; no plant, not graded: {', '.join(cv['not_shown'])}" if cv.get("not_shown") else "")
                     + (f"; no answer ({cv['error']})" if cv.get("error") else ""))
    st = out.get("stages")
    if st:                    # 28 Dec: plants shown at every stage, and the blind stage test
        lines.append(f"  growth stages: {'PASS' if st['ok'] else 'FAIL'}: {st['strip_stages']}; grows like the crop: "
                     f"{', '.join(g or 'no answer' for g in st['grows_like_crop'])}; blind stage test {st['stage_test']}")
        for x in st["strips"]:
            a = x["answer"] or {}
            bad = {b: g for b, g in (a.get("stages") or {}).items()
                   if isinstance(g, dict) and str(g.get("grade", "")).lower() not in OK}
            lines.append(f"    strip {x['label']} (plant {x['plant']}, {x['plant_type']}): {a.get('why') or a.get('error')}"
                         + "".join(f"; BBCH {b} {g.get('grade')}: {g.get('why')}" for b, g in bad.items())
                         + "".join(f"; fault (BBCH {f.get('stage')}): {f.get('part')}: {f.get('problem')}"
                                   for f in (a.get("faults") or [])[:FAULTS_MAX] if isinstance(f, dict)))
        for t in st["tests"]:
            lines.append(f"    stage test {t['strip']}: {t['near']}: "
                         + ", ".join(f"BBCH {g['stage']} seen as {g['guess']}" for g in t["guesses"]))
    if out["missing"]:
        lines.append("  what is missing: " + "; ".join(f"{m.get('part')}: {m.get('what')} ({m.get('importance')})"
                                                      for m in out["missing"][:5]))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library_dir")
    p.add_argument("--out", default=None, help="write the full review (every answer) as JSON here")
    p.add_argument("--votes", type=int, default=VOTES)
    p.add_argument("--plants", type=int, default=PLANTS)
    p.add_argument("--tests", type=int, default=TESTS)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--set", default=None, help="an existing review set (set.json and views) instead of a new one")
    a = p.parse_args()
    try:
        out = review(a.library_dir, a.votes, a.plants, a.tests, a.seed, set_dir=a.set)
    except RuntimeError as e:   # no review set: e.g. the build file changed after the last batch (nothing current)
        why = str(e).replace("review-set failed: ", "").strip().splitlines()[-1]
        out = {"verdict": "FAIL", "library": a.library_dir, "plants": [], "not_reviewed": why}
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"reviewer: nothing reviewed: {why}")
        sys.exit(1)
    out["usage"] = USAGE
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(short(out))
    sys.exit(0 if out["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
