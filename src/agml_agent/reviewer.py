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
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

VOTES = 3
PLANTS = 6
TESTS = 3
GRADES = ("possible", "unusual", "doubtful", "wrong")
OK = {"possible", "unusual"}
MAX_BAD = 1 / 3          # share of library plants that may be doubtful or wrong
VIEWS = ("side", "above", "row", "close")
PANEL = 420

BLIND = """These are six simulated 3D plants of one crop: side views in the top row, close-ups of each plant's main
organ below. The rendering is simple untextured geometry. What crop plant is it? Judge from the structure: habit,
stem, leaf shape and arrangement, inflorescence and fruit.
Answer with JSON only: {"guesses": [{"name": "common name (Genus species)", "confidence": 0-1}, ... three],
"why": "one sentence"}"""

PLANT = """You are an agronomist who knows {common} ({name}) in the field. You are reviewing one simulated 3D plant
before it goes into a library used to train vision models. You are not told how it was made. Rendering is simple
flat-coloured geometry: do not mark down missing texture, veins or surface detail; judge shape, number, size,
position and how the parts are held.

The image has four views of plant {label}: 1 the whole plant from the side; 2 from above; 3 in a row, the middle
plant, with two neighbours from the same library on either side (same scale); 4 a close-up of its main organ.
Its measurements: {measured}

The crop, growth form {form}: {form_text}
How the crop's card describes it:
{shapes}
Architecture (organ, what it is attached to, where, which way it points):
{rows}

Grade each view and the plant as a whole: "possible" (a real {common_one} plant could look like this), "unusual"
(real, but rare), "doubtful" (probably not a real one), "wrong" (no real one looks like this). Say why, concretely.
Answer with JSON only:
{{"views": {{"side": {{"grade": "...", "why": "..."}}, "above": {{...}}, "row": {{...}}, "close": {{...}}}},
  "overall": "possible | unusual | doubtful | wrong", "why": "one or two sentences",
  "faults": [{{"part": "...", "problem": "what is wrong, concretely"}}]}}"""

MISSING = """You are an agronomist who knows {common} ({name}) in the field. These are six simulated 3D plants of a
library meant to show {common_one} as grown (side views in the top row, close-ups of the main organ below; simple
untextured geometry). What is missing from these plants, or wrong with them, that an expert would notice first?
Think about parts, numbers, sizes, positions and how parts are held, not rendering or texture.
Answer with JSON only: {{"missing": [{{"part": "...", "what": "...", "importance": "high | medium | low"}}, ... up to
five, most important first]}}"""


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
            "shapes": "\n".join(shapes) or "- (no shape sentences)", "rows": "\n".join(rows) or "- (none)"}


def _parse(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").split("\n", 1)[1] if "\n" in t else t
    a, b = t.find("{"), t.rfind("}")
    return json.loads(t[a:b + 1])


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


def plant_sheet(set_dir: Path, label: str, neighbours: list[str]):
    """Four labelled panels: side, above, in a row (neighbours on either side, same scale), close-up."""
    from PIL import Image, ImageDraw
    side = _open(set_dir / f"{label}_side.png")
    row_imgs = [_open(set_dir / f"{n}_side.png") for n in (neighbours[0], label, neighbours[1])]
    w, h = row_imgs[1].size
    row = Image.new("RGB", (3 * w, h), "white")
    for k, im in enumerate(row_imgs):
        row.paste(im.resize((w, h)), (k * w, 0))
    panels = [("1 side", side), ("2 from above", _open(set_dir / f"{label}_top.png")),
              ("3 in a row (the middle plant)", row), ("4 close-up of the main organ", _open(set_dir / f"{label}_close.png"))]
    LAB = 20
    sheet = Image.new("RGB", (2 * PANEL, 2 * (PANEL + LAB)), "white")
    d = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(panels):
        im = im.copy(); im.thumbnail((PANEL, PANEL))
        x, y = (k % 2) * PANEL, (k // 2) * (PANEL + LAB)
        sheet.paste(im, (x + (PANEL - im.width) // 2, y + LAB))
        d.text((x + 4, y + 3), f"plant {label}: {title}", fill=(20, 20, 20))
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


def _measured(row: dict, units: dict) -> str:
    return "; ".join(f"{t} {v:.3g} {units.get(t, '')}".strip() for t, v in sorted(row["measured"].items())
                     if isinstance(v, (int, float)) and not isinstance(v, bool)) or "(none)"


# ---- the round ---------------------------------------------------------------------------------------------------

def make_set(library_dir: Path, out: Path, n: int = PLANTS, tests: int = TESTS, seed: int = 1) -> dict:
    """Build the review set with batch.py review-set (Helios environment, an environment without API keys)."""
    from agml_agent import helios_tools as ht
    r = subprocess.run([str(ht.HELIOS_PY), str(ht.LIB / "batch.py"), "review-set", str(library_dir), str(out),
                        "--n", str(n), "--tests", str(tests), "--seed", str(seed)],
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
                        "faults": a.get("faults") or []} for r, a in bad]}


def review(library_dir: str, votes: int = VOTES, n: int = PLANTS, tests: int = TESTS, seed: int = 1,
           complete=None, set_dir: str | None = None, workers: int = 4) -> dict:
    """One review round of a library. complete(messages) -> (text, reasoning) is the model call (tests pass a fake);
    by default an OpenAI-compatible call from the REVIEWER_* environment. set_dir: an existing review set (else one
    is built under sim/out/review/)."""
    root = _root()
    lib = Path(library_dir) if Path(library_dir).is_absolute() else root / library_dir
    card = _card(lib)
    try:
        from agml_agent import cards
        forms = cards.load_vocab(root / "cards/vocab").forms
    except Exception:
        forms = {}
    ctx = _context(card, forms)
    if set_dir:
        sd = Path(set_dir)
        rs = json.loads((sd / "set.json").read_text())
    else:
        rel = lib.resolve().relative_to(root) if lib.resolve().is_relative_to(root) else Path(lib.name)
        sd = root / "sim/out/review" / rel / time.strftime("%Y%m%d-%H%M%S")
        rs = make_set(lib, sd, n, tests, seed)
    rows = rs["plants"]
    complete = complete or _openai_complete
    libs = [r["label"] for r in rows if r["kind"] == "library"]

    def ask(text, image):
        for attempt in range(2):                                   # one retry: an empty answer happens
            try:
                out, reasoning = complete([{"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(image)}}]}])
                a = _parse(out)
                a["reasoning"] = reasoning
                return a
            except Exception as e:                                 # a second bad answer counts as no answer
                if attempt:
                    return {"error": str(e)[:500]}

    def plant_job(r):
        others = [x for x in libs if x != r["label"]] or [r["label"]]
        k = libs.index(r["label"]) if r["label"] in libs else 0
        nb = [others[k % len(others)], others[(k + 1) % len(others)]]
        text = PLANT.format(label=r["label"], measured=_measured(r, rs.get("units") or {}), **ctx)
        return ask(text, plant_sheet(sd, r["label"], nb))

    six = libs[:6]
    jobs = [("plant", r) for r in rows] + [("blind", None)] * votes + [("missing", None)]
    def run(job):
        kind, r = job
        if kind == "plant":
            return plant_job(r)
        if kind == "blind":
            return ask(BLIND, group_sheet(sd, six))
        return ask(MISSING.format(**ctx), group_sheet(sd, six))
    with ThreadPoolExecutor(workers) as ex:
        answers = list(ex.map(run, jobs))
    plants = answers[:len(rows)]
    blind = answers[len(rows):len(rows) + votes]
    missing = answers[-1]
    out = verdict(rows, plants, blind, names_of(card))
    out.update({"library": str(library_dir), "crop": ctx["name"], "set": str(sd), "names": names_of(card),
                "model": os.environ.get("REVIEWER_MODEL") or os.environ.get("JUDGE_MODEL") or "deepseek-flash",
                "missing": (missing or {}).get("missing") or [],
                "plants": [{**{k: r[k] for k in ("label", "kind", "expect", "plant", "plant_type") if k in r},
                            **({"pushed": r["pushed"], "valid": r.get("valid")} if r.get("pushed") else {}),
                            "answer": a} for r, a in zip(rows, plants)],
                "blind": blind, "prompts": {"plant": PLANT, "blind": BLIND, "missing": MISSING}})
    return out


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"REVIEWER_{name}") or os.environ.get(f"JUDGE_{name}") or default


def _openai_complete(msgs):
    from openai import OpenAI
    key = _env("API_KEY")
    if not key:
        raise RuntimeError("REVIEWER_API_KEY is not set")
    c = OpenAI(base_url=_env("BASE_URL", "https://api.deepseek.com"), api_key=key, timeout=600)
    r = c.chat.completions.create(model=_env("MODEL", "deepseek-flash"), messages=msgs,
                                  max_tokens=16384, response_format={"type": "json_object"})
    m = r.choices[0].message
    usage = getattr(r, "usage", None)
    if usage is not None:
        USAGE.append(usage.model_dump() if hasattr(usage, "model_dump") else dict(usage))
    return m.content or "", getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content")


USAGE: list = []


def short(out: dict) -> str:
    """The review for a person and for the builder's fix session."""
    lines = [f"reviewer ({out['model']}): {out['verdict']}: {out['named']}; {out['library_plants']}; {out['hidden_tests']}",
             f"  blind guesses: {'; '.join(', '.join(map(str, g)) for g in out['guesses'])}"]
    for f in out["faults"]:
        lines.append(f"  plant {f['plant']} ({f['plant_type']}) {f['overall']}: {f['why']}")
        for v, g in f["views"].items():
            lines.append(f"    {v}: {g.get('grade')}: {g.get('why')}")
        for x in f["faults"][:4]:
            lines.append(f"    fault: {x.get('part')}: {x.get('problem')}")
    wrong_tests = [p for p in out["plants"] if p["kind"] != "library" and p.get("valid", True)
                   and grade(p["answer"]) and ((grade(p["answer"]) in OK) != (p["expect"] == "pass"))]
    for p in wrong_tests:
        lines.append(f"  hidden test {p['label']} ({p['kind']}{', ' + p['pushed'] + ' pushed' if p.get('pushed') else ''}) "
                     f"graded {grade(p['answer'])}, expected to {p['expect']}")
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
    out = review(a.library_dir, a.votes, a.plants, a.tests, a.seed, set_dir=a.set)
    out["usage"] = USAGE
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(short(out))
    sys.exit(0 if out["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
