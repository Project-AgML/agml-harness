"""The Helios map: what the builder agent learned about Helios for one crop, before it builds (the study session).

memory/sim/<genus_species>/helios_map.yaml, next to the build file it is for. The builder writes it in the study
session from the Helios source (helios_source_search, helios_source_read) and the card; the launcher gives it in full
to every later builder session, so grow and fix spend their turns building instead of reading Helios again. Every
claim about Helios cites the line of source it comes from, and the check below opens that line: the map is a record
of what the builder believed Helios can do, tied to the Helios source of the run (run.yaml: helios_src).

    crop: Triticum aestivum
    card: cards/crops/poaceae/triticum_aestivum.yaml
    helios_model: wheat             # the plant model in Helios's library this build starts from, or none
    summary: >-
      what Helios's model of this crop grows, in a few sentences
    organs:                         # every organ on the card
      leaf: {helios: drawn, how: "one blade per phytomer, ...", source: "plugins/plantarchitecture/src/PlantLibrary.cpp:812"}
      leaf_sheath: {helios: not_drawn, how: "the internode tube runs up to the ligule; no sheath mesh"}
    parameters:                     # Helios parameters a build can set for this crop
      - {name: internode_length_max, shoot: mainstem, default: 0.15, sets: "length of each internode",
         source: "plugins/plantarchitecture/src/PlantLibrary.cpp:1400"}
    traits:                         # every trait on the card
      plant_height: {status: parameter, parameter: internode_length_max, how: "...", source: "file:line"}
      flag_leaf_angle: {status: fixed, value: "33 deg", source: "file:line"}
      thousand_grain_weight: {status: not_in_helios, how: "Helios draws no grain: the build adds it"}

A source is "<path relative to the Helios source>:<line>" or ":<first>-<last>". A parameter's name (its last dotted
part) must appear within NEAR lines of the line its source cites.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ORGAN_STATUS = ("drawn", "not_drawn")
TRAIT_STATUS = ("parameter", "fixed", "not_in_helios")
NEAR = 40
KEYS = {"crop", "card", "helios_model", "summary", "organs", "parameters", "traits"}
SRC = re.compile(r"^(?P<path>[^:]+):(?P<a>\d+)(?:-(?P<b>\d+))?$")


def map_path(run: Path, crop: str) -> Path:
    return run / "memory" / "sim" / crop.strip().lower().replace(" ", "_") / "helios_map.yaml"


def _lines(src_root: Path | None, source: str, cache: dict) -> tuple[str | None, list[str] | None, int, int]:
    """(error, the file's lines, first, last) for a source "path:line[-line]" in the Helios source."""
    m = SRC.match(str(source or "").strip())
    if not m:
        return f'"{source}" is not "<path>:<line>" (a file of the Helios source and a line in it)', None, 0, 0
    if src_root is None:
        return None, None, 0, 0
    path, a = m["path"], int(m["a"])
    b = int(m["b"] or a)
    f = (src_root / path).resolve()
    if not f.is_relative_to(src_root.resolve()) or not f.is_file():
        return f'"{source}": no file {path} in the Helios source', None, 0, 0
    if path not in cache:
        cache[path] = f.read_text(errors="replace").splitlines()
    text = cache[path]
    if not 1 <= a <= b <= len(text):
        return f'"{source}": {path} has {len(text)} lines', None, 0, 0
    return None, text, a, b


def _near(text: list[str], a: int, b: int, name: str) -> bool:
    lo, hi = max(0, a - 1 - NEAR), min(len(text), b + NEAR)
    return any(name in line for line in text[lo:hi])


def card_organs(card: dict) -> list[str]:
    organs = card.get("organs") or {}
    names = organs.keys() if isinstance(organs, dict) else [o.get("organ") if isinstance(o, dict) else o for o in organs]
    return [o for o in names if o and o != "plant"]


def card_traits(card: dict) -> list[str]:
    out = []
    for r in card.get("traits") or []:
        t = r.get("trait") if isinstance(r, dict) else None
        if t and t not in out:
            out.append(t)
    return out


def problems(m: dict, card: dict, src_root: Path | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) of a Helios map against its card and the Helios source (src_root None: sources are only
    checked for their form)."""
    err, warn = [], []
    if not isinstance(m, dict):
        return ["the map is not a YAML mapping"], []
    for k in sorted(KEYS - {"summary", "parameters"} - set(m)):
        err.append(f"missing {k}")
    for k in sorted(set(m) - KEYS):
        warn.append(f"unknown key {k} (ignored)")
    none = str(m.get("helios_model", "")).strip().lower() in ("none", "")
    cache: dict = {}

    def src(where: str, source, name: str | None = None, must: bool = True):
        if not source:
            if must:
                err.append(f"{where}: no source (the line of Helios source it comes from)")
            return
        e, text, a, b = _lines(src_root, source, cache)
        if e:
            err.append(f"{where}: {e}")
        elif text is not None and name and not _near(text, a, b, name):
            err.append(f'{where}: "{name}" is not within {NEAR} lines of {source}')

    params = {}
    for i, p in enumerate(m.get("parameters") or []):
        if not isinstance(p, dict) or not p.get("name"):
            err.append(f"parameters[{i}]: needs name, sets and source")
            continue
        params[str(p["name"])] = p
        if not p.get("sets"):
            err.append(f"parameters {p['name']}: say what it sets (sets)")
        src(f"parameters {p['name']}", p.get("source"), str(p["name"]).split(".")[-1])
    organs = m.get("organs") or {}
    if not isinstance(organs, dict):
        err.append("organs: a mapping organ -> {helios, how, source}")
        organs = {}
    for o in card_organs(card):
        e = organs.get(o)
        if not isinstance(e, dict):
            err.append(f"organs: {o} (on the card) is missing")
            continue
        st = e.get("helios")
        if st not in ORGAN_STATUS:
            err.append(f"organs {o}: helios is {' or '.join(ORGAN_STATUS)}, not {st!r}")
        if not e.get("how"):
            err.append(f"organs {o}: say how Helios draws it, or what it draws there instead (how)")
        if st == "drawn" and not none:
            src(f"organs {o}", e.get("source"))
    traits = m.get("traits") or {}
    if not isinstance(traits, dict):
        err.append("traits: a mapping trait -> {status, ...}")
        traits = {}
    for t in card_traits(card):
        e = traits.get(t)
        if not isinstance(e, dict):
            err.append(f"traits: {t} (on the card) is missing")
            continue
        st = e.get("status")
        if st not in TRAIT_STATUS:
            err.append(f"traits {t}: status is {', '.join(TRAIT_STATUS)}, not {st!r}")
            continue
        if none and st != "not_in_helios":
            err.append(f"traits {t}: helios_model is none, so every trait is not_in_helios")
        if st == "parameter":
            names = e.get("parameter")
            names = names if isinstance(names, list) else [names] if names else []
            if not names:
                err.append(f"traits {t}: name the parameter (parameter)")
            for n in names:
                if n not in params:
                    err.append(f"traits {t}: parameter {n} is not in parameters")
            src(f"traits {t}", e.get("source"), must=False)
        elif st == "fixed":
            if not e.get("value"):
                err.append(f"traits {t}: give the value Helios fixes (value)")
            src(f"traits {t}", e.get("source"))
        elif not e.get("how"):
            err.append(f"traits {t}: say how the build will make it, since Helios does not (how)")
    for t in sorted(set(traits) - set(card_traits(card))):
        warn.append(f"traits {t}: not on the card")
    for o in sorted(set(organs) - set(card_organs(card))):
        warn.append(f"organs {o}: not on the card")
    return err, warn


def check(path: Path, run: Path, src_root: Path | None) -> dict:
    """The check of a map file: ok, errors, warnings, and counts for the trace."""
    if not path.is_file():
        return {"ok": False, "errors": [f"no map at {path.relative_to(run) if path.is_relative_to(run) else path}"],
                "warnings": []}
    try:
        m = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        return {"ok": False, "errors": [f"not valid YAML: {e}"], "warnings": []}
    card_rel = (m or {}).get("card") if isinstance(m, dict) else None
    cp = run / str(card_rel or "")
    if not card_rel or not cp.is_file():
        return {"ok": False, "errors": [f"card {card_rel!r}: no such file in the run (card: the path of the crop's card)"],
                "warnings": []}
    card = yaml.safe_load(cp.read_text()) or {}
    err, warn = problems(m, card, src_root)
    st = {s: sum(1 for e in (m.get("traits") or {}).values() if isinstance(e, dict) and e.get("status") == s)
          for s in TRAIT_STATUS}
    return {"ok": not err, "errors": err, "warnings": warn, "traits": st,
            "organs_drawn": sum(1 for e in (m.get("organs") or {}).values() if isinstance(e, dict) and e.get("helios") == "drawn"),
            "parameters": len(m.get("parameters") or [])}


def text(r: dict) -> str:
    lines = [f"helios map: {'PASS' if r['ok'] else 'FAIL'}"]
    if "traits" in r:
        lines.append(f"  traits: {r['traits']}; organs Helios draws: {r['organs_drawn']}; parameters: {r['parameters']}")
    lines += [f"  error: {e}" for e in r["errors"]] + [f"  warning: {w}" for w in r["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from agml_agent.helios_tools import helios_src
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("crop")
    a = p.parse_args(argv)
    r = check(map_path(a.run, a.crop), a.run, helios_src())
    print(text(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
