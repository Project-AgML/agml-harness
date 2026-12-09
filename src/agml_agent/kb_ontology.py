"""OBO ontologies for the local knowledge base: Plant Ontology (organs, growth stages) and Plant Trait Ontology, the
vocabulary sources of the crop cards. One section per term: title = term name, heading = term id, url = the term's
purl, text = id, name, definition, English synonyms, is_a and part_of parents (with their names)."""

from __future__ import annotations

import re
from pathlib import Path

TAG = re.compile(r"^([a-z_]+):\s?(.*)$")
QUOTED = re.compile(r'^"((?:[^"\\]|\\.)*)"\s*(.*)$')
SYN_SCOPE = re.compile(r"^(EXACT|RELATED|NARROW|BROAD)\s*\[")  # a language label after the scope = not English


def terms(path: Path) -> list[dict]:
    out, cur = [], None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("["):
            cur = {} if line == "[Term]" else None
            if cur is not None:
                out.append(cur)
            continue
        m = TAG.match(line)
        if cur is None or not m:
            continue
        cur.setdefault(m.group(1), []).append(m.group(2))
    return [t for t in out if t.get("id") and t.get("name") and "true" not in t.get("is_obsolete", [])]


def _quoted(v: str) -> tuple[str, str]:
    m = QUOTED.match(v)
    return (m.group(1).replace('\\"', '"'), m.group(2)) if m else (v, "")


def term_section(t: dict) -> dict:
    tid, name = t["id"][0], t["name"][0]
    parts = [f"{tid} {name}."]
    if t.get("def"):
        parts.append("Definition: " + _quoted(t["def"][0])[0])
    syn = [s for s, rest in map(_quoted, t.get("synonym", [])) if SYN_SCOPE.match(rest)]
    if syn:
        parts.append("Synonyms: " + "; ".join(dict.fromkeys(syn)) + ".")
    is_a = [v.replace(" ! ", " (") + ")" if " ! " in v else v for v in t.get("is_a", [])]
    if is_a:
        parts.append("Is a: " + "; ".join(is_a) + ".")
    part_of = [v.split(" ", 1)[1] for v in t.get("relationship", []) if v.startswith("part_of ")]
    part_of = [v.replace(" ! ", " (") + ")" if " ! " in v else v for v in part_of]
    if part_of:
        parts.append("Part of: " + "; ".join(part_of) + ".")
    prefix, num = tid.split(":", 1)
    return {"title": name, "heading": tid, "text": " ".join(parts),
            "url": f"http://purl.obolibrary.org/obo/{prefix}_{num}"}
