"""One page of the local knowledge base for the viewer: all its sections, and where quotes are in them.

Quotes are matched as the card checks match it (cards.check_quotes): whitespace and case aside, over the page's
sections joined. Read-only."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from agml_agent.cards import _norm, kb_url


@lru_cache(maxsize=32)
def _rows(db: str, mtime: float, url: str) -> tuple:
    # url is not indexed (an FTS5 column), so a page costs one scan of the table: read it once and keep it
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
        return tuple(con.execute("SELECT title, site, heading, kind, text FROM docs WHERE url = ? ORDER BY rowid",
                                 (url,)))


def locate(texts: list[str], quotes: list[str]) -> tuple[list[list[tuple[int, int, int]]], list[str]]:
    """Every place any of `quotes` occurs, in reading order, and the quotes that occur nowhere. A place is a list of
    (text index, start, end) character ranges: more than one if it runs over several texts. Places that overlap are
    joined into one."""
    chars: list[str] = []
    at: list[tuple[int, int]] = []       # for each character kept, the text and position it came from
    for i, text in enumerate(texts):
        for j, ch in enumerate(text + " "):
            if ch.isspace():
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    at.append((i, j))
            else:
                for c in ch.lower():     # lowercasing can give two characters
                    chars.append(c)
                    at.append((i, j))
    hay, found, missing = "".join(chars), [], []
    for quote in quotes:
        needle = _norm(quote)
        k = hay.find(needle) if needle else -1
        if needle and k < 0:
            missing.append(quote)
        while k >= 0:
            found.append([k, k + len(needle)])
            k = hay.find(needle, k + len(needle))
    joined: list[list[int]] = []
    for a, b in sorted(found):
        if joined and a < joined[-1][1]:
            joined[-1][1] = max(b, joined[-1][1])
        else:
            joined.append([a, b])
    places = []
    for a, b in joined:
        spans: dict[int, list[int]] = {}
        for i, j in at[a:b]:
            spans.setdefault(i, [j, j])[1] = j
        places.append([(i, s, min(e + 1, len(texts[i]))) for i, (s, e) in spans.items() if s < len(texts[i])])
    return places, missing


def page(root: Path, ref: str, quotes: list[str] | None = None) -> dict:
    """{ok, url, title, site, sections: [{heading, kind, text, marks: [[start, end, highlight number]]}],
    highlights: how many, quotes_not_found}"""
    db = Path(root) / "kb.sqlite"
    if not db.exists():
        return {"ok": False, "error": "the local knowledge base (kb.sqlite) was not found"}
    url = kb_url(ref)
    rows = _rows(str(db), db.stat().st_mtime, url)
    if not rows:
        return {"ok": False, "error": f"no page {url!r} in the knowledge base (use the url a search result gives)"}
    sections = [{"heading": h, "kind": k, "text": t, "marks": []} for _, _, h, k, t in rows]
    places, missing = locate([s["text"] for s in sections], quotes or [])
    for n, place in enumerate(places):
        for i, a, b in place:
            sections[i]["marks"].append([a, b, n])
    return {"ok": True, "url": url, "title": rows[0][0], "site": rows[0][1], "sections": sections,
            "highlights": len(places), "quotes_not_found": missing}
