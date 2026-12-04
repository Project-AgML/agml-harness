"""
kb_view.py — what the trace viewer's "KB contents" page shows about the local knowledge base (`kb/`, built by
agml-agent-kb): sites and crawl counts, how pages were cut into sections (site x kind, section lengths), the names
table by source, one page's sections, and a lookup tester that returns exactly what the harness's retrieve tool
would return with --kb-only. Everything opens the databases read-only.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

_OPEN: dict = {}  # knowledge base folder -> (KB, Names), opened once
LENGTH_BINS = (0, 250, 500, 750, 1000, 1250, 1500, 2000)  # section characters (sections are cut at ~1,500)


def _con(path: Path):
    return closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True))


def _phrase(q: str) -> str:
    """A user's text as one FTS5 phrase (quotes inside dropped)."""
    return '"' + " ".join(q.replace('"', " ").split()) + '"'


def site_overview(root: Path) -> list[dict]:
    """One row per site from manifest.json: crawl counts and what the build kept."""
    from agml_agent.kb import site_label

    m = json.loads((Path(root) / "manifest.json").read_text())
    rows = []
    for name, s in (m.get("sites") or {}).items():
        c = s.get("crawl") or {}
        rows.append({"site": site_label(name), "key": name, "pages downloaded": c.get("pages"),
                     "download errors": c.get("errors"), "pages with sections": s.get("pages"),
                     "sections": s.get("sections"), "crawl finished": c.get("finished")})
    return rows


def length_bin(n: int) -> str:
    for lo, hi in zip(LENGTH_BINS, LENGTH_BINS[1:]):
        if n < hi:
            return f"{lo}–{hi}"
    return f"{LENGTH_BINS[-1]}+"


def section_stats(root: Path) -> dict:
    """Scan of every section in kb.sqlite: {"by_kind": [{site, kind, sections, pages, mean chars}],
    "lengths": [{site, chars, sections}]}. A full scan (minutes for 2M sections): cache it."""
    by, pages, lengths = {}, {}, {}
    with _con(Path(root) / "kb.sqlite") as con:
        for site, kind, url, n in con.execute("SELECT site, kind, url, length(text) FROM docs"):
            k = (site, kind)
            c, tot = by.get(k, (0, 0))
            by[k] = (c + 1, tot + n)
            pages.setdefault(k, set()).add(url)
            b = (site, length_bin(n))
            lengths[b] = lengths.get(b, 0) + 1
    return {"by_kind": [{"site": s, "kind": k, "sections": c, "pages": len(pages[(s, k)]), "mean chars": round(t / c)}
                        for (s, k), (c, t) in sorted(by.items())],
            "lengths": [{"site": s, "chars": b, "sections": c} for (s, b), c in sorted(lengths.items())]}


def names_stats(root: Path) -> list[dict]:
    """Rows of names.sqlite by source, kind (scientific, synonym, common), English or not, and kingdom."""
    with _con(Path(root) / "names.sqlite") as con:
        rows = con.execute("SELECT source, kind, CASE WHEN lang IN ('en', 'eng') THEN 'English' "
                           "WHEN lang IS NULL OR lang = '' THEN '-' ELSE 'other' END, COALESCE(NULLIF(kingdom, ''), '-'), "
                           "COUNT(*) FROM names GROUP BY 1, 2, 3, 4").fetchall()
    return [{"source": s, "kind": k, "language": l, "kingdom": g, "names": n} for s, k, l, g, n in rows]


def find_pages(root: Path, query: str, site: str = "", limit: int = 50) -> list[dict]:
    """Pages whose title contains `query` (as a phrase): title, site, url, sections matched."""
    if not query.strip():
        return []
    sql = "SELECT title, site, url FROM docs WHERE docs MATCH ?" + (" AND site = ?" if site else "") + \
          " ORDER BY rank LIMIT 2000"
    try:
        with _con(Path(root) / "kb.sqlite") as con:
            rows = con.execute(sql, (f"title : {_phrase(query)}", *([site] if site else []))).fetchall()
    except sqlite3.OperationalError:
        return []
    pages = {}
    for t, s, u in rows:  # best-ranked first; one row per page with its number of matching sections
        pages.setdefault(u, {"title": t, "site": s, "url": u, "sections": 0})["sections"] += 1
    return list(pages.values())[:limit]


def page_sections(root: Path, title: str, url: str) -> list[dict]:
    """Every section of one page, in the order stored (url is not indexed: found through its title)."""
    with _con(Path(root) / "kb.sqlite") as con:
        rows = con.execute("SELECT heading, kind, text FROM docs WHERE docs MATCH ? AND url = ? ORDER BY rowid",
                           (f"title : {_phrase(title)}", url)).fetchall()
    return [{"heading": h, "kind": k, "chars": len(t), "text": t} for h, k, t in rows]


class _Limited:
    """A KB whose search uses the tester's section limits instead of the harness defaults."""

    def __init__(self, kb, limit: int, per_page: int):
        self.kb, self.limit, self.per_page = kb, limit, per_page

    def search(self, terms, crop="", limit=None, per_page=None):
        return self.kb.search(terms, crop, self.limit, self.per_page)


# The harness's values (runs so far), shown as defaults in the tester.
RUN_LIMITS = {"sections": 4, "per_page": 2, "result_chars": 6000, "excerpt_chars": 1200, "candidates": 4}


def lookup_preview(root: Path, candidates: list[str], crop: str = "", task: str = "", clean_text: int = 2,
                   sections: int = 4, per_page: int = 2, result_chars: int = 6000, excerpt_chars: int = 1200,
                   max_candidates: int = 4) -> dict:
    """What retrieve returns for these candidates with --kb-only and this --clean-text level, through the harness's
    own code: {"names": {candidate: names-table taxon or None}, "found": {candidate: {source: [excerpts]}},
    "text": the tool result the model would see}. The flow around the call (look first, --check-options adding the
    multiple-choice options) is not included: pass those names as candidates (max_candidates 6 as with
    --check-options). sections / per_page / result_chars / excerpt_chars / max_candidates: the limits to try (the
    harness's values are RUN_LIMITS)."""
    from agml_agent import bench
    from agml_agent.kb import KB, Names

    root = Path(root)
    key = str(root.resolve())
    if key not in _OPEN:  # open each knowledge base once
        _OPEN[key] = (KB(root), Names(root) if (root / "names.sqlite").exists() else None)
    keep = {k: getattr(bench, k) for k in ("KB_INDEX", "NAMES", "KB_ONLY", "TIDY_NAMES", "CLEAN_TEXT", "RESULT_CHARS",
                                           "PER_CHUNK_CHARS")}
    try:  # the harness's settings for this call only (the viewer and tests share the module)
        kb, bench.NAMES = _OPEN[key]
        bench.KB_INDEX = _Limited(kb, sections, per_page)
        bench.KB_ONLY, bench.TIDY_NAMES, bench.CLEAN_TEXT = True, False, clean_text
        bench.RESULT_CHARS, bench.PER_CHUNK_CHARS = result_chars, excerpt_chars
        cands = [c.strip() for c in candidates if c.strip()][:max_candidates]
        names = {}
        for c in cands:
            info = bench.NAMES.lookup(c, crop=crop) if bench.NAMES is not None else None
            if info and info.get("rank") in ("kingdom", "phylum", "class", "order"):
                info = None  # dropped by the harness as too broad
            names[c] = info
        found = {c: {src: [ch["excerpt_text"] for ch in chs] for src, chs in bench._local_lookup(c, None, [], crop).items()}
                 for c in cands}
        text = bench.run_retrieve(candidates=cands, crop=crop, task=task, max_candidates=max_candidates) if cands else ""
    finally:
        for k, v in keep.items():
            setattr(bench, k, v)
    return {"names": names, "found": found, "text": text, "candidates": cands}

