"""Tools to grow the papers in the knowledge base when a crop card's sources run out (2026-12-09: the banana card was
filled from encyclopaedia ranges because the banana query asked for exact measurement phrases in abstracts and
matched only 44 papers, mostly Fusarium wilt; nothing checked the papers against the card).

    count     how many open-access full-text papers a query would find, with the first titles (nothing written)
    coverage  for each trait on a card, how many of the KB's papers on the crop report it next to a number
    add       record a named query, download its papers, and index only the new papers into the KB

Queries added with `add` are kept in config/kb_paper_queries.yaml (crop, about, exclude, plus added, by and reason),
which kb.sites() merges into the papers site: a full `agml-agent-kb build` reproduces the KB that `add` produced, and
manifest.json lists every addition under "updates".

    agml-agent-kb papers count --crop banana --crop Musa --about "growth and yield" --exclude Fusarium
    agml-agent-kb papers coverage cards/reference/crops/musaceae/musa_acuminata.yaml [--terms terms.yaml]
    agml-agent-kb papers add banana_agronomy --crop banana --about "growth and yield" --reason "..." [--card ...] --yes
"""

from __future__ import annotations

import gzip
import json
import re
import sqlite3
from datetime import date
from pathlib import Path
from urllib.parse import quote

import yaml

from agml_agent import kb, kb_papers

QUERIES_FILE = Path(__file__).parent / "config" / "kb_paper_queries.yaml"
SITE = "papers"
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
NEAR = 150  # characters between a trait's term and a number for the section to count as reporting it


# ---------------------------------------------------------------- count

def in_kb(root: Path, site: str = SITE) -> set[str]:
    """PMC ids already downloaded (their sections are in the KB after the next build or add)."""
    p = kb.kb_dir(root) / "raw" / site / "pages.jsonl"
    if not p.exists():
        return set()
    return {r["pmcid"] for r in map(json.loads, p.read_text().splitlines()) if r.get("file") and r.get("pmcid")}


def count(get, crop: list[str], about: list[str], exclude: list[str] = (), root: Path | None = None,
          titles: int = 10, site: str = SITE, keep_ml: bool = False) -> dict:
    """Europe PMC hits for the query (open access, full text in Europe PMC; the site's global exclusions added) and
    its first titles in relevance order, each marked if already in the KB. `get` is a crawler's get (robots.txt
    delay, User-Agent)."""
    cfg = kb.sites()[site]["papers"]
    q = kb_papers.query_string(list(crop), list(about),
                               kb_papers.excludes(cfg, {"exclude": list(exclude), "keep_ml": keep_ml}))
    r = kb_papers._get(get, f"{cfg['api']}/search?query={quote(q)}&format=json&resultType=lite&pageSize={titles}")
    if r is None or not r.ok:
        return {"query": q, "error": getattr(r, "status_code", None)}
    d, have = r.json(), in_kb(root, site) if root else set()
    rows = d.get("resultList", {}).get("result", [])
    return {"query": q, "hits": d.get("hitCount", 0), "per_query_cap": cfg.get("per_query", 100),
            "titles": [{"title": x.get("title"), "year": x.get("pubYear"), "journal": x.get("journalTitle"),
                        "pmcid": x.get("pmcid"), "in_kb": x.get("pmcid") in have} for x in rows]}


# ---------------------------------------------------------------- coverage

def crop_names(card: dict) -> list[str]:
    """The card's accepted name, its genus, common names and synonyms."""
    ident = card.get("identity", {})
    acc = ident.get("accepted_name", "")
    names = [acc, acc.split()[0] if acc else "", *ident.get("common_names", []), *ident.get("synonyms", [])]
    return [n for n in dict.fromkeys(names) if n]


def default_terms(trait: str) -> list[str]:
    """Search words for a trait id: its words ("fruits_per_hand" -> "fruits per hand"). Sources use other words
    (fingers per hand), so pass `terms` for those."""
    return [trait.replace("_", " ")]


def _fts(xs: list[str]) -> str:
    return " OR ".join('"' + x.replace('"', " ") + '"' for x in xs)


def crop_papers(con: sqlite3.Connection, names: list[str], site: str = SITE) -> dict[str, str]:
    """url -> title of the papers naming the crop in their title or abstract."""
    out = {}
    for sql in ("SELECT url, title, site FROM docs WHERE docs MATCH ?",
                "SELECT url, title, site FROM docs WHERE docs MATCH ? AND heading = 'Abstract'"):
        q = ("title : (" + _fts(names) + ")") if "heading" not in sql else _fts(names)
        for url, title, s in con.execute(sql, (q,)):
            if s == site:
                out[url] = title
    return out


def reports(text: str, term: str) -> bool:
    """The term with a number within NEAR characters (a value, a range, a table row). An upper bound: a methods list
    ("plant height, number of leaves ... were recorded"), plantlets in culture or another crop grown with banana
    compost count too (checked 2026-12-09 on banana leaf number: 10 candidates, about 2 field values). The counts
    say where to read, not that a source exists."""
    low = text.lower()
    for m in re.finditer(rf"(?<![a-z]){re.escape(term.lower())}", low):
        if NUMBER.search(low[max(0, m.start() - NEAR): m.end() + NEAR]):
            return True
    return False


def coverage(card: dict, root: Path | None = None, terms: dict[str, list[str]] | None = None,
             examples: int = 3, site: str = SITE) -> dict:
    """For each trait on the card: the crop's papers in the KB that mention it, those that report it next to a
    number, and the card's own source count. Traits named in `terms` but not on the card are checked too (card
    sources 0). Traits whose papers_with_number is 0 are what the next query is for."""
    con = sqlite3.connect(f"file:{kb.kb_dir(root) / 'kb.sqlite'}?mode=ro", uri=True)
    names = crop_names(card)
    papers = crop_papers(con, names, site)
    out = []
    # the card's traits, then traits named only in `terms` (ones the card lacks: the gaps to fill)
    for t in dict.fromkeys([r["trait"] for r in card.get("traits", [])] + list(terms or {})):
        ts = (terms or {}).get(t) or default_terms(t)
        mention, number, ex = set(), set(), []
        for url, title, heading, text in con.execute("SELECT url, title, heading, text FROM docs WHERE docs MATCH ?",
                                                     (_fts(ts),)):
            if url not in papers:
                continue
            mention.add(url)
            hit = next((x for x in ts if reports(text, x)), None)
            if hit:
                if url not in number and len(ex) < examples:
                    ex.append({"title": title, "heading": heading, "url": url})
                number.add(url)
        n_src = sum(len(r.get("sources", [])) for r in card.get("traits", []) if r["trait"] == t)
        out.append({"trait": t, "terms": ts, "papers_mentioning": len(mention), "papers_with_number": len(number),
                    "card_sources": n_src, "examples": ex})
    con.close()
    return {"crop": names, "papers_on_crop": len(papers), "traits": out}


def coverage_table(c: dict) -> str:
    lines = [f"{c['papers_on_crop']} papers on {', '.join(c['crop'])}",
             "| trait | papers mentioning | with a number (candidates to read) | card sources |", "|---|---|---|---|"]
    for t in c["traits"]:
        flag = "  <- none" if t["papers_with_number"] == 0 else ""
        lines.append(f"| {t['trait']} | {t['papers_mentioning']} | {t['papers_with_number']} | {t['card_sources']} |{flag}")
    return "\n".join(lines)


# ---------------------------------------------------------------- add

def load_queries(path: Path | None = None) -> dict:
    path = path or QUERIES_FILE
    return (yaml.safe_load(path.read_text()) or {}).get("queries", {}) if path.exists() else {}


def record_query(name: str, crop: list[str], about: list[str], exclude: list[str], reason: str, by: str,
                 path: Path | None = None, site: str = SITE, keep_ml: bool = False) -> dict:
    """Append a query to the queries file. A name already used (here or in kb_sites.yaml) is refused: queries are
    never changed in place, so a rebuild always means the same thing."""
    path = path or QUERIES_FILE
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"query name {name!r}: lowercase letters, digits and _ only")
    if name in kb.sites()[site]["papers"]["queries"] or name in load_queries(path):
        raise ValueError(f"query {name!r} exists; queries are not changed in place, give the new one its own name")
    if not crop or not about or not reason.strip():
        raise ValueError("a query needs crop names, about phrases and a reason")
    entry = {"crop": list(crop), "about": list(about), "exclude": list(exclude), **({"keep_ml": True} if keep_ml else {}),
             "added": str(date.today()), "by": by, "reason": reason.strip()}
    doc = yaml.safe_load(path.read_text()) if path.exists() else None
    doc = doc or {"queries": {}}
    doc.setdefault("queries", {})[name] = entry
    head = ("# Paper queries added with `agml-agent-kb papers add` (kb_paper_tools.py), merged into the papers site of\n"
            "# kb_sites.yaml. Never edited in place: a changed query gets a new name.\n")
    path.write_text(head + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110))
    kb.reset_sites()
    return entry


def index_papers(root: Path, records: list[dict], query: str, site: str = SITE) -> dict:
    """Add the sections of newly downloaded papers to kb.sqlite and docs.jsonl.gz, as a full build would (same
    kb.paper_docs), and note the addition in manifest.json."""
    root = kb.kb_dir(root)
    d = root / "raw" / site
    con = sqlite3.connect(root / "kb.sqlite")
    rows, papers, urls = [], 0, set()
    with gzip.open(root / "docs.jsonl.gz", "at") as f:
        for r in records:
            docs = kb.paper_docs(d, r, site)
            if docs is None:
                continue
            papers += 1
            for x in docs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
                rows.append((x["title"], x["heading"], x["text"], x["site"], x["url"], x["kind"]))
                urls.add(x["url"])
    with con:
        con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
    con.close()
    m = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}
    s = m.setdefault("sites", {}).setdefault(site, {})
    s["papers"] = s.get("papers", 0) + papers
    s["pages"] = s.get("pages", 0) + len(urls)
    s["sections"] = s.get("sections", 0) + len(rows)
    m["sections"] = m.get("sections", 0) + len(rows)
    from agml_agent import kb_release
    upd = {"date": str(date.today()), "query": query, "papers": papers, "sections": len(rows),
           "code": kb_release.git_state(), "config_sha256": kb_release.config_hash()}
    m.setdefault("updates", []).append(upd)
    (root / "manifest.json").write_text(json.dumps(m, indent=2))
    return upd


def add(name: str, crop: list[str], about: list[str], exclude: list[str], reason: str, by: str,
        root: Path | None = None, card: dict | None = None, terms: dict | None = None, yes: bool = False,
        crawler=None, site: str = SITE, keep_ml: bool = False) -> dict:
    """Count first; with yes, record the query, download its papers (the crawler skips papers on disk) and index the
    new ones. With a card, the coverage before and after."""
    root = kb.kb_dir(root)
    crawler = crawler or kb.Crawler(site, kb.sites()[site], root)
    plan = count(crawler.get, crop, about, exclude, root, site=site, keep_ml=keep_ml)
    out = {"name": name, "count": plan}
    if not yes:
        out["written"] = False
        return out
    before = coverage(card, root, terms, site=site) if card else None
    out["entry"] = record_query(name, crop, about, exclude, reason, by, site=site, keep_ml=keep_ml)
    crawler.cfg = kb.sites()[site]
    had = in_kb(root, site)
    out["fetch"] = kb_papers.fetch(crawler, only=[name])
    new = [r for r in map(json.loads, (root / "raw" / site / "pages.jsonl").read_text().splitlines())
           if r.get("file") and r.get("pmcid") not in had and r.get("query") == name]
    out["indexed"] = index_papers(root, list({r["pmcid"]: r for r in new}.values()), name, site)
    if card:
        after = coverage(card, root, terms, site=site)
        out["coverage"] = [{"trait": a["trait"], "before": b["papers_with_number"], "after": a["papers_with_number"]}
                           for b, a in zip(before["traits"], after["traits"])]
    out["written"] = True
    return out


# ---------------------------------------------------------------- CLI

def add_cli(sub) -> None:
    p = sub.add_parser("papers", help="Count, check and add paper queries (kb_paper_tools.py).")
    ps = p.add_subparsers(dest="papers_cmd", required=True)
    c = ps.add_parser("count", help="Hits and first titles for a query; nothing written.")
    a = ps.add_parser("add", help="Record a query, download its papers and index the new ones (needs --yes).")
    for x in (c, a):
        x.add_argument("--crop", action="append", required=True, help="Crop name (repeatable).")
        x.add_argument("--about", action="append", required=True, help="Abstract phrase (repeatable).")
        x.add_argument("--exclude", action="append", default=[], help="Abstract phrase that drops a paper.")
        x.add_argument("--keep-ml", action="store_true", help="Keep machine-learning papers (no ML filter).")
    c.add_argument("--titles", type=int, default=10)
    a.add_argument("name")
    a.add_argument("--reason", required=True, help="Why: the card gap it is for.")
    a.add_argument("--by", default="user")
    a.add_argument("--card", help="Card to check coverage on, before and after.")
    a.add_argument("--terms", help="YAML {trait: [search words]} for coverage.")
    a.add_argument("--yes", action="store_true", help="Write: without it, only the count is shown.")
    v = ps.add_parser("coverage", help="Per trait on a card: the crop's papers reporting it with a number.")
    v.add_argument("card")
    v.add_argument("--terms", help="YAML {trait: [search words]}.")
    v.add_argument("--json", action="store_true")


def run_cli(a, root: Path) -> None:
    terms = yaml.safe_load(Path(a.terms).read_text()) if getattr(a, "terms", None) else None
    if a.papers_cmd == "coverage":
        c = coverage(yaml.safe_load(Path(a.card).read_text()), root, terms)
        print(json.dumps(c, indent=1) if a.json else coverage_table(c))
    elif a.papers_cmd == "count":
        cr = kb.Crawler(SITE, kb.sites()[SITE], root)
        print(json.dumps(count(cr.get, a.crop, a.about, a.exclude, root, a.titles, keep_ml=a.keep_ml), indent=1,
                         ensure_ascii=False))
    else:
        card = yaml.safe_load(Path(a.card).read_text()) if a.card else None
        print(json.dumps(add(a.name, a.crop, a.about, a.exclude, a.reason, a.by, root, card, terms, a.yes,
                             keep_ml=a.keep_ml), indent=1, ensure_ascii=False))
