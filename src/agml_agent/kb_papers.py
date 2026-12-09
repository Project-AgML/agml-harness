"""Open-access papers for the local knowledge base, from Europe PMC (crop cards need organ sizes, counts and timing,
which are in papers rather than extension pages). Inspired by Project-AgML/AgML-Journal-Ingestion, but only the
open-access full text Europe PMC serves through its REST API, with our usual User-Agent and the site's crawl delay.

Config (`papers:` of a site in config/kb_sites.yaml):
    api        Europe PMC REST base url
    per_query  most relevant papers kept per query
    exclude    abstract phrases that drop a paper (machine-learning papers: benchmark leakage)
    queries    {name: {crop: [names], about: [phrases], exclude: [phrases], keep_ml: bool}}: papers naming the crop
               in title or abstract and one of the phrases in the abstract, open access, full text in Europe PMC; a
               query's own exclude adds to the global one; keep_ml drops the global one and the build's
               machine-learning filter for that query's papers

Written under raw/<site>/:
    pages.jsonl          one line per paper: url, pmcid, doi, title, journal, year, license, query, file
    xml/<PMCID>.xml.gz   the JATS full text as served
Build: jats_sections() turns one paper into (heading, text) sections: abstract, body sections (nested headings joined
with " / "), and each table as its caption plus rows ("a | b | c").
"""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from datetime import date
from urllib.parse import quote


def query_string(crop: list[str], about: list[str], exclude: list[str]) -> str:
    q = lambda field, xs: " OR ".join(f'{field}:"{x}"' for x in xs)
    s = f"({q('TITLE', crop)} OR {q('ABSTRACT', crop)}) AND ({q('ABSTRACT', about)}) AND OPEN_ACCESS:y AND IN_EPMC:y"
    return s + (f" NOT ({q('ABSTRACT', exclude)})" if exclude else "")


def excludes(cfg: dict, q: dict) -> list[str]:
    """A query's abstract exclusions: the site's (machine-learning terms, against benchmark leakage) unless the query
    keeps machine-learning papers (`keep_ml: true`; for crop cards, 2026-12-09: such papers often measure the traits
    and their relations by hand), then the query's own."""
    return ([] if q.get("keep_ml") else list(cfg.get("exclude", []))) + list(q.get("exclude", []))


def _get(get, url: str, tries: int = 3):
    """Europe PMC answers slowly at times (searches with full records, large articles): a long timeout and a few
    tries, each still spaced by the crawler's delay."""
    for _ in range(tries):
        r = get(url, timeout=120)
        if r is not None and r.status_code < 500:
            return r
    return r


def search(get, api: str, query: str, n: int) -> list[dict]:
    """The n most relevant results (Europe PMC's order), with cursor paging."""
    out, cursor = [], "*"
    while len(out) < n:
        size = min(25, n - len(out))
        r = _get(get, f"{api}/search?query={quote(query)}&format=json&resultType=core&pageSize={size}&cursorMark={quote(cursor)}")
        if r is None or not r.ok:
            break
        d = r.json()
        rows = d.get("resultList", {}).get("result", [])
        out += rows
        if not rows or d.get("nextCursorMark") in (None, cursor):
            break
        cursor = d["nextCursorMark"]
    return out[:n]


def fetch(crawler, only: list[str] | None = None) -> dict:
    """Search each query (or only the named ones), then download the full text of papers not yet on disk. Uses the
    crawler's get() (robots.txt crawl delay, User-Agent) and its pages.jsonl (resumable)."""
    cfg, d = crawler.cfg["papers"], crawler.dir
    (d / "xml").mkdir(parents=True, exist_ok=True)
    have = {r.get("pmcid") for r in crawler.done.values() if r.get("file")}
    found, per_query = {}, {}
    for name, q in cfg["queries"].items():
        if only and name not in only:
            continue
        rows = search(crawler.get, cfg["api"], query_string(q["crop"], q["about"], excludes(cfg, q)),
                      cfg.get("per_query", 100))
        per_query[name] = len(rows)
        for r in rows:
            if r.get("pmcid"):
                found.setdefault(r["pmcid"], {**r, "query": name})
    fetched = 0
    with open(d / "pages.jsonl", "a") as log:
        for pmcid, r in found.items():
            if pmcid in have:
                continue
            url = f"{cfg['api']}/{pmcid}/fullTextXML"
            resp = _get(crawler.get, url)
            rec = {"url": url, "status": resp.status_code if resp is not None else None, "fetched": str(date.today()),
                   "pmcid": pmcid, "doi": r.get("doi"), "title": r.get("title"), "journal":
                   (r.get("journalInfo") or {}).get("journal", {}).get("title"), "year": r.get("pubYear"),
                   "license": r.get("license"), "query": r["query"], "file": None}
            if resp is not None and resp.ok and resp.content.lstrip().startswith(b"<"):
                (d / "xml" / f"{pmcid}.xml.gz").write_bytes(gzip.compress(resp.content))
                rec["file"] = f"xml/{pmcid}.xml.gz"
                fetched += 1
            log.write(json.dumps(rec) + "\n")
            log.flush()
            crawler.done[url] = rec
    report = {"site": crawler.name, "per_query": per_query, "papers_found": len(found), "fetched_now": fetched,
              "papers_on_disk": sum(bool(r.get("file")) for r in crawler.done.values()),
              "delay_s": crawler.delay, "finished": str(date.today())}
    (d / "crawl.json").write_text(json.dumps(report, indent=1))
    return report


def _text(el, skip: tuple = ()) -> str:
    """Text of an element, leaving out sub-elements with a tag in `skip` (tables inside a paragraph)."""
    if el is None:
        return ""
    parts = []

    def rec(e):
        if e.tag in skip:
            if e.tail:
                parts.append(e.tail)
            return
        parts.append(e.text or "")
        for c in e:
            rec(c)
        if e is not el and e.tail:
            parts.append(e.tail)
    rec(el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _table(tw) -> str:
    cap = _text(tw.find("caption")) or _text(tw.find("label"))
    rows = [" | ".join(_text(c) for c in tr if c.tag in ("td", "th")) for tr in tw.iter("tr")]
    return "\n".join([cap] + [r for r in rows if r.strip(" |")])


SKIP = ("table-wrap", "fig", "disp-formula", "xref")


def jats_sections(xml: bytes) -> tuple[str, list[tuple[str, str]]]:
    """(title, [(heading, text)]) of a JATS article: abstract, body text by section, then each table."""
    root = ET.fromstring(xml)
    title = _text(root.find(".//article-meta/title-group/article-title"))
    out = []
    for ab in root.iter("abstract"):
        if ab.get("abstract-type") in (None, "", "summary"):
            out.append(("Abstract", " ".join(_text(p) for p in ab.iter("p"))))

    def walk(sec, path):
        name = _text(sec.find("title"))
        here = path + [name] if name else path
        paras = [_text(ch, SKIP) for ch in sec if ch.tag == "p"]
        if any(paras):
            out.append((" / ".join(here) or "Body", "\n".join(x for x in paras if x)))
        for ch in sec:
            if ch.tag == "sec":
                walk(ch, here)

    body = root.find("body")
    if body is not None:
        walk(body, [])
        for tw in body.iter("table-wrap"):
            t = _table(tw)
            if t:
                out.append((_text(tw.find("label")) or "Table", t))
    return title, [(h, t) for h, t in out if t.strip()]
