"""kb_paper_tools: count, coverage and add, on a tiny knowledge base in tmp_path (no network: a fake get)."""

import gzip
import json

import pytest
import yaml

from agml_agent import kb, kb_paper_tools as pt

PAPER = """<article><front><article-meta><title-group><article-title>{title}</article-title></title-group>
<abstract><p>{abstract}</p></abstract></article-meta></front><body><sec><title>Results</title>
<p>{body}</p></sec></body></article>"""
PAD = " The trial ran over two cycles at one site, with plants grown under the usual practice of the region."


class Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.ok = data, status, status < 400
        self.content = data if isinstance(data, bytes) else json.dumps(data).encode()

    def json(self):
        return self.data


def paper(title, abstract, body):
    return PAPER.format(title=title, abstract=abstract + PAD, body=body + PAD).encode()  # sections need 80 chars


class FakeCrawler:
    """What kb_papers.fetch needs from a crawler: name, cfg, dir, done, get."""

    def __init__(self, root, search_rows, xml):
        self.name, self.cfg, self.dir = "papers", kb.sites()["papers"], root / "raw" / "papers"
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / "pages.jsonl"
        self.done = {r["url"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}
        self.rows, self.xml, self.delay, self.urls = search_rows, xml, 10, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        if "/search?" in url:
            if "resultType=lite" in url:
                return Resp({"hitCount": len(self.rows), "resultList": {"result": self.rows[:10]}})
            return Resp({"resultList": {"result": self.rows}, "nextCursorMark": "*"})
        pmcid = url.split("/")[-2]
        return Resp(self.xml[pmcid])


@pytest.fixture
def kbroot(tmp_path, monkeypatch):
    """A KB with one banana paper (built by kb.build) and a queries file in tmp_path."""
    monkeypatch.setattr(pt, "QUERIES_FILE", tmp_path / "queries.yaml")
    monkeypatch.setattr(kb, "_SITES", None)
    real = kb.sites
    only_papers = {"papers": real()["papers"]}
    monkeypatch.setattr(kb, "sites", lambda: only_papers)
    monkeypatch.setattr(kb, "reset_sites", lambda: None)
    root = tmp_path / "kb"
    d = root / "raw" / "papers"
    (d / "xml").mkdir(parents=True)
    (d / "xml" / "PMC1.xml.gz").write_bytes(gzip.compress(paper(
        "Fusarium wilt of banana", "Banana plants were infected.", "Plant height was 2.1 m in infected banana plants.")))
    (d / "pages.jsonl").write_text(json.dumps({"url": "u1", "pmcid": "PMC1", "doi": "10.1/one", "title": "t",
                                               "query": "banana", "file": "xml/PMC1.xml.gz"}) + "\n")
    kb.build(root)
    return root


CARD = {"identity": {"accepted_name": "Musa acuminata", "common_names": ["banana"], "synonyms": []},
        "traits": [{"trait": "plant_height", "sources": [{"ref": "a"}, {"ref": "b"}]},
                   {"trait": "fruits_per_hand", "sources": [{"ref": "c"}]}]}


def test_reports_needs_a_number_near_the_term():
    assert pt.reports("Plant height was 2.1 m", "plant height")
    assert not pt.reports("Plant height was affected by the disease", "plant height")
    assert not pt.reports("subplant height 3", "plant height")      # whole word on the left


def test_crop_names_from_card():
    assert pt.crop_names(CARD) == ["Musa acuminata", "Musa", "banana"]


def test_coverage_counts_papers_with_a_number(kbroot):
    c = pt.coverage(CARD, kbroot)
    assert c["papers_on_crop"] == 1
    t = {x["trait"]: x for x in c["traits"]}
    assert t["plant_height"]["papers_with_number"] == 1 and t["plant_height"]["card_sources"] == 2
    assert t["fruits_per_hand"]["papers_with_number"] == 0
    assert "<- none" in pt.coverage_table(c).splitlines()[-1]
    # other words for a trait
    c = pt.coverage(CARD, kbroot, terms={"fruits_per_hand": ["fingers per hand"]})
    assert c["traits"][1]["terms"] == ["fingers per hand"]
    # a trait the card lacks, named in terms
    c = pt.coverage(CARD, kbroot, terms={"adult_leaf_number": ["functional leaves"]})
    assert c["traits"][-1] == {"trait": "adult_leaf_number", "terms": ["functional leaves"], "papers_mentioning": 0,
                               "papers_with_number": 0, "card_sources": 0, "examples": []}


def test_count_marks_papers_in_kb(kbroot):
    cr = FakeCrawler(kbroot, [{"pmcid": "PMC1", "title": "old"}, {"pmcid": "PMC2", "title": "new"}], {})
    c = pt.count(cr.get, ["banana"], ["growth and yield"], ["Fusarium"], kbroot)
    assert c["hits"] == 2 and [x["in_kb"] for x in c["titles"]] == [True, False]
    assert 'NOT (ABSTRACT:"deep learning"' in c["query"] and 'ABSTRACT:"Fusarium"' in c["query"]


def test_record_query_refuses_reuse_and_bad_input(kbroot):
    with pytest.raises(ValueError, match="exists"):
        pt.record_query("banana", ["banana"], ["x"], [], "why", "test")      # in kb_sites.yaml
    with pytest.raises(ValueError, match="reason"):
        pt.record_query("banana_new", ["banana"], ["x"], [], " ", "test")
    with pytest.raises(ValueError, match="lowercase"):
        pt.record_query("Banana new", ["banana"], ["x"], [], "why", "test")
    e = pt.record_query("banana_new", ["banana"], ["x"], [], "why", "test")
    assert e["added"] and pt.load_queries(pt.QUERIES_FILE)["banana_new"]["reason"] == "why"
    with pytest.raises(ValueError, match="exists"):
        pt.record_query("banana_new", ["banana"], ["y"], [], "why", "test")


def test_add_without_yes_writes_nothing(kbroot):
    cr = FakeCrawler(kbroot, [{"pmcid": "PMC2", "title": "new"}], {})
    before = (kbroot / "kb.sqlite").read_bytes()
    out = pt.add("banana_growth", ["banana"], ["growth and yield"], [], "fingers per hand", "test", kbroot,
                 crawler=cr)
    assert out["written"] is False and out["count"]["hits"] == 1
    assert not pt.QUERIES_FILE.exists() and (kbroot / "kb.sqlite").read_bytes() == before


def test_add_indexes_new_papers_like_a_rebuild(kbroot, monkeypatch):
    sites = kb.sites()
    new = paper("Growth and yield of Grand Nain banana", "Banana cultivars in the field.",
                "Fingers per hand ranged from 14 to 18; plant height was 2.4 m.")
    rows = [{"pmcid": "PMC1", "doi": "10.1/one", "title": "old"}, {"pmcid": "PMC2", "doi": "10.1/two", "title": "new"}]
    cr = FakeCrawler(kbroot, rows, {"PMC2": new})
    # the fake sites() reads the queries file the way kb.sites() does
    terms = {"fruits_per_hand": ["fingers per hand"]}
    orig = dict(sites["papers"]["papers"]["queries"])

    def merged():
        sites["papers"]["papers"]["queries"] = {**orig, **pt.load_queries(pt.QUERIES_FILE)}
        return sites
    monkeypatch.setattr(kb, "sites", merged)
    out = pt.add("banana_growth", ["banana"], ["growth and yield"], [], "fingers per hand", "test", kbroot,
                 card=CARD, terms=terms, yes=True, crawler=cr)
    assert out["written"] and out["indexed"]["papers"] == 1
    assert {c["trait"]: (c["before"], c["after"]) for c in out["coverage"]} == {
        "plant_height": (1, 2), "fruits_per_hand": (0, 1)}
    assert not any("PMC1/fullTextXML" in u for u in cr.urls)               # papers on disk are not fetched again
    m = json.loads((kbroot / "manifest.json").read_text())
    assert m["updates"][-1]["query"] == "banana_growth" and m["sites"]["papers"]["papers"] == 2

    def docs():
        with gzip.open(kbroot / "docs.jsonl.gz", "rt") as f:
            return sorted(f.read().splitlines())
    added = docs()
    kb.build(kbroot)                      # a full rebuild from the same downloads gives the same sections
    assert docs() == added
    assert json.loads((kbroot / "manifest.json").read_text())["sites"]["papers"]["papers"] == 2


def test_keep_ml_query_keeps_machine_learning_papers(kbroot, monkeypatch):
    """A keep_ml query drops the site's ML exclusions at search and the build's ML filter for its papers only."""
    ml = paper("Deep learning estimates banana bunch traits", "A machine learning model for banana bunches.",
               "Fingers per hand ranged from 13 to 19 in the image dataset; plant height was 2.6 m.")
    d = kbroot / "raw" / "papers"
    for pmcid, query in (("PMC3", "banana"), ("PMC4", "banana_ml")):
        (d / "xml" / f"{pmcid}.xml.gz").write_bytes(gzip.compress(ml))
        with open(d / "pages.jsonl", "a") as f:
            f.write(json.dumps({"url": pmcid, "pmcid": pmcid, "doi": f"10.1/{pmcid}", "title": "t", "query": query,
                                "file": f"xml/{pmcid}.xml.gz"}) + "\n")
    sites = kb.sites()
    sites["papers"]["papers"]["queries"]["banana_ml"] = {"crop": ["banana"], "about": ["x"], "keep_ml": True}
    assert kb.paper_docs(d, {"pmcid": "PMC3", "query": "banana", "file": "xml/PMC3.xml.gz"}, "papers") is None
    docs = kb.paper_docs(d, {"pmcid": "PMC4", "doi": "10.1/PMC4", "query": "banana_ml", "file": "xml/PMC4.xml.gz"},
                         "papers")
    assert docs and any("image dataset" in x["text"] for x in docs)
    cr = FakeCrawler(kbroot, [], {})
    assert "deep learning" in pt.count(cr.get, ["banana"], ["x"], [], kbroot)["query"]
    q = pt.count(cr.get, ["banana"], ["x"], ["Fusarium"], kbroot, keep_ml=True)["query"]
    assert "deep learning" not in q and "Fusarium" in q
    e = pt.record_query("banana_ml2", ["banana"], ["x"], [], "relations", "test", keep_ml=True)
    assert e["keep_ml"] is True
