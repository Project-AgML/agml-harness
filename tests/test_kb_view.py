"""KB contents page: site overview, section and names statistics, page browser, lookup tester (tiny knowledge base)."""
import json
import sqlite3

import pytest

from agml_agent import kb_view

TEXT = "Early blight lesions are dark brown with concentric rings, often with a yellow halo, on older tomato leaves."


@pytest.fixture
def kb(tmp_path):
    con = sqlite3.connect(tmp_path / "kb.sqlite")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(title, heading, text, site UNINDEXED, url UNINDEXED, "
                "kind UNINDEXED, tokenize='porter unicode61')")
    rows = [("Early blight of tomato", "Symptoms", TEXT, "ucipm", "https://ipm/eb", "symptom"),
            ("Early blight of tomato", "Management", "Rotate crops and remove infected debris after harvest " * 3,
             "ucipm", "https://ipm/eb", "management"),
            ("Late blight", "Description", "x" * 900, "tnau", "https://tnau/lb", "symptom")]
    con.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    con = sqlite3.connect(tmp_path / "names.sqlite")
    con.execute("CREATE TABLE names (source TEXT, id TEXT, accepted_id TEXT, name TEXT, norm TEXT, kind TEXT, lang TEXT, "
                "rank TEXT, kingdom TEXT, family TEXT)")
    con.executemany("INSERT INTO names VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("eppo", "ALTESO", "ALTESO", "Alternaria solani", "alternaria solani", "scientific", "", "species", "Fungi", "Pleosporaceae"),
        ("eppo", "c1", "ALTESO", "early blight", "early blight", "common", "en", "", "Fungi", ""),
        ("gbif", "9", "9", "Solanum lycopersicum", "solanum lycopersicum", "scientific", "", "species", "Plantae", "")])
    con.commit()
    con.close()
    (tmp_path / "manifest.json").write_text(json.dumps({"sites": {
        "ucipm": {"pages": 1, "sections": 2, "crawl": {"pages": 3, "errors": 1, "finished": "2026-11-03"}},
        "tnau": {"pages": 1, "sections": 1, "crawl": {"pages": 2, "errors": 0}}}}))
    return tmp_path


def test_site_overview(kb):
    rows = {r["key"]: r for r in kb_view.site_overview(kb)}
    assert rows["ucipm"]["pages downloaded"] == 3 and rows["ucipm"]["sections"] == 2 and rows["ucipm"]["site"] == "UC IPM"


def test_section_stats(kb):
    s = kb_view.section_stats(kb)
    by = {(r["site"], r["kind"]): r for r in s["by_kind"]}
    assert by[("ucipm", "symptom")]["sections"] == 1 and by[("ucipm", "management")]["pages"] == 1
    assert {(r["site"], r["chars"]): r["sections"] for r in s["lengths"]}[("tnau", "750–1000")] == 1
    assert kb_view.length_bin(5000) == "2000+" and kb_view.length_bin(0) == "0–250"


def test_names_stats(kb):
    rows = {(r["source"], r["kind"], r["language"]): r["names"] for r in kb_view.names_stats(kb)}
    assert rows[("eppo", "common", "English")] == 1 and rows[("eppo", "scientific", "-")] == 1


def test_find_pages_and_sections(kb):
    pages = kb_view.find_pages(kb, "early blight")
    assert [(p["url"], p["sections"]) for p in pages] == [("https://ipm/eb", 2)]
    assert kb_view.find_pages(kb, "blight", site="tnau")[0]["url"] == "https://tnau/lb"
    assert kb_view.find_pages(kb, "") == [] and kb_view.find_pages(kb, 'odd "quote') == []
    secs = kb_view.page_sections(kb, "Early blight of tomato", "https://ipm/eb")
    assert [x["heading"] for x in secs] == ["Symptoms", "Management"]


def test_lookup_preview(kb):
    out = kb_view.lookup_preview(kb, ["early blight", " nothing like it "], crop="tomato", task="disease")
    assert out["names"]["early blight"]["scientific_name"] == "Alternaria solani"
    assert out["names"]["nothing like it"] is None
    assert "local_kb" in out["found"]["early blight"] and out["found"]["nothing like it"] == {}
    assert "concentric rings" in out["text"] and "No results found for 'nothing like it'" in out["text"]


def test_lookup_limits_apply_and_are_restored(kb):
    from agml_agent import bench

    before = (bench.KB_INDEX, bench.RESULT_CHARS, bench.PER_CHUNK_CHARS, bench.KB_ONLY)
    two = kb_view.lookup_preview(kb, ["early blight"], crop="tomato", per_page=2)
    one = kb_view.lookup_preview(kb, ["early blight"], crop="tomato", per_page=1)
    assert len(two["found"]["early blight"]["local_kb"]) == 2 and len(one["found"]["early blight"]["local_kb"]) == 1
    assert len(kb_view.lookup_preview(kb, ["early blight"], sections=1)["found"]["early blight"]["local_kb"]) == 1
    short = kb_view.lookup_preview(kb, ["early blight"], crop="tomato", result_chars=300)
    assert len(short["text"]) < len(two["text"])
    capped = kb_view.lookup_preview(kb, ["a1aa", "b2bb", "c3cc", "d4dd", "e5ee"], max_candidates=4)
    assert capped["candidates"] == ["a1aa", "b2bb", "c3cc", "d4dd"] and "e5ee" not in capped["text"]
    assert (bench.KB_INDEX, bench.RESULT_CHARS, bench.PER_CHUNK_CHARS, bench.KB_ONLY) == before
