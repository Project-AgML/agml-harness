"""KB releases (content hash, independent of build order) and the crop-card MCP tools, on tiny KBs in tmp_path."""

import gzip
import json
import os

import pytest

from agml_agent import cards, kb, kb_release

ROWS = [{"site": "a", "url": "u1", "title": "Banana", "heading": "Description", "kind": "other",
         "text": "The banana plant grows to 5 m with a pseudostem of rolled leaf sheaths, and bunches of fingers."},
        {"site": "b", "url": "u2", "title": "Wheat", "heading": "Spike", "kind": "other",
         "text": "Bread wheat spikes carry 15 to 25 spikelets, each with two to six florets, awned or awnless."}]


def write_kb(root, rows):
    """docs.jsonl.gz and kb.sqlite as the build writes them, plus a manifest."""
    import sqlite3
    root.mkdir(parents=True, exist_ok=True)
    with gzip.open(root / "docs.jsonl.gz", "wt") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (root / "kb.sqlite").unlink(missing_ok=True)
    con = sqlite3.connect(root / "kb.sqlite")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(title, heading, text, site UNINDEXED, url UNINDEXED, "
                "kind UNINDEXED, tokenize='porter unicode61')")
    con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)",
                    [(x["title"], x["heading"], x["text"], x["site"], x["url"], x["kind"]) for x in rows])
    con.commit()
    con.close()
    (root / "manifest.json").write_text(json.dumps({"built": "2026-12-09", "sites": {}}))


def test_content_hash_ignores_order_but_not_content(tmp_path):
    write_kb(tmp_path / "a", ROWS)
    write_kb(tmp_path / "b", ROWS[::-1])
    write_kb(tmp_path / "c", [ROWS[0], {**ROWS[1], "text": ROWS[1]["text"] + " More."}])
    ha, n = kb_release.content_hash(tmp_path / "a")
    assert n == 2 and ha == kb_release.content_hash(tmp_path / "b")[0]
    assert ha != kb_release.content_hash(tmp_path / "c")[0]


def test_release_records_and_detects_change(tmp_path):
    root = tmp_path / "kb"
    write_kb(root, ROWS)
    r = kb_release.release(root, note="test", by="me")
    assert r["id"].startswith("kb-") and len(r["id"]) == 15
    assert (root / "releases" / f"{r['id']}.json").exists()
    assert "kb_sites.yaml" in r["config_sha256"] and "commit" in r["code"]
    assert kb_release.current(root)["changed_since"] is False
    assert cards.kb_release_of(root / "kb.sqlite") == r["id"]
    write_kb(root, ROWS + [{**ROWS[0], "url": "u3"}])          # the KB grows; the manifest is rewritten too
    m = json.loads((root / "manifest.json").read_text())
    m["release"] = json.loads((root / "releases" / f"{r['id']}.json").read_text()) | {"docs": {"bytes": 0, "mtime": 0}}
    (root / "manifest.json").write_text(json.dumps(m))
    assert kb_release.current(root)["changed_since"] is True
    assert "changed since" in cards.kb_release_of(root / "kb.sqlite")


def test_no_release_yet(tmp_path):
    write_kb(tmp_path / "kb", ROWS)
    assert kb_release.current(tmp_path / "kb") is None
    assert cards.kb_release_of(tmp_path / "kb" / "kb.sqlite").startswith("none")


def test_mcp_crop_card_tools(tmp_path, monkeypatch):
    """The MCP tools call the same functions as the commands, on the KB in $AGML_KB."""
    import asyncio
    from agml_agent import mcp_server as m
    root = tmp_path / "kb"
    write_kb(root, ROWS)
    monkeypatch.setenv("AGML_KB", str(root))
    names = {t.name for t in asyncio.run(m.mcp.list_tools())}
    assert {"kb_search", "kb_name", "kb_release_info", "papers_count", "papers_coverage", "papers_add",
            "validate_card", "library_check"} <= names
    hits = m.kb_search("banana")
    assert hits and hits[0]["url"] == "u1"
    assert [{k: v for k, v in h.items() if k != "text_chars"} for h in hits] == kb.KB(root).search(["banana"], "", 4)
    assert hits[0]["text_chars"] == len(hits[0]["text"])                  # short sections come back whole
    listing = m.kb_read("u1")
    assert listing["ok"] and listing["list"][0]["heading"] == "Description"
    part = m.kb_read("u1", section=0, start=4, chars=6)
    assert part["text"] == "banana" and part["next_start"] == 10
    assert m.kb_read("u1", contains="pseudostem")["list"][0]["snippet"].startswith("The banana")
    assert m.kb_read("nope")["ok"] is False
    assert m.kb_release_info() is None
    kb_release.release(root)
    assert m.kb_release_info()["changed_since"] is False
    out = m.validate_card(os.path.join(os.path.dirname(__file__), "..", "tests/fixtures/manual/crops/musaceae/musa_acuminata.yaml"),
                          vocab_dir=os.path.join(os.path.dirname(__file__), "..", "cards/vocab"))
    assert out["ok"] is False and any("not in the KB" in e for e in out["errors"])   # the tiny KB lacks its sources
    assert out["kb_release"].startswith("kb-")
