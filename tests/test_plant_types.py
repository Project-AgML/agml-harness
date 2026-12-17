import sqlite3
from pathlib import Path

import yaml

from agml_agent import plant_types as pt
from agml_agent import runs

Q_SD = "Rht dwarfing genes reduce plant height of semi-dwarf wheat"
Q_T = "tall landraces without dwarfing genes"


def _kb(tmp_path) -> Path:
    p = tmp_path / "kb.sqlite"
    if p.exists():
        return p
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE docs (url TEXT, text TEXT)")
    con.execute("INSERT INTO docs VALUES (?, ?)", ("https://doi.org/10.1/x", f"In this panel {Q_SD}, unlike {Q_T}."))
    con.commit()
    con.close()
    return p


def _src(q):
    return [{"ref": "https://doi.org/10.1/x", "quote": q, "accessed": "2026-12-17"}]


def _write(run: Path, doc) -> Path:
    p = pt.types_path(run, "Triticum aestivum")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(doc))
    return p


TWO = {"crop": "Triticum aestivum",
       "types": {"semi_dwarf": {"description": "shorter stem (Rht genes)", "sources": _src(Q_SD)},
                 "tall": {"description": "full-length stem", "sources": _src(Q_T)}},
       "considered": {"winter_vs_spring": {"why": "a sowing habit, not a structural form"}}}


def test_two_sourced_types_pass(tmp_path):
    _write(tmp_path, TWO)
    r = pt.check(tmp_path, "Triticum aestivum", _kb(tmp_path))
    assert r["ok"], r["errors"]
    assert r["types"] == ["semi_dwarf", "tall"]
    assert "PASS" in pt.text(r)


def test_one_type_must_say_what_it_considered(tmp_path):
    one = {"crop": "Triticum aestivum", "types": {"bread_wheat": {"description": "all wheat", "sources": _src(Q_T)}}}
    _write(tmp_path, one)
    r = pt.check(tmp_path, "Triticum aestivum", _kb(tmp_path))
    assert not r["ok"] and any("one plant type" in e for e in r["errors"])
    one["considered"] = {"height_class": {"why": "no source describes a structural difference"}}
    _write(tmp_path, one)
    assert pt.check(tmp_path, "Triticum aestivum", _kb(tmp_path))["ok"]


def test_a_quote_not_in_the_kb_fails(tmp_path):
    bad = yaml.safe_load(yaml.safe_dump(TWO))
    bad["types"]["tall"]["sources"] = _src("tall wheat is three metres high")
    _write(tmp_path, bad)
    r = pt.check(tmp_path, "Triticum aestivum", _kb(tmp_path))
    assert not r["ok"] and any("quote not found" in e for e in r["errors"])


def test_missing_parts_are_named():
    errs = pt.problems({"types": {"Semi Dwarf": {"description": ""}}, "considered": {"x": {}}})
    assert any("snake_case" in e for e in errs)
    assert any("description" in e for e in errs)
    assert any("sources" in e for e in errs)
    assert any("considered.x" in e for e in errs)
    assert pt.problems({"types": {}}) and pt.problems([])


def test_no_file_fails(tmp_path):
    r = pt.check(tmp_path, "Triticum aestivum", None)
    assert not r["ok"] and "no plant types file" in r["errors"][0]


def test_the_card_must_use_exactly_the_chosen_types():
    card = {"identity": {"plant_types": {"bread_wheat": {"description": "all"}}}}
    errs = pt.card_mismatch(card, TWO)
    assert any("missing semi_dwarf, tall" in e for e in errs)
    assert any("bread_wheat is not one of" in e for e in errs)
    good = {"identity": {"plant_types": {"tall": {}, "semi_dwarf": {}}}}
    assert pt.card_mismatch(good, TWO) == []
    assert pt.card_mismatch(card, None) == []          # no types session: nothing to match


def test_validate_card_reports_the_mismatch(tmp_path, monkeypatch):
    from agml_agent import mcp_server
    _write(tmp_path, TWO)
    card = tmp_path / "card.yaml"
    card.write_text(yaml.safe_dump({"identity": {"accepted_name": "Triticum aestivum",
                                                 "plant_types": {"bread_wheat": {"description": "all"}}}}))
    monkeypatch.setattr(runs, "active", lambda: tmp_path)
    from agml_agent import cards
    monkeypatch.setattr(cards, "load_vocab", lambda *a, **k: None)
    monkeypatch.setattr(cards, "validate_card", lambda *a, **k: [])
    monkeypatch.setattr(cards, "build_problems", lambda c: ([], []))
    r = mcp_server.validate_card(str(card), vocab_dir=str(tmp_path), check_quotes=False)
    assert not r["ok"] and any("missing semi_dwarf, tall" in e for e in r["errors"])


def test_the_types_session_writes_no_card(tmp_path, monkeypatch):
    p = tmp_path / "cards" / "crops" / "poaceae" / "triticum_aestivum.yaml"
    monkeypatch.setenv("AGML_SESSION", "types")
    assert "types session" in runs._writable(p, tmp_path)
    assert runs._writable(pt.types_path(tmp_path, "Triticum aestivum"), tmp_path) is None
    monkeypatch.setenv("AGML_SESSION", "read")
    assert runs._writable(p, tmp_path) is None
