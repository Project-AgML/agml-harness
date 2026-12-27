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


Q_AW = "awned and awnless cultivars are grown"
Q_AWNED = "cultivar Y carries long awns"
Q_AWNLESS = "cultivar X has awnless ears"
_S = lambda q: {"ref": "https://doi.org/10.1/x", "quote": q, "accessed": "2026-12-21"}
FORMS = {"inflorescence": {
    "awned": {"description": "ear with long awns", "sources": [_S(Q_AW), _S(Q_AWNED)]},
    "awnless": {"description": "ear without awns", "types": ["semi_dwarf"], "sources": [_S(Q_AW), _S(Q_AWNLESS)]}}}


def _kb_forms(tmp_path) -> Path:
    p = _kb(tmp_path)
    con = sqlite3.connect(p)
    con.execute("UPDATE docs SET text = text || ?", (f" In both, {Q_AW}. Also {Q_AWNED}; and {Q_AWNLESS}.",))
    con.commit()
    con.close()
    return p


CHARS = {"https://doi.org/10.1/x": [{"name": "awned and awnless", "form": "inflorescence"}]}


def test_organ_forms_pass_and_are_listed(tmp_path):
    _write(tmp_path, dict(TWO, organ_forms=FORMS, characteristics=CHARS))
    r = pt.check(tmp_path, "Triticum aestivum", _kb_forms(tmp_path))
    assert r["ok"], r["errors"]
    assert r["organ_forms"] == {"inflorescence": ["awned", "awnless"]}
    assert "organ forms: inflorescence: awned, awnless" in pt.text(r)


def test_organ_form_quotes_are_looked_up(tmp_path):
    bad = yaml.safe_load(yaml.safe_dump(dict(TWO, organ_forms=FORMS)))
    bad["organ_forms"]["inflorescence"]["awned"]["sources"][0]["quote"] = "awns are 10 cm long"
    _write(tmp_path, bad)
    r = pt.check(tmp_path, "Triticum aestivum", _kb_forms(tmp_path))
    assert not r["ok"] and any("quote not found" in e for e in r["errors"])


def test_organ_form_problems_are_named():
    types = {"semi_dwarf", "tall"}
    one = {"inflorescence": {"awned": FORMS["inflorescence"]["awned"]}}
    assert any("at least two forms" in e for e in pt.form_problems(one, types))
    only_sd = {"inflorescence": {f: dict(v, types=["semi_dwarf"]) for f, v in FORMS["inflorescence"].items()}}
    assert any("no form occurs in plant type 'tall'" in e for e in pt.form_problems(only_sd, types))
    wrong = {"inflorescence": {f: dict(v, types=["landrace"]) for f, v in FORMS["inflorescence"].items()}}
    assert any("types: a list of plant types" in e for e in pt.form_problems(wrong, types))
    dup = {"inflorescence": FORMS["inflorescence"], "leaf": {"awned": FORMS["inflorescence"]["awned"],
                                                            "erect": FORMS["inflorescence"]["awned"]}}
    assert any("unique across organs" in e for e in pt.form_problems(dup, types))
    clash = {"inflorescence": {"tall": FORMS["inflorescence"]["awned"], "awnless": FORMS["inflorescence"]["awnless"]}}
    assert any("also a plant type" in e for e in pt.form_problems(clash, types))
    nosrc = {"inflorescence": {f: {"description": "x"} for f in ("awned", "awnless")}}
    assert any("sources" in e for e in pt.form_problems(nosrc, types))
    assert any("not an organ of the vocabulary" in e for e in pt.form_problems({"ear": FORMS["inflorescence"]},
                                                                                types, {"inflorescence"}))
    assert pt.form_problems(None, types) == []                          # no organ forms is allowed
    assert any("leave it out" in e for e in pt.form_problems({}, types))


def test_the_card_must_copy_the_chosen_organ_forms():
    doc = dict(TWO, organ_forms=FORMS)
    card = {"identity": {"plant_types": {"tall": {}, "semi_dwarf": {}}}}
    assert any("organ forms chosen in the types session" in e for e in pt.card_mismatch(card, doc))
    card["identity"]["organ_forms"] = FORMS
    assert pt.card_mismatch(card, doc) == []
    assert pt.card_mismatch({"identity": {"plant_types": {"tall": {}, "semi_dwarf": {}}, "organ_forms": FORMS}},
                            TWO)                                        # forms the types session did not choose


def test_organ_forms_grouped_by_aspect_in_plant_types():
    types = {"semi_dwarf", "tall"}
    wax = {"glaucous": dict(FORMS["inflorescence"]["awned"], description="bluish wax bloom"),
           "glossy": dict(FORMS["inflorescence"]["awnless"], description="plain green", types=None)}
    wax["glossy"].pop("types")
    grouped = {"inflorescence": {"awns": FORMS["inflorescence"], "wax": wax}}
    assert pt.form_problems(grouped, types) == []
    mixed = {"inflorescence": dict(FORMS["inflorescence"], wax=wax)}
    assert any("mixes forms" in e for e in pt.form_problems(mixed, types))
    doc = dict(TWO, organ_forms=grouped)
    card = {"identity": {"plant_types": {"tall": {}, "semi_dwarf": {}}, "organ_forms": grouped}}
    assert pt.card_mismatch(card, doc) == []
    card["identity"]["organ_forms"] = {"inflorescence": dict(FORMS["inflorescence"], **wax)}   # one flat list
    assert any("organ forms chosen in the types session" in e for e in pt.card_mismatch(card, doc))


def test_forms_resting_only_on_a_scale_quote_fail_the_types_check():
    """27 Dec, run 9: every ear shape quoted only one scoring scale, which shows none of them in bread wheat."""
    types = {"semi_dwarf", "tall"}
    scale = {"inflorescence": {f: dict(v, sources=[_S(Q_AW)]) for f, v in FORMS["inflorescence"].items()}}
    found = pt.form_problems(scale, types)
    assert sum("its only quote is shared by every form" in e for e in found) == 2, found
    assert not any("its only quote" in e for e in pt.form_problems(FORMS, types))


def test_each_source_of_a_form_lists_all_it_grades(tmp_path):
    """27 Dec: run 11's reader cited a guideline for ear shape, density and awns but never looked at the ear colour
    it also scores. Every source a form cites must list what it grades, each to a form aspect or considered."""
    kb_path = _kb_forms(tmp_path)
    _write(tmp_path, dict(TWO, organ_forms=FORMS))
    assert any(e.startswith("characteristics: for every source") for e in pt.check(tmp_path, "Triticum aestivum",
                                                                                     kb_path)["errors"])
    _write(tmp_path, dict(TWO, organ_forms=FORMS, characteristics={"https://doi.org/10.9/other": [
        {"name": "x", "form": "inflorescence"}]}))
    errs = pt.check(tmp_path, "Triticum aestivum", kb_path)["errors"]
    assert any("10.1/x is cited in organ_forms but lists no characteristics" in e for e in errs)
    assert any("10.9/other is not in the KB" in e for e in errs)
    # a name the source does not use, a considered entry that does not exist, and both form and considered
    bad = {"https://doi.org/10.1/x": [{"name": "awned and awnless", "form": "inflorescence"},
                                      {"name": "ear colour", "considered": "colour"},
                                      {"name": "awnless ears", "form": "inflorescence", "considered": "winter_vs_spring"}]}
    _write(tmp_path, dict(TWO, organ_forms=FORMS, characteristics=bad))
    errs = pt.check(tmp_path, "Triticum aestivum", kb_path)["errors"]
    assert any("'ear colour' not found in the source's text" in e for e in errs)
    assert any("considered 'colour' is not an entry of considered" in e for e in errs)
    assert any("give one of form" in e for e in errs)
    # every aspect must be named by a characteristic; one going to considered is fine
    ok = {"https://doi.org/10.1/x": [{"name": "awned and awnless", "form": "inflorescence"},
                                     {"name": "tall landraces", "considered": "winter_vs_spring"}]}
    _write(tmp_path, dict(TWO, organ_forms=FORMS, characteristics=ok))
    assert pt.check(tmp_path, "Triticum aestivum", kb_path)["ok"]
    only_considered = {"https://doi.org/10.1/x": [{"name": "awned and awnless", "considered": "winter_vs_spring"}]}
    _write(tmp_path, dict(TWO, organ_forms=FORMS, characteristics=only_considered))
    assert any("organ_forms.inflorescence: no characteristic" in e
               for e in pt.check(tmp_path, "Triticum aestivum", kb_path)["errors"])
