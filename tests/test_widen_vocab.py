"""cards/widen_vocab.py: terms only added, PO/TO selection, quotes as the KB has them."""
import importlib.util
import sqlite3
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("widen", ROOT / "cards/widen_vocab.py")
wv = importlib.util.module_from_spec(spec); spec.loader.exec_module(wv)

ONTO = {
    "PO:0009008": "PO:0009008 plant organ. Definition: A multi-tissue plant structure. Is a: PO:0025496 (multi-tissue plant structure).",
    "PO:0009047": "PO:0009047 stem. Definition: A shoot axis (PO:0025029) that is the primary axis of a plant. Synonyms: culm (exact); trunk (narrow). Is a: PO:0025029 (shoot axis).",
    "PO:0025029": "PO:0025029 shoot axis. Definition: A plant axis that is part of a shoot system. Is a: PO:0009008 (plant organ).",
    "PO:0004547": "PO:0004547 corm. Definition: A shoot axis that is short, swollen and underground. Is a: PO:0025029 (shoot axis). Part of: PO:0009047 (stem).",
    "PO:0000001": "PO:0000001 antheridium. Definition: A moss organ. Is a: PO:0009008 (plant organ).",
    "PO:0000002": "PO:0000002 stem stele. Definition: An internal part. Is a: PO:0009008 (plant organ).",
    "PO:0009001": "PO:0009001 fruit. Definition: A ripened ovary. Is a: PO:0025496 (multi-tissue plant structure).",
    "PO:0030108": "PO:0030108 berry fruit. Definition: A fleshy fruit. Is a: PO:0009001 (fruit).",
    "TO:0000017": "TO:0000017 plant morphology trait. Definition: A trait of form. Is a: TO:0000387 (plant trait).",
    "TO:0000001": "TO:0000001 corm diameter. Definition: A trait which is the diameter of the corm (PO:0004547). Is a: TO:0000017 (plant morphology trait).",
    "TO:0000002": "TO:0000002 fruit color. Definition: A trait which is the color of the fruit (PO:0009001). Is a: TO:0000017 (plant morphology trait).",
    "TO:0000003": "TO:0000003 fruit length to width ratio. Definition: A ratio of the fruit (PO:0009001). Is a: TO:0000017 (plant morphology trait).",
    "TO:0000004": "TO:0000004 fruit shape. Definition: The shape of the fruit (PO:0009001). Is a: TO:0000017 (plant morphology trait).",
    "TO:0000005": "TO:0000005 stem height. Definition: A trait which is the height of the stem (PO:0009047). Is a: TO:0000017 (plant morphology trait).",
}


@pytest.fixture
def kb(tmp_path):
    db = tmp_path / "kb.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE docs (title TEXT, heading TEXT, text TEXT, site TEXT, url TEXT, kind TEXT)")
    con.executemany("INSERT INTO docs VALUES (?, ?, ?, 'ontologies', ?, 'other')",
                    [(h, h, t, "http://purl.obolibrary.org/obo/" + h.replace(":", "_")) for h, t in ONTO.items()])
    for fid, (_, title, quote) in wv.FORMS.items():
        con.execute("INSERT INTO docs VALUES (?, '', ?, 'wikipedia', '', 'other')", (title, "Intro. " + quote + " More."))
    con.commit()
    return db


EXISTING_ORGANS = {"plant": {"part_of": None, "po": "PO:0000003"},
                   "stem": {"part_of": "plant", "po": "PO:0009047", "definition": "hand-written"}}
EXISTING_TRAITS = {"stem_height_hand": {"organ": "stem", "co": "TO:0000005", "measure": "by hand"}}


def test_ontology_parsing(kb):
    o = wv.load_ontologies(kb)
    assert o["PO:0009047"]["name"] == "stem" and o["PO:0009047"]["synonyms"] == ["culm"]
    assert o["PO:0004547"]["isa"] == ["PO:0025029"] and o["PO:0004547"]["partof"] == ["PO:0009047"]
    assert o["PO:0009047"]["head"] == ("PO:0009047 stem. Definition: A shoot axis (PO:0025029) that is the primary "
                                      "axis of a plant.")


def test_organs_only_added_and_filtered(kb):
    o = wv.load_ontologies(kb)
    organs = wv.widen_organs(o, EXISTING_ORGANS)
    assert organs["stem"] == EXISTING_ORGANS["stem"]                         # untouched, same id
    assert organs["corm"]["part_of"] == "stem" and organs["corm"]["po"] == "PO:0004547"
    assert organs["berry_fruit"]["part_of"] == "plant"                       # no part_of: whole plant
    assert "antheridium" not in organs and "stem_stele" not in organs        # moss organ, internal part
    q = organs["corm"]["sources"][0]
    assert q["quote"] in ONTO["PO:0004547"] and q["ref"].endswith("PO_0004547")


def test_traits_only_added_and_typed(kb):
    o = wv.load_ontologies(kb)
    organs = wv.widen_organs(o, EXISTING_ORGANS)
    traits = wv.widen_traits(o, EXISTING_TRAITS, organs)
    assert traits["stem_height_hand"] == EXISTING_TRAITS["stem_height_hand"] and "stem_height" not in traits
    assert traits["corm_diameter"]["organ"] == "corm" and traits["corm_diameter"]["units"] == ["m"]
    assert traits["corm_diameter"]["measure_from"] == "template" and "diameter" in traits["corm_diameter"]["measure"]
    assert traits["fruit_color"]["category"] == "optics"
    assert not any(k.startswith("fruit_length") or k == "fruit_shape" for k in traits)   # ratio, not a measure


def test_forms_quote_must_be_in_the_kb(kb):
    forms = wv.widen_forms({"upright_herb": {"description": "x"}}, kb)
    assert {"vine", "tree", "tuberous_herb", "upright_herb"} <= set(forms)
    sqlite3.connect(kb).execute("DELETE FROM docs WHERE title='Tree'").connection.commit()
    with pytest.raises(ValueError, match="forms.tree"):
        wv.widen_forms({}, kb)


def test_widened_vocab_validates(kb, tmp_path):
    from agml_agent import cards
    v = tmp_path / "vocab"
    import shutil
    shutil.copytree(ROOT / "cards/vocab", v)
    o = wv.load_ontologies(kb)
    load = lambda n: yaml.safe_load((v / f"{n}.yaml").read_text())[n]
    organs = wv.widen_organs(o, load("organs"))
    traits = wv.widen_traits(o, load("traits"), organs)
    for n, d in (("organs", organs), ("traits", traits), ("forms", wv.widen_forms(load("forms"), kb))):
        (v / f"{n}.yaml").write_text(yaml.safe_dump({n: d}, sort_keys=False))
    assert cards.validate_vocab(cards.load_vocab(v)) == []
