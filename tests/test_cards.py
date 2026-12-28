import copy
from pathlib import Path

import pytest

from agml_agent import cards

# The card tests use a fixed hand-written vocab (fixtures), so they do not change as the real vocab grows.
VOCAB = cards.load_vocab(Path(__file__).parent / "fixtures" / "cards_vocab")
REAL_VOCAB = Path(__file__).parents[1] / "cards" / "seed"   # the blank seed (BBCH + plant); the grown vocabulary is cards/vocab
SRC = [{"ref": "https://example.org/wheat", "quote": "Spikes carry 15 to 25 spikelets.", "accessed": "2026-12-07"}]
CARD = {
    "identity": {"accepted_name": "Triticum aestivum", "family": "Poaceae", "form": "tillering_grass",
                 "groups": {"semi_dwarf": "carries Rht dwarfing alleles"}},
    "organs": {"stem": "plant", "tiller": "plant", "leaf": "stem", "leaf_lamina": "leaf",
               "inflorescence": "stem", "spikelet": "inflorescence"},
    "development": {"scale": "Zadoks", "stages": [{"bbch": 5, "local": "Z50-59",
                                                  "days_after_sowing": {"min": 55, "max": 70}, "sources": SRC}]},
    "traits": [{"trait": "spikelets_per_inflorescence", "min": 15, "typical": 20, "max": 25, "unit": "count",
                "group": "semi_dwarf", "stage": 7, "sources": SRC}],
    "conditions": [{"id": "nitrogen_deficiency", "kind": "nutrient",
                    "effects": [{"trait": "leaf_chlorophyll", "change": "decrease"}], "sources": SRC}],
}


def errs(card, path=None):
    return cards.validate_card(card, VOCAB, path)


def edited(fn):
    c = copy.deepcopy(CARD)
    fn(c)
    return c


def test_valid_card_and_path():
    assert errs(CARD) == []
    assert cards.card_path(CARD) == "crops/poaceae/triticum_aestivum.yaml"
    assert errs(CARD, Path("cards/crops/poaceae/triticum_aestivum.yaml")) == []
    assert any("file should be at" in e for e in errs(CARD, Path("cards/crops/wheat.yaml")))


@pytest.mark.parametrize("fn, expect", [
    (lambda c: c["traits"][0].update(sources=[]), "no sources"),
    (lambda c: c["traits"][0]["sources"][0].update(quote=" "), "empty quote"),
    (lambda c: c["traits"][0]["sources"][0].update(ref="a book"), "ref must be a url"),
    (lambda c: c["traits"][0]["sources"][0].update(accessed="last week"), "accessed must be"),
    (lambda c: c["traits"][0].update(trait="spike_colourfulness"), "not in traits vocab"),
    (lambda c: c["traits"][0].update(min=30), "min <= typical <= max"),
    (lambda c: c["traits"][0].pop("max"), "needs min and max"),
    (lambda c: c["traits"][0].update(unit="m"), "unit 'm' not one of"),
    (lambda c: c["traits"][0].update(stage=12), "stage must be BBCH"),
    (lambda c: c["traits"][0].update(group="landrace"), "not in identity.plant_types"),
    (lambda c: c["traits"].append(dict(CARD["traits"][0], trait="awn_length", unit="m")), "not an organ of this card"),
    (lambda c: c["organs"].update(spikelet="panicle"), "parent 'panicle'"),
    (lambda c: c["organs"].update(glume="spikelet"), "not in organs vocab"),
    (lambda c: c["identity"].update(form="shrub"), "unknown form"),
    (lambda c: c["identity"].pop("family"), "identity.family: missing"),
    (lambda c: c["development"]["stages"][0].update(bbch=10), "bbch must be"),
    (lambda c: c["conditions"][0].update(kind="sadness"), "kind must be"),
    (lambda c: c["conditions"][0]["effects"][0].update(change="worse"), "change must be"),
    (lambda c: c.update(appearance={}), "unknown section"),
])
def test_each_problem_is_reported(fn, expect):
    found = errs(edited(fn))
    assert any(expect in e for e in found), found


def test_fixture_vocab_is_consistent():
    for name, o in VOCAB.organs.items():
        assert o["part_of"] is None or o["part_of"] in VOCAB.organs, name
    for name, t in VOCAB.traits.items():
        assert t["organ"] in VOCAB.organs and t["units"] and t["measure"], name
    assert set(VOCAB.stages) == set(range(10))


def test_real_vocab_is_sourced():
    assert cards.validate_vocab(cards.load_vocab(REAL_VOCAB)) == []


def test_vocab_problems_are_reported():
    v = cards.load_vocab(REAL_VOCAB)
    v.organs = dict(v.organs, spike={"part_of": "stem", "added_by": "botanist", "added": "2026-12-07", "sources": SRC},
                    awn={"part_of": "spike", "added_by": "", "added": "soon", "sources": []})
    v.traits = {"awn_length": {"organ": "awn", "category": "length", "units": [], "measure": " ",
                               "added_by": "botanist", "added": "2026-12-07", "sources": SRC}}
    v.stages = {k: s for k, s in v.stages.items() if k != 9}
    found = cards.validate_vocab(v)
    for expect in ["stages: must be BBCH 0-9", "organs.spike: part_of 'stem'", "organs.awn: no sources",
                   "organs.awn: added_by missing", "organs.awn: added must be", "traits.awn_length: category",
                   "traits.awn_length: units missing", "traits.awn_length: measure missing"]:
        assert any(expect in e for e in found), (expect, found)
    assert not any("organs.spike: no sources" in e for e in found)


def test_check_quotes(tmp_path):
    import sqlite3
    db = tmp_path / "kb.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE docs (title, heading, text, site, url, kind)")
    con.execute("INSERT INTO docs VALUES ('t', 'h', 'Spikes carry 15 to\n25 spikelets.', 's', 'https://example.org/wheat', 'other')")
    con.execute("INSERT INTO docs VALUES ('t', 'h', 'Awns were 3 to 10 cm long.', 'papers', 'https://doi.org/10.1/x', 'other')")
    con.commit()
    assert cards.check_quotes(CARD, db) == []
    card = edited(lambda c: c["traits"].append(dict(c["traits"][0], sources=[
        {"ref": "doi:10.1/x", "quote": "awns were 3 to 10 cm", "accessed": "2026-12-08"},
        {"ref": "doi:10.1/x", "quote": "awns were 5 cm", "accessed": "2026-12-08"},
        {"ref": "https://example.org/other", "quote": "x", "accessed": "2026-12-08"}])))
    found = cards.check_quotes(card, db)
    assert len(found) == 2 and "quote not found" in found[0] and "is not in the KB" in found[1]


def test_relations_validated():
    from agml_agent.cards import _relations
    v = cards.load_vocab(Path("cards/vocab"))
    src = [{"ref": "doi:10.1/x", "quote": "q", "accessed": "2026-12-08"}]
    card = {"traits": [{"trait": "plant_height", "unit": "m"}, {"trait": "stem_node_number", "unit": "count"},
                       {"trait": "internode_length", "unit": "m"}]}
    ok = [{"kind": "ratio", "trait": "internode_length", "of": ["plant_height", "stem_node_number"], "sources": src},
          {"kind": "correlation", "traits": ["plant_height", "stem_node_number"], "r": 0.69, "sources": src}]
    assert _relations({**card, "relations": ok}, v) == []
    bad = [{"kind": "ratio", "trait": "internode_length", "of": ["stem_node_number", "plant_height"], "sources": src},
           {"kind": "correlation", "traits": ["plant_height", "stem_node_number"], "r": 1.2, "sources": src},
           {"kind": "correlation", "traits": ["stem_node_number", "plant_height"], "r": 0.5},
           {"kind": "correlation", "traits": ["plant_height", "leaflet_length"], "r": 0.1, "sources": src},
           {"kind": "regression"}]
    errs = _relations({**card, "relations": bad}, v)
    assert any("a ratio of two traits" in e for e in errs) and any("between -1 and 1" in e for e in errs)
    assert any("listed twice" in e for e in errs) and any("no sources" in e for e in errs)
    assert any("not traits of this card" in e for e in errs) and any("kind must be" in e for e in errs)


def test_unitless_ratio_relation():
    from agml_agent.cards import _relations
    v = cards.load_vocab(Path("cards/vocab"))
    src = [{"ref": "doi:10.1/x", "quote": "q", "accessed": "2026-12-08"}]
    card = {"traits": [{"trait": "flag_leaf_length", "unit": "m"}, {"trait": "flag_leaf_width", "unit": "m"},
                       {"trait": "flag_leaf_length_width_ratio", "unit": "ratio"}]}
    ok = {"kind": "ratio", "trait": "flag_leaf_length_width_ratio", "of": ["flag_leaf_length", "flag_leaf_width"],
          "sources": src}
    assert _relations({**card, "relations": [ok]}, v) == []


def test_architecture_rows():
    c = copy.deepcopy(CARD)
    c["architecture"] = [{"organ": "inflorescence", "attached_to": "stem", "position": "top", "direction": "erect", "sources": SRC},
                         {"organ": "spikelet", "attached_to": "inflorescence", "arrangement": "distichous", "sources": SRC}]
    assert errs(c) == []
    c["architecture"] += [
        {"organ": "fruit", "attached_to": "stem", "position": "top", "sources": SRC},                 # not an organ of the card
        {"organ": "leaf", "attached_to": "root", "direction": "up", "sources": SRC},                  # bad on, bad direction
        {"organ": "tiller", "attached_to": "plant", "sources": SRC},                                  # says nothing
        {"organ": "leaf", "attached_to": "stem", "arrangement": "spiral", "angle": 30},               # unknown key, no sources
    ]
    e = errs(c)
    assert any("architecture[2]" in x and "not an organ" in x for x in e)
    assert any("architecture[3]" in x and "attached_to 'root'" in x for x in e)
    assert any("architecture[3]" in x and "direction must be one of" in x for x in e)
    assert any("architecture[4]" in x and "at least one of" in x for x in e)
    assert any("architecture[5]" in x and "unknown keys ['angle']" in x for x in e)
    assert any("architecture[5]" in x and "no sources" in x for x in e)
    c["architecture"] = [{"organ": "spikelet", True: "inflorescence", "arrangement": "distichous", "sources": SRC}]
    assert any("not on:" in x for x in errs(c))
    c["architecture"] = {"inflorescence": "top"}
    assert "architecture: must be a list of rows" in errs(c)


def test_architecture_posture_ends_in_absent():
    c = copy.deepcopy(CARD)
    c["architecture"] = [
        {"organ": "stem", "attached_to": "plant", "direction": "erect", "ends_in": "inflorescence", "sources": SRC},
        {"organ": "inflorescence", "attached_to": "stem", "position": "top", "posture": "nodding", "sources": SRC},
        {"organ": "awn", "absent": True, "context": "awnless", "sources": SRC},       # a vocab organ the crop lacks
    ]
    assert errs(c) == []
    c["architecture"] += [
        {"organ": "stem", "attached_to": "plant", "ends_in": "flower_x", "posture": "droopy", "sources": SRC},
        {"organ": "leaf", "absent": True, "sources": SRC},                            # an organ of the card
        {"organ": "no_such_organ", "absent": True, "position": "top"},                 # unknown, extra key, no sources
        {"organ": "awn", "absent": "no", "sources": SRC},
    ]
    e = errs(c)
    assert any("architecture[3]" in x and "ends_in must be" in x for x in e)
    assert any("architecture[3]" in x and "posture must be one of" in x for x in e)
    assert any("architecture[4]" in x and "cannot be absent" in x for x in e)
    assert any("architecture[5]" in x and "not in the organs vocab" in x for x in e)
    assert any("architecture[5]" in x and "only organ, group" in x for x in e)
    assert any("architecture[5]" in x and "no sources" in x for x in e)
    assert any("architecture[6]" in x and "absent must be true" in x for x in e)


NEW_TRAIT = {"organ": "inflorescence", "category": "size", "units": ["m"], "measure": "base to tip of the awn",
             "definition": "length of an awn", "sources": SRC, "added_by": "agent", "added": "2026-12-11"}


def test_new_terms_extend_the_fixed_vocab():
    c = copy.deepcopy(CARD)
    c["new_terms"] = {"traits": {"awn_length_x": NEW_TRAIT}}
    c["traits"].append({"trait": "awn_length_x", "min": 0.03, "max": 0.1, "unit": "m", "sources": SRC})
    assert errs(c) == []
    bad = copy.deepcopy(c)
    bad["new_terms"]["traits"]["awn_length_x"] = {**NEW_TRAIT, "measure": "", "organ": "no_such_organ"}
    bad["new_terms"]["organs"] = {"stem": {"part_of": None, "sources": SRC, "added_by": "a", "added": "2026-12-11"}}
    e = errs(bad)
    assert any("new_terms.traits.awn_length_x: measure missing" in x for x in e)
    assert any("new_terms.traits.awn_length_x: organ 'no_such_organ'" in x for x in e)
    assert any("new_terms.organs.stem: already in the vocabulary" in x for x in e)
    c2 = copy.deepcopy(CARD)
    c2["traits"].append({"trait": "awn_length_x", "min": 0.03, "max": 0.1, "unit": "m", "sources": SRC})
    assert any("not in traits vocab" in x for x in errs(c2))          # without new_terms the id is unknown
    assert any("new_terms: a mapping" in x for x in errs({**CARD, "new_terms": {"stages": {}}}))


def test_promote_terms(tmp_path):
    import importlib.util, shutil, yaml
    spec = importlib.util.spec_from_file_location("promote", Path(__file__).parents[1] / "cards/promote_terms.py")
    pr = importlib.util.module_from_spec(spec); spec.loader.exec_module(pr)
    vdir = tmp_path / "vocab"; shutil.copytree(Path(__file__).parent / "fixtures" / "cards_vocab", vdir)
    c = copy.deepcopy(CARD)
    c["new_terms"] = {"traits": {"awn_length_x": NEW_TRAIT}}
    c["traits"].append({"trait": "awn_length_x", "min": 0.03, "max": 0.1, "unit": "m", "sources": SRC})
    cf = tmp_path / "card.yaml"; cf.write_text(yaml.safe_dump(c, sort_keys=False))
    before = cards.vocab_hash(vdir)
    assert pr.promote(cf, vdir, "reviewer", today="2026-12-11") == ["traits.awn_length_x"]
    v = cards.load_vocab(vdir)
    assert v.traits["awn_length_x"]["promoted_by"] == "reviewer" and cards.vocab_hash(vdir) != before
    assert cards.validate_card(yaml.safe_load(cf.read_text()), v) == []   # the card stays valid as it is
    assert pr.promote(cf, vdir, "reviewer") == []                          # nothing left to promote


def test_search_vocab():
    v = cards.load_vocab(Path(__file__).resolve().parents[1] / "cards/vocab")
    hits = cards.search_vocab(v, "flag leaf length")
    assert hits[0]["id"] == "flag_leaf_length" and hits[0]["kind"] == "traits" and "measure" in hits[0]
    assert all(h["kind"] == "organs" for h in cards.search_vocab(v, "leaf", kind="organs"))
    assert cards.search_vocab(v, "leaf", kind="organs")[0]["id"] == "leaf"          # exact id first
    assert cards.search_vocab(v, "no such thing at all") == []


def test_architecture_shape():
    c = copy.deepcopy(CARD)
    c["architecture"] = [{"organ": "inflorescence", "attached_to": "stem", "position": "top",
                          "shape": "a dense spike of spikelets, two rows, awns longer than the spike", "sources": SRC}]
    assert errs(c) == []
    for bad in ("curved", ["a", "list"], " ".join(["word"] * 41)):
        c["architecture"][0]["shape"] = bad
        assert any("shape is one sentence" in x for x in errs(c)), bad


def test_build_sizes_of_the_growth_form():
    """A card for a library gives the sizes its growth form is built from, or says in build_gaps why the KB has
    none (an agent's banana card had no leaf blade, petiole or finger size). One source is a warning."""
    def row(t, refs):
        return {"trait": t, "min": 1, "max": 2, "unit": "m",
                "sources": [{"ref": r, "quote": "from 1 to 2 m", "accessed": "2026-12-14"} for r in refs]}
    need = cards.BUILD_TRAITS["giant_herb"]
    card = {"identity": {"form": "giant_herb"}, "traits": [row(t, ["a", "b"]) for t in need[1:]],
            "notes": "no correlation table in the knowledge base"}
    err, warn = cards.build_problems(card)
    assert err == [f"build size {need[0]} missing: a plant of form giant_herb is built from it; give its range "
                   f"with sources, or say in build_gaps why the knowledge base has none"] and warn == []
    card["build_gaps"] = {need[0]: "no measured value for it in any source of the KB"}
    assert cards.build_problems(card) == ([], [])
    card["traits"][0] = row(need[1], ["only"])
    err, warn = cards.build_problems(card)
    assert any(f"build size {need[1]}: one source only (only)" in e for e in err) and warn == []
    card["single_source"] = {need[1]: "only one study in the knowledge base measures it"}
    err, warn = cards.build_problems(card)
    assert err == [] and warn == [f"build size {need[1]}: one source only (only): only one study in the "
                                  f"knowledge base measures it"]
    card["single_source"] = {"fruit_diameter": "only one study in the knowledge base"}
    assert "single_source.fruit_diameter: only for build sizes" in cards.build_problems(card)[0][0]
    del card["single_source"]; card["traits"][0] = row(need[1], ["a", "b"])
    card["build_gaps"] = {need[0]: "none"}                                        # a reason, not a word
    assert "build_gaps: a mapping" in cards.build_problems(card)[0][0]
    card["build_gaps"] = {need[1]: "no measured value for it anywhere"}          # but the card has it
    assert any("the card has a value for it" in e for e in cards.build_problems(card)[0])
    assert cards.build_problems({"identity": {"form": "vine"}}) == ([], [])      # forms without a list


def typed(c):
    c["identity"].pop("groups")
    c["identity"]["plant_types"] = {"semi_dwarf": {"description": "short stems from Rht dwarfing alleles",
                                                   "sources": SRC}}
    c["traits"][0]["plant_type"] = c["traits"][0].pop("group")


def test_plant_types():
    card = edited(typed)
    assert errs(card) == []
    assert cards.plant_types(card) == {"semi_dwarf": "short stems from Rht dwarfing alleles"}
    assert cards.plant_types(CARD) == {"semi_dwarf": "carries Rht dwarfing alleles"}     # older cards: groups
    n = cards.normalise(card)
    assert n["traits"][0]["group"] == "semi_dwarf" and "plant_type" not in n["traits"][0]
    assert card["traits"][0]["plant_type"] == "semi_dwarf"                             # the card itself unchanged
    for fn, expect in [
        (lambda c: c["traits"][0].update(plant_type="landrace"), "not in identity.plant_types"),
        (lambda c: c["identity"]["plant_types"]["semi_dwarf"].update(sources=[]), "plant_types.semi_dwarf: no sources"),
        (lambda c: c["identity"]["plant_types"]["semi_dwarf"].update(description="short"), "description"),
        (lambda c: c["identity"]["plant_types"].update({"Tall": {"description": "tall old landraces here",
                                                                  "sources": SRC}}), "lower_case"),
        (lambda c: c["identity"].update(groups={"x": "y"}), "give plant_types only"),
        (lambda c: c["traits"][0].update(group="semi_dwarf"), "give plant_type only"),
    ]:
        c = copy.deepcopy(card)
        fn(c)
        assert any(expect in e for e in errs(c)), (expect, errs(c))


def _typed_card(peduncle_rows, same=None):
    s = [{"ref": "doi:10.1/x", "quote": "q", "accessed": "2026-12-16"}]
    c = {"identity": {"plant_types": {"short": {"description": "short type"}, "tall": {"description": "tall type"}}},
         "traits": [{"trait": "plant_height", "min": 0.5, "max": 1.6, "unit": "m", "sources": s},
                    {"trait": "plant_height", "min": 0.6, "max": 0.73, "unit": "m", "plant_type": "short", "sources": s},
                    {"trait": "tillers_per_plant", "min": 2, "max": 8, "unit": "count", "sources": s}]
         + [{**r, "trait": "peduncle_length", "unit": "m", "sources": s} for r in peduncle_rows]}
    if same is not None:
        c["same_for_types"] = same
    return c


def test_a_length_shared_by_types_of_different_height_must_say_why():
    one = _typed_card([{"min": 0.47, "max": 0.54}])
    errs = cards.type_split_problems(one)
    assert len(errs) == 1 and errs[0].startswith("peduncle_length: one range for every plant type")
    assert "short 0.6-0.73 m" in errs[0] and "tall 0.5-1.6 m" in errs[0]
    assert cards.type_split_problems(_typed_card([{"min": 0.2, "max": 0.3, "plant_type": "short"},
                                                  {"min": 0.4, "max": 0.55, "plant_type": "tall"}])) == []
    assert cards.type_split_problems(_typed_card([{"min": 0.47, "max": 0.54}],
                                                 {"peduncle_length": "Rht genes shorten lower internodes only"})) == []
    assert "same_for_types" in cards.type_split_problems(_typed_card([{"min": 0.4, "max": 0.5}], {"peduncle_length": "x"}))[0]
    flat = _typed_card([{"min": 0.47, "max": 0.54}])
    flat["traits"] = [r for r in flat["traits"] if r.get("plant_type") != "short"]      # one height for both types
    assert cards.type_split_problems(flat) == []
    assert "peduncle_length" in " ".join(cards.build_problems(one)[0])


def test_a_long_stem_segment_drawn_apart_from_height_is_an_error_until_related():
    """20 Dec: semi-dwarf wheat 0.58 m tall with 0.43 m peduncles, drawn independently, read as ears on bare whips.
    A length along the stem reaching half the shortest plant needs a relation to plant_height; leaves are exempt."""
    from agml_agent import cards as C
    vocab = C.load_vocab()
    src = [{"ref": "doi:10.1/x", "quote": "q", "accessed": "2026-12-20"}]
    card = {"traits": [
        {"trait": "plant_height", "min": 0.58, "max": 1.4, "unit": "m", "plant_type": "short", "sources": src},
        {"trait": "peduncle_length", "min": 0.25, "max": 0.43, "unit": "m", "plant_type": "short", "sources": src},
        {"trait": "internode_length", "min": 0.05, "max": 0.2, "unit": "m", "sources": src},
        {"trait": "flag_leaf_length", "min": 0.2, "max": 0.35, "unit": "m", "sources": src}]}
    errs = C.stem_part_problems(card, vocab)
    assert len(errs) == 1 and errs[0].startswith("peduncle_length (short)")
    card["relations"] = [{"kind": "correlation", "traits": ["plant_height", "peduncle_length"], "r": 0.6}]
    assert C.stem_part_problems(card, vocab) == []


FORM_SRC = [{"ref": "https://example.org/wheat", "quote": "Awned and awnless.", "accessed": "2026-12-21"}]
AWNLESS_SRC = [{"ref": "https://example.org/wheat", "quote": "Cultivar X has awnless ears.", "accessed": "2026-12-27"}]
AWNED_SRC = [{"ref": "https://example.org/wheat", "quote": "Cultivar Y has long awns.", "accessed": "2026-12-27"}]


def with_forms(**over):
    c = copy.deepcopy(CARD)
    c["identity"]["groups"] = {"semi_dwarf": "carries Rht dwarfing alleles", "tall": "no Rht alleles"}
    c["identity"]["organ_forms"] = {"inflorescence": {
        "awned": {"description": "ear with long awns", "sources": FORM_SRC + AWNED_SRC},
        "awnless": {"description": "ear without any awns", "types": ["semi_dwarf"], "sources": FORM_SRC + AWNLESS_SRC}}}
    c["form_sizes"] = {"awned": "no awn length in the knowledge base (searched awn length)",
                       "awnless": "no awns: nothing to size"}
    for k, v in over.items():
        v(c)
    return c


def test_organ_forms_on_the_card():
    assert errs(with_forms()) == []
    assert cards.forms_for_type(with_forms(), "tall") == {"inflorescence": ["awned"]}
    assert cards.forms_for_type(with_forms(), "semi_dwarf") == {"inflorescence": ["awned", "awnless"]}
    assert cards.form_ids(with_forms()) == {"awned": "inflorescence", "awnless": "inflorescence"}
    row = with_forms(a=lambda c: c["traits"].append(dict(c["traits"][0], organ_form="awnless")))
    assert errs(row) == []


@pytest.mark.parametrize("fn, expect", [
    (lambda c: c["identity"]["organ_forms"]["inflorescence"].pop("awnless"), "at least two forms"),
    (lambda c: c["identity"]["organ_forms"].update(root=c["identity"]["organ_forms"]["inflorescence"]),
     "not an organ of this card"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"]["awned"].update(types=["landrace"]),
     "not in identity.plant_types"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"]["awned"].update(types=["semi_dwarf"]),
     "no form occurs in plant type 'tall'"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"]["awned"].update(sources=[]), "no sources"),
    (lambda c: c["traits"].append(dict(c["traits"][0], organ_form="hooded")), "not a form in identity.organ_forms"),
    (lambda c: c["traits"].append(dict(c["traits"][0], group="tall", organ_form="awnless")),
     "does not occur in plant type 'tall'"),
])
def test_organ_form_problems_on_the_card(fn, expect):
    found = errs(with_forms(a=fn))
    assert any(expect in e for e in found), found


def test_organ_form_named_without_forms():
    c = copy.deepcopy(CARD)
    c["traits"][0]["organ_form"] = "awned"
    assert any("identity.organ_forms gives none" in e for e in errs(c))


def _tiller_row(top_quote, top_ref="https://en.wikipedia.org/wiki/Wheat", mx=35):
    return {"trait": "tillers_per_plant", "min": 8, "max": mx, "unit": "count", "sources": [
        {"ref": "doi:10.1/a", "quote": "NARC-2009 had the most tillers (13.2), while NR-514 had the fewest (8.2)."},
        {"ref": "doi:10.1/a", "quote": "Pakistan-2013 × NR-499 produced the most tillers (16.1)."},
        {"ref": top_ref, "quote": top_quote}]}


def test_quote_numbers_leave_out_years_codes_sample_sizes_and_spreads():
    q = "In 2024 (n = 131) Rht-D1b lines NR-514 were 71.36 ± 10.38 cm tall, up to 90 cm."
    assert cards.quote_numbers(q) == [71.36, 90.0]


def test_a_max_from_an_up_to_sentence_far_above_the_other_sources_is_an_error():
    card = {"traits": [_tiller_row("winter crops may have up to 35 tillers (shoots) per plant")]}
    e, w = cards.outlier_max_problems(card)
    assert len(e) == 1 and "tillers_per_plant: max 35" in e[0] and "up-to statement" in e[0] and "16.1" in e[0]
    assert cards.build_problems(card)[0][0] == e[0]                     # part of the --build check
    card["wide_ranges"] = {"tillers_per_plant": "the panel of 30 accessions measured 9-35 shoots per plant"}
    e, w = cards.outlier_max_problems(card)
    assert e == [] and len(w) == 1 and "kept" in w[0]                   # with a reason: a warning
    assert "wide_ranges" in cards.SECTIONS


@pytest.mark.parametrize("row", [
    _tiller_row("up to 18 tillers per plant", mx=18),                    # within 2x of 16.1
    _tiller_row("FLANG | 55.7 | 8 | 35 | Feekes 10.5", top_ref="doi:10.1/a"),   # one paper: no other source
    {"trait": "tillers_per_plant", "min": 8, "max": 35, "unit": "count", "sources": [   # other quote: only a figure no.
        {"ref": "doi:10.1/b", "quote": "Tillers were counted (Fig. 1)."}, {"ref": "doi:10.1/c", "quote": "8 to 35 tillers"}]},
])
def test_no_outlier_error_without_a_far_off_max(row):
    assert cards.outlier_max_problems({"traits": [row]}) == ([], [])


def test_outlier_check_reads_quotes_in_other_units():
    row = {"trait": "plant_height", "min": 0.6, "max": 2.7, "unit": "m", "sources": [
        {"ref": "doi:10.1/a", "quote": "plants were 60 to 110 cm tall"},
        {"ref": "doi:10.1/b", "quote": "landraces can reach 270 cm"}]}
    e, _ = cards.outlier_max_problems({"traits": [row]})
    assert len(e) == 1 and "at most 1.1" in e[0]
    assert "a mapping" in cards.outlier_max_problems({"wide_ranges": {"x": "no"}, "traits": []})[0][0]


def test_a_card_without_correlations_gets_a_warning():
    two = [{"trait": "plant_height", "min": 1, "max": 2}, {"trait": "leaf_length", "min": 1, "max": 2}]
    assert not any(w.startswith("no correlations") for w in cards.build_problems({"traits": two[:1]})[1])
    card = {"traits": two, "relations": []}
    assert any(w.startswith("no correlations") for w in cards.build_problems(card)[1])
    card["notes"] = "The knowledge base has no correlation table for these traits."
    assert not any(w.startswith("no correlations") for w in cards.build_problems(card)[1])
    card = {"traits": two, "relations": [{"kind": "correlation", "traits": ["a", "b"], "r": 0.5}]}
    assert not any(w.startswith("no correlations") for w in cards.build_problems(card)[1])


def with_aspects():
    c = with_forms()
    aw = c["identity"]["organ_forms"]["inflorescence"]
    c["identity"]["organ_forms"]["inflorescence"] = {
        "awns": aw,
        "wax": {"glaucous": {"description": "ear with a bluish wax bloom", "sources": FORM_SRC + [
                    dict(FORM_SRC[0], quote="Cultivar X has glaucous ears.")]},
                "glossy": {"description": "ear plain green without wax", "sources": FORM_SRC + [
                    dict(FORM_SRC[0], quote="Cultivar Y has glossy ears.")]}}}
    c["form_sizes"].update(glaucous="a colour: no size", glossy="a colour: no size")
    return c


def test_organ_forms_grouped_by_aspect():
    """22 Dec: forms that vary different things go under different aspects of the organ; each is a slot, and a
    plant takes one form of each slot (an ear both awned and glaucous)."""
    c = with_aspects()
    assert errs(c) == []
    assert cards.forms_for_type(c, "tall") == {"inflorescence.awns": ["awned"],
                                               "inflorescence.wax": ["glaucous", "glossy"]}
    assert cards.form_ids(c)["glossy"] == "inflorescence.wax"
    assert cards.slot_organ("inflorescence.wax") == "inflorescence"
    assert cards.slot_label("flag_leaf.angle") == "flag leaf (angle)" and cards.slot_label("leaf") == "leaf"
    assert list(cards.organ_forms(with_forms())) == ["inflorescence"]          # a plain list: one slot


@pytest.mark.parametrize("fn, expect", [
    (lambda c: c["identity"]["organ_forms"]["inflorescence"].update(
        awned={"description": "ear with long awns", "sources": FORM_SRC}), "mixes forms"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"]["wax"].pop("glossy"), "at least two forms"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"].update(Wax=c["identity"]["organ_forms"]["inflorescence"].pop("wax")),
     "lower_case_with_underscores"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"]["wax"].update(
        awned={"description": "ear with awns again", "sources": FORM_SRC}), "unique across organs and aspects"),
    (lambda c: c["identity"]["organ_forms"]["inflorescence"].update(wax="glaucous"), "an aspect is a mapping"),
])
def test_aspect_problems_on_the_card(fn, expect):
    c = with_aspects()
    fn(c)
    assert any(expect in e for e in errs(c)), errs(c)


def test_min_and_max_come_from_the_quotes():
    """22 Dec: tall wheat 1.4-1.6 m was a band around one "usual" 150 cm; min and max must be quoted numbers."""
    def row(mn, mx, *quotes, **kw):
        return {"traits": [dict(trait="plant_height", min=mn, max=mx, unit="m",
                                sources=[{"ref": "doi:10.1/x", "quote": q} for q in quotes], **kw)]}
    usual = "Norin 10 grew to just two feet (60 - 100 cm) tall, instead of the usual four (150 cm)."
    e = cards.range_source_problems(row(1.4, 1.6, usual))
    assert len(e) == 1 and "min 1.4 and max 1.6 not in the row's quotes" in e[0]
    assert cards.range_source_problems(row(0.6, 1.0, usual)) == []                     # cm, upper end of a dash
    assert cards.range_source_problems(row(0.058, 0.128, "RL averaging 9.33 ± 1.75 cm")) == []   # mean ± 2 SD
    assert cards.range_source_problems(row(17, 25, "SNS averaging 20.75 ± 1.96")) == []           # rounded
    assert cards.range_source_problems(row(2, 6, "each with between two and six flowers")) == []  # words
    assert cards.range_source_problems(row(0.68, 0.89, "PH (inches) | 26.9 | 35.1")) == []        # inches
    assert cards.range_source_problems(row(26, 40, "KPS | ES-RF | 32 | 26-40")) == []
    assert cards.range_source_problems(row(18.0, 70.9, "KPS | Env1 | 18.0 | 69.9")) != []          # a typo
    assert cards.range_source_problems(row(0.0014, 0.0029, "FLL and FLW", derived="length x width x 0.75")) == []
    assert "derived is a sentence" in cards.range_source_problems(row(1, 2, "x", derived="yes"))[0]
    assert cards.range_source_problems({"traits": [{"trait": "x", "min": None, "max": 3}]}) == []


def test_a_form_resting_only_on_a_scale_quote_and_a_form_without_a_size():
    """27 Dec, run 9: five ear shapes all quoted one scoring scale ("1 = tapering; 3 = parallel side; ..."), from a
    panel of mostly other subspecies, and no row sized any form."""
    c = with_forms()
    for f in ("awned", "awnless"):
        c["identity"]["organ_forms"]["inflorescence"][f]["sources"] = FORM_SRC
    found = errs(c)
    assert sum("its only quote is shared by every form" in e for e in found) == 2, found     # both rest on the scale
    assert cards.scale_only_forms(with_forms()["identity"]["organ_forms"]["inflorescence"]) == []
    c["identity"]["organ_forms"]["inflorescence"]["awnless"]["sources"] = FORM_SRC + AWNLESS_SRC
    assert cards.scale_only_forms(c["identity"]["organ_forms"]["inflorescence"]) == ["awned"]   # awnless has its own
    c = with_forms()
    c.pop("form_sizes")
    found = errs(c)
    assert sum("no row gives this form a size" in e for e in found) == 2, found
    c["traits"].append(dict(c["traits"][0], organ_form="awned"))                  # a row sized for the form
    c["form_sizes"] = {"awnless": "no awns: nothing to size"}
    assert not any("gives this form a size" in e for e in errs(c))
    c["form_sizes"]["hooded"] = "x y z"
    assert any("form_sizes.hooded: not a form" in e for e in errs(c))


# ---- growth stages (28 Dec) ---------------------------------------------------------------------------------------

def _staged_card():
    """A tillering grass card shown at BBCH 1, 5 and 8: no ear at stage 1, an ear from 5."""
    src = [{"ref": "https://example.org/wheat", "quote": "Plants reach 0.1 m at the seedling stage.",
            "accessed": "2026-12-28"}]
    leafy = ["stem", "leaf", "leaf_lamina"]
    dev = [{"bbch": 1, "days_after_sowing": {"min": 10, "max": 20}, "organs_present": leafy, "sources": src},
           {"bbch": 5, "days_after_sowing": {"min": 60, "max": 70}, "organs_present": leafy + ["tiller", "inflorescence"],
            "sources": src},
           {"bbch": 8, "days_after_sowing": {"min": 100, "max": 110}, "organs_present": leafy + ["tiller", "inflorescence"],
            "sources": src}]
    row = lambda t, stage=None, lo=0.5, hi=1.0, unit="m": {"trait": t, "min": lo, "max": hi, "unit": unit,
                                                           "sources": src, **({"stage": stage} if stage else {})}
    looks = {b: {o: {"look": "green", "sources": src} for o in organs}
             for b, organs in ((1, leafy), (5, leafy + ["tiller", "inflorescence"]), (8, leafy + ["tiller", "inflorescence"]))}
    return {"identity": {"accepted_name": "Triticum aestivum", "family": "Poaceae", "form": "tillering_grass"},
            "organs": {"stem": "plant", "tiller": "plant", "leaf": "stem", "leaf_lamina": "leaf",
                       "inflorescence": "stem"},
            "development": {"scale": "Zadoks", "stages": dev},
            "traits": [row("plant_height"), row("plant_height", 1, 0.05, 0.15), row("plant_height", 5, 0.4, 0.8),
                       row("tillers_per_plant", None, 2, 6, "count"), row("tillers_per_plant", 5, 2, 5, "count"),
                       row("inflorescence_length", None, 0.05, 0.12), row("inflorescence_length", 5, 0.04, 0.1)],
            "stage_looks": looks}


def test_run_stages_from_the_setting():
    assert cards.run_stages("1-9") == list(range(1, 10)) and cards.run_stages("1,3, 5-6") == [1, 3, 5, 6]
    assert cards.run_stages("") == [] and cards.run_stages(None) == []
    with pytest.raises(ValueError):
        cards.run_stages("1-12")


def test_a_staged_card_passes_and_gives_ages_and_rows():
    card = _staged_card()
    assert cards.stage_problems(card, VOCAB, [1, 5, 8]) == []
    assert cards.stage_ages(card, [1, 5, 8]) == {1: 15.0, 5: 65.0, 8: 105.0}
    assert [r["max"] for r in cards.stage_rows(card, "plant_height", 1)] == [0.15]
    assert [r["max"] for r in cards.stage_rows(card, "plant_height", 8)] == [1.0]      # no stage: ripening on
    assert cards.stage_rows(card, "plant_height", 3) == []
    assert "inflorescence" not in cards.organs_at(card, VOCAB)[1] and "spikelet" in cards.organs_at(card, VOCAB)[5]
    assert cards.stage_problems(card, VOCAB, []) == []


@pytest.mark.parametrize("fn, expect", [
    (lambda c: c["development"]["stages"].pop(1), "development.stages (BBCH 5): missing"),
    (lambda c: c["development"]["stages"][0].pop("days_after_sowing"), "(BBCH 1): days_after_sowing"),
    (lambda c: c["development"]["stages"][0].pop("organs_present"), "(BBCH 1): organs_present missing"),
    (lambda c: c["development"]["stages"][0]["organs_present"].append("pod"), "'pod' is not an organ of this card"),
    (lambda c: c["development"]["stages"][2]["days_after_sowing"].update(min=1, max=2), "must grow with the stage"),
    (lambda c: c["traits"].pop(1), "build size plant_height: no row at BBCH 1"),
    (lambda c: c["traits"].append({**c["traits"][5], "stage": 1}), "a row at BBCH 1, but the card has no inflorescence"),
    (lambda c: c["stage_looks"][5].pop("inflorescence"), "stage_looks.5.inflorescence: how the inflorescence looks"),
    (lambda c: c["stage_looks"][8]["leaf"].pop("sources"), "stage_looks.8.leaf: give sources for the look"),
    (lambda c: c.update(stage_sizes={"plant_height": "none"}), "stage_sizes: a mapping"),
])
def test_stage_problems(fn, expect):
    card = _staged_card()
    fn(card)
    assert any(expect in e for e in cards.stage_problems(card, VOCAB, [1, 5, 8])), cards.stage_problems(card, VOCAB, [1, 5, 8])


def test_stage_sizes_and_looks_may_say_why_there_is_no_source():
    card = _staged_card()
    card["traits"].pop(1)
    card["stage_sizes"] = {"plant_height": "no source gives seedling height; searched seedling height, Zadoks 1"}
    card["stage_looks"][8]["leaf"] = {"look": "straw", "why": "no source describes leaf colour at ripening"}
    assert cards.stage_problems(card, VOCAB, [1, 5, 8]) == []


def test_validate_card_checks_stages_only_for_a_staged_build(monkeypatch):
    card = _staged_card()
    card["development"]["stages"].pop(1)
    monkeypatch.delenv("LIBRARY_STAGES", raising=False)
    assert not any("BBCH 5" in e for e in cards.validate_card(card, VOCAB, build=True))
    monkeypatch.setenv("LIBRARY_STAGES", "1,5,8")
    assert any("(BBCH 5): missing" in e for e in cards.validate_card(card, VOCAB, build=True))
    assert not any("BBCH 5" in e for e in cards.validate_card(card, VOCAB, build=False))
