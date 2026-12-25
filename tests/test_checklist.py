"""The reviewer's checklist (25 Dec): faults filed by organ and aspect, one item each, for builder and reader."""
import json

from agml_agent import checklist, reviewer, rounds, runs


def _f(i, organ, aspect, problem="p"):
    return {"id": i, "part": f"{organ} part", "organ": organ, "aspect": aspect, "problem": problem,
            "plant": "A", "plant_type": "t"}


def _log(run, entries):
    p = run / reviewer.LOG
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return p


def test_a_fault_filed_like_an_open_item_is_that_item():
    a = {"part": "lower leaves", "organ": "leaf", "aspect": "position"}
    assert reviewer.same_item(a, {"part": "leaf blades at the base", "organ": "Leaf", "aspect": "position"})
    assert not reviewer.same_item(a, {"part": "lower leaves", "organ": "leaf", "aspect": "colour"})
    assert not reviewer._filed({"organ": "leaf", "aspect": "beauty"})          # not an aspect: not filed
    assert reviewer.same_item({"part": "spike"}, {"part": "spikes"})          # older faults: by wording


def test_the_card_gives_the_organs_and_the_prompt_asks_for_them():
    card = {"identity": {"accepted_name": "X y"}, "architecture": [{"organ": "stem"}, {"organ": "leaf"},
                                                                     {"organ": "leaf"}]}
    assert reviewer.organ_ids(card) == ["whole_plant", "stem", "leaf"]
    ctx = reviewer._context(card)
    p = reviewer.PLANT.format(label="A", measured="", forms="", earlier="", compare="", compare_field="", anchor="",
                              anchor_field="", faults_max=3, **ctx)
    assert "whole_plant, stem, leaf" in p and "position" in p and '"aspect"' in p


def test_the_checklist_from_the_log(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    _log(run, [{"crop": "Wheat x", "kind": "round", "ts": "1",
                "faults": [_f(1, "leaf", "position", "bunched at the base"), _f(2, "stem", "length", "bare top")]},
               {"crop": "Wheat x", "kind": "trial", "ts": "2", "faults": [], "still_there": [1], "closed": [2]},
               {"crop": "Wheat x", "kind": "round", "ts": "3", "faults": [_f(3, "spike", "colour")],
                "still_there": [1], "closed": []}])
    its = checklist.items(reviewer.read_log(run / reviewer.LOG), "Wheat")
    by = {it["id"]: it for it in its}
    assert by[1]["status"] == "open" and by[1]["rounds_open"] == 2 and by[1]["organ"] == "leaf"
    assert by[2]["status"] == "fixed" and by[3]["rounds_open"] == 1
    t = checklist.table(its, [2])
    assert "2 open, 1 fixed" in t and t.index("[ ] 1 leaf / position") < t.index("[ ] 3 spike / colour")
    assert "[x] fixed since the previous round: 2 stem / length" in t
    # the reader found item 3 the build's: it comes first
    t = checklist.table(checklist.items(reviewer.read_log(run / reviewer.LOG), "Wheat", {3: {"verdict": "build"}}))
    assert t.index("[ ] 3") < t.index("[ ] 1") and "the build's to fix" in t
    out = checklist.write(run, "Wheat")
    assert out.name == "checklist_wheat.md" and "| [ ] | 1 | leaf | position | 2 |" in out.read_text()
    assert "bunched at the base" in checklist.show(run, "Wheat")
    assert checklist.main(["show", str(run), "Wheat"]) == 0


def test_the_round_records_the_checklist(tmp_path):
    run = tmp_path / "runs" / "r"
    _log(run, [{"crop": "Triticum aestivum", "kind": "round", "ts": "1", "faults": [_f(1, "leaf", "angle")]},
               {"crop": "Triticum aestivum", "kind": "round", "ts": "2", "faults": [], "closed": [1]}])
    c = rounds._checklist(run, "triticum_aestivum")["checklist"]
    assert c == {"open": 0, "fixed": 1, "fixed_since_last": 1}
    r = {"round": "fix1", "passed": 0, "reviewed": 12, "check_ok": True, "plants": 9, "checklist": c}
    assert "checklist 0 open, 1 fixed since the previous round" in rounds.describe(r)
    assert rounds._checklist(tmp_path / "none", "x") == {}


def test_the_reviewer_files_new_faults_and_matches_by_filing(tmp_path, monkeypatch):
    entries = [{"crop": "W", "kind": "round", "faults": [_f(1, "leaf", "position", "bunched low")],
                "closed": []}]
    rows = [{"label": "A", "plant_type": "t"}]
    answers = [{"faults": [{"part": "blades near the soil", "organ": "leaf", "aspect": "position",
                            "problem": "still low"},
                           {"part": "ear", "organ": "inflorescence", "aspect": "colour", "problem": "flat"}]}]
    e = reviewer.log_entry(entries, "W", "round", "lib", rows, answers, reviewer.open_faults(entries, "W"))
    assert [f["id"] for f in e["faults"]] == [2] and e["faults"][0]["organ"] == "inflorescence"
    assert e["still_there"] == [1] and {int(k): v for k, v in e["reworded"].items()} == {1: "still low"}     # other words, same organ and aspect


def test_the_reviewers_earlier_list_shows_the_filing():
    t = reviewer.earlier_text([_f(4, "leaf", "position", "bunched")])
    assert "id 4 (leaf / position): leaf part: bunched" in t
