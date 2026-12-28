import yaml
import pytest
"""The reviewer agent: its verdict rules, its prompts (blind, per plant, what is missing) and its hidden test
plants, with a scripted model and a review set on disk (no API calls, no Helios)."""
import json
from pathlib import Path

from PIL import Image

from agml_agent import reviewer

CARD = {"identity": {"accepted_name": "Musa acuminata", "common_names": ["banana", "dessert banana"],
                     "form": "giant_herb"},
        "architecture": [{"organ": "leaf", "attached_to": "pseudostem", "position": "top", "posture": "arching",
                          "shape": "very large oblong blade"}],
        "traits": [{"trait": "leaf_lamina_length", "min": 1.9, "max": 2.3, "unit": "m"}]}


def rows(n_lib=4):
    out = [{"label": chr(65 + k), "kind": "library", "expect": None, "plant": k, "plant_type": "cavendish",
            "measured": {"leaf_lamina_length": 2.0}} for k in range(n_lib)]
    out += [{"label": "M", "kind": "test_middle", "expect": "pass", "plant": 1, "plant_type": "cavendish", "measured": {}},
            {"label": "P", "kind": "test_pushed", "expect": "fail", "plant": 1, "plant_type": "cavendish",
             "pushed": "leaf_lamina_length", "valid": True, "measured": {}},
            {"label": "Q", "kind": "test_pushed", "expect": "fail", "plant": 1, "plant_type": "cavendish",
             "pushed": "plant_height", "valid": True, "measured": {}}]
    return out


def ans(g):
    return {"overall": g, "why": "w", "views": {"side": {"grade": g, "why": "v"}}, "faults": [{"part": "leaf", "problem": "p"}]}


BANANA, CANE = {"guesses": [{"name": "banana"}]}, {"guesses": [{"name": "sugarcane"}]}


def test_names_and_matching():
    names = reviewer.names_of(CARD)
    assert names == ["musa", "banana", "dessert banana"]
    assert reviewer.named([{"name": "Plantain (Musa x paradisiaca)"}], names)
    assert not reviewer.named([{"name": "sugarcane (Saccharum officinarum)"}, "sorghum"], names)


def test_verdict_needs_naming_good_plants_and_a_calibrated_reviewer():
    names, r = reviewer.names_of(CARD), rows()
    good = [ans("possible"), ans("unusual"), ans("possible"), ans("doubtful"), ans("possible"), ans("wrong"), ans("doubtful")]
    v = reviewer.verdict(r, good, [BANANA, BANANA, CANE], names)
    assert v["verdict"] == "PASS" and v["score"] == 0.75 and v["calibration"] == {"right": 3, "valid": 3, "invalid": 0}
    assert [f["plant"] for f in v["faults"]] == ["D"]                                 # the doubtful library plant
    assert reviewer.verdict(r, good, [CANE, CANE, BANANA], names)["verdict"] == "FAIL"   # not named
    bad_lib = [ans("wrong")] * 2 + good[2:]
    assert reviewer.verdict(r, bad_lib, [BANANA] * 3, names)["verdict"] == "FAIL"     # 3 of 4 doubtful or wrong
    lenient = good[:4] + [ans("possible")] * 3                                        # accepts the pushed plants
    v = reviewer.verdict(r, lenient, [BANANA] * 3, names)
    assert v["verdict"] == "FAIL" and v["hidden_tests"].startswith("1 of 3")
    one_off = good[:5] + [ans("possible"), ans("wrong")]                              # 2 of 3: allowed
    assert reviewer.verdict(r, one_off, [BANANA] * 3, names)["verdict"] == "PASS"
    r[-1]["valid"] = False                                                            # a push that did not take
    v = reviewer.verdict(r, one_off, [BANANA] * 3, names)
    assert v["calibration"]["valid"] == 2 and v["calibration"]["invalid"] == 1 and v["verdict"] == "FAIL"


def test_review_round(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)          # one answer per plant in this test
    sd = tmp_path / "set"
    sd.mkdir()
    r = rows()
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {"leaf_lamina_length": "m"}, "plants": r}))
    lib = tmp_path / "lib"
    lib.mkdir()
    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    seen = []
    expected = {"A": "possible", "B": "possible", "C": "unusual", "D": "possible", "M": "possible", "P": "wrong", "Q": "doubtful"}

    def complete(msgs):
        text = msgs[0]["content"][0]["text"]
        seen.append(text)
        if "What crop plant is it" in text:
            return '```json\n{"guesses": [{"name": "banana (Musa acuminata)"}], "why": "w"}\n```', None
        if "What is missing" in text:
            return json.dumps({"missing": [{"part": "bunch", "what": "no male bud", "importance": "high"}]}), None
        label = text.split("views of plant ")[1][0]
        return json.dumps(ans(expected[label])), "thinking"

    out = reviewer.review(str(lib), votes=3, complete=complete, set_dir=str(sd), workers=2)
    blind = [t for t in seen if "What crop plant is it" in t]
    assert len(blind) == 3 and all("banana" not in t.lower() and "musa" not in t.lower() for t in blind)
    plant_prompts = [t for t in seen if "views of plant" in t]
    assert len(plant_prompts) == 7
    p = next(t for t in plant_prompts if "plant A" in t)
    assert "very large oblong blade" in p and "leaf_lamina_length 2 m" in p and "test" not in p.lower()
    assert out["verdict"] == "PASS" and out["missing"][0]["part"] == "bunch"
    assert out["plants"][0]["answer"]["reasoning"] == "thinking"
    assert "PASS" in reviewer.short(out) and "what is missing: bunch" in reviewer.short(out)
    assert "every library plant reviewed, by grade" in reviewer.short(out)   # the builder can compare pass and fail


def test_plant_sheet_has_four_panels(tmp_path):
    for lab in "ABC":
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"{lab}_{v}.png")
    im = reviewer.plant_sheet(tmp_path, "A", ["B", "C"])
    assert im.size == (2 * reviewer.PANEL, 2 * (reviewer.PANEL + 20))


def test_plant_sheet_has_a_fifth_panel_for_the_main_shoot(tmp_path):
    for lab in "ABC":
        for v in ("side", "top", "close", "shoot"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"{lab}_{v}.png")
    im = reviewer.plant_sheet(tmp_path, "A", ["B", "C"])
    assert im.size == (3 * reviewer.PANEL, 2 * (reviewer.PANEL + 20))


# ---- the reviewer's own log --------------------------------------------------------------------------------------

def _ans(g, faults=(), earlier=()):
    return {"overall": g, "why": "w", "faults": [{"part": p, "problem": q} for p, q in faults],
            "earlier": [{"id": i, "status": st} for i, st in earlier]}


def test_log_names_faults_then_closes_them_when_found_fixed():
    rows = [{"label": "A", "kind": "library", "plant_type": "t"}, {"label": "B", "kind": "library", "plant_type": "t"},
            {"label": "P", "kind": "test_pushed", "plant_type": "t"}]
    e1 = reviewer.log_entry([], "Wheat", "round", "lib", rows,
                            [_ans("wrong", [("peduncle", "bare stalk 0.5 m")]),
                             _ans("doubtful", [("peduncle", "Bare stalk 0.5 m "), ("leaf", "basal tuft")]),
                             _ans("wrong", [("plant", "far too tall")])], [])
    assert [(f["id"], f["part"]) for f in e1["faults"]] == [(1, "peduncle"), (2, "leaf")]   # deduped; pushed ignored
    log = [e1]
    shown = reviewer.open_faults(log, "Wheat")
    assert [f["id"] for f in shown] == [1, 2] and reviewer.open_faults(log, "Soybean") == []
    text = reviewer.earlier_text(shown)
    assert "id 1: peduncle: bare stalk 0.5 m" in text and "id 2: leaf: basal tuft" in text
    # next review: 1 fixed on A and B; 2 fixed on A but still there on B; a new fault 3
    e2 = reviewer.log_entry(log, "Wheat", "trial", "try/x", rows[:2],
                            [_ans("possible", earlier=[(1, "fixed"), (2, "fixed")]),
                             _ans("doubtful", [("ear", "too short")], earlier=[(1, "fixed"), (2, "still there")])], shown)
    assert e2["closed"] == [1] and e2["still_there"] == [2] and [f["id"] for f in e2["faults"]] == [3]
    log.append(e2)
    assert [f["id"] for f in reviewer.open_faults(log, "Wheat")] == [2, 3]
    # a status for a fault it was not shown changes nothing
    e3 = reviewer.log_entry(log, "Wheat", "round", "lib", rows[:1], [_ans("possible", earlier=[(9, "fixed")])], [])
    assert e3["closed"] == []


def test_earlier_faults_reach_the_prompt_and_the_log_is_written(monkeypatch, tmp_path):
    sd = tmp_path / "set"
    sd.mkdir()
    r = [{"label": "A", "kind": "library", "expect": None, "plant": 0, "plant_type": "t", "measured": {}},
         {"label": "B", "kind": "library", "expect": None, "plant": 1, "plant_type": "t", "measured": {}}]
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {}, "plants": r}))
    log = tmp_path / "logs" / "reviewer.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"crop": "Musa acuminata", "faults": [{"id": 4, "part": "bunch", "problem": "no hands"}],
                               "closed": []}) + "\n")
    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    seen = []

    def complete(msgs):
        text = msgs[0]["content"][0]["text"]
        seen.append(text)
        if "What crop plant is it" in text:
            return json.dumps({"guesses": [{"name": "banana"}]}), None
        if "What is missing" in text:
            return json.dumps({"missing": []}), None
        return json.dumps(_ans("possible", earlier=[(4, "fixed")])), None

    out = reviewer.review(str(tmp_path), votes=1, complete=complete, set_dir=str(sd), workers=1, log=log)
    grades = [t for t in seen if "views of plant" in t]
    history = [t for t in seen if "looking again at simulated 3D plant" in t]
    assert grades and not any("no hands" in t for t in grades)      # 25 Dec: graded fresh, without the fault list
    assert len(history) == 2 and all("id 4: bunch: no hands" in t for t in history)   # asked separately, per plant
    assert out["earlier"]["closed"] == [4] and out["open_faults"] == []
    assert "earlier fault 4 fixed: bunch: no hands" in reviewer.short(out)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 2 and lines[1]["kind"] == "round" and lines[1]["closed"] == [4]


def test_review_plants_is_the_builders_call(monkeypatch, tmp_path):
    made = {}

    def make_set(lib, out, n=6, tests=3, seed=1, plants=None):
        made.update(n=n, tests=tests, plants=plants)
        out.mkdir(parents=True)
        rows = [{"label": "A", "kind": "library", "expect": None, "plant": 2, "plant_type": "t", "measured": {}}]
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(out / f"A_{v}.png")
        rs = {"library": "l", "units": {}, "plants": rows}
        (out / "set.json").write_text(json.dumps(rs))
        return rs

    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    monkeypatch.setattr(reviewer, "make_set", make_set)
    monkeypatch.setattr(reviewer, "_root", lambda: tmp_path)
    log = tmp_path / "reviewer.jsonl"
    complete = lambda msgs: (json.dumps(_ans("doubtful", [("leaf", "all at the base")])), None)
    out = reviewer.review_plants(str(tmp_path / "try"), [2, 5, 6, 7, 8], complete=complete, log=log)
    assert made == {"n": 4, "tests": 0, "plants": [2, 5, 6, 7]}                 # at most TRIAL_MAX plants
    assert out["plants"][0]["overall"] == "doubtful" and out["open_faults"][0]["problem"] == "all at the base"
    assert json.loads(log.read_text())["kind"] == "trial"


def test_log_path_is_the_runs_own(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "_root", lambda: tmp_path)
    assert reviewer.log_path(tmp_path / "runs/r1/library/poaceae/x") == tmp_path / "runs/r1/logs/reviewer.jsonl"
    assert reviewer.log_path(tmp_path / "sim/out/runs/r1/try/5") == tmp_path / "runs/r1/logs/reviewer.jsonl"
    assert reviewer.log_path(tmp_path / "library/poaceae/x") is None


def test_parse_takes_the_first_object_and_ignores_text_after_it():
    assert reviewer._parse('{"overall": "possible", "why": "a {braced} word"}\n{"note": 1}') == \
        {"overall": "possible", "why": "a {braced} word"}
    assert reviewer._parse('```json\n{"a": 1}\n``` and then more }') == {"a": 1}


def test_log_caps_faults_rewords_by_part_and_counts_versus():
    rows = [{"label": "A", "kind": "library", "plant_type": "t"}]
    many = [(f"p{k}", f"problem {k}") for k in range(6)]
    e1 = reviewer.log_entry([], "Wheat", "round", "lib", rows, [_ans("wrong", many)], [], look="/x/look.png")
    assert [f["part"] for f in e1["faults"]] == ["p0", "p1", "p2"] and e1["look"] == "/x/look.png"
    shown = reviewer.open_faults([e1], "Wheat")
    a = _ans("doubtful", [("P1", "same part, new words"), ("leaf", "too narrow")], earlier=[(1, "fixed")])
    a["versus_earlier"] = {"verdict": "worse", "why": "w"}
    e2 = reviewer.log_entry([e1], "Wheat", "trial", "try", rows, [a], shown)
    assert e2["reworded"] == {"2": "same part, new words"} and [f["part"] for f in e2["faults"]] == ["leaf"]
    assert e2["versus"] == {"better": 0, "same": 0, "worse": 1}
    now = {f["id"]: f["problem"] for f in reviewer.open_faults([e1, e2], "Wheat")}
    assert now == {2: "same part, new words", 3: "problem 2", 4: "too narrow"}


def test_the_next_review_compares_with_the_previous_one(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)          # one answer per plant in this test
    made = {"k": 0}

    def make_set(lib, out, n=6, tests=3, seed=1, plants=None):
        out.mkdir(parents=True)
        made["k"] += 1
        rows = [{"label": "A", "kind": "library", "expect": None, "plant": 0, "plant_type": "t", "measured": {}}]
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120 + made["k"], 0)).save(out / f"A_{v}.png")
        rs = {"library": "l", "units": {}, "plants": rows}
        (out / "set.json").write_text(json.dumps(rs))
        return rs

    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    monkeypatch.setattr(reviewer, "make_set", make_set)
    monkeypatch.setattr(reviewer, "_root", lambda: tmp_path)
    monkeypatch.setattr(reviewer.time, "strftime", lambda f, *a: f"T{made['k']}")
    seen = []

    def complete(msgs):
        c = msgs[0]["content"]
        seen.append((c[0]["text"], len(c)))
        return json.dumps({**_ans("doubtful"), "versus_earlier": {"verdict": "better", "why": "w"}}), None

    log = tmp_path / "reviewer.jsonl"
    first = reviewer.review_plants(str(tmp_path / "try1"), [0], complete=complete, log=log)
    assert seen[0][1] == 2 and "previous review" not in seen[0][0] and first["versus_earlier"] is None
    second = reviewer.review_plants(str(tmp_path / "try2"), [0], complete=complete, log=log)
    assert seen[1][1] == 2 and "previous review" not in seen[1][0]          # the grade: fresh, one image
    assert seen[2][1] == 3 and "previous review" in seen[2][0] and "versus_earlier" in seen[2][0]   # the history
    assert second["versus_earlier"] == {"better": 1, "same": 0, "worse": 0}
    looks = [json.loads(x)["look"] for x in log.read_text().splitlines()]
    assert all(Path(p).exists() for p in looks)


def test_an_answer_without_its_overall_grade_is_asked_again(tmp_path):
    for v in ("side", "top", "close"):
        Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"A_{v}.png")
    rs = {"units": {}, "plants": [{"label": "A", "kind": "library", "plant_type": "t", "measured": {}}]}
    replies = iter([{"glance": "partly", "faults": []}, {"glance": "partly", "overall": "wrong", "why": "w"}])
    ask = lambda text, image, *extras: next(replies)
    a = reviewer._plant_job(ask, tmp_path, rs, reviewer._context(CARD), ["A"], "", votes=1)(rs["plants"][0])
    assert a["overall"] == "wrong"
    replies = iter([{"glance": "no"}, {"glance": "no"}])
    a = reviewer._plant_job(ask, tmp_path, rs, reviewer._context(CARD), ["A"], "", votes=1)(rs["plants"][0])
    assert a["error"] == "no overall grade in two answers"


def test_votes_keep_the_worst_grade_and_every_status():
    a = [{"overall": "possible", "glance": "yes", "why": "fine", "faults": [],
          "earlier": [{"id": 1, "status": "fixed"}], "versus_earlier": {"verdict": "better"}},
         {"overall": "doubtful", "glance": "partly", "why": "bare stalk", "faults": [{"part": "stalk", "problem": "bare"}],
          "earlier": [{"id": 1, "status": "still there"}], "versus_earlier": {"verdict": "same"}},
         {"error": "no answer"}]
    c = reviewer.combine(a)
    assert c["overall"] == "doubtful" and c["why"] == "bare stalk" and c["votes"] == ["possible", "doubtful", None]
    assert c["glance"] == "partly" and c["versus_earlier"] == {"verdict": "same"}
    assert [x["status"] for x in c["earlier"]] == ["fixed", "still there"]
    e = reviewer.log_entry([{"crop": "W", "faults": [{"id": 1, "part": "p", "problem": "q"}]}], "W", "trial", "l",
                           [{"label": "A", "kind": "library"}], [c], [{"id": 1, "part": "p", "problem": "q"}])
    assert e["closed"] == [] and e["still_there"] == [1]          # one answer still sees it: not closed
    assert reviewer.combine([{"error": "x"}, {"error": "y"}])["votes"] == [None, None]


def test_a_plant_is_asked_votes_times(tmp_path):
    for v in ("side", "top", "close"):
        Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"A_{v}.png")
    rs = {"units": {}, "plants": [{"label": "A", "kind": "library", "plant_type": "t", "measured": {}}]}
    replies = iter([{"overall": "possible"}, {"overall": "wrong"}, {"overall": "unusual"}])
    ask = lambda text, image, *extras: next(replies)
    a = reviewer._plant_job(ask, tmp_path, rs, reviewer._context(CARD), ["A"], "", votes=3)(rs["plants"][0])
    assert a["overall"] == "wrong" and a["votes"] == ["possible", "wrong", "unusual"]


def test_the_standard_plant_is_shown_last_and_graded_against(monkeypatch, tmp_path):
    """19 Dec: the reviewer graded plain Helios wheat 3 doubtful + 1 unusual, a bar above Helios itself. With an anchor
    in the set it sees Helios's own plant as the standard, last, and says better / same / worse for each plant."""
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    sd = tmp_path / "set"; sd.mkdir()
    r = rows(2)[:2]
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    for v in ("side", "top"):
        Image.new("RGB", (40, 60), (0, 90, 0)).save(sd / f"anchor_{v}.png")
    (sd / "anchor.json").write_text(json.dumps({"model": "banana", "build_parameters": {"leaf_count": 9}}))
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {}, "plants": r}))
    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    seen = []

    def complete(msgs):
        c = msgs[0]["content"]; text = c[0]["text"]
        if "views of plant" in text:
            seen.append((text, len(c)))
            v = "better" if "plant A" in text else "worse"
            return json.dumps({**ans("possible"), "versus_standard": {"verdict": v, "why": "w"}}), None
        return json.dumps({"guesses": [{"name": "banana"}], "missing": []}), None

    out = reviewer.review(str(tmp_path / "lib"), votes=1, tests=0, complete=complete, set_dir=str(sd), workers=1, log=False)
    assert all(n == 3 and "standard" in t and "versus_standard" in t for t, n in seen)   # plant sheet + standard
    assert out["anchor"]["model"] == "banana" and out["versus_standard"] == {"better": 1, "same": 0, "worse": 1}
    assert "standard plant: Helios's banana model unchanged" in reviewer.short(out)


def test_the_standard_is_on_unless_switched_off_or_already_in_the_set(monkeypatch, tmp_path):
    """25 Dec: off by default, the standard was left off in every organ-forms run; now on unless REVIEW_ANCHOR=0."""
    called = []
    monkeypatch.setattr(reviewer, "make_anchor", lambda lib, sd: called.append(1) or {"model": "m"})
    monkeypatch.setenv("REVIEW_ANCHOR", "0")
    assert reviewer._anchor(tmp_path, tmp_path) is None and called == []        # switched off
    monkeypatch.delenv("REVIEW_ANCHOR", raising=False)
    assert reviewer._anchor(tmp_path, tmp_path) == {"model": "m"} and called == [1]   # on by default
    assert reviewer.anchor_sheet(tmp_path) is None                              # no pictures: no standard image


def test_worst_comparison_with_the_standard_counts():
    a = [{"overall": "possible", "versus_standard": {"verdict": "better"}},
         {"overall": "possible", "versus_standard": {"verdict": "worse"}}]
    assert reviewer.combine(a)["versus_standard"] == {"verdict": "worse"}


def test_colour_and_surface_are_judged_not_excused():
    """19 Dec calibration: told to ignore missing texture, the reviewer ranked the 17 Dec whole-plant Python wheat
    (flat colours, no texture) above Helios's textured wheat. Colour and surface are now part of what it judges."""
    ctx = reviewer._context(CARD)
    p = reviewer.PLANT.format(label="A", measured="", forms="", earlier="", compare="", compare_field="", anchor="", anchor_field="",
                              faults_max=3, **ctx)
    for text in (p, reviewer.BLIND, reviewer.MISSING.format(**ctx)):
        assert "untextured" not in text and "do not mark down missing texture" not in text
        assert "colour and surface" in text


def _forms_lib(tmp_path):
    import json as _j
    lib = tmp_path / "lib"
    lib.mkdir()
    rows = [{"i": i, "group": g, "forms": {"leaf": f}} for i, (g, f) in
            enumerate([("tall", "erect"), ("tall", "drooping"), ("tall", "erect"), ("short", "erect")])]
    (lib / "plants.jsonl").write_text("\n".join(_j.dumps(r) for r in rows))
    card = {"identity": {"groups": {"tall": "t", "short": "s"},
                         "organ_forms": {"leaf": {"erect": {"description": "leaves upright"},
                                                  "drooping": {"description": "leaves hang"}}}}}
    return lib, card


def test_form_tasks_pick_one_plant_per_form(tmp_path):
    lib, card = _forms_lib(tmp_path)
    t = reviewer.form_tasks(lib, card, seed=1)
    assert len(t) == 1 and t[0]["organ"] == "leaf" and t[0]["missing"] == []
    forms = {p["form"]: p["plant"] for p in t[0]["plants"]}
    assert forms["drooping"] == 1 and forms["erect"] in (0, 2)
    assert {p["label"] for p in t[0]["plants"]} == {"1", "2"}
    assert reviewer.form_tasks(lib, card, seed=1) == t                       # seeded
    untyped = {"identity": {"organ_forms": card["identity"]["organ_forms"]}}  # no plant types: every plant counts
    assert {p["plant"] for p in reviewer.form_tasks(lib, untyped, seed=1)[0]["plants"]} & {1}


def test_form_score_and_prompt(tmp_path):
    lib, card = _forms_lib(tmp_path)
    t = reviewer.form_tasks(lib, card, seed=1)[0]
    right = {p["label"]: p["form"] for p in t["plants"]}
    assert reviewer.form_score(t, {"match": right})["ok"]
    swapped = {p["label"]: ("erect" if p["form"] == "drooping" else "drooping") for p in t["plants"]}
    s = reviewer.form_score(t, {"match": swapped})
    assert not s["ok"] and s["right"] == 0
    assert not reviewer.form_score(t, {"match": {k: "none" for k in right}})["ok"]
    assert not reviewer.form_score(dict(t, missing=["wavy"]), {"match": right})["ok"]   # a form with no plant
    ctx = {"common": "wheat", "name": "Triticum aestivum"}
    txt = reviewer.form_prompt(card, ctx, t)
    assert "- drooping: leaves hang" in txt and "- erect: leaves upright" in txt and "2 simulated" in txt


@pytest.mark.parametrize("tell_apart", [True, False])
def test_review_round_with_organ_forms(monkeypatch, tmp_path, tell_apart):
    import copy
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    sd = tmp_path / "set"
    sd.mkdir()
    r = rows()
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {}, "plants": r}))
    lib, fcard = _forms_lib(tmp_path)
    card = copy.deepcopy(CARD)
    card["identity"]["organ_forms"] = fcard["identity"]["organ_forms"]
    card["identity"]["groups"] = fcard["identity"]["groups"]
    card["identity"].pop("plant_types", None)
    monkeypatch.setattr(reviewer, "_card", lambda lib: card)
    monkeypatch.setattr(reviewer, "organ_shots", lambda lib, organ, ids: {})   # no Helios in tests
    task = reviewer.form_tasks(lib, card, seed=1)[0]
    truth = {p["label"]: p["form"] for p in task["plants"]}
    expected = {"A": "possible", "B": "possible", "C": "unusual", "D": "possible", "M": "possible", "P": "wrong", "Q": "doubtful"}

    def complete(msgs):
        text = msgs[0]["content"][0]["text"]
        if "What crop plant is it" in text:
            return json.dumps({"guesses": [{"name": "banana"}]}), None
        if "What is missing" in text:
            return json.dumps({"missing": []}), None
        if "different form of the leaf" in text:
            return json.dumps({"match": truth if tell_apart else {k: "none" for k in truth}, "why": "w"}), None
        if "You are now told which form" in text:
            return json.dumps({"true": {k: {"verdict": "yes", "why": "w"} for k in truth}}), None
        return json.dumps(ans(expected[text.split("views of plant ")[1][0]])), None

    out = reviewer.review(str(lib), votes=1, complete=complete, set_dir=str(sd), workers=1, log=False)
    assert out["forms"][0]["right"] == (2 if tell_apart else 0)
    assert {v["verdict"] for v in out["forms"][0]["true"].values()} == {"yes"}
    assert out["verdict"] == ("PASS" if tell_apart else "FAIL")
    assert f"organ forms, leaf (tall): {'PASS' if tell_apart else 'FAIL'}" in reviewer.short(out)


def test_form_tasks_leave_out_not_built_forms(tmp_path):
    lib, card = _forms_lib(tmp_path)
    (lib / "batches").mkdir()
    (lib / "batches/b01.yaml").write_text(yaml.safe_dump({"design": {"forms_not_built": ["drooping"]}}))
    (lib / "manifest.yaml").write_text(yaml.safe_dump({"batches": [{"id": "b01"}]}))
    assert reviewer.not_built_forms(lib) == {"drooping"}
    assert reviewer.form_tasks(lib, card, seed=1) == []          # one form left: nothing to tell apart


def test_each_plant_is_judged_with_its_own_forms():
    card = {**CARD, "identity": {**CARD["identity"], "organ_forms": {"flag_leaf": {
        "droopy": {"description": "the blade bends away and hangs"}, "erect": {"description": "upright"}}}}}
    ctx = reviewer._context(card)
    t = reviewer.forms_text({"forms": {"flag_leaf": "droopy"}}, ctx)
    assert "flag leaf droopy (the blade bends away and hangs)" in t and "not a fault in itself" in t
    assert reviewer.forms_text({"forms": {}}, ctx) == "" and reviewer.forms_text({}, ctx) == ""
    p = reviewer.PLANT.format(label="A", measured="", forms=t, earlier="", compare="", compare_field="", anchor="",
                              anchor_field="", faults_max=3, **ctx)
    assert t in p and '"trait": "<a measurement above, or none>"' in p


def test_the_form_test_shows_the_forms_organ_close_up(tmp_path, monkeypatch):
    lib, card = _forms_lib(tmp_path)
    t = reviewer.form_tasks(lib, card, seed=1)[0]
    ctx = {"common": "wheat", "name": "Triticum aestivum"}
    ids = [p["plant"] for p in t["plants"]]
    assert "close-ups of each plant's leaf below" in reviewer.form_prompt(card, ctx, t, {i: "x" for i in ids})
    assert "where it was found, else of its main organ" in reviewer.form_prompt(card, ctx, t, {ids[0]: "x"})
    assert "close-ups of each plant's main organ below" in reviewer.form_prompt(card, ctx, t, {})
    shot = tmp_path / "organ.png"
    Image.new("RGB", (50, 50), (200, 0, 0)).save(shot)
    from agml_agent import helios_tools as ht
    monkeypatch.setattr(ht, "render_path", lambda lib, i, close=False: None)
    sheet = reviewer.forms_sheet(lib, t, {ids[0]: shot})
    assert sheet.getpixel((150, 20 + 420 + 25)) == (200, 0, 0)           # the organ close-up, under plant 1
    assert sheet.getpixel((450, 20 + 420 + 25)) != (200, 0, 0)          # plant 2: none found, the main organ's


def _dis_rows():
    rows = [{"label": chr(65 + k), "kind": "library", "plant_type": "tall", "measured": {"tillers_per_plant": v}}
            for k, v in enumerate([30, 24, 33, 10, 12, 11])]
    rows.append({"label": "P", "kind": "test_pushed", "plant_type": "tall", "measured": {"tillers_per_plant": 40}})
    return rows


def _fault(trait="tillers_per_plant", d="too much"):
    return {"overall": "doubtful", "faults": [{"part": "tillers", "problem": "far too many stems, a crowded bouquet",
                                                "trait": trait, "direction": d}]}


DIS_CARD = {"traits": [{"trait": "tillers_per_plant", "min": 8, "max": 35, "unit": "count"}]}


def test_faults_on_plants_inside_the_card_range_are_a_card_disagreement():
    rows = _dis_rows()
    ans = [_fault(), _fault(), _fault(), ans_ok := {"overall": "possible", "faults": []}, ans_ok, ans_ok, _fault()]
    d = reviewer.card_disagreements(DIS_CARD, rows, ans)
    assert len(d) == 1
    x = d[0]
    assert x["trait"] == "tillers_per_plant" and x["direction"] == "too much" and x["plant_type"] == "tall"
    assert x["plants"] == ["A", "B", "C"] and x["of"] == 6 and x["values"] == [24, 30, 33]
    assert x["others"] == [10, 11, 12] and x["range"] == [8, 35]                     # the pushed test is left out
    txt = reviewer.disagreement_text(x)
    assert "3 of the 6 tall plants" in txt and "8-35" in txt and "10, 11, 12" in txt and "crowded bouquet" in txt


@pytest.mark.parametrize("change", ["outside", "too_few", "no_trait", "no_direction"])
def test_no_card_disagreement_without_all_its_conditions(change):
    rows, ok = _dis_rows(), {"overall": "possible", "faults": []}
    ans = [_fault(), _fault(), _fault(), ok, ok, ok, ok]
    card = DIS_CARD
    if change == "outside":          # one faulted plant outside the range: the builder's fault, the check finds it
        card = {"traits": [{"trait": "tillers_per_plant", "min": 8, "max": 32, "unit": "count"}]}
    elif change == "too_few":
        ans = [_fault(), ok, ok, ok, ok, ok, ok]
    elif change == "no_trait":
        ans = [_fault("none"), _fault("none"), _fault("none"), ok, ok, ok, ok]
    else:
        ans = [_fault(d="none")] * 3 + [ok] * 4
    assert reviewer.card_disagreements(card, rows, ans) == []


def test_card_range_takes_the_types_own_rows_and_leaves_out_form_rows():
    card = {"traits": [{"trait": "t", "min": 1, "max": 9, "unit": "m"},
                       {"trait": "t", "min": 2, "max": 3, "unit": "m", "plant_type": "short"},
                       {"trait": "t", "min": 0, "max": 99, "unit": "m", "organ_form": "awned"}]}
    assert reviewer.card_range(card, "t", "short") == (2, 3, "m")
    assert reviewer.card_range(card, "t", "tall") == (1, 9, "m")
    assert reviewer.card_range(card, "u", "tall") is None


@pytest.mark.parametrize("a, b, same", [
    ("whole-plant habit / leaf arrangement", "whole plant / leaf arrangement (above view)", True),
    ("tiller ears / inflorescences", "inflorescences / tiller ears", True),
    ("leaf blade", "leaf blades (side, above)", True),
    ("leaf surface / colour", "leaf blade", False),
    ("p1", "p2", False),
    ("", "leaf", False),
])
def test_fault_parts_match_by_their_words(a, b, same):
    assert reviewer.same_part(a, b) is same


def test_a_fault_named_again_in_new_words_is_the_open_one_still_there():
    rows = [{"label": "A", "kind": "library", "plant_type": "t"}]
    e1 = reviewer.log_entry([], "Wheat", "round", "lib", rows,
                            [_ans("wrong", [("whole-plant habit / leaf arrangement", "a flat rosette")])], [])
    shown = reviewer.open_faults([e1], "Wheat")
    e2 = reviewer.log_entry([e1], "Wheat", "trial", "try", rows,
                            [_ans("doubtful", [("whole plant / leaf arrangement (above view)", "spokes of a wheel")])],
                            shown)
    assert e2["faults"] == [] and e2["reworded"] == {"1": "spokes of a wheel"} and e2["still_there"] == [1]


def test_every_open_fault_is_shown_and_the_builder_sees_what_was_fixed(monkeypatch, tmp_path):
    many = [{"id": k, "part": f"part{k}", "problem": "p " * 200, "plant": "A", "plant_type": "t"} for k in range(1, 26)]
    text = reviewer.earlier_text(many)
    assert text.count("- id ") == reviewer.EARLIER_MAX == 20 and "id 6:" in text and "id 5:" not in text
    assert "..." in text and "do not name it again" in text                    # long problems are cut short
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    log = [{"crop": "Wheat", "kind": "round", "faults": many[:3], "closed": []},
           {"crop": "Wheat", "kind": "trial", "faults": many[3:], "closed": [2]},
           {"crop": "Wheat", "kind": "round", "faults": [], "closed": [3]}]
    (run / "logs/reviewer.jsonl").write_text("\n".join(json.dumps(e) for e in log))
    t = reviewer.open_faults_text(run, "Wheat")
    assert "(23 open; those the reader found the build's to fix, then the most recent:)" in t and t.count("open fault ") == 20
    assert "found fixed since the previous round: 2 (part2); 3 (part3)" in t
    (run / "logs/reviewer.jsonl").write_text("")
    assert reviewer.open_faults_text(run, "Wheat") == ""


def test_the_librarys_stage_is_told_to_the_reviewer(monkeypatch):
    monkeypatch.setenv("LIBRARY_STAGE", "ripening")
    ctx = reviewer._context(CARD)
    assert "growth stage: ripening" in ctx["stage_text"]
    p = reviewer.PLANT.format(label="A", measured="", forms="", earlier="", compare="", compare_field="", anchor="",
                              anchor_field="", faults_max=3, **ctx)
    assert "growth stage: ripening" in p and "growth stage: ripening" in reviewer.MISSING.format(**ctx)
    monkeypatch.delenv("LIBRARY_STAGE")
    assert reviewer._context(CARD)["stage_text"] == ""


# ---- the coverage sheet: plant types and organ forms together (26 Dec) ----------------------------------------------

FCARD = {"identity": {"accepted_name": "Triticum aestivum", "common_names": ["bread wheat"], "form": "tillering_grass",
                      "plant_types": {"semi_dwarf": {"description": "short"}, "tall": {"description": "tall landrace"}},
                      "organ_forms": {"inflorescence": {"awns": {
                          "awned": {"description": "long awns", "sources": []},
                          "awnless": {"description": "no awns", "types": ["tall"], "sources": []}}}}},
         "architecture": [], "traits": []}


def frows():
    out = []
    for k, (t, f) in enumerate([("semi_dwarf", "awned"), ("tall", "awned"), ("tall", "awnless"), ("semi_dwarf", "awned")]):
        out.append({"label": chr(65 + k), "kind": "library", "expect": None, "plant": k, "plant_type": t,
                    "forms": {"inflorescence.awns": f}, "measured": {"plant_height": 0.7 + k / 10}})
    out.append({"label": "P", "kind": "test_pushed", "expect": "fail", "plant": 1, "plant_type": "tall",
                "forms": {"inflorescence.awns": "awnless"}, "pushed": "plant_height", "valid": True, "measured": {}})
    return out


def test_coverage_cells_and_sheet(tmp_path):
    r = frows()
    for x in r:
        for v in ("side", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"{x['label']}_{v}.png")
    types, cols, cell = reviewer.coverage_cells(FCARD, r)
    assert types == ["semi_dwarf", "tall"] and cols == [("inflorescence.awns", "awned"), ("inflorescence.awns", "awnless")]
    assert cell[("semi_dwarf", "inflorescence.awns", "awned")]["label"] == "A"
    assert cell[("tall", "inflorescence.awns", "awnless")]["label"] == "C"          # the test plant P is not used
    assert cell[("semi_dwarf", "inflorescence.awns", "awnless")] is None
    im = reviewer.coverage_sheet(tmp_path, FCARD, r)
    assert im.width == 110 + 190 * 2 and reviewer.coverage_on(FCARD, r) and not reviewer.coverage_on(CARD, rows())
    p = reviewer.coverage_prompt(FCARD, reviewer._context(FCARD))
    assert "- semi_dwarf: short" in p and "inflorescence (awns): awnless: no awns (in types: tall)" in p


def test_coverage_score():
    a = {"types": {"semi_dwarf": {"grade": "possible"}, "tall": {"grade": "doubtful", "why": "too short"}},
         "forms": {"awned": {"grade": "possible"}, "awnless": {"grade": "possible"}}, "faults": [{"part": "x"}] * 5}
    s = reviewer.coverage_score(a)
    assert s["ok"] and s["why"] == {"tall": "too short"} and len(s["faults"]) == reviewer.FAULTS_MAX
    assert not reviewer.coverage_score({**a, "forms": {"awned": {"grade": "wrong"}}})["ok"]
    assert reviewer.coverage_score({"error": "x"})["ok"] is None          # no answer: not judged, fails nothing


def test_review_round_asks_for_the_coverage_sheet_and_files_its_faults(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    sd = tmp_path / "set"; sd.mkdir()
    r = frows()
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {"plant_height": "m"}, "plants": r}))
    lib = tmp_path / "lib"; lib.mkdir()
    monkeypatch.setattr(reviewer, "_card", lambda lib: FCARD)
    monkeypatch.setattr(reviewer, "form_tasks", lambda *a, **k: [])
    cov = {"types": {"semi_dwarf": {"grade": "possible"}, "tall": {"grade": "wrong", "why": "no taller"}},
           "forms": {"awned": {"grade": "possible"}},
           "faults": [{"part": "culm", "organ": "whole_plant", "aspect": "habit", "problem": "tall type not taller",
                       "plant": "B"}]}

    limits = {}

    def complete(msgs, max_tokens=None):
        text = msgs[0]["content"][0]["text"]
        if "plant types and organ forms together" in text:
            limits["coverage"] = max_tokens
        if "What crop plant is it" in text:
            return json.dumps({"guesses": [{"name": "bread wheat (Triticum aestivum)"}]}), None
        if "What is missing" in text:
            return json.dumps({"missing": []}), None
        if "plant types and organ forms together" in text:
            return json.dumps(cov), None
        return json.dumps(ans("wrong" if "plant P" in text else "possible")), None

    log = tmp_path / "reviewer.jsonl"
    out = reviewer.review(str(lib), votes=3, complete=complete, set_dir=str(sd), workers=2, log=log)
    assert (sd / "coverage.png").exists() and limits["coverage"] == reviewer.COVERAGE_TOKENS and out["coverage"]["types"]["tall"] == "wrong"
    assert out["verdict"] == "FAIL" and out["coverage"]["ok"] is False           # a type graded wrong fails the review
    entry = json.loads(log.read_text().splitlines()[-1])
    assert any(f["problem"] == "tall type not taller" and f["plant"] == "coverage" for f in entry["faults"])
    assert "coverage" not in entry["grades"]
    assert "plant types and organ forms together" in reviewer.short(out) and "type tall wrong" in reviewer.short(out)


def test_a_form_unlike_its_description_fails_and_goes_on_the_checklist(monkeypatch, tmp_path):
    """26 Dec (run 8b): an "awnless" ear that kept the simulator's bristles was told apart blind; told the forms, the
    reviewer must say whether each plant matches its form's description."""
    import copy
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    sd = tmp_path / "set"; sd.mkdir()
    r = rows()
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {}, "plants": r}))
    lib, fcard = _forms_lib(tmp_path)
    card = copy.deepcopy(CARD)
    card["identity"]["organ_forms"] = fcard["identity"]["organ_forms"]
    card["identity"]["groups"] = fcard["identity"]["groups"]
    card["identity"].pop("plant_types", None)
    monkeypatch.setattr(reviewer, "_card", lambda lib: card)
    monkeypatch.setattr(reviewer, "organ_shots", lambda lib, organ, ids: {})
    task = reviewer.form_tasks(lib, card, seed=1)[0]
    truth = {p["label"]: p["form"] for p in task["plants"]}
    bad = sorted(truth)[0]
    told = []

    def complete(msgs):
        text = msgs[0]["content"][0]["text"]
        if "What crop plant is it" in text:
            return json.dumps({"guesses": [{"name": "banana"}]}), None
        if "What is missing" in text:
            return json.dumps({"missing": []}), None
        if "different form of the leaf" in text:
            return json.dumps({"match": truth, "why": "w"}), None
        if "You are now told which form" in text:
            told.append(text)
            return json.dumps({"true": {k: {"verdict": "no" if k == bad else "partly", "why": "bristles all round"}
                                        for k in truth}}), None
        g = "possible" if "plant P" not in text and "plant Q" not in text else "wrong"
        return json.dumps({**ans(g), "faults": [{"part": "pseudostem", "organ": "pseudostem", "aspect": "colour",
                                                  "problem": "too pale"}]}), None

    log = tmp_path / "reviewer.jsonl"
    out = reviewer.review(str(lib), votes=1, complete=complete, set_dir=str(sd), workers=1, log=log)
    f = out["forms"][0]
    assert f["right"] == len(truth) and f["unlike"] == [truth[bad]] and not f["ok"] and out["verdict"] == "FAIL"
    assert all(f"plant {k}: {v}:" in told[0] for k, v in truth.items())          # told each plant's form
    entry = json.loads(log.read_text().splitlines()[-1])
    assert any(x["problem"].startswith(f"the {truth[bad]} form does not look like its description") and
               x["organ"] == "leaf" and x["plant"] == "forms" for x in entry["faults"])
    assert "matches its description: no (bristles all round)" in reviewer.short(out)
    ok = reviewer.form_score(task, {"match": truth, "true_answer": {"true": {k: {"verdict": "partly"} for k in truth}}})
    assert ok["ok"] and reviewer.form_score(task, {"match": truth})["ok"]      # partly passes; no second answer: fails nothing


def test_coverage_leaves_out_forms_with_no_plant():
    """27 Dec, run 9: the five ear shapes and awnless had no plant (not built), and the reviewer graded their empty
    columns "possible"; they are now named as not shown, not graded."""
    r = [x for x in frows() if x["forms"]["inflorescence.awns"] != "awnless"]
    gone = reviewer.coverage_unshown(FCARD, r)
    assert gone == ["inflorescence (awns): awnless"]
    p = reviewer.coverage_prompt(FCARD, reviewer._context(FCARD), r)
    assert "do not grade them.\n- inflorescence (awns): awnless" in p and "awnless: no awns" not in p
    a = {"types": {"tall": {"grade": "possible"}}, "forms": {"inflorescence (awns): awned": {"grade": "possible"},
                                                             "inflorescence (awns): awnless": {"grade": "possible"}}}
    s = reviewer.coverage_score(a, gone)
    assert list(s["forms"]) == ["inflorescence (awns): awned"] and s["not_shown"] == gone
    assert reviewer.coverage_unshown(FCARD, frows()) == [] and reviewer.coverage_unshown(FCARD, None) == []


# ---- growth stages (28 Dec) ---------------------------------------------------------------------------------------

def _staged_set(sd, ages=None, with_std=True):
    ages = ages or {"1": 15.0, "5": 60.0, "9": 120.0}
    r = rows()
    for x in r:
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(sd / f"{x['label']}_{v}.png")
    strips = []
    for n in (1, 2):
        st = {}
        for b, d in ages.items():
            Image.new("RGB", (40, 60), (0, 100 + int(b) * 10, 0)).save(sd / f"S{n}_side_s{b}.png")
            st[b] = {"age": d, "side": f"S{n}_side_s{b}.png", "height_m": 0.1 * int(b), "measured": {}, "outside": [],
                     "faults": []}
        strips.append({"label": f"S{n}", "kind": "library", "plant": n, "plant_type": "cavendish", "forms": {},
                       "stage_kept": {b: True for b in ages}, "stages": st})
    (sd / "set.json").write_text(json.dumps({"library": "l", "units": {"leaf_lamina_length": "m"}, "plants": r,
                                             "stages": ages, "strips": strips}))
    if with_std:
        for b in ages:
            Image.new("RGB", (40, 60), (0, 90, 0)).save(sd / f"anchor_side_s{b}.png")
        Image.new("RGB", (40, 60), (0, 90, 0)).save(sd / "anchor_side.png")
        Image.new("RGB", (40, 60), (0, 90, 0)).save(sd / "anchor_top.png")
        (sd / "anchor.json").write_text(json.dumps({"model": "wheat", "age_days": 120.0, "stages": {
            b: {"age": d, "height_m": 0.05 * int(b), "side": f"anchor_side_s{b}.png"} for b, d in ages.items()}}))
    return strips


def test_stage_test_tasks_are_shuffled_and_scored_within_one_stage():
    strip = {"label": "S1", "stages": {"1": {}, "3": {}, "5": {}, "7": {}, "9": {}}}
    t = reviewer.stage_test_task(strip, seed=1)
    assert sorted(t["letters"].values(), key=int) == ["1", "3", "5", "7", "9"] and t == reviewer.stage_test_task(strip, 1)
    guess = {k: int(b) + (1 if k == "a" else 0) for k, b in t["letters"].items()}
    assert reviewer.stage_test_score(t, {"stages": guess})["ok"]
    wrong = {k: 9 - int(b) for k, b in t["letters"].items()}                    # reversed: only the middle is near
    s = reviewer.stage_test_score(t, {"stages": wrong})
    assert not s["ok"] and s["near"] == "1 of 5 within 1 stage"
    assert not reviewer.stage_test_score(t, {"error": "timeout"})["ok"]


def test_strip_sheets_show_each_stage_and_the_standard(tmp_path):
    strips = _staged_set(tmp_path)
    im = reviewer.strip_sheet(tmp_path, strips[0])
    assert im.width == 3 * 300
    std = reviewer.strip_sheet(tmp_path, {}, "anchor", json.loads((tmp_path / "anchor.json").read_text()))
    assert std.width == 3 * 300
    t = reviewer.stage_test_task(strips[0])
    assert reviewer.stage_test_sheet(tmp_path, strips[0], t).width == 3 * 300


def test_a_staged_round_grades_every_stage_and_runs_the_stage_test(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    monkeypatch.setenv("LIBRARY_STAGES", "1,5,9")
    sd = tmp_path / "set"; sd.mkdir()
    strips = _staged_set(sd)
    lib = tmp_path / "lib"; lib.mkdir()
    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    monkeypatch.setattr(reviewer, "form_tasks", lambda *a, **k: [])
    seen = {"strip": [], "test": [], "plant": []}
    monkeypatch.setattr(reviewer, "stage_test_task", lambda strip, seed=1: {   # in stage order, so the fake can answer
        "strip": strip["label"], "letters": {chr(97 + i): b for i, b in enumerate(sorted(strip["stages"], key=int))}})

    def complete(msgs, max_tokens=None):
        text = msgs[0]["content"][0]["text"]
        if "What crop plant is it" in text:
            return json.dumps({"guesses": [{"name": "banana"}]}), None
        if "What is missing" in text:
            return json.dumps({"missing": []}), None
        if "at each growth stage the library shows" in text:
            seen["strip"].append((text, len(msgs[0]["content"])))
            g = "wrong" if "(S2)" in text else "possible"
            return json.dumps({"stages": {"1": {"grade": g, "why": "too tall for a seedling"}, "5": {"grade": "possible"},
                                          "9": {"grade": "possible"}}, "grows_like_crop": "partly", "overall": "possible",
                               "why": "w", "faults": [{"part": "seedling", "stage": 1, "organ": "whole_plant",
                                                       "aspect": "length", "problem": "seedling as tall as the ripe plant"}]}), None
        if "in a random order" in text:
            seen["test"].append(text)
            return json.dumps({"stages": {"a": 1, "b": 5, "c": 9}}), None
        seen["plant"].append(text)
        return json.dumps(ans("possible")if "plant P" not in text and "plant Q" not in text else ans("wrong")), None

    log = tmp_path / "reviewer.jsonl"
    out = reviewer.review(str(lib), votes=1, complete=complete, set_dir=str(sd), workers=2, log=log)
    assert len(seen["strip"]) == 2 and len(seen["test"]) == 2
    text, parts = seen["strip"][0]
    assert "BBCH 1: Leaf development, 15 days" in text and "standard" in text and parts == 3   # text, strip, standard
    assert all("BBCH 9" in p and "last growth stage" in p for p in seen["plant"])
    st = out["stages"]
    assert st["strip_stages"] == "5 of 6 stages possible or unusual" and st["stage_test"] == "passed on 2 of 2 strips"
    assert st["ok"] and out["verdict"] == "PASS"                                   # 1 bad of 6 is within MAX_BAD
    entry = json.loads(log.read_text().splitlines()[-1])
    assert any(f["problem"] == "seedling as tall as the ripe plant" and f["plant"] in ("S1", "S2") for f in entry["faults"])
    short = reviewer.short(out)
    assert "growth stages: PASS" in short and "BBCH 1 wrong: too tall for a seedling" in short


def test_a_staged_round_fails_when_the_stages_cannot_be_told(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    sd = tmp_path / "set"; sd.mkdir()
    _staged_set(sd, with_std=False)
    lib = tmp_path / "lib"; lib.mkdir()
    monkeypatch.setattr(reviewer, "_card", lambda lib: CARD)
    monkeypatch.setattr(reviewer, "form_tasks", lambda *a, **k: [])
    monkeypatch.setattr(reviewer, "anchor_on", lambda: False)

    def complete(msgs, max_tokens=None):
        text = msgs[0]["content"][0]["text"]
        if "What crop plant is it" in text:
            return json.dumps({"guesses": [{"name": "banana"}]}), None
        if "at each growth stage the library shows" in text:
            assert len(msgs[0]["content"]) == 2 and "standard" not in text.split("The stages")[0]
            return json.dumps({"stages": {b: {"grade": "possible"} for b in ("1", "5", "9")}, "overall": "possible"}), None
        if "in a random order" in text:
            return json.dumps({"stages": {"a": 9, "b": 9, "c": 9}}), None          # every picture seen as ripe
        return json.dumps(ans("wrong") if "plant P" in text or "plant Q" in text else ans("possible")), None

    out = reviewer.review(str(lib), votes=1, complete=complete, set_dir=str(sd), workers=1, log=False)
    assert not out["stages"]["ok"] and out["verdict"] == "FAIL" and out["stages"]["stage_test"] == "passed on 0 of 2 strips"


def test_reviewer_calls_are_priced_into_the_runs_cost_ledger(monkeypatch, tmp_path):
    u = {"prompt_cache_hit_tokens": 1_000_000, "prompt_cache_miss_tokens": 2_000_000, "completion_tokens": 500_000,
         "prompt_tokens": 3_000_000, "completion_tokens_details": {"reasoning_tokens": 1}}
    assert reviewer.usage_cost(u, "0.006,0.3,1.2") == round(0.006 + 0.6 + 0.6, 6)
    assert reviewer.usage_cost({"prompt_tokens": 1_000_000, "completion_tokens": 0}, "0.006,0.3,1.2") == 0.3
    assert reviewer.usage_cost(u, None) is None
    led = tmp_path / "reviewer_cost.jsonl"
    monkeypatch.delenv("REVIEWER_COST_LOG", raising=False)
    reviewer.record_cost(u)                                                      # no ledger: nothing written
    monkeypatch.setenv("REVIEWER_COST_LOG", str(led)); monkeypatch.setenv("PRICES", "0.006,0.3,1.2")
    monkeypatch.delenv("REVIEWER_PRICES", raising=False)
    reviewer.record_cost(u); reviewer.record_cost(u)
    lines = [json.loads(x) for x in led.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["cost_usd"] == 1.206 and "completion_tokens_details" not in lines[0]["usage"]


def test_a_plant_reviewed_at_an_early_stage_is_shown_and_judged_there(monkeypatch, tmp_path):
    monkeypatch.setattr(reviewer, "PLANT_VOTES", 1)
    r = rows()
    for x in r:
        x.update(stage=3, age=40.0, views=f"{x['label']}_s3", measured_last={"leaf_lamina_length": 2.0})
        for v in ("side", "top", "close"):
            Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"{x['label']}_s3_{v}.png")
    r[0].update(stage=9, views="A")                                       # A at the last stage: its own pictures
    for v in ("side", "top"):
        Image.new("RGB", (40, 60), (0, 120, 0)).save(tmp_path / f"A_{v}.png")
    rs = {"plants": r, "units": {}}
    seen = []
    ask = lambda text, image, *extra, **k: (seen.append((text, image)), ans("possible"))[1]
    job = reviewer._plant_job(ask, tmp_path, rs, reviewer._context(CARD), [x["label"] for x in r[:4]], "")
    job(r[1])
    text, im = seen[0]
    assert "growth stage BBCH 3" in text and "40 days" in text and "not missing" in text
    job(r[0])
    assert "BBCH 9" in seen[1][0] and "BBCH 3" not in seen[1][0]


def test_card_disagreements_are_per_review_stage():
    card = {"traits": [{"trait": "plant_height", "min": 0.6, "max": 1.0, "unit": "m"},
                       {"trait": "plant_height", "min": 0.1, "max": 0.3, "unit": "m", "stage": 3}]}
    f = {"faults": [{"trait": "plant_height", "direction": "too much", "problem": "too tall"}], "overall": "doubtful"}
    rs = [{"label": c, "kind": "library", "plant_type": "t", "stage": 3, "measured": {"plant_height": 0.25}} for c in "ABC"]
    out = reviewer.card_disagreements(card, rs, [f, f, f])
    assert out and out[0]["range"] == [0.1, 0.3] and out[0]["stage"] == 3 and out[0]["of"] == 3
    assert "at BBCH 3" in reviewer.disagreement_text(out[0])
