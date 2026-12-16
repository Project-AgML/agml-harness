"""The reviewer agent: its verdict rules, its prompts (blind, per plant, what is missing) and its hidden test
plants, with a scripted model and a review set on disk (no API calls, no Helios)."""
import json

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
    assert all("id 4: bunch: no hands" in t for t in seen if "views of plant" in t)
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
