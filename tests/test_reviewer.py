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
        label = text.split("four views of plant ")[1][0]
        return json.dumps(ans(expected[label])), "thinking"

    out = reviewer.review(str(lib), votes=3, complete=complete, set_dir=str(sd), workers=2)
    blind = [t for t in seen if "What crop plant is it" in t]
    assert len(blind) == 3 and all("banana" not in t.lower() and "musa" not in t.lower() for t in blind)
    plant_prompts = [t for t in seen if "four views of plant" in t]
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
