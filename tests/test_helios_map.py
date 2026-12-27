from pathlib import Path

import yaml

from agml_agent import helios_map as hm

CARD = {"organs": {"plant": "plant", "stem": "plant", "leaf": "stem", "leaf_sheath": "leaf"},
        "traits": [{"trait": "plant_height", "min": 0.6, "max": 1.0}, {"trait": "flag_leaf_angle", "min": 10, "max": 60},
                   {"trait": "grain_number", "min": 20, "max": 60}, {"trait": "plant_height", "min": 0.9, "max": 1.3}]}


def _src(tmp_path):
    src = tmp_path / "helios"
    f = src / "plugins/plantarchitecture/src/PlantLibrary.cpp"
    f.parent.mkdir(parents=True)
    f.write_text("\n".join(["// filler"] * 10 + ["shoot.internode_length_max = 0.15;", "leaf prototype;",
                                                   "setGrassFlagLeafAngle(phytomer, 33);"] + ["// filler"] * 100))
    return src


def _map(**kw):
    m = {"crop": "Triticum aestivum", "card": "cards/crops/poaceae/triticum_aestivum.yaml", "helios_model": "wheat",
         "organs": {"stem": {"helios": "drawn", "how": "tubes", "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:11"},
                    "leaf": {"helios": "drawn", "how": "one blade per phytomer", "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:12"},
                    "leaf_sheath": {"helios": "not_drawn", "how": "the internode runs to the ligule"}},
         "parameters": [{"name": "mainstem.internode_length_max", "default": 0.15, "sets": "internode length",
                         "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:11"}],
         "traits": {"plant_height": {"status": "parameter", "parameter": "mainstem.internode_length_max", "how": "scale",
                                     "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:11"},
                    "flag_leaf_angle": {"status": "fixed", "value": "33 deg", "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:13"},
                    "grain_number": {"status": "not_in_helios", "how": "the build adds the grains"}}}
    m.update(kw)
    return m


def test_a_complete_map_with_real_citations_passes(tmp_path):
    err, warn = hm.problems(_map(), CARD, _src(tmp_path))
    assert err == [] and warn == []


def test_every_card_organ_and_trait_must_be_mapped(tmp_path):
    m = _map()
    del m["organs"]["leaf_sheath"]; del m["traits"]["grain_number"]
    err, _ = hm.problems(m, CARD, _src(tmp_path))
    assert "organs: leaf_sheath (on the card) is missing" in err and "traits: grain_number (on the card) is missing" in err


def test_citations_are_opened_and_must_show_the_parameter(tmp_path):
    src = _src(tmp_path)
    m = _map(parameters=[{"name": "tiller_count", "sets": "tillers", "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:11"}])
    m["traits"]["plant_height"]["parameter"] = "tiller_count"
    m["organs"]["leaf"]["source"] = "plugins/plantarchitecture/src/PlantLibrary.cpp:9999"
    m["traits"]["flag_leaf_angle"]["source"] = "nowhere.cpp:3"
    err, _ = hm.problems(m, CARD, src)
    assert any('"tiller_count" is not within' in e for e in err)
    assert any("has 113 lines" in e for e in err)
    assert any("no file nowhere.cpp" in e for e in err)


def test_statuses_and_their_fields(tmp_path):
    m = _map()
    m["traits"]["plant_height"] = {"status": "parameter", "parameter": "made_up"}
    m["traits"]["flag_leaf_angle"] = {"status": "fixed", "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:13"}
    m["traits"]["grain_number"] = {"status": "maybe"}
    err, _ = hm.problems(m, CARD, _src(tmp_path))
    assert "traits plant_height: parameter made_up is not in parameters" in err
    assert "traits flag_leaf_angle: give the value Helios fixes (value)" in err
    assert any(e.startswith("traits grain_number: status is") for e in err)


def test_a_crop_helios_lacks_is_all_not_in_helios(tmp_path):
    m = _map(helios_model="none", parameters=[])
    m["organs"] = {o: {"helios": "not_drawn", "how": "built in Python"} for o in ("stem", "leaf", "leaf_sheath")}
    m["traits"] = {t: {"status": "not_in_helios", "how": "built"} for t in ("plant_height", "flag_leaf_angle", "grain_number")}
    src = _src(tmp_path)
    assert hm.problems(m, CARD, src) == ([], [])
    m["traits"]["plant_height"] = {"status": "fixed", "value": "1 m", "source": "plugins/plantarchitecture/src/PlantLibrary.cpp:11"}
    assert "traits plant_height: helios_model is none, so every trait is not_in_helios" in hm.problems(m, CARD, src)[0]


def test_check_reads_the_map_and_its_card_from_the_run(tmp_path):
    run = tmp_path / "run"
    (run / "cards/crops/poaceae").mkdir(parents=True)
    (run / "cards/crops/poaceae/triticum_aestivum.yaml").write_text(yaml.safe_dump(CARD))
    p = hm.map_path(run, "Triticum aestivum")
    assert p == run / "memory/sim/triticum_aestivum/helios_map.yaml"
    assert hm.check(p, run, None)["errors"][0].startswith("no map at memory/sim/triticum_aestivum")
    p.parent.mkdir(parents=True)
    p.write_text(yaml.safe_dump(_map()))
    r = hm.check(p, run, _src(tmp_path))
    assert r["ok"] and r["traits"] == {"parameter": 1, "fixed": 1, "not_in_helios": 1} and r["organs_drawn"] == 2
    assert hm.text(r).startswith("helios map: PASS")


def test_the_study_session_builds_nothing(monkeypatch):
    from agml_agent import mcp_server
    monkeypatch.setenv("AGML_SESSION", "study")
    assert "study session" in mcp_server._study_only()["error"]
    monkeypatch.setenv("AGML_SESSION", "grow")
    assert mcp_server._study_only() is None


def test_the_session_name_reaches_the_servers():
    from agml_agent.agent_loop import server_params
    conf = {"agml": {"command": "x", "args": [], "env": {}}}
    assert server_params(conf, "builder", None, "study")["agml"].env["AGML_SESSION"] == "study"
    assert "AGML_SESSION" not in server_params(conf, "builder")["agml"].env


FORM_CARD = {**CARD, "identity": {"organ_forms": {"leaf": {"erect": {"description": "upright"},
                                                           "droopy": {"description": "hanging"}}}}}


def test_build_parameters_must_be_the_models_own(tmp_path):
    src = _src(tmp_path)
    err, _ = hm.problems(_map(), CARD, src, build_names=["tiller_count"])
    assert any("tiller_count" in e and "missing" in e for e in err)
    m = _map(build_parameters={"tiller_count": {"sets": "tillers per plant"}, "spike_length": {"sets": "x"}})
    err, _ = hm.problems(m, CARD, src, build_names=["tiller_count"])
    assert err == ["build_parameters spike_length: not a build parameter of wheat (it accepts: tiller_count)"]
    assert hm.problems(_map(), CARD, src, build_names=None)[0] == []          # Helios not asked: not compared
    no_sets = _map(build_parameters={"tiller_count": {}})
    assert any("say what it sets" in e for e in hm.problems(no_sets, CARD, src, ["tiller_count"])[0])


def test_every_card_organ_form_says_what_will_show_it(tmp_path):
    src = _src(tmp_path)
    err, _ = hm.problems(_map(), FORM_CARD, src)
    assert "organ_forms: leaf.erect (on the card) is missing: say what will show it" in err
    forms = {"leaf.erect": {"by": "helios_parameter", "parameter": "mainstem.internode_length_max", "how": "pitch"},
             "leaf.droopy": {"by": "build_parameter", "parameter": "leaf_droop", "how": "droop"}}
    err, _ = hm.problems(_map(organ_forms=forms), FORM_CARD, src)
    assert err == ["organ_forms leaf.droopy: leaf_droop is not in build_parameters"]
    forms["leaf.droopy"] = {"by": "not_built", "how": "Helios's blade always arches"}
    assert hm.problems(_map(organ_forms=forms), FORM_CARD, src)[0] == []
    forms["leaf.droopy"] = {"by": "own_organ", "how": "Helios's blade always arches: the builder's own blade"}   # 27 Dec
    assert hm.problems(_map(organ_forms=forms), FORM_CARD, src)[0] == []
    forms["leaf.droopy"] = {"by": "magic", "how": "x"}
    assert any("by is one of" in e for e in hm.problems(_map(organ_forms=forms), FORM_CARD, src)[0])


def test_aspect_forms_are_keyed_organ_aspect_form(tmp_path):
    card = {"identity": {"organ_forms": {"leaf": {"angle": {"erect": {"description": "up"},
                                                            "droopy": {"description": "down"}}}}}}
    assert hm.card_forms(card) == ["leaf.angle.erect", "leaf.angle.droopy"]


def test_check_asks_helios_for_the_named_model(tmp_path):
    run = tmp_path / "run"
    (run / "cards/crops/poaceae").mkdir(parents=True)
    (run / "cards/crops/poaceae/triticum_aestivum.yaml").write_text(yaml.safe_dump(CARD))
    p = hm.map_path(run, "Triticum aestivum")
    p.parent.mkdir(parents=True)
    p.write_text(yaml.safe_dump(_map()))
    asked = []
    r = hm.check(p, run, _src(tmp_path), lambda model: asked.append(model) or ["tiller_count"])
    assert asked == ["wheat"] and not r["ok"] and any("tiller_count" in e for e in r["errors"])
