"""Runs: folder layout, confinement of paths, the agent's file tools, traces through the MCP server, compare."""

import asyncio
import json

import pytest
import yaml

from agml_agent import runs


def _repo(tmp_path):
    """A tiny repository: seed and shared vocab, a prototype, a crop's own sim, one reference card and library."""
    r = tmp_path / "repo"
    for d, files in {"cards/seed": {"traits.yaml": "traits: {}\n", "organs.yaml": "organs:\n  plant: {}\n"},
                     "cards/vocab": {"traits.yaml": "traits:\n  plant_height: {}\n  leaf_length: {}\n",
                                     "organs.yaml": "organs:\n  plant: {}\n  leaf: {}\n"},
                     "cards/sim/prototypes": {"grass_spike.py": "X = 1\n"},
                     "cards/sim/triticum_aestivum": {"link.yaml": "card: x\n", "foundation.py": "Y = 2\n"}}.items():
        (r / d).mkdir(parents=True)
        for n, t in files.items():
            (r / d / n).write_text(t)
    card = {"identity": {"accepted_name": "Triticum aestivum", "family": "Poaceae"},
            "traits": [{"trait": "plant_height", "min": 0.6, "max": 1.2, "unit": "m",
                        "sources": [{"ref": "doi:10.1/a"}, {"ref": "https://x"}]},
                       {"trait": "leaf_length", "min": 0.2, "max": 0.3, "unit": "m", "sources": [{"ref": "doi:10.1/b"}]}]}
    (r / "cards/crops/poaceae").mkdir(parents=True)
    (r / "cards/crops/poaceae/triticum_aestivum.yaml").write_text(yaml.safe_dump(card))
    lib = r / "library/poaceae/triticum_aestivum/v1"
    lib.mkdir(parents=True)
    lib.joinpath("plants.jsonl").write_text("\n".join(json.dumps({"i": i, "measured": {"plant_height": h}})
                                                      for i, h in enumerate([0.6, 0.9, 1.2])) + "\n")
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "docs.jsonl.gz").write_bytes(b"docs")
    return r, kb, card


def test_new_from_seed_and_shared(tmp_path):
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["Triticum aestivum"], agent="claude", root=r, kb_dir=kb)
    assert (d / "memory/vocab/traits.yaml").read_text() == "traits: {}\n"
    assert not any((d / "memory/sim").iterdir())
    run = yaml.safe_load((d / "run.yaml").read_text())
    assert run["start"] == "seed" and run["kb"]["docs"]["bytes"] == 4 and run["kb_writes"] is False
    assert set(run["memory_at_start"]) == {"vocab/traits.yaml", "vocab/organs.yaml"}
    with pytest.raises(FileExistsError):
        runs.new("a", "seed", ["x"], root=r, kb_dir=kb)
    s = runs.new("b", "shared", ["x"], root=r, kb_dir=kb)
    assert (s / "memory/sim/prototypes/grass_spike.py").exists()
    assert not (s / "memory/sim/triticum_aestivum").exists()          # a crop's own foundation is an answer
    assert "leaf_length" in (s / "memory/vocab/traits.yaml").read_text()


def test_paths_confined_to_the_run(tmp_path):
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["x"], root=r, kb_dir=kb).resolve()
    assert runs.check_paths({"library_dir": "library/poaceae/x/v1"}, d) is None     # read as the run's library/
    assert runs.resolve("library/poaceae/x/v1", d) == d / "library/poaceae/x/v1"
    assert "outside this run" in runs.check_paths({"card_path": "../../repo/cards/crops/x.yaml"}, d)
    assert "outside this run" in runs.check_paths({"library_dirs": ["library/a", str(r / "library")]}, d)
    assert runs.check_paths({"query": "/etc/passwd"}, d) is None                     # not a path argument


def test_file_tools(tmp_path):
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["x"], root=r, kb_dir=kb).resolve()
    w = runs.file_write("cards/crops/poaceae/t.yaml", "a: 1\nb: 2\n", d)
    assert w["ok"] and not w["replaced"]
    assert runs.file_read("cards/crops/poaceae/t.yaml", run=d)["text"] == "a: 1\nb: 2"
    assert runs.file_edit("cards/crops/poaceae/t.yaml", "b: 2", "b: 3", d)["ok"]
    assert "exactly once" in runs.file_edit("cards/crops/poaceae/t.yaml", "zzz", "y", d)["error"]
    for p in ("run.yaml", "traces/mcp.jsonl", "compare/x.md"):
        assert not runs.file_write(p, "x", d)["ok"]
    assert not runs.file_write("../escape.txt", "x", d)["ok"] and not (d.parent / "escape.txt").exists()
    assert not runs.file_read(str(r / "cards/crops/poaceae/triticum_aestivum.yaml"), run=d)["ok"]
    assert "cards/crops/poaceae/t.yaml" in runs.file_list("", d)["files"]


def test_trace_records_full_call(tmp_path):
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["x"], root=r, kb_dir=kb)

    class Img:
        path = "/x/plant_000.png"
    runs.trace("plant_render", {"plant": 0}, Img(), None, 12.3, d)
    runs.trace("kb_search", {"query": "q"}, [{"url": "u", "text": "t"}], None, 4.0, d)
    rec = [json.loads(x) for x in (d / "traces/mcp.jsonl").read_text().splitlines()]
    assert rec[0]["result"] == {"image": "/x/plant_000.png"} and rec[1]["result"][0]["url"] == "u"


def test_mcp_calls_traced_and_confined(tmp_path, monkeypatch):
    from agml_agent import mcp_server as m
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["x"], root=r, kb_dir=kb).resolve()
    monkeypatch.setattr(runs, "active", lambda: d)
    (d / "library/poaceae/t/v1").mkdir(parents=True)
    (d / "library/poaceae/t/v1/plants.jsonl").write_text(json.dumps({"i": 0, "targets": {"h": 1.0},
                                                                     "measured": {"h": 1.1}}) + "\n")
    got = m.library_plants("library/poaceae/t/v1")                  # the run's own library, not the shared one
    assert got[0]["traits"]["h"]["miss"] == 0.1
    out = m.library_plants(str(r / "library/poaceae/triticum_aestivum/v1"))
    assert out["ok"] is False and "outside this run" in out["error"]
    assert m.file_write("cards/crops/poaceae/t.yaml", "a: 1\n")["ok"]
    calls = [json.loads(x) for x in (d / "traces/mcp.jsonl").read_text().splitlines()]
    assert [c["tool"] for c in calls] == ["library_plants", "library_plants", "file_write"]
    assert calls[1]["result"]["ok"] is False and calls[0]["args"] == {"library_dir": "library/poaceae/t/v1",
                                                                       "plants": None, "traits": None}
    tools = {t.name: t for t in asyncio.run(m.mcp.list_tools())}       # signatures survive the wrapper
    assert {"run_info", "file_list", "file_read", "file_write", "file_edit"} <= set(tools)
    assert set(tools["library_batch"].input_schema["properties"]) >= {"link_dir", "library_dir", "plant_type", "n"}


def test_papers_add_refused_in_a_run(tmp_path, monkeypatch):
    from agml_agent import mcp_server as m
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["x"], root=r, kb_dir=kb).resolve()
    monkeypatch.setattr(runs, "active", lambda: d)
    out = m.papers_add("q", ["wheat"], ["height"], "why", confirm=True)
    assert out["ok"] is False and "kb_writes" in out["error"]


def test_compare(tmp_path):
    r, kb, card = _repo(tmp_path)
    d = runs.new("a", "seed", ["Triticum aestivum"], root=r, kb_dir=kb)
    mine = {"identity": card["identity"],
            "traits": [{"trait": "plant_height", "min": 0.9, "max": 1.5, "unit": "m", "sources": [{"ref": "doi:10.1/c"}]},
                       {"trait": "tiller_number", "min": 1, "max": 5, "unit": "count", "sources": []}],
            "relations": [{"x": 1}]}
    (d / "cards/crops/poaceae").mkdir(parents=True, exist_ok=True)
    (d / "cards/crops/poaceae/triticum_aestivum.yaml").write_text(yaml.safe_dump(mine))
    (d / "memory/vocab/traits.yaml").write_text("traits:\n  plant_height: {}\n  tiller_number: {}\n")
    c = runs.compare(d, root=r)
    e = c["crops"]["triticum_aestivum"]
    s = e["cards"]["summary"]
    assert (s["matched"], s["missing"], s["extra"]) == (1, 1, 1)
    ph = next(t for t in e["cards"]["traits"] if t["trait"] == "plant_height")
    assert ph["overlap"] == 0.333 and ph["reference"]["papers"] == 1    # [0.9, 1.2] of [0.6, 1.5]
    assert e["libraries_vs_reference_card"]["v1"]["reference"]["plant_height"] == 1.0
    assert c["memory"]["traits"]["only_run"] == ["tiller_number"] and c["memory"]["files_changed"] == ["vocab/traits.yaml"]
    assert (d / "compare/compare.md").read_text().startswith("# Run a against the shared reference")


def test_overlap_edges():
    assert runs._overlap({"min": 1, "max": 2}, {"min": 3, "max": 4}) == 0.0
    assert runs._overlap({"min": 1, "max": 1}, {"min": 1, "max": 1}) == 1.0
    assert runs._overlap({"min": 1}, {"min": 1, "max": 2}) is None


def test_link_must_name_the_runs_own_card(tmp_path, monkeypatch):
    from agml_agent import helios_tools as ht
    run = (ht.ROOT / "runs" / "_test_link_card").resolve()
    (run / "memory/sim/x").mkdir(parents=True, exist_ok=True)
    try:
        monkeypatch.setattr(runs, "active", lambda: run)
        link = run / "memory/sim/x/link.yaml"
        link.write_text("card: cards/crops/poaceae/triticum_aestivum.yaml\n")      # the shared reference card
        assert "outside this run" in ht._link_card_error(str(link.parent))
        out = ht.try_plants(str(link.parent), "v1", jobs=tmp_path / "jobs")
        assert out["ok"] is False and not (tmp_path / "jobs").exists()
        link.write_text("card: runs/_test_link_card/cards/crops/poaceae/triticum_aestivum.yaml\n")
        assert ht._link_card_error(str(link.parent)) is None
    finally:
        import shutil
        shutil.rmtree(run)


def test_no_live_retrieval_in_a_run(tmp_path, monkeypatch):
    from agml_agent import mcp_server as m
    r, kb, _ = _repo(tmp_path)
    d = runs.new("a", "seed", ["x"], root=r, kb_dir=kb).resolve()
    monkeypatch.setattr(runs, "active", lambda: d)
    out = m.retrieve_grounding("wheat")
    assert out["ok"] is False and "kb_search" in out["error"]


def test_compare_converts_lengths_and_counts_doi_links(tmp_path):
    a = {"traits": [{"trait": "plant_height", "min": 90, "max": 150, "unit": "cm",
                     "sources": [{"ref": "https://doi.org/10.1/A"}, {"ref": "doi:10.1/a"}, {"ref": "https://x"}]}]}
    b = {"traits": [{"trait": "plant_height", "min": 0.6, "max": 1.2, "unit": "m", "sources": []}]}
    row = runs.compare_cards(a, b)["traits"][0]
    assert row["overlap"] == 0.333 and row["run_in_reference_unit"]["min"] == 0.9
    assert row["run"]["papers"] == 1                                          # the same DOI twice
    lib = tmp_path / "lib"
    lib.mkdir()
    lib.joinpath("plants.jsonl").write_text("\n".join(json.dumps({"measured": {"plant_height": h}}) for h in (60, 120)))
    assert runs.library_span(lib, b, built_from=a)["plant_height"] == 1.0   # cm measured, m reference
    assert runs._factor("count", "m") is None


def test_compare_matches_a_renamed_card_and_skips_placeholders(tmp_path):
    import yaml as _y
    from agml_agent import runs as _r
    root = tmp_path / "root"; run = tmp_path / "run"
    card = {"identity": {"accepted_name": "Triticum aestivum"}, "traits": [
        {"trait": "plant_height", "unit": "m", "min": 0.5, "max": 1.5, "sources": []}]}
    (root / "cards/crops/poaceae").mkdir(parents=True); (root / "library").mkdir()
    (root / "cards/crops/poaceae/triticum_aestivum.yaml").write_text(_y.safe_dump(card))
    (run / "cards/crops/poaceae").mkdir(parents=True); (run / "library").mkdir(); (run / "run.yaml").write_text("id: run\n")
    (run / "cards/crops/poaceae/triticum_aestivum.yaml").write_text("# superseded\n")
    renamed = dict(card, identity={"accepted_name": "Triticum aestivum L."})
    (run / "cards/crops/poaceae/triticum_aestivum_l.yaml").write_text(_y.safe_dump(renamed))
    out = _r.compare(run, root=root)
    [entry] = out["crops"].values()
    assert entry["reference_card"] and entry["card"].endswith("triticum_aestivum_l.yaml") and "cards" in entry


def test_file_tools_cannot_write_a_library(tmp_path):
    from agml_agent import runs as _r
    run = tmp_path / "run"; lib = run / "library/poaceae/sp/v1"; lib.mkdir(parents=True)
    (lib / "plants.jsonl").write_text('{"i": 0}\n')
    w = _r.file_write("library/poaceae/sp/v1/plants.jsonl", "forged\n", run=run)
    e = _r.file_edit("library/poaceae/sp/v1/plants.jsonl", '"i": 0', '"i": 1', run=run)
    assert not w["ok"] and not e["ok"] and "library tools" in w["error"]
    assert (lib / "plants.jsonl").read_text() == '{"i": 0}\n'
    assert _r.file_write("notes/sp.md", "ok", run=run)["ok"]   # the rest of the run stays writable


def test_fixed_vocab_run_is_read_only(tmp_path):
    from pathlib import Path
    import shutil
    from agml_agent import runs
    root = tmp_path
    for d in ("cards/vocab", "cards/seed"):
        shutil.copytree(Path(__file__).parent / "fixtures" / "cards_vocab", root / d)
    run = runs.new("r1", "fixed", ["Triticum aestivum"], root=root, kb_dir=tmp_path / "nokb")
    info = yaml.safe_load((run / "run.yaml").read_text())
    assert info["vocab"]["fixed"] and len(info["vocab"]["hash"]) == 16
    assert (run / "memory/vocab/traits.yaml").exists()
    r = runs.file_write("memory/vocab/traits.yaml", "traits: {}\n", run=run)
    assert not r["ok"] and "new_terms" in r["error"]
    assert runs.file_write("cards/crops/x.yaml", "a: 1\n", run=run)["ok"]


def test_each_agent_has_its_own_log_and_cannot_read_anothers(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    (run / "traces").mkdir(parents=True)
    (run / "traces" / "mcp.jsonl").write_text("{}\n")
    (run / "logs").mkdir()
    (run / "logs" / "reader.md").write_text("reader's notes\n")
    (run / "logs" / "reviewer.jsonl").write_text("{}\n")
    monkeypatch.setenv("AGML_ROLE", "builder")
    assert runs.role() == "builder"
    r = runs.log_add("tried longer sheaths; reviewer: still bare", run)
    assert r["ok"] and r["path"] == "logs/builder.md"
    runs.log_add("second", run)
    t = runs.log_read(run=run)["text"]
    assert t.index("still bare") < t.index("second") and t.startswith("## ")
    assert not runs.log_add("  ", run)["ok"]
    assert "another agent's log" in runs.file_read("logs/reader.md", run=run)["error"]
    assert "another agent's log" in runs.file_read("logs/reviewer.jsonl", run=run)["error"]
    assert runs.file_read("logs/builder.md", run=run)["ok"]
    assert "traces/" in runs.file_read("traces/mcp.jsonl", run=run)["error"]
    assert "log_add" in runs.file_write("logs/builder.md", "rewritten", run=run)["error"]
    assert not runs.file_edit("logs/builder.md", "second", "x", run=run)["ok"]
    files = runs.file_list("", run=run)["files"]
    assert "logs/builder.md" in files and "logs/reader.md" not in files and "traces/mcp.jsonl" not in files
    monkeypatch.setenv("AGML_ROLE", "reader")
    assert runs.log_read(run=run)["text"] == "reader's notes\n"
    monkeypatch.delenv("AGML_ROLE")                      # no role: a person; nothing hidden, no own log
    assert runs.file_read("logs/reader.md", run=run)["ok"] and not runs.log_add("x", run)["ok"]


def test_the_builder_asks_about_the_card_and_the_reader_answers(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    monkeypatch.setenv("AGML_ROLE", "builder")
    assert not runs.card_question("peduncle_length", "too short", run)["ok"]          # say why, in a sentence
    q = runs.card_question("peduncle_length, semi_dwarf", "0.47-0.54 m does not fit under a 0.60-0.73 m plant "
                           "with leafy internodes below it", run)
    assert q["ok"] and q["id"] == 1
    assert not runs.card_answer(1, "the builder cannot answer its own question", True, run)["ok"]
    assert "card_question" in runs.file_write("handoff/card_questions.jsonl", "{}", run=run)["error"]
    assert runs.card_questions(run, open_only=True)[0]["about"] == "peduncle_length, semi_dwarf"
    monkeypatch.setenv("AGML_ROLE", "reader")
    assert not runs.card_question("x", "a reader does not ask questions of itself here", run)["ok"]
    assert not runs.card_answer(2, "no such question to answer at all", True, run)["ok"]
    a = runs.card_answer(1, "The range is of regional means of tall accessions; semi-dwarf rows added from two "
                            "sources", True, run)
    assert a["ok"] and runs.card_questions(run, open_only=True) == []
    t = runs.questions_text(run, open_only=False)
    assert "question 1 (peduncle_length, semi_dwarf)" in t and "card changed" in t
    assert runs.questions_text(run, open_only=True) == ""


def test_review_disagreements_become_questions_for_the_reader(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    x = {"trait": "tillers_per_plant", "plant_type": "tall", "direction": "too much", "plants": ["A", "B", "C"],
         "of": 6, "values": [24, 30, 33], "others": [10, 11, 12], "range": [8, 35], "unit": "count",
         "words": ["far too many stems"]}
    review = {"card_disagreements": [x]}
    assert runs.review_questions(run, review) == [1]
    q = runs.card_questions(run, open_only=True)[0]
    assert q["from"] == "reviewer" and q["about"] == "tillers_per_plant (tall)" and "8-35" in q["problem"]
    assert "from the review" in runs.questions_text(run, open_only=True)
    assert runs.review_questions(run, review) == []                 # already asked, same range: not again
    monkeypatch.setenv("AGML_ROLE", "reader")
    assert runs.card_answer(1, "The 35 was an up-to sentence about winter wheat; max now 18 from two panels",
                            True, run)["ok"]
    assert runs.review_questions(run, review) == []                 # answered, range unchanged in the review
    review["card_disagreements"][0] = dict(x, range=[8, 18], values=[16, 17, 18])
    assert runs.review_questions(run, review) == [2]                # the row changed and plants still look wrong
    assert runs.review_questions(run, {}) == []
    monkeypatch.delenv("AGML_ROLE")
    f = tmp_path / "review.json"
    f.write_text(json.dumps({"card_disagreements": [dict(x, trait="leaf_length")]}))
    assert runs.main(["review-questions", str(run), str(f)]) == 0
    assert runs.card_questions(run)[-1]["about"] == "leaf_length (tall)"
    assert runs.main(["review-questions", str(run), str(tmp_path / "none.json")]) == 0   # no review: nothing


def test_rounds_are_the_launchers(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    (run / "memory/sim/x/rounds").mkdir(parents=True)
    from agml_agent import runs as R
    assert "launcher" in (R._writable(run / "memory/sim/x/rounds/rounds.yaml", run) or "")
    assert R._writable(run / "memory/sim/x/helios_map.yaml", run) is None


def _reviewer_log(run, entries):
    p = run / "logs" / "reviewer.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))


def test_faults_that_stay_open_become_questions_for_the_reader(tmp_path, monkeypatch):
    """25 Dec, run 6: faults naming no trait ("bare stalks", "a flat star from above") stayed open five rounds and
    never reached the reader; one open in 2+ round reviews is now asked about once, and needs a verdict."""
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    crop = "Triticum aestivum subsp. aestivum"
    f1 = {"id": 1, "part": "culms", "problem": "thin bare stalks", "plant": "A", "plant_type": "tall"}
    f2 = {"id": 2, "part": "ears", "problem": "beaded spikelets", "plant": "B", "plant_type": "tall"}
    f3 = {"id": 3, "part": "habit", "problem": "flat star from above", "plant": "C", "plant_type": "tall"}
    _reviewer_log(run, [
        {"crop": crop, "kind": "round", "faults": [f1, f2], "still_there": [], "closed": []},
        {"crop": crop, "kind": "trial", "faults": [f3], "still_there": [1, 2], "closed": []},
        {"crop": crop, "kind": "trial", "faults": [], "still_there": [3], "closed": []},
        {"crop": crop, "kind": "round", "faults": [], "still_there": [1], "closed": [2]},
    ])
    assert runs.fault_questions(run, "Triticum aestivum") == [1]     # 1: two rounds; 2 closed; 3 only in trials
    q = runs.card_questions(run, open_only=True)[0]
    assert q["from"] == "reviewer" and q["about"] == "reviewer checklist item 1: culms" and "2 round reviews" in q["problem"]
    assert runs.fault_questions(run, "Triticum aestivum") == []      # asked once
    monkeypatch.setenv("AGML_ROLE", "reader")
    text = "Spaced-plant trials give 8-16 tillers; the long bare culm is the build's short sheaths"
    assert "verdict" in runs.card_answer(1, text, False, run)["error"]
    assert "changed=true" in runs.card_answer(1, text, False, run, verdict="card")["error"]
    assert runs.card_answer(1, text, False, run, verdict="build")["ok"]
    assert runs.fault_verdicts(run) == {1: {"verdict": "build", "text": text}}
    assert "a fault of the build" in runs.questions_text(run, open_only=False)
    monkeypatch.delenv("AGML_ROLE")
    assert runs.main(["fault-questions", str(run), "Triticum aestivum"]) == 0


def test_the_reviewer_and_the_builder_see_the_readers_verdict(tmp_path, monkeypatch):
    from agml_agent import reviewer
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    crop = "Triticum aestivum"
    f1 = {"id": 1, "part": "habit", "problem": "a dense tuft of sixteen stems", "plant": "A", "plant_type": "tall"}
    _reviewer_log(run, [{"crop": crop, "kind": "round", "faults": [f1], "still_there": [], "closed": []},
                        {"crop": crop, "kind": "round", "faults": [], "still_there": [1], "closed": []}])
    runs.fault_questions(run, crop)
    monkeypatch.setenv("AGML_ROLE", "reader")
    runs.card_answer(1, "Spaced plants carry 8-16 tillers in two trials (doi:10.1/x)", False, run, verdict="crop")
    monkeypatch.delenv("AGML_ROLE")
    v = reviewer.run_verdicts(run / "logs" / "reviewer.jsonl")
    shown = reviewer.earlier_text([f1], v)
    assert "real plants of this crop look like this" in shown and "judge only what goes beyond" in shown
    assert reviewer.earlier_text([f1]).count("[") == 0                # no verdict, no note
    assert "real plants of this crop look like this" in reviewer.open_faults_text(run, crop)


def test_at_most_a_few_fault_questions_at_a_time_longest_open_first(tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    fs = [{"id": i, "part": f"part {i}", "problem": f"fault {i}", "plant": "A", "plant_type": "t"} for i in range(1, 9)]
    _reviewer_log(run, [{"crop": "X", "kind": "round", "faults": fs, "still_there": [], "closed": []},
                        {"crop": "X", "kind": "round", "faults": [], "still_there": list(range(1, 9)), "closed": []},
                        {"crop": "X", "kind": "round", "faults": [], "still_there": [7, 8], "closed": []}])
    assert len(runs.fault_questions(run, "X")) == runs.FAULT_QUESTIONS_MAX
    first = [q["key"]["fault"] for q in runs.card_questions(run)][:2]
    assert first == [7, 8]                                            # open in three rounds: asked first
    assert len(runs.fault_questions(run, "X")) == 8 - runs.FAULT_QUESTIONS_MAX   # the rest at the next round


def test_card_gaps_the_builder_filled_go_to_the_reader(tmp_path, monkeypatch):
    """25 Dec: the card had no peduncle length and the builder's own rule went unasked; with no source, the
    builder's choice stands (the reviewer judges the look)."""
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    run = tmp_path / "runs" / "r"
    card = run / "cards/crops/poaceae/x.yaml"
    card.parent.mkdir(parents=True)
    card.write_text(yaml.safe_dump({"build_gaps": {"peduncle_length": "only means", "stem_diameter": "none"}}))
    build = run / "memory/sim/x/foundation.py"
    build.parent.mkdir(parents=True)

    def link(gaps):
        build.write_text("X = 1\nLINK = " + repr({"card": "runs/r/cards/crops/poaceae/x.yaml", "gaps": gaps}) + "\n")
    link({"peduncle_length": "26% of plant height, 4-30 cm"})
    assert runs.gap_questions(run, "x") == [1]                        # only gaps the builder records (LINK gaps)
    qs = runs.card_questions(run)
    assert "26% of plant height" in qs[0]["problem"] and "builder's choice stands" in qs[0]["problem"]
    assert qs[0]["about"] == "card gap: peduncle_length"
    assert runs.gap_questions(run, "x") == []                         # asked once
    link({"peduncle_length": "20% of plant height", "leaf_angle": "Helios default"})
    assert runs.gap_questions(run, "x") == [2]                        # changed choice asked again; leaf_angle is no card gap
    monkeypatch.setenv("AGML_ROLE", "reader")
    assert runs.card_answer(1, "The knowledge base gives only regional means; no range or relation", False, run)["ok"]
    monkeypatch.delenv("AGML_ROLE")
    assert "a card gap the builder filled" in runs.questions_text(run, open_only=False)
    assert runs.gap_questions(tmp_path / "runs" / "none", "x") == []  # no build file: nothing
    assert runs.main(["gap-questions", str(run), "x"]) == 0


def test_faults_the_reader_found_the_builds_come_first_for_the_builder(tmp_path, monkeypatch):
    from agml_agent import reviewer
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    fs = [{"id": i, "part": f"part {i}", "problem": f"fault {i}", "plant": "A", "plant_type": "t"} for i in range(1, 4)]
    _reviewer_log(run, [{"crop": "X", "kind": "round", "faults": fs, "still_there": [], "closed": []},
                        {"crop": "X", "kind": "round", "faults": [], "still_there": [1, 2, 3], "closed": []}])
    runs.fault_questions(run, "X")
    monkeypatch.setenv("AGML_ROLE", "reader")
    q3 = next(q["id"] for q in runs.card_questions(run) if q["key"]["fault"] == 3)
    runs.card_answer(q3, "Nothing on the card makes the stalks bare; the sheaths are missing", False, run, verdict="build")
    monkeypatch.delenv("AGML_ROLE")
    t = reviewer.open_faults_text(run, "X")
    assert t.index("open fault 3") < t.index("open fault 1") and "the build's to fix" in t
