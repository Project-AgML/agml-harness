"""Helios agent tools: jobs (one at a time, exit codes), trial and library plants, renders, the Helios source, and
their MCP registration. No Helios build runs here: jobs run small shell commands."""

import asyncio
import json
import sys
import time

from agml_agent import helios_tools as ht


def wait(job_id, jobs, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = ht.status(job_id, jobs=jobs)
        if s["state"] != "running":
            return s
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_job_runs_and_reports_exit(tmp_path):
    jobs = tmp_path / "jobs"
    j = ht.start("try", [sys.executable, "-c", "print('hello')"], None, jobs)
    assert j["ok"]
    s = wait(j["job_id"], jobs)
    assert s["state"] == "done" and s["exit"] == 0 and s["log_tail"] == ["hello"]
    j = ht.start("rebuild", [sys.executable, "-c", "import sys; print('differs'); sys.exit(1)"], None, jobs)
    s = wait(j["job_id"], jobs)
    assert s["state"] == "failed" and s["exit"] == 1


def test_one_job_at_a_time(tmp_path):
    jobs = tmp_path / "jobs"
    a = ht.start("build", [sys.executable, "-c", "import time; time.sleep(3)"], None, jobs)
    b = ht.start("build", [sys.executable, "-c", "print(1)"], None, jobs)
    assert a["ok"] and not b["ok"] and a["job_id"] in b["error"]
    wait(a["job_id"], jobs)
    assert not ht.running(jobs)


def test_unknown_job(tmp_path):
    assert not ht.status("nope", jobs=tmp_path)["ok"]


def test_build_refuses_existing_version(tmp_path):
    lib = tmp_path / "v1"
    lib.mkdir()
    r = ht.build("cards/x/sim/y", str(lib), "v1", jobs=tmp_path / "jobs")
    assert not r["ok"] and "append-only" in r["error"]
    assert not (tmp_path / "jobs").exists()


def test_build_command_is_the_cli(tmp_path):
    argv = ht._build_argv("L", "OUT", "v2", 5, 3, 40.0, "agent", False)
    assert argv[1].endswith("sim/library/build.py") and argv[2:] == [
        "build", "L", "OUT", "--variant", "v2", "--n", "5", "--seed", "3", "--built-by", "agent", "--age", "40.0",
        "--no-render"]
    assert ht._build_argv("L", "OUT", "v2", 1, 1, None, "a", True, "R")[-2:] == ["--renders", "R"]


def fake_library(d):
    d.mkdir(parents=True)
    rows = [{"i": 0, "group": None, "targets": {"plant_height": 1.0, "fruit_length": 0.2},
             "measured": {"plant_height": 1.05, "fruit_length": 0.2, "fruits_per_hand": 20.0}},
            {"i": 1, "group": "tall", "targets": {"plant_height": 2.0}, "measured": {"plant_height": 1.8}}]
    (d / "plants.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return d


def test_plants_targets_against_measured(tmp_path):
    lib = fake_library(tmp_path / "lib")
    ps = ht.plants(str(lib))
    assert [p["i"] for p in ps] == [0, 1]
    assert ps[0]["traits"]["plant_height"]["miss"] == 0.05
    assert ps[0]["traits"]["fruits_per_hand"] == {"target": None, "measured": 20.0, "miss": None}
    assert ps[1]["traits"]["plant_height"]["miss"] == -0.1
    only = ht.plants(str(lib), ids=[1], traits=["plant_height"])
    assert len(only) == 1 and list(only[0]["traits"]) == ["plant_height"]
    assert ht.plants(str(tmp_path / "missing")) == []


def test_finished_trial_reports_plants(tmp_path):
    jobs, lib = tmp_path / "jobs", fake_library(tmp_path / "try")
    j = ht.start("try", [sys.executable, "-c", "pass"], str(lib), jobs)
    s = wait(j["job_id"], jobs)
    assert s["plants"]["plants"] == 2 and s["plants"]["traits"]["plant_height"]["measured_max"] >= 1.8   # a summary
    assert ht.status(j["job_id"], jobs=jobs, per_plant=True)["plants"][1]["traits"]["plant_height"]["measured"] == 1.8


def test_render_path_trial_and_library(tmp_path, monkeypatch):
    trial = fake_library(tmp_path / "try")
    (trial / "renders" / "plants").mkdir(parents=True)
    (trial / "renders" / "plants" / "plant_000.png").write_bytes(b"png")
    assert ht.render_path(str(trial), 0).name == "plant_000.png"
    assert ht.render_path(str(trial), 1) is None
    monkeypatch.setattr(ht, "ROOT", tmp_path)
    monkeypatch.setattr(ht, "RENDERS", tmp_path / "sim/out/library")
    lib = fake_library(tmp_path / "library/fam/sp/v1")
    cache = tmp_path / "sim/out/library/fam/sp/v1/plants"
    cache.mkdir(parents=True)
    (cache / "close_001.png").write_bytes(b"png")
    assert ht.render_path(str(lib), 1, close=True) == cache / "close_001.png"


def test_report_only_writes_under_out_or_runs(tmp_path):
    r = ht.report(str(tmp_path / "elsewhere"), [])
    assert not r["ok"] and "sim/out/" in r["error"]


def test_source_search_and_read(tmp_path):
    src = tmp_path / "helios"
    (src / "plugins").mkdir(parents=True)
    (src / "plugins" / "PlantLibrary.cpp").write_text("void a(){}\nvoid buildWheatPlant(){\n  int tillers = 3;\n}\n")
    r = ht.source_search(r"buildWheat", root=src)
    assert r["ok"] and r["hits"] == ["plugins/PlantLibrary.cpp:2: void buildWheatPlant(){"]
    r = ht.source_read("plugins/PlantLibrary.cpp", 2, 2, root=src)
    assert r["text"] == "2: void buildWheatPlant(){\n3:   int tillers = 3;" and r["total"] == 4
    assert not ht.source_read("../outside.txt", root=src)["ok"]


def test_source_needs_helios_src(monkeypatch):
    monkeypatch.delenv("HELIOS_SRC", raising=False)
    assert not ht.source_search("x")["ok"]


def test_view_sheet_of_a_trial(tmp_path):
    from PIL import Image
    trial = fake_library(tmp_path / "try")
    d = trial / "renders" / "plants"; d.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (360, 640), (0, 120, 0)).save(d / f"plant_{i:03d}.png")
    Image.new("RGB", (480, 480), (200, 0, 0)).save(d / "close_000.png")
    out = ht.view_sheet(str(trial))
    im = Image.open(out)
    assert out.parent == d and im.size == (600, 22 + 420 + 300)          # 2 plants, a close-up row
    assert im.getpixel((150, 22 + 420 + 150)) == (200, 0, 0) and im.getpixel((450, 22 + 420 + 150)) == (255, 255, 255)
    assert ht.view_sheet(str(trial), [5]) is None                          # no render for plant 5
    assert Image.open(ht.view_sheet(str(trial), [1], close=False)).size == (300, 22 + 420)


def test_mcp_helios_tools_registered():
    from agml_agent import mcp_server as m
    names = {t.name for t in asyncio.run(m.mcp.list_tools())}
    assert {"library_check", "library_batch", "library_coverage", "plant_try", "job_status", "library_plants",
            "plant_render", "library_view", "library_report", "helios_source_search", "helios_source_read"} <= names
    assert not {"library_build", "library_refresh", "library_rebuild"} & names     # the batch loop replaces them


def test_status_waits_for_the_job(tmp_path):
    jobs = tmp_path / "jobs"
    j = ht.start("rebuild", [sys.executable, "-c", "import time; time.sleep(2)"], None, jobs)
    t0 = time.monotonic()
    assert ht.status(j["job_id"], jobs=jobs)["state"] == "running"            # no wait: answers at once
    s = ht.status(j["job_id"], jobs=jobs, wait=20, poll=0.2)
    assert s["state"] == "done" and time.monotonic() - t0 < 10


def test_source_search_skips_folders_matching_the_glob(tmp_path):
    from agml_agent import helios_tools as ht
    (tmp_path / "docs.cpp").mkdir(); (tmp_path / "a.cpp").write_text("int spike = 1;\n")
    r = ht.source_search("spike", "*.cpp", root=tmp_path)
    assert r["ok"] and r["hits"] == ["a.cpp:1: int spike = 1;"]


def test_build_wants_a_version_folder_not_inside_another_library(tmp_path):
    from agml_agent import helios_tools as ht
    lib = tmp_path / "runs/r/library/fabaceae/glycine_max"
    assert "library/<family>/<genus_species>/<version>" in ht.build("x", str(lib), "v1")["error"]   # no version folder
    assert "library/<family>" in ht.build("x", str(tmp_path / "library/fabaceae"), "v1")["error"]
    lib.mkdir(parents=True); (lib / "manifest.yaml").write_text("x: 1\n")                         # a library at the top
    r = ht.build("x", str(lib / "v1b"), "v1b")
    assert not r["ok"] and "inside the library" in r["error"]
    assert ht._library_dir_error(str(tmp_path / "runs/r/library/fabaceae/glycine_max2/v1")) is None


def test_organ_view_sheet_and_errors(tmp_path, monkeypatch):
    """organ_view runs views.py organ (batch libraries and trials alike) and puts the close-ups in one labelled sheet;
    a failure returns its message."""
    import subprocess as sp
    from pathlib import Path
    from PIL import Image
    from agml_agent import helios_tools as ht
    monkeypatch.setattr(ht, "VIEWS", tmp_path / "views")
    calls = []

    def fake_run(argv, **k):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
        for i in argv[argv.index("--plants") + 1].split(","):
            Image.new("RGB", (480, 480), "yellow").save(out / f"organ_berry_fruit_{int(i):03d}.png")
        return sp.CompletedProcess(argv, 0, "plant 0: ok\nplant 1: ok\n", "")
    monkeypatch.setattr(ht.subprocess, "run", fake_run)
    r = ht.organ_view("sim/out/try/x", "berry_fruit", [0, 1, 2, 3, 4, 5])
    assert r["ok"] and calls[0][1].endswith("views.py") and calls[0][2:4] == ["organ", str(ht.ROOT / "sim/out/try/x")]
    assert calls[0][calls[0].index("--plants") + 1] == "0,1,2,3"                # at most 4 plants
    assert Image.open(r["sheet"]).size == (1600, 422)

    monkeypatch.setattr(ht.subprocess, "run", lambda argv, **k: sp.CompletedProcess(
        argv, 0, "plant 0: plant 0 does not rebuild to its record (its build file or card changed since)\n", ""))
    r = ht.organ_view("sim/out/try/y", "berry_fruit")
    assert not r["ok"] and "does not rebuild to its record" in r["error"]


def test_organs_view_takes_batch_plants_and_makes_one_sheet(tmp_path, monkeypatch):
    """organs_view runs views.py organs for up to 4 plants, library numbers or batch plants (b24:3), and joins the
    coloured side views into one sheet."""
    import subprocess as sp
    from pathlib import Path
    from PIL import Image
    from agml_agent import helios_tools as ht
    monkeypatch.setattr(ht, "VIEWS", tmp_path / "views")
    calls = []

    def fake_run(argv, **k):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
        for i in argv[argv.index("--plants") + 1].split(","):
            tag = f"{int(i):03d}" if i.isdigit() else i.replace(":", "_")
            Image.new("RGB", (500, 1200), "purple").save(out / f"organs_{tag}.png")
        return sp.CompletedProcess(argv, 0, "plant 3: ok\n", "")
    monkeypatch.setattr(ht.subprocess, "run", fake_run)
    r = ht.organs_view("runs/r/library/poaceae/triticum_aestivum", [3, "b24:11", 5, 6, 7])
    assert r["ok"] and calls[0][2] == "organs"
    assert calls[0][calls[0].index("--plants") + 1] == "3,b24:11,5,6"           # at most 4 plants
    assert Image.open(r["sheet"]).size == (4 * 480, 22 + 1100)
    assert r["sheet"].name == "organs_003_b24_11_005_006.png"


def test_standard_sheet_puts_helios_own_plant_beside_the_plants(tmp_path, monkeypatch):
    """25 Dec: library_view standard: Helios's plant (side, above) first, then the plants, side over above."""
    from PIL import Image
    monkeypatch.setattr(ht, "ROOT", tmp_path)
    monkeypatch.setattr(ht, "STANDARD", tmp_path / "sim/out/standard")
    trial = fake_library(tmp_path / "runs/r1/try/t1")
    d = trial / "renders" / "plants"; d.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (360, 640), (0, 120, 0)).save(d / f"plant_{i:03d}.png")
        Image.new("RGB", (400, 400), (0, 0, 200)).save(d / f"top_{i:03d}.png")
    built = []

    def make_anchor(lib, out):
        built.append(out)
        Image.new("RGB", (360, 640), (200, 0, 0)).save(out / "anchor_side.png")
        Image.new("RGB", (400, 400), (200, 200, 0)).save(out / "anchor_top.png")
        (out / "anchor.json").write_text('{"model": "wheat"}')
        return {"model": "wheat"}
    from agml_agent import reviewer
    monkeypatch.setattr(reviewer, "make_anchor", make_anchor)
    r = ht.standard_sheet(str(trial))
    im = Image.open(r["sheet"])
    assert r["ok"] and r["standard"] == {"model": "wheat"} and built == [tmp_path / "sim/out/standard/r1"]
    assert im.size == (900, 22 + 420 + 300)                              # the standard + 2 plants
    assert im.getpixel((150, 22 + 210)) == (200, 0, 0) and im.getpixel((150, 22 + 420 + 150)) == (200, 200, 0)
    assert im.getpixel((450, 22 + 420 + 150)) == (0, 0, 200)              # a plant from above
    assert ht.standard_sheet(str(trial), [1])["ok"] and len(built) == 1   # built once per run
    assert not ht.standard_sheet(str(trial), [7])["ok"]                   # no render for plant 7


def test_no_standard_sheet_without_a_helios_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ht, "ROOT", tmp_path)
    monkeypatch.setattr(ht, "STANDARD", tmp_path / "sim/out/standard")
    from agml_agent import reviewer
    monkeypatch.setattr(reviewer, "make_anchor", lambda lib, out: None)
    r = ht.standard_sheet(str(fake_library(tmp_path / "runs/r1/try/t1")))
    assert not r["ok"] and "no standard plant" in r["error"]
