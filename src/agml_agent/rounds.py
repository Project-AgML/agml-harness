"""The best build file so far: one record per reviewed round, and putting the best one back when a round is worse.

After each full check and review (grow, fix1, fix2, ...) the launcher records the round: the build file as it was
(memory/sim/<genus_species>/rounds/<label>.py) and how the round went (rounds/rounds.yaml): library plants the
reviewer passed (possible or unusual), library plants, whether the library check passed. A round is worse than the
best so far when the review failed where the best's passed, or the reviewer passed fewer library plants, or both
agree and its library check failed where the best's passed (29 Dec: the reviewer first, see score(); from 24 Dec
to 29 Dec a passing check ranked first, after run 5 ended on a 28-plant library whose check failed, chosen over a
68-plant one whose check passed by 3 against 1 of 12 plants passed). Then the best round's build file is put back and its library re-assembled from its batches (they stay on
disk: batch.py assemble), and the next session is told. At the end of a crop the run's library is the best round's.
Equal rounds (25 Dec): the one with fewer library plants the reviewer called wrong, then the later (run 6's fix 1 and fix
2 both passed the check with 0 of 12 passed; the earlier was kept although fix 2 had no plant judged wrong and was the
builder's later work, and a skipped round then put fix 1's build file back).
A round whose builder session the run's deadline or budget stopped is not compared and is never the best (23 Dec: a
fix round cut off mid-regrow had 37 plants and a failing check only because it was unfinished; scoring it would have
put the earlier build file back over changes no review had judged). The builder carries on from it when the run
resumes.
rounds/ is written only by the launcher (runs._writable refuses it to the agents).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

PASS = ("possible", "unusual")
ROOT = Path(__file__).resolve().parents[2]


def sim_dir(run: Path, slug: str) -> Path:
    return run / "memory" / "sim" / slug


def rounds_dir(run: Path, slug: str) -> Path:
    return sim_dir(run, slug) / "rounds"


def load(run: Path, slug: str) -> list[dict]:
    """The recorded rounds, each with "stopped": why its builder session ended (from its trace when the record has
    none: rounds recorded before 23 Dec)."""
    f = rounds_dir(run, slug) / "rounds.yaml"
    rs = (yaml.safe_load(f.read_text()) or []) if f.exists() else []
    for r in rs:
        if "stopped" not in r:
            r["stopped"] = session_stop(run, slug, r["round"])
    return rs


def session_stop(run: Path, slug: str, label: str) -> str | None:
    """Why the builder session of a round ended ("done", "deadline", ...), from the last result line of its trace
    (traces/agent_<n>_<slug>_<label>.jsonl); None without one."""
    stop = None
    for t in sorted((run / "traces").glob(f"agent_*_{slug}_{label}.jsonl")):
        for line in t.read_text().splitlines():
            if '"type": "result"' in line:
                try:
                    stop = json.loads(line).get("stop")
                except json.JSONDecodeError:
                    pass
    return stop


UNFINISHED = ("deadline", "budget")   # stop reasons of a builder session cut off before it finished


def unfinished(r: dict) -> bool:
    """A round the run's deadline or budget stopped: not compared, never the best."""
    return r.get("stopped") in UNFINISHED


def score(r: dict) -> tuple:
    """A passing review first, then library plants the reviewer passed, then a passing library check, then fewer
    judged wrong, then more graded possible (not only unusual), then better against the Helios standard (better minus
    worse), then fewer checklist items open. 29 Dec (Earl): the reviewer ranks before the library check (how the plants
    look decides the library; the correlation check stays loose, 23 Dec); run 13 had kept fix3 (check ok, review FAIL
    on 3 ear forms) over fix4 (review PASS, every form told apart, one correlation short). 26 Dec: run 7's passing fix rounds (12 of 12, check ok, none wrong) were split on the open
    count first, which rises when the reviewer looks closer; it kept fix 2 (7 possible, 2 better / 4 worse) over fix 5
    (11 possible, 3 better / 1 worse), and Earl chose fix 5. 26 Dec (Earl): a passing review counts before plants
    passed; run 8b kept grow (12 of 12 passed, FAIL on a leaf angle form) over fix 3 (9 of 12, PASS, every organ
    form told apart blind) and started fix 4 from grow."""
    return (r.get("verdict") == "PASS", r.get("passed") or 0, bool(r.get("check_ok")), -(r.get("wrong") or 0), r.get("possible") or 0,
            r.get("versus_standard") or 0, -((r.get("checklist") or {}).get("open") or 0))


def best(rs: list[dict]) -> dict | None:
    """The best round: a passing review, then most library plants passed by the reviewer, then a passing library check, then fewest judged
    wrong, then most graded possible, then best against the Helios standard, then fewest checklist items open; the
    later of equals (the builder's later work, which no review found worse). Rounds the deadline or budget
    stopped are left out."""
    out = None
    for r in rs:
        if unfinished(r):
            continue
        if out is None or score(r) >= score(out):
            out = r
    return out


def _review(review_json: Path | None) -> tuple[int | None, int | None, str | None, int | None]:
    """(library plants passed, library plants reviewed, verdict, library plants judged wrong) from a review file."""
    g = grades(review_json)
    return g.get("passed"), g.get("reviewed"), g.get("verdict"), g.get("wrong")


def grades(review_json: Path | None) -> dict:
    """The review's grades of the library plants: passed (possible or unusual), possible, wrong, reviewed, verdict,
    and versus_standard (plants better than the Helios standard minus worse; None without the comparison)."""
    if not review_json or not review_json.is_file():
        return {}
    d = json.loads(review_json.read_text())
    lib = [p for p in d.get("plants") or [] if p.get("kind") == "library"]
    overall = [((p.get("answer") or {}).get("overall")) for p in lib]
    vs = d.get("versus_standard")
    return {"passed": sum(o in PASS for o in overall), "possible": overall.count("possible"),
            "wrong": overall.count("wrong"), "reviewed": len(lib), "verdict": d.get("verdict"),
            "versus_standard": (vs.get("better", 0) - vs.get("worse", 0)) if isinstance(vs, dict) else None}


def _check_ok(check_txt: Path | None, slug: str) -> bool:
    """Whether the library check (check.py) passed, from the launcher's check file."""
    if not check_txt or not check_txt.is_file():
        return False
    # the library is named after the card the build file links: the species slug or a name below it (run 6's
    # triticum_aestivum_subsp_aestivum, 24 Dec), as the launcher's crop_lib finds it
    ok = re.compile(rf"/{re.escape(slug)}(_[a-z0-9_]+)?: ok$")
    return any(ok.search(line.rstrip()) for line in check_txt.read_text().splitlines())


def _sha(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def record(run: Path, slug: str, label: str, check_txt: Path | None, review_json: Path | None,
           lib: Path | None) -> dict:
    """Record one reviewed round: its build file and its result."""
    d = rounds_dir(run, slug)
    d.mkdir(parents=True, exist_ok=True)
    found = sim_dir(run, slug) / "foundation.py"
    if found.is_file():
        shutil.copyfile(found, d / f"{label}.py")
    g = grades(review_json)
    passed, reviewed, verdict, wrong = g.get("passed"), g.get("reviewed"), g.get("verdict"), g.get("wrong")
    plants = None
    if lib and (lib / "manifest.yaml").is_file():
        plants = (yaml.safe_load((lib / "manifest.yaml").read_text()).get("plants") or {}).get("count")
    r = {"round": label, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "build_file": f"rounds/{label}.py",
         "sha256": _sha(found), "passed": passed or 0, "reviewed": reviewed, "wrong": wrong or 0, "possible": g.get("possible") or 0,
         "versus_standard": g.get("versus_standard"), "verdict": verdict,
         "check_ok": _check_ok(check_txt, slug), "plants": plants, "stopped": session_stop(run, slug, label),
         **_checklist(run, slug)}
    rs = [x for x in load(run, slug) if x["round"] != label] + [r]
    (d / "rounds.yaml").write_text("# reviewed rounds of the build file (written by the launcher, agml_agent.rounds)\n"
                                   + yaml.safe_dump(rs, sort_keys=False))
    return r


def _checklist(run: Path, slug: str) -> dict:
    """The reviewer's checklist at this round (checklist.py): items open and fixed so far, and fixed since the
    previous round, a measure of progress beside the pass count (not used to rank rounds)."""
    try:
        from agml_agent import checklist, reviewer
        crop = slug.replace("_", " ")
        entries = reviewer.read_log(run / reviewer.LOG)
        its = checklist.items(entries, crop)
    except Exception:          # no reviewer log (review off): no checklist
        return {}
    if not its:
        return {}
    n_open = sum(it["status"] == "open" for it in its)
    return {"checklist": {"open": n_open, "fixed": len(its) - n_open,
                          "fixed_since_last": len(checklist.fixed_last_round(entries, crop))}}


def describe(r: dict) -> str:
    c = r.get("checklist") or {}
    return (f"{r['round']}: reviewer passed {r['passed']} of {r.get('reviewed') or 0} library plants"
            + (f" ({r['wrong']} judged wrong)" if r.get("wrong") else "")
            + (f", {r['possible']} graded possible" if r.get("possible") is not None else "")
            + (f", against the Helios standard {r['versus_standard']:+d} (better minus worse)"
               if r.get("versus_standard") is not None else "") + ", "
            + (f"checklist {c['open']} open, {c['fixed_since_last']} fixed since the previous round, " if c else "")
            + f"library check {'ok' if r.get('check_ok') else 'not ok'}, {r.get('plants') or 0} plants"
            + (f" (stopped by the {r['stopped']}: not compared)" if unfinished(r) else ""))


def restore(run: Path, slug: str, r: dict, lib: Path | None) -> str:
    """Put round r's build file back and re-assemble the library from the batches grown from it."""
    src = rounds_dir(run, slug) / f"{r['round']}.py"
    shutil.copyfile(src, sim_dir(run, slug) / "foundation.py")
    msg = f"the build file of {r['round']} is back in memory/sim/{slug}/foundation.py"
    if lib and (lib / "batches").is_dir():
        p = subprocess.run([str(ROOT / "sim/.venv-helios/bin/python"), str(ROOT / "sim/library/batch.py"), "assemble",
                            str(lib)], capture_output=True, text=True, cwd=ROOT)
        out = (p.stdout or p.stderr).strip().splitlines()
        msg += "; library: " + (out[-1] if out else f"assemble exited {p.returncode}")
    return msg


def after(run: Path, slug: str, lib: Path | None) -> str:
    """After a round is recorded: if it is worse than the best, put the best back. Returns the note for the next
    session (empty when the latest round is the best)."""
    rs = load(run, slug)
    if rs and unfinished(rs[-1]):
        return (f"Round {rs[-1]['round']} was stopped by the run's {rs[-1]['stopped']} before it finished, so it is not compared "
                f"with the earlier rounds: your build file and library are as you left them; finish what you were "
                f"doing (library_check, library_view) before new changes.")
    if len(rs) < 2:
        return ""
    last, top = rs[-1], best(rs)
    if top is None or score(last) >= score(top) or top is last:
        return ""
    msg = restore(run, slug, top, lib)
    return (f"The last round was worse than an earlier one. {describe(last)}; best so far {describe(top)}. "
            f"So {msg}. Your later build file is kept in memory/sim/{slug}/{last['build_file']} (and each round's in "
            f"rounds/, with rounds.yaml): take from it only a change you can show makes the plants look more like "
            f"the crop, one change at a time, and ask the reviewer before growing.")


def final(run: Path, slug: str, lib: Path | None) -> str:
    """At the end of a crop: the run's library is the best round's. Puts the best round's build file back when the
    build file in place differs (also after a last round the budget cut short, which after() leaves for the builder
    to finish). Returns what was done, or "" when the best build file is already in place."""
    top = best(load(run, slug))
    if top is None or _sha(sim_dir(run, slug) / "foundation.py") == top.get("sha256"):
        return ""
    return f"the run's library is the best round's, {describe(top)}: " + restore(run, slug, top, lib)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("run", type=Path); r.add_argument("slug"); r.add_argument("label")
    r.add_argument("--check", type=Path); r.add_argument("--review", type=Path); r.add_argument("--lib", type=Path)
    a_ = sub.add_parser("after")
    a_.add_argument("run", type=Path); a_.add_argument("slug"); a_.add_argument("--lib", type=Path)
    f_ = sub.add_parser("final")
    f_.add_argument("run", type=Path); f_.add_argument("slug"); f_.add_argument("--lib", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "record":
        print(describe(record(a.run, a.slug, a.label, a.check, a.review, a.lib)))
    elif a.cmd == "final":
        print(final(a.run, a.slug, a.lib))
    else:
        print(after(a.run, a.slug, a.lib))
    return 0


if __name__ == "__main__":
    sys.exit(main())
