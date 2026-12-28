"""Experiment runs: one folder per run, so a run never writes the shared memory and every step is on record.

    runs/<run_id>/
      run.yaml      what the run started from: memory (seed | shared), crops, agent, git commit, the KB's state
      memory/       a copy taken at the start, grown by the run: vocab/ (the reader agent's), sim/ (the builder agent's)
      cards/        the run's crop cards (cards/crops/<family>/<genus_species>.yaml) and terms/
      library/      the run's crop libraries (<family>/<genus_species>/<variant>/)
      traces/       mcp.jsonl: every tool call through the MCP server (arguments, full result, error, time)
      compare/      `agml-agent-run compare`: the run against the shared reference (cards/, library/)
      docs/         the brief (scripts/mcp_run/brief/BRIEF.md, also the prompt); read-only to the agent
      try/          trial plants of the Helios tools (jobs stay global in sim/out/jobs: one GPU job at a time)

    agml-agent-run new RUN_ID --start seed|shared --crops "Triticum aestivum" ... [--agent ...] [--notes ...]
    agml-agent-run compare runs/RUN_ID            # writes runs/RUN_ID/compare/{summary.yaml,compare.md}
    AGML_RUN_DIR=runs/RUN_ID agml-agent-mcp        # the MCP server inside a run: paths confined, calls traced

Starting points. `fixed`: memory/vocab is a copy of the shared cards/vocab that the agent cannot write (its hash is in
run.yaml); a card adds terms it needs in its own new_terms section. `seed`: memory/vocab is a copy of cards/seed (BBCH stages, organ `plant`, empty traits and forms)
and memory/sim is empty. `shared`: memory/vocab is a copy of cards/vocab and memory/sim holds the shared growth-form
prototypes (cards/sim/prototypes), but no crop's own foundation (those are answers for a reference crop).

Inside a run the MCP server refuses any path argument outside the run folder, so the agent cannot read the
shared cards or libraries it is scored against, and it cannot grow the knowledge base unless run.yaml says
kb_writes: true. Promoting a run's results to the shared folders is a reviewed commit, never a tool.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
SUBDIRS = ("memory/vocab", "memory/sim", "cards/crops", "cards/terms", "library", "traces", "compare", "try")
PROTECTED = ("run.yaml", "traces", "compare", "jobs", "docs")   # written by the harness, never by the agent's file tools
LIBRARY_ONLY_BY_TOOLS = "library"   # written only by library_build / library_rebuild / library_refresh (their subprocesses)
PATH_ARGS = ("card_path", "terms_path", "vocab_dir", "link_dir", "library_dir", "out_dir", "library_dirs", "path")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git() -> dict:
    def g(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT)
        return r.stdout.strip()
    return {"commit": g("rev-parse", "--short", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--", "src", "sim/library", "cards"))}


def kb_state(kb_dir: Path) -> dict:
    """What the run searched: the KB's docs file (size, time, hash) and its release id if one was taken."""
    docs = kb_dir / "docs.jsonl.gz"
    if not docs.exists():
        return {"dir": str(kb_dir), "docs": None}
    st = docs.stat()
    man = kb_dir / "manifest.json"
    rel = (json.loads(man.read_text()) if man.exists() else {}).get("release")
    return {"dir": str(kb_dir), "docs": {"bytes": st.st_size, "mtime": int(st.st_mtime), "sha256": _sha(docs)},
            "release": rel["id"] if rel else None}


def helios_src_state() -> dict | None:
    """The Helios source the agent may read ($HELIOS_SRC): path and the commits of it and its helios-core."""
    p = os.environ.get("HELIOS_SRC")
    if not p or not Path(p).is_dir():
        return None
    def head(d):
        r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() or None
    core = Path(p) / "helios-core"
    return {"path": p, "commit": head(p), "helios_core": head(core) if core.is_dir() else None}


def _files(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): _sha(p)[:16] for p in sorted(d.rglob("*")) if p.is_file()}


def new(run_id: str, start: str, crops: list[str], agent: str = "", notes: str = "", kb_writes: bool = False,
        root: Path = ROOT, kb_dir: Path | None = None) -> Path:
    """Create runs/<run_id>/ with its memory copied from the seed or the shared memory."""
    if start not in ("seed", "shared", "fixed"):
        raise ValueError("start must be seed, shared or fixed")
    d = root / "runs" / run_id
    if d.exists():
        raise FileExistsError(f"{d} exists; a run is never reused")
    for s in SUBDIRS:
        (d / s).mkdir(parents=True)
    mem = d / "memory"
    if start == "seed":
        shutil.copytree(root / "cards/seed", mem / "vocab", dirs_exist_ok=True)
    elif start == "fixed":                                          # the shared vocab, read-only in the run
        shutil.copytree(root / "cards/vocab", mem / "vocab", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    else:
        shutil.copytree(root / "cards/vocab", mem / "vocab", dirs_exist_ok=True)
        if (root / "cards/sim/prototypes").is_dir():
            shutil.copytree(root / "cards/sim/prototypes", mem / "sim/prototypes",
                            ignore=shutil.ignore_patterns("__pycache__"))
    brief = root / "scripts/mcp_run/brief"                          # the task and the formats, no crop's answers
    if brief.is_dir():
        shutil.copytree(brief, d / "docs")
    if kb_dir is None:
        from agml_agent import kb
        kb_dir = kb.kb_dir()
    run = {"id": run_id, "created": dt.datetime.now().isoformat(timespec="seconds"), "start": start,
           "crops": crops, "agent": agent, "notes": notes, "kb_writes": kb_writes,
           "git": _git() if root == ROOT else None, "kb": kb_state(Path(kb_dir)), "helios_src": helios_src_state(),
           "memory_at_start": _files(mem)}
    if start == "fixed":
        from agml_agent import cards
        run["vocab"] = {"fixed": True, "from": "cards/vocab", "hash": cards.vocab_hash(mem / "vocab")}
    (d / "run.yaml").write_text(yaml.safe_dump(run, sort_keys=False, allow_unicode=True, width=120))
    return d


# --------------------------------------------------------------------------------- the run the MCP server is in

def active() -> Path | None:
    """The run named by $AGML_RUN_DIR (must be a runs/<id>/ folder with a run.yaml), or None."""
    p = os.environ.get("AGML_RUN_DIR")
    if not p:
        return None
    d = (Path(p) if Path(p).is_absolute() else ROOT / p).resolve()
    if not (d / "run.yaml").exists():
        raise RuntimeError(f"AGML_RUN_DIR={p} is not a run folder (no run.yaml); create it with agml-agent-run new")
    return d


def info(run: Path | None = None) -> dict | None:
    run = run or active()
    return yaml.safe_load((run / "run.yaml").read_text()) if run else None


def _inside(p: Path, base: Path) -> bool:
    p = p.resolve()
    return p == base or base in p.parents


def resolve(path: str, run: Path) -> Path:
    """A path as the agent gives it inside a run: relative to the run folder, or repo-relative under it."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    rp = (ROOT / p).resolve()
    return rp if _inside(rp, run) else (run / p).resolve()


def check_paths(args: dict, run: Path | None = None) -> str | None:
    """Inside a run, every path argument must lie in the run folder. Returns an error or None."""
    run = run or active()
    if run is None:
        return None
    for k in PATH_ARGS:
        v = args.get(k)
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x and not _inside(resolve(x, run), run):
                where = run.relative_to(ROOT) if _inside(run, ROOT) else run
                return f"{k}={x!r} is outside this run ({where}); inside a run only its own folder is readable " \
                       "and writable"
    return None


def repo_path(path: str, run: Path | None = None) -> str:
    """The repo-relative form of a path an agent gave (so tools that run from the repo root find it)."""
    run = run or active()
    if run is None:
        return path
    p = resolve(path, run)
    return p.relative_to(ROOT).as_posix() if _inside(p, ROOT) else str(p)


# ------------------------------------------------------------------------------------------------------- traces

def trace_file(run: Path | None = None) -> Path:
    run = run or active()
    if run:
        return run / "traces" / "mcp.jsonl"
    return ROOT / "sim/out/traces" / f"mcp-{dt.date.today().isoformat()}.jsonl"   # outside a run: kept, not in git


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        pass
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "path") and getattr(x, "path", None):             # an MCP Image: record where it came from
        return {"image": str(x.path)}
    return repr(x)


def trace(tool: str, args: dict, result, error: str | None, ms: float, run: Path | None = None) -> None:
    """Append one tool call to the run's traces/mcp.jsonl (full arguments and result)."""
    f = trace_file(run)
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": dt.datetime.now().isoformat(timespec="milliseconds"), "pid": os.getpid(), "tool": tool,
           "args": _jsonable(args), "ms": round(ms, 1), "error": error, "result": _jsonable(result)}
    with open(f, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------ each agent's own log

LOGS = "logs"
ROLES = ("reader", "builder", "reviewer")


def role() -> str | None:
    """The agent this server serves ($AGML_ROLE: reader, builder or reviewer), set per session by the launcher."""
    r = os.environ.get("AGML_ROLE", "").strip().lower()
    return r if r in ROLES else None


def own_log(run: Path, who: str | None = None) -> Path | None:
    who = who or role()
    return run / LOGS / f"{who}.md" if who else None


def _private(p: Path, run: Path) -> str | None:
    """Each agent's memory is its own: under logs/ an agent reaches only its own log, and the harness's traces (every
    agent's tool calls and reviews) are not read through the file tools. Without a role (a person, or a client
    that sets none) nothing is hidden."""
    who = role()
    if who is None:
        return None
    rel = p.relative_to(run).parts
    if rel and rel[0] == LOGS and p != own_log(run, who):
        return f"{'/'.join(rel)} is another agent's log; yours is {LOGS}/{who}.md (log_read, log_add)"
    if rel and rel[0] == "traces":
        return "traces/ is the harness's record of every agent; what you need from it comes in your instructions"
    return None


def log_add(text: str, run: Path | None = None) -> dict:
    """Append a dated entry to this agent's own log (logs/<role>.md)."""
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    p = own_log(run)
    if p is None:
        return {"ok": False, "error": "no agent role for this session (AGML_ROLE), so no log of its own"}
    if not text.strip():
        return {"ok": False, "error": "empty entry"}
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(f"## {dt.datetime.now().isoformat(timespec='minutes')}\n{text.strip()}\n\n")
    return {"ok": True, "path": p.relative_to(run).as_posix(), "bytes": p.stat().st_size}


def log_read(chars: int = 20000, run: Path | None = None) -> dict:
    """The end of this agent's own log (the most recent `chars` characters)."""
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    p = own_log(run)
    if p is None:
        return {"ok": False, "error": "no agent role for this session (AGML_ROLE), so no log of its own"}
    if not p.exists():
        return {"ok": True, "path": p.relative_to(run).as_posix(), "text": "", "total_chars": 0}
    t = p.read_text()
    return {"ok": True, "path": p.relative_to(run).as_posix(), "total_chars": len(t), "text": t[-max(0, chars):]}


HANDOFF = "handoff"
QUESTIONS = "handoff/card_questions.jsonl"


def _questions(run: Path) -> list[dict]:
    p = run / QUESTIONS
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def card_questions(run: Path | None = None, open_only: bool = False) -> list[dict]:
    """The builder's questions about the card, each with the reader's answer once given."""
    run = run or active()
    if run is None:
        return []
    qs: dict = {}
    for e in _questions(run):
        if e.get("kind") == "question":
            qs[e["id"]] = {**e, "answer": None}
        elif e.get("kind") == "answer" and e.get("id") in qs:
            qs[e["id"]]["answer"] = {k: e[k] for k in ("text", "changed", "verdict", "ts") if k in e}
    out = list(qs.values())
    return [q for q in out if q["answer"] is None] if open_only else out


def _append_question(run: Path, entry: dict) -> None:
    p = run / QUESTIONS
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def card_question(about: str, problem: str, run: Path | None = None) -> dict:
    """The builder asks the reader about the card: a row it believes no real plant fits, or two rows that cannot
    both hold. The reader answers between sessions (and may change the card, with sources)."""
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    if role() == "reader":
        return {"ok": False, "error": "the reader answers questions (card_answer); the builder asks them"}
    if not about.strip() or len(problem.split()) < 5:
        return {"ok": False, "error": "say which row (trait and plant type) and, in a sentence or more, why no real "
                                      "plant fits it: what you measured or saw, and what it conflicts with"}
    n = 1 + max((q["id"] for q in card_questions(run)), default=0)
    _append_question(run, {"kind": "question", "id": n, "about": about.strip(), "problem": problem.strip(),
                           "from": role() or "person", "ts": dt.datetime.now().isoformat(timespec="minutes")})
    return {"ok": True, "id": n, "note": "the reader answers before your next session; keep working on the rest"}


def review_questions(run: Path, review: dict) -> list[int]:
    """The loop's questions to the reader from a review's card disagreements (reviewer.card_disagreements): plants
    inside a card range that the reviewer still faults for that trait. Written by the launcher, not by an agent, as
    from "reviewer". A disagreement already asked about (same trait, plant type and direction) is asked again only
    when its row's range has changed since, so a row the reader kept with a reason is not asked about every round.
    Returns the new question ids."""
    from agml_agent import reviewer
    asked = {(q.get("key") or {}).get("id"): (q.get("key") or {}).get("range")
             for q in card_questions(run) if q.get("from") == "reviewer"}
    new = []
    for x in review.get("card_disagreements") or []:
        kid = f"{x['plant_type']}|{x['trait']}|{x['direction']}" + (f"|{x['stage']}" if x.get("stage") is not None else "")
        if kid in asked and asked[kid] == x["range"]:
            continue
        n = 1 + max((q["id"] for q in card_questions(run)), default=0)
        about = f"{x['trait']}" + (f" ({x['plant_type']})" if x.get("plant_type") else "") \
            + (f" at BBCH {x['stage']}" if x.get("stage") is not None else "")
        _append_question(run, {"kind": "question", "id": n, "about": about, "problem": reviewer.disagreement_text(x),
                               "from": "reviewer", "key": {"id": kid, "range": x["range"]},
                               "ts": dt.datetime.now().isoformat(timespec="minutes")})
        asked[kid] = x["range"]
        new.append(n)
    return new


STICKY_ROUNDS = 2      # round reviews a fault stays open in before the reader is asked whether the card causes it
FAULT_QUESTIONS_MAX = 5   # per round review, the faults open longest first (run 6's log would have asked 21 at once)
FAULT_VERDICTS = {
    "card": "the card caused it, and the card is changed",
    "build": "the card does not cause it: a fault of the build, for the builder to fix",
    "crop": "real plants of this crop look like this (sources): not a fault of the plant",
}


def fault_questions(run: Path, crop: str) -> list[int]:
    """The loop's questions to the reader about the reviewer's faults that stay open: a fault named (or found still
    there) in STICKY_ROUNDS or more round reviews. card_disagreements only catches faults on a measured trait
    (too much, too little); most faults name none ("bare stalks", "a flat star from above") and stayed open for
    five rounds of run 6 while the card may have been their cause (25 Dec). The reviewer does not see the card;
    the reader reads it and the sources and answers with a verdict (FAULT_VERDICTS), which the reviewer and the
    builder then see next to the fault. Each fault is asked about once. Written by the launcher, as from
    "reviewer". Returns the new question ids."""
    from agml_agent import reviewer
    entries = reviewer.read_log(run / reviewer.LOG)
    names = {e.get("crop") for e in entries if str(e.get("crop", "")).lower().startswith(crop.lower())}
    asked = {(q.get("key") or {}).get("id") for q in card_questions(run) if q.get("from") == "reviewer"}
    sticky = []
    for name in sorted(n for n in names if n):
        mine = [e for e in entries if e.get("crop") == name]
        for f in reviewer.open_faults(entries, name):
            kid = f"fault|{name}|{f['id']}"
            rounds = sum(1 for e in mine if e.get("kind") == "round" and (
                f["id"] in (e.get("still_there") or []) or any(x["id"] == f["id"] for x in e.get("faults") or [])))
            if kid not in asked and rounds >= STICKY_ROUNDS:
                sticky.append((-rounds, f["id"], kid, f))
    new = []
    for neg, _, kid, f in sorted(sticky)[:FAULT_QUESTIONS_MAX]:
        rounds = -neg
        n = 1 + max((q["id"] for q in card_questions(run)), default=0)
        filed = reviewer._filed(f)
        where = f"{filed['organ']} / {filed['aspect']}" if filed else f["part"]
        problem = (f"The reviewer agent has named this fault in {rounds} round reviews without finding it fixed "
                   f"(checklist item {f['id']}, {f.get('plant_type') or 'any'} plants): {where}: {f['part']}: "
                   f"\"{str(f['problem'])[:600]}\" The reviewer does not see the card. Does the card make plants "
                   f"look like this: a row's range (which end), a relation, an architecture or shape sentence, or a "
                   f"gap the builder had to fill with a choice of its own? Answer with a verdict: card (the card "
                   f"caused it; change the card, with sources), build (the card does not cause it; the builder "
                   f"must fix it), or crop (real plants of this crop do look like this; give the source).")
        _append_question(run, {"kind": "question", "id": n, "about": f"reviewer checklist item {f['id']}: {where}",
                               "problem": problem, "from": "reviewer", "key": {"id": kid, "fault": f["id"]},
                               "ts": dt.datetime.now().isoformat(timespec="minutes")})
        asked.add(kid)
        new.append(n)
    return new


def link_of(link_dir: Path) -> dict:
    """The LINK literal of a build file (memory/sim/<crop>/foundation.py), read without running it; {} if none."""
    import ast
    f = Path(link_dir) / "foundation.py"
    try:
        for node in ast.parse(f.read_text()).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LINK" for t in node.targets):
                v = ast.literal_eval(node.value)
                return v if isinstance(v, dict) else {}
    except (OSError, SyntaxError, ValueError):
        pass
    return {}


def gap_questions(run: Path, slug: str) -> list[int]:
    """The loop's questions to the reader about the card's build gaps the builder filled with a choice of its own
    (25 Dec: run 6's card had no peduncle length; the builder's "26% of plant height" gave every stalk a long bare
    top, and nobody asked whether a source had a value or a relation). One question per gap the builder records in
    LINK `gaps` (asked again when its choice changes; at most FAULT_QUESTIONS_MAX a round). With no source, the
    builder's choice stands and the reviewer judges the look (Earl, 25 Dec). Returns the new question ids."""
    link = link_of(run / "memory" / "sim" / slug)
    card_path = link.get("card")
    try:
        card = yaml.safe_load((ROOT / card_path).read_text()) if card_path else None
    except OSError:
        card = None
    gaps = (card or {}).get("build_gaps") or {}
    chosen = link.get("gaps") or {}
    asked = {(q.get("key") or {}).get("id") for q in card_questions(run) if q.get("from") == "builder_gap"}
    new = []
    for trait, choice in chosen.items():
        if trait not in gaps or len(new) >= FAULT_QUESTIONS_MAX:
            continue
        why, choice = gaps[trait], str(choice or "").strip()
        kid = f"gap|{slug}|{trait}|{hashlib.sha256(choice.encode()).hexdigest()[:8]}"
        if kid in asked:
            continue
        n = 1 + max((q["id"] for q in card_questions(run)), default=0)
        uses = f"The builder uses instead: {choice[:500]}."
        problem = (f"The card has no value for {trait} (build_gaps: {str(why)[:400]}). {uses} Is there a sourced "
                   f"value, range or relation (to another trait on the card) for it in the knowledge base or the "
                   f"papers? If yes, add it to the card (changed=true). If there truly is none, say so "
                   f"(changed=false): the builder's choice stands and the reviewer judges how the plants look.")
        _append_question(run, {"kind": "question", "id": n, "about": f"card gap: {trait}", "problem": problem,
                               "from": "builder_gap", "key": {"id": kid, "gap": trait},
                               "ts": dt.datetime.now().isoformat(timespec="minutes")})
        asked.add(kid)
        new.append(n)
    return new


def fault_verdicts(run: Path) -> dict[int, dict]:
    """{reviewer fault id: {"verdict", "text"}} from the reader's answers to fault questions."""
    return {q["key"]["fault"]: {"verdict": q["answer"].get("verdict"), "text": q["answer"].get("text", "")}
            for q in card_questions(run) if (q.get("key") or {}).get("fault") is not None and q.get("answer")}


def card_answer(qid: int, text: str, changed: bool, run: Path | None = None, verdict: str | None = None) -> dict:
    """The reader's answer to a builder question: what it found and whether it changed the card."""
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    if role() not in (None, "reader"):
        return {"ok": False, "error": "only the reader answers card questions"}
    if not any(q["id"] == qid for q in card_questions(run, open_only=True)):
        return {"ok": False, "error": f"no open question {qid}"}
    if len(text.split()) < 5:
        return {"ok": False, "error": "answer in a sentence or more: what the sources say, and what you changed or why not"}
    q = next(q for q in card_questions(run, open_only=True) if q["id"] == qid)
    if (q.get("key") or {}).get("fault") is not None:
        if verdict not in FAULT_VERDICTS:
            return {"ok": False, "error": "a question about a reviewer fault needs a verdict: "
                                          + "; ".join(f"{k} ({v})" for k, v in FAULT_VERDICTS.items())}
        if (verdict == "card") != bool(changed):
            return {"ok": False, "error": "verdict card means the card is changed (changed=true); build and crop leave it"}
    entry = {"kind": "answer", "id": qid, "text": text.strip(), "changed": bool(changed),
             "ts": dt.datetime.now().isoformat(timespec="minutes")}
    if verdict:
        entry["verdict"] = verdict
    _append_question(run, entry)
    return {"ok": True, "id": qid}


def questions_text(run: Path, open_only: bool) -> str:
    """For the launcher's prompts: the questions (open ones for the reader; answered ones for the builder)."""
    out = []
    for q in card_questions(run, open_only):
        who = (" from the review: the reviewer's faults and the card disagree" if q.get("from") == "reviewer" else
               " a card gap the builder filled with its own choice" if q.get("from") == "builder_gap" else "")
        line = f"  question {q['id']} ({q['about']}){who}: {q['problem']}"
        if q.get("answer"):
            v = q["answer"].get("verdict")
            state = FAULT_VERDICTS[v] if v in FAULT_VERDICTS else ('card changed' if q['answer'].get('changed') else 'card unchanged')
            line += f"\n    reader's answer ({state}): {q['answer']['text']}"
        out.append(line)
    return "\n".join(out)


# --------------------------------------------------------------------------------- the agent's file tools (in a run)

def _writable(p: Path, run: Path) -> str | None:
    rel = p.relative_to(run).parts
    if err := _private(p, run):
        return err
    if rel and rel[0] == LOGS:
        return "logs/ is written with log_add (dated entries, appended), not replaced"
    if rel and rel[0] == "cards" and os.environ.get("AGML_SESSION") == "types":
        return ("this is the types session: choose the plant types (memory/cards/<genus_species>/plant_types.yaml, "
                "plant_types_check); the card is written in the next session")
    if rel and rel[0] == HANDOFF:
        return "handoff/ is written with card_question and card_answer, not by file tools"
    if rel and rel[0] in PROTECTED:
        return f"{rel[0]} is written by the harness, not by the agent"
    if len(rel) >= 4 and rel[:2] == ("memory", "sim") and rel[3] == "rounds":
        return ("rounds/ is the launcher's record of each reviewed round's build file (rounds.yaml); read it, "
                "and change foundation.py instead")
    if rel[:2] == ("memory", "vocab") and ((info(run) or {}).get("vocab") or {}).get("fixed"):
        return ("memory/vocab is the shared vocabulary, fixed in this run: use its ids as they are; a term the card "
                "needs that it lacks goes in the card's own new_terms section (same entry format, sourced)")
    if rel and rel[0] == LIBRARY_ONLY_BY_TOOLS:
        return ("library/ is written only by the library tools (library_build, library_rebuild, library_refresh): "
                "a library is a record of a build, so to change one, change the code and build a new version "
                "or refresh it")
    return None


def file_list(path: str = "", run: Path | None = None) -> dict:
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    d = resolve(path or ".", run)
    if not _inside(d, run) or not d.is_dir():
        return {"ok": False, "error": f"{path!r} is not a folder in this run"}
    return {"ok": True, "files": sorted(p.relative_to(run).as_posix() + ("/" if p.is_dir() else "")
                                        for p in d.rglob("*") if "__pycache__" not in p.parts
                                        and not (p.is_file() and _private(p, run)))[:500]}


def file_read(path: str, start: int = 1, lines: int = 400, run: Path | None = None) -> dict:
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    p = resolve(path, run)
    if not _inside(p, run) or not p.is_file():
        return {"ok": False, "error": f"{path!r} is not a file in this run"}
    if err := _private(p, run):
        return {"ok": False, "error": err}
    text = p.read_text(errors="replace").splitlines()
    s = max(1, start)
    return {"ok": True, "path": p.relative_to(run).as_posix(), "start": s, "total_lines": len(text),
            "text": "\n".join(text[s - 1:s - 1 + lines])}


def file_write(path: str, content: str, run: Path | None = None) -> dict:
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    p = resolve(path, run)
    if not _inside(p, run):
        return {"ok": False, "error": f"{path!r} is outside this run"}
    if err := _writable(p, run):
        return {"ok": False, "error": err}
    p.parent.mkdir(parents=True, exist_ok=True)
    existed = p.exists()
    p.write_text(content)
    return {"ok": True, "path": p.relative_to(run).as_posix(), "replaced": existed, "bytes": len(content.encode())}


def file_edit(path: str, old: str, new: str, run: Path | None = None) -> dict:
    """Replace one exact occurrence of `old` with `new` (refused if it occurs 0 or several times)."""
    run = run or active()
    if run is None:
        return {"ok": False, "error": "no run (set AGML_RUN_DIR)"}
    p = resolve(path, run)
    if not _inside(p, run) or not p.is_file():
        return {"ok": False, "error": f"{path!r} is not a file in this run"}
    if err := _writable(p, run):
        return {"ok": False, "error": err}
    s = p.read_text()
    n = s.count(old)
    if n != 1:
        return {"ok": False, "error": f"`old` occurs {n} times; it must occur exactly once"}
    p.write_text(s.replace(old, new, 1))
    return {"ok": True, "path": p.relative_to(run).as_posix()}


# ------------------------------------------------------------------------------------------------------ compare

def _rows(card: dict) -> dict:
    """(trait, group) → the card row."""
    return {(t["trait"], t.get("group")): t for t in card.get("traits") or []}


LENGTH = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def _factor(frm: str | None, to: str | None) -> float | None:
    """Multiply a value in `frm` by this to get `to` (1 for the same unit; None if not convertible)."""
    if frm == to:
        return 1.0
    if frm in LENGTH and to in LENGTH:
        return LENGTH[frm] / LENGTH[to]
    return None


def _in(row: dict, unit: str | None) -> dict | None:
    f = _factor(row.get("unit"), unit)
    if f is None:
        return None
    return {k: (row[k] * f if isinstance(row.get(k), (int, float)) else row.get(k)) for k in ("min", "max", "typical")}


def _is_paper(ref: str) -> bool:
    ref = ref.lower()
    return ref.startswith("doi:") or "doi.org/" in ref or "europepmc.org" in ref or "/pmc/articles/" in ref


def _overlap(a: dict, b: dict) -> float | None:
    """Intersection over union of two [min, max] ranges (1 = the same range, 0 = disjoint)."""
    try:
        lo, hi = max(a["min"], b["min"]), min(a["max"], b["max"])
        u = max(a["max"], b["max"]) - min(a["min"], b["min"])
    except (KeyError, TypeError):
        return None
    if u <= 0:
        return 1.0 if lo <= hi else 0.0
    return round(max(0.0, hi - lo) / u, 3)


def _src_stats(row: dict) -> dict:
    refs = [s.get("ref", "") for s in row.get("sources") or []]
    return {"sources": len(refs), "papers": len({r.lower().split("doi.org/")[-1].removeprefix("doi:") for r in refs
                                                 if _is_paper(r)})}


def compare_cards(run_card: dict, ref_card: dict) -> dict:
    rr, ref = _rows(run_card), _rows(ref_card)
    rows = []
    for k in sorted(set(rr) | set(ref), key=lambda k: (k[0], k[1] or "")):
        a, b = rr.get(k), ref.get(k)
        row = {"trait": k[0], "group": k[1], "in_run": a is not None, "in_reference": b is not None}
        if a:
            row["run"] = {"min": a.get("min"), "max": a.get("max"), "unit": a.get("unit"), **_src_stats(a)}
        if b:
            row["reference"] = {"min": b.get("min"), "max": b.get("max"), "unit": b.get("unit"), **_src_stats(b)}
        if a and b:
            row["same_unit"] = a.get("unit") == b.get("unit")
            conv = _in(a, b.get("unit"))                     # the run's range in the reference's unit
            row["overlap"] = _overlap(conv, b) if conv else None
            if conv and not row["same_unit"]:
                row["run_in_reference_unit"] = {k: round(v, 6) if isinstance(v, float) else v for k, v in conv.items()}
        rows.append(row)
    both = [r for r in rows if r["in_run"] and r["in_reference"]]
    ov = [r["overlap"] for r in both if r.get("overlap") is not None]
    rel = lambda c: len(c.get("relations") or [])
    return {"traits": rows,
            "summary": {"reference_rows": len(ref), "run_rows": len(rr), "matched": len(both),
                        "missing": sum(not r["in_run"] for r in rows), "extra": sum(not r["in_reference"] for r in rows),
                        "median_overlap": sorted(ov)[len(ov) // 2] if ov else None,
                        "relations": {"run": rel(run_card), "reference": rel(ref_card)}}}


def library_span(lib: Path, card: dict, built_from: dict | None = None) -> dict:
    """Per trait: the share of the card's [min, max] that the library's measured plants span (as in report.py).
    Measured values are in the units of the card the library was built from (`built_from`, default `card`)."""
    plants = [json.loads(x) for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()]
    units = {t: r.get("unit") for (t, g), r in _rows(built_from or card).items() if g is None}
    out = {}
    for (t, g), row in _rows(card).items():
        if g is not None or row.get("min") is None or row.get("max") is None:
            continue
        f = _factor(units.get(t, row.get("unit")), row.get("unit"))
        if f is None:
            out[t] = None
            continue
        vals = [p["measured"][t] * f for p in plants if isinstance(p.get("measured", {}).get(t), (int, float))]
        if not vals:
            out[t] = None
            continue
        lo, hi = max(min(vals), row["min"]), min(max(vals), row["max"])
        width = row["max"] - row["min"]
        out[t] = round(max(0.0, hi - lo) / width, 3) if width > 0 else float(lo <= hi)
    return out


def compare(run: Path, root: Path = ROOT) -> dict:
    """The run's cards and libraries against the shared reference (cards/crops, library/), written to compare/."""
    run = run.resolve()
    out = {"run": run.name, "reference": _git() if root == ROOT else None, "crops": {}}
    for f in sorted((run / "cards/crops").rglob("*.yaml")):
        rel = f.relative_to(run / "cards")
        rc = yaml.safe_load(f.read_text())
        if not isinstance(rc, dict):                                    # a placeholder or broken file, not a card
            continue
        ref_f = root / "cards" / rel
        if not ref_f.exists():                                          # a renamed card: match on the species
            binomial = lambda c: " ".join(((c.get("identity") or {}).get("accepted_name") or "").lower().split()[:2])
            name = binomial(rc)                                         # genus + species, without the author
            for g in sorted((root / "cards/crops").rglob("*.yaml")):
                r = yaml.safe_load(g.read_text()) or {}
                if name and isinstance(r, dict) and binomial(r) == name:
                    ref_f, rel = g, g.relative_to(root / "cards")
                    break
        entry = {"card": f.relative_to(run / "cards").as_posix(), "reference_card": ref_f.exists()}
        ref = yaml.safe_load(ref_f.read_text()) if ref_f.exists() else None
        if ref:
            entry["cards"] = compare_cards(rc, ref)
        fam_sp = rel.with_suffix("").parts[1:]                          # (family, genus_species)
        libs = {}
        for side, base in (("run", run / "library"), ("reference", root / "library")):
            for m in sorted((base.joinpath(*fam_sp)).glob("*/plants.jsonl")):
                libs.setdefault(m.parent.name, {})[side] = library_span(m.parent, ref or rc,
                                                                         rc if side == "run" else None)
        entry["libraries_vs_reference_card"] = libs
        out["crops"][rel.with_suffix("").name] = entry
    nd = {}                     # what each library's plants do not show, with the builder's reasons (its manifest)
    for mf in sorted((run / "library").rglob("manifest.yaml")):
        man = yaml.safe_load(mf.read_text()) or {}
        if isinstance(man, dict) and man.get("not_drawn"):
            nd[mf.parent.relative_to(run).as_posix()] = man["not_drawn"]
    if nd:
        out["not_drawn"] = nd
    memv = run / "memory/vocab"
    start = yaml.safe_load((run / "run.yaml").read_text()).get("memory_at_start", {})
    out["memory"] = {"files_changed": sorted(k for k, v in _files(run / "memory").items() if start.get(k) != v)}
    for kind in ("organs", "traits", "forms"):
        f = memv / f"{kind}.yaml"
        if f.exists():
            got = set((yaml.safe_load(f.read_text()) or {}).get(kind) or {})
            shared = set((yaml.safe_load((root / "cards/vocab" / f"{kind}.yaml").read_text()) or {}).get(kind) or {})
            out["memory"][kind] = {"run": len(got), "shared": len(shared), "only_run": sorted(got - shared),
                                   "only_shared": sorted(shared - got)}
    tf = run / "traces/mcp.jsonl"
    if tf.exists():
        calls = [json.loads(x) for x in tf.read_text().splitlines() if x.strip()]
        by = {}
        for c in calls:
            by[c["tool"]] = by.get(c["tool"], 0) + 1
        out["traces"] = {"calls": len(calls), "errors": sum(bool(c.get("error")) for c in calls), "by_tool": by}
    (run / "compare").mkdir(exist_ok=True)
    (run / "compare/summary.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=120))
    (run / "compare/compare.md").write_text(markdown(out))
    return out


def markdown(c: dict) -> str:
    L = [f"# Run {c['run']} against the shared reference", ""]
    for name, e in c["crops"].items():
        L += [f"## {name}", ""]
        if "cards" not in e:
            L += ["No reference card for this crop.", ""]
        else:
            s = e["cards"]["summary"]
            L += [f"Rows: {s['run_rows']} in the run, {s['reference_rows']} in the reference, {s['matched']} matched, "
                  f"{s['missing']} missing, {s['extra']} extra; median range overlap {s['median_overlap']}; "
                  f"relations {s['relations']['run']} vs {s['relations']['reference']}.", "",
                  "| trait | group | run | reference | overlap | sources (papers) run / ref |", "|---|---|---|---|---|---|"]
            for r in e["cards"]["traits"]:
                f = lambda x: f"{x['min']}–{x['max']} {x['unit'] or ''}".strip() if x else "—"
                sp = lambda x: f"{x['sources']} ({x['papers']})" if x else "—"
                L.append(f"| {r['trait']} | {r['group'] or ''} | {f(r.get('run'))} | {f(r.get('reference'))} | "
                         f"{'' if r.get('overlap') is None else r['overlap']} | {sp(r.get('run'))} / {sp(r.get('reference'))} |")
            L.append("")
        for v, sides in e["libraries_vs_reference_card"].items():
            L.append(f"Library {v}, share of each reference-card range spanned: " + "; ".join(
                f"{side}: " + ", ".join(f"{t} {x}" for t, x in (span or {}).items()) for side, span in sides.items()))
        L.append("")
    m = c["memory"]
    L += ["## Memory", "", f"Files changed during the run: {len(m['files_changed'])}."]
    for kind in ("organs", "traits", "forms"):
        if kind in m:
            L.append(f"- {kind}: {m[kind]['run']} in the run, {m[kind]['shared']} shared; only in the run: "
                     f"{', '.join(m[kind]['only_run']) or 'none'}; only shared: {', '.join(m[kind]['only_shared']) or 'none'}")
    for lib, nd in (c.get("not_drawn") or {}).items():
        L += ["", f"## Not drawn in {lib} (the builder's reasons)", ""]
        for o, v in (nd.get("organs_drawn_as_part_of_another") or {}).items():
            L.append(f"- {o}: drawn as part of {v['drawn_as']}. {v['why']}")
        for o, why in (nd.get("organs_absent") or {}).items():
            L.append(f"- {o}: not drawn. {why}")
        for f, why in (nd.get("forms_not_built") or {}).items():
            L.append(f"- form {f}: not built. {why}")
    if "traces" in c:
        t = c["traces"]
        L += ["", "## Traces", "", f"{t['calls']} tool calls, {t['errors']} errors: " +
              ", ".join(f"{k} {v}" for k, v in sorted(t["by_tool"].items(), key=lambda kv: -kv[1]))]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("run_id")
    n.add_argument("--start", choices=["seed", "shared", "fixed"], required=True)
    n.add_argument("--crops", nargs="+", required=True)
    n.add_argument("--agent", default="")
    n.add_argument("--notes", default="")
    n.add_argument("--kb-writes", action="store_true", help="let the run grow the knowledge base (papers_add)")
    c = sub.add_parser("compare")
    c.add_argument("run", type=Path)
    q = sub.add_parser("review-questions", help="ask the reader about a review's card disagreements")
    q.add_argument("run", type=Path)
    q.add_argument("review", type=Path, help="the review JSON (traces/review_*.json)")
    gq = sub.add_parser("gap-questions", help="ask the reader for sources for the card gaps the builder filled itself")
    gq.add_argument("run", type=Path)
    gq.add_argument("slug", help="the crop's folder under memory/sim/")
    fq = sub.add_parser("fault-questions", help="ask the reader whether the card causes the reviewer's faults that stay open")
    fq.add_argument("run", type=Path)
    fq.add_argument("crop", help="the crop's name or the start of it (as in the reviewer's log)")
    a = ap.parse_args(argv)
    if a.cmd == "gap-questions":
        ids = gap_questions(a.run, a.slug)
        print(f"card questions about gaps the builder filled: {', '.join(map(str, ids)) if ids else 'none'}")
        return 0
    if a.cmd == "fault-questions":
        ids = fault_questions(a.run, a.crop)
        print(f"card questions about faults that stay open: {', '.join(map(str, ids)) if ids else 'none'}")
        return 0
    if a.cmd == "review-questions":
        if not a.review.is_file():
            return 0
        ids = review_questions(a.run, json.loads(a.review.read_text()))
        print(f"card questions from the review: {', '.join(map(str, ids)) if ids else 'none'}")
        return 0
    if a.cmd == "new":
        d = new(a.run_id, a.start, a.crops, a.agent, a.notes, a.kb_writes)
        print(f"{d.relative_to(ROOT)}\n  start the MCP server in it: AGML_RUN_DIR={d.relative_to(ROOT)} agml-agent-mcp")
    else:
        r = compare(a.run if a.run.is_absolute() else ROOT / a.run)
        print(markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
