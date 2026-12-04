"""
bench_view.py — Streamlit viewer for harness runs' tool use and traces
(traces.jsonl, written by bench.py). Scores themselves are compared in
agbench's own viewer (`agbench eval view --runs <baseline> <harness run>`);
this one adds what agbench doesn't know about: which tools were called,
with what arguments and results, and how that relates to the score.

    agml-agent-view --runs runs/<harness run> --baseline <agbench baseline run dir> [--data-dir /path]

Runs without traces.jsonl given in --runs/--baseline are baselines: their
answers are shown next to each trace for the same item.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path


# Runs before results were labelled by source name labelled description pages by site.
OLD_LABELS = {"ipm.ucanr.edu": "ucipm_aps", "bugwood.org": "bugwood"}
# "[names: eppo, gbif]" (--clean-text 2) is one block labelled "names".
BLOCK = re.compile(r"^\[([a-z_.]+)(?::[^\]\n]*)?\] ?(.*?)(?=^\[[a-z_.]+(?::[^\]\n]*)?\] |^## |\Z)", re.M | re.S)
SECTION = re.compile(r"^## (.+?)\n(.*?)(?=^## |\Z)", re.M | re.S)


def _shingles(text: str, n: int = 4) -> set[tuple]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _source_names() -> set[str]:
    from agml_agent.retrieve import _load_sources

    return set(_load_sources()) | set(OLD_LABELS) | {"local_kb", "names"}


def _turns(trace: list, i: int) -> tuple[set, set, str]:
    """Shingles of the model's text before and after step i, and the later text itself (lower case)."""
    text = lambda ts: " ".join((t.get("reasoning") or "") + " " + (t.get("text") or "") + " " + json.dumps(
        [c.get("arguments") for c in t.get("tool_calls") or []]) for t in ts if t.get("role") == "assistant")
    later = text(trace[i + 1:])
    return _shingles(text(trace[:i])), _shingles(later), later.lower()


def _uses(body: str, earlier: set, later: set) -> bool:
    """The later text repeats at least two 4-word phrases from `body` that the model had not written before the result
    (its description and first answer are not evidence of use, and reference text is narrowed to match them)."""
    return len((_shingles(body) & later) - earlier) >= 2


TAG = re.compile(r"^\[([a-z_.]+(?::[^\]\n]*)?)\]")


def source_list(trace: list | None) -> list[dict]:
    """Every piece of reference text shown in one item's trace, in order: its source label as the model saw it
    ("local_kb: UC IPM", "names: GBIF"), page title, URL, and whether the model used it (as in source_use). For the
    reader: which sources an answer could rest on and which it did."""
    rows, known, seen = [], _source_names(), set()
    for i, s in enumerate(trace or []):
        if s.get("role") != "tool":
            continue
        earlier_sh, later_sh, later_low = _turns(trace, i)
        for m in BLOCK.finditer(str(s.get("result", ""))):
            if m.group(1) not in known:
                continue
            tag = TAG.match(m.group(0)).group(1)
            url = (re.search(r"\(source: ([^)]*)\)", m.group(2)) or [None, ""])[1]
            body = re.sub(r"\(source: [^)]*\)", "", m.group(2))
            title = body.split(":", 1)[0].strip() if ":" in body[:150] else ""
            used = _uses(body, earlier_sh, later_sh) or (len(title) > 12 and title.lower() in later_low)
            if (tag, url) in seen:
                continue
            seen.add((tag, url))
            rows.append({"source": tag, "title": title.split(" > ")[0][:100], "url": url, "used": used})
    return rows


def source_use(trace: list | None) -> tuple[list[str], list[str]]:
    """(sources shown, sources used) in one item's trace. Shown: the source's text was in a tool result. Used: the
    model's later reasoning or answer repeats two 4-word phrases from that text that it had not written before, or a
    page title from it."""
    shown, used, known = [], [], _source_names()
    for i, s in enumerate(trace or []):
        if s.get("role") != "tool":
            continue
        earlier_sh, later_sh, later_low = _turns(trace, i)
        for m in BLOCK.finditer(str(s.get("result", ""))):
            if m.group(1) not in known:  # a bracketed word inside page text, not a source label
                continue
            src, body = OLD_LABELS.get(m.group(1), m.group(1)), m.group(2)
            body = re.sub(r"\(source: [^)]*\)", "", body)
            title = body.split(":", 1)[0].strip().lower() if ":" in body[:150] else ""
            shown.append(src)
            if _uses(body, earlier_sh, later_sh) or (len(title) > 12 and title in later_low):
                used.append(src)
    return sorted(set(shown)), sorted(set(used))


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("_", " ")).split())


def kb_sections(trace: list | None, answer: str = "") -> list[dict]:
    """One row per knowledge-base section shown to the model: the candidate it was looked up for, the crop given, the
    page title and heading, and checks of relevance (title or heading names the candidate; the crop is named; the
    heading is about appearance; the candidate is the correct class) and use (as in source_use)."""
    from agml_agent.kb import kind_of

    rows, gt = [], _norm(answer)
    for i, s in enumerate(trace or []):
        if s.get("role") != "tool" or "[local_kb" not in str(s.get("result", "")):
            continue
        args = next((c.get("arguments") for c in reversed(trace[i - 1].get("tool_calls") or [])), {}) if i else {}
        crop = (args or {}).get("crop") or "" if isinstance(args, dict) else ""
        earlier_sh, later_sh, _ = _turns(trace, i)
        for sec in SECTION.finditer(str(s["result"])):
            cand = sec.group(1).strip()
            for m in BLOCK.finditer(sec.group(2)):
                if m.group(1) != "local_kb":
                    continue
                body = re.sub(r"\(source: ([^)]*)\)", "", m.group(2)).strip()
                url = (re.search(r"\(source: ([^)]*)\)", m.group(2)) or [None, ""])[1]
                head, _, text = body.partition(": ")
                title, _, heading = head.partition(" > ")
                c, low = _norm(cand), _norm(head)
                page = _norm(re.sub(r"\|.*$", "", title))  # title without "| NC State Extension Publications"
                rows.append({"candidate": cand, "crop": crop, "site": re.sub(r"^https?://(www\.)?([^/]+).*$", r"\2", url),
                             "title": title, "heading": heading, "text": text, "url": url,
                             "names candidate": bool(c) and c in low,
                             "page is the candidate": bool(c) and (page == c or page.startswith(c + " ") and len(page) <= len(c) + 25
                                                                   and not re.search(r"\b(moth|beetle|weevil|borer|mite|aphid)\b", page[len(c):])),
                             "names crop": bool(crop) and _norm(crop) in _norm(body),
                             "appearance section": kind_of(heading) == "symptom",
                             "correct class": bool(c and gt) and (c == gt or (len(gt) > 3 and gt in c) or (len(c) > 3 and c in gt)),
                             "used": _uses(body, earlier_sh, later_sh)})
    return rows


# Loading a full run's traces (32k items, ~320 MB) and checking source use on all of them took minutes at every start.
# Instead: a small index per traces.jsonl (each item's summary and where its last trace sits in the file), saved to
# disk; traces are read by offset only for the items on screen; source use and knowledge-base rows are computed for a
# whole run only when a page needs them, and also saved. Cache files are keyed by the file's path, size and mtime, so
# a changed or resumed run is re-indexed. The run folders are never written to.
CACHE_DIR = Path(os.environ.get("AGML_VIEW_CACHE", Path.home() / ".cache" / "agml-agent-view"))
CACHE_VERSION = 1
PAGE = 10  # Traces page: items shown at first and per "Load more"
TOOL_NAMES = {"retrieve", "run_python"}  # the tools a benchmark run can offer
INVALID_CALL = "invalid tool name"


def _cached(path: Path, kind: str, build):
    s = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{s.st_size}|{s.st_mtime_ns}|{kind}|{CACHE_VERSION}".encode()).hexdigest()[:20]
    f = CACHE_DIR / f"{kind}-{key}.pkl"
    if f.exists():
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass
    out = build()
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(out, fh)
        os.replace(tmp, f)
    except OSError:
        pass  # no cache: still works, just slower next time
    return out


def trace_index(path: Path) -> dict[str, dict]:
    """item_id -> {n_tool_calls, tools_used, tool_s, n_tool_results, offset, length} for the item's last trace in
    traces.jsonl (a resumed run may have retried an item)."""
    def build():
        idx, off = {}, 0
        with open(path, "rb") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    idx[t["item_id"]] = {"n_tool_calls": t.get("n_tool_calls", 0), "tools_used": t.get("tools_used") or [],
                                         "tool_s": t.get("tool_s", 0.0), "offset": off, "length": len(line),
                                         "n_tool_results": sum(1 for s in t.get("trace") or [] if s.get("role") == "tool")}
                off += len(line)
        return idx
    return _cached(Path(path), "index", build)


def read_traces(path: Path, entries: list[dict]) -> list[list | None]:
    """The `trace` of each index entry, read by offset."""
    out = []
    with open(path, "rb") as f:
        for e in entries:
            f.seek(e["offset"])
            out.append(json.loads(f.read(e["length"])).get("trace"))
    return out


def _all_traces(path: Path):
    """(item_id, trace) for every item's last trace, in file order."""
    idx = trace_index(path)
    items = sorted(idx.items(), key=lambda kv: kv[1]["offset"])
    for (i, _), t in zip(items, read_traces(path, [e for _, e in items])):
        yield i, t


def trace_sources(path: Path) -> dict[str, tuple[list, list]]:
    """item_id -> source_use(trace) for a whole run (slow once, then cached)."""
    return _cached(Path(path), "sources", lambda: {i: source_use(t) for i, t in _all_traces(path)})


def trace_kb(path: Path, answers: dict[str, str]) -> list[dict]:
    """kb_sections rows (with item_id) for a whole run; `answers`: item_id -> ground truth (fixed per item)."""
    return _cached(Path(path), "kb", lambda: [dict(r, item_id=i) for i, t in _all_traces(path)
                                              for r in kb_sections(t, str(answers.get(i, "")))])


def kb_summary(k, calls: int) -> dict:
    """Knowledge-base relevance and use over one run's kb_sections rows `k` (a DataFrame); `calls`: tool results."""
    out = {"tool results": calls, "with knowledge-base text": int(k.item_id.nunique()) if len(k) else 0,
           "sections shown": len(k)}
    if len(k):
        for col in ("names candidate", "page is the candidate", "appearance section", "names crop", "correct class", "used"):
            out[f"{col} (%)"] = round(k[col].mean() * 100, 1)
        cc = k[k["correct class"]]
        out["used, correct class (%)"] = round(cc.used.mean() * 100, 1) if len(cc) else None
    return out


# Stages page: each item's path through the harness flow, one label per stage, drawn as a flow chart coloured by
# outcome. Rule labels are facts read from the trace (no model). A run folder may also hold `turn_labels.jsonl`
# (lines {"item_id", "stage", "label", "reason"}, stage one of LABEL_STAGES), written by a labelling model; those
# labels replace the rule label for that stage and their reason is shown with the trace.
LABEL_STAGES = ("first look", "decision", "result")
TURN_LABELS = "turn_labels.jsonl"
CODE_ERROR = re.compile(r"(^|\n)error: ")


def _final_text(trace: list) -> str:
    return next((s.get("text") for s in reversed(trace) if s.get("role") == "assistant" and (s.get("text") or "").strip()), "")


def item_stages(rec: dict) -> dict:
    """Rule labels for one traces.jsonl record: {"first look", "decision", "result", "changed"}.
    first look: whether the flow offered a check after the first answer, and whether that answer was healthy.
    decision: which tools the model called (or kept healthy / no call). result: what came back and whether the model
    reused it (retrieve: text shown and used, as in source_use; run_python: images, text, or an error).
    changed: the final answer differs from the first answer (None when there was no check)."""
    trace = rec.get("trace") or []
    first = rec.get("first_answer")
    calls = [c.get("name") for s in trace if s.get("role") == "assistant" for c in s.get("tool_calls") or []]
    real = [c for c in sorted(TOOL_NAMES) if c in calls]
    if first is None:
        look = "no check (look only)"
    else:
        look = "healthy first answer" if rec.get("healthy_first") else "first answer"
    if first is None and not calls:
        decision = "no check"
    elif not calls:
        decision = "kept healthy" if rec.get("healthy_first") else "no tool call"
    elif not real:
        decision = INVALID_CALL
    else:
        decision = " + ".join(real)
    parts = []
    results = [s for s in trace if s.get("role") == "tool"]
    if any(s.get("name") == "retrieve" for s in results):
        shown, used = source_use(trace)
        parts.append("text used" if used else "text shown, not used" if shown else "nothing found")
    code = [s for s in results if s.get("name") == "run_python"]
    if code:
        errs = sum(bool(CODE_ERROR.search(str(s.get("result", "")))) for s in code)
        parts.append("code error" if errs == len(code) else "code images" if any(s.get("images") for s in code)
                     else "code text only")
    if not parts:
        parts.append("tool error" if results else "no tool result")
    changed = None if first is None else _norm(first) != _norm(_final_text(trace) or first)
    return {"first look": look, "decision": decision, "result": " + ".join(parts), "changed": changed}


def outcome(score: float, base: float | None = None, changed: bool | None = None) -> str:
    """Outcome label. With a baseline score: against the baseline (fixed = baseline wrong, harness right). Without:
    within the run, whether the check changed the answer and whether the final answer is right."""
    right = score >= 0.5
    if base is not None and base == base:
        b = base >= 0.5
        return "stayed right" if b and right else "fixed" if right else "broken" if b else "stayed wrong"
    kind = "no check" if changed is None else "changed" if changed else "kept"
    return f"{kind} · {'right' if right else 'wrong'}"


OUTCOME_COLOURS = {"stayed right": "#3f8f5a", "fixed": "#2f6fb5", "broken": "#c2532f", "stayed wrong": "#9aa39d",
                   "kept · right": "#3f8f5a", "changed · right": "#2f6fb5", "changed · wrong": "#c2532f",
                   "kept · wrong": "#9aa39d", "no check · right": "#8fbf9c", "no check · wrong": "#c9cfcb"}


def read_turn_labels(run_dir: Path) -> dict[tuple[str, str], dict]:
    """(item_id, stage) -> {"label", "reason"} from the run's turn_labels.jsonl (empty if none; the last line wins)."""
    f = Path(run_dir) / TURN_LABELS
    out = {}
    if f.exists():
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if r.get("stage") in LABEL_STAGES and r.get("label"):
                    out[(str(r["item_id"]), r["stage"])] = {"label": r["label"], "reason": r.get("reason", "")}
    return out


def trace_stages(path: Path) -> dict[str, dict]:
    """item_id -> item_stages for a whole run (slow once, then cached)."""
    def build():
        idx = trace_index(path)
        out = {}
        with open(path, "rb") as f:
            for i, e in sorted(idx.items(), key=lambda kv: kv[1]["offset"]):
                f.seek(e["offset"])
                out[i] = item_stages(json.loads(f.read(e["length"])))
        return out
    return _cached(Path(path), "stages", build)


def sankey_links(rows: list[dict], stages: list[str], colour_by: str = "outcome") -> tuple[list[str], list[tuple]]:
    """Nodes ("stage: label") and links (source index, target index, count, colour key) between consecutive stages,
    one link per (source, target, colour key)."""
    nodes, links = [], {}
    pos = lambda n: nodes.index(n) if n in nodes else (nodes.append(n) or len(nodes) - 1)
    for st_ in stages:
        for r in rows:
            pos(f"{st_}: {r[st_]}")
    for a, b in zip(stages, stages[1:]):
        for r in rows:
            k = (pos(f"{a}: {r[a]}"), pos(f"{b}: {r[b]}"), r[colour_by])
            links[k] = links.get(k, 0) + 1
    return nodes, [(s, t, n, c) for (s, t, c), n in links.items()]


def main() -> None:
    p = argparse.ArgumentParser(description="View harness tool use and traces.")
    p.add_argument("--runs", nargs="+", required=True, help="Harness run dir(s) (or folders of runs).")
    p.add_argument("--baseline", nargs="*", default=[], help="agbench run dir(s) to compare against (e.g. the no-tools run).")
    p.add_argument("--data-dir", help="Folder with base-data/, if images live elsewhere than when the runs were made.")
    p.add_argument("--kb", help="Local knowledge base folder (kb/) for the KB contents page.")
    p.add_argument("--port", type=int, default=8503)
    a = p.parse_args()
    cmd = [sys.executable, "-m", "streamlit", "run", __file__, "--server.port", str(a.port), "--",
           "--runs", *[str(Path(r).resolve()) for r in a.runs + a.baseline]]
    if a.data_dir:
        cmd += ["--data-dir", str(Path(a.data_dir).resolve())]
    if a.kb:
        cmd += ["--kb", str(Path(a.kb).resolve())]
    subprocess.run(cmd)


def app() -> None:
    import pandas as pd
    import streamlit as st
    from PIL import Image

    from agbench.eval.metrics import cv_key
    from agbench.eval.report import load_runs
    from agbench.eval.runner import read_jsonl

    st.set_page_config(page_title="Harness traces", layout="wide")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--kb", default=None)
    args, _ = parser.parse_known_args()
    split = st.sidebar.radio("Split tables by", ["ag task", "cv task"], help="Agricultural task (disease, pest/damage, "
                             "species, quality/maturity, ...) or computer-vision task (format: open-ended, multiple choice, ...)")
    by = {"ag task": "ag_task", "cv task": "cv"}[split]

    @st.cache_data(ttl=600)
    def runs() -> list[dict]:
        return load_runs(args.runs)

    def _stamp(run_dir: str) -> tuple:
        return tuple(f.stat().st_mtime for f in (Path(run_dir) / "predictions.jsonl", Path(run_dir) / "traces.jsonl")
                     if f.exists())

    def frame(run_dir: str) -> pd.DataFrame:
        """Predictions joined with each item's trace summary from the trace index (no trace text: see trace_index).
        Cached until the run's files change."""
        return _frame(run_dir, _stamp(run_dir))

    @st.cache_data(show_spinner="Loading run (indexing traces the first time: about a minute for a full run)...",
                   max_entries=8)
    def _frame(run_dir: str, stamp: tuple) -> pd.DataFrame:  # stamp: part of the cache key
        p = pd.DataFrame(read_jsonl(Path(run_dir) / "predictions.jsonl"))
        if not len(p):
            return p
        p["cv"] = [cv_key(r) for r in p.to_dict("records")]
        p["score"] = [r["judge_correct"] if r.get("judge_correct") is not None and r["judge_correct"] == r["judge_correct"]
                      else float(r["correct"]) for r in p.to_dict("records")]
        tf = Path(run_dir) / "traces.jsonl"
        if tf.exists():
            idx = trace_index(tf)
            for col, default in (("n_tool_calls", 0), ("tools_used", []), ("tool_s", 0.0), ("n_tool_results", 0)):
                p[col] = [idx.get(i, {}).get(col, default) for i in p.item_id]
        return p

    def with_sources(run_dir: str) -> pd.DataFrame:
        """frame() plus sources_shown / sources_used for every item (computed for the whole run once, then cached)."""
        return _with_sources(run_dir, _stamp(run_dir))

    @st.cache_data(show_spinner="Checking source use on every trace (slow the first time per run, then cached)...",
                   max_entries=8)
    def _with_sources(run_dir: str, stamp: tuple) -> pd.DataFrame:
        p = frame(run_dir).copy()
        su = trace_sources(Path(run_dir) / "traces.jsonl")
        p["sources_shown"] = [su.get(i, ([], []))[0] for i in p.item_id]
        p["sources_used"] = [su.get(i, ([], []))[1] for i in p.item_id]
        return p

    def kb_frame(run_dir: str) -> pd.DataFrame:
        """kb_sections rows for the whole run, with the item's score and ag task."""
        return _kb_frame(run_dir, _stamp(run_dir))

    @st.cache_data(show_spinner="Checking knowledge-base sections on every trace (slow the first time per run)...",
                   max_entries=8)
    def _kb_frame(run_dir: str, stamp: tuple) -> pd.DataFrame:
        p = frame(run_dir).set_index("item_id")
        k = pd.DataFrame(trace_kb(Path(run_dir) / "traces.jsonl", p["gt"].astype(str).to_dict()))
        if len(k):
            k["score"] = k.item_id.map(p["score"])
            k["ag_task"] = k.item_id.map(p["ag_task"]) if "ag_task" in p else ""
        return k

    def has_traces(run_dir: str) -> bool:
        return "n_tool_calls" in frame(run_dir)

    def image_path(path: str) -> str | None:
        if Path(path).exists():
            return path
        if args.data_dir and "base-data/" in path:
            q = Path(args.data_dir) / path[path.index("base-data/"):]
            if q.exists():
                return str(q)
        return None

    harness = [r for r in runs() if (Path(r["dir"]) / "traces.jsonl").exists()]
    baselines = [r for r in runs() if r not in harness]

    def base_scores() -> pd.DataFrame:
        """item_id x baseline run -> score."""
        cols = {r["name"]: frame(r["dir"]).set_index("item_id")["score"] for r in baselines if len(frame(r["dir"]))}
        return pd.DataFrame(cols)

    def usage_row(name: str, p: pd.DataFrame) -> dict:
        n = p.n_tool_calls
        by_tool = pd.Series([t for ts in p.tools_used for t in ts]).value_counts()
        return {"run": name, "items": len(p), "items with tool calls (%)": round((n > 0).mean() * 100, 1),
                "calls / item": round(n.mean(), 2), "max calls": int(n.max()),
                "score with tools (%)": round(p.score[n > 0].mean() * 100, 1) if (n > 0).any() else None,
                "score without tools (%)": round(p.score[n == 0].mean() * 100, 1) if (n == 0).any() else None,
                "tool s / item": round(p.tool_s.mean(), 2),
                "calls by tool": ", ".join(f"{k} ({v})" for k, v in by_tool.items())}

    def page_usage():
        st.title("Tool use")
        if not harness:
            st.info(f"No harness runs (with traces.jsonl) under {args.runs}.")
            return
        st.caption("Pooled over items (micro). Score: judge verdict where judged, box score for detection/segmentation. "
                   "Compare macro scores with the baseline in agbench's viewer.")
        st.dataframe(pd.DataFrame([usage_row(r["name"], frame(r["dir"])) for r in harness]), hide_index=True, width="stretch")
        for r in harness:
            p = frame(r["dir"])
            st.subheader(r["name"])
            st.markdown(f"**By {split}**")
            st.dataframe(pd.DataFrame([usage_row(k, g) for k, g in p.groupby(by)]).rename(columns={"run": split}),
                         hide_index=True, width="stretch")
            bs = base_scores()
            for b in bs.columns:
                j = p.set_index("item_id")[["score", "n_tool_calls", by]].join(bs[b].rename("base"), how="inner")
                if not len(j):
                    continue
                j["fixed"], j["broken"] = (j.base < 0.5) & (j.score >= 0.5), (j.base >= 0.5) & (j.score < 0.5)
                st.markdown(f"**vs {b}** ({len(j)} shared items): fixed = baseline wrong, harness right; broken = the reverse")
                t = j.groupby(by).agg(items=("score", "size"), baseline=("base", "mean"), harness=("score", "mean"),
                                        fixed=("fixed", "sum"), broken=("broken", "sum"),
                                        fixed_with_tools=("fixed", lambda s: int((s & (j.loc[s.index, "n_tool_calls"] > 0)).sum())))
                t["baseline"], t["harness"] = (t.baseline * 100).round(1), (t.harness * 100).round(1)
                st.dataframe(t, width="stretch")

    def page_sources():
        st.title("Sources")
        if not harness:
            st.info(f"No harness runs (with traces.jsonl) under {args.runs}.")
            return
        bs = base_scores()
        if not len(bs.columns):
            st.info("Pass a baseline run (--baseline) to see which items each source fixed or broke.")
        st.caption("Shown: the source's text was in a tool result for the item. Used: the model's later reasoning or "
                   "answer repeats a phrase (2+ four-word phrases) or a page title from it. Fixed / broken: against the "
                   "baseline (baseline wrong, harness right / the reverse). An item counts for every source it showed, so "
                   "sources overlap. Compare with the noise line: items where no tool was called, which flip only from "
                   "sampling.")
        for r in harness:
            p = with_sources(r["dir"])
            st.subheader(r["name"])
            j = p.set_index("item_id")
            if len(bs.columns):
                j = j.join(bs.iloc[:, 0].rename("base"), how="inner")
                j["fixed"], j["broken"] = (j.base < 0.5) & (j.score >= 0.5), (j.base >= 0.5) & (j.score < 0.5)
            rows = []
            for src in sorted({x for xs in j.sources_shown for x in xs}):
                row = {"source": src}
                for kind in ("shown", "used"):
                    m = j[f"sources_{kind}"].map(lambda xs: src in xs)
                    row[f"items {kind}"] = int(m.sum())
                    if "base" in j:
                        row[f"fixed ({kind})"], row[f"broken ({kind})"] = int(j.fixed[m].sum()), int(j.broken[m].sum())
                        row[f"net ({kind})"] = row[f"fixed ({kind})"] - row[f"broken ({kind})"]
                    row[f"score ({kind}, %)"] = round(j.score[m].mean() * 100, 1) if m.any() else None
                rows.append(row)
            t = pd.DataFrame(rows)
            if "base" in j and len(t):
                quiet = j.n_tool_calls == 0
                t = pd.concat([t, pd.DataFrame([{"source": "(noise: no tool call)", "items shown": int(quiet.sum()),
                                                 "fixed (shown)": int(j.fixed[quiet].sum()),
                                                 "broken (shown)": int(j.broken[quiet].sum()),
                                                 "net (shown)": int(j.fixed[quiet].sum() - j.broken[quiet].sum()),
                                                 "score (shown, %)": round(j.score[quiet].mean() * 100, 1) if quiet.any() else None}])])
            st.dataframe(t, hide_index=True, width="stretch")
            if "base" in j and len(t) > 1:
                st.markdown(f"**By {split}** (items where the source was used; shown = items where it was shown)")
                rows_by = [{split: grp, "source": src, "items shown": int(g.sources_shown.map(lambda xs, s=src: s in xs).sum()),
                       "items used": int(m.sum()), "fixed": int(g.fixed[m].sum()), "broken": int(g.broken[m].sum()),
                       "net": int(g.fixed[m].sum() - g.broken[m].sum())}
                      for grp, g in j.groupby(by) for src in sorted({x for xs in g.sources_used for x in xs})
                      if (m := g.sources_used.map(lambda xs, s=src: s in xs)).any()]
                st.dataframe(pd.DataFrame(rows_by), hide_index=True, width="stretch")

    def page_kb():
        st.title("Knowledge base")
        st.caption("Each section the local knowledge base returned for a candidate. Names candidate: the page title or "
                   "heading contains the candidate's name. Page is the candidate: the page is about exactly it (not "
                   "'Banana Moth' for 'banana'). Names crop: the crop given in the call appears in the section. "
                   "Appearance section: the heading is about symptoms, damage, identification or description. Correct "
                   "class: the candidate is the item's answer. Used: the model's later reasoning or answer repeats two "
                   "4-word phrases from the section that it had not written before the result.")
        runs_kb = [r for r in harness if len(kb_frame(r["dir"]))]
        if not runs_kb:
            st.info("No run here showed knowledge-base text (run with --kb).")
            return
        summ = []
        for r in runs_kb:
            o = kb_summary(kb_frame(r["dir"]), int(frame(r["dir"]).n_tool_results.sum()))
            summ.append({"run": f"{r['name']} · {Path(r['dir']).name}", **o})
        st.dataframe(pd.DataFrame(summ), hide_index=True, width="stretch")
        st.markdown(f"**By {split} and site** (sections shown; share that name the candidate and that were used)")
        rows = []
        for r in runs_kb:
            k = kb_frame(r["dir"])
            col = "ag_task" if by == "ag_task" else None
            if col is None:
                cv = frame(r["dir"]).set_index("item_id")["cv"]
                k = k.assign(cv=k.item_id.map(cv))
                col = "cv"
            for (grp, site), g in k.groupby([col, "site"]):
                rows.append({"run": Path(r["dir"]).name, split: grp, "site": site, "items": g.item_id.nunique(),
                             "sections": len(g), "names candidate (%)": round(g["names candidate"].mean() * 100, 1),
                             "correct class (%)": round(g["correct class"].mean() * 100, 1),
                             "used (%)": round(g.used.mean() * 100, 1),
                             "items used": g[g.used].item_id.nunique()})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(f"**Use by source and {split}** (all sources, local and live: items where a source was shown, "
                    "and the share where it was then used)")
        rows = []
        for r in harness:
            p = with_sources(r["dir"])
            for grp, g in p.groupby(by):
                for src in sorted({x for xs in g.sources_shown for x in xs}):
                    shown = g.sources_shown.map(lambda xs: src in xs)
                    used = g.sources_used.map(lambda xs: src in xs)
                    rows.append({"run": Path(r["dir"]).name, split: grp, "source": src, "items shown": int(shown.sum()),
                                 "items used": int(used[shown].sum()), "used (%)": round(used[shown].mean() * 100, 1)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        names = {f"{r['name']} · {Path(r['dir']).name}": r["dir"] for r in runs_kb}
        c1, c0, c2, c3, c4 = st.columns([3, 1, 1, 1, 1])
        k = kb_frame(names[c1.selectbox("Run", list(names))])
        if (task := c0.selectbox("ag task", ["all", *sorted(k.ag_task.dropna().unique())] if len(k) else ["all"])) != "all":
            k = k[k.ag_task == task]
        filt = {c: col.selectbox(c, ["all", "yes", "no"], key=c)
                for col, c in zip((c2, c3, c4), ["page is the candidate", "correct class", "used"])}
        for c, f in filt.items():
            if f != "all":
                k = k[k[c] == (f == "yes")]
        st.caption(f"{len(k)} sections")
        st.dataframe(k[["item_id", "ag_task", "site", "candidate", "crop", "title", "heading", "names candidate", "page is the candidate",
                        "names crop", "appearance section", "correct class", "used", "text", "url"]],
                     hide_index=True, width="stretch", height=600)

    def show_trace(trace: list):
        step = 0
        for s in trace:
            if s.get("role") == "tool":
                st.markdown(f"↳ **{s.get('name')}** result ({s.get('latency_s', 0):.1f}s)")
                st.code(str(s.get("result", ""))[:4000], language=None, wrap_lines=True)
                imgs = [p for p in s.get("images") or [] if Path(p).exists()]
                if imgs:  # run_python: images the model's code passed to show()
                    st.image(imgs, caption=[f"show() {i + 1}" for i in range(len(imgs))], width=320)
                elif s.get("images"):
                    st.caption(f"{len(s['images'])} image(s) from show(), not found on this machine")
                continue
            step += 1
            st.markdown(f"**Model turn {step}**")
            if s.get("reasoning"):
                st.caption("Reasoning")
                st.text(s["reasoning"][:4000])
            for c in s.get("tool_calls") or []:
                a = c.get("arguments")
                if c.get("name") == "run_python" and isinstance(a, dict) and isinstance(a.get("code"), str):
                    st.markdown("`run_python` code:")
                    st.code(a["code"], language="python", wrap_lines=True)
                else:
                    st.code(f"{c.get('name')}({json.dumps(a, ensure_ascii=False)})", language="python", wrap_lines=True)
            if s.get("text"):
                st.caption("Text")
                st.text(s["text"][:2000])

    def show_items(run_dir: str, v: pd.DataFrame, key: tuple, stage_rows: dict | None = None):
        """Items of `v` with images, answers, sources and trace; 10 at first, 10 more per "Load more" (reset when `key`
        changes). Only the shown items' traces are read from disk. stage_rows: item_id -> stage labels to show."""
        stage_rows = stage_rows or {}
        model_labels = read_turn_labels(Path(run_dir)) if stage_rows else {}
        items = {it["item_id"]: it for it in read_jsonl(Path(run_dir) / "items.jsonl")}
        base_recs = {r["name"]: frame(r["dir"]).set_index("item_id") for r in baselines if len(frame(r["dir"]))}
        # Show 10 items, 10 more per "Load more"; the count resets when a filter changes. Only the shown items'
        # traces are read from disk.
        key = ("shown", run_dir, *key)
        if st.session_state.get("shown_key") != key:
            st.session_state.shown_key, st.session_state.n_shown = key, PAGE
        n_shown = min(st.session_state.n_shown, len(v))
        st.caption(f"{len(v)} items · showing {n_shown}")
        idx = trace_index(Path(run_dir) / "traces.jsonl")
        shown_rows = v.iloc[:n_shown]
        traces = dict(zip(shown_rows.item_id, read_traces(Path(run_dir) / "traces.jsonl",
                                                          [idx[i] for i in shown_rows.item_id if i in idx])))
        for _, r in shown_rows.iterrows():
            r = dict(r)
            r["trace"] = traces.get(r["item_id"])
            r["sources_shown"], r["sources_used"] = source_use(r["trace"]) if isinstance(r["trace"], list) else ([], [])
            it = items.get(r["item_id"], {})
            with st.container(border=True):
                a, b = st.columns([1, 2])
                with a:
                    for img in list(filter(None, map(image_path, (it.get("images") or [])[:2]))):
                        st.image(Image.open(img).convert("RGB"), width="stretch")
                with b:
                    st.markdown(f"**{'✅' if r['score'] >= 0.5 else '❌'}** `{r['item_id']}` · {r['dataset']} · {r['cv']} · "
                                f"ag task: {r['ag_task']} · {int(r['n_tool_calls'])} tool calls, {r['tool_s']:.1f}s")
                    if r.get("sources_shown"):
                        st.caption("Sources shown: " + ", ".join(f"**{x}**" if x in r["sources_used"] else x
                                                                 for x in r["sources_shown"]) + " (bold: used)")
                    if it.get("prompt"):
                        with st.expander("Prompt"):
                            st.text(it["prompt"][:3000])
                    st.markdown(f"**Answer:** {r['answer'] or '_(empty)_'}  \n**Ground truth:** {r['gt']}")
                    if r["item_id"] in stage_rows:
                        s_ = stage_rows[r["item_id"]]
                        st.caption("Stages: " + " → ".join(f"{k}: **{s_[k]}**" for k in (*LABEL_STAGES, "outcome") if k in s_))
                        for k in LABEL_STAGES:
                            if (lab := model_labels.get((str(r["item_id"]), k))) and lab.get("reason"):
                                st.caption(f"{k} (model label): {lab['reason']}")
                    if isinstance(r.get("trace"), list) and (srcs := source_list(r["trace"])):
                        used = [x for x in srcs if x["used"]]
                        st.markdown("**Sources used:** " + ("; ".join(f"[{x['source']}] [{x['title'] or x['url']}]({x['url']})"
                                                                     for x in used) or "_none (text shown but not reused)_"))
                        with st.expander(f"All sources shown ({len(srcs)})"):
                            st.dataframe(pd.DataFrame(srcs), hide_index=True, width="stretch")
                    for n, br in base_recs.items():
                        if r["item_id"] in br.index:
                            x = br.loc[r["item_id"]]
                            st.caption(f"{n}: {'✅' if x['score'] >= 0.5 else '❌'} {str(x['answer'])[:300]}")
                    if isinstance(r.get("trace"), list):
                        with st.expander(f"Trace ({int(r['n_tool_calls'])} tool calls: "
                                         f"{', '.join(sorted({t if t in TOOL_NAMES else INVALID_CALL for t in r['tools_used']})) or 'none'})"):
                            show_trace(r["trace"])
        if n_shown < len(v) and st.button(f"Load {min(PAGE, len(v) - n_shown)} more"):
            st.session_state.n_shown += PAGE
            st.rerun()


    def page_traces():
        st.title("Traces")
        if not harness:
            st.info(f"No harness runs (with traces.jsonl) under {args.runs}.")
            return
        names = {f"{r['name']} · {Path(r['dir']).name}": r["dir"] for r in harness}
        c1, c2, c3, c4, c5, c6, c7 = st.columns([2, 2, 1, 1, 1, 1, 1])
        run_dir = names[c1.selectbox("Run", list(names))]
        p = frame(run_dir)
        dataset = c2.selectbox("Dataset", ["all"] + sorted(p.dataset.unique(), key=str.lower))
        v = p if dataset == "all" else p[p.dataset == dataset]
        fmt = c3.selectbox("Format", ["all"] + sorted(v.format.unique()))
        v = v if fmt == "all" else v[v.format == fmt]
        which = c4.selectbox("Show", ["all", "wrong", "correct"])
        if which != "all":
            v = v[(v.score >= 0.5) == (which == "correct")]
        # Tools: any / none, or by tool: "<tool>" = called it (maybe with others), "<tool> only", "all of ...".
        # A call whose name is not a real tool (the model once put its whole answer in the name field; the harness
        # answered "error: unknown tool") counts as INVALID_CALL, not as a tool of its own.
        tool_set = lambda ts: {t if t in TOOL_NAMES else INVALID_CALL for t in ts}
        seen = set().union(*p.tools_used.map(tool_set)) if len(p) else set()
        names_used = sorted(seen & TOOL_NAMES)
        opts = ["all", "any tool", "no tool", *names_used, *([f"{t} only" for t in names_used] if len(names_used) > 1 else []),
                *([" + ".join(names_used)] if len(names_used) > 1 else []), *([INVALID_CALL] if INVALID_CALL in seen else [])]
        tools = c5.selectbox("Tools", opts, help="Which tools the model called on the item. '<tool>': called it, possibly "
                             f"with others; '<tool> only': no other tool; 'a + b': called all of them; '{INVALID_CALL}': "
                             "a call naming no real tool (answered with an error).")
        used = v.tools_used.map(tool_set)
        if tools == "any tool":
            v = v[v.n_tool_calls > 0]
        elif tools == "no tool":
            v = v[v.n_tool_calls == 0]
        elif tools.endswith(" only"):
            v = v[used.map(lambda s: s == {tools[:-5]})]
        elif " + " in tools:
            v = v[used.map(lambda s: set(names_used) <= s)]
        elif tools != "all":
            v = v[used.map(lambda s: tools in s)]
        bs = base_scores()
        if len(bs.columns):
            base = c6.selectbox("vs baseline", ["all", "fixed", "broken"], help=f"Against {bs.columns[0]}", key="vs_base")
            if base != "all":
                b = v.item_id.map(bs.iloc[:, 0])
                v = v[(b < 0.5) & (v.score >= 0.5)] if base == "fixed" else v[(b >= 0.5) & (v.score < 0.5)]
        src = c7.selectbox("Source", ["all"] + sorted(_source_names() - set(OLD_LABELS)),
                           help="Items where this source was in a tool result (checks every trace of the run the first "
                                "time, then cached)")
        if src != "all":
            shown = with_sources(run_dir).set_index("item_id").sources_shown
            v = v[v.item_id.map(lambda i: src in shown.get(i, []))]
        show_items(run_dir, v, ("traces", dataset, fmt, which, tools, st.session_state.get("vs_base"), src))

    def page_stages():
        import plotly.graph_objects as go

        st.title("Stages")
        if not harness:
            st.info(f"No harness runs (with traces.jsonl) under {args.runs}.")
            return
        st.caption("Each item's path through the harness: first look → decision → result → outcome, one label per "
                   "stage. Rule labels are read from the trace. A run folder with turn_labels.jsonl (from a labelling "
                   "model) replaces them for the stages it covers. Bands are coloured by outcome.")
        names = {f"{r['name']} · {Path(r['dir']).name}": r["dir"] for r in harness}
        bs = base_scores()
        c1, c2, c3 = st.columns([3, 2, 2])
        run_dir = names[c1.selectbox("Run", list(names), key="stg_run")]
        modes = ([f"vs baseline ({bs.columns[0]})"] if len(bs.columns) else []) + ["within run (did the check change it)"]
        mode = c2.selectbox("Outcome", modes, key="stg_mode",
                            help="vs baseline: fixed = baseline wrong, this run right; broken = the reverse. Within run: "
                                 "whether the final answer differs from the first answer, and whether it is right.")
        p = frame(run_dir)
        grp = c3.selectbox(split, ["all", *sorted(p[by].dropna().unique())], key="stg_grp")
        if grp != "all":
            p = p[p[by] == grp]
        stages = trace_stages(Path(run_dir) / "traces.jsonl")
        labels = read_turn_labels(Path(run_dir))
        base = bs.iloc[:, 0] if mode.startswith("vs baseline") else None
        rows = []
        for r in p[["item_id", "score", "ag_task", "cv"]].to_dict("records"):
            s = stages.get(r["item_id"])
            if s is None or base is not None and r["item_id"] not in base.index:  # vs baseline: shared items only
                continue
            row = {"item_id": r["item_id"], "score": r["score"], "ag_task": r["ag_task"], "cv": r["cv"]}
            for k in LABEL_STAGES:
                row[k] = labels.get((str(r["item_id"]), k), {}).get("label") or s[k]
            row["outcome"] = outcome(r["score"], base.get(r["item_id"]) if base is not None else None, s["changed"])
            rows.append(row)
        if not rows:
            st.info("No items with traces here.")
            return
        d = pd.DataFrame(rows)
        st.caption(f"{len(d):,} items · model labels: {'yes' if labels else 'none (rule labels only)'}")
        flow = [*LABEL_STAGES, "outcome"]
        nodes, links = sankey_links(rows, flow)
        counts = {n: sum(1 for r in rows if f"{n.split(': ', 1)[0]}: {r[n.split(': ', 1)[0]]}" == n) for n in nodes}
        hexa = lambda c, a: f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},{a})"
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=[f"{n.split(': ', 1)[1]} ({counts[n]:,})" for n in nodes], pad=14, thickness=14,
                      color=[OUTCOME_COLOURS.get(n.split(": ", 1)[1], "#1f6f5c") for n in nodes],
                      customdata=[n.split(": ", 1)[0] for n in nodes],
                      hovertemplate="%{customdata}: %{label}<extra></extra>"),
            link=dict(source=[l[0] for l in links], target=[l[1] for l in links], value=[l[2] for l in links],
                      color=[hexa(OUTCOME_COLOURS.get(l[3], "#9aa39d"), 0.45) for l in links],
                      customdata=[l[3] for l in links],
                      hovertemplate="%{source.label} → %{target.label}<br>%{customdata}: %{value:,}<extra></extra>")))
        fig.update_layout(height=560, margin=dict(l=10, r=10, t=30, b=10), font=dict(size=12),
                          annotations=[dict(x=i / (len(flow) - 1), y=1.06, xref="paper", yref="paper", text=f"<b>{s}</b>",
                                            showarrow=False, xanchor=["left", "center", "center", "right"][i])
                                       for i, s in enumerate(flow)])
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Categories** (per stage: items, score, and outcome counts)")
        outs = sorted(d.outcome.unique(), key=lambda o: list(OUTCOME_COLOURS).index(o) if o in OUTCOME_COLOURS else 99)
        tab = []
        for k in LABEL_STAGES:
            for lab, g in d.groupby(k):
                row = {"stage": k, "label": lab, "items": len(g), "% of items": round(len(g) / len(d) * 100, 1),
                       "score (%)": round(g.score.mean() * 100, 1)}
                row.update({o: int((g.outcome == o).sum()) for o in outs})
                if "fixed" in outs or "broken" in outs:
                    row["net (fixed − broken)"] = row.get("fixed", 0) - row.get("broken", 0)
                if "changed · right" in outs or "changed · wrong" in outs:
                    row["changed: right − wrong"] = row.get("changed · right", 0) - row.get("changed · wrong", 0)
                tab.append(row)
        st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")
        st.markdown(f"**By {split}** (one stage's labels × {split}; cells: items, or net fixed − broken)")
        c4, c5 = st.columns(2)
        stg = c4.selectbox("Stage", LABEL_STAGES, key="stg_by_stage")
        val = c5.selectbox("Cells", ["items", "net (fixed − broken)", "score (%)"] if "fixed" in outs or "broken" in outs
                           else ["items", "score (%)"], key="stg_by_val")
        g = d.groupby([by, stg])
        piv = (g.size() if val == "items" else (g.score.mean() * 100).round(1) if val == "score (%)"
               else g.outcome.agg(lambda o: int((o == "fixed").sum() - (o == "broken").sum()))).unstack(fill_value=0)
        st.dataframe(piv, width="stretch")

        st.markdown("**Items in a category**")
        c6, c7, c8 = st.columns([1, 2, 2])
        k = c6.selectbox("Stage", flow, key="stg_pick_stage")
        lab = c7.selectbox("Label", sorted(d[k].unique()), key="stg_pick_label")
        o = c8.selectbox("Outcome", ["all", *outs], key="stg_pick_out")
        sel = d[(d[k] == lab) & ((d.outcome == o) if o != "all" else True)]
        v = frame(run_dir).set_index("item_id").loc[sel.item_id].reset_index()
        show_items(run_dir, v, ("stages", grp, mode, k, lab, o), stage_rows=d.set_index("item_id").to_dict("index"))

    def page_kb_contents():
        from agml_agent import kb_view

        st.title("KB contents")
        if not args.kb or not (Path(args.kb) / "kb.sqlite").exists():
            st.info("Start the viewer with --kb <knowledge base folder> (e.g. --kb kb) to see the knowledge base.")
            return
        root = Path(args.kb)
        st.caption(f"{root} (read-only). Pages are cut at every heading; sections over ~1,500 characters are cut again at "
                   "paragraph breaks; pieces under 80 characters, reference lists, credits and site navigation are "
                   "dropped. Kind comes from the heading: symptom (symptoms, identification, damage, description), "
                   "life_cycle, management, or other.")
        st.subheader("Sites")
        st.dataframe(pd.DataFrame(kb_view.site_overview(root)), hide_index=True, width="stretch")

        st.subheader("How it is split")
        stats_key = "kb_stats_on"
        if not st.session_state.get(stats_key) and not st.button(
                "Scan all sections and names (a few minutes the first time, then saved)"):
            st.caption("Sections by site and kind, section lengths, and the names table by source need one full scan.")
        else:
            st.session_state[stats_key] = True
            with st.spinner("Scanning sections..."):
                ss = _cached(root / "kb.sqlite", "kbsections", lambda: kb_view.section_stats(root))
            k = pd.DataFrame(ss["by_kind"])
            st.markdown("**Sections by site and kind**")
            piv = k.pivot_table(index="site", columns="kind", values="sections", aggfunc="sum", fill_value=0)
            piv["all"] = piv.sum(axis=1)
            st.dataframe(piv.sort_values("all", ascending=False), width="stretch")
            with st.expander("Pages and mean section length by site and kind"):
                st.dataframe(k, hide_index=True, width="stretch")
            st.markdown("**Section length** (characters, sections per site)")
            ln = pd.DataFrame(ss["lengths"]).pivot_table(index="chars", columns="site", values="sections", fill_value=0)
            order = [kb_view.length_bin(lo) for lo in kb_view.LENGTH_BINS]
            st.bar_chart(ln.reindex([o for o in order if o in ln.index]))
            with st.spinner("Scanning names..."):
                ns = pd.DataFrame(_cached(root / "names.sqlite", "kbnames", lambda: kb_view.names_stats(root)))
            st.markdown("**Names table** (rows by source and kind; English = common names in English)")
            st.dataframe(ns.pivot_table(index=["source", "kind", "language"], values="names", aggfunc="sum"),
                         width="stretch")
            with st.expander("By kingdom"):
                st.dataframe(ns.pivot_table(index="source", columns="kingdom", values="names", aggfunc="sum",
                                            fill_value=0), width="stretch")

        st.subheader("Browse a page")
        sites = {r["site"]: r["key"] for r in kb_view.site_overview(root)}
        c1, c2 = st.columns([3, 1])
        q = c1.text_input("Page title contains", key="kb_q", placeholder="e.g. early blight")
        site = c2.selectbox("Site", ["all", *sites], key="kb_site")
        pages = kb_view.find_pages(root, q, "" if site == "all" else sites[site])
        if q and not pages:
            st.caption("No page title contains that phrase.")
        if pages:
            st.dataframe(pd.DataFrame(pages), hide_index=True, width="stretch")
            pick = st.selectbox("Page", range(len(pages)), key="kb_page",
                                format_func=lambda i: f"{pages[i]['title']} · {pages[i]['site']}")
            secs = kb_view.page_sections(root, pages[pick]["title"], pages[pick]["url"])
            st.caption(f"{len(secs)} sections · {pages[pick]['url']}")
            for x in secs:
                with st.expander(f"{x['heading']} · {x['kind']} · {x['chars']} chars"):
                    st.text(x["text"])

        st.subheader("Lookup tester")
        st.caption("What the retrieve tool returns with --kb-only, through the harness's own code. Candidates are "
                   "looked up as the model names them; with --check-options the harness also adds the multiple-choice "
                   "options, so list those too to reproduce a call.")
        c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
        cands = c1.text_input("Candidates (comma-separated)", key="kb_cands", placeholder="early blight, target spot")
        crop = c2.text_input("Crop", key="kb_crop", placeholder="tomato")
        task = c3.selectbox("Task", ["", "disease", "pest", "species", "quality"], key="kb_task")
        level = c4.selectbox("--clean-text", [2, 1, 0], key="kb_clean", format_func=lambda v: f"{v} (runs)" if v == 2 else str(v),
                             help="How the retrieved text is cleaned and ordered (what is searched does not change).  \n"
                                  "**0**: raw; sources take turns (first excerpt of each, then second...).  \n"
                                  "**1**: per candidate, appearance text first (symptoms, damage), then identification, "
                                  "then taxonomy; text naming the crop first. Drops disambiguation pages, site "
                                  "boilerplate, Wikipedia pages about something else (\"rust\" → iron corrosion), and "
                                  "USDA grades unless the task is quality.  \n"
                                  "**2** (runs): level 1, plus Wikipedia's Symptoms/Description sections instead of only "
                                  "the opening; taxonomy as one names line (scientific name, common names, synonyms); "
                                  "EPPO/GBIF/Catalogue of Life names for a disease's common name hidden unless the text "
                                  "names them (stops \"Fusarium wilt\" → onion basal rot).")
        run = kb_view.RUN_LIMITS
        mark = lambda v, d: f"{v:,} (runs)" if v == d else f"{v:,}"
        c5, c6, c7, c8, c9 = st.columns(5)
        n_sec = c5.selectbox("Sections per candidate", [1, 2, 3, 4, 6, 8, 12], index=3, key="kb_lim_sec",
                             format_func=lambda v: mark(v, run["sections"]))
        n_page = c6.selectbox("Sections from one page", [1, 2, 3, 4, 8], index=1, key="kb_lim_page",
                              format_func=lambda v: mark(v, run["per_page"]))
        n_chars = c7.selectbox("Characters per result", [2000, 4000, 6000, 9000, 12000, 20000], index=2, key="kb_lim_chars",
                               format_func=lambda v: mark(v, run["result_chars"]),
                               help="The whole tool result, split equally between the candidates.")
        n_ex = c8.selectbox("Characters per excerpt", [400, 800, 1200, 1500, 2000, 3000], index=2, key="kb_lim_ex",
                            format_func=lambda v: mark(v, run["excerpt_chars"]))
        n_cand = c9.selectbox("Max candidates", [4, 6], key="kb_lim_cand",
                              format_func=lambda v: f"{v} " + ("(runs)" if v == 4 else "(--check-options)"))
        if cands.strip():
            out = kb_view.lookup_preview(root, cands.split(","), crop, task, level, sections=n_sec, per_page=n_page,
                                         result_chars=n_chars, excerpt_chars=n_ex, max_candidates=n_cand)
            dropped = [c.strip() for c in cands.split(",") if c.strip()][n_cand:]
            if dropped:
                st.caption(f"Over the candidate limit, not looked up: {', '.join(dropped)}")
            for c, info in out["names"].items():
                srcs = out["found"].get(c, {})
                st.markdown(f"**{c}** → names table: " + (f"{info['scientific_name']} ({info['source']}, {info['rank'] or 'rank ?'})"
                                                          if info else "_not resolved_") +
                            f" · sections found: {', '.join(f'{k} ({len(v)})' for k, v in srcs.items()) or 'none'}")
            st.caption(f"Result: {len(out['text']):,} characters · budget per candidate "
                       f"{n_chars // max(len(out['candidates']), 1):,}")
            st.markdown("**What the model sees**")
            st.code(out["text"], language=None, wrap_lines=True)

    st.navigation([st.Page(page_traces, title="Traces", default=True), st.Page(page_stages, title="Stages"),
                   st.Page(page_usage, title="Tool use"),
                   st.Page(page_sources, title="Sources"), st.Page(page_kb, title="Knowledge base"),
                   st.Page(page_kb_contents, title="KB contents")]).run()


if __name__ == "__main__":
    app()
