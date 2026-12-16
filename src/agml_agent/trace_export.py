"""
trace_export.py: turn an agent_loop session trace into training data, and prove it is the conversation the model
really had.

A session is cut into segments at each compaction (the context was cleared and restarted from the brief plus a
summary). One record per segment, in the chat-with-tools format most fine-tuning stacks read:

    {"tools": [...], "messages": [user, assistant (reasoning_content, tool_calls), tool, ..., assistant], "meta": {...}}

Every assistant message is one of the model's replies, with its thinking (reasoning_content) and the model version
served. The history around it is exactly what the model was sent:
- traces written since 2026-12-11 log every request (the new messages and a hash of the whole list): the rebuilt
  list must match each hash, or the session is reported as not exact;
- older traces have no request events: the conversation is rebuilt by the loop's rules (replay) and marked
  "replayed"; tests check that replay gives the same lists as the logged requests.
A segment that ends in a compaction ends with the summary request and the model's summary (also a skill to learn).
Replies that were cut off with nothing said are not in the history the model saw, so they are not targets.

    agml-agent-traces verify runs/<id>            # every session: exact / replayed / mismatch, turns, tokens
    agml-agent-traces export runs/<id> --out x.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from agml_agent.agent_loop import CUT_OFF, IMAGES_NOTE, SUMMARY_REQUEST, TEXT_CALL, messages_sha


class Mismatch(Exception):
    pass


def _assistant(e: dict, reasoning_back: bool, ids: list | None = None) -> dict:
    """The assistant message the loop appended for reply event e (what the model saw of it next turn)."""
    calls = e.get("tool_calls") or []
    m = {"role": "assistant", "content": e.get("text") or ""}
    if calls:
        m["tool_calls"] = [{"id": c.get("id") or (ids[i] if ids else None), "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]}} for i, c in enumerate(calls)]
    if reasoning_back:
        m["reasoning_content"] = e.get("reasoning") or ""
    return m


def _target(e: dict, seen: dict) -> dict:
    """The training target for a reply: the message as seen, plus its full thinking and the served model."""
    m = dict(seen)
    m["reasoning_content"] = e.get("reasoning") or ""
    if e.get("model"):
        m["model"] = e["model"]
    return m


def _is_text_call(text: str) -> bool:
    return "<tool_call>" in text or "<function=" in text or '"name":' in text and '"arguments"' in text


def replay(events: list, prompt: str) -> list:
    """Rebuild the requests of a session from its events by the loop's rules: [(kind, messages, reply event)]."""
    start = next(e for e in events if e["type"] == "start")
    rb, show_images = bool(start.get("reasoning_back")), start.get("images", True)
    msgs = [{"role": "user", "content": prompt}]
    out, structured, i = [], False, 0
    ev = [e for e in events if e["type"] in ("assistant", "tool", "compact")]
    while i < len(ev):
        e = ev[i]
        if e["type"] == "compact":
            out.append(("compact", msgs + [{"role": "user", "content": SUMMARY_REQUEST}], e))
            msgs = [{"role": "user", "content": prompt},
                    {"role": "user", "content": "Summary of your work so far (your context was cleared):\n\n"
                     + (e.get("summary") or "")}]
            i += 1; continue
        if e["type"] != "assistant":
            raise Mismatch(f"tool event without a reply before it (event {i})")
        out.append(("turn", list(msgs), e))
        i += 1
        calls, text = e.get("tool_calls") or [], e.get("text") or ""
        if not calls and (e.get("finish") == "length" or not text.strip()):
            if text or rb:
                msgs.append(_assistant(e, rb))
            msgs.append({"role": "user", "content": CUT_OFF})
            continue
        if not calls:
            if _is_text_call(text) and structured:
                msgs.append(_assistant(e, rb)); msgs.append({"role": "user", "content": TEXT_CALL})
            continue                                    # else: the final answer, or the session stopped
        structured = True
        tools = ev[i:i + len(calls)]
        if len(tools) != len(calls) or any(t["type"] != "tool" for t in tools):
            raise Mismatch(f"turn {e.get('turn')}: {len(calls)} calls but {len(tools)} tool events")
        i += len(calls)
        msgs.append(_assistant(e, rb, [t["id"] for t in tools]))
        images = []
        for t in tools:
            msgs.append({"role": "tool", "tool_call_id": t["id"], "content": t["content"]})
            images += [(x["mime"], x["data"]) for x in t.get("images") or []] if show_images else []
        if images:
            msgs.append({"role": "user", "content": [{"type": "text", "text": IMAGES_NOTE}] + [
                {"type": "image_url", "image_url": {"url": f"data:{m};base64,{d}"}} for m, d in images]})
    return out


def logged(events: list) -> list:
    """The requests as logged (traces since 2026-12-11): [(kind, messages, reply event)]; each list checked
    against its hash."""
    out, msgs = [], []
    for j, e in enumerate(events):
        if e["type"] != "request":
            continue
        msgs = list(e["new"]) if e["reset"] else msgs + e["new"]
        if len(msgs) != e["n"] or messages_sha(msgs) != e["sha"]:
            raise Mismatch(f"request {len(out) + 1}: rebuilt list does not match its hash")
        reply = next((x for x in events[j + 1:] if x["type"] in ("assistant", "compact", "error", "request")), None)
        if reply is None or reply["type"] in ("error", "request"):
            continue                                    # the call failed: no reply to learn from
        out.append((e["kind"], msgs, reply))
    return out


def segments(reqs: list) -> list:
    """Cut the requests where one does not extend the previous one (a compaction reset); one conversation per
    segment: its last request, with each reply placed where the loop put it (as a target with its thinking), and
    the last reply at the end. Checks that every reply placed in the history is the reply logged for it."""
    segs = []
    for r in reqs:
        prev = segs[-1][-1][1] if segs else None
        if prev is None or r[1][:len(prev)] != prev:
            segs.append([])
        segs[-1].append(r)
    convs = []
    for seg in segs:
        conv = list(seg[-1][1])
        targets = 0
        for k, (kind, msgs, reply) in enumerate(seg[:-1]):
            p = len(msgs)
            nxt = seg[k + 1][1]
            if p < len(nxt) and nxt[p].get("role") == "assistant" and kind == "turn":
                want = _assistant(reply, "reasoning_content" in nxt[p], [c["id"] for c in nxt[p].get("tool_calls") or []])
                if nxt[p] != want:
                    raise Mismatch(f"turn {reply.get('turn')}: the assistant message in the history is not its reply")
                conv[p] = _target(reply, nxt[p])
                targets += 1
        kind, msgs, reply = seg[-1]
        if kind == "compact":
            conv.append(_target(reply, {"role": "assistant", "content": reply.get("summary") or ""}))
            targets += 1
        elif reply.get("text") or reply.get("tool_calls"):
            conv.append(_target(reply, _assistant(reply, False)))
            targets += 1
        convs.append({"messages": conv, "targets": targets, "requests": len(seg)})
    return convs


def session(trace: Path) -> dict:
    events = [json.loads(l) for l in trace.read_text().splitlines() if l.strip()]
    start = next((e for e in events if e["type"] == "start"), None)
    if start is None:
        raise Mismatch("no start event")
    prompt_file = trace.with_suffix("").with_suffix(".prompt.txt")
    exact = any(e["type"] == "request" for e in events)
    if exact:
        reqs = logged(events)
        if prompt_file.exists() and reqs and reqs[0][1][0]["content"] != prompt_file.read_text():
            raise Mismatch("the first request is not the session's prompt file")
    else:
        reqs = replay(events, prompt_file.read_text())
    convs = segments(reqs)
    result = next((e for e in events if e["type"] == "result"), {})
    return {"mode": "exact" if exact else "replayed", "start": start, "result": result, "convs": convs,
            "requests": len(reqs)}


def _tools(trace: Path, start: dict) -> list | None:
    if start.get("tool_defs"):
        return start["tool_defs"]
    f = trace.parent / "tools.json"                      # saved separately for runs before tool_defs was logged
    return json.loads(f.read_text()) if f.exists() else None


def _verdicts(trace: Path) -> dict:
    """The run's independent checks for this session's crop and phase (traces/check_<n>_<crop>_<phase>*.txt)."""
    m = re.match(r"agent_(\d+)_(.+?)_(card|library)(_repair)?\.jsonl$", trace.name)
    if not m:
        return {}
    out = {}
    for f in sorted(trace.parent.glob(f"check_{m[1]}_{m[2]}_{m[3]}*.txt")):
        last = (f.read_text().strip().splitlines() or [""])[-1]
        out[f.stem.split(f"{m[2]}_", 1)[1]] = last.replace("verdict: ", "")
    return out


def export(run: Path, out) -> list:
    rows = []
    for trace in sorted((run / "traces").glob("agent_*.jsonl")):
        try:
            s = session(trace)
        except (Mismatch, StopIteration, KeyError, json.JSONDecodeError) as e:
            rows.append({"session": trace.stem, "mode": "mismatch", "error": str(e)})
            continue
        tools = _tools(trace, s["start"])
        meta = {"run": run.name, "session": trace.stem, "mode": s["mode"], "model": s["start"].get("model"),
                "stop": s["result"].get("stop"), "usage": s["result"].get("usage"), "checks": _verdicts(trace),
                "tools_known": tools is not None}
        for i, c in enumerate(s["convs"]):
            if out is not None:
                out.write(json.dumps({"tools": tools, "messages": c["messages"],
                                      "meta": {**meta, "segment": i, "targets": c["targets"]}},
                                     ensure_ascii=False) + "\n")
        rows.append({"session": trace.stem, "mode": s["mode"], "segments": len(s["convs"]),
                     "targets": sum(c["targets"] for c in s["convs"]), "requests": s["requests"],
                     "tools": "yes" if tools else "MISSING", "stop": meta["stop"], "checks": meta["checks"]})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("run")
    x = sub.add_parser("export"); x.add_argument("run"); x.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "export":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            rows = export(Path(a.run), f)
    else:
        rows = export(Path(a.run), None)
    for r in rows:
        print(json.dumps(r))
    sys.exit(1 if any(r["mode"] == "mismatch" for r in rows) else 0)


if __name__ == "__main__":
    main()
