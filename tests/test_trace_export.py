"""The exported training conversations are exactly what the model was sent: the real Session is driven by a
scripted model that records every request, and the export (from logged requests, and by replay for older traces)
must reproduce each one message for message."""
import asyncio
import copy
import json
from types import SimpleNamespace as NS

import pytest

from agml_agent import trace_export as tx
from agml_agent.agent_loop import Limits, Session, SUMMARY_REQUEST


def reply(text=None, calls=(), prompt=1000, finish=None, think=None):
    tc = [NS(id=f"call_{n}_{i}", function=NS(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
    return NS(model="m-1017", choices=[NS(finish_reason=finish, message=NS(content=text, tool_calls=tc or None,
                                                                          reasoning=think))],
              usage=NS(prompt_tokens=prompt, completion_tokens=10, prompt_tokens_details=None))


SCRIPT = [
    reply(calls=[("kb_search", '{"q": 1}'), ("plant_render", '{"p": 1}')], think="look"),     # 2 tools, an image
    reply(finish="length", think="long thought"),                                             # cut off, empty
    reply(text="partial", finish="length", think="t2"),                                       # cut off, with text
    reply(calls=[("file_read", '{"path": "a"}')], think="read", prompt=5000),                 # -> compaction
    reply(text="SUMMARY TEXT", think="sum"),                                                  # the summary
    reply(text='<tool_call>{"name": "x", "arguments": {}}</tool_call>', think="oops"),        # text tool call
    reply(calls=[("file_read", "not json")], think="bad args"),                               # malformed args
    reply(text="done", think="end"),
]


def run(reasoning_back, images=True):
    sent, events = [], []
    it = iter(copy.deepcopy(SCRIPT))
    seen_structured = {"v": False}

    async def complete(messages, tools):
        sent.append(copy.deepcopy(messages)); return next(it)

    async def call_tool(name, args):
        return ('{"ok": 1}', [("image/png", "QUJD")]) if name == "plant_render" else json.dumps({"r": name})
    # SCRIPT[5] is a text tool call after parsed ones: the loop asks again; the session must have seen one first
    s = Session(complete, call_tool, [{"t": 1}], Limits(context_cap=4000), lambda e: events.append(json.loads(json.dumps(e))),
                reasoning_back=reasoning_back, images=images)
    res = asyncio.run(s.run("BRIEF"))
    start = {"type": "start", "model": "deepseek-flash", "reasoning_back": reasoning_back, "images": images,
             "tool_defs": [{"t": 1}]}
    return [start] + events, sent, res


@pytest.mark.parametrize("rb", [True, False])
@pytest.mark.parametrize("images", [True, False])
def test_logged_and_replayed_requests_are_what_was_sent(rb, images):
    events, sent, res = run(rb, images)
    assert res["stop"] == "done" and len(sent) == len(SCRIPT)
    assert [m for _, m, _ in tx.logged(events)] == sent                           # from the request events
    old = [e for e in events if e["type"] != "request"]
    for e in old:                                                                # an older trace: no ids on calls
        for c in e.get("tool_calls") or []:
            c.pop("id", None)
    assert [m for _, m, _ in tx.replay(old, "BRIEF")] == sent                    # by the loop's rules


@pytest.mark.parametrize("rb", [True, False])
def test_conversations_hold_every_request_and_reply(rb):
    events, sent, _ = run(rb)
    convs = tx.segments(tx.logged(events))
    assert len(convs) == 2                                                       # cut at the compaction
    first, second = convs
    assert first["messages"][-2]["content"] == SUMMARY_REQUEST
    assert first["messages"][-1] == {"role": "assistant", "content": "SUMMARY TEXT", "reasoning_content": "sum",
                                     "model": "m-1017"}
    assert second["messages"][-1]["content"] == "done" and second["messages"][-1]["reasoning_content"] == "end"
    # every request is the start of its conversation, comparing what the model was sent
    def as_sent(m):
        return {k: v for k, v in m.items() if k != "model" and not (k == "reasoning_content" and not rb)}
    i = 0
    for c in convs:
        for _ in range(c["requests"]):
            assert [as_sent(m) for m in c["messages"][:len(sent[i])]] == sent[i]; i += 1
    # each reply with its thinking; an empty cut-off reply is a target only if the model saw it again (its
    # thinking is sent back with --reasoning-back; otherwise nothing of it is in the history)
    thoughts = [m.get("reasoning_content") for c in convs for m in c["messages"] if m["role"] == "assistant"]
    assert thoughts == ["look"] + (["long thought"] if rb else []) + ["t2", "read", "sum", "oops", "bad args", "end"]
    assert first["messages"][1]["tool_calls"][1]["id"] == "call_plant_render_1"
    assert any(isinstance(m["content"], list) for m in first["messages"])        # the render, as an image


def test_a_changed_message_is_caught():
    events, _, _ = run(True)
    req = [e for e in events if e["type"] == "request"]
    req[1]["new"][0]["content"] = "edited"
    with pytest.raises(tx.Mismatch, match="does not match its hash"):
        tx.logged(events)


def test_export_a_run(tmp_path):
    events, _, _ = run(True)
    t = tmp_path / "traces"; t.mkdir()
    (t / "agent_1_triticum_aestivum_card.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (t / "agent_1_triticum_aestivum_card.prompt.txt").write_text("BRIEF")
    (t / "check_1_triticum_aestivum_card.txt").write_text("independent check\nverdict: PASS\n")
    out = tmp_path / "x.jsonl"
    with open(out, "w") as f:
        rows = tx.export(tmp_path, f)
    assert rows[0]["mode"] == "exact" and rows[0]["segments"] == 2 and rows[0]["targets"] == 8
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(recs) == 2 and recs[0]["tools"] == [{"t": 1}] and recs[0]["meta"]["checks"] == {"card": "PASS"}
    (t / "agent_1_triticum_aestivum_card.prompt.txt").write_text("OTHER")
    assert tx.export(tmp_path, None)[0]["mode"] == "mismatch"                    # not the session's prompt
