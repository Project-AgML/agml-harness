import asyncio
import json
from types import SimpleNamespace as NS

from agml_agent.agent_loop import Limits, Session, TOOL_RESULT_MAX


def reply(text=None, calls=(), prompt=1000):
    tc = [NS(id=f"c{i}", function=NS(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
    return NS(choices=[NS(message=NS(content=text, tool_calls=tc or None))],
              usage=NS(prompt_tokens=prompt, completion_tokens=10, prompt_tokens_details=NS(cached_tokens=prompt // 2)))


def run(replies, limits=Limits(), tool=lambda n, a: json.dumps({"ok": True})):
    seen, events, calls = [], [], []
    it = iter(replies)

    async def complete(messages, tools):
        seen.append((list(messages), tools)); return next(it)

    async def call_tool(name, args):
        calls.append((name, args)); return tool(name, args)

    res = asyncio.run(Session(complete, call_tool, [{"t": 1}], limits, events.append).run("BRIEF"))
    return res, events, calls, seen


def test_runs_tools_then_finishes():
    res, events, calls, seen = run([reply(calls=[("kb_search", '{"query": "banana"}')]), reply("done")])
    assert res["stop"] == "done" and res["num_turns"] == 2 and res["result"] == "done"
    assert calls == [("kb_search", {"query": "banana"})]
    assert seen[1][0][-1] == {"role": "tool", "tool_call_id": "c0", "content": '{"ok": true}'}
    assert res["usage"] == {"prompt_tokens": 2000, "completion_tokens": 20, "cached_tokens": 1000}


def test_compacts_at_the_cap():
    res, events, _, seen = run([reply(calls=[("a", "{}")], prompt=200), reply("summary"), reply("done")],
                               Limits(context_cap=100))
    assert [e["type"] for e in events].count("compact") == 1
    assert seen[1][1] is None                                       # the summary request has no tools
    msgs = seen[2][0]
    assert msgs[0]["content"] == "BRIEF" and "summary" in msgs[1]["content"] and len(msgs) == 2


def test_stops_at_max_turns():
    res, *_ = run([reply(calls=[("a", f'{{"i": {i}}}')]) for i in range(5)], Limits(max_turns=3))
    assert res["stop"] == "max_turns" and res["num_turns"] == 3


def test_stops_when_repeating():
    res, *_ = run([reply(calls=[("a", '{"x": 1}')])] * 5, Limits(repeat_stop=3))
    assert res["stop"] == "repeating" and res["num_turns"] == 3


def test_malformed_arguments_are_reported_then_stop():
    res, events, calls, seen = run([reply(calls=[("a", "{bad")])] * 5, Limits(malformed_stop=2))
    assert res["stop"] == "malformed" and calls == []
    assert "not valid JSON" in seen[1][0][-1]["content"]


def test_tool_call_as_text_means_missing_parser():
    res, events, *_ = run([reply('<tool_call>{"name": "a", "arguments": {}}</tool_call>')])
    assert res["stop"] == "tool_parser" and "tool-call-parser" in events[-2]["error"]


def test_long_tool_results_are_cut():
    _, _, _, seen = run([reply(calls=[("a", "{}")]), reply("done")], tool=lambda n, a: "x" * (TOOL_RESULT_MAX + 5))
    assert seen[1][0][-1]["content"].endswith("ask for less]")


def test_deadline():
    res, *_ = run([reply("never")], Limits(deadline=1.0))
    assert res["stop"] == "deadline" and res["num_turns"] == 0
