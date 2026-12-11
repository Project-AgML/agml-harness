import asyncio
import json
from types import SimpleNamespace as NS

from agml_agent.agent_loop import Limits, Session, TOOL_RESULT_MAX


def reply(text=None, calls=(), prompt=1000, finish=None):
    tc = [NS(id=f"c{i}", function=NS(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
    return NS(choices=[NS(finish_reason=finish, message=NS(content=text, tool_calls=tc or None))],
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


def test_collect_assembles_a_streamed_reply():
    from agml_agent.agent_loop import collect

    def ch(content=None, tcs=None, usage=None):
        return NS(choices=[NS(delta=NS(content=content, tool_calls=tcs))] if content or tcs else [], usage=usage)

    tc = lambda i, id=None, name=None, args=None: NS(index=i, id=id, function=NS(name=name, arguments=args))
    chunks = [ch("Look"), ch("ing"), ch(tcs=[tc(0, "x1", "kb_search", '{"query": ')]), ch(tcs=[tc(0, args='"wheat"}')]),
              ch(tcs=[tc(1, "x2", "kb_read", "{}")]), ch(usage=NS(prompt_tokens=5, completion_tokens=3))]

    async def stream():
        for c in chunks:
            yield c

    r = asyncio.run(collect(stream()))
    m = r.choices[0].message
    assert m.content == "Looking" and r.usage.prompt_tokens == 5
    assert [(c.id, c.function.name, c.function.arguments) for c in m.tool_calls] == \
        [("x1", "kb_search", '{"query": "wheat"}'), ("x2", "kb_read", "{}")]


def test_cut_off_reply_is_not_the_end():
    res, events, calls, seen = run([reply(calls=[("a", "{}")]), reply(None, finish="length"), reply("done")])
    assert res["stop"] == "done" and res["num_turns"] == 3
    assert "length limit" in seen[2][0][-1]["content"]


def test_repeated_cut_offs_stop():
    res, *_ = run([reply(None, finish="length")] * 5, Limits(cutoff_stop=2))
    assert res["stop"] == "cut_off" and res["num_turns"] == 2


def test_trace_holds_the_full_conversation():
    _, events, _, _ = run([reply(calls=[("kb_read", '{"url": "u"}')]), reply("done")], tool=lambda n, a: "RESULT")
    tool = next(e for e in events if e["type"] == "tool")
    assert tool["content"] == "RESULT" and tool["arguments"] == {"url": "u"} and tool["id"] == "c0"


def test_text_tool_call_after_parsed_ones_is_asked_again():
    slip = '<tool_call>\n<function=run_info>\n</function>\n</function>\n</tool_call>'
    res, events, calls, seen = run([reply(calls=[("file_list", "{}")]), reply(slip),
                                    reply(calls=[("run_info", "{}")]), reply("done")])
    assert res["stop"] == "done" and [c[0] for c in calls] == ["file_list", "run_info"]
    assert "wrote a tool call as text" in seen[2][0][-1]["content"]


def test_repeated_text_tool_calls_stop_as_malformed():
    slip = "<function=run_info></function>"
    res, *_ = run([reply(calls=[("file_list", "{}")])] + [reply(slip)] * 5, Limits(malformed_stop=3))
    assert res["stop"] == "malformed"


def test_images_reach_the_model_as_images():
    # a render comes back as an image: the tool message says so, and the image follows as an image part of one user
    # message after all the turn's tool results (never base64 text in the tool message)
    tool = lambda n, a: ("{\"ok\": true}", [("image/png", "QUJD")]) if n == "plant_render" else "TEXT"
    res, events, _, seen = run([reply(calls=[("plant_render", '{"plant": 1}'), ("kb_read", '{"url": "u"}')]),
                                reply("done")], tool=tool)
    msgs = seen[1][0]
    assert [m["role"] for m in msgs[-3:]] == ["tool", "tool", "user"]
    assert msgs[-3]["content"] == '{"ok": true}\n[image 1: shown in the next message]' and "QUJD" not in msgs[-3]["content"]
    assert msgs[-1]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    logged = next(e for e in events if e["type"] == "tool" and e["name"] == "plant_render")
    assert logged["images"] == [{"mime": "image/png", "data": "QUJD"}]      # the trace keeps the image
    assert res["stop"] == "done"


def test_mcp_image_blocks_are_not_text():
    from agml_agent.agent_loop import _result_parts
    r = NS(content=[NS(type="text", text="caption"), NS(type="image", mimeType="image/png", data="QUJD")])
    assert _result_parts(r) == ("caption", [("image/png", "QUJD")])
    assert _result_parts(NS(content=[NS(type="image", mimeType="image/png", data="QUJD")]))[0] == "(image)"


def test_result_parts_real_mcp_image():
    """The installed mcp library's own ImageContent (its field is mime_type, not mimeType)."""
    import mcp.types as t
    from agml_agent.agent_loop import _result_parts
    r = NS(content=[t.TextContent(type="text", text="caption"), t.ImageContent(type="image", data="QUJD", mimeType="image/jpeg")])
    assert _result_parts(r) == ("caption", [("image/jpeg", "QUJD")])
