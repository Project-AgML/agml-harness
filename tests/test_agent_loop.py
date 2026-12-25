import pytest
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
    assert res["usage"] == {"prompt_tokens": 2000, "completion_tokens": 20, "cached_tokens": 1000, "cost_usd": 0.0}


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


def test_reasoning_goes_back_when_asked():
    """DeepSeek's thinking mode answers 400 unless every assistant message carries its reasoning_content."""
    r1 = reply(calls=[("kb_search", '{"query": "x"}')]); r1.choices[0].message.reasoning = "THINK"
    seen, events = [], []
    it = iter([r1, reply("done")])

    async def complete(messages, tools):
        seen.append(list(messages)); return next(it)

    async def call_tool(n, a):
        return "{}"
    asyncio.run(Session(complete, call_tool, [], Limits(), events.append, reasoning_back=True).run("BRIEF"))
    assert seen[1][1]["role"] == "assistant" and seen[1][1]["reasoning_content"] == "THINK"
    _, _, _, plain = run([r1, reply("done")])                     # off by default (vLLM, as before)
    assert "reasoning_content" not in plain[1][0][1]


def test_deepseek_cache_hits_cost_and_budget():
    """DeepSeek reports cached input as usage.prompt_cache_hit_tokens; each call is priced; the session stops
    cleanly before a call once the budget is spent."""
    def ds(calls=(), text=None):
        r = reply(text, calls); r.usage = NS(prompt_tokens=1_000_000, completion_tokens=100_000,
                                             prompt_cache_hit_tokens=900_000)
        return r
    lim = Limits(context_cap=10**9, budget=0.5, prices=(0.003, 0.15, 0.6))
    replies = [ds([("kb_search", f'{{"query": "q{i}"}}')]) for i in range(10)]
    res, events, calls, _ = run(replies, limits=lim)
    first = next(e for e in events if e["type"] == "assistant")["usage"]
    assert first["cached_tokens"] == 900_000 and first["cost_usd"] == pytest.approx(0.0027 + 0.015 + 0.06)
    assert res["stop"] == "budget" and len(calls) == 7 and res["usage"]["cost_usd"] >= 0.5


def test_no_images_for_a_text_only_model():
    tool = lambda n, a: ("{\"ok\": true}", [("image/png", "QUJD")])
    seen, events = [], []
    it = iter([reply(calls=[("plant_render", "{}")]), reply("done")])

    async def complete(messages, tools):
        seen.append(list(messages)); return next(it)

    async def call_tool(n, a):
        return tool(n, a)
    asyncio.run(Session(complete, call_tool, [], Limits(), events.append, images=False).run("BRIEF"))
    msgs = seen[1]
    assert msgs[-1]["role"] == "tool" and "1 image(s) not shown: this model reads text only" in msgs[-1]["content"]
    assert not any(isinstance(m["content"], list) for m in msgs)
    assert next(e for e in events if e["type"] == "tool")["images"]            # the trace still keeps it


def _session_reminders(replies, limits, milestones):
    seen, events = [], []
    it = iter(replies)

    async def complete(messages, tools):
        seen.append(list(messages)); return next(it)

    async def call_tool(name, args):
        return json.dumps({"ok": True})

    res = asyncio.run(Session(complete, call_tool, [], limits, events.append, milestones=milestones).run("BRIEF"))
    return res, events, seen


def test_reminds_every_n_turns_of_milestones_not_reached():
    replies = [reply(calls=[("helios_source_read", f'{{"i": {i}}}')]) for i in range(4)] + \
              [reply(calls=[("plant_try", "{}")])] + [reply(calls=[("file_read", f'{{"i": {i}}}')]) for i in range(5)]
    res, events, seen = _session_reminders(replies, Limits(max_turns=10, remind_every=2),
                                           ["plant_try", "library_build|library_refresh"])
    notes = [e for e in events if e["type"] == "reminder"]
    assert [n["turn"] for n in notes] == [2, 4, 6, 8]            # not at turn 10: the last turn, nothing follows
    assert notes[0]["missing"] == ["plant_try", "library_build|library_refresh"]
    assert notes[2]["missing"] == ["library_build|library_refresh"]   # plant_try called at turn 5
    text = seen[2][-1]["content"]                                 # the reminder is the last message before turn 3
    assert seen[2][-1]["role"] == "user" and "Turn 2 of 10 (8 left)" in text and "Not called yet: plant_try" in text


def test_no_reminder_once_every_milestone_is_called():
    replies = [reply(calls=[("library_refresh", "{}")]), reply(calls=[("library_check", "{}")]),
               reply(calls=[("file_read", '{"a": 1}')]), reply(calls=[("file_read", '{"a": 2}')]), reply("done")]
    res, events, _ = _session_reminders(replies, Limits(remind_every=2), ["library_build|library_refresh", "library_check"])
    assert res["stop"] == "done" and not [e for e in events if e["type"] == "reminder"]


def test_no_reminders_without_milestones_or_interval():
    replies = [reply(calls=[("a", f'{{"i": {i}}}')]) for i in range(4)] + [reply("done")]
    for limits, ms in ((Limits(remind_every=1), []), (Limits(), ["plant_try"])):
        _, events, _ = _session_reminders(replies, limits, ms)
        assert not [e for e in events if e["type"] == "reminder"]


def test_reminder_is_in_the_exact_trace():
    from agml_agent.trace_export import logged, segments
    replies = [reply(calls=[("a", '{"i": 1}')]), reply(calls=[("a", '{"i": 2}')]), reply("done")]
    _, events, _ = _session_reminders(replies, Limits(remind_every=1), ["plant_try"])
    conv = segments(logged(events))[0]["messages"]                  # rebuilt from the trace, checked against hashes
    notes = [m["content"] for m in conv if m["role"] == "user" and str(m["content"]).startswith("Turn ")]
    assert len(notes) == 2 and "Not called yet: plant_try" in notes[0]


def test_server_params_give_the_reviewer_key_only_to_the_reviewer_server(monkeypatch):
    from agml_agent.agent_loop import server_params
    monkeypatch.setenv("REVIEWER_API_KEY", "sk-test")
    monkeypatch.setenv("OPEN_AGENT_KEY", "sk-agent")
    conf = {"agml": {"command": "uv", "args": ["a"], "env": {"AGML_RUN_DIR": "runs/r"}},
            "reviewer": {"command": "uv", "args": ["b"], "env": {"AGML_RUN_DIR": "runs/r"}}}
    p = server_params(conf, "builder")
    assert set(p) == {"agml", "reviewer"}
    assert "REVIEWER_API_KEY" not in p["agml"].env and "OPEN_AGENT_KEY" not in p["agml"].env
    assert p["reviewer"].env["REVIEWER_API_KEY"] == "sk-test" and "OPEN_AGENT_KEY" not in p["reviewer"].env
    assert p["agml"].env["AGML_ROLE"] == "builder" and p["agml"].env["AGML_RUN_DIR"] == "runs/r"
    only = server_params(conf, "reader", ["agml"])
    assert set(only) == {"agml"} and only["agml"].env["AGML_ROLE"] == "reader"


def test_a_call_that_fails_in_transit_is_tried_again_and_others_are_not():
    """19 Dec: a grow session died after 73 minutes on one APIConnectionError. Transient failures are retried after
    a wait (logged); a bad request is raised at once; the last transient failure is raised when the waits run out."""
    import asyncio
    import httpx
    import openai
    from agml_agent import agent_loop as al
    req = httpx.Request("POST", "https://x")
    logged, slept = [], []

    async def nosleep(s):
        slept.append(s)

    calls = {"n": 0}
    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise openai.APIConnectionError(request=req)
        return "ok"
    assert asyncio.run(al.with_retries(flaky, log=logged.append, waits=(1, 2, 3), sleep=nosleep)) == "ok"
    assert slept == [1, 2] and [e["type"] for e in logged] == ["retry", "retry"]

    async def bad():
        raise openai.BadRequestError("no", response=httpx.Response(400, request=req), body=None)
    slept.clear()
    try:
        asyncio.run(al.with_retries(bad, waits=(1,), sleep=nosleep))
        raise AssertionError("a bad request was retried")
    except openai.BadRequestError:
        assert slept == []

    async def down():
        raise openai.APIConnectionError(request=req)
    try:
        asyncio.run(al.with_retries(down, waits=(1, 1), sleep=nosleep))
        raise AssertionError("no error after the waits")
    except openai.APIConnectionError:
        pass


def _carried(replies, carry, limits=Limits()):
    seen, events = [], []
    it = iter(replies)

    async def complete(messages, tools):
        seen.append(list(messages)); return next(it)

    async def call_tool(name, args):
        return json.dumps({"ok": True})

    ses = Session(complete, call_tool, [], limits, events.append)
    res = asyncio.run(ses.run("ROUND 2", carry))
    return res, events, seen, ses


def test_a_session_goes_on_from_the_agents_previous_conversation():
    """25 Dec: the conversation is carried from round to round; the new instruction is a new message."""
    carry = [{"role": "user", "content": "BRIEF"}, {"role": "assistant", "content": "round 1 done"}]
    res, events, seen, ses = _carried([reply("done")], carry)
    assert seen[0][:2] == carry and seen[0][2]["content"].endswith("ROUND 2") and "new session" in seen[0][2]["content"]
    assert {"type": "carry", "messages": 2} in events
    assert ses.messages[-1]["content"] == "done"                          # what --carry-out writes


def test_a_carried_conversation_keeps_the_brief_and_this_rounds_instruction_through_a_compaction():
    carry = [{"role": "user", "content": "BRIEF"}, {"role": "assistant", "content": "round 1 done"}]
    res, events, seen, _ = _carried([reply(calls=[("a", "{}")], prompt=200), reply("summary"), reply("done")],
                                    carry, Limits(context_cap=100))
    msgs = seen[2]
    assert msgs[0]["content"] == "BRIEF" and "summary" in msgs[1]["content"] and msgs[2]["content"].endswith("ROUND 2")
    assert len(msgs) == 3


def test_a_carried_conversation_never_ends_on_tool_calls_without_results():
    from agml_agent.agent_loop import carry_clean
    done = [{"role": "user", "content": "BRIEF"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c0"}]},
            {"role": "tool", "tool_call_id": "c0", "content": "ok"}]
    cut = done + [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}, {"id": "c2"}]},
                  {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    assert carry_clean(done) == done and carry_clean(cut) == done and carry_clean([]) == []
