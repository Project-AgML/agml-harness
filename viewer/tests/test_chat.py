import asyncio
import json
from types import SimpleNamespace as NS

from agml_viewer.chat import (CUT_OFF, READ_ONLY, STOPPED, ClaudeChat, Conversation, OpenAIChat, Result, Tools, cost,
                              load_models)

TOOLS = [{"name": "kb_search", "description": "d", "input_schema": {"type": "object"}}]
CFG = {"model": "m", "max_tokens": 100, "reasoning_back": True, "images": True}


# ------------------------------------------------------------------------------------------------ fake APIs

def chunks(text="", think="", calls=(), finish="stop"):
    """One streamed OpenAI-style reply."""
    d = lambda **k: NS(choices=[NS(delta=NS(**{"content": None, "tool_calls": None, "reasoning_content": None, **k}),
                                   finish_reason=None)], usage=None, model="m")
    out = [d(reasoning_content=think)] if think else []
    out += [d(content=c) for c in text]
    out += [d(tool_calls=[NS(index=i, id=f"c{i}", function=NS(name=n, arguments=a))])
            for i, (n, a) in enumerate(calls)]
    usage = NS(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=NS(cached_tokens=40))
    return out + [NS(choices=[NS(delta=NS(), finish_reason=finish)], usage=usage, model="m")]


class FakeOpenAI:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.sent.append(json.loads(json.dumps(kw["messages"])))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        async def stream():
            for c in reply:
                yield c
        return stream()


class Block(NS):
    def to_dict(self, mode="json"):
        return dict(vars(self))


def claude_reply(*blocks, stop="end_turn", details=None):
    return NS(content=[Block(**b) for b in blocks], stop_reason=stop, stop_details=details, model="m",
              usage=NS(input_tokens=10, cache_read_input_tokens=80, cache_creation_input_tokens=10, output_tokens=5))


class FakeClaude:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []
        self.beta = NS(messages=NS(stream=self.stream))

    def stream(self, **kw):
        self.sent.append({**kw, "messages": list(kw["messages"])})
        reply = self.replies.pop(0)

        class S:
            async def __aenter__(s): return s
            async def __aexit__(s, *a): return False

            async def __aiter__(s):
                for b in reply.content:
                    if b.type == "text":
                        yield NS(type="content_block_delta", delta=NS(type="text_delta", text=b.text))

            async def get_final_message(s): return reply
        return S()


def talk(provider_class, client, *texts, tool=None, cfg=CFG, **kw):
    events, log, ran = [], [], []

    async def call_tool(name, args):
        ran.append((name, args))
        return await tool(name, args) if tool else Result('{"ok": true}')

    async def go():
        c = Conversation(provider_class(cfg, "SYS", TOOLS, log.append, client), call_tool, events.append, **kw)
        for t in texts:
            await c.send(t)
        return c

    return asyncio.run(go()), events, log, ran


def kinds(events):
    return [e["kind"] for e in events]


# ---------------------------------------------------------------------------------------------- OpenAI style

def test_tool_call_then_answer_then_second_message():
    api = FakeOpenAI(chunks(think="hm", calls=[("kb_search", '{"query": "rust"}')], finish="tool_calls"),
                     chunks("Yes"), chunks("Again"))
    c, events, log, ran = talk(OpenAIChat, api, "q1", "q2", prices=[0.0, 1.0, 10.0])
    assert ran == [("kb_search", {"query": "rust"})]
    assert kinds(events) == ["think", "tool", "tool_done", "text", "text", "text", "done"] + ["text"] * 5 + ["done"]
    assert [m["role"] for m in api.sent[-1]] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert api.sent[-1][2]["reasoning_content"] == "hm"
    assert c.usage == {"prompt": 300, "cached": 120, "output": 30}
    assert abs(c.cost - 3 * (60 * 1.0 + 10 * 10.0) / 1e6) < 1e-12
    assert [e["message"] for e in log] == c.provider.messages        # the log is the whole history


def test_history_is_append_only():
    api = FakeOpenAI(chunks(calls=[("kb_search", "{}")]), chunks("a"), chunks("b"))
    talk(OpenAIChat, api, "q1", "q2")
    for before, after in zip(api.sent, api.sent[1:]):
        assert after[:len(before)] == before


def test_bad_arguments_and_cut_off_calls_are_not_run():
    api = FakeOpenAI(chunks(calls=[("kb_search", '{"query": ')]), chunks(calls=[("kb_search", "{}")], finish="length"),
                     chunks("ok"))
    _, events, _, ran = talk(OpenAIChat, api, "q")
    assert ran == []
    results = [m["content"] for m in api.sent[-1] if m["role"] == "tool"]
    assert "not a JSON object" in results[0] and results[1] == CUT_OFF


def test_images_go_in_a_user_message_or_are_named():
    async def tool(n, a): return Result("r", [("image/png", "QUJD")])
    api = FakeOpenAI(chunks(calls=[("kb_search", "{}")]), chunks("ok"))
    talk(OpenAIChat, api, "q", tool=tool)
    assert api.sent[-1][-1]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD"
    api = FakeOpenAI(chunks(calls=[("kb_search", "{}")]), chunks("ok"))
    talk(OpenAIChat, api, "q", tool=tool, cfg={**CFG, "images": False})
    assert "1 image(s) not shown" in api.sent[-1][-1]["content"]


def test_tool_failure_and_api_error_are_reported():
    async def tool(n, a): raise RuntimeError("server gone")
    api = FakeOpenAI(chunks(calls=[("kb_search", "{}")]), ValueError("boom"))
    _, events, _, _ = talk(OpenAIChat, api, "q", tool=tool)
    assert next(e for e in events if e["kind"] == "tool_done")["ok"] is False
    assert kinds(events)[-2:] == ["error", "done"] and "boom" in events[-2]["text"]


def test_ok_false_shows_as_failed():
    async def tool(n, a): return Result('{"ok": false, "error": "no page"}')
    _, events, _, _ = talk(OpenAIChat, FakeOpenAI(chunks(calls=[("kb_search", "{}")]), chunks("x")), "q", tool=tool)
    assert next(e for e in events if e["kind"] == "tool_done")["ok"] is False


def test_stops_at_the_step_limit():
    api = FakeOpenAI(*[chunks(calls=[("kb_search", "{}")]) for _ in range(3)])
    _, events, _, ran = talk(OpenAIChat, api, "q", max_calls=3)
    assert len(ran) == 3 and "Paused after 3" in events[-2]["text"]


def test_stopping_midway_leaves_a_history_that_can_go_on():
    api = FakeOpenAI(chunks(calls=[("kb_search", "{}"), ("kb_search", "{}")]), chunks("ok"))

    async def go():
        started = asyncio.Event()

        async def slow(n, a):
            started.set()
            await asyncio.sleep(60)

        c = Conversation(OpenAIChat(CFG, "SYS", TOOLS, lambda e: None, api), slow, lambda e: None)
        task = asyncio.create_task(c.send("q"))
        await started.wait()
        task.cancel()
        await asyncio.wait([task])
        assert task.cancelled()
        await c.send("go on")

    asyncio.run(go())
    tools = [m for m in api.sent[-1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["c0", "c1"] and all(m["content"] == STOPPED for m in tools)


# ---------------------------------------------------------------------------------------------------- Claude

USE = {"type": "tool_use", "id": "t1", "name": "kb_search", "input": {"query": "rust"}}
THINK = {"type": "thinking", "thinking": "", "signature": "s"}


def test_claude_tool_round_keeps_thinking_blocks():
    async def tool(n, a): return Result("r", [("image/png", "QUJD")])
    api = FakeClaude(claude_reply(THINK, USE, stop="tool_use"), claude_reply({"type": "text", "text": "Yes"}))
    c, events, log, ran = talk(ClaudeChat, api, "q", tool=tool)
    assert ran == [("kb_search", {"query": "rust"})]
    user, assistant, results = api.sent[1]["messages"]
    assert [b.type for b in assistant["content"]] == ["thinking", "tool_use"]
    r = results["content"][0]
    assert r["tool_use_id"] == "t1" and r["is_error"] is False and r["content"][1]["source"]["data"] == "QUJD"
    assert c.usage == {"prompt": 200, "cached": 160, "output": 10}
    json.dumps(log)                                                   # everything logged is plain JSON


def test_claude_refusal_runs_nothing_and_is_not_kept():
    api = FakeClaude(claude_reply(USE, stop="refusal", details=NS(explanation=None, category="bio")))
    c, events, _, ran = talk(ClaudeChat, api, "q")
    assert ran == [] and [m["role"] for m in c.provider.messages] == ["user"]
    assert "bio" in next(e for e in events if e["kind"] == "error")["text"]


def test_claude_fallback_drops_the_declined_models_calls():
    api = FakeClaude(claude_reply(THINK, {"type": "text", "text": "a"}, {**USE, "id": "old"}, {"type": "fallback"},
                                  THINK, USE, stop="tool_use"), claude_reply({"type": "text", "text": "ok"}))
    _, _, _, ran = talk(ClaudeChat, api, "q")
    assert len(ran) == 1
    assert [b.type for b in api.sent[1]["messages"][1]["content"]] == ["text", "fallback", "thinking", "tool_use"]


# ------------------------------------------------------------------------------------------- tools and models

class FakeClient:
    def __init__(self, *names):
        self.names, self.called = names, []

    async def list_tools(self):
        return NS(tools=[NS(name=n, description="", input_schema={}) for n in self.names])

    async def call_tool(self, name, args):
        self.called.append(name)
        return NS(content=[NS(type="text", text="x" * 30000)], is_error=False)


def test_only_allowed_tools_are_offered_or_callable():
    agml, viewer = FakeClient("kb_search", "papers_add", "library_batch", "file_write"), FakeClient("clear_view")

    async def go():
        t = Tools()
        await t.add(agml, READ_ONLY)
        await t.add(viewer)
        refused = await t.call("papers_add", {})
        long = await t.call("kb_search", {})
        return t, refused, long

    t, refused, long = asyncio.run(go())
    assert [s["name"] for s in t.specs] == ["kb_search", "clear_view"]
    assert refused.error and agml.called == ["kb_search"] and "[cut: 30000" in long.text


def test_models_file(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-value")
    models = {m["id"]: m for m in load_models()}
    assert set(models) == {"deepseek", "claude", "local"}
    assert models["deepseek"]["missing"] is None and models["local"]["missing"]
    assert "secret-value" not in json.dumps(models)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert "DEEPSEEK_API_KEY" in load_models()[0]["missing"]
    assert cost(None, {"prompt": 1, "cached": 0, "output": 1}) == 0
