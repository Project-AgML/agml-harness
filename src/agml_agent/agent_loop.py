"""
agent_loop.py: run one agent session with an open model (any OpenAI-compatible server, e.g. vLLM) against the
agml-agent MCP server, the way scripts/mcp_run/launch.sh runs Claude Code. Same MCP config (so the same run folder,
path confinement and traces/mcp.jsonl), same brief; only the model and this loop differ.

    agml-agent-loop --base-url http://HOST:8000/v1 --model Qwen/Qwen3.6-35B-A3B \\
        --mcp-config runs/<id>/traces/mcp_config.json --prompt-file prompt.txt --out runs/<id>/traces/x.jsonl

Limits, so a stuck model cannot spend GPU hours:
- --max-turns: model calls per session;
- --deadline: wall clock (unix seconds); the session stops cleanly before it;
- --context-cap: when a request's prompt reaches it, the model writes a summary of its progress and the session
  restarts from the brief plus that summary (like Claude Code's autocompact);
- the same tool call with the same arguments N times in a row, or N malformed replies in a row, ends the session.

The trace (--out) is JSON lines: one "assistant" event per model call (usage, text, tool calls), one "tool" event
per call (name, ms, result size), "compact" events, and a final "result" (turns, minutes, token totals, why it
stopped). The OPEN_AGENT_KEY env var is sent as the server's API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

SUMMARY_REQUEST = (
    "Your context is full and will be cleared. Write a summary for yourself to continue from: what is done (files "
    "written, cards validated, jobs and their results), what you learned (sources, numbers, problems), and the next "
    "steps. Be specific: paths, trait names, values. Do not call tools.")
TOOL_RESULT_MAX = 20000          # characters of one tool result kept in the context
TEXT_CALL = ("Your last reply wrote a tool call as text, so it was not run. Call the tool again with the "
             "tool-calling format (no XML or JSON in the reply text).")
IMAGES_NOTE = "The images returned by the tool calls above, in order:"
CUT_OFF = ("Your last reply hit the length limit while you were still thinking, so nothing was done. Think less "
           "and act: make the next tool call now, or give your final summary if the task is finished.")


@dataclass
class Limits:
    max_turns: int = 300
    deadline: float | None = None
    context_cap: int = 100000
    repeat_stop: int = 4
    malformed_stop: int = 4
    cutoff_stop: int = 3          # replies cut off at max_tokens with nothing done, in a row


@dataclass
class Session:
    """complete(messages, tools) -> an OpenAI chat completion; call_tool(name, args) -> result text, or
    (text, images) with images a list of (mime type, base64 data): a tool message carries text only, so images go to
    the model as image parts of one user message after the turn's tool results."""
    complete: Callable[[list, list | None], Awaitable]
    call_tool: Callable[[str, dict], Awaitable[str | tuple[str, list]]]
    tools: list
    limits: Limits
    log: Callable[[dict], None]
    totals: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0})

    def _usage(self, resp) -> dict:
        u = getattr(resp, "usage", None)
        if u is None:
            return {}
        d = {"prompt_tokens": u.prompt_tokens or 0, "completion_tokens": u.completion_tokens or 0}
        det = getattr(u, "prompt_tokens_details", None)
        d["cached_tokens"] = (getattr(det, "cached_tokens", 0) or 0) if det else 0
        for k in self.totals:
            self.totals[k] += d.get(k, 0)
        return d

    async def _compact(self, prompt: str, messages: list) -> list:
        resp = await self.complete(messages + [{"role": "user", "content": SUMMARY_REQUEST}], None)
        summary = resp.choices[0].message.content or ""
        self.log({"type": "compact", "usage": self._usage(resp), "summary": summary})
        return [{"role": "user", "content": prompt},
                {"role": "user", "content": "Summary of your work so far (your context was cleared):\n\n" + summary}]

    async def run(self, prompt: str) -> dict:
        t0, turns, last_call, repeats, malformed, cutoffs = time.time(), 0, None, 0, 0, 0
        structured, text_calls = False, 0   # a parsed tool call seen yet; tool calls written as text in a row
        messages = [{"role": "user", "content": prompt}]
        stop, final = None, ""
        while stop is None:
            if turns >= self.limits.max_turns:
                stop = "max_turns"; break
            if self.limits.deadline and time.time() > self.limits.deadline:
                stop = "deadline"; break
            try:
                resp = await self.complete(messages, self.tools)
            except Exception as e:                                   # server down, context overflow, ...
                self.log({"type": "error", "error": str(e)[:2000]})
                stop = "model_error"; break
            turns += 1
            usage = self._usage(resp)
            msg = resp.choices[0].message
            calls = list(msg.tool_calls or [])
            finish = getattr(resp.choices[0], "finish_reason", None)
            self.log({"type": "assistant", "turn": turns, "usage": usage, "finish": finish, "text": msg.content,
                      "reasoning": getattr(msg, "reasoning", None),
                      "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments} for c in calls]})
            if not calls and (finish == "length" or not (msg.content or "").strip()):
                # cut off (usually mid-thinking) or empty: not an answer; nudge it to act (thinking is not resent)
                cutoffs += 1
                if cutoffs >= self.limits.cutoff_stop:
                    stop = "cut_off"; break
                if msg.content:
                    messages.append({"role": "assistant", "content": msg.content})
                messages.append({"role": "user", "content": CUT_OFF})
                continue
            cutoffs = 0
            if not calls:
                text = msg.content or ""
                if "<tool_call>" in text or "<function=" in text or '"name":' in text and '"arguments"' in text:
                    if not structured:
                        # never a parsed call in this session: the server was started without its tool-call parser
                        self.log({"type": "error", "error": "tool call returned as text: start vLLM with "
                                  "--enable-auto-tool-choice --tool-call-parser for this model"})
                        stop = "tool_parser"; break
                    # the parser works (earlier calls were parsed): a malformed call this time; ask again
                    text_calls += 1
                    self.log({"type": "error", "error": "tool call returned as text (malformed); asked again"})
                    if text_calls >= self.limits.malformed_stop:
                        stop = "malformed"; break
                    messages.append({"role": "assistant", "content": text})
                    messages.append({"role": "user", "content": TEXT_CALL})
                    continue
                final, stop = text, "done"; break
            structured, text_calls = True, 0
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name,
                                                          "arguments": c.function.arguments}} for c in calls]})
            bad, images = 0, []
            for c in calls:
                key = (c.function.name, c.function.arguments)
                repeats = repeats + 1 if key == last_call else 1
                last_call = key
                try:
                    args = json.loads(c.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                except ValueError as e:
                    bad += 1
                    text = json.dumps({"error": f"arguments are not valid JSON ({e}); send a JSON object"})
                    self.log({"type": "tool", "name": c.function.name, "id": c.id, "ms": 0, "chars": len(text),
                              "error": True, "content": text})
                else:
                    s = time.time()
                    imgs = []
                    try:
                        out = await self.call_tool(c.function.name, args)
                        text, imgs = (out, []) if isinstance(out, str) else out
                    except Exception as e:
                        text = json.dumps({"error": str(e)[:2000]})
                    if imgs:
                        n = len(images)
                        text += "".join(f"\n[image {n + i + 1}: shown in the next message]" for i in range(len(imgs)))
                        images += imgs
                    full = len(text)
                    if len(text) > TOOL_RESULT_MAX:
                        text = text[:TOOL_RESULT_MAX] + f"\n[cut: {len(text)} characters; ask for less]"
                    # the result exactly as the model saw it, so the trace is a complete conversation (training data)
                    self.log({"type": "tool", "name": c.function.name, "id": c.id, "arguments": args,
                              "ms": round((time.time() - s) * 1000), "chars": full, "content": text,
                              **({"images": [{"mime": m, "data": d} for m, d in imgs]} if imgs else {})})
                messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
            if images:
                messages.append({"role": "user", "content": [{"type": "text", "text": IMAGES_NOTE}] + [
                    {"type": "image_url", "image_url": {"url": f"data:{m};base64,{d}"}} for m, d in images]})
            malformed = malformed + 1 if bad == len(calls) else 0
            if repeats >= self.limits.repeat_stop:
                stop = "repeating"; break
            if malformed >= self.limits.malformed_stop:
                stop = "malformed"; break
            if usage.get("prompt_tokens", 0) >= self.limits.context_cap:
                messages = await self._compact(prompt, messages)
        result = {"type": "result", "stop": stop, "num_turns": turns, "duration_ms": round((time.time() - t0) * 1000),
                  "usage": dict(self.totals), "result": final}
        self.log(result)
        return result


async def collect(stream):
    """A streamed chat completion, assembled into the shape of a non-streamed one (choices[0].message, usage)."""
    from types import SimpleNamespace as NS
    text, think, calls, usage, finish = [], [], {}, None, None
    async for chunk in stream:
        usage = getattr(chunk, "usage", None) or usage
        for ch in chunk.choices or []:
            d = ch.delta
            finish = getattr(ch, "finish_reason", None) or finish
            extra = getattr(d, "model_extra", None) or {}
            r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None) or \
                extra.get("reasoning_content") or extra.get("reasoning")
            if r:
                think.append(r)
            if getattr(d, "content", None):
                text.append(d.content)
            for tc in getattr(d, "tool_calls", None) or []:
                c = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
                c["id"] = tc.id or c["id"]
                if tc.function:
                    c["name"] += tc.function.name or ""
                    c["arguments"] += tc.function.arguments or ""
    tool_calls = [NS(id=c["id"] or f"call_{i}", function=NS(name=c["name"], arguments=c["arguments"]))
                  for i, c in sorted(calls.items())]
    return NS(choices=[NS(finish_reason=finish, message=NS(content="".join(text) or None, tool_calls=tool_calls or None,
                                                         reasoning="".join(think) or None))], usage=usage)


def _result_parts(result) -> tuple[str, list]:
    """An MCP tool result as (text, images): image blocks become (mime type, base64 data), never text (an image
    written out as base64 text is unreadable to the model and fills its context)."""
    parts, images = [], []
    for b in result.content:
        if getattr(b, "type", None) == "image":
            images.append((getattr(b, "mime_type", None) or getattr(b, "mimeType", None) or "image/png", b.data))
        else:
            parts.append(getattr(b, "text", None) or str(b))
    return ("\n".join(parts) if parts else "(image)" if images else "(empty result)"), images


async def _main(a: argparse.Namespace) -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from openai import AsyncOpenAI

    srv = json.loads(Path(a.mcp_config).read_text())["mcpServers"]["agml"]
    params = StdioServerParameters(command=srv["command"], args=srv["args"], env={**os.environ, **srv.get("env", {})})
    client = AsyncOpenAI(base_url=a.base_url, api_key=os.environ.get("OPEN_AGENT_KEY", "none"), timeout=900)
    out = open(a.out, "a")

    def log(ev: dict) -> None:
        out.write(json.dumps({"ts": round(time.time(), 1), **ev}) + "\n"); out.flush()
        if ev["type"] in ("result", "error", "compact"):
            print(json.dumps({k: v for k, v in ev.items() if k not in ("result", "summary")}), file=sys.stderr)

    async with stdio_client(params) as (r, w), ClientSession(r, w) as mcp:
        await mcp.initialize()
        tools = [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                   "parameters": t.input_schema}}
                 for t in (await mcp.list_tools()).tools]

        async def complete(messages, tools_):
            # streamed, so a long reply keeps the connection busy (RunPod's proxy drops idle requests at ~100 s)
            kw = {"tools": tools_} if tools_ else {}
            stream = await client.chat.completions.create(model=a.model, messages=messages, max_tokens=a.max_tokens,
                                                          stream=True, stream_options={"include_usage": True}, **kw)
            return await collect(stream)

        async def call_tool(name, args):
            return _result_parts(await mcp.call_tool(name, args))

        log({"type": "start", "model": a.model, "base_url": a.base_url, "tools": len(tools),
             "limits": vars(Limits(a.max_turns, a.deadline, a.context_cap))})
        res = await Session(complete, call_tool, tools, Limits(a.max_turns, a.deadline, a.context_cap), log).run(
            Path(a.prompt_file).read_text())
    out.close()
    return 0 if res["stop"] == "done" else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--mcp-config", required=True)
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-turns", type=int, default=300)
    p.add_argument("--max-tokens", type=int, default=16384, help="per reply, thinking included")
    p.add_argument("--context-cap", type=int, default=100000)
    p.add_argument("--deadline", type=float, default=None, help="unix seconds")
    sys.exit(asyncio.run(_main(p.parse_args())))


if __name__ == "__main__":
    main()
