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
- --carry-in / --carry-out (25 Dec): the agent's conversation goes on from one session to its next instead of
  starting again: the session writes its messages to --carry-out at the end, and the next session of the same
  agent loads them from --carry-in and adds its own instruction as a new message; only the context cap clears it;
- the same tool call with the same arguments N times in a row, or N malformed replies in a row, ends the session;
- --prices and --budget (an API priced per token, e.g. DeepSeek): each call's cost from its cached, uncached and
  output tokens; the session stops cleanly before a call once it has spent the budget.

Reminders (--remind-every N, --milestones): the steps a session must reach, as tool calls (`plant_try,library_build`;
`a|b` when either will do). Every N turns, while some have not been called yet in this session, the model gets one
user message naming them and the turns left; once all are called it gets none. A model that reads source for its
whole session without building (DeepSeek on wheat and soybean, 14 Dec) is reminded instead of stopped.

API differences: --reasoning-back sends each reply's thinking back as reasoning_content (DeepSeek's thinking mode
answers 400 without it once tools are in use); --no-images keeps tool images out of the context for a model that
reads text only (the tool result says so; the trace still keeps them).

The trace (--out) is JSON lines: a "start" event (model, limits, the full tool definitions), then per model call a
"request" event (the messages added since the previous request, or all of them after a reset, and a hash of the
whole list, so the exact conversation can be rebuilt and checked: agml_agent.trace_export), the "assistant" reply
(usage, text, reasoning, tool calls with ids, the model version served) or a "compact" summary, one "tool" event per
call (name, ms, result as the model saw it), and a final "result" (turns, minutes, token totals, why it stopped).
The OPEN_AGENT_KEY env var is sent as the server's API key.
"""

from __future__ import annotations

import argparse
import contextlib
import asyncio
import hashlib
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
REMINDER = ("Turn {turn} of {max_turns} ({left} left). This session ends with these tool calls: {all}. Not called yet: "
            "{missing}. Make the next of them now; read source or files only to fix what a call shows.")
CUT_OFF = ("Your last reply hit the length limit while you were still thinking, so nothing was done. Think less "
           "and act: make the next tool call now, or give your final summary if the task is finished.")


CARRY_NOTE = "A new session of the same work begins here (your conversation goes on from the last one):\n\n"
ROUND_AGAIN = "This session's instruction, repeated after the clear:\n\n"


def carry_clean(messages: list) -> list:
    """A carried conversation ends on a complete exchange: an assistant reply whose tool calls did not all get a
    result (a session stopped between them) is dropped with what follows, so the next request is valid."""
    out = list(messages)
    for k in range(len(out) - 1, -1, -1):
        m = out[k]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            ids = {c.get("id") for c in m["tool_calls"]}
            got = {x.get("tool_call_id") for x in out[k + 1:] if x.get("role") == "tool"}
            if not ids <= got:
                out = out[:k]
            break
    return out


def messages_sha(messages: list) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


@dataclass
class Limits:
    max_turns: int = 300
    deadline: float | None = None
    context_cap: int = 100000
    repeat_stop: int = 4
    malformed_stop: int = 4
    cutoff_stop: int = 3          # replies cut off at max_tokens with nothing done, in a row
    budget: float | None = None   # USD per session (needs prices)
    prices: tuple | None = None   # USD per million tokens: (cached input, uncached input, output)
    remind_every: int = 0         # turns between reminders of milestones not reached (0: none)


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
    reasoning_back: bool = False
    images: bool = True
    milestones: list = field(default_factory=list)   # tool names a session must call; "a|b": either
    totals: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
                                                  "cost_usd": 0.0})
    _sent: list = field(default_factory=list)

    async def _request(self, messages: list, tools, kind: str):
        """Send messages, logging exactly what is sent: the new tail, or everything when the list was rebuilt."""
        n = len(self._sent)
        reset = not (len(messages) >= n and messages[:n] == self._sent)
        self.log({"type": "request", "kind": kind, "reset": reset, "n": len(messages),
                  "new": list(messages) if reset else messages[n:], "sha": messages_sha(messages)})
        self._sent = list(messages)
        return await self.complete(messages, tools)

    def _usage(self, resp) -> dict:
        u = getattr(resp, "usage", None)
        if u is None:
            return {}
        d = {"prompt_tokens": u.prompt_tokens or 0, "completion_tokens": u.completion_tokens or 0}
        det = getattr(u, "prompt_tokens_details", None)
        extra = getattr(u, "model_extra", None) or {}
        d["cached_tokens"] = ((getattr(det, "cached_tokens", 0) or 0) if det else 0) or \
            getattr(u, "prompt_cache_hit_tokens", 0) or extra.get("prompt_cache_hit_tokens", 0) or 0
        if self.limits.prices:
            hit, miss, out = self.limits.prices
            d["cost_usd"] = round((d["cached_tokens"] * hit + (d["prompt_tokens"] - d["cached_tokens"]) * miss
                                   + d["completion_tokens"] * out) / 1e6, 6)
        for k in self.totals:
            self.totals[k] += d.get(k, 0)
        return d

    async def _compact(self, prompt: str, messages: list, again: str | None = None) -> list:
        resp = await self._request(messages + [{"role": "user", "content": SUMMARY_REQUEST}], None, "compact")
        summary = resp.choices[0].message.content or ""
        self.log({"type": "compact", "usage": self._usage(resp), "summary": summary,
                  "reasoning": getattr(resp.choices[0].message, "reasoning", None),
                  "model": getattr(resp, "model", None)})
        out = [{"role": "user", "content": prompt},
               {"role": "user", "content": "Summary of your work so far (your context was cleared):\n\n" + summary}]
        return out + ([{"role": "user", "content": ROUND_AGAIN + again}] if again else [])

    def _assistant(self, msg, **kw) -> dict:
        m = {"role": "assistant", "content": msg.content or "", **kw}
        if self.reasoning_back:
            m["reasoning_content"] = getattr(msg, "reasoning", None) or ""
        return m

    def missing(self, called: set) -> list:
        return [m for m in self.milestones if not set(m.split("|")) & called]

    def reminder(self, turns: int, called: set) -> str | None:
        every, missing = self.limits.remind_every, self.missing(called)
        if not every or not missing or turns % every or turns >= self.limits.max_turns:
            return None
        return REMINDER.format(turn=turns, max_turns=self.limits.max_turns, left=self.limits.max_turns - turns,
                               all=", ".join(self.milestones), missing=", ".join(missing))

    async def run(self, prompt: str, carry: list | None = None) -> dict:
        """carry: the agent's conversation from its previous session (--carry-in); this session's prompt is added
        to it as a new message, and the first message (the brief of the session that began it) stays the one a
        compaction keeps."""
        called = set()                      # tools called in this session (for the reminders)
        t0, turns, last_call, repeats, malformed, cutoffs = time.time(), 0, None, 0, 0, 0
        structured, text_calls = False, 0   # a parsed tool call seen yet; tool calls written as text in a row
        carry = carry_clean(carry or [])
        if carry:
            base, again = carry[0]["content"], prompt
            messages = carry + [{"role": "user", "content": CARRY_NOTE + prompt}]
            self.log({"type": "carry", "messages": len(carry)})
        else:
            base, again = prompt, None
            messages = [{"role": "user", "content": prompt}]
        self.messages = messages
        stop, final = None, ""
        while stop is None:
            if turns >= self.limits.max_turns:
                stop = "max_turns"; break
            if self.limits.deadline and time.time() > self.limits.deadline:
                stop = "deadline"; break
            if self.limits.budget is not None and self.totals["cost_usd"] >= self.limits.budget:
                stop = "budget"; break
            try:
                resp = await self._request(messages, self.tools, "turn")
            except Exception as e:                                   # server down, context overflow, ...
                self.log({"type": "error", "error": str(e)[:2000]})
                stop = "model_error"; break
            turns += 1
            usage = self._usage(resp)
            msg = resp.choices[0].message
            calls = list(msg.tool_calls or [])
            finish = getattr(resp.choices[0], "finish_reason", None)
            self.log({"type": "assistant", "turn": turns, "usage": usage, "finish": finish, "text": msg.content,
                      "reasoning": getattr(msg, "reasoning", None), "model": getattr(resp, "model", None),
                      "tool_calls": [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                                     for c in calls]})
            if not calls and (finish == "length" or not (msg.content or "").strip()):
                # cut off (usually mid-thinking) or empty: not an answer; nudge it to act (thinking is not resent)
                cutoffs += 1
                if cutoffs >= self.limits.cutoff_stop:
                    stop = "cut_off"; break
                if msg.content or self.reasoning_back:
                    messages.append(self._assistant(msg))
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
                    messages.append(self._assistant(msg))
                    messages.append({"role": "user", "content": TEXT_CALL})
                    continue
                messages.append(self._assistant(msg))      # the final reply stays in a carried conversation
                final, stop = text, "done"; break
            structured, text_calls = True, 0
            messages.append(self._assistant(msg, tool_calls=[{"id": c.id, "type": "function",
                                                              "function": {"name": c.function.name,
                                                                           "arguments": c.function.arguments}}
                                                             for c in calls]))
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
                    called.add(c.function.name)
                    try:
                        out = await self.call_tool(c.function.name, args)
                        text, imgs = (out, []) if isinstance(out, str) else out
                    except Exception as e:
                        text = json.dumps({"error": str(e)[:2000]})
                    if imgs and not self.images:
                        text += f"\n[{len(imgs)} image(s) not shown: this model reads text only]"
                    elif imgs:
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
                messages = await self._compact(base, messages, again)
                self.messages = messages
            note = self.reminder(turns, called)
            if note:
                self.log({"type": "reminder", "turn": turns, "missing": self.missing(called)})
                messages.append({"role": "user", "content": note})
        self.messages = messages
        self.totals["cost_usd"] = round(self.totals["cost_usd"], 4)
        result = {"type": "result", "stop": stop, "num_turns": turns, "duration_ms": round((time.time() - t0) * 1000),
                  "usage": dict(self.totals), "result": final}
        self.log(result)
        return result


async def collect(stream):
    """A streamed chat completion, assembled into the shape of a non-streamed one (choices[0].message, usage)."""
    from types import SimpleNamespace as NS
    text, think, calls, usage, finish, model = [], [], {}, None, None, None
    async for chunk in stream:
        usage = getattr(chunk, "usage", None) or usage
        model = getattr(chunk, "model", None) or model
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
                                                         reasoning="".join(think) or None))], usage=usage,
              model=model)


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


REVIEWER_VARS = ("REVIEWER_API_KEY", "REVIEWER_BASE_URL", "REVIEWER_MODEL", "JUDGE_API_KEY", "JUDGE_BASE_URL",
                 "JUDGE_MODEL", "PLANT_REVIEW_MAX", "REVIEW_ANCHOR", "REVIEW_PLANT_VOTES", "REVIEW_PLANTS", "LIBRARY_STAGE",
                 "LIBRARY_STAGES", "REVIEW_STRIPS", "REVIEWER_COST_LOG", "REVIEWER_PRICES")


def server_params(conf: dict, role: str | None = None, only: list[str] | None = None,
                  session: str | None = None) -> dict:
    """StdioServerParameters per MCP server of the config (default: all; `only`: these names). Every server gets an
    environment without API keys or tokens (the agml server runs the agent's build code), plus its own `env`, plus
    AGML_ROLE (the agent this session is, for its own log). The `reviewer` server alone also gets the REVIEWER_*
    variables from this process: it holds the reviewer's key and runs no agent code with it."""
    from mcp import StdioServerParameters
    from agml_agent.helios_tools import clean_env
    out = {}
    for name, srv in conf.items():
        if only and name not in only:
            continue
        env = {**clean_env(), **srv.get("env", {})}
        if role:
            env["AGML_ROLE"] = role
        if session:
            env["AGML_SESSION"] = session      # the launcher's session name (study: no building tools)
        if name == "reviewer":
            env.update({k: os.environ[k] for k in REVIEWER_VARS if os.environ.get(k)})
        else:              # the reviewer's cost ledger: written by the reviewer only (the agent's code never sees it)
            env.pop("REVIEWER_COST_LOG", None)
        out[name] = StdioServerParameters(command=srv["command"], args=srv["args"], env=env)
    if not out:
        raise SystemExit(f"no MCP server {only} in the config")
    return out


async def _main(a: argparse.Namespace) -> int:
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    from openai import AsyncOpenAI

    servers = server_params(json.loads(Path(a.mcp_config).read_text())["mcpServers"], a.role,
                            [x.strip() for x in a.servers.split(",") if x.strip()] if a.servers else None, a.session)
    client = AsyncOpenAI(base_url=a.base_url, api_key=os.environ.get("OPEN_AGENT_KEY", "none"), timeout=900)
    out = open(a.out, "a")

    def log(ev: dict) -> None:
        out.write(json.dumps({"ts": round(time.time(), 1), **ev}) + "\n"); out.flush()
        if ev["type"] in ("result", "error", "compact"):
            print(json.dumps({k: v for k, v in ev.items() if k not in ("result", "summary")}), file=sys.stderr)

    async with contextlib.AsyncExitStack() as stack:
        sessions, owner, tools = {}, {}, []
        for name, params in servers.items():
            r, w = await stack.enter_async_context(stdio_client(params))
            ses = await stack.enter_async_context(ClientSession(r, w))
            await ses.initialize()
            sessions[name] = ses
            for t in (await ses.list_tools()).tools:
                if t.name in owner:
                    continue                      # the first server's tool of a name wins
                owner[t.name] = name
                tools.append({"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                               "parameters": t.input_schema}})

        async def complete_once(messages, tools_):
            # streamed, so a long reply keeps the connection busy (RunPod's proxy drops idle requests at ~100 s)
            kw = {"tools": tools_} if tools_ else {}
            stream = await client.chat.completions.create(model=a.model, messages=messages, max_tokens=a.max_tokens,
                                                          stream=True, stream_options={"include_usage": True}, **kw)
            return await collect(stream)

        async def complete(messages, tools_):
            return await with_retries(lambda: complete_once(messages, tools_), log=log)

        async def call_tool(name, args):
            ses = sessions.get(owner.get(name, ""))
            if ses is None:
                return f"no tool named {name}", []
            return _result_parts(await ses.call_tool(name, args))

        prices = tuple(float(x) for x in a.prices.split(",")) if a.prices else None
        if a.budget is not None and not prices:
            raise SystemExit("--budget needs --prices")
        limits = Limits(a.max_turns, a.deadline, a.context_cap, budget=a.budget, prices=prices,
                        remind_every=a.remind_every)
        milestones = [m.strip() for m in a.milestones.split(",") if m.strip()]
        log({"type": "start", "model": a.model, "base_url": a.base_url, "tools": len(tools), "limits": vars(limits),
             "role": a.role, "servers": sorted(servers),
             "milestones": milestones, "reasoning_back": a.reasoning_back, "images": not a.no_images,
             "max_tokens": a.max_tokens,
             "tool_defs": tools, "tools_sha": messages_sha(tools)})
        carry = json.loads(Path(a.carry_in).read_text()) if a.carry_in and Path(a.carry_in).is_file() else None
        ses = Session(complete, call_tool, tools, limits, log, reasoning_back=a.reasoning_back,
                      images=not a.no_images, milestones=milestones)
        res = await ses.run(Path(a.prompt_file).read_text(), carry)
        if a.carry_out:
            Path(a.carry_out).write_text(json.dumps(carry_clean(ses.messages), ensure_ascii=False))
    out.close()
    return 0 if res["stop"] == "done" else 1


RETRY_WAITS = (10, 30, 60, 120, 240)   # seconds before each new try of a model call that failed in transit


def transient(e: Exception) -> bool:
    """A failure of the connection or the server, not of the request: worth trying the same call again (19 Dec: a
    grow session died after 73 minutes on one APIConnectionError)."""
    try:
        import openai
    except ImportError:
        return False
    if isinstance(e, (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError,
                      openai.InternalServerError)):
        return True
    return isinstance(e, openai.APIStatusError) and getattr(e, "status_code", 0) in (408, 409, 429, 500, 502, 503, 504)


async def with_retries(call, log=None, waits=RETRY_WAITS, sleep=asyncio.sleep):
    """await call(), trying again after each wait when it fails in transit; the last failure is raised. Each retry is
    logged ({"type": "retry"}), so the trace shows the gap."""
    for k in range(len(waits) + 1):
        try:
            return await call()
        except Exception as e:  # noqa: BLE001 - anything not transient is raised at once
            if k == len(waits) or not transient(e):
                raise
            if log:
                log({"type": "retry", "attempt": k + 1, "wait_s": waits[k], "error": f"{type(e).__name__}: {str(e)[:200]}"})
            await sleep(waits[k])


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
    p.add_argument("--prices", default=None, help="USD per million tokens: cached input,uncached input,output")
    p.add_argument("--budget", type=float, default=None, help="USD for this session (needs --prices)")
    p.add_argument("--reasoning-back", action="store_true", help="send thinking back (DeepSeek thinking mode)")
    p.add_argument("--no-images", action="store_true", help="the model reads text only")
    p.add_argument("--milestones", default="", help="tool calls the session must reach, comma-separated; a|b: either")
    p.add_argument("--remind-every", type=int, default=0, help="turns between reminders of milestones not reached")
    p.add_argument("--role", default=None, help="reader | builder: the agent this session is (its own log)")
    p.add_argument("--servers", default=None, help="MCP servers of the config to use, comma-separated (default all)")
    p.add_argument("--carry-in", default=None, help="the agent's conversation from its previous session (JSON), to go on from")
    p.add_argument("--carry-out", default=None, help="write this session's conversation here at the end (JSON)")
    p.add_argument("--session", default=None, help="the launcher's session name (study: the MCP server refuses builds)")
    sys.exit(asyncio.run(_main(p.parse_args())))


if __name__ == "__main__":
    main()
