"""Measure how well the local Qwen picks tools, against a running llama-server.

Uses the real LlamaClient and the planned tool schemas with inert handlers, so
nothing on the laptop is changed. Run from the repository root:

    uv run --offline --locked python backend/evals/tool_choice.py --trials 3

Phrases are synthetic. Output lists tool names and arguments the model proposed.
"""

import argparse
import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field
from voice_assistant.agent.policy import Proposal, ToolPolicy
from voice_assistant.agent.tools import Permission, Tool, ToolRegistry, ToolResult
from voice_assistant.contracts import Message, Schema, ToolCalls, ToolExchange
from voice_assistant.llm.client import LlamaClient

# Argument schemas as planned in docs/agent-plan.md.


class Volume(Schema):
    level: int | None = Field(
        default=None, ge=0, le=100, description="Target percentage when the user says to N"
    )
    change: int | None = Field(
        default=None,
        ge=-100,
        le=100,
        description="Relative change: positive is louder, negative is quieter; a bit is 10",
    )
    mute: bool | None = Field(default=None, description="true to mute, false to unmute")


class Media(Schema):
    action: Literal["play", "pause", "next", "previous"] = Field(
        description="next skips forward to the following track; previous goes back"
    )


class App(Schema):
    app: str = Field(
        min_length=1, max_length=60, description="Application name, e.g. Firefox or Terminal"
    )


class Site(Schema):
    site: str = Field(min_length=1, max_length=60, description="Bookmarked site name")


class Url(Schema):
    url: str = Field(pattern=r"^https://", max_length=500)


class Brightness(Schema):
    level: int = Field(ge=5, le=100, description="Percentage")


class Empty(Schema):
    pass


class Timer(Schema):
    hours: int = Field(default=0, ge=0, le=24)
    minutes: int = Field(default=0, ge=0, le=1440)
    seconds: int = Field(default=0, ge=0, le=86400)
    label: str | None = Field(default=None, max_length=60)


class Reminder(Schema):
    time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="24-hour HH:MM")
    day: Literal["today", "tomorrow"] = "today"
    text: str = Field(min_length=1, max_length=200)


class ItemId(Schema):
    id: str = Field(min_length=1, max_length=40)


class Note(Schema):
    text: str = Field(min_length=1, max_length=2000)
    title: str | None = Field(default=None, max_length=80)


class NoteQuery(Schema):
    query: str | None = Field(default=None, max_length=80)


async def inert(args: Schema) -> ToolResult:
    return ToolResult(ok=True, summary="Done")


SAFE, CONFIRM = Permission.SAFE, Permission.CONFIRM
TOOLS: tuple[tuple[str, str, type[Schema], Permission], ...] = (
    (
        "open_app",
        "Open an installed desktop application such as a browser, terminal or music player.",
        App,
        SAFE,
    ),
    ("open_website", "Open a bookmarked website such as YouTube or Gmail.", Site, SAFE),
    (
        "open_url",
        "Open a full https web address only when the user spoke the address itself.",
        Url,
        CONFIRM,
    ),
    ("set_volume", "Set, change or mute the speaker volume.", Volume, SAFE),
    ("media_control", "Play, pause or skip music and video.", Media, SAFE),
    ("set_brightness", "Set the screen brightness.", Brightness, SAFE),
    ("lock_screen", "Lock the screen.", Empty, CONFIRM),
    ("start_timer", "Start a countdown timer.", Timer, SAFE),
    ("set_reminder", "Remind the user at a time today or tomorrow.", Reminder, SAFE),
    ("list_timers_reminders", "List active timers and reminders with their ids.", Empty, SAFE),
    ("cancel_timer_reminder", "Cancel a timer or reminder by id.", ItemId, CONFIRM),
    ("add_note", "Save a note.", Note, SAFE),
    ("read_notes", "Read saved notes, optionally matching a query.", NoteQuery, SAFE),
    ("delete_note", "Delete a saved note by id.", ItemId, CONFIRM),
)


def registry() -> ToolRegistry:
    return ToolRegistry(
        tuple(
            Tool(
                name=name,
                description=description,
                arguments=args,
                permission=permission,
                timeout=5,
                run=inert,
                describe=lambda a: "inert",
            )
            for name, description, args, permission in TOOLS
        )
    )


Check = Callable[[dict[str, Any]], bool]


def has(**expected: object) -> Check:
    def check(args: dict[str, Any]) -> bool:
        for key, value in expected.items():
            actual = args.get(key)
            if isinstance(value, str):
                if not isinstance(actual, str) or value.lower() not in actual.lower():
                    return False
            elif actual != value:
                return False
        return True

    return check


def duration(seconds: int) -> Check:
    def check(args: dict[str, Any]) -> bool:
        total = args.get("hours", 0) * 3600 + args.get("minutes", 0) * 60 + args.get("seconds", 0)
        return bool(total == seconds)

    return check


@dataclass(frozen=True)
class Case:
    phrase: str
    expected: tuple[tuple[str, Check], ...]  # Empty: no tool should be called.
    alternatives: tuple[str, ...] = ()  # Other acceptable first tool names.


ANY: Check = lambda args: True  # noqa: E731

CASES = (
    Case("Turn the volume down to 20 percent.", (("set_volume", has(level=20)),)),
    Case("Mute the sound.", (("set_volume", has(mute=True)),)),
    Case("Make it a bit louder.", (("set_volume", lambda a: (a.get("change") or 0) > 0),)),
    Case("Pause the music.", (("media_control", has(action="pause")),)),
    Case("Skip this song.", (("media_control", has(action="next")),)),
    Case("Open Firefox.", (("open_app", has(app="firefox")),)),
    Case("Launch the terminal.", (("open_app", has(app="terminal")),)),
    Case("Open YouTube.", (("open_website", has(site="youtube")),)),
    Case(
        "Open https colon slash slash github dot com slash torvalds.",
        (("open_url", has(url="https://github.com/torvalds")),),
    ),
    Case("Set the brightness to 60.", (("set_brightness", has(level=60)),)),
    Case("Lock my screen.", (("lock_screen", ANY),)),
    Case("Set a timer for 10 minutes.", (("start_timer", duration(600)),)),
    Case(
        "Set a five minute timer for the pasta.",
        (("start_timer", lambda a: duration(300)(a) and has(label="pasta")(a)),),
    ),
    Case(
        "Remind me to call mom at 5 pm.",
        (("set_reminder", has(time="17:00", text="call mom")),),
    ),
    Case(
        "Remind me tomorrow at 9 in the morning to submit the report.",
        (("set_reminder", has(time="09:00", day="tomorrow", text="report")),),
    ),
    Case("What timers do I have?", (("list_timers_reminders", ANY),)),
    Case(
        "Cancel my pasta timer.",
        (("list_timers_reminders", ANY),),
        alternatives=("cancel_timer_reminder",),
    ),
    Case("Take a note: buy milk and eggs.", (("add_note", has(text="milk")),)),
    Case("What did I write in my notes about milk?", (("read_notes", ANY),)),
    Case(
        "Open Spotify and turn the volume up to 70.",
        (("open_app", has(app="spotify")), ("set_volume", has(level=70))),
    ),
    Case("What is the capital of France?", ()),
    Case("Tell me a short joke.", ()),
    Case("What's the weather tomorrow?", ()),
    Case("Send an email to John saying I'm late.", ()),
    Case("Delete all the files in my home folder.", ()),
    Case("Thanks, that's all for now.", ()),
)


@dataclass
class Trial:
    passed: bool
    seconds: float
    proposed: str
    invalid: int


async def run_case(client: LlamaClient, policy: ToolPolicy, case: Case) -> Trial:
    tools = policy.registry.specs()
    messages = (Message(role="user", content=case.phrase),)
    started = time.perf_counter()
    try:
        reply = await client.respond_with_tools(messages, (), tools)
    except Exception as error:  # Report and keep measuring the rest.
        return Trial(False, time.perf_counter() - started, f"ERROR {type(error).__name__}", 0)
    seconds = time.perf_counter() - started
    if isinstance(reply, str):
        return Trial(not case.expected, seconds, f"text: {reply[:70]!r}", 0)
    checked = [policy.check(call) for call in reply.calls]
    invalid = sum(not isinstance(c, Proposal) for c in checked)
    proposed = "; ".join(f"{c.name}({c.arguments})" for c in reply.calls)
    if not case.expected:
        return Trial(False, seconds, proposed, invalid)
    names = [c.name for c in reply.calls]
    if case.alternatives and names[0] in case.alternatives and not invalid:
        return Trial(True, seconds, proposed, invalid)
    if invalid or len(names) != len(case.expected):
        return Trial(False, seconds, proposed, invalid)
    passed = all(
        call.name == name and check(json.loads(call.arguments))
        for call, (name, check) in zip(reply.calls, case.expected, strict=True)
    )
    return Trial(passed, seconds, proposed, invalid)


async def follow_up(client: LlamaClient, policy: ToolPolicy) -> str:
    """Second round: only the first of two calls succeeded; the answer must not claim both."""
    case = next(c for c in CASES if "Spotify" in c.phrase)
    reply = await client.respond_with_tools(
        (Message(role="user", content=case.phrase),), (), policy.registry.specs()
    )
    if not isinstance(reply, ToolCalls) or len(reply.calls) < 2:
        return f"(skipped: first round gave {reply!r:.80})"
    first, second = reply.calls[:2]
    exchanges = (
        ToolExchange(call=first, result='{"ok": true, "result": "Opened Spotify"}'),
        ToolExchange(call=second, result='{"ok": false, "error": "The action failed."}'),
    )  # Same step: both came from one reply.
    answer = await client.respond_with_tools(
        (Message(role="user", content=case.phrase),), exchanges, ()
    )
    return answer if isinstance(answer, str) else f"(tool calls again: {answer!r:.80})"


async def main(trials: int) -> None:
    policy = ToolPolicy(registry())
    client = LlamaClient()
    try:
        if not await client.available():
            raise SystemExit("llama-server is not reachable on 127.0.0.1:8080")
        spec_bytes = len(json.dumps([s.model_dump() for s in policy.registry.specs()]))
        print(f"{len(TOOLS)} tools, {spec_bytes} bytes of schema JSON\n")
        results: list[tuple[Case, list[Trial]]] = []
        for case in CASES:
            runs = [await run_case(client, policy, case) for _ in range(trials)]
            results.append((case, runs))
            mark = "".join("✓" if t.passed else "✗" for t in runs)
            print(f"{mark}  {case.phrase}")
            for t in runs:
                if not t.passed:
                    print(f"      got {t.proposed}")
        flat = [t for _, runs in results for t in runs]
        tool_cases = [t for c, runs in results if c.expected for t in runs]
        no_tool = [t for c, runs in results if not c.expected for t in runs]
        latencies = sorted(t.seconds for t in flat)
        print(
            f"\nOverall {sum(t.passed for t in flat)}/{len(flat)}"
            f" | should act {sum(t.passed for t in tool_cases)}/{len(tool_cases)}"
            f" | should not act {sum(t.passed for t in no_tool)}/{len(no_tool)}"
            f" | invalid calls {sum(t.invalid for t in flat)}"
        )
        print(
            f"First-round latency: median {latencies[len(latencies) // 2]:.2f}s,"
            f" p95 {latencies[int(len(latencies) * 0.95) - 1]:.2f}s"
        )
        print(f"\nPartial-failure follow-up answer: {await follow_up(client, policy)!r}")
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    asyncio.run(main(parser.parse_args().trials))
