"""Tool registry, policy, confirmations and the controller's agent loop, with inert tools."""

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import Field
from voice_assistant.agent.policy import (
    Confirmations,
    Proposal,
    Rejected,
    ToolPolicy,
    spoken_approval,
)
from voice_assistant.agent.tools import (
    MAX_TOOLS,
    Permission,
    Tool,
    ToolError,
    ToolRegistry,
    ToolResult,
)
from voice_assistant.contracts import Message, Schema, ToolCall, ToolCalls, ToolExchange, ToolSpec
from voice_assistant.controller import (
    MAX_TOOL_CALLS,
    STEP_LIMIT_ANSWER,
    Controller,
    ControllerRejected,
    ConversationComponents,
    Deadlines,
)
from voice_assistant.state import AssistantState as State
from voice_assistant.storage import MemoryConversation

from .fakes import FakeEngines

SECRET = "private note text that must never be logged"


class Note(Schema):
    text: str = Field(min_length=1, max_length=100)


class Empty(Schema):
    pass


class FakeAgent(FakeEngines):
    """Scripted model replies; records what each model call was offered."""

    def __init__(self, *replies: str | ToolCalls) -> None:
        super().__init__()
        self.replies = list(replies)
        self.offered: list[tuple[ToolSpec, ...]] = []
        self.seen: list[tuple[ToolExchange, ...]] = []

    async def respond_with_tools(
        self,
        messages: tuple[Message, ...],
        exchanges: tuple[ToolExchange, ...],
        tools: tuple[ToolSpec, ...],
        on_delta: Callable[[str], None] | None = None,
    ) -> str | ToolCalls:
        self.prompt = messages
        self.offered.append(tools)
        self.seen.append(exchanges)
        await self.step("llm")
        return self.replies.pop(0) if self.replies else self.answer


class Inert:
    """Tools that only record calls; nothing leaves the test process."""

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.gate: asyncio.Event | None = None

    async def note(self, args: Note) -> ToolResult:
        self.ran.append(args.text)
        if self.gate is not None:
            await self.gate.wait()
        return ToolResult(ok=True, summary="Saved", data={"count": len(self.ran)})

    async def wipe(self, args: Empty) -> ToolResult:
        self.ran.append("wipe")
        return ToolResult(ok=True, summary="Wiped")

    async def broken(self, args: Empty) -> ToolResult:
        raise RuntimeError(SECRET)

    async def refused(self, args: Empty) -> ToolResult:
        raise ToolError("That app is not installed.")

    async def hang(self, args: Empty) -> ToolResult:
        await asyncio.Event().wait()
        raise AssertionError

    def registry(self) -> ToolRegistry:
        def tool(name: str, args: type[Any], run: Any, **kw: Any) -> Tool[Any]:
            return Tool(
                name=name,
                description=f"Inert {name}",
                arguments=args,
                permission=kw.get("permission", Permission.SAFE),
                timeout=kw.get("timeout", 1),
                run=run,
                describe=lambda a: f"Run {name}",
            )

        return ToolRegistry(
            (
                tool("add_note", Note, self.note),
                tool("wipe_notes", Empty, self.wipe, permission=Permission.CONFIRM),
                tool("broken", Empty, self.broken),
                tool("refused", Empty, self.refused),
                tool("hang", Empty, self.hang, timeout=0.05),
            )
        )


def call(name: str, arguments: object = None, id: str = "c1") -> ToolCall:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    return ToolCall(id=id, name=name, arguments=text)


def calls(*items: ToolCall) -> ToolCalls:
    return ToolCalls(calls=items)


def make(
    fake: FakeAgent, tools: Inert, deadlines: Deadlines | None = None
) -> tuple[Controller, ToolRegistry]:
    registry = tools.registry()
    return Controller(fake.components(), deadlines, registry), registry


async def run_turn(controller: Controller) -> None:
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    await controller.wait()


def tool_events(controller: Controller) -> list[tuple[str, str]]:
    return [(e.tool.tool, e.tool.status) for e in controller.events.read() if e.tool]


async def until(condition: Callable[[], bool]) -> None:
    """Yield to the turn task until condition holds; bounded so a bug cannot hang CI."""
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


async def wait_for_confirmation(controller: Controller) -> str:
    await until(lambda: controller.pending_confirmation is not None)
    assert controller.pending_confirmation is not None
    return controller.pending_confirmation.id


# Registry


def test_registry_rejects_bad_tools() -> None:
    inert = Inert()
    good = inert.registry().get("add_note")
    assert good is not None
    with pytest.raises(ValueError, match="unique"):
        ToolRegistry((good, good))
    for kw in ({"name": "Bad Name"}, {"timeout": 0}, {"timeout": 31}):
        with pytest.raises(ValueError):
            Tool(**{**good.__dict__, **kw})
    many = ToolRegistry()
    for i in range(MAX_TOOLS):
        many.register(Tool(**{**good.__dict__, "name": f"t{i}"}))
    with pytest.raises(ValueError, match="Too many"):
        many.register(Tool(**{**good.__dict__, "name": "extra"}))


def test_specs_are_compact_strict_schemas() -> None:
    spec = Inert().registry().specs()[0]
    assert spec.name == "add_note"
    assert "title" not in json.dumps(spec.parameters)
    assert spec.parameters["additionalProperties"] is False
    assert spec.parameters["required"] == ["text"]


def test_tool_results_are_bounded() -> None:
    with pytest.raises(ValueError):
        ToolResult(ok=True, summary="x" * 501)
    with pytest.raises(ValueError):
        ToolResult(ok=True, summary="ok", data={"k": "x" * 121})
    with pytest.raises(ValueError):
        ToolResult(ok=True, summary="ok", data={str(i): i for i in range(9)})


# Policy


@pytest.mark.parametrize(
    "proposal,reason",
    [
        (call("rm_rf"), "Unknown tool"),
        (call("add_note", "not json"), "JSON object"),
        (call("add_note", "[1, 2]"), "JSON object"),
        (call("add_note", {}), "text"),
        (call("add_note", {"text": SECRET * 5}), "text"),
        (call("add_note", {"text": "ok", "shell": "rm -rf /"}), "shell"),
        (call("wipe_notes", {"force": True}), "force"),
    ],
)
def test_policy_rejects_unknown_tools_and_invalid_arguments(
    proposal: ToolCall, reason: str
) -> None:
    checked = ToolPolicy(Inert().registry()).check(proposal)
    assert isinstance(checked, Rejected)
    assert reason in checked.reason
    assert SECRET not in checked.reason and "rm -rf" not in checked.reason


def test_policy_binds_digest_to_validated_arguments() -> None:
    policy = ToolPolicy(Inert().registry())
    a = policy.check(call("add_note", {"text": "milk"}))
    b = policy.check(call("add_note", '{ "text" : "milk" }', id="c2"))
    c = policy.check(call("add_note", {"text": "eggs"}))
    assert isinstance(a, Proposal) and isinstance(b, Proposal) and isinstance(c, Proposal)
    assert a.digest == b.digest != c.digest
    assert not a.needs_confirmation
    wipe = policy.check(call("wipe_notes"))
    assert isinstance(wipe, Proposal) and wipe.needs_confirmation


# Confirmations


def proposal(text: str = "milk", id: str = "c1") -> Proposal:
    checked = ToolPolicy(Inert().registry()).check(call("add_note", {"text": text}, id))
    assert isinstance(checked, Proposal)
    return checked


def test_confirmation_is_single_use_and_bound_to_arguments() -> None:
    confirmations = Confirmations()
    pending = confirmations.request(proposal(), 30)
    assert not confirmations.resolve("wrong", True)
    assert confirmations.resolve(pending.id, True)
    assert not confirmations.resolve(pending.id, True)  # Already decided.
    assert confirmations.consume(pending, proposal())
    assert not confirmations.consume(pending, proposal())  # Replay.

    changed = confirmations.request(proposal(), 30)
    confirmations.resolve(changed.id, True)
    assert not confirmations.consume(changed, proposal("eggs"))

    other_call = confirmations.request(proposal(), 30)
    confirmations.resolve(other_call.id, True)
    assert not confirmations.consume(other_call, proposal(id="c2"))


def test_confirmation_expiry_decline_and_replacement() -> None:
    now = [0.0]
    confirmations = Confirmations(clock=lambda: now[0])
    pending = confirmations.request(proposal(), 30)
    now[0] = 30
    assert not confirmations.resolve(pending.id, True)
    assert not confirmations.consume(pending, proposal())

    declined = confirmations.request(proposal(), 30)
    assert confirmations.resolve(declined.id, False)
    assert not confirmations.consume(declined, proposal())

    first = confirmations.request(proposal(), 30)
    second = confirmations.request(proposal(), 30)
    assert first.decided.is_set() and not confirmations.resolve(first.id, True)
    assert confirmations.pending is second


# Controller agent loop


async def test_safe_tool_runs_and_result_returns_to_model() -> None:
    fake = FakeAgent(calls(call("add_note", {"text": "milk"})), "Saved your note.")
    inert = Inert()
    controller, registry = make(fake, inert)
    await run_turn(controller)
    events = controller.events.read()
    assert [e.state for e in events if e.kind == "state"] == [
        State.LISTENING,
        State.TRANSCRIBING,
        State.THINKING,
        State.ACTING,
        State.THINKING,
        State.SPEAKING,
        State.IDLE,
    ]
    assert inert.ran == ["milk"]
    assert tool_events(controller) == [
        ("add_note", "proposed"),
        ("add_note", "started"),
        ("add_note", "finished"),
    ]
    assert fake.offered == [registry.specs(), registry.specs()]
    assert json.loads(fake.seen[1][0].result) == {
        "ok": True,
        "result": "Saved",
        "data": {"count": 1},
    }
    assert [e.message.content for e in events if e.message][-1] == "Saved your note."
    assert fake.calls.count("tts") == 1
    assert events[-1].outcome == "completed"


async def test_plain_answer_with_tools_offered_skips_acting() -> None:
    fake = FakeAgent("Just an answer.")
    controller, _ = make(fake, Inert())
    await run_turn(controller)
    states = [e.state for e in controller.events.read() if e.kind == "state"]
    assert State.ACTING not in states
    assert tool_events(controller) == []


async def test_unknown_tool_is_rejected_and_reported_to_model() -> None:
    fake = FakeAgent(calls(call("run_shell", {"cmd": "ls"})), "I can't do that.")
    inert = Inert()
    controller, _ = make(fake, inert)
    await run_turn(controller)
    assert inert.ran == []
    assert tool_events(controller) == [("run_shell", "rejected")]
    assert json.loads(fake.seen[1][0].result)["ok"] is False


@pytest.mark.parametrize(
    "name,summary",
    [
        ("broken", "The action failed."),
        ("refused", "That app is not installed."),
        ("hang", "The action took too long."),
    ],
)
async def test_tool_failures_return_safe_errors_and_turn_completes(
    name: str, summary: str, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeAgent(calls(call(name)), "That didn't work.")
    controller, _ = make(fake, Inert())
    with caplog.at_level(logging.DEBUG):
        await run_turn(controller)
    assert tool_events(controller)[-1] == (name, "failed")
    assert json.loads(fake.seen[1][0].result) == {"ok": False, "error": summary}
    assert controller.events.read()[-1].outcome == "completed"
    assert SECRET not in caplog.text


async def test_confirmed_action_runs_once() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Done.")
    inert = Inert()
    controller, _ = make(fake, inert)
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    confirmation_id = await wait_for_confirmation(controller)
    request = controller.pending_confirmation
    assert request is not None and request.tool == "wipe_notes"
    assert request.prompt == "Run wipe_notes"
    assert controller.state == State.ACTING
    assert inert.ran == []
    controller.confirm(confirmation_id, True)
    with pytest.raises(ControllerRejected):
        controller.confirm(confirmation_id, True)
    await controller.wait()
    assert inert.ran == ["wipe"]
    assert controller.pending_confirmation is None
    assert [e.kind for e in controller.events.read()].count("confirmation") == 1
    assert tool_events(controller)[-1] == ("wipe_notes", "finished")


async def test_declined_action_never_runs() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Okay, I won't.")
    inert = Inert()
    controller, _ = make(fake, inert)
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    controller.confirm(await wait_for_confirmation(controller), False)
    await controller.wait()
    assert inert.ran == []
    assert tool_events(controller) == [("wipe_notes", "proposed"), ("wipe_notes", "declined")]
    assert "did not approve" in json.loads(fake.seen[1][0].result)["error"]
    assert controller.events.read()[-1].outcome == "completed"


async def test_expired_confirmation_counts_as_declined() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Okay, I won't.")
    inert = Inert()
    controller, _ = make(fake, inert, Deadlines(confirmation=0.05))
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    stale = await wait_for_confirmation(controller)
    await controller.wait()
    with pytest.raises(ControllerRejected):
        controller.confirm(stale, True)
    assert inert.ran == []
    assert tool_events(controller)[-1] == ("wipe_notes", "declined")
    assert controller.events.read()[-1].outcome == "completed"


async def test_stale_id_cannot_approve_a_later_confirmation() -> None:
    fake = FakeAgent(
        calls(call("wipe_notes", id="a")),
        calls(call("wipe_notes", id="b")),
        "Done.",
    )
    inert = Inert()
    controller, _ = make(fake, inert)
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    first = await wait_for_confirmation(controller)
    controller.confirm(first, False)
    await until(lambda: getattr(controller.pending_confirmation, "id", first) != first)
    second = await wait_for_confirmation(controller)
    with pytest.raises(ControllerRejected):
        controller.confirm(first, True)
    controller.confirm(second, False)
    await controller.wait()
    assert inert.ran == []


@pytest.mark.parametrize("how", ["cancel", "microphone"])
async def test_cancel_or_microphone_off_while_confirming(how: str) -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Done.")
    inert = Inert()
    controller, _ = make(fake, inert)
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    confirmation_id = await wait_for_confirmation(controller)
    if how == "cancel":
        await controller.cancel()
    else:
        await controller.set_microphone(False)
    assert controller.events.read()[-1].outcome == "cancelled"
    assert controller.pending_confirmation is None
    with pytest.raises(ControllerRejected):
        controller.confirm(confirmation_id, True)
    assert inert.ran == [] and fake.calls.count("tts") == 1  # Only the question was spoken.
    assert controller.state == State.IDLE


async def test_cancel_during_tool_stops_it_and_skips_remaining_steps() -> None:
    fake = FakeAgent(
        calls(call("add_note", {"text": "one"}), call("add_note", {"text": "two"}, id="c2")),
        "Done.",
    )
    inert = Inert()
    inert.gate = asyncio.Event()
    controller, _ = make(fake, inert)
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    await until(lambda: bool(inert.ran))
    await controller.cancel()
    assert inert.ran == ["one"]
    assert tool_events(controller)[-1] == ("add_note", "cancelled")
    assert controller.events.read()[-1].outcome == "cancelled"
    assert fake.calls.count("llm") == 1 and not controller.busy


async def test_step_limit_withdraws_tools_then_stops() -> None:
    note = {"text": "x"}
    fake = FakeAgent(
        calls(call("add_note", note, "1"), call("add_note", note, "2")),
        calls(call("add_note", note, "3"), call("add_note", note, "4")),
        calls(call("add_note", note, "5")),
    )
    inert = Inert()
    controller, registry = make(fake, inert)
    await run_turn(controller)
    assert len(inert.ran) == MAX_TOOL_CALLS
    assert [len(t) for t in fake.offered] == [len(registry), len(registry), 0]
    assert ("add_note", "rejected") in tool_events(controller)
    assert "Step limit" in json.loads(fake.seen[2][-1].result)["error"]
    assert [e.step for e in fake.seen[2]] == [0, 0, 1, 1]
    messages = controller.components.history.messages()
    assert messages[-1].content == STEP_LIMIT_ANSWER
    assert controller.events.read()[-1].outcome == "completed"


async def test_logs_hold_tool_names_but_not_arguments(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeAgent(calls(call("add_note", {"text": "milk " + SECRET[:50]})), "Saved.")
    controller, _ = make(fake, Inert())
    with caplog.at_level(logging.DEBUG):
        await run_turn(controller)
    assert any(getattr(r, "tool", None) == "add_note" for r in caplog.records)
    assert SECRET[:50] not in caplog.text


def test_tools_require_a_tool_capable_model() -> None:
    fake = FakeEngines()
    components = ConversationComponents(
        capture=fake, vad=fake, stt=fake, llm=_PlainModel(), history=MemoryConversation()
    )
    with pytest.raises(ValueError, match="tool calls"):
        Controller(components, tools=Inert().registry())
    Controller(components)  # No tools: the plain model is fine.


class _PlainModel:
    async def respond(
        self, messages: tuple[Message, ...], on_delta: Callable[[str], None] | None = None
    ) -> str:
        return "answer"


# Spoken confirmation questions and voice answers


@pytest.mark.parametrize(
    "transcript,approved",
    [
        ("Yes.", True),
        ("yes please", True),
        ("Yeah!", True),
        ("  Do it. ", True),
        ("Go ahead", True),
        ("no", False),
        ("No, yes", False),
        ("yes but not the old ones", False),
        ("guess", False),
        ("", False),
    ],
)
def test_only_a_clear_spoken_yes_approves(transcript: str, approved: bool) -> None:
    assert spoken_approval(transcript) is approved


async def start_confirmation(fake: FakeAgent, controller: Controller) -> str:
    await controller.set_microphone(True)
    controller.release(controller.begin_turn())
    return await wait_for_confirmation(controller)


async def test_question_is_spoken_and_button_approval_interrupts_it() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Done.")
    fake.gates["play"] = asyncio.Event()
    inert = Inert()
    controller, _ = make(fake, inert)
    confirmation_id = await start_confirmation(fake, controller)
    await fake.reached("play")
    assert fake.calls[-3:] == ["tts", "play_start", "play"]
    assert controller.state == State.ACTING  # Asking is not the answer's speaking state.
    controller.confirm(confirmation_id, True)
    await until(lambda: inert.ran == ["wipe"])
    assert "stop" in fake.calls and not fake.playing  # Question silenced before acting.
    fake.gates["play"].set()
    await controller.wait()
    assert controller.events.read()[-1].outcome == "completed"
    assert fake.calls.count("tts") == 2  # The question, then the answer.


async def test_failed_question_speech_still_allows_button_answer() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Done.")
    fake.fail_at = "tts"
    inert = Inert()
    controller, _ = make(fake, inert)
    confirmation_id = await start_confirmation(fake, controller)
    await until(lambda: "tts" in fake.calls)
    fake.fail_at = None
    controller.confirm(confirmation_id, True)
    await controller.wait()
    assert inert.ran == ["wipe"]
    assert all(e.kind != "error" for e in controller.events.read())


@pytest.mark.parametrize(
    "transcript,speech,ran,detail",
    [
        ("Yes please.", True, ["wipe"], None),
        ("Maybe later", True, [], 'Heard "Maybe later"'),
        ("No.", True, [], 'Heard "No."'),
        ("Yes.", False, [], "Declined."),  # Silence: VAD rejects, STT never runs.
    ],
)
async def test_spoken_answer_decides_confirmation(
    transcript: str, speech: bool, ran: list[str], detail: str | None
) -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Okay.")
    inert = Inert()
    controller, _ = make(fake, inert)
    await start_confirmation(fake, controller)
    fake.text, fake.speech = transcript, speech
    turn = controller.begin_answer()
    assert turn == controller.turn_id
    with pytest.raises(ControllerRejected):
        controller.begin_answer()  # One spoken answer per confirmation.
    await until(lambda: controller.answering)
    assert fake.capturing
    controller.release(turn)
    await controller.wait()
    assert inert.ran == ran
    assert not controller.answering and not fake.capturing
    last = controller.tool_activity[-1]
    assert last.status == ("finished" if ran else "declined")
    assert last.detail == ("Wiped" if ran else detail)


async def test_spoken_answer_requires_pending_confirmation_and_microphone() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Okay.")
    controller, _ = make(fake, Inert())
    with pytest.raises(ControllerRejected):
        controller.begin_answer()
    await start_confirmation(fake, controller)
    controller._microphone_enabled = False  # Simulate the transport's view after mic-off.
    with pytest.raises(ControllerRejected, match="Microphone is off"):
        controller.begin_answer()
    controller._microphone_enabled = True
    await controller.cancel()


async def test_expiry_while_recording_answer_releases_microphone() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Okay.")
    inert = Inert()
    controller, _ = make(fake, inert, Deadlines(confirmation=0.1))
    await start_confirmation(fake, controller)
    fake.text = "Yes"
    controller.begin_answer()
    await until(lambda: controller.answering)
    await controller.wait()  # Never released: the request expires mid-recording.
    assert inert.ran == []
    assert not controller.answering and not fake.capturing
    assert controller.tool_activity[-1].status == "declined"
    assert controller.events.read()[-1].outcome == "completed"


async def test_cancel_while_recording_answer() -> None:
    fake = FakeAgent(calls(call("wipe_notes")), "Okay.")
    inert = Inert()
    controller, _ = make(fake, inert)
    await start_confirmation(fake, controller)
    controller.begin_answer()
    await until(lambda: controller.answering)
    await controller.set_microphone(False)
    assert controller.events.read()[-1].outcome == "cancelled"
    assert inert.ran == [] and not fake.capturing and not controller.answering


async def test_tool_activity_keeps_one_row_per_call_for_the_latest_turn() -> None:
    fake = FakeAgent(
        calls(call("add_note", {"text": "a"}, id="c0")),
        calls(call("add_note", {"text": "b"}, id="c0"), call("rm_rf", id="c1")),
        "Done.",
    )
    controller, _ = make(fake, Inert())
    await run_turn(controller)
    assert [(a.call_id, a.tool, a.status) for a in controller.tool_activity] == [
        ("c0", "add_note", "finished"),
        ("c0", "add_note", "finished"),
        ("c1", "rm_rf", "rejected"),
    ]
    fake.replies = ["Plain answer."]
    controller.release(controller.begin_turn())
    await controller.wait()
    assert controller.tool_activity == ()
