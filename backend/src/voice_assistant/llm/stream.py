"""Bounded SSE framing and strict single-answer parsing for llama.cpp."""

import json
from collections.abc import AsyncIterator

from pydantic import BaseModel, Field, ValidationError

from voice_assistant.contracts import InvalidModelResponse, ToolCall, ToolCalls

MAX_BODY = 1_048_576
MAX_EVENT = 32768
MARKERS = ("<think", "</think", "<|", "<tool_call", "</tool_call", "[tool_calls]")
MAX_CALLS = 8
MAX_ARGUMENTS = 4096


async def sse_data(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    pending = b""
    fields: list[str] = []
    event_size = total = 0
    async for chunk in chunks:
        total += len(chunk)
        if total > MAX_BODY:
            raise InvalidModelResponse()
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            line = line.removesuffix(b"\r")
            event_size += len(line) + 1
            if event_size > MAX_EVENT:
                raise InvalidModelResponse()
            if not line:
                if fields:
                    yield "\n".join(fields)
                fields = []
                event_size = 0
            elif line.startswith(b"data:"):
                try:
                    fields.append(line[5:].removeprefix(b" ").decode("utf-8", errors="strict"))
                except UnicodeError:
                    raise InvalidModelResponse() from None
            elif not line.startswith((b":", b"event:", b"id:", b"retry:")):
                raise InvalidModelResponse()
        if len(pending) + event_size > MAX_EVENT:
            raise InvalidModelResponse()
    if pending or fields:
        raise InvalidModelResponse()


class FunctionDelta(BaseModel):
    name: str | None = Field(default=None, max_length=64)
    arguments: str | None = Field(default=None, max_length=MAX_ARGUMENTS)


class ToolCallDelta(BaseModel):
    """One fragment of a streamed call; id, type and name arrive with its first fragment."""

    index: int = Field(strict=True, ge=0, lt=MAX_CALLS)
    id: str | None = Field(default=None, min_length=1, max_length=64)
    type: str | None = None
    function: FunctionDelta | None = None


class Delta(BaseModel):
    role: str | None = None
    content: str | None = Field(default=None, max_length=8192)
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCallDelta] | None = Field(default=None, max_length=MAX_CALLS)
    function_call: dict[str, object] | None = None


class Choice(BaseModel):
    index: int = Field(strict=True)
    delta: Delta
    finish_reason: str | None = None


class Chunk(BaseModel):
    choices: list[Choice] = Field(max_length=1)
    error: object | None = None


class AnswerParser:
    """Text answer, or tool calls when tools were offered; anything else is invalid."""

    def __init__(self, *, tools: bool = False) -> None:
        self.tools = tools
        self.text = ""
        self.pending = ""
        self.stopped = False
        self.done = False
        self.calls: list[dict[str, str]] = []

    def feed(self, data: str) -> str:
        if self.done:
            raise InvalidModelResponse()
        if data == "[DONE]":
            if not self.stopped or self.pending or not (self.calls or self.text.strip()):
                raise InvalidModelResponse()
            self.done = True
            return ""
        try:
            chunk = Chunk.model_validate(json.loads(data))
        except (ValueError, ValidationError):
            raise InvalidModelResponse() from None
        if chunk.error is not None:
            raise InvalidModelResponse()
        if not chunk.choices:  # Optional final usage-only chunk.
            if not self.stopped:
                raise InvalidModelResponse()
            return ""
        choice = chunk.choices[0]
        d = choice.delta
        if (
            self.stopped
            or choice.index != 0
            or d.role not in {None, "assistant"}
            or d.reasoning_content
            or d.reasoning
            or (d.tool_calls and not self.tools)
            or d.function_call
        ):
            raise InvalidModelResponse()
        for fragment in d.tool_calls or ():
            self._call(fragment)
        content = self.pending + (d.content or "")
        if any(marker in content.lower() for marker in MARKERS):
            raise InvalidModelResponse()
        if any(ord(c) < 32 and c not in "\n\t" or ord(c) == 127 for c in content):
            raise InvalidModelResponse()
        if len(self.text) + len(content) > 8192:
            raise InvalidModelResponse()
        # Withhold marker prefixes even when a model splits them across token chunks.
        held = max(
            (
                n
                for n in range(1, min(len(content), 20) + 1)
                if any(m.startswith(content[-n:].lower()) for m in MARKERS)
            ),
            default=0,
        )
        self.pending = content[-held:] if held else ""
        safe = content[:-held] if held else content
        self.text += safe
        if choice.finish_reason is not None:
            expected = "tool_calls" if self.calls else "stop"
            if choice.finish_reason != expected or self.pending:
                raise InvalidModelResponse()
            self.stopped = True
        return safe

    def _call(self, fragment: ToolCallDelta) -> None:
        function = fragment.function or FunctionDelta()
        if fragment.index == len(self.calls):  # First fragment of the next call.
            if fragment.type not in {None, "function"} or not function.name:
                raise InvalidModelResponse()
            self.calls.append(
                {
                    "id": fragment.id or f"call_{fragment.index}",
                    "name": function.name,
                    "arguments": "",
                }
            )
        elif fragment.index > len(self.calls) or fragment.id or function.name or fragment.type:
            raise InvalidModelResponse()  # Skipped index, or a second header for one call.
        call = self.calls[fragment.index]
        call["arguments"] += function.arguments or ""
        if len(call["arguments"]) > MAX_ARGUMENTS:
            raise InvalidModelResponse()

    def result(self) -> str:
        if not self.done or self.calls:
            raise InvalidModelResponse()
        return self.text.strip()

    def outcome(self) -> str | ToolCalls:
        """The text answer, or the proposed calls (any text alongside them is dropped)."""
        if not self.done:
            raise InvalidModelResponse()
        if not self.calls:
            return self.result()
        try:
            return ToolCalls(calls=tuple(ToolCall(**call) for call in self.calls))
        except ValidationError:
            raise InvalidModelResponse() from None
