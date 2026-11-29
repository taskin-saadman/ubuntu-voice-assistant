import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
from voice_assistant.contracts import (
    ContextLimitExceeded,
    InvalidModelResponse,
    Message,
    ToolCall,
    ToolCalls,
    ToolExchange,
    ToolModel,
    ToolSpec,
)
from voice_assistant.llm.client import TOOL_SYSTEM_PROMPT, LlamaClient
from voice_assistant.llm.models import LlamaSettings
from voice_assistant.llm.stream import AnswerParser, sse_data


def event(content: str = "", finish: str | None = None, **extra: object) -> str:
    return json.dumps(
        {
            "choices": [
                {"index": 0, "delta": {"content": content, **extra}, "finish_reason": finish}
            ]
        },
        ensure_ascii=False,
    )


def wire(*events: str) -> bytes:
    return "".join(f"data: {item}\r\n\r\n" for item in events).encode()


class Stream(httpx.AsyncByteStream):
    def __init__(self, data: bytes, *, blocked: bool = False) -> None:
        self.data = data
        self.closed = False
        self.entered = asyncio.Event()
        self.blocked = blocked

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for byte in self.data:
            yield bytes([byte])
        self.entered.set()
        if self.blocked:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


class Server:
    def __init__(self, stream: Stream | None = None) -> None:
        self.stream = stream or Stream(wire(event("Hello café 👋"), event(finish="stop"), "[DONE]"))
        self.calls: list[httpx.Request] = []
        self.prompts: list[dict[str, object]] = []
        self.tokens = 100
        self.trim = False
        self.failure = ""

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        assert request.url.host == "127.0.0.1"
        path = request.url.path
        if self.failure == "redirect":
            return httpx.Response(307, headers={"location": "https://example.invalid/private"})
        if self.failure == "offline":
            raise httpx.ConnectError("private native error", request=request)
        if self.failure == "unavailable":
            return httpx.Response(503, json={"error": "private server detail"})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/apply-template":
            self.prompts.append(json.loads(request.content))
            return httpx.Response(200, json={"prompt": "synthetic template"})
        if path == "/tokenize":
            count = self.tokens
            if self.trim and len(self.prompts[-1]["messages"]) > 2:  # type: ignore[arg-type]
                count = 4096
            return httpx.Response(200, json={"tokens": [1] * count})
        assert path == "/v1/chat/completions"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=self.stream
        )

    def client(self, timeout: float = 55) -> LlamaClient:
        return LlamaClient(
            LlamaSettings(timeout=timeout), transport=httpx.MockTransport(self.handle)
        )


QUESTION = (Message(role="user", content="Synthetic question"),)


async def test_unicode_stream_and_request_options() -> None:
    server = Server()
    client = server.client()
    pieces: list[str] = []
    try:
        assert await client.available()
        assert await client.respond(QUESTION, pieces.append) == "Hello café 👋"
        assert "".join(pieces) == "Hello café 👋"
        body = json.loads(server.calls[-1].content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["reasoning_format"] == "deepseek" and body["stream"] is True
        assert body["max_tokens"] == 384 and "tools" not in body
        assert server.stream.closed
    finally:
        await client.close()


async def test_context_drops_old_pairs_and_orphan_messages_without_changing_history() -> None:
    server = Server()
    server.trim = True
    client = server.client()
    history = (
        Message(role="assistant", content="orphan"),
        Message(role="user", content="failed"),
        Message(role="user", content="old question"),
        Message(role="assistant", content="old answer"),
        *QUESTION,
    )
    try:
        await client.respond(history)
        assert len(server.prompts) == 2
        first = server.prompts[0]["messages"]
        assert isinstance(first, list) and len(first) == 4
        assert "failed" not in json.dumps(first) and "orphan" not in json.dumps(first)
        assert len(history) == 5
        assert len(server.prompts[-1]["messages"]) == 2  # type: ignore[arg-type]
    finally:
        await client.close()


async def test_oversized_latest_prompt_is_rejected_without_generation() -> None:
    server = Server()
    server.tokens = 4096
    client = server.client()
    try:
        with pytest.raises(ContextLimitExceeded):
            await client.respond(QUESTION)
        assert all(r.url.path != "/v1/chat/completions" for r in server.calls)
    finally:
        await client.close()


@pytest.mark.parametrize("failure", ["offline", "unavailable", "redirect"])
async def test_server_failure_and_redirect_are_safe(failure: str) -> None:
    server = Server()
    server.failure = failure
    client = server.client()
    try:
        assert not await client.available()
        with pytest.raises(RuntimeError, match="Local language model unavailable") as caught:
            await client.respond(QUESTION)
        assert "private" not in str(caught.value)
        assert len(server.calls) == 2  # Redirect never followed.
    finally:
        await client.close()


@pytest.mark.parametrize(
    "data",
    [
        wire(event("partial")),
        wire(event("partial", finish="length"), "[DONE]"),
        wire(event(finish="stop"), "[DONE]"),
        wire(event("answer"), "[DONE]"),
        wire(event("answer"), event(finish="tool_calls"), "[DONE]"),
        wire(event(reasoning_content="private reasoning")),
        wire(event(tool_calls=[{"id": "bad"}])),
        wire(event("<think>private</think>")),
        wire("{broken"),
        wire(event("x" * 8193)),
        wire(event("unsafe\x00")),
        wire(event("answer", role="user")),
        wire(json.dumps({"error": "failure", "choices": []})),
    ],
)
async def test_malformed_incomplete_or_control_output_is_rejected(data: bytes) -> None:
    server = Server(Stream(data))
    client = server.client()
    try:
        with pytest.raises(InvalidModelResponse):
            await client.respond(QUESTION)
        assert server.stream.closed
    finally:
        await client.close()


@pytest.mark.parametrize(
    "marker", ["<think>", "</think>", "<|im_start|>", "<tool_call>", "[TOOL_CALLS]"]
)
def test_split_markers_are_never_emitted(marker: str) -> None:
    for split in range(1, len(marker)):
        parser = AnswerParser()
        emitted = ""
        with pytest.raises(InvalidModelResponse):
            emitted += parser.feed(event(marker[:split]))
            emitted += parser.feed(event(marker[split:] + "private"))
        assert not emitted


async def test_cancellation_closes_stream_and_allows_retry() -> None:
    server = Server(Stream(wire(event("partial")), blocked=True))
    client = server.client()
    task = asyncio.create_task(client.respond(QUESTION))
    try:
        await asyncio.wait_for(server.stream.entered.wait(), 1)
        with pytest.raises(RuntimeError, match="already active"):
            await client.respond(QUESTION)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert server.stream.closed
        server.stream = Stream(wire(event("retry", finish="stop"), "[DONE]"))
        assert await client.respond(QUESTION) == "retry"
    finally:
        task.cancel()
        await client.close()


async def test_total_deadline_closes_stalled_stream() -> None:
    server = Server(Stream(b"", blocked=True))
    client = server.client(timeout=0.01)
    try:
        with pytest.raises(TimeoutError):
            await client.respond(QUESTION)
        assert server.stream.closed
    finally:
        await client.close()


@pytest.mark.parametrize("data", [b"data: " + b"x" * 32769, b"data: \xff\n\n", b"data: unfinished"])
async def test_sse_bounds_and_utf8(data: bytes) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield data

    with pytest.raises(InvalidModelResponse):
        async for _ in sse_data(chunks()):
            pass


@pytest.mark.parametrize("payload", [{}, {"prompt": None}, {"prompt": ""}])
async def test_invalid_template_response(payload: dict[str, object]) -> None:
    client = LlamaClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload)))
    try:
        with pytest.raises(InvalidModelResponse):
            await client.respond(QUESTION)
    finally:
        await client.close()


@pytest.mark.parametrize("tokens", [None, [], [True], [-1], ["1"]])
async def test_invalid_tokenizer_response(tokens: object) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        payload = (
            {"prompt": "template"} if request.url.path == "/apply-template" else {"tokens": tokens}
        )
        return httpx.Response(200, json=payload)

    client = LlamaClient(transport=httpx.MockTransport(handle))
    try:
        with pytest.raises(InvalidModelResponse):
            await client.respond(QUESTION)
    finally:
        await client.close()


async def test_valid_sse_comments_multiline_json_and_usage() -> None:
    content = (
        ': heartbeat\n\ndata: {"choices":\n'
        'data: [{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    )
    stream = Stream(content.encode() + wire('{"choices":[],"usage":{"total_tokens":2}}', "[DONE]"))
    client = Server(stream).client()
    try:
        assert await client.respond(QUESTION) == "ok"
    finally:
        await client.close()


async def test_large_multibyte_history_is_bounded_before_template_request() -> None:
    server = Server()
    client = server.client()
    history = (
        tuple(
            Message(role=role, content="語" * 8192)
            for role in ("user", "assistant", "user", "assistant")
        )
        + QUESTION
    )
    try:
        await client.respond(history)
        messages = server.prompts[0]["messages"]
        assert isinstance(messages, list) and len(messages) == 4
        assert len(server.calls[0].content) < 66000
    finally:
        await client.close()


async def test_exact_context_boundary_reserves_output_and_margin() -> None:
    server = Server()
    server.tokens = 4096 - 384 - 32
    client = server.client()
    try:
        assert await client.respond(QUESTION)
        server.tokens += 1
        with pytest.raises(ContextLimitExceeded):
            await client.respond(QUESTION)
    finally:
        await client.close()


# Tool calling

TOOLS = (
    ToolSpec(
        name="set_volume",
        description="Set speaker volume.",
        parameters={
            "type": "object",
            "properties": {"level": {"type": "integer"}},
            "required": ["level"],
            "additionalProperties": False,
        },
    ),
)


def tool(index: int, arguments: str = "", **header: object) -> dict[str, object]:
    """One streamed tool-call fragment, shaped like llama.cpp's OpenAI-compatible output."""
    fragment: dict[str, object] = {"index": index, "function": {"arguments": arguments}}
    if "name" in header:
        fragment.update(id=header.get("id", f"id{index}"), type=header.get("type", "function"))
        fragment["function"] = {"name": header["name"], "arguments": arguments}
    return fragment


def calls_event(*fragments: dict[str, object], finish: str | None = None, **extra: object) -> str:
    delta = {"tool_calls": list(fragments), **extra}
    return json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


TWO_CALLS = wire(
    json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]}),
    calls_event(tool(0, "{", name="set_volume", id="a")),
    calls_event(tool(0, '"level"')),
    calls_event(tool(0, ": 3")),
    calls_event(tool(0, "0}")),
    calls_event(tool(1, '{"app": "Fire', name="open_app", id="b")),
    calls_event(tool(1, 'fox"}')),
    calls_event(finish="tool_calls"),
    "[DONE]",
)


async def test_fragmented_tool_calls_are_assembled() -> None:
    server = Server(Stream(TWO_CALLS))
    client = server.client()
    try:
        reply = await client.respond_with_tools(QUESTION, (), TOOLS)
        assert reply == ToolCalls(
            calls=(
                ToolCall(id="a", name="set_volume", arguments='{"level": 30}'),
                ToolCall(id="b", name="open_app", arguments='{"app": "Firefox"}'),
            )
        )
        body = json.loads(server.calls[-1].content)
        assert body["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "set_volume",
                    "description": "Set speaker volume.",
                    "parameters": TOOLS[0].parameters,
                },
            }
        ]
        assert body["messages"][0]["content"] == TOOL_SYSTEM_PROMPT
        assert server.prompts[-1]["tools"] == body["tools"]  # Counted in the context budget.
        assert server.stream.closed
    finally:
        await client.close()


async def test_text_answer_with_tools_offered_and_without_tools() -> None:
    for tools in (TOOLS, ()):
        server = Server()
        client = server.client()
        pieces: list[str] = []
        try:
            assert await client.respond_with_tools(QUESTION, (), tools, pieces.append) == (
                "Hello café 👋"
            )
            assert "".join(pieces) == "Hello café 👋"
            body = json.loads(server.calls[-1].content)
            assert ("tools" in body) is bool(tools)
            assert body["messages"][0]["content"] == TOOL_SYSTEM_PROMPT
        finally:
            await client.close()


async def test_text_before_tool_calls_is_dropped_and_missing_ids_are_filled() -> None:
    server = Server(
        Stream(
            wire(
                event("Sure, "),
                calls_event({"index": 0, "function": {"name": "set_volume", "arguments": "{}"}}),
                calls_event(finish="tool_calls"),
                "[DONE]",
            )
        )
    )
    client = server.client()
    try:
        reply = await client.respond_with_tools(QUESTION, (), TOOLS)
        assert reply == ToolCalls(calls=(ToolCall(id="call_0", name="set_volume", arguments="{}"),))
    finally:
        await client.close()


async def test_exchanges_follow_the_request_and_are_never_dropped() -> None:
    server = Server()
    client = server.client()
    call = ToolCall(id="a", name="set_volume", arguments='{"level": 30}')
    exchange = ToolExchange(call=call, result='{"ok": true, "result": "Volume 30%"}')
    history = (
        Message(role="user", content="old question"),
        Message(role="assistant", content="old answer"),
        *QUESTION,
    )
    try:
        await client.respond_with_tools(history, (exchange,), ())
        messages = json.loads(server.calls[-1].content)["messages"]
        assert [m["role"] for m in messages] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
            "tool",
        ]
        assert messages[4]["tool_calls"] == [
            {
                "id": "a",
                "type": "function",
                "function": {"name": "set_volume", "arguments": call.arguments},
            }
        ]
        assert messages[5] == {"role": "tool", "tool_call_id": "a", "content": exchange.result}

        server.tokens = 4096  # Exchanges must fit; only older pairs may be dropped.
        with pytest.raises(ContextLimitExceeded):
            await client.respond_with_tools(history, (exchange,), TOOLS)
        assert all(len(p["messages"]) >= 4 for p in server.prompts[1:])  # type: ignore[arg-type]
    finally:
        await client.close()


HEADER = tool(0, "{}", name="set_volume")


@pytest.mark.parametrize(
    "data",
    [
        wire(
            calls_event(tool(1, "{}", name="set_volume")),
            calls_event(finish="tool_calls"),
            "[DONE]",
        ),
        wire(calls_event(HEADER), calls_event(HEADER), calls_event(finish="tool_calls"), "[DONE]"),
        wire(calls_event(tool(0, "{}")), calls_event(finish="tool_calls"), "[DONE]"),
        wire(calls_event(tool(0, "{}", name="set_volume", type="code")), "[DONE]"),
        wire(calls_event(HEADER), calls_event(finish="stop"), "[DONE]"),
        wire(calls_event(HEADER), calls_event(finish="length"), "[DONE]"),
        wire(calls_event(HEADER), "[DONE]"),
        wire(event("answer", finish="tool_calls"), "[DONE]"),
        wire(calls_event(tool(0, "x" * 4097, name="set_volume"))),
        wire(calls_event(HEADER), *[calls_event(tool(0, "x" * 4000))] * 2),
        wire(calls_event(tool(8, "{}", name="set_volume"))),
        wire(calls_event(HEADER, reasoning="private")),
        wire(event(reasoning_content="private"), calls_event(HEADER, finish="tool_calls")),
        wire(event(function_call={"name": "set_volume"})),
        wire(event("<tool_call>{}</tool_call>", finish="stop"), "[DONE]"),
    ],
)
async def test_malformed_tool_calls_are_rejected(data: bytes) -> None:
    server = Server(Stream(data))
    client = server.client()
    try:
        with pytest.raises(InvalidModelResponse):
            await client.respond_with_tools(QUESTION, (), TOOLS)
        assert server.stream.closed
    finally:
        await client.close()


async def test_tool_calls_are_rejected_when_no_tools_were_offered() -> None:
    for offered in ((), None):
        server = Server(Stream(TWO_CALLS))
        client = server.client()
        try:
            with pytest.raises(InvalidModelResponse):
                if offered is None:
                    await client.respond(QUESTION)
                else:
                    await client.respond_with_tools(QUESTION, (), offered)
        finally:
            await client.close()


def test_client_satisfies_tool_model_protocol() -> None:
    assert isinstance(LlamaClient(), ToolModel)


def test_oversized_arguments_stop_the_stream_immediately() -> None:
    parser = AnswerParser(tools=True)
    parser.feed(calls_event(HEADER))
    parser.feed(calls_event(tool(0, "x" * 4000)))
    with pytest.raises(InvalidModelResponse):
        parser.feed(calls_event(tool(0, "x" * 100)))


async def test_calls_from_one_reply_are_grouped_into_one_message() -> None:
    server = Server()
    client = server.client()

    def exchange(id: str, step: int) -> ToolExchange:
        call = ToolCall(id=id, name="set_volume", arguments="{}")
        return ToolExchange(call=call, step=step, result=f'{{"ok": true, "result": "{id}"}}')

    try:
        await client.respond_with_tools(
            QUESTION, (exchange("a", 0), exchange("b", 0), exchange("c", 1)), ()
        )
        messages = json.loads(server.calls[-1].content)["messages"][2:]
        assert [(m["role"], m.get("tool_call_id")) for m in messages] == [
            ("assistant", None),
            ("tool", "a"),
            ("tool", "b"),
            ("assistant", None),
            ("tool", "c"),
        ]
        assert [c["id"] for c in messages[0]["tool_calls"]] == ["a", "b"]
        assert [c["id"] for c in messages[3]["tool_calls"]] == ["c"]
    finally:
        await client.close()
