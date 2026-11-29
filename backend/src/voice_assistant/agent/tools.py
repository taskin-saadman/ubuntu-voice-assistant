"""Named, typed tools and the fixed registry the model may choose from."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any

from pydantic import Field

from voice_assistant.contracts import TOOL_NAME, Schema, ToolSpec

MAX_TOOLS = 16
MAX_TIMEOUT = 30.0
Scalar = Annotated[str, Field(max_length=120)] | int | float | bool | None


class Permission(StrEnum):
    SAFE = "safe"  # Runs without asking: reversible, local, no data loss.
    CONFIRM = "confirm"  # Needs the user's approval of these exact arguments first.


class ToolResult(Schema):
    """What the model and the UI see; summary is short plain text."""

    ok: bool
    summary: str = Field(min_length=1, max_length=500)
    data: dict[Annotated[str, Field(max_length=40)], Scalar] = Field(
        default_factory=dict, max_length=8
    )


class ToolError(Exception):
    """An expected failure whose message is safe to show the user and the model."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message[:500] or "The action failed."


@dataclass(frozen=True)
class Tool[A: Schema]:
    """One narrow capability.

    run receives validated arguments, must honour cancellation and must never pass
    model text to a shell. describe returns a short imperative phrase, such as
    "Lock the screen", which is shown and spoken as the question "Lock the screen?".
    """

    name: str
    description: str
    arguments: type[A]
    permission: Permission
    timeout: float
    run: Callable[[A], Awaitable[ToolResult]]
    describe: Callable[[A], str]

    def __post_init__(self) -> None:
        if not re.fullmatch(TOOL_NAME, self.name):
            raise ValueError("Tool names are lowercase identifiers")
        if not 0 < self.timeout <= MAX_TIMEOUT:
            raise ValueError("Tool timeout must be positive and bounded")
        self.spec()  # Fail at registration, not mid-turn, if the schema is unusable.

    def spec(self) -> ToolSpec:
        schema = _strip_titles(self.arguments.model_json_schema())
        return ToolSpec(name=self.name, description=self.description, parameters=schema)


def _strip_titles(value: Any) -> Any:
    # Titles duplicate property names and cost context tokens.
    if isinstance(value, dict):
        return {k: _strip_titles(v) for k, v in value.items() if k != "title"}
    if isinstance(value, list):
        return [_strip_titles(v) for v in value]
    return value


class ToolRegistry:
    """The allowlist. Anything not registered here cannot run."""

    def __init__(self, tools: tuple[Tool[Any], ...] = ()) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError("Tool names must be unique")
        if len(self._tools) >= MAX_TOOLS:
            raise ValueError("Too many tools for the model context")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(tool.spec() for tool in self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
