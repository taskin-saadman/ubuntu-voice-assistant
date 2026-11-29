"""Validate model tool proposals and bind confirmations to exact arguments."""

import asyncio
import hashlib
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from voice_assistant.agent.tools import Permission, Tool, ToolRegistry
from voice_assistant.contracts import Schema, ToolCall


@dataclass(frozen=True)
class Proposal:
    """A call to an allowlisted tool whose arguments passed validation."""

    call: ToolCall
    tool: Tool[Any]
    arguments: Schema
    digest: str

    @property
    def needs_confirmation(self) -> bool:
        return self.tool.permission is Permission.CONFIRM

    def describe(self) -> str:
        try:
            text = self.tool.describe(self.arguments).strip()
        except Exception:
            text = ""
        return (text or f"Run {self.tool.name}")[:300]


@dataclass(frozen=True)
class Rejected:
    call: ToolCall
    reason: str


def digest(name: str, arguments: Schema) -> str:
    canonical = json.dumps(
        {"tool": name, "arguments": arguments.model_dump(mode="json")},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class ToolPolicy:
    """Only registered tools with schema-valid arguments become proposals."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def check(self, call: ToolCall) -> Proposal | Rejected:
        tool = self.registry.get(call.name)
        if tool is None:
            return Rejected(call, "Unknown tool. Use only the tools provided.")
        try:
            raw: object = json.loads(call.arguments or "{}")
        except ValueError:
            return Rejected(call, f"Arguments for {tool.name} must be a JSON object.")
        if not isinstance(raw, dict):
            return Rejected(call, f"Arguments for {tool.name} must be a JSON object.")
        try:
            arguments = tool.arguments.model_validate(raw)
        except ValidationError as error:
            # Field names only: pydantic messages can echo the rejected input.
            fields = sorted({".".join(map(str, e["loc"])) or "arguments" for e in error.errors()})
            return Rejected(call, f"Invalid arguments for {tool.name}: {', '.join(fields)[:200]}.")
        return Proposal(call, tool, arguments, digest(tool.name, arguments))


@dataclass
class PendingConfirmation:
    id: str
    call_id: str
    digest: str
    expires_at: float
    decided: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool = False
    consumed: bool = False


class Confirmations:
    """At most one outstanding, single-use, expiring approval."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._pending: PendingConfirmation | None = None

    @property
    def pending(self) -> PendingConfirmation | None:
        return self._pending

    def request(self, proposal: Proposal, seconds: float) -> PendingConfirmation:
        self.clear()
        self._pending = PendingConfirmation(
            id=secrets.token_urlsafe(16),
            call_id=proposal.call.id,
            digest=proposal.digest,
            expires_at=self._clock() + seconds,
        )
        return self._pending

    def resolve(self, confirmation_id: str, approve: bool) -> bool:
        """Record a decision; False when the ID is stale, already decided or expired."""
        pending = self._pending
        if (
            pending is None
            or pending.decided.is_set()
            or not secrets.compare_digest(pending.id, confirmation_id)
        ):
            return False
        if self._clock() >= pending.expires_at:
            pending.decided.set()
            return False
        pending.approved = approve
        pending.decided.set()
        return True

    def consume(self, pending: PendingConfirmation, proposal: Proposal) -> bool:
        """True exactly once, for an approval of these same validated arguments."""
        allowed = (
            pending is self._pending
            and pending.approved
            and not pending.consumed
            and pending.call_id == proposal.call.id
            and secrets.compare_digest(pending.digest, proposal.digest)
        )
        pending.consumed = True
        self._pending = None
        return allowed

    def clear(self) -> None:
        if self._pending is not None:
            self._pending.consumed = True
            self._pending.decided.set()
        self._pending = None


# Whole replies only: "yes but not now" or a misheard word is not approval.
APPROVALS = frozenset(
    {"yes", "yes please", "yeah", "yep", "sure", "confirm", "do it", "yes do it", "go ahead"}
)


def spoken_approval(transcript: str) -> bool:
    """True only for a short, unambiguous yes; anything else counts as no."""
    words = "".join(c if c.isalnum() or c.isspace() else " " for c in transcript.lower())
    return " ".join(words.split()) in APPROVALS
