# Agentic assistant plan

Status: steps 1–3 (tool framework, LLM tool calling, confirmation UI) implemented; steps 4–7 not started. This plan turns the voice assistant into an agent
that can carry out simple desktop actions by voice. It builds on the accepted Phase 5
push-to-talk flow and follows the tool-safety rules in `AGENTS.md`.

## Goal

> "Open Firefox and turn the volume down." → the assistant does both, then says so.

The normal flow becomes:

```text
idle → listening → transcribing → thinking → acting → thinking → speaking → idle
```

`acting` already exists in `state.py` with the right transitions; nothing uses it yet.

## Decisions already made

| Question | Decision |
| --- | --- |
| First capabilities | Open apps and websites; timers, reminders and notes; system and media controls |
| When to ask first | Only risky actions. Harmless ones run straight away |
| How to answer a confirmation | Voice ("yes"/"no" with push-to-talk) or Confirm/Cancel buttons |
| Multi-step requests | Yes, capped at **3 tool calls per request** |

Not in scope: shell access, file access outside the assistant's own notes folder,
web browsing or reading page content, sending messages, installing software, wake
word, and long-term memory.

## Tools for version 1

Each tool is a named entry in a fixed allowlist with a Pydantic argument schema,
validation, a timeout, a structured result and an explicit permission class.
Commands run as fixed argument arrays with `shell=False`; model text is never
turned into command text.

| Tool | Arguments | Runs via | Permission |
| --- | --- | --- | --- |
| `open_app` | `app` (must match an installed `.desktop` entry) | `gtk-launch <id>` | safe |
| `open_website` | `site` from a user-editable bookmark list | `xdg-open https://…` | safe |
| `open_url` | any `https://` URL the model proposes | `xdg-open` | **confirm** (the model could make one up or put data in it) |
| `set_volume` | `level` 0–100, or `change` ±, or `mute` | `wpctl` on `@DEFAULT_AUDIO_SINK@` | safe |
| `media_control` | `play`/`pause`/`next`/`previous` | MPRIS over `gdbus` (no new package) | safe |
| `set_brightness` | `level` 5–100 | `brightnessctl` | safe |
| `lock_screen` | none | `loginctl lock-session` | **confirm** |
| `start_timer` | `duration` ≤ 24 h, optional `label` | in-backend scheduler | safe |
| `set_reminder` | `time` (today/tomorrow), `text` | in-backend scheduler | safe |
| `list_timers_reminders` | none | scheduler | safe |
| `cancel_timer_reminder` | `id` | scheduler | **confirm** (deletes data) |
| `add_note` | `text`, optional `title` | append-only file in the notes folder | safe |
| `read_notes` | optional `query` | notes folder | safe |
| `delete_note` | `id` | notes folder | **confirm** |

When a timer or reminder is due, the assistant shows a desktop notification
(`notify-send`) and speaks it once nothing else is playing. Timers, reminders and
notes live under `~/.local/share/ubuntu-voice-assistant/agent/`. Every path is
checked to stay inside that folder, with symlink checks. These are the only things
written to disk, and the README will say so.

## How a request runs

1. **Transcribe** as today.
2. **Plan.** Send the conversation plus the tool schemas to Qwen through llama.cpp's
   OpenAI-compatible `tools` parameter. The server already runs with `--jinja`, which
   enables Qwen3's tool-call template. The stream parser currently *rejects*
   `tool_calls`; it changes to collect them and keeps rejecting reasoning markup.
3. **Check.** Each proposed call goes through the policy. Unknown tool or invalid
   arguments: rejected, and the error goes back to the model. Safe: run it.
   Risky: ask first.
4. **Act.** Enter `acting`, run the tool with its timeout, emit `tool_started` and
   `tool_finished` events, and add the structured result to the turn as a `tool` message.
5. **Loop** back to step 2 until the model answers in plain text, stopping after 3
   tool calls. Hitting the cap produces a spoken "I stopped after three steps".
6. **Speak** the final answer as today.

Stop or Escape during `acting` cancels the running tool and skips any remaining
steps. Steps that already ran are reported, not undone.

## Confirmations

- The turn pauses in `acting` with a pending confirmation. The pending action stores
  a hash of its exact, validated arguments, a random ID and a **30-second** expiry.
- The assistant speaks a short question ("Lock the screen?"), and the UI shows a
  confirmation panel with the tool name, its arguments in plain words, and
  Confirm/Cancel buttons.
- **Button:** a new authenticated WebSocket control, `confirm {id, approve}`.
- **Voice:** holding push-to-talk while a confirmation is pending records a short
  reply. Only a strict phrase list counts as approval ("yes", "yes please",
  "confirm", "do it"). Anything else, silence or a timeout counts as **no**, because
  Whisper can mishear words. Hearing "no" or "cancel" declines.
- Expiry, a declined answer, changed arguments, disconnect or microphone-off all
  prevent the action from running. The model is told the action was declined and
  says so.

## Code changes by layer

| Layer | Change |
| --- | --- |
| `agent/tools.py` (new) | `Tool` protocol, `Permission` enum, registry, argument and result models |
| `agent/policy.py` (new) | Allowlist check, classification, confirmation tokens with expiry and argument hash |
| `agent/system.py`, `agent/scheduler.py`, `agent/notes.py` (new) | The tools above |
| `contracts.py` | `LanguageModel.respond` can return `Answer \| ToolCalls`; add a `tool` message role kept within the turn |
| `llm/client.py`, `llm/stream.py` | Send `tools`; parse streamed `tool_calls`; system prompt describes the tools instead of "you have no tools" |
| `controller.py` | Agent loop, `acting` state, step cap, confirmation wait, cancellation of running tools |
| `events.py`, `transport.py` | `tool_proposed`, `tool_started`, `tool_finished`, `confirmation_requested/resolved` events; `confirm` control |
| `desktop/src` | "Acting" orb state, tool activity rows in the transcript, confirmation panel, list of upcoming timers and reminders |
| Settings | Bookmark list, and which apps can be opened (all installed by default) |

Logs record tool names, outcomes and timings only, never arguments, notes or transcripts.

## Build order

1. **Tool framework.** Registry, policy, confirmation tokens, controller loop and
   events, tested with inert fake tools. No real actions yet.
2. **LLM tool calling.** Streamed `tool_calls` parsing and a context budget that
   includes the tool schemas, then a quick check with the real Qwen that it picks
   the right tool for about 20 sample phrases.
3. **Desktop UI.** Acting state, tool activity, confirmation panel and voice confirmation.
4. **System and media tools.** Volume, media, brightness, lock screen.
5. **Apps and websites.** `.desktop` scan, bookmarks, `open_url` with confirmation.
6. **Timers, reminders, notes.** Scheduler, notifications, spoken alerts, notes folder.
7. **Acceptance and docs.** Manual checklist on the laptop; update architecture,
   setup and verification docs.

Each step is its own PR with CI, like phases 3–5.

Step 2 result: with the schema wording now in `backend/evals/tool_choice.py`, Qwen
chose correctly in 130 of 130 trials. Steps 4–6 must reuse those descriptions. See
[verification](verification.md#agent-step-2-tool-calling-with-the-local-qwen).

## Tests (in addition to today's suite)

- Unknown tool, extra or invalid arguments, and oversized arguments are rejected.
- A risky tool never runs without a matching, unexpired confirmation; replaying a
  token, changing arguments after approval, and expiry all block it.
- Voice confirmation: misheard or unclear replies count as "no".
- Step cap enforced; cancellation during `acting` stops the tool and the loop.
- Fragmented and malformed streamed `tool_calls`; reasoning markup still rejected.
- Notes paths stay inside the folder (traversal and symlink tests).
- Every subprocess call is an argument array with `shell=False`, and model text
  never reaches an option position (e.g. an app name starting with `-`).
- Scheduler: due-time maths, restart persistence, alert queued behind a busy turn.

## Risks

| Risk | Mitigation |
| --- | --- |
| Qwen3-4B picks the wrong tool or invents arguments | Few, narrowly named tools; strict validation; risky tools confirm; measure on sample phrases in step 2 before building UI. If accuracy is poor, try constrained JSON output (llama.cpp `json_schema`) before considering a bigger model. |
| Tool schemas crowd the 4096-token context | Keep descriptions terse and measure their token cost. Only offer tools again after a tool call if needed. |
| A second model call after each action adds latency | Simple single actions can use a short fixed confirmation sentence ("Done, volume is at 40%") without another model call. |
| Speaking a confirmation question while the user is about to talk | Hold-to-talk interrupts speech playback, as Stop does today. |
| Reminders introduce disk writes and background work | One small JSON file, bounded size, no transcripts; scheduler stops cleanly with the backend. |

## Known issue for step 5: focus loss cancels the turn

Switching away from the window turns the microphone off, and mic-off cancels the
whole turn. That is the existing privacy rule. When `open_app` or `open_website`
opens a window, that window takes focus, so the assistant would cancel its own
reply after acting. Before step 5, decide on a fix, for example: let focus loss
stop only recording, not the work after it; or have the backend ignore one blur
right after it launches a window. Keep Escape and Stop cancelling everything.

## Open questions

- Should timers and reminders still fire while the desktop window is closed but the
  backend is running? (Proposed: yes, as a notification only.)
- Should the bookmark list start empty or come with a few common sites?
