# Ubuntu Voice Assistant

A private, fully offline voice assistant for Ubuntu: speak, get a transcript
(faster-whisper), an answer (Qwen3-4B via llama.cpp), and a spoken reply (Piper),
all on-device.

**Stack:** Python/FastAPI backend, React + Tauri 2 desktop app, CI via GitHub Actions.

<!-- TODO: record a short demo (push-to-talk, transcript, streamed reply, spoken answer) and save it as docs/demo.gif -->
![Demo](docs/demo.gif)

## Quick start

The full assistant runs as three local processes: a llama.cpp server for Qwen, the
Python backend, and the desktop app. The
[desktop development guide](docs/desktop-development.md) walks through each step:

1. [Start Qwen](docs/desktop-development.md#start-qwen) with llama.cpp.
2. [Start the backend](docs/desktop-development.md#start-the-backend) and copy the
   connection key it prints.
3. Open the [native Tauri window](docs/desktop-development.md#native-tauri-development-window)
   or the [browser preview](docs/desktop-development.md#browser-development-preview),
   paste the key, load the speech model, enable the microphone, and hold to talk.

First-time setup (Python environment, models, audio devices) is covered in
[Development with uv](#development-with-uv) and
[Ubuntu audio setup](docs/setup-ubuntu.md).

## What works

- Push-to-talk recording from the desktop app, with input-device selection
- Local Whisper transcription with Silero silence filtering
- Streamed Qwen replies with follow-up context across turns
- Piper speech playback with output-device selection
- Stop and Escape cancellation of recording, generation, and playback
- Recovery when the Qwen server goes down, without restarting the backend
- Runs with Wi-Fi disabled; no network access is needed after setup
- AirPods (Bluetooth) input and output

## Known limitations

- Speech recognition occasionally mishears words.
- Real GPU, microphone, and playback checks are verified manually on the target
  laptop, not in CI. CI uses fake adapters and synthetic audio.

See the [verification results and limitations](docs/verification.md) for the full
record of hardware, models, and acceptance checks.

## What's next

<!-- TODO: fill in the roadmap -->
- _Roadmap coming soon._

## Documentation

- [Architecture and lifecycle](docs/architecture.md): controller interfaces, event
  schemas, cancellation, and error recovery
- [Desktop development](docs/desktop-development.md): running the full assistant and
  manual acceptance checklists
- [Ubuntu audio setup](docs/setup-ubuntu.md): device enumeration, model requirements,
  and audio diagnostics
- [Verification results](docs/verification.md): what was tested on the target laptop
  and how
- [Development tooling](docs/development-tooling.md): licenses, network access, and
  the CI/CD roadmap

## Development with uv

Use **uv 0.12.18** for Python environments, dependencies and commands. Follow the
[official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/)
if it is not installed. Run these commands from the repository root:

```bash
uv python install
uv sync --locked --dev
uv run --locked yamllint --strict .github .yamllint.yaml
uv run --locked zizmor --offline --no-progress .github/workflows
uv run --locked ruff check backend
uv run --locked ruff format --check backend
uv run --locked mypy
uv run --locked pytest -W error
```

`.python-version` selects Python 3.12; `pyproject.toml` pins uv and declares
dependencies; `uv.lock` records exact resolutions. uv creates `.venv` automatically.
Use `uv add <package>` or `uv add --dev <package>` for reviewed dependency changes,
and include both the manifest and lockfile in the change. Use `uv run` for
backend commands. Node/npm and Cargo manage the frontend and Tauri dependencies;
see the [desktop development guide](docs/desktop-development.md).

Tests exercise complete simulated turns with fake adapters and synthetic audio;
they require no GPU, model downloads or microphone access.

## Developer notes

These are diagnostic tools for working on individual parts of the pipeline. To run
the full assistant, use the [Quick start](#quick-start) instead.

### Microphone-to-transcript diagnostic

Run an explicit five-second microphone-to-transcript check with your current input
device index:

```bash
uv run --offline --locked python -m voice_assistant.transcribe --device 23 --seconds 5
```

The model loads before capture opens. Speak when `State: listening` appears.
Ctrl+C cancels and releases resources. This diagnostic displays the transcript in
your terminal and writes no recordings or history files. See
[Ubuntu audio setup](docs/setup-ubuntu.md) for device enumeration, local model
requirements, silence/recovery checks and limitations. The
[speech and playback checklist](docs/desktop-development.md#phase-5-speech-and-playback-acceptance)
covers output selection, cancellation and failure recovery in the desktop app.

### Health diagnostic server

A lightweight, read-only server for checking that the backend process starts and
serves HTTP. It does not load models or open audio devices, so it is not the way to
run the assistant.

```bash
uv run --locked python -m voice_assistant
```

It binds to `127.0.0.1:8765` (stop it before starting the desktop backend, which
uses the same port). In another terminal:

```bash
curl --include http://127.0.0.1:8765/health
curl --include http://127.0.0.1:8765/ready
```

`/health` returns 200 while the process is serving. Because this server runs
without any engines attached, `/ready` returns 503 and reports each component as
`not_configured`; that is expected here. Stop the server with Ctrl+C. It exposes no
microphone controls, transcripts or tool execution.

## GitHub Actions

The `CI` workflow runs on pull requests, pushes to `main`, and manual dispatch.
It installs locked dependencies, validates YAML and workflow security, and runs
backend linting, formatting, strict type checks and tests. Actions
are pinned to commit hashes; the token has read-only repository access and
checkout credentials are not persisted. No secrets are required.

The workflow becomes available after these files are committed and pushed to
GitHub with Actions enabled. Manual dispatch requires the workflow on the default
branch. After its first successful run, `Repository checks` can be selected as a
required check in a branch ruleset. These repository settings have not been changed.

The `Desktop checks` job installs locked npm dependencies, tests controls, builds
the frontend and checks the native Tauri shell with Rust 1.98.1 and Ubuntu development
libraries. Its first hosted run is pending. Hosted CI uses fake adapters and synthetic
fixtures; real GPU, microphone, playback and offline acceptance checks remain
target-laptop verification. Delivery automation is deferred until the first working
milestone; this workflow does not publish releases.

See [development tooling notes](docs/development-tooling.md) for licenses,
network access and the CI/CD roadmap.
