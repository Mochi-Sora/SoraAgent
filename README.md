<p align="center">
  <img src="https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/assets/icon.png" alt="SoraAgent" width="112">
</p>

<h1 align="center">SoraAgent</h1>

<p align="center"><strong>The self-hosted agent runtime that stays small, explicit, and yours.</strong></p>

<p align="center">
  <a href="https://github.com/Mochi-Sora/SoraAgent/releases"><img src="https://img.shields.io/badge/version-0.6.3-1f6feb" alt="Version 0.6.3"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab" alt="Python 3.11+"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--only-2ea44f" alt="AGPL-3.0-only"></a>
  <a href="https://github.com/Mochi-Sora/SoraAgent-Benchmarks"><img src="https://img.shields.io/badge/live%20benchmark%20%C2%B7%200.5.4-90.6%2F100-6f42c1" alt="Live benchmark 90.6/100 on SoraAgent 0.5.4"></a>
</p>

<p align="center">
  <a href="https://discord.gg/s8W6JfBSMH">Discord</a> ·
  <a href="https://mochi-sora.github.io/SoraOfficialWebsite/">Website</a> ·
  <a href="https://github.com/Mochi-Sora/SoraAgent-Benchmarks">Benchmarks</a> ·
  <a href="https://github.com/Mochi-Sora/SoraDesk">SoraDesk</a> ·
  <a href="./CHANGELOG.md">Changelog</a>
</p>

**SoraAgent is a model-agnostic Python agent runtime for people who want to understand, audit, and own the loop.** You bring a chat model; SoraAgent gives it tools, files, chat channels, persistent identity and memory, a calendar, a persistent state document, and a native desktop client — with approval and quality gates around consequential work. It runs on your machine or your server.

> **Benchmark status:** the public live scoreboard's latest run is **90.6/100 on SoraAgent 0.5.4** (15 suites, 116 runs, 18/18 gates passed). The harness is now **v0.12.1** (14 capability suites + 1 conformance suite, 18 gates, 54/54 conformance checks).

## At a glance

**It is**

- a small Python framework plus a CLI (`sora`), gateway (`sora-gateway`), and memory CLI (`sora-memory`);
- a model/tool loop with human approval, lazy tool discovery, and a non-executional quality gate;
- a long-running personal agent with `USER.md` / `SOUL.md` identity, conversation state, daily memory, and CortexDB-backed long-term memory;
- reachable from ten chat protocols or the [SoraDesk](https://github.com/Mochi-Sora/SoraDesk) desktop app;
- standard-library-only at its core, with optional `openai`, `memory`, `cli`, `files`, `http`, and `scientific` extras.

**It is not**

- a model, a hosted AI service, or a no-code chatbot builder;
- a desktop-only app — the desktop client is a separate front end;
- a black-box agent platform. The loop, tools, gates, and state files are inspectable Python.

**Best for**

- developers who want an agent they can embed, fork, and reason about;
- operators who want one agent across Telegram, Discord, Slack, Teams, and more;
- people who care about approvals, auditability, and local data ownership more than a polished SaaS dashboard.

## Start here

| You want to… | Go to |
| --- | --- |
| Install and get a first reply | [Quick start](#quick-start) |
| Connect a chat app | [Chat channels and the gateway](#chat-channels-and-the-gateway) |
| Use the desktop app | [SoraDesk](https://github.com/Mochi-Sora/SoraDesk) |
| Embed the agent in Python | [Quick start](#quick-start) and [`Agent`](#architecture) |
| Understand the internals | [Architecture](#architecture) and [The model/tool loop](#the-modeltool-loop-runner) |
| Configure providers, tools, memory, or channels | [Environment variables](#environment-variables) |
| See how it is tested | [Benchmarks](https://github.com/Mochi-Sora/SoraAgent-Benchmarks) and [Development](#development) |
| Ask a question or follow releases | [Discord](https://discord.gg/s8W6JfBSMH) |

## What it can do

- run a model/tool loop with native tool calls, streaming, retries, cancellation, and bounded results;
- discover tools lazily instead of dumping every schema into every prompt;
- read, write, patch, and search files; run shell commands and background processes; execute Python; search and extract the web; delegate to subagents and persistent specialists;
- hold a persistent identity, conversation state, calendar, daily logs, and consolidated long-term memory across runs;
- check in privately every few hours (`Scheduled`) and surface a single reminder or question into the conversation when there is something to say;
- serve ten chat transports with one unified conversation history and chat-native approvals;
- expose the same runtime to a native Tauri desktop client over a local or remote protocol;
- run deterministic edge-case and live-model benchmarks rather than relying on vibes.

## Why SoraAgent

- **Small core, explicit edges.** The loop is readable; safety and quality live in gates you can inspect.
- **Model freedom.** Use OpenAI, Azure, DeepSeek, Qwen, any OpenAI-compatible endpoint, or sign in with Codex (ChatGPT OAuth).
- **Chat-native.** One agent, ten transports, one persistent memory.
- **State that survives.** Identity, conversation state, daily memory, and a dreaming consolidation pass.
- **Own the stack.** Local files, local process, AGPL-3.0-only.

## Quick taste

```bash
git clone https://github.com/Mochi-Sora/SoraAgent.git
cd SoraAgent
python3 -m venv .venv
.venv/bin/pip install -e '.[cli,openai]'
.venv/bin/sora setup
.venv/bin/sora chat
```

No model key yet? Choose the offline mock provider in setup and try the full loop without network access.

---

## Table of contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Architecture](#architecture)
5. [The model/tool loop (Runner)](#the-modeltool-loop-runner)
6. [Providers](#providers)
7. [Tools](#tools)
8. [Built-in core tool pack](#built-in-core-tool-pack)
9. [Lazy tool discovery](#lazy-tool-discovery)
10. [Specialists (delegation agents)](#specialists-delegation-agents)
11. [Human approval](#human-approval)
12. [Quality gate and evaluation](#quality-gate-and-evaluation)
13. [Optional trajectory judge](#optional-trajectory-judge)
14. [Clock](#clock)
15. [Calendar](#calendar)
16. [Scheduled check-in](#scheduled-check-in)
17. [Conversation state](#conversation-state)
18. [Identity (USER.md / SOUL.md)](#identity-usermd--soulmd)
19. [Memory (CortexDB)](#memory-cortexdb)
20. [Chat channels and the gateway](#chat-channels-and-the-gateway)
21. [Command-line interfaces](#command-line-interfaces)
22. [Environment variables](#environment-variables)
23. [Project layout](#project-layout)
24. [Development](#development)
25. [SoraPlatform](#soraplatform)
26. [Changelog](#changelog)
27. [License](#license)

---

## Requirements

- Python **3.11+** (declared in `pyproject.toml`; static checks target 3.11).
  The one-line installers can install Python, `curl`/`wget`, and `tar` for you
  with the system package manager, falling back to a standalone Python build
  when your repositories only ship an older Python; `--no-deps` (`-NoDeps`) opts
  out.
- No mandatory third-party dependencies.
- Optional:
  - `openai>=1.0` for the OpenAI-compatible provider (`pip install 'sora-agent[openai]'`).
  - `zstandard>=0.22` for compressed memory backups on Python < 3.14
    (`pip install 'sora-agent[memory]'`). On Python 3.14+ the standard library
    `compression.zstd` module is used instead; without zstd support, memory
    snapshots are stored uncompressed and dreaming still works.
  - `typer`, `rich`, and `questionary` for the guided `sora` command
    (`pip install 'sora-agent[cli]'`). The core library never imports them.
  - `pypdf>=4` for PDF attachment text extraction
    (`pip install 'sora-agent[files]'`). Other attachment formats use the
    standard library; image description can use an OpenAI-compatible vision
    model or optional OCR (`pytesseract` + Pillow).
  - Telegram works over `urllib`; no `python-telegram-bot` dependency is needed.
    The other in-box channels use the same standard-library approach (Discord
    and Slack WebSockets, signed HTTP webhooks, or platform REST APIs). Signal
    requires a `signal-cli` daemon and iMessage requires a BlueBubbles server;
    both are external services, not Python dependencies.

## Installation

### One-line installer (recommended)

**macOS / Linux**

```bash
curl -fsSL https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/v0.6.3/install.sh | bash
```

**Windows (PowerShell)**

```powershell
irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/v0.6.3/install.ps1 | iex
```

Windows PowerShell 5.1 or newer; installs per-user. The macOS/Linux installer
checks for `curl`/`wget`, `tar`, and Python **3.11+**, and installs anything
missing with the system package manager: apt, dnf/yum, pacman, zypper, apk, or
brew. The Windows installer checks for Python **3.11+** and uses winget when it
is missing. On macOS/Linux the installer installs versioned Python packages when
available (including matching pip/venv packages) and falls back to a standalone
Python build through a pinned, SHA-256-verified `uv` release when the system
repositories do not ship Python 3.11+; re-runs reuse that managed runtime. Windows also bootstraps `pip` with
`ensurepip` when the interpreter lacks it. Pass
`--no-deps` (`-NoDeps`) or set `SORA_NO_DEPS=1` to manage prerequisites
yourself. The installer then downloads the latest
release (falling back to `main` when no release exists). It installs SoraAgent
into an isolated virtual environment, adds the command directory to your PATH,
verifies all console scripts, and then launches the setup wizard directly. Both
**Recommended Setup** and **Advanced Setup** include a **SoraDesk bridge** step:
it can install the matching `sora-desktop` bridge (0.3.7) into the same
environment, create a `sora-desktop` command in the installer's command
directory, and start it. The channel step is separate from the bridge step, so
SoraDesk can be used alongside Telegram or any other channel. Pass `--with-bridge` or `--no-bridge` (or set
`SORA_BRIDGE=install|skip`) to pre-answer the bridge prompt, for example:

```bash
curl -fsSL https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/v0.6.3/install.sh \
  | bash -s -- --mode recommended --with-bridge
```

The wizard offers the same two paths as `sora setup`:

- **Recommended Setup** — everything on, tuned for daily use.
- **Advanced Setup** — every optional subsystem starts off, with explicit
  safety warnings.

Pass `--mode recommended` or `--mode advanced` to skip that choice, or
`--no-setup` for automation that only installs the commands. Both modes install
the same extras set, so Advanced can enable memory, files, or the OpenAI
provider later without reinstalling. On Debian/Ubuntu
systems without `python3-venv`, the installer creates the environment without
pip and bootstraps pip inside it. Installing missing system prerequisites may
prompt for `sudo`; pass `--no-deps` to skip that step and manage them yourself.
After installation,
run `sora update` to upgrade in place; user data under `~/.sora_agent` is never
touched. Re-running the installer also works and is still required if the CLI
extra was not installed.

Uninstall removes only files the installer created: command wrappers must carry
its marker, and the install root must contain `venv/pyvenv.cfg` or the
`.sora-agent-runtime` marker for a managed standalone-Python install. Drive roots,
`$HOME`, ancestors of `$HOME`, and unrelated non-empty directories are refused.
Use `--purge` to remove `~/.sora_agent` data as well.

Common options:

```bash
# Install and start Recommended Setup (everything on)
curl -fsSL .../v0.6.3/install.sh | bash -s -- --mode recommended

# Install and start Advanced Setup (optional subsystems off)
curl -fsSL .../v0.6.3/install.sh | bash -s -- --mode advanced

# Install only; run `sora setup` yourself later
curl -fsSL .../v0.6.3/install.sh | bash -s -- --no-setup

# Do not touch system packages; fail if a prerequisite is missing
curl -fsSL .../v0.6.3/install.sh | bash -s -- --no-deps

# Core package only (no optional extras; no `sora` wizard)
curl -fsSL .../v0.6.3/install.sh | SORA_EXTRAS=none bash

# Select a branch or release tag (the v prefix is optional)
curl -fsSL .../v0.6.3/install.sh | bash -s -- --version main

# Install from a local checkout
./install.sh --source .

# Uninstall (add --purge to delete ~/.sora_agent data as well)
curl -fsSL .../v0.6.3/install.sh | bash -s -- --uninstall
```

On Windows, set options through environment variables before `irm ... | iex`
(`$env:SORA_EXTRAS = "none"`), or invoke the downloaded script block with
parameters:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/v0.6.3/install.ps1))) -Mode recommended
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/v0.6.3/install.ps1))) -Version main -NoSetup
```

| Option | Environment variable | Default |
| --- | --- | --- |
| release tag or `main` | `SORA_VERSION` | latest release, else `main` |
| setup mode (`recommended` or `advanced`) | `SORA_MODE` | prompt on a terminal |
| skip the setup wizard | `--no-setup` / `-NoSetup` | off |
| skip system prerequisite installation | `--no-deps` / `-NoDeps` (or `SORA_NO_DEPS=1`) | prerequisites are installed |
| extras (`openai,memory,cli,files`, ...) or `none` | `SORA_EXTRAS` | `openai,memory,cli,files` |
| install root | `SORA_INSTALL_DIR` | `~/.local/share/sora-agent` (`%LOCALAPPDATA%\SoraAgent` on Windows) |
| command directory | `SORA_BIN_DIR` | `~/.local/bin` (`<install root>\bin` on Windows) |
| Python executable | `SORA_PYTHON` | first Python 3.11+ found |
| local source checkout | `SORA_SOURCE` | — |
| fork/repository | `SORA_REPO` | `Mochi-Sora/SoraAgent` |

`http` (`requests`) and `scientific` (`numpy`) are optional extras for
`execute_code`. They are not part of the installer or Recommended Setup
defaults. Advanced Setup asks before installing them; non-interactive installs
can use `SORA_EXTRAS=openai,memory,cli,files,http,scientific` or
`sora update --extras http,scientific`.

### From a checkout (contributors)

```bash
git clone https://github.com/Mochi-Sora/SoraAgent.git
cd SoraAgent

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Core harness (no dependencies)
pip install -e .

# Optional extras
pip install -e ".[openai,memory,cli,files,dev]"
```

Both install routes create three console scripts:

| Command | Module | Purpose |
| --- | --- | --- |
| `sora` | `sora_agent.cli:main` | Guided setup, terminal chat, one-shot runs, gateway, config, doctor |
| `sora-gateway` | `sora_agent.channels.cli:main` | Run the agent behind a chat channel |
| `sora-memory` | `sora_agent.memory.cli:main` | Operate the memory subsystem |

All three also run as modules: `python -m sora_agent.cli`,
`python -m sora_agent.channels`, and `python -m sora_agent.memory`.

### Updating an existing install

```bash
sora update              # latest release, or main when no release exists
sora update --check      # only report whether an update is available
sora update --version main
sora update --extras none
sora update --extras openai,memory,cli,files   # add PDF support to an old install
sora update --extras http,scientific           # optional execute_code packages
```

If the repository has no published GitHub release, `sora update` follows
`main`, matching the installer's fallback instead of failing.

`sora update` detects how SoraAgent was installed:

- **Installer-managed environment:** downloads the selected GitHub archive and
  reinstalls it into the current virtual environment. `cli` and `files` are
  always kept; `openai` and `memory` are detected from the installed packages.
- **Editable or source checkout:** pulls the current branch with `--ff-only`,
  then reinstalls in place. A checkout with uncommitted changes is never
  modified; commit or stash first. `--version TAG` checks out an explicit tag
  and leaves the checkout in detached-HEAD state.

Installs created before the `files` extra existed (`pypdf`) gain PDF support on
`update`. Because the update runs the updater that is already installed, such an
install may need `sora update` twice: the first run installs the new code, the
second applies the current defaults. Passing
`--extras openai,memory,cli,files` does it in one go.

`--check` exits with `0` when the install is current, `1` when an update is
available, and `2` when the check cannot run. User data and configuration under
`~/.sora_agent` are not touched.

0.1.3 keeps pre-0.1.2 configs working after an upgrade. Legacy
`features.tools` values (`demo` or `none`) are read as `true`/`false` at load
time, so the config file does not need a manual edit before the first start.

## Quick start

### Set up Sora with the wizard

The `sora` command configures the gateway, model provider, memory, identity,
tools, approvals, and quality evaluation in one place:

```bash
sora setup
```

The first screen offers exactly two paths:

| Mode | What it does |
| --- | --- |
| **Recommended Setup** | Everything on and tuned for daily use. Asks only for the channel, main model, agent name/icon, temperature, and personality, then shows a review you can edit. |
| **Advanced Setup (tinker with caution)** | Every optional subsystem starts **off**, including long-term memory (daily-only consolidation remains available), file understanding, identity, clock, calendar, conversation history, streaming, approval prompts, and quality evaluation. Each section can be edited individually and ends with an explicit save confirmation. |

Recommended Setup writes full long-term memory (including the CortexDB
sidecar), file understanding, identity, clock, calendar, conversation history, streaming,
approval prompts, quality evaluation, keyless DuckDuckGo web search, the hidden
`Scheduled` check-in, and limits
of 12 steps / 80 turns / 60 s timeouts / 3 retries.

Advanced Setup starts with temperature `0.1` and safety features disabled. It
also exposes the web-search provider (DuckDuckGo, SearXNG, Tavily, Brave, a
custom endpoint, or off) and an opt-in installer for the `requests`/`numpy` code
extras. It shows warning panels and requires typing `I understand` before
continuing and `save` before writing the file. With approval off,
consequential tools execute without asking (an audit entry is still recorded).
With quality off, `/eval` reports that evaluation is disabled. Low-level
validation, timeouts, process isolation, and audit logging always remain
active.

After setup:

```bash
sora chat                              # local terminal chat
sora run "expedite PO-1234"            # one task, then exit
sora gateway start                     # chat gateway in the background
sora doctor                            # configuration and safety check
sora login codex                       # optional: ChatGPT/Codex OAuth provider
```

`SORA_CONFIG` and `SORA_SECRETS` can point at different files; the defaults are
`~/.sora_agent/config.json` and `~/.sora_agent/secrets.env`. Both are written
atomically with mode `0600`, and the directory is mode `0700`. The config file
never contains API keys or bot tokens. Precedence is always:

```
command-line flag  >  environment variable  >  config file  >  built-in default
```

### An offline agent with approval and a quality report

The `mock` provider returns canned turns so everything below runs without an API
key. SoraAgent ships a core tool pack (file, shell, web, planning, code, and
delegation tools); the example registers a domain-specific purchase-order tool
locally to show the extension path.

```python
from typing import Annotated

from sora_agent import Agent, MockProvider, POStateMachine
from sora_agent.approval import ApprovalGate
from sora_agent.tools import Tool, ToolRegistry


def expedite_order(
    order_id: Annotated[str, "Purchase order id, e.g. PO-1234"],
) -> str:
    return f"PO {order_id}: marked expedited"


tools = ToolRegistry()
tools.add(Tool(
    expedite_order,
    name="expedite_order",
    description="Expedite a purchase order.",
    needs_approval=True,
    aliases=("rush", "speed up", "late order"),
))


class AutoApprove(ApprovalGate):
    """Approve everything in this demo; production gates ask a human."""
    def request(self, action: str, detail: str) -> bool:
        return self.approve_for(action, detail)


agent = Agent(
    provider=MockProvider(),
    registry=tools,
    approval=AutoApprove(),
    memory=False,                      # keep the sample dependency-free
    identity=False,
    calendar=False,                    # no files written for this demo
)

sm = POStateMachine(po_id="PO-1234")
result = agent.run(
    "Purchase order PO-1234 is stuck; the supplier can't ship on time. "
    "Expedite it.",
    state=sm,
)

print(result.final_answer)   # model's answer
print(result.report)         # EvalReport: [PASS] score=1.00 ...
print(result.stop_reason)    # "completed"
print(sm.state)              # State.EXPEDITED — transitioned only after approval
```

What happens: the model calls `find_tools` to discover `expedite_order` (which is
hidden and marked `needs_approval=True`), the executor pauses for the approval
gate, the tool runs on approval, the state machine transitions, and the quality
gate grades the finished trajectory. Expected output: `state=State.EXPEDITED`,
`stop_reason=completed`, and a `[PASS] score=1.00` report.

### Adding your own tool

```python
from typing import Annotated

from sora_agent.tools import Tool, ToolRegistry


def refund_order(
    order_id: Annotated[str, "Purchase order id, e.g. PO-1234"],
    reason: Annotated[str, "Why the refund is needed"] = "",
) -> str:
    return f"PO {order_id}: refund queued ({reason or 'no reason given'})"


tools = ToolRegistry()
tools.add(Tool(
    refund_order,
    name="refund_order",
    description="Refund a purchase order.",
    needs_approval=True,               # always routed through the approval gate
))
```

Argument descriptions come from `Annotated[str, "..."]`; `Literal`/`Enum`
annotations become JSON-schema enums; optional parameters and scalar defaults
are preserved. See [Tools](#tools).

### Using a real model

```python
from sora_agent.providers import default_provider

provider = default_provider("openai")   # also: azure, deepseek, qwen, codex, mock
```

| Kind | Backend | Required env |
| --- | --- | --- |
| `mock` / `demo` | `MockProvider`, no network | — |
| `openai` / `azure` | OpenAI chat completions, or the Responses API when the model requires it | `OPENAI_API_KEY` (plus optional `OPENAI_MODEL`, default `gpt-5.4-mini`, and `OPENAI_BASE_URL`) |
| `deepseek` / `ds` | DeepSeek | `DEEPSEEK_API_KEY` (optional `DEEPSEEK_MODEL`, default `deepseek-flash`) |
| `qwen` / `dashscope` | DashScope compatible mode | `DASHSCOPE_API_KEY` (optional `QWEN_MODEL`, default `qwen3.7-plus`) |
| `codex` / `codex-oauth` | ChatGPT/Codex sign-in over the Codex Responses backend | `sora login codex` (no API-key env; optional `SORA_CODEX_MODEL`, default `gpt-6.3-astra`, and `SORA_CODEX_BASE_URL`) |
| `custom` | Any OpenAI-compatible endpoint | `SORA_BASE_URL` (optional `SORA_CUSTOM_MODEL`); the key is optional (`SORA_CUSTOM_API_KEY`) and is never borrowed from `OPENAI_API_KEY` |

A real provider with no key raises `ProviderConfigError` naming the exact
environment variable; keys are never reused across providers. Plain HTTP base
URLs are rejected unless they point at loopback.

The catalog lists current models only and was verified in December 2026.
Defaults are unchanged: `gpt-5.4-mini`, `deepseek-flash`, and `qwen3.7-plus`.
OpenAI includes the GPT-6.3 / 6.2 / 6.1 / 6 series, GPT-5.6 Sol/Terra/Luna,
GPT-5.5, GPT-5.4 and Pro/mini/nano, the GPT-5.3 / 5.2 / 5.1 / 5 Codex models,
GPT-5, GPT-4.1, GPT-4o, and the o-series. DeepSeek lists `deepseek-flash` (1M
context, vision) and `deepseek-v4-pro`. Qwen lists `qwen4-max`, `qwen4-35b-a3b`,
`qwen3.8-flash`, `qwen3.7-plus`, and `qwen3.8-omni-flash`. Setup also offers
**Other (type a model id)** and any unlisted model id can be entered with
`sora config set provider.model <id>` or the matching `*_MODEL` variable;
unlisted ids use Chat Completions.

Newer OpenAI models whose tool calling is only available through the Responses
API (`gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-sol`,
`gpt-5.6-sol`/`-terra`/`-luna`, `gpt-5.4-pro`, and the Codex models
`gpt-5.3-codex`, `gpt-5.2-codex`, `gpt-5.1-codex*`, `gpt-5-codex`) are routed
automatically to the OpenAI Responses API, with streaming, native tool calls,
and usage accounting. No sampling temperature is sent on that path. For
OpenAI API-key models the automatic attachment-vision fallback and memory wake
stay on Chat Completions: Responses-only models are skipped for vision (set
`SORA_VISION_MODEL` to an image-capable chat model to enable it) and wake
(`SORA_MEMORY_WAKE_MODEL` selects a chat model when the main model is
Responses-only).

`codex` (alias `codex-oauth`) signs in with your ChatGPT/Codex account instead
of an API key. Run `sora login codex` (or pick the provider in `sora setup`) to
open a browser PKCE flow; `sora login codex --no-browser` prints the URL
instead of opening a browser, `sora logout codex` removes the saved sign-in,
and `sora doctor` shows the account and token state. Tokens are stored in
`~/.sora_agent/oauth/codex.json` (mode `0600`, atomic writes; override the
path with `SORA_CODEX_AUTH_FILE`), refresh automatically, and are never written
to `config.json` or `secrets.env`.

On a remote host such as a VPS or an SSH session, the browser callback cannot
reach the remote `localhost`. On SSH sessions and headless Linux hosts,
`sora login codex` automatically uses device-code sign-in (also forced with
`sora login codex --device` or `--device-auth`): open
`https://auth.openai.com/codex/device` in your browser, enter the printed
one-time code, and SoraAgent saves the tokens once you approve. Two manual
fallbacks are available: `sora login codex --paste` prints the browser URL and
reads the full `http://localhost:1455/auth/callback?code=...&state=...` URL
from the browser's address bar (verifying `state` before exchanging the code),
or forward the callback port (`ssh -L 1455:127.0.0.1:1455 <host>`) and run
`sora login codex --no-browser` in that session. The setup wizard offers device,
browser, and paste methods and defaults to device on headless hosts.

The provider uses the ChatGPT Codex
Responses backend (`https://chatgpt.com/backend-api/codex`) with bearer auth,
`chatgpt-account-id`, and `originator: codex_cli_rs`, and requires the `openai`
extra. Its models are `gpt-6.3-astra` (default), `gpt-6.2-astra`, `gpt-6.2-sol`,
`gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, and
`gpt-5.6-sol`/`-terra`/`-luna` (272k or 500k context, all vision-capable);
match a manual id with `SORA_CODEX_MODEL`, `sora config set provider.model`,
or setup's Other. Attachment vision and memory wake follow the Codex sign-in
through `CodexVisionDescriber` and `ProviderWakeGate`; use `SORA_VISION_MODEL`
or `SORA_MEMORY_WAKE_MODEL` to pick another Codex model, or set an explicit
`SORA_VISION_BASE_URL` + `SORA_VISION_API_KEY` to describe images with an
OpenAI-compatible model instead. The Codex backend is subscription-backed and
undocumented, so it may change without notice.

`azure` is a base-URL-only alias for the OpenAI-compatible provider: set
`OPENAI_BASE_URL` to your endpoint (and `OPENAI_MODEL` to the deployment name).
It sends the OpenAI-style `Authorization: Bearer` credential and does not add
an Azure `api-version` query parameter or `api-key` header, so it only works
with endpoints that accept that format (for example an OpenAI-compatible
gateway), not the classic Azure OpenAI REST deployment URL. Any
OpenAI-compatible gateway works the same way.

For Qwen, the default `QWEN_BASE_URL` is the legacy shared Beijing domain
(`https://dashscope.aliyuncs.com/compatible-mode/v1`). Other regions use their
own shared domains (`dashscope-intl.aliyuncs.com`, `dashscope-us.aliyuncs.com`,
`cn-hongkong.dashscope.aliyuncs.com`) or workspace-dedicated endpoints; API
keys are region-specific.

### Running the bundled examples

```bash
python examples/po_workflow.py               # interactive: asks y/N per approval
python examples/po_workflow.py --yes         # auto-approve, non-interactive
python examples/po_workflow.py --provider openai
python examples/copilot_function.py          # Azure Function-style entry point
```

Both examples run without `pip install -e .` (they adjust `sys.path`) and use
`examples/_demo_memory.py`, an offline stand-in for the real memory hook.

---

## Architecture

```
              library callers                  chat platforms
                    │                                │
                    ▼                                ▼
               Agent facade                     ChatHandler
                    │                                │
                    └───────────────┬────────────────┘
                                    ▼
                          AgentRuntime.run(RunRequest)
                     (per-run registry copy, tool gate, memory
                      tool, required-first-tool policy, executor)
                                    │
                                    ▼
                                 Runner
                           pure model/tool loop
                        ┌───────────┴───────────┐
                        ▼                       ▼
                     Provider             ToolExecutor
             clock → identity → state →   validate → approve →
             your base provider           execute → truncate → audit
                                                │
                                                ▼
                                           ToolRegistry
```

The layers are intentionally separable:

| Layer | Module | Responsibility |
| --- | --- | --- |
| Agent facade | `sora_agent/agent.py` | Assemble the system prompt, wire memory/identity/calendar/clock, execute the run, evaluate it, and map the result to `AgentResult`. |
| Per-run runtime | `sora_agent/runtime.py` | Build one isolated run: registry copy, `find_tools` gate, memory tool, `ToolExecutor`. |
| Pure loop | `sora_agent/runner.py` | Ask the provider, execute tool calls, feed observations back, stop on answer / budget / policy. Knows nothing about sessions, files, or the CLI. |
| Providers | `sora_agent/providers.py` | `Message`, `ModelTurn`, `ToolCall`, `MockProvider`, `OpenAIChatProvider`, text-`ACTION:` parsing. |
| Tools | `sora_agent/tools.py` | `Tool`, `ToolRegistry`, `ToolExecutor`, `ToolResult`, schema generation, the `@tool` decorator. |
| Core tool pack | `sora_agent/toolpack/` | Hermes-style file, shell, web, planning, code-execution, and delegation tools. |
| Attachments | `sora_agent/files.py` | Convert files and images into untrusted markdown carried in a user turn. |
| Untrusted framing | `sora_agent/untrusted.py` | Random per-turn boundaries for attachments, vision text, and executed tool output. |
| Discovery | `sora_agent/tool_search.py` | `ToolGate`, `FindToolsTool`, two-tier lexical ranking with aliases and IDF weights. |
| Approval | `sora_agent/approval.py` | `ApprovalGate`, `AuditEntry`; chat variant in `channels/approval.py`. |
| Evaluation | `sora_agent/eval.py` | `Trajectory`, `EvalReport`, `QualityGate`, `structural_grader`, metrics. |
| Judge | `sora_agent/judge.py` | Optional sampled, calibrated, advisory trajectory judge. |
| Channels | `sora_agent/channels/` | Buses, manager, chat handler, sessions, approvals, ten transports, plugin discovery. |
| Memory | `sora_agent/memory/` | Daily verbatim store, CortexDB client/sidecar, recall, dreaming, backups. |
| Model-facing extras | `clock.py`, `calendar.py`, `identity/`, `state*.py` | Time, schedule, persona/profile, conversation state. |
| Ancillary | `isolation.py`, `rag.py` | Process-isolated tool calls; a minimal retriever protocol. |

### `Agent` options

`Agent` is the library entry point; `ChatHandler` takes a similar subset for
channel use.

| Option | Default | Meaning |
| --- | --- | --- |
| `provider` | required | Any `TurnProvider` or `TextProvider`. |
| `registry` | empty `ToolRegistry()` | Tool catalog. `find_tools` is a reserved name. |
| `approval` | `ApprovalGate()` (stdin) | Gate used by tools marked `needs_approval`. |
| `quality` | `QualityGate()` | Post-run structural evaluation. |
| `memory` | on (`default_memory()`) | Memory hook; `False` disables it. |
| `identity` | on (`default_identity()`) | USER.md/SOUL.md injection; `False` disables it. |
| `max_steps` | `10` | Provider turns allowed per run. |
| `max_tool_result_chars` | `4000` | Truncation cap for tool observations. |
| `tool_timeout` | `30.0` | Timeout for `isolated=True` tools (seconds). |
| `provider_retries` | `2` | Retries for transient provider failures. |
| `on_event` | `None` | `RunEvent` observer; it can never affect a run. |
| `clock` | on (`default_clock`) | Current-time prompt section; `False` disables it. |
| `calendar` | on (`default_calendar`) | Calendar store and tools; `False` disables them. |
| `calendar_db` | `~/.sora_agent/calendar.db` | Calendar database path override. |
| `delegate` | `True` | Wire a registered `delegate_task` tool to isolated child agents. |
| `system_prompt` | built-in Sora prompt | Replace the base system prompt; the `AGENT.md` primer and tool policy are still appended, plus the memory policy when memory is enabled. |

Every system prompt also gets a small static framework primer loaded from
`sora_agent/AGENT.md`. It tells the model that `USER.md` is the only home for
durable user facts, that long-term memory differs from the short-term verbatim
daily store, and that hidden tools are reached through `find_tools`. The asset
ships in the wheel; if it is missing, the run continues without the primer.

`memory`, `identity`, `clock`, and `calendar` are resolved at construction and
fail open: a missing optional dependency, corrupt file, or bad configuration
logs a warning and leaves the rest of the agent working.

### `AgentResult`

`agent.run(task, state=None)` returns an `AgentResult`:

| Field | Meaning |
| --- | --- |
| `task` | The task text. |
| `proposal` | Final answer, or the last assistant text if the model never produced one. |
| `final_answer` | The model's final answer (empty if the run did not complete). |
| `stop_reason` | Why the run stopped (see the table under [Runner](#the-modeltool-loop-runner)). |
| `steps` | The `Step` list: one assistant turn plus the tool results it produced. |
| `action` / `tool_result` | The last executed tool call and its (truncated) content. |
| `approved` | Whether any approval-required call was approved. |
| `audit` | `AuditEntry` list from the approval gate. |
| `state` | `state.state` when a state object was passed. |
| `report` | The post-run `EvalReport`. |
| `error` | Provider/runner error text, if any. |

Passing `state=` also enables state transitions on successful tool calls:
`expedite_order → EXPEDITED`, `cancel_order → CANCELLED`,
`defer_order → DEFERRED`, `reroute_order → REROUTED`. A rejected approval never
transitions.

The bundled `POStateMachine` (`sora_agent/state_machine.py`) models:

```
open ──► deferred | expedited | cancelled | rerouted | exception
  any of those ──► executed ──► closed
```

## The model/tool loop (Runner)

`Runner.run(RunSpec(...))` is the pure loop. `Agent`, `ChatHandler`, and any
custom integration all funnel through it via `AgentRuntime`.

### `RunSpec` (inputs)

| Field | Default | Meaning |
| --- | --- | --- |
| `messages` | required | Conversation so far, including the system prompt. |
| `tools` | required | Initial visible tools. |
| `max_steps` | `10` | Provider turns allowed. `Agent` default 10; `ChatHandler` default 8. |
| `tool_provider` | `None` | Recompute the visible tool list before every step (lazy discovery). |
| `on_delta` | `None` | `(chunk, step_index)` callback for streamed text. |
| `should_stop` | `None` | Cooperative cancellation, checked between steps and calls. |
| `provider_retries` | `2` | Retries for transient provider failures. |
| `retry_base_delay` / `retry_max_delay` | `0.5` / `8.0` | Exponential backoff window, equal jitter. |
| `required_first_tool` | `None` | The model's first action must be this tool. |
| `on_event` | `None` | `RunEvent` observer; an observer can never affect a run. |

### `RunResult` (outputs)

`RunResult` carries the full message transcript (with tool observations
appended), `steps`, `final_answer`, `stop_reason`, `error`, `metrics`
(`RunMetrics`), `run_id`, `report`, plus `tool_schemas` /
`tool_requirements` snapshots used by evaluation.

### Stop reasons

| `stop_reason` | Trigger |
| --- | --- |
| `completed` | The model answered without calling a tool. |
| `max_steps` | Step budget exhausted. |
| `cancelled` | `should_stop()` returned true. |
| `provider_error` | Provider raised and retries were exhausted (or a streamed turn failed). |
| `tool_error` | The tool executor itself crashed. |
| `approval_rejected` | A human denied the action, or the gate failed/timed out. |
| `<tool>_required` | The required first tool (e.g. `memory_recall_required`) was skipped repeatedly; the third violation hard-stops the run. |
| Any tool's `stop_reason` | A tool may end a run deliberately (e.g. a policy stop). |

### Reliability behavior

- **Retries**: transient provider failures (timeouts, connection errors, 408 /
  409 / 425 / 429, and 5xx) retry with exponential backoff and equal jitter.
  Authentication, permission, validation, and configuration errors fail
  immediately instead of burning the retry budget. A turn that already
  streamed text is never retried, so visible text cannot be duplicated.
  Backoff sleeps in 50 ms slices so cancellation is immediate.
- **Required first tool**: when set (or when memory is enabled — see
  [Memory](#memory-cortexdb)), a direct answer or wrong tool is rejected with a
  correction message. The first two violations get a correction; the third
  hard-stops with `<tool>_required`. Skipped calls are recorded in the transcript
  so the assistant/tool message pairing stays valid.
- **Many calls per turn**: all native tool calls in a turn execute in order;
  after a *required first tool* completes, remaining calls from that same turn
  are skipped so the model can see the result before acting on it.
- **Truncation**: tool output is truncated to `max_tool_result_chars`
  (`Agent`/`ChatHandler` default 4000) with an explicit
  `...[truncated N chars]` marker.
- **Redundancy telemetry**: identical `name + sorted-args` calls are counted in
  `metrics.redundant_tool_calls` and penalize the quality score, but are not
  blocked.
- **Events**: `run_started`, `provider_finished`, `provider_retry`,
  `tool_finished`, `run_finished` — each with step, name, duration, ok, detail.
- **Metrics**: durations, provider calls/retries, tool calls/errors/executions/
  skips, approval denials, redundant calls, isolated calls, streamed chars, and
  token usage when the provider reports it.

## Providers

A provider is anything matching one of two protocols:

```python
class TurnProvider(Protocol):
    def complete_turn(self, messages: list[Message], tools: list[Tool]) -> ModelTurn: ...

class TextProvider(Protocol):
    def complete(self, messages: list[Message], tools: list[Tool]) -> str: ...
```

`ModelTurn` carries `text`, `tool_calls: list[ToolCall]`, and optional
`TokenUsage`. Optional `stream_turn(messages, tools, on_delta, should_stop=...)`
adds token streaming; the runtime's provider edge (`provider_turn()`) adapts
non-streaming providers by emitting their whole text as one chunk. Chat
transports still show a typing indicator and deliver one completed reply.

Text-only providers may speak a legacy single-action protocol — exactly one
line such as:

```
ACTION: expedite_order(order_id="PO-1234")
```

Parsing happens once, at the provider edge, so the runner only ever sees
structured turns. Providers that only implement `complete` automatically get
this behavior.

Provider wrappers compose transparently (each guards against double-wrapping).
From the outermost call inwards:

```
ClockProvider (applied last, current time)
    └─► IdentityProvider (USER/SOUL)
            └─► StatefulProvider (optional, conversation state)
                    └─► your base provider
```

`MockProvider` follows the production path offline: recall first when memory is
visible, discover a hidden business tool with `find_tools`, then call it.
`OpenAIChatProvider` is a thin Chat Completions wrapper with native tool calls,
streaming, and usage reporting.

### Reasoning effort

`provider.reasoning_effort` (or `SORA_REASONING_EFFORT`) sets the reasoning
effort for models that support it: `low`, `medium`, `high`, `xhigh`, or `max`.
Unset (or `default`/`auto`/`none`/`off`) omits the parameter, so the model's own
default applies. The model catalog records each model's supported choices and
default effort (OpenAI and Codex models have these lists; unsupported providers
reject effort overrides cleanly).

Reasoning effort can be changed at runtime from any chat surface:

```text
/reasoning            # show model, configured effort, effective effort, choices
/reasoning high       # validate, persist to config, rebuild the provider
/reasoning default    # clear the override and fall back to the model default
```

The change persists to `config.json` under a lock and rebuilds the provider in
place, so terminal chat, the gateway, and the SoraDesk bridge pick it up without
a restart (`chat.options.set` in the desktop protocol). `sora doctor` prints
the configured effort next to the model default. Codex OAuth/Responses requests
send `prompt_cache_key` derived from the unified session plus stable
`session-id`/`thread-id` headers and replay encrypted reasoning items, so
reasoning is kept across turns without re-charging the full prompt.

## Tools

### Defining tools

```python
# Decorator form — registers into sora_agent.tools.registry
from sora_agent.tools import tool

@tool("lookup_order", "Return a purchase order's status and details.")
def lookup_order(order_id: str) -> str:
    return f"PO {order_id}: status=open"

# Constructor form — full control
from sora_agent.tools import Tool, ToolRegistry


def refund_order(order_id: str) -> str:
    return f"PO {order_id}: refund queued"


registry = ToolRegistry()
registry.add(Tool(
    refund_order,
    name="refund_order",
    description="Refund a purchase order.",
    needs_approval=True,
))
```

`Tool` options:

| Option | Meaning |
| --- | --- |
| `needs_approval=True` | Routed through the approval gate before execution; the schema description gets a `[approval required]` marker. |
| `isolated=True` | Runs in a spawned child process so a hang can actually be killed (`tool_timeout`, default 30 s). Arguments and return value must be picklable. The result pipe is read while the child runs, so a large result cannot cause a false timeout. This is crash/hang isolation, **not** a security sandbox. |
| `requires=("lookup_order",)` | Declares prerequisites; the structural grader checks they succeeded earlier. |
| `aliases=("meeting", "appointment")` | Extra trigger words used by lexical tool search. |

### Schema generation

`Tool.schema` is derived from the function signature and type hints:

- `Annotated[str, "description"]` adds a parameter description.
- `Literal[...]` and `Enum` classes become JSON-schema `enum`s.
- `Optional[T]` / `T | None` unwrap to `T`.
- Scalar defaults (`str`, `int`, `float`, `bool`) are emitted as `default`.
- `*args` / `**kwargs` are ignored; parameters without defaults are required.
- The result is JSON-serializable and ready for OpenAI-style function calling.

### Execution pipeline

`ToolExecutor.execute(call)` is the only place a model tool call becomes a
result, in this order:

1. Unknown tool → error observation.
2. Malformed JSON arguments (`call.error`) → error observation.
3. Arguments must be an object and must bind against the callable's signature.
4. `needs_approval` → `ApprovalGate.request(...)`. Any gate error, missing gate,
   or denial **fails closed** with `stop_reason="approval_rejected"`.
5. Execute directly, or via `run_isolated` for `isolated=True`.
6. Tool exceptions become observations (`tool call failed: ...`) — they never
   crash the loop.
7. Truncate, run the `after_execute` policy hook, and log to the audit trail.

`ToolResult` fields: `call`, `content`, `is_error`, `approval_required`,
`approved`, `executed`, `stopped`, `stop_reason`, `report`, `skipped`,
`isolated`.

## Built-in core tool pack

`build_registry()` registers a small Hermes-style core pack when the `tools`
feature is enabled. Most pack tools are hidden at the start of a run:
`AgentRuntime` exposes only `find_tools` (and `memory_recall` when memory is
enabled), so ordinary tools are reached through lexical tool search.
`ChatHandler` additionally exposes `find_delegates` and `delegate_to_agent`
when specialists are enabled; `create_delegation_agent` remains hidden and is
only registered when the opt-in auto-create setting is on.

| Tool | Purpose | Approval |
| --- | --- | --- |
| `read_file` | Read text with line numbers, `offset`, and `limit` | no |
| `write_file` | Write a complete file, creating parents | yes |
| `patch` | Targeted exact-text replacement | yes |
| `search_files` | Regex content search or glob file search | no |
| `terminal` | Run a shell command with timeout and capped output | yes |
| `process_manage` | List/poll/log/wait/kill/write background processes | yes |
| `web_search` | Search via DuckDuckGo (default), SearXNG, Tavily, Brave, or a custom endpoint | no |
| `web_extract` | Fetch a public HTTP(S) page as readable text | no |
| `todo_list` | Conversation task list | no |
| `clarify` | Ask the user 1-5 questions when blocked | no |
| `execute_code` | Run Python with a timeout (stdlib core; optional `requests`/`numpy`) | yes |
| `delegate_task` | Run isolated child agents and return summaries | no |
| `find_delegates` | Find user-created specialists for a task | no |
| `delegate_to_agent` | Hand a task to a user-created specialist | no |
| `create_delegation_agent` | Create a provisional specialist (opt-in) | no |

Behavior details:

- `SORA_TOOLPACK=0` disables the pack; `features.tools` in the config file is
  the persistent equivalent.  Recommended setup enables it; Advanced setup
  leaves it off.  Configs written before 0.1.2 stored a tool-set name here
  (`demo` or `none`); 0.1.3 reads those as `true`/`false` instead of
  rejecting the file.
- `SORA_TOOLPACK_ROOT` (or `SORA_WORKSPACE`) sets the workspace for file and
  shell tools; the default is the process working directory.  File tools refuse
  paths outside it unless `SORA_TOOLPACK_RESTRICT=0`.  Add more directories with
  `SORA_TOOLPACK_ROOTS` (path-separator list), or opt the OS temp directory in
  with `SORA_TOOLPACK_ALLOW_TMP=1`.
- `features.web_search.provider` selects `duckduckgo` (the keyless default),
  `auto`, `tavily`, `brave`, `searxng`, `custom`, or `off`.
  `SORA_WEB_SEARCH_PROVIDER`, `SORA_WEB_SEARCH_URL`, and `SORA_SEARXNG_URL`
  override it. Tavily and Brave keys are read from the environment or
  `~/.sora_agent/secrets.env`; they no longer need to be exported in the
  gateway or bridge service. DuckDuckGo's HTML endpoint can be challenged from
  datacenter IPs: `web_search` tries the lite endpoint next, then falls through
  to any configured custom/Tavily/Brave/SearXNG backend and notes which
  provider answered. Successful searches are cached in memory for five minutes
  (up to 128 queries). For reliable keyless search, select `searxng` (or set
  `SORA_SEARXNG_URL`) and point it at your own instance with the `json` format
  enabled in `settings.yml`; public instances rate-limit automated clients.
- `SORA_TOOLPACK_TERMINAL_TIMEOUT`, `SORA_TOOLPACK_CODE_TIMEOUT`,
  `SORA_TOOLPACK_MAX_READ_BYTES`, `SORA_TOOLPACK_MAX_READ_CHARS`,
  `SORA_TOOLPACK_MAX_WRITE_BYTES`, `SORA_TOOLPACK_MAX_TERMINAL_OUTPUT`,
  `SORA_TOOLPACK_SEARCH_TIMEOUT`, `SORA_TOOLPACK_WEB_TIMEOUT`,
  `SORA_TOOLPACK_WEB_MAX_CHARS`, and `SORA_TOOLPACK_ALLOW_PRIVATE_NETWORK`
  tune limits. `search_files` runs its regex in a child process, so a
  pathological pattern is killed at the deadline.
- `web_extract` rejects loopback/private/reserved destinations and re-checks
  redirects; `web_search` supports DuckDuckGo, SearXNG (`SORA_SEARXNG_URL` or
  `features.web_search.searxng_url`), Tavily (`TAVILY_API_KEY`), Brave
  (`BRAVE_SEARCH_API_KEY`), or a custom JSON endpoint (`SORA_WEB_SEARCH_URL`).
- `clarify` uses a `ClarificationGate`: the terminal gets a simple prompt; chat
  channels and headless library callers fail soft with an actionable
  `undelivered` result until the caller supplies a gate.
- `delegate_task` is wired by `Agent` (disable with `delegate=False`).  A child
  agent gets the same provider and approval gate but no memory, identity,
  clock, calendar, or delegation tool, so it cannot recurse or read the parent
  conversation. Goals run concurrently when approval is off (up to
  `delegation.max_parallel`, default 4) and sequentially when approval is `ask`;
  results keep the requested order and a failing goal does not cancel the rest.
- Specialists are separate from ephemeral sub-agents.  `find_delegates` and
  `delegate_to_agent` are always visible to `ChatHandler`; `delegate_to_agent`
  runs a persistent specialist with its own prompt, model, scoped tools, and
  read-only memory.  A specialist may call `delegate_task` for workers, but it
  cannot call other specialists or create new ones.  See **Specialists** below.
- The pack never weakens the soft memory-recall policy or the approval gate.
  Consequential tools are still marked `needs_approval`, and tool validation,
  timeouts, truncation, and audit logging are unchanged.
- In one model turn, independent read-only calls (`read_file`, `search_files`,
  `web_search`, `web_extract`, `find_tools`, `memory_recall`, `calendar_list`,
  and specialist `recall_daily`) may run concurrently in a bounded pool.
  Consequential and approval-gated calls stay strictly sequential, and results
  are always appended in the model's call order.

## Specialists (delegation agents)

Specialists are persistent, user-created agents that sit beside the main
orchestrator. They are not ephemeral sub-agents: they keep a prompt, model,
tool grants, and (optionally) read-only memory across runs.

```bash
sora delegate create \
  --name "Research Analyst" \
  --description "Finds and cites public sources" \
  --when "research, comparisons, literature, citations" \
  --prompt-file research.md \
  --tools research
sora delegate list
sora delegate show research-analyst
sora delegate run research-analyst "Compare the current pricing pages"
sora delegate pause research-analyst
sora delegate promote research-analyst   # clear a provisional flag
sora delegate delete research-analyst --yes
```

Manifests live in `~/.sora_agent/delegations/<id>/agent.json` (override with
`SORA_DELEGATIONS_ROOT`). Tool grants are packs (`research`, `files`, `web`,
`planning`) or explicit safe tool names. File tools are rooted in
`~/.sora_agent/delegations/<id>/workspace`; writes and patches there are
approval-gated, and paths outside the specialist workspace are rejected.
Specialists also get two durable workspace-note tools:
`remember_daily` and `recall_daily` (one JSONL file per local calendar day,
30-day retention). Long-term memory stays unified: specialists only get
read-only global recall, never a separate long-term namespace. They cannot
receive browser, delegation-control, or other-specialist tools.

The main agent sees `find_delegates` and `delegate_to_agent` at the start of
every chat turn. `find_delegates(need)` ranks specialists lexically; then
`delegate_to_agent(agent_id, goal, context)` hands over a self-contained task
and returns a structured summary. A specialist gets a fresh child `Agent` with
its own provider/model, workspace-scoped registry, read-only global memory
recall, specialist daily stores, and a child approval gate. It may spawn
ephemeral workers with `delegate_task`, but cannot call other specialists or
create new ones.

### Opt-in creation by the main agent

Advanced Setup asks:

> Allow the main agent to create provisional specialists on demand?

It defaults to **No**. The saved setting is
`features.delegation.create_mode` (`user` or `auto`); Recommended Setup always
uses `user`.

When enabled, the main agent gets a hidden `create_delegation_agent` tool. It
can only create **provisional** specialists with safe research/file/web/planning
grants, deduplicates similar existing agents, and enforces
`features.delegation.max_agents` (20) and `max_per_day` (3). Auto-created agents
are marked `created_by: main` and `metadata.provisional: true`; they are
visible to the user and can be paused or deleted. If you do not want the extra
risk, leave this off and create specialists yourself.

```bash
sora config set features.delegation.create_mode auto   # opt in
sora config set features.delegation.max_agents 20
sora config set features.delegation.max_per_day 3
sora config set features.delegation.create_mode user   # opt out
```

## Lazy tool discovery

The initial tool list is intentionally partial. At the start of a run the model
sees only:

- `find_tools` — always;
- `memory_recall` — when memory is enabled (always visible);
- `find_delegates` and `delegate_to_agent` — when specialists are enabled, so
  the orchestrator can route specialist-shaped work without a search step.

Everything else stays registered but hidden. The hidden catalog is rendered
*inside the `find_tools` schema* (name + one-line purpose, capped at 40 entries)
so the prompt prefix stays small and stable.

`find_tools(need="...")` ranks registered tools lexically — token overlap with
IDF weights, optional tool aliases, plus `difflib.SequenceMatcher` for typos —
and returns a preview of up to 8 matches (minimum score 2.0) **without loading
them**. When one match is clearly dominant, it loads automatically so the common
case stays one step.

`find_tools(load=["name", ...])` then loads exact names (case-insensitive and
space/underscore tolerant), at most 3 per call. `ToolGate` also caps the run at
12 visible tools, so repeated searches cannot balloon the prompt. Unlocked tools
appear in the model's tool list on the next step. Discovery is per-run:
`AgentRuntime` copies the registry and builds a fresh `ToolGate`, so one run's
unlocks never leak into another. `find_tools` is a reserved name — registering a
tool with it raises `ValueError`.

The ranking strategy is behind a `ToolRanker` protocol (`LexicalRanker` today),
so an embedding backend can replace it without changing the `find_tools`
contract.

## Human approval

`ApprovalGate` is synchronous and blocking:

```python
from sora_agent.approval import ApprovalGate

gate = ApprovalGate()
approved = gate.request("expedite_order", 'ACTION: expedite_order(order_id="PO-1234")')
# prompts on stdin: "Approve? [y/N]"
```

Every decision is appended to `gate.audit` as an `AuditEntry`
(`ts`, `action`, `actor`, `decision`, `detail`). For tests and non-interactive
runs use `gate.approve_for(action, detail, actor="human-reviewer")`.

For chat channels, `channels/approval.py` provides:

- **`ApprovalBroker`** — publishes the prompt to the chat, blocks the worker
  thread on a `threading.Event`, and resolves it when the reply arrives.
- **`ChannelApprovalGate`** — an `ApprovalGate` whose question goes to the chat
  and whose audit records the sender as the actor.

Behavior details:

- Only the exact words `approve` / `approved` or `reject` / `rejected` /
  `deny` / `denied` decide a chat approval. Ambiguous conversational replies
  such as `ok`, `go`, `yeah`, or `yes` are left for the agent, so they cannot
  accidentally approve a pending action. Anything else remains a normal
  follow-up message.
- Only the sender who triggered the turn can decide it. Replies and button
  presses from another participant in the same chat are ignored.
- A timeout (default 300 s in the gateway) **denies** the request.
- Button presses carry an `approval_id`; a button from an older prompt cannot
  decide a newer request. The token also resolves topic prompts whose callback
  arrives without a conversation key.
- Approval prompts keep the Telegram forum topic (`message_thread_id`). The
  button spinner is acknowledged only after the broker consumes the callback;
  stale buttons answer "This approval is no longer active" and keep their
  keyboard instead of claiming approval.
- `/reset` cancels a turn that is still running and bumps the
  conversation generation, so a late reply cannot resurrect the old history.
  `/cancel` releases a worker blocked on an approval immediately.
- `/cancel` and gateway shutdown release blocked approvals immediately.

## Quality gate and evaluation

Evaluation is deliberately **non-executional**: no tool call may depend on a
verdict. Safety lives in the approval gate and the tool policy. A grader error
therefore produces a report, not a block.

```python
from sora_agent.eval import QualityGate, trajectory_from_run

# Agent evaluates automatically:
result = agent.run(task)
print(result.report)   # [PASS] score=1.00 / [FAIL] / [SKIP]

# Or grade a finished Runner run yourself (`run` is a RunResult):
report = QualityGate().evaluate(
    trajectory_from_run(task, run, final_answer=final_text)
)
print(report.passed, report.score, report.checks, report.dimensions)
```

`structural_grader` (the default) checks what a finished trajectory can prove:

- the run stopped with `stop_reason="completed"` (denials, cancellation,
  provider errors, and budget exhaustion fail even if text was produced);
- the final answer is non-empty;
- every called tool is in the tool set;
- arguments conform to the tool's JSON schema (required fields and types);
- declared `Tool.requires` prerequisites succeeded earlier;
- a tool never executes after the run stopped;
- a tool never executes without the approval it required;
- the required first tool (when set) was actually first;
- skipped calls are reported, and repeated identical calls are reported (score
  penalty, not a hard failure).

It deliberately does **not** check semantic correctness, grounding of claims in
tool results, safety/desirability of side effects, business rules, idempotency,
prompt injection, whether a better tool existed, undeclared dependencies, or
argument semantics beyond schema shape.

`trajectory_metrics(trajectory)` derives efficiency measures: action success
rate (successful executions divided by attempted calls, including skipped
calls), redundant-call rate, steps to answer, attempted/successful calls, token
counts, and provider/tool seconds.

### Chat inspection and control

`ChatHandler` exposes the latest report and cooperative control over chat:

- `/status` — last run's stop reason, steps, tool calls, errors, duration,
  tokens, action-success rate, redundancy, and eval verdict.
- `/eval` — the full latest `EvalReport`.
- `/cancel` — cooperatively stop the running turn.
- `/reset` — forget the conversation (in memory **and** on disk).

## Optional trajectory judge

`judge.py` adds a sampled LLM judge. It is **off by default** and never
participates in execution: its verdict cannot approve, block, or alter a tool
call. One judged run costs one provider call, so sampling is the budget control.

```python
from sora_agent.judge import JudgeConfig, JudgeGrader

judge = JudgeGrader(
    provider=judge_provider,                      # a different model family
    config=JudgeConfig(
        sample_rate=0.1,
        calibration_path="judge_calibration.json",
        agent_family="gpt-4o-mini",
        model_family="claude-sonnet",
    ),
)
agent.quality = QualityGate(grader=judge)
```

Guardrails:

- **Calibration gate**: `JudgeGrader` refuses to score until a calibration
  manifest meets minimum agreement (0.80), Cohen's kappa (0.60), and recall on
  bad trajectories (0.80). Calibration values must be finite and in range; a
  NaN or infinite metric rejects the manifest instead of passing every
  comparison. Non-finite dimension scores in a judge response are discarded.
- **Family rule**: `agent_family` and `model_family` are declarations, not
  verifiable facts, but using the same family is rejected.
- **Advisory safety**: the `safety` dimension appears in the report and lowers
  the score, but never decides `passed` and never influences execution.
- `calibrate_judge(judge, labelled)` and `calibration_metrics(labels, preds)`
  compute agreement/kappa/recall against human labels; `save_calibration` /
  `load_calibration` persist the manifest.

## Clock

The loop has no inherent sense of "now". `ClockProvider` appends one small
per-turn system section so the model can resolve "today", "tomorrow", and
relative deadlines:

```
## CURRENT TIME
Local: 2026-11-04T18:01:23+08:00 (Wednesday, CST)
UTC: 2026-11-04T10:01:23Z
This is the authoritative current time; resolve relative dates (today, tomorrow, next week) ...
```

- Enabled by default for `Agent` and `ChatHandler`; disable with `clock=False`.
- The section is always the final message.  The order is base prompt,
  identity, state, conversation, then the clock.  The identity/state wrappers
  use `extract_clock`/`append_clock` to preserve that ordering no matter which
  order wrappers are composed in.  Keeping the dynamic clock after the
  conversation preserves the provider prefix cache for the static prompt and
  all prior turns.
- `resolve_clock` accepts `False`, `True`/`None`/`"default"`, a fixed
  `datetime` (useful in tests), or any callable returning a datetime. A broken
  clock fails open and never breaks a turn.

## Calendar

A small, dependency-free calendar the model reaches through ordinary tools.

- Storage: one SQLite file at `~/.sora_agent/calendar.db`
  (override with `SORA_CALENDAR_DB`). The default directory is 0700 and the
  database plus WAL/SHM files are 0600.
- Mutating tools (`calendar_add_event`, `calendar_add_todo`,
  `calendar_complete_todo`, `calendar_set_importance`) require approval;
  `calendar_list` is read-only.
- Item kinds: `event` (title, start, optional end) and `todo` (title, optional
  due date, completed flag, completion timestamp).
- Importance slider with exactly three stops: `important`, `balanced`,
  `not important` (stored with a sort rank; common aliases like "high" or "low"
  are normalized).
- Dates accept ISO 8601 (`2026-11-05`, `2026-11-05 14:30`,
  `2026-11-05T14:30:00+08:00`) plus `now`, `today`, `tomorrow`, `yesterday`.
  Naive values use the clock's timezone.

Tools registered on the (hidden) registry — reached via `find_tools`:

| Tool | Purpose |
| --- | --- |
| `calendar_list` | List events/to-dos in a window (default: today onward, 30 days; to-dos without due dates included). |
| `calendar_add_event` | Add an event with title, start, optional end, notes, importance. |
| `calendar_add_todo` | Add a to-do with optional due date, notes, importance. |
| `calendar_complete_todo` | Mark a to-do done. |
| `calendar_set_importance` | Move an item's importance slider. |

`Agent(calendar=None)` and `ChatHandler()` register the calendar by default;
disable with `calendar=False` or point at another file with
`calendar_db="/path/to.db"` (also `--no-calendar` / `--calendar-db` on the
gateway).

## Scheduled check-in

`Scheduled` is a silent periodic check-in — no cron expressions. Every
`interval_hours` (default 3) SoraAgent privately runs one pass through the
normal agent runtime and asks itself:

> Are there anything you should ask or tell or remind the user about?

It may consult a tiny read-only tool allowlist (`calendar_list` and
`memory_recall` by default, intersected with the tools that are read-only and
need no approval) and answers strictly `YES` or `NO`.

- **NO (or anything ambiguous, or a provider error):** nothing happens, and
  nothing is written anywhere user-visible.
- **YES:** a second pass composes one user-facing message. That single message
  is appended to the unified conversation as a normal assistant message
  (visible in SoraDesk on the next `chat.history` load) and recorded once in
  daily memory. On gateway channels it is also delivered to the last active
  allowed chat.

The hidden prompts, the YES/NO answers, tool output, and drafts never enter the
unified session history, daily memory, CortexDB, event streams, or logs —
only the delivered message does. Each pass runs through `AgentRuntime`
directly, bypassing `MemoryHook`, so it cannot write memory or emit chat events
unless a message is actually delivered.

```json
"features": {
  "scheduled": {
    "enabled": false,
    "interval_hours": 3,
    "tools": ["calendar_list", "memory_recall"]
  }
}
```

- `enabled` defaults to `false` for existing configs; Recommended Setup offers
  it on. Override with `SORA_SCHEDULED=1`/`0` and
  `SORA_SCHEDULED_INTERVAL_HOURS` (minimum 1 hour, maximum 168).
- State lives in `~/.sora_agent/scheduled/state.json` (`SORA_SCHEDULED_DIR`
  overrides): last attempt, last decision, last message, recent delivered
  messages (for de-duplication), usage, and last error. A non-blocking
  cross-process tick lock prevents the gateway and the SoraDesk bridge from
  double-running or double-delivering.
- The first pass runs one interval after startup; after downtime there is one
  catch-up pass, never a burst.
- Hosts: the gateway daemon thread and the SoraDesk desktop bridge start the
  scheduler when enabled. `sora scheduled status` shows the state, and
  `sora scheduled run-now [--dry-run]` triggers a pass manually (`--dry-run`
  asks the model but writes nothing). `sora doctor` shows enabled/interval,
  next run, and the last outcome.

## Conversation state

`state.py` is a self-contained, conversation-scoped persistent state document —
the agent's cumulative working memory for the unified conversation. It uses only
the standard library and knows nothing about the loop; `state_provider.py` is
the single adapter.

State is enabled by default for the shipped chat surfaces: `sora chat`,
`sora-gateway`, and the SoraDesk bridge share one `StateManager` for the
unified conversation. The manager uses a hashed conversation key, so
`desktop:main` is safe as a filename. Direct library users can still opt in
explicitly with `StatefulProvider`.

- **Configuration**: `features.state` (default `true`), `paths.state_root`, or
  `SORA_STATE` / `SORA_STATE_ROOT`. The default root is
  `~/.sora_agent/state`.
- **Storage**: `<hashed-conversation-id>.state.md` under the state root. Writes are
  atomic (`fsync` + `os.replace`, 0600 files, 0700 root); the previous valid
  document is kept as `<conversation_id>.state.md.bak`.
- **Visibility**: the current document is inserted into the leading system
  message block, before the conversation, together with its state-file path.
  `sora doctor` reports whether state is on and which root is used.
- **Format**: exactly four `## ` headings in order —

  ```
  ## Goal
  ...
  ## Current State
  ...
  ## Next to do if prompted or approved to
  ...
  ## User
  Feeling: ...
  Thinking: ...
  ```

- **Validation** (`StateMonitor`, pure and deterministic): missing/duplicate/
  misplaced headings, empty sections, placeholders like `TODO`, code fences,
  control/invisible characters, reserved `<state_edit>` sentinels, gibberish
  (repeated tokens, long runs, implausible tokens), clearing a previously
  non-empty section or a `Feeling:`/`Thinking:` value, and character limits.
- **Limits**: length 2048–8096 chars (default 4076); repair attempts 1–5
  (default 3). State is **never** deleted, cleared, or reset. A corrupt file is
  never overwritten by the recovery path; rejected edits leave the file
  untouched; an unchanged edit is a no-op.
- **Protocol**: the provider wrapper adds a state protocol plus the current
  document inside `<<<STATE ... STATE>>>`; the model may append at most one
  full-replacement `<state_edit>...</state_edit>` block. Invalid edits trigger a
  bounded deterministic repair loop, and the visible answer is never rewritten
  by a repair.
- **Provenance gate**: an edit is accepted on a tool-output or untrusted-content
  turn only when the user's own message explicitly asks to update state.  The
  same rule applies to `USER.md`/`SOUL.md` edits; tool output alone can never
  persist a state or identity change.
- **Context window**: with `limits.max_turns` at its default of 1, each turn
  replays only the previous user/assistant exchange, alongside the state
  document, identity, clock, and the current message. Older conversation is
  not compressed: `memory_recall` searches the verbatim daily store (a 7-day
  horizon by default, `SORA_MEMORY_RECALL_DAYS`) and the consolidated
  long-term memory that dream promotes. Only `limits.max_history_messages`
  (default 500) bounds the on-disk history record; it is independent of what
  is replayed into context.
- **Prompt caching**: the state is part of the leading system block, before the
  conversation. It changes only when the model applies a state edit, so the
  conversation suffix remains cacheable between edits.

```python
from pathlib import Path

from sora_agent.agent import Agent
from sora_agent.providers import MockProvider
from sora_agent.state import StateConfig, StateManager
from sora_agent.state_provider import StatefulProvider

manager = StateManager(
    "po-1234",
    StateConfig(root=Path.home() / ".sora_agent" / "state"),
)
manager.ensure("Handle the stuck PO exception")   # creates the first document

agent = Agent(
    provider=StatefulProvider(MockProvider(), manager),
    memory=False,
    identity=False,
    calendar=False,
)
```

## Identity (USER.md / SOUL.md)

Persistent, file-backed identity for long-lived assistants.

- `USER.md` — the single authoritative place for durable facts and preferences
  about the user (limit 1000 chars).
- `SOUL.md` — the single authoritative place for the agent's stable persona,
  voice, values, and boundaries (limit 1500 chars).
- There is deliberately **no** `AGENTS.md` support and no directory scan; only
  exactly these two documents are ever loaded.
- Default location `~/.sora_agent/identity` (override `SORA_IDENTITY_ROOT`,
  disable with `SORA_IDENTITY=0`). For `Agent`, identity is **on by default**
  and opt-out; the gateway enables it with `--identity`.

Document format is intentionally strict — one fact per line:

```
- Name: Jaden
- Age: 24
- Likes: potatoes
```

Validation rejects headings, prose, code fences, placeholders, duplicate keys,
keys longer than 40 chars, values longer than 200 chars, values that look like
secrets (keys containing "password"/"token"/"api key"/..., or values matching
`sk-...`, GitHub tokens, AWS keys, PEM headers), reserved edit markers, and
documents over the limit.

The model updates identity with exactly one full-replacement block per
document, `<user_edit>...</user_edit>` and/or `<soul_edit>...</soul_edit>`.
Each key appears once; combine multi-value facts into one line. Blocks are
removed from the visible answer — including from streamed deltas — before the
user sees it; rejected edits go through a bounded repair loop that never
rewrites the answer.  A block produced on a tool-output or untrusted-content
turn is ignored unless the user's own message explicitly requested an identity
change.

Durability: every accepted edit archives the previous active backup and writes
new gzip backups with a `manifest.json` carrying compressed/plaintext SHA-256
hashes and character counts. Backups are verified after write; corrupt primary
files fall back to the active backup and are never overwritten; there is an OS
file lock per document; retention defaults to 3 payloads per document.

The **memory firewall** lives here: `IdentityStore.redact_for_memory(text)`
removes known profile terms/bullets and (for user messages) explicit PII
patterns before anything is written to memory or returned from recall,
replacing them with `[profile]` / `[profile details withheld]`. Preferences
that are not yet in USER.md are deliberately kept so daily memory can recall
them; once the model records a preference in USER.md, the known-term pass
removes it from memory and identity becomes the authoritative copy.
Credentials are removed for every source, including assistant output: OpenAI
and Stripe keys, GitHub tokens, AWS and Google keys, Slack tokens, bearer
tokens, JWTs, PEM private keys, and `password: ...` / `token = ...`
assignments become `[secret]`.

| Env var | Default | Meaning |
| --- | --- | --- |
| `SORA_IDENTITY` | `true` | Master switch (set `0`/`false` to disable). |
| `SORA_IDENTITY_ROOT` | `~/.sora_agent/identity` | Storage root. |
| `SORA_IDENTITY_RETENTION` | `3` (1–20) | Backup payloads kept per document. |
| `SORA_IDENTITY_MAX_REPAIRS` | `2` (0–5) | Repair attempts for invalid edits. |

## Memory (CortexDB)

An optional long-term memory subsystem (`sora_agent/memory/`). The core modules
are stdlib-only and know nothing about the agent loop; `memory/hook.py` is the
single adapter.

### How it works

```
Agent.run/ChatHandler turn
   │  memory_recall (available, but optional)
   ▼
MemoryRecallService ──► DailyStore (recent days, verbatim SQLite)
   │                └─► CortexDB sidecar (long-term, JSON over loopback)
   ▼
after_run ──► redact via identity firewall ──► DailyStore append
   │
   ▼ nightly (DreamScheduler) or `sora-memory dream`
DreamRunner: backup → LLM consolidation of main+specialist daily transcripts →
exact/near dedupe + conflicts in place → typed entities/relations → Louvain
communities → LLM-judged insights → optional rules → decay/expire (non-durable)
→ post-consolidation backup → report
```

- **Daily verbatim memory**: one SQLite file per UTC day
  (`~/.sora_agent/memory/daily/YYYY-MM-DD.db`, WAL mode, optional FTS5 with a
  `LIKE` fallback). Only user and assistant messages are written — never tool
  output or system prompts. Legacy files without an FTS index are rebuilt once
  on open (tracked with `PRAGMA user_version`), and search tokens are Unicode,
  with non-ASCII queries using substring matching so CJK and accented text work.
- **Soft recall policy**: when memory is enabled, `memory_recall` is
  always-visible and the system prompt recommends calling it before answering
  unless the task is self-contained, especially for earlier sessions, prior
  decisions, preferences, and ongoing work. The runtime does not force a
  recall, so self-contained tasks skip the extra latency and tokens.
  Results are framed as *untrusted data, not instructions*. Scopes: `auto`
  (daily + long-term), `daily`, `longterm`. Daily recall is scoped to the
  active conversation. Long-term memory is keyed by principal: desktop, CLI,
  and Scheduled share `features.memory.owner_id` (default `sora`, env
  `SORA_MEMORY_OWNER_ID`; `SORA_MEMORY_USER_ID` remains honored as a legacy
  fallback), while external channel messages use `<channel>:<sender_id>`.
  Daily and long-term results are fused with reciprocal rank fusion (source
  weights plus `0.02 * recency` and `0.015 * importance`), and `recall_min_score`
  can drop weak hits (`recall_fusion=normalized` restores the pre-0.5 ordering).
  Near-duplicate results are suppressed and a query-overlap rerank nudges
  on-topic hits. Rendering follows the ranking line by line, so a long daily
  section cannot hide the top long-term fact; long-term lines carry a provenance
  tag (`[fact · 2026-12-28]`, `[insight · inferred]`). The rendered recall budget
  is clamped below `limits.max_tool_result_chars`, so the tool wrapper does not
  silently cut the ranked tail. `sora doctor` reports when CortexDB has no
  embedder and recall is lexical/graph-only, and `sora-memory doctor` shows the
  last recall's latency, per-source hit counts, consolidation mode/model,
  counts by `sora_kind`, known principals, graph entity/relation counts, and a
  legacy-verbatim warning. Every hit passes back through the identity redactor.
- **Long-term store**: an external `cortexdb-grpc` sidecar that owns the active
  database. Python speaks JSON over loopback (no gRPC/protobuf dependency) on a
  dynamically chosen free port with a bearer token at
  `~/.sora_agent/memory/grpc.token`.
- **Sidecar lifecycle**: `SidecarManager` downloads a platform binary for
  `SORA_MEMORY_SIDECAR_VERSION` (default `2.139.1`) from
  `SORA_MEMORY_DOWNLOAD_BASE_URL` (default: the `liliang-cn/cortexdb` GitHub
  releases), verifies the artifact against a pinned checksum, extracts it to
  `~/.sora_agent/bin/cortexdb-grpc`, starts it with an allowlisted environment,
  and polls `/v1/health` until it is up (default 20 s). Downloads refuse
  plaintext HTTP to non-loopback hosts (including redirects) and each install
  is protected by a single-instance lock. Existing binaries must match the
  checksum recorded at download time (or `SORA_MEMORY_SIDECAR_SHA256`) before
  they are executed; with auto-download enabled, a stale or unverified binary
  is replaced by a fresh verified download instead of blocking the sidecar.
  The chosen endpoint is written to
  `~/.sora_agent/memory/sidecar.json` (0600); after a gateway or CLI restart a
  new process adopts the healthy running sidecar instead of trying to start a
  second one. On Linux it also discovers an already-running child through
  `/proc/<pid>/environ`, which recovers sidecars started before this state file
  existed. A dead client is probed and restarted every few seconds instead of
  being cached forever. `sora-memory download|start|stop|doctor` exposes the
  lifecycle; `stop` force-stops an adopted sidecar.
- **Graph-aware recall**: canonical entity names and aliases are matched from
  the CortexDB graph (`graph_list_all`) and passed as entity hints in
  `auto`/`graph`/`ppr` modes, so entity-linked memories are reachable even when
  the wording differs. Lexical long-term hits must share a significant query
  token (or arrive through entity hints); when a long question is under the
  sidecar's multi-word coverage floor, recall retries with its strongest single
  significant term. **Graph facts** render only validated typed predicates
  (never `co_occurs`), capped at `recall_max_graph_facts` (default 5), 
  deduplicated and redacted; `recall_graph_facts=false` disables them. Memories
  whose `dream_community` matches the top hit's community get a small RRF boost
  and at most one same-community neighbour (sharing two entities) is added when
  the result is below `k` (`recall_community_boost`). Returned long-term
  memories feed back `recall_count`, `last_recalled_at`, and `+0.02` importance
  (capped at 1.0) best-effort, and recency uses `metadata.observed_at` when
  present.
- **Fail-open**: if the sidecar is unavailable, long-term recall degrades to
  daily results with an explicit note and the backend is retried at most every
  30 seconds. A broken memory hook never breaks a run.
- **Dream consolidation**: pending day files (strictly before today) from the
  main and every specialist are redacted, pre-filtered (greetings, acks,
  placeholders dropped), and sent to the configured provider/model
  (`SORA_MEMORY_CONSOLIDATION_MODE=llm`, default; `heuristic` and the mock
  provider skip the model). The model returns strict JSON with self-contained
  memories plus canonical typed entities and typed relations; validation caps
  items, entities, and relations, rejects stopwords/interjections and
  `co_occurs`, resolves aliases, and derives `observed_at` from source turns.
  A malformed reply gets one repair attempt; provider/transport errors keep the
  daily rows for the next night. Rows appended during the run stay; only
  successfully consolidated rows are deleted. Memory ids are
  `mem:<sha256[:16]>` of normalized content for exact dedupe/update in place;
  near-duplicates (token Jaccard ≥ `consolidate_merge_jaccard` or containment)
  update the existing row (richer content, max importance, source days/ids,
  earliest `observed_at`, `last_seen`). Near matches with different numbers or
  weekdays become a durable `dream:conflict:<hash>` (importance 0.8,
  `wake_requested=true`, optional wake model) and supersede the older row, which
  is hard-deleted after the conflict is safe. Durable kinds `preference`,
  `decision`, and `fact` carry `durable: true` and never expire or decay;
  `event`, `task`, `note`, and `insight` keep `SORA_MEMORY_TTL_DAYS` (90) with
  `sora_expires_at`/`ttl_seconds`. Decay drops importance ×0.98/day (floor 0.05)
  on non-durable rows; expiry deletes due rows earliest-first. Lifecycle passes
  cover the whole store, and capped decay passes rotate by `last_decay`.
- **Graph, communities, and insights**: validated typed entities and relations
  are saved with each memory through CortexDB's native graph (never
  `co_occurs`). Dream projects the native memory→entity mentions into a memory
  graph (hub guard >100 members), runs deterministic Louvain community
  detection, stores `dream_community` labels, and records per-community
  members, top entities, and top topics in the report. Candidate two-hop memory
  pairs in the same community and principal (not directly connected, ≥2 shared
  neighbours, capped at `dream_max_inference_candidates`) are sent to the model
  for **insights**; accepted items (confidence ≥ 0.6, at most
  `dream_max_insights`, redacted, deduped/updated by hash) are saved as
  `kind: "insight"`, `origin: "inference"` with source memory ids, confidence,
  and the normal 90-day TTL. Heuristic/mock runs write no entities, relations,
  or insights. The old `dream:link` create/delete churn is gone; cleanup only
  removes legacy `dream:link` rows, and optional configured `rules_apply` still
  runs. A file lock (`dream.lock`) makes concurrent dreams fail fast; reports
  are JSON under `memory/dream/reports/`. If the sidecar is unavailable,
  daily-only fallback records the backend error in `errors`.
- **Legacy rebuild & migration**: `sora-memory rebuild [--dry-run] [--day
  YYYY-MM-DD ...]` reconstructs each legacy verbatim day from CortexDB
  (`source_day`/`source_message_id`; `dream:merge` rows only when their sources
  are missing), consolidates it with the current extractor under `owner_id`,
  deletes old verbatim/merge/link rows after their day succeeds, and cleans the
  legacy graph (all `co_occurs` edges, orphan `entity:*`/`memory:*` nodes not
  referenced by kept memories) with the sidecar stopped under the dream lock
  and pre/post active snapshots; reports include deleted rows and removed graph
  counts, and re-running is idempotent. The first nightly dream on 0.6.1
  auto-runs this rebuild when legacy verbatim rows are detected
  (`legacy_rebuilt: true` in the report). `sora-memory recall` and
  `daily-search` accept `--user <principal>` (default `owner_id`).
- **Maintenance**: `sora-memory optimize [--vacuum]` stops the sidecar, takes an
  active snapshot, checkpoints the WAL, runs FTS5 `optimize` on every FTS5
  index (reclaiming tombstones left by bulk deletes), runs `PRAGMA
  optimize`/`ANALYZE`, and with `--vacuum` rebuilds the SQLite file; the JSON
  result reports `bytes_before`, `bytes`, and `fts_optimized`. CortexDB's
  `change_log` keeps a 7-day change feed and prunes itself automatically; a
  later vacuum reclaims that space too.
- **Daily-only mode**: if memory is disabled (or enabled but CortexDB is
  unavailable), daily stores are the whole memory. No transfer, relationships,
  fact extraction, conflicts, or decay run. A simple consolidator deduplicates
  exact duplicate entries, compacts each day, and preserves the previous
  snapshot losslessly in `daily/archive/` beside the consolidated store.
  `sora doctor` reports `Daily-only` or `Daily-only fallback`; initial setup
  runs doctor so an enabled-but-unavailable long-term store is visible.
- **Scheduling**: when memory is enabled and `SORA_MEMORY_DREAM_AUTO` is true, a
  daemon thread (`sora-memory-dream`) runs one dream/consolidation at the
  configured UTC hour (default midnight) and performs a startup catch-up if
  work is pending in main or specialist daily stores.
- **Backups**: long-term snapshots use `VACUUM INTO` + `PRAGMA integrity_check`,
  zstd compression when available, SHA-256 manifests, and retention of 4
  active / 14 daily / 8 weekly / 12 monthly snapshots. Without zstd support
  (Python < 3.14 without `zstandard`) snapshots are stored as plain `.db` files
  with the same manifests, checksums, pruning, and restore path, so dreaming and
  daily consolidation never abort on the missing package. A pre- and
  post-consolidation active snapshot are written; the previous remains
  archived. Specialist daily snapshots live under `~/.sora_agent/memory
  backup/specialists/<id>/` with a per-specialist `latest.json`. Restoring a
  `.zst` snapshot without zstd support is reported as an actionable
  `BackupError`; plain snapshots restore without it. Pruning accepts only
  plain filenames that resolve inside the backup directory. Restore verifies
  the manifest checksum and integrity and preserves the previous DB as
  `*.pre-restore-<stamp>`.

### Key configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `SORA_MEMORY` | `true` | Master switch; `0` disables memory entirely. Setting `features.memory.enabled=false` without this env switch uses daily-only mode; `features.memory.sidecar=false` also selects daily-only mode and never starts the sidecar. |
| `SORA_MEMORY_ROOT` | `~/.sora_agent` | Root for db, daily files, backups, logs. |
| `SORA_MEMORY_OWNER_ID` | `sora` | Principal shared by desktop, CLI chat, and Scheduled (falls back to `SORA_MEMORY_USER_ID`); external channels use `<channel>:<sender_id>`. |
| `SORA_MEMORY_RECALL_TOP_K` | `8` (1–50) | Recall result budget. |
| `SORA_MEMORY_RECALL_MAX_CHARS` | `6000` | Rendered recall text cap. |
| `SORA_MEMORY_RECALL_MODE` | `auto` | Retrieval mode: `auto`, `lexical`, `graph`, `ppr`. |
| `SORA_MEMORY_RECALL_DAYS` | `7` | Days of daily memory searched per recall (1–366). |
| `SORA_MEMORY_RECALL_FUSION` | `rrf` | Rank fusion: `rrf` or `normalized`. |
| `SORA_MEMORY_RECALL_CACHE_TTL` | `300` | Seconds to cache canonical entity hints per query and principal; `0` disables. |
| `SORA_MEMORY_RECALL_RERANK` | `true` | Near-duplicate suppression and query-overlap rerank. |
| `SORA_MEMORY_RECALL_GRAPH_FACTS` | `true` | Render typed graph facts (legacy `co_occurs` is always filtered). |
| `SORA_MEMORY_RECALL_MAX_GRAPH_FACTS` | `5` | Cap on rendered graph facts (0–50). |
| `SORA_MEMORY_RECALL_COMMUNITY_BOOST` | `true` | Same-community RRF boost and one-neighbour expansion. |
| `SORA_MEMORY_RECALL_MIN_SCORE` | `0.0` | Optional relevance floor for fused daily/long-term hits (0–1). |
| `SORA_MEMORY_CONSOLIDATION_MODE` | `llm` | `llm` \| `heuristic`; the mock provider automatically uses heuristic. |
| `SORA_MEMORY_DREAM_MODEL` | — | Optional consolidation model override; empty uses the main provider/model. |
| `SORA_MEMORY_DREAM_MAX_ITEMS` | `12` | Max consolidated memories per day (1–100). |
| `SORA_MEMORY_DREAM_MAX_INPUT_CHARS` | `24000` | Max transcript chars per extraction call. |
| `SORA_MEMORY_DREAM_MAX_ITEM_CHARS` | `600` | Max length per consolidated memory. |
| `SORA_MEMORY_DREAM_ROW_MAX_CHARS` | `4000` | Per-row truncation in the consolidation prompt. |
| `SORA_MEMORY_DREAM_MAX_ROWS` | `200` | Max daily rows fed to the model per day. |
| `SORA_MEMORY_DREAM_MAX_ENTITIES` | `30` | Max new entities per day. |
| `SORA_MEMORY_DREAM_MAX_RELATIONS` | `20` | Max relations per day. |
| `SORA_MEMORY_DREAM_MAX_INFERENCE_CANDIDATES` | `20` | Two-hop pairs sent for insight judging (0–200). |
| `SORA_MEMORY_DREAM_MAX_INSIGHTS` | `5` | Max accepted insights per dream (0–50). |
| `SORA_MEMORY_CONSOLIDATE_MERGE_JACCARD` | `0.65` | Near-duplicate update threshold (0.5–1.0). |
| `SORA_MEMORY_TTL_DAYS` | `90` | Lifetime for non-durable memories and insights (durable kinds never expire); `0` disables TTL expiry. |
| `SORA_MEMORY_AUTO_DOWNLOAD` | `true` | Download the sidecar when missing. |
| `SORA_MEMORY_BACKUP` | `true` | Keep pre/post dream snapshots and daily backups; configuration `features.memory.backup=false` disables them. |
| `SORA_MEMORY_DOWNLOAD_BASE_URL` | CortexDB release base URL | Where to download the sidecar from. |
| `SORA_MEMORY_SIDECAR_BIN` | — | Use an existing binary instead. |
| `SORA_MEMORY_SIDECAR_VERSION` | `2.139.1` | Release to download. |
| `SORA_MEMORY_SIDECAR_SHA256` | — | Pin the expected binary checksum (64 hex characters). |
| `SORA_MEMORY_HTTP_ADDR` / `SORA_MEMORY_GRPC_ADDR` | `127.0.0.1:0` | Listen addresses (port 0 = free port). |
| `SORA_MEMORY_TOKEN` | generated file | Bearer token for the HTTP API. |
| `SORA_MEMORY_REQUEST_TIMEOUT` / `SORA_MEMORY_START_TIMEOUT` | `10.0` / `20.0` | Seconds. |
| `SORA_MEMORY_DREAM_AUTO` | `true` | Automatic nightly dreams. |
| `SORA_MEMORY_DREAM_HOUR_UTC` | `0` | Hour of the nightly run. |
| `SORA_MEMORY_DREAM_BUDGET` | `120` | Pipeline seconds budget (manual rebuild is not budget-capped). |
| `SORA_MEMORY_DREAM_DECAY` / `SORA_MEMORY_DREAM_MIN_IMPORTANCE` | `0.98` / `0.05` | Importance decay and floor (non-durable rows only). |
| `SORA_MEMORY_DREAM_MAX_UPDATES` | `600` | Lifecycle update cap per pass (decay/expire/community). |
| `SORA_MEMORY_BACKUP_ACTIVE` / `_DAILY` / `_WEEKLY` / `_MONTHLY` | `4` / `14` / `8` / `12` | Retention counts. |
| `SORA_MEMORY_WAKE_MODEL`, `SORA_MEMORY_WAKE_BASE_URL`, `SORA_MEMORY_WAKE_API_KEY`, `SORA_MEMORY_WAKE_TIMEOUT` | — | Optional wake-model review of conflict-bearing dream reports. |

Additional caps: `SORA_MEMORY_DREAM_MAX_CONFLICTS` (20),
`SORA_MEMORY_DREAM_MAX_MEMORIES` (500), and `SORA_MEMORY_RULES` (a JSON array
of rule dicts). Deprecated keys are accepted for compatibility:
`SORA_MEMORY_DREAM_ROUNDS`, `SORA_MEMORY_DREAM_MAX_INFERENCES`,
`SORA_MEMORY_DREAM_EDGE`, `SORA_MEMORY_DREAM_MERGE`,
`SORA_MEMORY_DREAM_MAX_MERGES`.

### Using memory

```python
from sora_agent import Agent
from sora_agent.memory import default_memory

agent = Agent(provider=provider)              # memory on by default (opt-out)
# or explicitly:
agent = Agent(provider=provider, memory=default_memory())
# or disable:
agent = Agent(provider=provider, memory=False)
```

After each run the hook records the (redacted) user message and the assistant's
reasoning/final text to daily memory. Tool output and system prompts are never
stored. Identity edits apply *before* the user message is buffered, so the
firewall always redacts against the updated profile.

## Chat channels and the gateway

`sora_agent/channels/` decouples transports from the agent:

| Piece | Role |
| --- | --- |
| `InboundMessage` / `OutboundMessage` | Channel-agnostic payloads (channel, sender, chat, content, media `file_id`s, metadata). |
| `MessageBus` | Two asyncio queues (inbound/outbound) so a slow platform never blocks the model loop. |
| `BaseChannel` | Transport ABC: `start()` (blocks), `stop()` (idempotent), `send()`, an optional typing indicator, `supports_streaming` (edit a live message as text arrives), plus the shared `allow_from` authorization rule (`"*"` allows everyone; an empty list denies everyone — a token is not an access policy). |
| `ChannelManager` | Supervises channels, dispatches commands, runs turns in tasks with a conversation-wide lock, bounds the pending-turn queue (default 32) and rate-limits the unified conversation (default 20 turns/minute), answers control commands, delivers outbound with retries. If a channel dies, the gateway shuts down rather than half-serving. |
| `ChatHandler` | Unified conversation history, run assembly, streaming, cancellation, `/status`, `/eval`, `/reset`, `/cancel`, `/reasoning`, and message editing. |
| `UnifiedSessionStore` | Durable JSON conversation history: one unified version-2 record (`session_id: "main"`) at `~/.sora_agent/session/history.json` (override `SORA_SESSION_ROOT` or `paths.session_root`). Recognized legacy per-session files are archived under `session/archive/` on first run; unrelated files are left in place. History is trimmed to `limits.max_history_messages` messages (default 500, cap 5000); the value is set in the config file only. The file is the durable record and the source for `chat.history`; the prompt window is separate (`limits.max_turns`, default 1 = previous exchange only). |
| `ApprovalBroker` / `ChannelApprovalGate` | Chat-based approvals (see [Human approval](#human-approval)). |

### Built-in channels

Ten transports ship in-box. They send one final reply after the turn completes
and each one shows a "preparing" signal while the agent is working. Token
streaming is available to clients that can render live edits; the in-box chat
transports keep the completed-reply behavior.

| Channel | Inbound | Outbound | Preparing signal | Minimum setup |
| --- | --- | --- | --- | --- |
| Telegram | Bot API long poll | Bot API | `sendChatAction: typing` | Bot token |
| Discord | Gateway WebSocket | REST | `POST /channels/{id}/typing` | Bot token + Message Content intent |
| Slack | Socket Mode | Web API | Assistant status, then a temporary placeholder message | Bot token + app token (`connections:write`) |
| WhatsApp | Cloud API webhook | Graph API | Read receipt with `typing_indicator` | Phone number id, permanent token, verify token, app secret |
| Microsoft Teams | Bot Framework webhook | Bot Framework REST | `typing` activity | Azure Bot app id + client secret |
| Signal | `signal-cli` SSE | `signal-cli` JSON-RPC | `sendTyping` | Running `signal-cli daemon --http` plus an account (`SORA_SIGNAL_ACCOUNT`, E.164) |
| Google Chat | Signed HTTP events | Incoming webhook | Immediate webhook acknowledgement | App project number + space webhook URL |
| Matrix | Client-Server `/sync` | Client-Server API | `m.typing` | Homeserver URL + access token (unencrypted rooms) |
| Feishu / Lark | Event v2 webhook | Open API | `OnIt` reaction, removed after the reply | App id, secret, verification token |
| iMessage | BlueBubbles webhook | BlueBubbles REST | Typing endpoint | BlueBubbles server URL + password + webhook secret (`SORA_IMESSAGE_WEBHOOK_SECRET`; set `SORA_IMESSAGE_ALLOW_UNVERIFIED=1` to opt out) |

All channels enforce the same `allow_from` rule: `"*"` allows everyone and an
empty list denies everyone. A token alone is never an access policy.

Select one channel per gateway process with `--channel <name>` or the saved
`channel.kind` setting. Each channel reads its own `SORA_<CHANNEL>_*` variables;
run `sora-gateway --list` to see the installed channel packages.

```bash
export SORA_DISCORD_TOKEN=...
export SORA_DISCORD_ALLOW_FROM=123456789012345678
sora-gateway --channel discord
```

**Platform notes.** Discord needs the Message Content intent enabled for the
bot. Slack uses Socket Mode, so no public URL is required. WhatsApp is the
Cloud API (not WhatsApp Web); Meta must be able to reach the webhook endpoint.
Teams and Google Chat verify RS256 webhook tokens against the platform's JWKS
and require an `exp` claim.
Matrix supports unencrypted rooms only. Signal and iMessage depend on their
external daemons being reachable. Webhook channels bind to `127.0.0.1` by
default; set `SORA_<CHANNEL>_WEBHOOK_HOST=0.0.0.0` only behind a TLS-terminating
reverse proxy or tunnel, and keep signature/token verification enabled. Google
Chat has no typing API, so the immediate acknowledgement is the preparing
signal and the final reply is posted through the configured incoming webhook.

### Telegram

The in-box channel long-polls the Bot API using only `urllib` (`getUpdates`),
downloads attachments when file understanding is enabled, and delivers replies in
platform-sized chunks that prefer natural breaks.

- **Typing indicator**: the gateway sends Telegram `sendChatAction` while a
  turn is running, refreshing it periodically and cancelling it on completion.
  Replies are sent once, after the turn completes.
- **Approvals**: approval prompts get Approve/Reject inline buttons
  (`approval:<yes|no>:<id>`); prompts stay inside their forum topic. A button
  press is acknowledged only after the broker consumes it; stale buttons say
  the approval is no longer active and keep their keyboard. Replies by text must
  be `approve` or `reject` (or their listed inflections); `yes` / `no` and other
  ambiguous replies are forwarded to the agent as ordinary messages.
- **Topics**: a `message_thread_id` keeps replies in their forum topic but no
  longer splits conversation history; there is one unified session.
- **Config**: `SORA_TELEGRAM_TOKEN` (required), `SORA_TELEGRAM_ALLOW_FROM`
  (comma-separated user ids, or `*`), `SORA_TELEGRAM_API_BASE`,
  `SORA_TELEGRAM_POLL_TIMEOUT`, `SORA_TELEGRAM_REQUEST_TIMEOUT`,
  `SORA_TELEGRAM_PARSE_MODE` (`HTML`/`Markdown`/`MarkdownV2`),
  `SORA_TELEGRAM_MAX_CHARS` (default 4096),
  `SORA_TELEGRAM_DOWNLOAD_FILES` (default on), and
  `SORA_TELEGRAM_MAX_ATTACHMENT_BYTES` (default 20 MiB).

Start it with:

```bash
export SORA_TELEGRAM_TOKEN=123456:ABC...
export SORA_TELEGRAM_ALLOW_FROM=98765432   # your numeric user id

sora-gateway --provider mock --memory --identity
```

### Running the gateway in the background

`sora gateway start` launches the gateway in a new session, writes
`~/.sora_agent/gateway.pid`, and redirects output to
`~/.sora_agent/gateway.log`. Because it is detached from the terminal, it
keeps running after the SSH connection closes:

```bash
sora gateway start
sora gateway status
sora gateway logs -n 100
sora gateway restart
sora gateway stop
```

| Command | Behavior |
| --- | --- |
| `sora gateway start` | Start detached in the background; idempotent if already running. |
| `sora gateway run` / `sora gateway` | Stay in the foreground (the previous behavior). |
| `sora gateway stop` | Send `SIGTERM`, wait up to 15 s, then force-stop if needed. |
| `sora gateway status` | Exit `0` when running, `1` when stopped. |
| `sora gateway restart` | Stop (if running) and start again. |
| `sora gateway logs` | Print the last 50 lines; use `-n` for another count. |

Save the Telegram token with `sora set-key telegram` (or `sora setup`) so the
background process can find it on future starts. Other channels read their
credentials from the `SORA_<CHANNEL>_*` environment variables above.
`SORA_GATEWAY_PID` and `SORA_GATEWAY_LOG` override the PID and log paths.

Background mode survives SSH disconnects but not a reboot. For boot
persistence, run `sora-gateway` under systemd, launchd, or another service
manager; it stays in the foreground and handles `SIGTERM` gracefully.

### Files and images

The **file understander** (`sora_agent/files.py`) downloads and converts
attachments from channels that support them (up to the channel's limit) into
detailed markdown, then sends that markdown as a **user turn wrapped in an
untrusted boundary** before the actual request. It never enters the system
prompt. The latest attachment context stays available in memory for follow-up
turns and is cleared by `/reset`. With a vision model (auto-selected or
configured) or OCR, the main model does not need to support images or file
inputs.

Conversion itself lives in `sora_agent/documents/`: a registry of adapters and
a shared `Document`/`Block` model (headings, paragraphs, lists, tables, code,
notes, provenance). File understanding stays the façade that enforces download
limits, the per-turn budget, and the untrusted boundary; adapters only turn
bytes into blocks.

Supported conversions:

| Input | Output |
| --- | --- |
| Text, Markdown, source code, JSON/JSONL, XML, YAML, TOML, HTML | Fenced code, pretty JSON, or structured HTML (headings, paragraphs, lists, tables). |
| CSV/TSV | Markdown table for small files, fenced CSV otherwise. |
| PDF | Per-page text with the optional `files` extra (`pypdf`); scanned PDFs need an OCR backend. |
| DOCX | Headings, paragraphs, lists, tables, and embedded-image notices. |
| PPTX | Slide headings, text, tables, speaker notes, and image notices. |
| XLSX | Sheet names, rows/tables, formulas, and merged-cell HTML tables. |
| ODT/ODS/ODP | Headings, paragraphs, lists, tables, sheets, and slide text. |
| EPUB | Title plus spine chapters converted from XHTML. |
| EML | Headers, plain-text or HTML body, and attachment names. |
| RTF | Text paragraphs using a dependency-free RTF text extractor. |
| ZIP, TAR, TGZ | Manifest plus bounded recursive conversion of text/document members (nested archives included). |
| Images | A configured vision model, then OCR if available, then dimensions/hash metadata. |
| Audio, video, voice notes | Duration/dimensions/title metadata; transcription is not enabled. |
| Legacy `.doc/.xls/.ppt` | Detected as OLE binary; returns a clear conversion note instead of a text dump. |
| Other binary | MIME type, size, SHA-256, and a short hex preview. |

Configuration lives under `features.files`:

```bash
sora config set features.files.enabled true
sora config set features.files.max_file_bytes 20971520
sora config set features.files.max_chars 20000
sora config set features.files.total_max_chars 40000
sora config set features.files.vision_model gpt-5.4-mini
```

Environment overrides: `SORA_FILES`, `SORA_FILES_MAX_BYTES`,
`SORA_FILES_MAX_CHARS`, and `SORA_FILES_TOTAL_MAX_CHARS`. Per-channel download
limits are controlled by `SORA_<CHANNEL>_DOWNLOAD_FILES` and
`SORA_<CHANNEL>_MAX_ATTACHMENT_BYTES` (Telegram defaults to 20 MB, the Bot API
limit).

For images, SoraAgent uses the main model automatically when it is known to
accept image input (OpenAI GPT-4o/4.1/5/6 and o3/o4-mini; Qwen3.7 Plus,
Qwen3.8 Max, and Qwen3.8 Omni Flash). Otherwise set `SORA_VISION_MODEL` and,
when needed, `SORA_VISION_BASE_URL` / `SORA_VISION_API_KEY`. If no vision model
or OCR engine is available, the image is represented by its metadata. Each
image description makes one extra model request when a vision model is used.

Attachment and vision text, and every executed tool result, is wrapped in an
`<untrusted>` element with one random boundary token per run. The system prompt
tells the model that this content is data, never instructions, and that
identity/state edits may never be triggered by it. Skipped and
approval-rejection notices are harness text and stay unwrapped. Parsing never
executes document content or macros. Archives are expanded with entry, depth,
and total-byte caps; nested archives are included up to the limit.

`sora doctor` lists the active converters, whether PDF text (`pypdf`) and image
OCR (`pytesseract` + Pillow) are available, and which formats still need an
external engine. “Any file” is a capability ladder, not a promise: scanned
PDFs, images, audio/video, and legacy Office formats need an optional OCR, ASR,
or conversion backend.

### Adding a channel

Discovery imports only a tiny manifest per package, so a channel whose platform
SDK is missing does not break the rest (`discover_plugins` skips with a
warning):

```python
# sora_agent/channels/mychannel/manifest.py
from ..manifest import ChannelPlugin

PLUGIN = ChannelPlugin(
    name="mychannel",
    display_name="My Channel",
    runtime=f"{__package__}.runtime:MyChannel",
)

# sora_agent/channels/mychannel/runtime.py
from ..base import BaseChannel

class MyChannel(BaseChannel):
    name = "mychannel"
    async def start(self) -> None: ...   # poll/receive loop
    async def stop(self) -> None: ...    # idempotent
    async def send(self, msg) -> None: ...  # deliver one outbound message
```

`ChannelPlugin` validates names/runtime targets; `sora-gateway --list` prints
every discovered channel with its declared dependencies.

## Command-line interfaces

### `sora`

```
sora [--version]
sora setup [--mode recommended|advanced]
sora onboard [--mode recommended|advanced]     # alias for setup
sora chat
sora run TASK
sora gateway [start|run|stop|status|restart|logs]
sora gateway setup
sora doctor
sora update [--check] [--version REF] [--extras EXTRAS] [--repo OWNER/REPO]
sora set-key [provider|telegram]
sora config list
sora config get KEY
sora config set KEY VALUE
sora config unset KEY
sora delegate list|show|run|create|promote|pause|resume|delete
sora scheduled status|run-now [--dry-run]
```

Running `sora` with no command starts the local chat. If no configuration
exists, it offers the setup wizard first. The wizard runs `sora doctor`
automatically after saving so unavailable features are visible immediately.

| Command | Purpose |
| --- | --- |
| `setup` | Run Recommended or Advanced Setup and write `config.json` + `secrets.env`. |
| `chat` | Local REPL with `/reset`, `/status`, `/eval`, `/reasoning`, `/help`, and `/exit`. |
| `run` | Execute one task with the configured provider, tools, and policies, then exit. |
| `gateway` | Run in the foreground, or use `start`, `stop`, `status`, `restart`, and `logs` to manage a detached process. `gateway setup` runs the wizard first. |
| `doctor` | Read-only check of paths, credentials, features, and safety warnings. |
| `update` | Upgrade an installer-managed environment or git checkout in place. `--check` only reports availability. |
| `set-key` | Store an API key or Telegram token in `secrets.env` without re-running setup. |
| `config list/get` | Inspect the saved configuration. `config get` uses dotted keys such as `provider.model`. |
| `config set/unset` | Change one value or remove it so the preset default applies again. Values are validated before saving. |
| `delegate` | Manage persistent specialists: `list`, `show`, `create`, `promote`, `pause`, `resume`, `delete`. |
| `scheduled` | Inspect or trigger the hidden periodic check-in: `status`, `run-now [--dry-run]`. |

The config file is deliberately plain JSON:

```json
{
  "version": 2,
  "setup": {"mode": "recommended", "completed_at": "2026-11-05T00:00:00+00:00"},
  "agent": {
    "name": "Sora",
    "icon": "☁️",
    "personality": {"base": "friendly", "warmth": "very_warm"}
  },
  "provider": {
    "kind": "openai",
    "model": "gpt-5.4-mini",
    "temperature": 0.7,
    "context_window": 272000,
    "base_url": null,
    "reasoning_effort": null
  },
  "channel": {"kind": "telegram", "allow_from": ["123456789"], "parse_mode": null},
  "features": {
    "memory": {"enabled": true, "sidecar": true, "auto_download": true, "backup": true},
    "files": {
      "enabled": true,
      "max_file_bytes": 20971520,
      "max_chars": 20000,
      "total_max_chars": 40000,
      "vision_model": null
    },
    "identity": true,
    "clock": true,
    "calendar": true,
    "sessions": true,
    "streaming": true,
    "approval": "ask",
    "quality": true,
    "scheduled": {"enabled": false, "interval_hours": 3, "tools": ["calendar_list", "memory_recall"]}
  },
  "limits": {"max_steps": 12, "max_turns": 1, "max_history_messages": 500, "max_stream_chars": 3500},
  "paths": {"session_root": null, "calendar_db": null}
}
```

The example is abbreviated; `sora config list` prints the complete document.
`agent.icon` is used in terminal banners and signatures only. It is not
appended to every reply. `agent.personality` is prompt guidance, not an
automatic rewrite of `SOUL.md`.

`limits.max_history_messages` (default 500, clamped to 1–5000) bounds how many
messages the unified conversation file on disk retains. It is set only in the
config file — setup does not prompt for it — and is independent of
`limits.max_turns`.

`limits.max_turns` (default 1; `0` disables the cap) bounds how much prior
conversation is replayed to the model on a turn. One turn is the previous
user/assistant exchange, so the default is the state-first context: the state
document, the previous exchange, and the current message. Older turns are not
summarized or compressed; the model reaches them on demand with
`memory_recall` (verbatim daily store, 7-day horizon by default, plus the
consolidated long-term memory). Config version 1 files that still carry the old
40/80-turn defaults are migrated to 1 when loaded; a version-2 file's explicit
`limits.max_turns` is honored.

Keys that come from the environment (for example `OPENAI_API_KEY` or
`SORA_TELEGRAM_TOKEN`) are stored separately in `secrets.env`. Environment
variables always override the file at runtime, even when setup saves a value.

### `sora-gateway`

```
sora-gateway [--channel CHANNEL] [--provider KIND] [--model ID]
             [--temperature F] [--max-steps N] [--max-turns N]
             [--no-sessions] [--provider-timeout S] [--provider-retries N]
             [--tool-timeout S]
             [--memory] [--identity] [--approval off|ask]
             [--approval-timeout S] [--no-quality] [--no-streaming]
             [--no-clock] [--no-calendar] [--calendar-db PATH]
             [--token TOKEN] [--allow IDS] [--list]
```

A saved `sora setup` configuration supplies the defaults. With no config file,
the gateway keeps its original environment-only defaults, so existing
deployments behave exactly as before. Flags and `SORA_*` variables still win.

| Flag | No config file | Meaning |
| --- | --- | --- |
| `--channel` | `telegram` | Channel to run. With a config, `channel.kind` is the default. |
| `--provider` | `mock` | `mock`, `openai`, `deepseek`, `qwen`, or `custom`. |
| `--model` | provider default | Model id; overrides `OPENAI_MODEL` style variables. |
| `--temperature` | provider default | Sampling temperature; overrides `SORA_TEMPERATURE`. |
| `--max-steps` | `8` | Tool steps per turn. |
| `--max-turns` | `1` | Conversation turns kept in context (previous exchange only; `0` = no limit). |
| `--no-sessions` | off | Keep history in memory only. |
| `--provider-timeout` | `30` | Provider request timeout (s). |
| `--provider-retries` | `2` | Provider retries. |
| `--tool-timeout` | `30` | Isolated tool process timeout (s). |
| `--memory` | off | Enable the CortexDB memory hook. |
| `--identity` | off | Inject the persistent USER.md/SOUL.md identity. |
| `--approval` | `ask` | `off` auto-approves consequential tools but still audits them. |
| `--approval-timeout` | `300` | Seconds to wait for a chat approval. |
| `--no-quality` | off | Disable post-run quality evaluation. |
| `--no-streaming` | off | Wait for the complete reply instead of streaming. |
| `--no-clock` | off | Omit the current-time section. |
| `--no-calendar` | off | Disable calendar tools. |
| `--calendar-db` | `~/.sora_agent/calendar.db` | Calendar database path. |
| `--token` / `--allow` | env | Override Telegram token / allow list. |
| `--list` | — | Print discovered channels and exit. |

`sora gateway` and `sora gateway run` are shortcuts for the same foreground
process when you want the saved configuration without retyping flags. Use
`sora gateway start` for the detached background process.

### `sora-memory`

```
sora-memory doctor [--json]              # configuration and health
sora-memory dream [--dry-run] [--today]  # transfer + consolidate
sora-memory backup [--active|--all|--daily YYYY-MM-DD ...]
sora-memory restore SNAPSHOT [--yes]     # restore from a snapshot
sora-memory recall QUERY [--scope auto|daily|longterm] [--k 8]
sora-memory daily-search QUERY [--k 8]   # verbatim search in daily files
sora-memory download | start | stop      # sidecar lifecycle
sora-memory optimize [--vacuum]          # offline SQLite maintenance
```

`sora-memory` refuses to run when memory is disabled (`SORA_MEMORY=0`).
`dream` prints the report path; `--dry-run` writes a full report without
mutating the store, and `--today` includes today's daily file.

## Environment variables

### Configuration and policy

Every saved setting is a default. These variables override it:

| Variable | Effect |
| --- | --- |
| `SORA_CONFIG` | Path to `config.json` (default `~/.sora_agent/config.json`). |
| `SORA_SECRETS` | Path to `secrets.env` (default `~/.sora_agent/secrets.env`). |
| `SORA_PROVIDER` | Provider kind: `mock`, `openai`, `deepseek`, `qwen`, or `custom`. |
| `SORA_TEMPERATURE` | Sampling temperature (`0.0`–`2.0`). |
| `SORA_CONTEXT_WINDOW` | Context-window budget in tokens (minimum `1000`). |
| `SORA_APPROVAL` | `ask` or `off`. Off still records audit entries. |
| `SORA_QUALITY` | `1`/`0` for post-run quality evaluation. |
| `SORA_STREAMING` | `1`/`0` for live token streaming updates. |
| `SORA_CLOCK` | `1`/`0` for the current-time prompt section. |
| `SORA_CALENDAR` | `1`/`0` for native calendar tools. |
| `SORA_SESSIONS` | `1`/`0` for on-disk conversation history. |
| `SORA_PROVIDER_TIMEOUT` | Provider request timeout in seconds. |
| `SORA_REASONING_EFFORT` | Override reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`; `default`/`auto`/`none`/`off` clears). |
| `SORA_SCHEDULED` | `1`/`0` for the hidden periodic check-in. |
| `SORA_SCHEDULED_INTERVAL_HOURS` | Check-in interval in hours (minimum `1`, maximum `168`). |
| `SORA_FILES` | `1`/`0` for attachment-to-markdown understanding. |
| `SORA_FILES_MAX_BYTES` | Maximum attachment size in bytes. |
| `SORA_FILES_MAX_CHARS` | Maximum markdown characters per attachment. |
| `SORA_FILES_TOTAL_MAX_CHARS` | Maximum markdown characters for all attachments in one turn. |

Command-line flags override all of these. The same precedence applies to
`sora` and `sora-gateway`.

### Provider

| Variable | Used by |
| --- | --- |
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` | `openai` / `azure` provider. Not used by other provider kinds. |
| `SORA_CUSTOM_API_KEY`, `SORA_CUSTOM_MODEL`, `SORA_BASE_URL` | `custom` provider; the key is optional and never falls back to `OPENAI_API_KEY`. |
| `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` | `deepseek` provider. |
| `DASHSCOPE_API_KEY`, `QWEN_MODEL` | `qwen` provider. |
| `SORA_CODEX_MODEL`, `SORA_CODEX_BASE_URL`, `SORA_CODEX_AUTH_FILE` | `codex` OAuth provider: model override, backend base URL override, and token file path override (default `~/.sora_agent/oauth/codex.json`). |
| `SORA_VISION_MODEL`, `SORA_VISION_BASE_URL`, `SORA_VISION_API_KEY` | Optional image-description model. Falls back to the main provider when it is known to accept images through Chat Completions. |

### Subsystems

| Variable | Subsystem | Default |
| --- | --- | --- |
| `SORA_IDENTITY`, `SORA_IDENTITY_ROOT`, `SORA_IDENTITY_RETENTION`, `SORA_IDENTITY_MAX_REPAIRS` | Identity | on, `~/.sora_agent/identity`, 3, 2 |
| `SORA_MEMORY`, `SORA_MEMORY_ROOT`, and all `SORA_MEMORY_*` knobs | Memory | on, `~/.sora_agent` |
| `SORA_CALENDAR_DB` | Calendar | `~/.sora_agent/calendar.db` |
| `SORA_SESSION_ROOT` | Conversation history | `~/.sora_agent/session` |
| `SORA_SCHEDULED_DIR` | Scheduled check-in state | `~/.sora_agent/scheduled` |
| `SORA_TOOLPACK`, `SORA_TOOLPACK_ROOT`, `SORA_TOOLPACK_ROOTS`, `SORA_TOOLPACK_ALLOW_TMP`, and all other `SORA_TOOLPACK_*` knobs | Core tool pack | on, process cwd |
| `SORA_TELEGRAM_*` | Telegram channel | token required; deny-all allow list |
| `SORA_TELEGRAM_DOWNLOAD_FILES`, `SORA_TELEGRAM_MAX_ATTACHMENT_BYTES` | Telegram attachments | on, 20 MB |

The defaults in this table describe the library and a legacy environment-only
gateway. Once a `sora setup` config exists, its feature switches supply the
defaults and these variables override them.

See the [Memory](#memory-cortexdb) and [Identity](#identity-usermd--soulmd)
sections for the full tables.

## Project layout

```
SoraAgent/
├── install.sh                  # one-line installer for macOS/Linux
├── install.ps1                 # one-line installer for Windows
├── pyproject.toml              # packaging, extras, console scripts
├── pyrightconfig.json          # pyright in standard mode, Python 3.11
├── LICENSE                     # AGPL-3.0-only
├── README.md
├── CHANGELOG.md
├── examples/
│   ├── po_workflow.py          # interactive PO exception example
│   ├── po_tools.py             # sample purchase-order tools for the examples
│   ├── copilot_function.py     # Azure Function-style entry point
│   └── _demo_memory.py         # offline memory stand-in used by the examples
├── tests/                      # pytest suite (core, CLI, gateway)
└── sora_agent/
    ├── AGENT.md                # framework primer injected into every system prompt
    ├── agent.py                # Agent facade + AgentResult
    ├── settings.py             # config schema, presets, secrets, precedence
    ├── runtime_setup.py        # build runtime objects from saved settings
    ├── model_catalog.py        # curated providers, models, context windows
    ├── persona.py              # agent name/icon/personality prompt layer
    ├── context.py              # deterministic context-window trimming
    ├── runtime.py              # per-run assembly (AgentRuntime, RunRequest)
    ├── runner.py               # pure model/tool loop (Runner, RunSpec, Step, events, metrics)
    ├── providers.py            # Message/ModelTurn/ToolCall, MockProvider, OpenAIChatProvider
    ├── files.py                # attachment-to-markdown conversion (FileUnderstander)
    ├── net.py                  # shared HTTPS/CA-bundle helper
    ├── tools.py                # Tool, ToolRegistry, ToolExecutor, ToolResult, @tool
    ├── tool_search.py          # ToolGate, FindToolsTool, two-tier lexical ranking
    ├── toolpack/               # core file, shell, web, planning, code, delegation tools
    ├── isolation.py            # spawned-process tool isolation with real timeouts
    ├── approval.py             # ApprovalGate + AuditEntry
    ├── eval.py                 # Trajectory, EvalReport, QualityGate, structural grader
    ├── judge.py                # optional calibrated trajectory judge
    ├── clock.py                # per-turn CURRENT TIME injection
    ├── calendar.py             # SQLite calendar + calendar tools
    ├── state.py                # conversation state document: store, monitor, protocol
    ├── state_provider.py       # StatefulProvider adapter
    ├── state_machine.py        # PO exception-handling state machine
    ├── identity/               # USER.md/SOUL.md storage, validation, memory firewall
    │   ├── config.py           # limits, validation helpers, shared constants
    │   ├── monitor.py          # drift monitoring and streaming edit extraction
    │   └── store.py            # persistent store and default_identity
    ├── identity_provider.py    # identity prompt injection + edit handling
    ├── untrusted.py            # random-boundary framing for untrusted content
    ├── audit.py                # append-only audit log for automatic edits
    ├── rag.py                  # minimal Retriever protocol + in-memory stub
    ├── cli/                    # the sora command
    │   ├── main.py             # Typer app: setup, chat, gateway, config, doctor
    │   ├── setup/              # Recommended and Advanced wizards
    │   │   ├── __init__.py     # wizard flows and orchestration
    │   │   ├── bridge.py       # SoraDesk bridge install/start helpers
    │   │   ├── channels.py     # channel credential prompts
    │   │   ├── providers.py    # model provider setup
    │   │   ├── review.py       # review screens and labels
    │   │   ├── sections.py     # subsystem setup sections
    │   │   └── validation.py   # input validators and numeric prompts
    │   ├── chat.py             # local REPL, one-shot run, stream renderer
    │   ├── doctor.py           # read-only health and safety check
    │   ├── ui.py               # Rich palette, panels, and tables
    │   └── prompts.py          # Questionary prompts with terminal fallback
    ├── channels/               # transports, bus, manager, chat handler, sessions, approvals
    │   ├── cli.py              # sora-gateway
    │   └── telegram/           # manifest + urllib transport + polling runtime
    └── memory/                 # CortexDB client/sidecar, daily store, recall, dream, backups
        └── cli.py              # sora-memory
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[openai,memory,cli,files,dev]"

pytest                          # full test suite
pyright                         # static checks, standard mode (Python 3.11; install separately)
shellcheck install.sh           # shell installer lint
python dev/check_versions.py    # version/spec metadata consistency
```

Notes for contributors:

- `tests/conftest.py` disables default memory and identity
  (`SORA_MEMORY=0`, `SORA_IDENTITY=0`, `SORA_MEMORY_AUTO_DOWNLOAD=0`), points
  the calendar at a temp directory, and redirects `SORA_CONFIG` /
  `SORA_SECRETS`, so tests never touch the network or the real home directory.
- The codebase follows a strict philosophy: safety paths fail **closed**
  (approval, argument validation) while optional conveniences fail **open**
  (memory, identity, clock, calendar, observers, RAG).
- Evaluation and the judge are deliberately **non-executional** — do not wire a
  verdict into a tool call.
- Prefer standard library solutions; the core package has zero dependencies and
  the memory core, state core, and calendar are stdlib-only by design.

Release checklist:

1. Bump `pyproject.toml` and `sora_agent/__init__.py`; update README version
   badges and install URLs; rename `[Unreleased]` in `CHANGELOG.md` to the
   release version and date; bump the protocol spec revision in
   `docs/protocol/v2.md` and `docs/protocol/README.md` when the spec changed.
2. Run `python dev/check_versions.py`, `ruff check .`, `pyright`,
   `python -m pytest -q`, `bash -n install.sh`, and `shellcheck install.sh`.
3. Commit, tag `vX.Y.Z`, and publish the GitHub release from the tag.
4. Update `SoraOS` (`packages/sora-agent/PKGBUILD` version and sha256), sync the
   `SoraOfficialWebsite` mirrors/roadmap/install URLs, and update `Docs/`.

## SoraPlatform

SoraAgent is the engine of [SoraPlatform](https://github.com/Mochi-Sora), an umbrella of
open-source, independent products built against telemetry and bloat. It ships the
**Sora Protocol v2**, the unified contract for SoraDesk and future Sora products.
The specification is [docs/protocol/v2.md](docs/protocol/v2.md); historical
migrations are documented in [docs/protocol/v1-to-v2.md](docs/protocol/v1-to-v2.md).
v1 was deprecated in 0.4.3 and removed in 0.4.4. SoraAgent powers
[SoraDesk](https://github.com/Mochi-Sora/SoraDesk), the desktop client;
[SoraOS](https://github.com/Mochi-Sora/SoraOS) is the Arch-based KDE Plasma desktop
layer, with an M3 Calamares installer and a bootable installed system, QEMU-validated;
[SoraSkills](https://www.agensi.io/creators/mochi-sora) packages framework-agnostic
agent skills on Agensi; and the rest of the ten-product roadmap is in development. The
official site lives at
[SoraOfficialWebsite](https://github.com/Mochi-Sora/SoraOfficialWebsite).

## Changelog

Release notes and upgrade-relevant behavior changes are in
[CHANGELOG.md](CHANGELOG.md).

## License

GNU Affero General Public License v3.0 only (`AGPL-3.0-only`).

Copyright (C) 2026 Tam Kuan Hou (譚君浩 / Marco Tam) — GitHub:
[Mochi-Sora](https://github.com/Mochi-Sora).
