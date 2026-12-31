"""Per-subsystem setup sections (agent, memory, files, tools, ...)."""

from __future__ import annotations

from ...settings import (
    MemorySettings,
    Settings,
    secrets_path,
    update_secrets,
)
from .. import prompts, ui
from ._compat import package as _pkg


def _configure_delegation(settings: Settings) -> None:
    ui.section(
        "Specialists",
        "The main agent can always use specialists you create. This setting "
        "only controls whether it may create new ones on demand.",
    )
    allow = prompts.confirm(
        "Allow the main agent to create provisional specialists on demand?",
        default=False,
    )
    settings.features.delegation.create_mode = "auto" if allow else "user"
    if allow:
        ui.warning(
            "Auto-created specialists are restricted to research/file/web/"
            "planning tools, and are limited to "
            f"{settings.features.delegation.max_agents} total and "
            f"{settings.features.delegation.max_per_day} per day."
        )
    else:
        ui.info("Only you can create specialists (`sora delegate create`).")


def _configure_agent(settings: Settings, *, minimal: bool) -> None:
    ui.section(
        "Agent",
        "The name and icon are display-only. Personality is prompt guidance, "
        "not an automatic rewrite of SOUL.md.",
    )
    settings.agent.name = prompts.text(
        "Agent name", settings.agent.name
    )
    settings.agent.icon = prompts.text(
        "Display icon (emoji or short text, blank to hide)",
        settings.agent.icon,
    )
    if not minimal:
        enable = prompts.confirm(
            "Enable a personality prompt layer?",
            default=settings.agent.personality.enabled,
        )
        if not enable:
            settings.agent.personality.base = "neutral"
            settings.agent.personality.warmth = "neutral"
        else:
            _ask_personality(settings)
    else:
        _ask_personality(settings)

    settings.provider.temperature = _pkg()._ask_float(
        "Temperature (0.0–2.0)",
        settings.provider.temperature,
        0.0,
        maximum=2.0,
    )


def _ask_personality(settings: Settings) -> None:
    base_choices = [
        ("Professional", "professional"),
        ("Friendly", "friendly"),
        ("Candid", "candid"),
        ("Efficient", "efficient"),
    ]
    settings.agent.personality.base = prompts.select(
        "Personality",
        base_choices,
        default=(
            settings.agent.personality.base
            if settings.agent.personality.base in dict(base_choices).values()
            else "friendly"
        ),
    )
    settings.agent.personality.warmth = prompts.select(
        "Warmth",
        [
            ("Very cold", "very_cold"),
            ("Cold", "cold"),
            ("Neutral", "neutral"),
            ("Warm", "warm"),
            ("Very warm", "very_warm"),
        ],
        default=settings.agent.personality.warmth,
    )


def _configure_memory(settings: Settings) -> None:
    memory = settings.features.memory
    ui.section(
        "Memory",
        "Long-term memory is entirely optional. When it is off, no daily "
        "transcript and no CortexDB database are written.",
    )
    enabled = prompts.confirm(
        "Enable the memory architecture?",
        default=memory.enabled,
    )
    if not enabled:
        settings.features.memory = MemorySettings(enabled=False)
        ui.info("Memory is off. The agent still has the current conversation.")
        return

    memory.enabled = True
    memory.sidecar = prompts.confirm(
        "Use the CortexDB sidecar for long-term memory?",
        default=memory.sidecar,
    )
    memory.auto_download = prompts.confirm(
        "Download the CortexDB sidecar automatically when it is missing?",
        default=memory.auto_download,
    )
    memory.dream = prompts.confirm(
        "Run nightly dream consolidation?",
        default=memory.dream,
    )
    memory.backup = prompts.confirm(
        "Keep backups before each dream run?",
        default=memory.backup,
    )
    memory.wake = prompts.confirm(
        "Ask the main model to review dream reports?",
        default=memory.wake,
    )
    memory.retrieval_mode = prompts.select(
        "Recall retrieval mode",
        [
            ("Auto", "auto"),
            ("Lexical", "lexical"),
            ("Graph", "graph"),
            ("Personalized PageRank", "ppr"),
        ],
        default=memory.retrieval_mode,
    )
    memory.recall_top_k = _pkg()._ask_int(
        "Recall results (top k)", memory.recall_top_k, 1, 50
    )
    memory.recall_max_chars = _pkg()._ask_int(
        "Maximum characters in a recall result",
        memory.recall_max_chars,
        200,
    )
    if memory.dream:
        memory.dream_hour_utc = _pkg()._ask_int(
            "Dream hour (UTC, 0–23)", memory.dream_hour_utc, 0, 23
        )
        memory.dream_rounds = _pkg()._ask_int(
            "Dream rounds", memory.dream_rounds, 1, 20
        )
    if memory.sidecar:
        binary = prompts.text(
            "Sidecar binary path (blank = managed install under ~/.sora_agent/bin)",
            memory.sidecar_binary or "",
        )
        memory.sidecar_binary = binary.strip() or None
        memory.sidecar_start_timeout = _pkg()._ask_float(
            "Sidecar startup timeout (seconds)",
            memory.sidecar_start_timeout,
            1.0,
        )


def _configure_files(settings: Settings) -> None:
    files = settings.features.files
    ui.section(
        "Files and images",
        "Download attachments and turn them into untrusted markdown in a user "
        "turn. This works even when the main model cannot see images.",
    )
    files.enabled = prompts.confirm(
        "Understand incoming files and images?", default=files.enabled
    )
    if not files.enabled:
        ui.info(
            "Attachments are ignored and the model only receives a note that "
            "they were sent."
        )
        return
    max_mb = _pkg()._ask_int(
        "Maximum attachment size (MB)",
        max(1, files.max_file_bytes // (1024 * 1024)),
        1,
    )
    files.max_file_bytes = max_mb * 1024 * 1024
    files.max_chars = _pkg()._ask_int(
        "Maximum characters per attachment", files.max_chars, 500
    )
    files.total_max_chars = _pkg()._ask_int(
        "Maximum characters for all attachments",
        files.total_max_chars,
        files.max_chars,
    )
    model = prompts.text(
        "Vision model (blank = auto-select or use OCR/metadata)",
        files.vision_model or "",
    )
    files.vision_model = model.strip() or None


def _configure_tools(settings: Settings) -> None:
    ui.section(
        "Core tool pack",
        "File, shell, web, planning, code-execution, and delegation tools. "
        "Every tool is hidden behind find_tools. Writes, shell commands, and "
        "code execution still require approval.",
    )
    settings.features.tools = prompts.confirm(
        "Enable the built-in core tool pack?", default=settings.features.tools
    )
    if not settings.features.tools:
        ui.warning(
            "Core tools are off. The agent will only have tools that your "
            "deployment registers itself."
        )


def _configure_web_search(settings: Settings, secrets: dict[str, str]) -> None:
    search = settings.features.web_search
    ui.section(
        "Web search",
        "DuckDuckGo works without a key and is the default. Tavily and Brave "
        "use a saved API key; SearXNG points at your own instance with the JSON "
        "API enabled; Custom points at any compatible JSON endpoint. Keys are "
        "written to secrets.env, never config.json.",
    )
    current = search.provider if search.provider != "auto" else "duckduckgo"
    provider = prompts.select(
        "Search provider",
        [
            ("DuckDuckGo (no key)", "duckduckgo"),
            ("Auto (custom > Tavily > Brave > SearXNG > DuckDuckGo)", "auto"),
            ("Tavily", "tavily"),
            ("Brave", "brave"),
            ("SearXNG instance (JSON API)", "searxng"),
            ("Custom JSON endpoint", "custom"),
            ("Off", "off"),
        ],
        default=current,
    )
    search.provider = provider
    if provider in {"tavily", "brave"}:
        env_name = (
            "TAVILY_API_KEY" if provider == "tavily" else "BRAVE_SEARCH_API_KEY"
        )
        value = prompts.password(
            f"{env_name} (blank = keep the saved key)", allow_blank=True
        )
        if value.strip():
            update_secrets({env_name: value.strip()})
            secrets[env_name] = value.strip()
            ui.success(f"Saved {env_name} to {secrets_path()}")
    elif provider == "searxng":
        url = prompts.text(
            "SearXNG base URL",
            search.searxng_url or "",
            validate=lambda value: (
                True
                if value.strip().startswith(("http://", "https://"))
                else "enter an http:// or https:// URL"
            ),
        )
        search.searxng_url = url.strip() or None
        ui.info(
            "The instance must allow the JSON API (formats includes 'json' in "
            "settings.yml)."
        )
    elif provider == "custom":
        url = prompts.text(
            "Search endpoint URL",
            search.url or "",
            validate=lambda value: (
                True
                if value.strip().startswith(("http://", "https://"))
                else "enter an http:// or https:// URL"
            ),
        )
        search.url = url.strip() or None
        token = prompts.password(
            "Bearer token for the endpoint (blank = keep the saved token/none)",
            allow_blank=True,
        )
        if token.strip():
            update_secrets({"SORA_WEB_SEARCH_API_KEY": token.strip()})
            secrets["SORA_WEB_SEARCH_API_KEY"] = token.strip()
            ui.success("Saved SORA_WEB_SEARCH_API_KEY to secrets.env")
    elif provider in {"duckduckgo", "off"}:
        ui.info(
            "DuckDuckGo needs no key."
            if provider == "duckduckgo"
            else "Web search is off; the web_search tool will return an error."
        )


def _configure_identity(settings: Settings) -> None:
    ui.section(
        "Identity",
        "Identity stores USER.md and SOUL.md, injects them into the prompt, "
        "and redacts those details from memory writes.",
    )
    enabled = prompts.confirm(
        "Enable persistent identity?", default=settings.features.identity
    )
    settings.features.identity = enabled
    if not enabled:
        ui.warning(
            "Identity is off. Memory redaction against USER.md is unavailable."
        )
        return
    root = prompts.text(
        "Identity directory (blank = ~/.sora_agent/identity)",
        settings.paths.identity_root or "",
    )
    settings.paths.identity_root = root.strip() or None


def _configure_clock_calendar(settings: Settings) -> None:
    ui.section(
        "Clock and calendar",
        "The clock adds the current time to the prompt. The calendar exposes "
        "native event and to-do tools.",
    )
    settings.features.clock = prompts.confirm(
        "Inject the current time into the system prompt?",
        default=settings.features.clock,
    )
    settings.features.calendar = prompts.confirm(
        "Enable the native calendar tools?",
        default=settings.features.calendar,
    )
    if settings.features.calendar:
        db = prompts.text(
            "Calendar database path (blank = ~/.sora_agent/calendar.db)",
            settings.paths.calendar_db or "",
        )
        settings.paths.calendar_db = db.strip() or None


def _configure_scheduled(
    settings: Settings, *, default: bool | None = None
) -> None:
    ui.section(
        "Scheduled check-ins",
        "Every few hours Sora quietly asks itself whether there is anything to "
        "ask, tell, or remind you about. It may only read the calendar and "
        "memory; hidden prompts never enter conversation history or memory. "
        "Only a message it decides to send is added to the conversation, so "
        "it uses a small amount of model usage each time it runs.",
    )
    current = settings.features.scheduled
    enabled = prompts.confirm(
        "Enable quiet scheduled check-ins?",
        default=current.enabled if default is None else default,
    )
    current.enabled = enabled
    if not enabled:
        return
    hours = prompts.text(
        "Hours between check-ins (minimum 1)",
        f"{current.interval_hours:g}",
        validate=lambda value: _scheduled_hours_error(value),
    )
    current.interval_hours = max(1.0, float(hours))


def _scheduled_hours_error(value: str) -> bool | str:
    try:
        number = float(value)
    except ValueError:
        return "enter a number of hours"
    if number < 1:
        return "must be at least 1"
    if number > 24 * 7:
        return "must be at most 168"
    return True


def _configure_sessions(settings: Settings) -> None:
    ui.section(
        "Conversation history",
        "Conversation history saves the unified conversation to disk. With it "
        "off, history stays in memory only for the current process; it does not "
        "remove context from the current conversation.",
    )
    enabled = prompts.confirm(
        "Persist the conversation across restarts?", default=settings.features.sessions
    )
    settings.features.sessions = enabled
    if enabled:
        root = prompts.text(
            "Conversation directory (blank = ~/.sora_agent/session)",
            settings.paths.session_root or "",
        )
        settings.paths.session_root = root.strip() or None


def _configure_limits(settings: Settings) -> None:
    ui.section(
        "Limits",
        "Bound tool steps, conversation history, and tool execution time.",
    )
    settings.limits.max_steps = _pkg()._ask_int(
        "Maximum tool steps per turn", settings.limits.max_steps, 1
    )
    settings.limits.max_turns = _pkg()._ask_int(
        "Conversation turns kept in context (1 = previous turn only, 0 = no limit)",
        settings.limits.max_turns,
        0,
    )
    settings.limits.tool_timeout = _pkg()._ask_float(
        "Tool timeout (seconds)", settings.limits.tool_timeout, 0.1
    )
    settings.limits.max_tool_result_chars = _pkg()._ask_int(
        "Maximum tool result characters",
        settings.limits.max_tool_result_chars,
        0,
    )


def _configure_streaming(settings: Settings) -> None:
    ui.section(
        "Streaming",
        "With streaming off, the provider returns one completed message "
        "instead of live token updates.",
    )
    settings.features.streaming = prompts.confirm(
        "Stream responses live?", default=settings.features.streaming
    )


def _configure_approval(settings: Settings) -> None:
    ui.section(
        "Approval",
        "Approval is a policy gate, not a convenience. Turning it off lets "
        "tools marked consequential execute without asking.",
    )
    if settings.features.approval == "off":
        ui.warning_panel(
            "Approval is OFF",
            [
                "Tools marked as requiring approval will execute immediately.",
                "Every call is still recorded in the audit trail, but nothing",
                "stops it before the side effect happens.",
            ],
        )
    settings.features.approval = prompts.select(
        "Approval policy",
        [
            ("Off — execute without asking", "off"),
            ("Ask — require a human decision", "ask"),
        ],
        default=settings.features.approval,
    )
    if settings.features.approval == "ask":
        settings.limits.approval_timeout = _pkg()._ask_float(
            "Approval timeout (seconds)",
            settings.limits.approval_timeout,
            1.0,
        )


def _configure_quality(settings: Settings) -> None:
    ui.section(
        "Quality evaluation",
        "The structural quality gate runs after a turn and never changes "
        "execution. With it off, /eval reports that evaluation is disabled.",
    )
    settings.features.quality = prompts.confirm(
        "Enable post-run quality evaluation?", default=settings.features.quality
    )
