"""``sora scheduled``: inspect or manually trigger the hidden check-in."""

from __future__ import annotations

import contextlib
from datetime import datetime

import typer

from ..provider_resolver import ProviderResolver
from ..runtime_setup import (
    build_identity,
    build_memory,
    build_scheduled_runner,
    build_sessions,
    scheduled_enabled,
    scheduled_interval_hours,
)
from ..scheduled import ScheduledStateStore, TickOutcome
from ..settings import SettingsError, load_secrets, load_settings
from . import ui

app = typer.Typer(
    add_completion=False,
    help="Inspect or trigger the hidden periodic check-in.",
)


def _tools_label(settings) -> str:
    tools = settings.features.scheduled.tools
    return ", ".join(tools) if tools else "(none)"


@app.command("status")
def status() -> None:
    """Show whether Scheduled is enabled and when it next runs."""
    try:
        settings = load_settings()
    except SettingsError as exc:
        ui.error(str(exc))
        raise typer.Exit(1) from exc
    if settings is None:
        ui.error("No configuration found. Run `sora setup` first.")
        raise typer.Exit(1)
    store = ScheduledStateStore()
    state = store.load()
    runner = build_scheduled_runner(settings)
    now = datetime.now().astimezone()
    enabled = scheduled_enabled(settings)
    rows = [
        ("Enabled", "yes" if enabled else "no"),
        ("Interval", f"{scheduled_interval_hours(settings):g} hours"),
        ("Tools", _tools_label(settings)),
        ("State file", str(store.state_path)),
        ("Last attempt", state.last_attempt_at or "never"),
        ("Last decision", state.last_decision or "never"),
        ("Last message", state.last_message or "(none)"),
        ("Recent delivered", str(len(state.recent_notifications))),
        ("Last error", state.last_error or "(none)"),
        ("Next due", runner.next_due(now).isoformat() if enabled else "disabled"),
    ]
    ui.kv_table("Scheduled", rows)
    usage = state.usage
    if usage:
        ui.info(
            "Last usage: {total} tokens ({cached} cached, {reasoning} reasoning)".format(
                total=usage.get("total_tokens", 0),
                cached=usage.get("cached_tokens", 0),
                reasoning=usage.get("reasoning_tokens", 0),
            )
        )


@app.command("run-now")
def run_now(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Ask the model but write nothing."
    ),
) -> None:
    """Run one check-in immediately, ignoring the interval."""
    try:
        settings = load_settings()
        secrets = load_secrets()
    except SettingsError as exc:
        ui.error(str(exc))
        raise typer.Exit(1) from exc
    if settings is None:
        ui.error("No configuration found. Run `sora setup` first.")
        raise typer.Exit(1)
    identity = build_identity(settings)
    memory = build_memory(settings, identity, secrets)
    sessions = build_sessions(settings)
    resolver = ProviderResolver(settings, secrets)
    try:
        runner = build_scheduled_runner(
            settings,
            provider_resolver=resolver,
            memory=memory,
            sessions=sessions,
        )
        outcome = runner.tick(force=True, dry_run=dry_run)
    except Exception as exc:
        ui.error(f"{type(exc).__name__}: {exc}")
        raise typer.Exit(1) from exc
    finally:
        if memory is not None:
            with contextlib.suppress(Exception):
                memory.close()
    _print_outcome(outcome, dry_run=dry_run)


def _print_outcome(outcome: TickOutcome, *, dry_run: bool) -> None:
    rows = [
        ("Decision", outcome.decision),
        ("Duration", f"{outcome.duration:.2f}s"),
        (
            "Tokens",
            str(outcome.usage.get("total_tokens", 0)) if outcome.usage else "n/a",
        ),
    ]
    if outcome.error:
        rows.append(("Error", outcome.error))
    ui.kv_table("Scheduled run", rows)
    if outcome.message:
        label = (
            "Would send"
            if dry_run
            else ("Sent" if outcome.delivered else "Draft")
        )
        ui.info(f"{label}: {outcome.message}")
    elif outcome.decision in {"no", "unclear", "silent"}:
        ui.info("Stayed silent.")
