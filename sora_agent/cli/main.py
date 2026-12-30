"""The ``sora`` command line: setup, chat, gateway, config, and doctor."""

from __future__ import annotations

import json
import sys
from typing import Any

import typer

from .. import __version__
from ..channels.cli import main as gateway_main
from ..model_catalog import provider_info
from ..providers import ProviderConfigError
from ..runtime_setup import provider_kind
from ..settings import (
    MODES,
    Settings,
    SettingsError,
    config_path,
    load_secrets,
    load_settings,
    save_settings,
    secrets_path,
    update_secrets,
)
from . import daemon as gateway_daemon
from . import delegate as delegate_module
from . import doctor as doctor_module
from . import prompts, ui
from . import scheduled as scheduled_module
from . import update as update_module
from .chat import interactive, run_once
from .setup import run_wizard

app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    no_args_is_help=False,
    pretty_exceptions_show_locals=False,
    help="SoraAgent: setup, terminal chat, gateway, and configuration.",
)
app.add_typer(delegate_module.app, name="delegate")
app.add_typer(scheduled_module.app, name="scheduled")


@app.callback()
def root(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", help="Show the version and exit."
    ),
) -> None:
    if version:
        typer.echo(f"sora-agent {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        raise typer.Exit(_chat_impl())


@app.command()
def setup(
    mode: str = typer.Option(
        None,
        "--mode",
        "-m",
        help="Skip the menu: recommended or advanced.",
    ),
) -> None:
    """Create or refresh ~/.sora_agent/config.json."""
    if mode is not None and mode.lower() not in MODES:
        raise typer.BadParameter(f"choose one of {', '.join(MODES)}")
    if not run_wizard(mode):
        raise typer.Exit(0)


@app.command()
def onboard(
    mode: str = typer.Option(
        None,
        "--mode",
        "-m",
        help="Skip the menu: recommended or advanced.",
    ),
) -> None:
    """Alias for `sora setup`."""
    setup(mode=mode)


@app.command()
def gateway(
    action: str = typer.Argument(
        "",
        help="run, start, stop, status, restart, logs, or setup.",
    ),
    lines: int = typer.Option(
        50,
        "--lines",
        "-n",
        help="Log lines shown by `sora gateway logs`.",
    ),
) -> None:
    """Run the gateway, manage it in the background, or configure it."""
    if action == "setup":
        if not run_wizard():
            raise typer.Exit(0)
        return
    if action in {"start", "stop", "status", "restart", "logs"}:
        if action == "start":
            code = gateway_daemon.start_gateway()
        elif action == "stop":
            code = gateway_daemon.stop_gateway()
        elif action == "status":
            code = gateway_daemon.status_gateway()
        elif action == "restart":
            code = gateway_daemon.restart_gateway()
        else:
            code = gateway_daemon.show_logs(lines)
        raise typer.Exit(code)
    if action not in {"", "run"}:
        raise typer.BadParameter(
            "use `sora gateway run|start|stop|status|restart|logs|setup`"
        )
    try:
        load_settings()
    except SettingsError as exc:
        ui.error(str(exc))
        raise typer.Exit(2) from exc
    raise typer.Exit(gateway_main([]))


@app.command()
def chat() -> None:
    """Chat with Sora in this terminal."""
    raise typer.Exit(_chat_impl())


@app.command("run")
def run_command(
    task: str = typer.Argument(..., help="One task to run, then exit."),
) -> None:
    """Run one task without opening the interactive chat."""
    settings, secrets = _load_for_use()
    if settings is None:
        raise typer.Exit(1)
    try:
        code = run_once(settings, secrets, task)
    except ProviderConfigError as exc:
        ui.error(str(exc))
        code = 2
    raise typer.Exit(code)


@app.command()
def doctor() -> None:
    """Check configuration, credentials, paths, and safety posture."""
    settings, secrets = _load()
    raise typer.Exit(doctor_module.run_doctor(settings, secrets))


@app.command()
def update(
    check: bool = typer.Option(
        False,
        "--check",
        "--dry-run",
        help="Check for an update without installing it.",
    ),
    version: str = typer.Option(
        "latest",
        "--version",
        "--ref",
        "-v",
        help="Release tag or branch to install (latest, main, v0.2.0).",
    ),
    # Typer evaluates these annotations at runtime; the 3.11 floor supports
    # PEP 604 unions directly.
    extras: str | None = typer.Option(
        None,
        "--extras",
        "-e",
        help="Comma-separated extras, or 'none' for the core only.",
    ),
    repo: str | None = typer.Option(
        None,
        "--repo",
        help="GitHub repository to update from (owner/name).",
    ),
) -> None:
    """Update SoraAgent to the latest release or an explicit branch/tag."""
    try:
        code = update_module.run_update(
            check=check,
            version=version,
            extras=extras,
            repo=repo,
        )
    except update_module.UpdateError as exc:
        ui.error(str(exc))
        raise typer.Exit(2) from exc
    raise typer.Exit(code)


@app.command("login")
def login(
    provider: str = typer.Argument(
        "codex", help="OAuth provider to sign in to (codex)."
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Print the sign-in URL without opening a browser.",
    ),
    paste: bool = typer.Option(
        False,
        "--paste",
        help=(
            "Paste the callback URL from your browser instead of listening on "
            "localhost (for remote/SSH/VPS hosts where the browser runs elsewhere)."
        ),
    ),
    device: bool = typer.Option(
        False,
        "--device",
        "--device-auth",
        help=(
            "Sign in with a one-time device code: open the printed URL and "
            "enter the code (best for VPS/SSH hosts)."
        ),
    ),
) -> None:
    """Sign in to an OAuth model provider."""
    name = provider.strip().lower()
    if name not in {"codex", "codex-oauth"}:
        raise typer.BadParameter("only the `codex` provider supports OAuth sign-in")
    if paste and device:
        ui.error("Choose either --paste or --device, not both.")
        raise typer.Exit(2)
    from ..codex_auth import (
        CodexAuthError,
        codex_auth_path,
        prefer_device_login,
        run_device_login,
        run_login,
    )

    use_device = device or (
        not paste and not no_browser and prefer_device_login()
    )
    try:
        if use_device:
            tokens = run_device_login(notify=ui.info)
        else:
            tokens = run_login(
                open_browser=not no_browser, manual=paste, notify=ui.info
            )
    except (CodexAuthError, KeyboardInterrupt) as exc:
        ui.error(str(exc) or "Sign-in cancelled.")
        raise typer.Exit(1) from exc
    identity = tokens.email or (
        f"{tokens.account_id[:8]}…" if tokens.account_id else "unknown"
    )
    plan = f" ({tokens.plan_type})" if tokens.plan_type else ""
    ui.success(f"Signed in to Codex as {identity}{plan}.")
    ui.info(f"Saved to {codex_auth_path()}.")
    ui.info(
        "Select the `codex` provider in `sora setup` or with "
        "`sora config set provider.kind codex`."
    )


@app.command("logout")
def logout(
    provider: str = typer.Argument(
        "codex", help="OAuth provider to sign out of (codex)."
    ),
) -> None:
    """Remove saved OAuth credentials."""
    name = provider.strip().lower()
    if name not in {"codex", "codex-oauth"}:
        raise typer.BadParameter("only the `codex` provider supports OAuth sign-in")
    from ..codex_auth import CodexAuthError, CodexTokenStore

    store = CodexTokenStore()
    try:
        had = store.load() is not None
        store.clear()
    except CodexAuthError as exc:
        ui.error(str(exc))
        raise typer.Exit(1) from exc
    if had:
        ui.success("Signed out of Codex.")
    else:
        ui.info("No saved Codex sign-in was found.")


@app.command("set-key")
def set_key(
    target: str = typer.Argument(
        "provider", help="`provider` or `telegram`."
    ),
) -> None:
    """Store an API key or Telegram token in secrets.env."""
    settings, _ = _load()
    if target == "telegram":
        env_name = "SORA_TELEGRAM_TOKEN"
        label = "Telegram bot token"
    elif target == "provider":
        kind = provider_kind(settings) if settings is not None else "openai"
        info = provider_info(kind)
        if info is not None and info.oauth:
            ui.error(
                f"provider {kind!r} uses OAuth sign-in; run `sora login {info.id}`"
            )
            raise typer.Exit(1)
        if info is None or not info.key_env:
            ui.error(
                f"provider {kind!r} does not use an API key; choose a real provider first"
            )
            raise typer.Exit(1)
        env_name = info.key_env
        label = f"{env_name} for {kind}"
    else:
        raise typer.BadParameter("target must be `provider` or `telegram`")
    try:
        value = prompts.password(label, allow_blank=False)
    except (prompts.WizardCancelled, KeyboardInterrupt) as exc:
        ui.error("A value is required; nothing was saved.")
        raise typer.Exit(1) from exc
    update_secrets({env_name: value})
    ui.success(f"Saved {env_name} to {secrets_path()}")
    ui.info(
        "The environment still overrides the file when the same variable is "
        "set in your shell."
    )


config_app = typer.Typer(
    add_completion=False,
    help="Read and edit ~/.sora_agent/config.json without the wizard.",
)
app.add_typer(config_app, name="config")


@config_app.command("list")
def config_list() -> None:
    """Print the full configuration as JSON."""
    settings, _ = _load()
    if settings is None:
        raise typer.Exit(1)
    ui.console.print_json(
        json.dumps(settings.to_dict(), ensure_ascii=False, indent=2)
    )


@config_app.command("get")
def config_get(key: str = typer.Argument(..., help="Dotted key.")) -> None:
    """Read one value, for example `provider.model`."""
    settings, _ = _load()
    if settings is None:
        raise typer.Exit(1)
    try:
        value = _navigate(settings.to_dict(), key)
    except KeyError:
        ui.error(f"unknown key: {key}")
        raise typer.Exit(1) from None
    if isinstance(value, (dict, list)):
        ui.console.print_json(json.dumps(value, ensure_ascii=False))
    else:
        typer.echo(value)


@config_app.command("set")
def config_set(
    key: str = typer.Argument(..., help="Dotted key."),
    value: str = typer.Argument(..., help="New value."),
) -> None:
    """Change one value and save the configuration."""
    settings, _ = _load()
    if settings is None:
        ui.error(f"No configuration at {config_path()}; run `sora setup`.")
        raise typer.Exit(1)
    data = settings.to_dict()
    try:
        current = _navigate(data, key)
    except KeyError:
        ui.error(f"unknown key: {key}")
        raise typer.Exit(1) from None
    try:
        coerced = _coerce(value, current)
        _assign(data, key, coerced)
        updated = Settings.from_dict(data)
        save_settings(updated)
    except (SettingsError, ValueError) as exc:
        ui.error(str(exc))
        raise typer.Exit(1) from exc
    ui.success(f"{key}: {current!r} → {coerced!r}")


@config_app.command("unset")
def config_unset(key: str = typer.Argument(..., help="Dotted key.")) -> None:
    """Remove one value so the preset default applies again."""
    settings, _ = _load()
    if settings is None:
        ui.error(f"No configuration at {config_path()}; run `sora setup`.")
        raise typer.Exit(1)
    data = settings.to_dict()
    try:
        _unset(data, key)
        updated = Settings.from_dict(data)
        save_settings(updated)
    except (SettingsError, KeyError) as exc:
        ui.error(str(exc))
        raise typer.Exit(1) from exc
    ui.success(f"Removed {key}.")


def _load() -> tuple[Settings | None, dict[str, str]]:
    try:
        return load_settings(), load_secrets()
    except SettingsError as exc:
        ui.error(str(exc))
        return None, {}


def _load_for_use() -> tuple[Settings | None, dict[str, str]]:
    settings, secrets = _load()
    if settings is not None:
        return settings, secrets
    if not sys.stdin.isatty():
        ui.error("No configuration found. Run `sora setup` first.")
        return None, secrets
    ui.warning("No configuration found; starting setup.")
    if not run_wizard():
        ui.error("Setup did not finish, so there is nothing to run.")
        return None, secrets
    return load_settings(), load_secrets()


def _chat_impl() -> int:
    settings, secrets = _load_for_use()
    if settings is None:
        return 1
    try:
        return interactive(settings, secrets)
    except ProviderConfigError as exc:
        ui.error(str(exc))
        return 2


def _navigate(data: Any, key: str) -> Any:
    current = data
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(key)
        current = current[part]
    return current


def _assign(data: Any, key: str, value: Any) -> None:
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            raise KeyError(key)
        current = current[part]
    if not isinstance(current, dict) or parts[-1] not in current:
        raise KeyError(key)
    current[parts[-1]] = value


def _unset(data: Any, key: str) -> None:
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            raise KeyError(key)
        current = current[part]
    if not isinstance(current, dict) or parts[-1] not in current:
        raise KeyError(key)
    del current[parts[-1]]


def _coerce(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        folded = raw.strip().lower()
        if folded in {"1", "true", "yes", "on"}:
            return True
        if folded in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"expected a boolean, got {raw!r}")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        text = raw.strip()
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("expected a JSON list")
            return parsed
        return [part.strip() for part in text.split(",") if part.strip()]
    if current is None:
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def main() -> None:
    app()
