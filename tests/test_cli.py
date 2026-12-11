"""Tests for the optional ``sora`` command line and its pure helpers."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from sora_agent.cli.main import app
from sora_agent.cli.setup import (
    _configure_files,
    _mask,
    _validate_allow,
    _validate_float,
    _validate_int,
    _validate_nonempty,
    run_wizard,
)
from sora_agent.settings import (
    advanced_settings,
    load_secrets,
    load_settings,
    recommended_settings,
    save_settings,
)

runner = CliRunner()


def _invoke(*args: str, input_text: str | None = None):
    return runner.invoke(app, list(args), input=input_text)


def _loaded():
    settings = load_settings()
    assert settings is not None
    return settings


# ---------------------------------------------------------------------------
# Root command
# ---------------------------------------------------------------------------


def test_version_flag():
    result = _invoke("--version")

    assert result.exit_code == 0
    assert "sora-agent" in result.stdout


def test_help_lists_the_primary_commands():
    result = _invoke("--help")

    assert result.exit_code == 0
    for name in ("setup", "chat", "run", "gateway", "doctor", "update", "config"):
        assert name in result.stdout


def test_typer_callbacks_avoid_pep604_unions():
    """Typer resolves command annotations with ``get_type_hints`` at runtime.

    ``from __future__ import annotations`` only defers the syntax check; on
    Python 3.9 ``get_type_hints`` still evaluates the annotation and PEP 604
    unions (``str | None``) raise ``TypeError``. The advertised floor is 3.9,
    so command callbacks must use ``Optional[...]`` / ``Union[...]``.
    """

    def iter_callbacks(application):
        stack = [application]
        seen = set()
        while stack:
            current = stack.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            callback = getattr(current, "registered_callback", None)
            if callback is not None and callback.callback is not None:
                yield callback.callback
            for command in getattr(current, "registered_commands", []):
                if command.callback is not None:
                    yield command.callback
            for group in getattr(current, "registered_groups", []):
                sub = getattr(group, "typer", None)
                if sub is not None:
                    stack.append(sub)

    offenders = {}
    for callback in iter_callbacks(app):
        for name, annotation in getattr(callback, "__annotations__", {}).items():
            text = annotation if isinstance(annotation, str) else str(annotation)
            if "|" in text:
                label = f"{callback.__module__}.{callback.__qualname__}:{name}"
                offenders[label] = text

    assert not offenders, (
        "Use Optional/Union in Typer callbacks; PEP 604 unions break "
        f"typing.get_type_hints on Python 3.9: {offenders}"
    )


# ---------------------------------------------------------------------------
# config get/set/unset
# ---------------------------------------------------------------------------


def test_configure_files_reads_limits(monkeypatch):
    settings = recommended_settings()
    answers = iter([5, 1000, 2000])
    monkeypatch.setattr(
        "sora_agent.cli.setup.prompts.confirm", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        "sora_agent.cli.setup.prompts.text",
        lambda *args, **kwargs: "vision-x",
    )
    monkeypatch.setattr(
        "sora_agent.cli.setup._ask_int", lambda *args, **kwargs: next(answers)
    )

    _configure_files(settings)

    files = settings.features.files
    assert files.enabled is True
    assert files.max_file_bytes == 5 * 1024 * 1024
    assert files.max_chars == 1000
    assert files.total_max_chars == 2000
    assert files.vision_model == "vision-x"


def test_configure_files_can_disable_understanding(monkeypatch):
    settings = recommended_settings()
    monkeypatch.setattr(
        "sora_agent.cli.setup.prompts.confirm", lambda *args, **kwargs: False
    )

    _configure_files(settings)

    assert settings.features.files.enabled is False


def test_config_get_set_and_unset_round_trip():
    save_settings(recommended_settings())

    result = _invoke("config", "get", "provider.model")
    assert result.exit_code == 0
    assert recommended_settings().provider.model in result.stdout

    result = _invoke("config", "set", "provider.temperature", "0.25")
    assert result.exit_code == 0
    assert _loaded().provider.temperature == 0.25

    result = _invoke("config", "set", "features.quality", "false")
    assert result.exit_code == 0
    assert _loaded().features.quality is False

    result = _invoke("config", "unset", "provider.temperature")
    assert result.exit_code == 0
    assert _loaded().provider.temperature == 0.7


def test_config_rejects_unknown_keys_and_bad_values():
    save_settings(advanced_settings())

    result = _invoke("config", "get", "provider.nope")
    assert result.exit_code == 1

    result = _invoke("config", "set", "provider.temperature", "not-a-number")
    assert result.exit_code == 1
    assert _loaded().provider.temperature == 0.1

    result = _invoke("config", "set", "features.quality", "maybe")
    assert result.exit_code == 1


def test_config_list_prints_valid_json():
    save_settings(recommended_settings())

    result = _invoke("config", "list")

    assert result.exit_code == 0
    assert '"mode": "recommended"' in result.stdout


# ---------------------------------------------------------------------------
# Secrets and doctor
# ---------------------------------------------------------------------------


def test_set_key_writes_a_private_secrets_file():
    result = _invoke("set-key", "provider", input_text="sk-test\n")

    assert result.exit_code == 0
    assert load_secrets()["OPENAI_API_KEY"] == "sk-test"


def test_doctor_reports_no_configuration():
    result = _invoke("doctor")

    assert result.exit_code == 1
    assert "No configuration" in result.stdout


def test_doctor_reports_a_configured_mock_install():
    settings = advanced_settings()
    settings.provider.kind = "mock"
    settings.provider.model = "mock"
    save_settings(settings)

    result = _invoke("doctor")

    assert result.exit_code == 0
    assert "advanced" in result.stdout
    assert "Mock (offline)" in result.stdout
    assert "(not required)" in result.stdout
    assert "Approval is OFF" in result.stdout
    assert "Quality evaluation is OFF" in result.stdout
    assert "Web search" in result.stdout
    assert "DuckDuckGo" in result.stdout


# ---------------------------------------------------------------------------
# Wizard helpers
# ---------------------------------------------------------------------------


def test_wizard_rejects_unknown_modes_before_touching_the_terminal():
    with pytest.raises(ValueError):
        run_wizard("quickstart")


@pytest.mark.parametrize("value", ["", "*", "1", "1, 2, -100"])
def test_allow_list_accepts_numeric_ids(value):
    assert _validate_allow(value) is True


@pytest.mark.parametrize("value", ["@sora", "1,two", "abc"])
def test_allow_list_rejects_non_numeric_ids(value):
    assert isinstance(_validate_allow(value), str)


def test_numeric_validators_enforce_bounds():
    assert _validate_int("5", 1, 10) is True
    assert isinstance(_validate_int("0", 1, 10), str)
    assert isinstance(_validate_int("11", 1, 10), str)
    assert _validate_float("0.5", 0.0, 2.0) is True
    assert isinstance(_validate_float("2.5", 0.0, 2.0), str)
    assert _validate_nonempty("x") is True
    assert isinstance(_validate_nonempty("   "), str)


def test_mask_never_prints_a_whole_secret():
    assert _mask("short") == "•••••"
    masked = _mask("1234567890")
    assert "1234567890" not in masked
    assert masked.startswith("1234")
    assert masked.endswith("7890")




def test_setup_finish_runs_doctor(monkeypatch, tmp_path):
    from sora_agent.cli import doctor as doctor_module
    from sora_agent.cli import setup as setup_module

    settings = advanced_settings()
    settings.features.memory.enabled = False
    settings.features.memory.sidecar = False
    settings.paths.memory_root = str(tmp_path / "memory")
    called = []

    monkeypatch.setattr(setup_module, "save_settings", lambda value: tmp_path / "config.json")
    monkeypatch.setattr(setup_module, "save_secrets", lambda value: tmp_path / "secrets.env")
    monkeypatch.setattr(setup_module, "_next_steps", lambda value: None)
    monkeypatch.setattr(setup_module.prompts, "confirm", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        doctor_module,
        "run_doctor",
        lambda value, secrets: called.append((value, secrets)) or 0,
    )

    setup_module._finish(settings, {})

    assert len(called) == 1
    assert called[0][0] is settings


def test_channel_choices_include_ten_channels_and_desktop():
    from sora_agent.cli.setup import _CHANNEL_CHOICES

    kinds = {kind for kind, _label in _CHANNEL_CHOICES}
    assert kinds == {
        "desktop",
        "telegram",
        "discord",
        "slack",
        "whatsapp",
        "teams",
        "signal",
        "googlechat",
        "matrix",
        "feishu",
        "imessage",
    }


def test_recommended_channel_can_select_desktop(monkeypatch):
    from sora_agent.cli import setup as setup_module

    settings = recommended_settings()
    monkeypatch.setattr(
        setup_module.prompts, "select", lambda *args, **kwargs: "desktop"
    )

    setup_module._configure_channel(settings, {}, advanced=False)

    assert settings.channel.kind == "desktop"
    assert settings.channel.allow_from == ()


def test_channel_select_maps_display_label_to_kind(monkeypatch):
    """Choosing the SoraDesk entry by label must store ``desktop``, not the

    label. The gateway loads ``sora_agent.channels.<kind>``, so a label such as
    "Desktop app (SoraDesk)" produced an import error before this was fixed.
    """

    from sora_agent.cli import setup as setup_module

    captured: list[list[tuple[str, str]]] = []

    def fake_select(message, choices, default=None, **kwargs):
        captured.append(list(choices))
        for title, value in choices:
            if title == "Desktop app (SoraDesk)":
                return value
        raise AssertionError("SoraDesk choice missing")

    monkeypatch.setattr(setup_module.prompts, "select", fake_select)

    settings = recommended_settings()
    setup_module._configure_channel(settings, {}, advanced=False)

    assert settings.channel.kind == "desktop"
    assert ("Desktop app (SoraDesk)", "desktop") in captured[0]
    # Every value must be a canonical kind understood by the gateway.
    valid_kinds = set(setup_module._CHANNEL_LABELS)
    assert all(value in valid_kinds for _title, value in captured[0])


def test_non_telegram_channel_prompts_credentials(monkeypatch):
    from sora_agent.cli import setup as setup_module

    settings = recommended_settings()
    secrets: dict[str, str] = {}
    monkeypatch.setattr(
        setup_module.prompts, "select", lambda *args, **kwargs: "discord"
    )
    monkeypatch.setattr(
        setup_module.prompts, "password", lambda *args, **kwargs: "discord-token"
    )
    monkeypatch.setattr(
        setup_module.prompts, "text", lambda *args, **kwargs: "*"
    )

    setup_module._configure_channel(settings, secrets, advanced=True)

    assert settings.channel.kind == "discord"
    assert secrets["SORA_DISCORD_TOKEN"] == "discord-token"
    assert settings.channel.allow_from == ("*",)


def test_desktop_bridge_start_uses_installed_command(monkeypatch):
    from sora_agent.cli import setup as setup_module

    calls = []

    class Result:
        returncode = 0
        stdout = "sora-desktop started"
        stderr = ""

    monkeypatch.setattr(
        setup_module, "_desktop_bridge_command", lambda: ["sora-desktop"]
    )
    monkeypatch.setattr(
        setup_module.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or Result(),
    )
    monkeypatch.setattr(setup_module.ui, "section", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup_module.ui, "info", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup_module.ui, "success", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup_module.ui, "warning", lambda *args, **kwargs: None)

    setup_module._start_desktop_bridge()

    assert calls == [["sora-desktop", "start"]]
