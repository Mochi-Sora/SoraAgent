from __future__ import annotations

import pytest

from sora_agent.cli import setup


def _no_bridge(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    monkeypatch.setattr(setup, "_desktop_bridge_command", lambda: None)
    monkeypatch.setattr(setup, "_bridge_version", lambda: None)
    monkeypatch.setattr(
        setup,
        "_install_desktop_bridge",
        lambda *args, **kwargs: bool(calls.append("install")) or True,
    )
    monkeypatch.setattr(
        setup, "_start_desktop_bridge", lambda: calls.append("start")
    )
    monkeypatch.setattr(setup, "_bridge_running", lambda: False)


def test_bridge_skip_override(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _no_bridge(monkeypatch, calls)
    monkeypatch.setenv("SORA_BRIDGE", "skip")
    setup._configure_desktop_bridge()
    assert calls == []


def test_bridge_install_override(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _no_bridge(monkeypatch, calls)
    monkeypatch.setenv("SORA_BRIDGE", "install")
    setup._configure_desktop_bridge()
    assert calls == ["install", "start"]


def test_bridge_start_override(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _no_bridge(monkeypatch, calls)
    monkeypatch.setenv("SORA_BRIDGE", "start")
    setup._configure_desktop_bridge()
    assert calls == ["start"]


def test_bridge_prompt_can_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _no_bridge(monkeypatch, calls)
    monkeypatch.delenv("SORA_BRIDGE", raising=False)
    monkeypatch.setattr(setup.prompts, "select", lambda *args, **kwargs: "skip")
    setup._configure_desktop_bridge()
    assert calls == []


def test_bridge_prompt_can_install(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _no_bridge(monkeypatch, calls)
    monkeypatch.delenv("SORA_BRIDGE", raising=False)
    monkeypatch.setattr(setup.prompts, "select", lambda *args, **kwargs: "install")
    setup._configure_desktop_bridge()
    assert calls == ["install", "start"]
