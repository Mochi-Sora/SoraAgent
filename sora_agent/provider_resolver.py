"""Live provider resolution with config-change detection.

The CLI, gateway, and SoraDesk bridge build one ``ChatHandler`` and keep it
running for hours.  Users change ``provider.reasoning_effort`` (or the model)
through ``/reasoning``, ``sora config set``, or a direct edit while that
process is running.  The resolver watches the config and secrets files plus
any explicit command-line overrides and rebuilds the provider only when
something that affects it changes.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model_catalog import (
    canonical_kind,
    default_model,
    default_reasoning_effort_for,
    model_env,
    reasoning_efforts_for,
)
from .runtime_setup import (
    build_provider,
    clean_reasoning_effort,
    effective_reasoning_effort,
    provider_kind,
)
from .settings import (
    REASONING_EFFORTS,
    Settings,
    SettingsError,
    config_path,
    legacy_settings,
    load_secrets,
    load_settings,
    save_settings,
    secrets_path,
)

log = logging.getLogger(__name__)

_UNSET = object()


class ProviderControlError(ValueError):
    """The requested provider change is invalid for the active model."""


@dataclass(frozen=True)
class ProviderState:
    """A snapshot of the effective provider configuration."""

    kind: str
    model: str
    #: Configured (or environment) effort override; ``None`` = model default.
    reasoning_effort: str | None
    supported_efforts: tuple[str, ...]
    default_effort: str

    @property
    def effective_effort(self) -> str:
        return self.reasoning_effort or self.default_effort or "model default"


def _file_stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


class ProviderResolver:
    """Build the active provider and rebuild it when settings change."""

    def __init__(
        self,
        settings: Settings,
        secrets: Mapping[str, str] | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
        fallback: Callable[[], Settings] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._settings = settings
        self._secrets = dict(secrets or {})
        self._fallback = fallback
        self._overrides = {
            str(key): value
            for key, value in (overrides or {}).items()
            if value is not None
        }
        self._config_stamp = _file_stamp(config_path())
        self._secrets_stamp = _file_stamp(secrets_path())
        self._signature: tuple[Any, ...] | None = None
        self._provider: Any = None

    # -- public API ------------------------------------------------------------

    def provider(self) -> Any:
        """Return the active provider, rebuilding it if config changed."""
        with self._lock:
            self._refresh_locked()
            _state, signature = self._resolve_locked()
            if self._provider is None or signature != self._signature:
                self._provider = self._build_locked()
                self._signature = signature
            return self._provider

    def state(self) -> ProviderState:
        with self._lock:
            self._refresh_locked()
            return self._resolve_locked()[0]

    def set_reasoning_effort(self, value: str | None) -> ProviderState:
        """Persist a reasoning effort override (``None`` clears it)."""
        return self.set_options(reasoning_effort=value)

    def set_options(
        self,
        *,
        model: Any = _UNSET,
        reasoning_effort: Any = _UNSET,
    ) -> ProviderState:
        """Persist model and/or reasoning effort changes and rebuild."""
        if model is _UNSET and reasoning_effort is _UNSET:
            raise ProviderControlError("nothing to update")
        with self._lock:
            self._refresh_locked()
            state = self._resolve_locked()[0]
            settings = self._settings
            kind = state.kind
            catalog_kind = canonical_kind(kind)
            same_as_config = kind == (settings.provider.kind or "").lower()
            if model is _UNSET:
                target_model = (
                    settings.provider.model if same_as_config else state.model
                )
            elif model is None:
                target_model = default_model(catalog_kind)
                if not target_model:
                    raise ProviderControlError(
                        f"provider {kind!r} has no default model to reset to"
                    )
            elif isinstance(model, str) and model.strip():
                target_model = model.strip()
            else:
                raise ProviderControlError(
                    "model must be a non-empty string or null"
                )
            if reasoning_effort is _UNSET:
                target_effort = (
                    settings.provider.reasoning_effort if same_as_config else None
                )
            else:
                target_effort = clean_reasoning_effort(reasoning_effort)
                if (
                    target_effort is not None
                    and target_effort not in REASONING_EFFORTS
                ):
                    raise ProviderControlError(
                        "reasoning effort must be one of "
                        f"{', '.join(REASONING_EFFORTS)}"
                    )
            if (
                self._overrides.get("model") is not None
                and target_model != state.model
            ):
                raise ProviderControlError(
                    "a command-line model override is active for this session"
                )
            env_model = os.getenv(model_env(catalog_kind), "").strip()
            if env_model and env_model != target_model:
                raise ProviderControlError(
                    f"{model_env(catalog_kind)} is set in the environment and "
                    "takes precedence over the saved model"
                )
            if (
                self._overrides.get("reasoning_effort") is not None
                and reasoning_effort is not _UNSET
            ):
                raise ProviderControlError(
                    "a command-line reasoning override is active for this session"
                )
            env_effort = clean_reasoning_effort(
                os.getenv("SORA_REASONING_EFFORT", "")
            )
            if (
                reasoning_effort is not _UNSET
                and env_effort
                and env_effort != target_effort
            ):
                raise ProviderControlError(
                    "SORA_REASONING_EFFORT is set in the environment and takes "
                    "precedence over the saved setting"
                )
            effective_effort = env_effort or target_effort
            if effective_effort is not None:
                supported = reasoning_efforts_for(catalog_kind, target_model)
                if not supported:
                    raise ProviderControlError(
                        f"{target_model} does not accept a reasoning effort "
                        "setting"
                    )
                if effective_effort not in supported:
                    raise ProviderControlError(
                        f"{target_model} does not support reasoning effort "
                        f"{effective_effort!r} (choose "
                        f"{', '.join(supported)} or default)"
                    )
            previous_settings = self._settings
            try:
                persisted = load_settings() or previous_settings
            except SettingsError:
                persisted = previous_settings
            previous_persisted = (
                persisted.provider.model,
                persisted.provider.reasoning_effort,
            )
            persisted.provider.model = target_model
            if reasoning_effort is not _UNSET:
                persisted.provider.reasoning_effort = target_effort
            save_settings(persisted)
            self._settings = persisted
            self._config_stamp = _file_stamp(config_path())
            try:
                self._provider = self._build_locked()
            except Exception:
                (
                    persisted.provider.model,
                    persisted.provider.reasoning_effort,
                ) = previous_persisted
                save_settings(persisted)
                self._settings = previous_settings
                self._config_stamp = _file_stamp(config_path())
                raise
            new_state, signature = self._resolve_locked()
            self._signature = signature
            return new_state

    # -- internals -------------------------------------------------------------

    def _refresh_locked(self) -> None:
        config_stamp = _file_stamp(config_path())
        if config_stamp != self._config_stamp:
            self._config_stamp = config_stamp
            try:
                loaded = load_settings()
            except SettingsError as exc:
                log.warning("provider config reload skipped: %s", exc)
            else:
                if loaded is not None:
                    self._settings = loaded
                else:
                    self._settings = (
                        self._fallback()
                        if self._fallback is not None
                        else legacy_settings()
                    )
        secrets_stamp = _file_stamp(secrets_path())
        if secrets_stamp != self._secrets_stamp:
            self._secrets_stamp = secrets_stamp
            try:
                self._secrets = load_secrets()
            except SettingsError as exc:
                log.warning("provider secrets reload skipped: %s", exc)

    def _resolve_locked(self) -> tuple[ProviderState, tuple[Any, ...]]:
        settings = self._settings
        kind = str(self._overrides.get("kind") or provider_kind(settings)).lower()
        catalog_kind = canonical_kind(kind)
        same_as_config = kind == (settings.provider.kind or "").lower()
        model = (
            str(self._overrides.get("model") or "")
            or os.getenv(model_env(catalog_kind), "").strip()
            or (settings.provider.model if same_as_config else "")
            or default_model(catalog_kind)
        )
        effort = effective_reasoning_effort(
            settings,
            reasoning_effort=self._overrides.get("reasoning_effort"),
            kind=kind,
        )
        state = ProviderState(
            kind=kind,
            model=model,
            reasoning_effort=effort,
            supported_efforts=reasoning_efforts_for(catalog_kind, model),
            default_effort=default_reasoning_effort_for(catalog_kind, model),
        )
        signature = (
            kind,
            model,
            self._overrides.get("base_url"),
            self._overrides.get("temperature"),
            self._overrides.get("timeout"),
            effort,
            self._config_stamp,
            self._secrets_stamp,
        )
        return state, signature

    def _build_locked(self) -> Any:
        return build_provider(
            self._settings,
            self._secrets,
            kind=self._overrides.get("kind"),
            model=self._overrides.get("model"),
            base_url=self._overrides.get("base_url"),
            api_key=self._overrides.get("api_key"),
            temperature=self._overrides.get("temperature"),
            timeout=self._overrides.get("timeout"),
            reasoning_effort=self._overrides.get("reasoning_effort"),
        )
