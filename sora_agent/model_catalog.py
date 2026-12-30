"""A small, curated model catalog used by setup and status output.

The catalog is intentionally not a live API lookup: setup must work offline and
must be deterministic.  Unknown model ids are not an error; the wizard asks for
a context window and falls back to 128k.
"""

from __future__ import annotations

from dataclasses import dataclass

FALLBACK_CONTEXT_WINDOW = 128_000

#: Reasoning effort levels accepted by ``provider.reasoning_effort``.
_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_REASONING_BASIC = ("low", "medium", "high")


@dataclass(frozen=True)
class ModelInfo:
    id: str
    context_window: int
    label: str = ""
    vision: bool = False
    #: API surface the model uses: "chat" for OpenAI-compatible Chat
    #: Completions, "responses" for models that require the OpenAI Responses
    #: API (either exclusively or because function/parallel tool calling is
    #: only available there).
    api: str = "chat"
    #: Reasoning effort levels the model accepts; empty means none/unknown.
    reasoning_efforts: tuple[str, ...] = ()
    #: Model-side default effort when the user has not configured one.
    default_reasoning_effort: str = ""

    def __post_init__(self) -> None:
        if self.api not in {"chat", "responses"}:
            raise ValueError(f"unknown model API: {self.api}")

    @property
    def display(self) -> str:
        name = self.label or self.id
        return f"{name} ({format_tokens(self.context_window)})"


@dataclass(frozen=True)
class ProviderInfo:
    id: str
    label: str
    key_env: str
    model_env: str
    base_env: str
    default_model: str
    default_base_url: str | None
    models: tuple[ModelInfo, ...]
    needs_base_url: bool = False
    #: True for providers authenticated through `sora login <provider>`
    #: (for example Codex OAuth) rather than an API-key environment variable.
    oauth: bool = False

    def model(self, model_id: str) -> ModelInfo | None:
        folded = model_id.strip().lower()
        for item in self.models:
            if item.id.lower() == folded:
                return item
        return None

    def context_window(self, model_id: str) -> int | None:
        item = self.model(model_id)
        return item.context_window if item is not None else None


MOCK_PROVIDER = ProviderInfo(
    id="mock",
    label="Mock (offline)",
    key_env="",
    model_env="",
    base_env="",
    default_model="mock",
    default_base_url=None,
    models=(ModelInfo("mock", FALLBACK_CONTEXT_WINDOW, "Mock"),),
)

# Curated from provider documentation in December 2026 (verified 2026-12-28).
# Context windows are input limits where the provider publishes a separate
# input budget.  Entries are limited to current models; retired/legacy models
# are removed rather than kept as aliases, and users can still type an
# unlisted model id manually.
PROVIDERS: tuple[ProviderInfo, ...] = (
    ProviderInfo(
        id="openai",
        label="OpenAI",
        key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        base_env="OPENAI_BASE_URL",
        default_model="gpt-5.4-mini",
        default_base_url=None,
        models=(
            ModelInfo(
                "gpt-6.3-astra",
                922_000,
                "GPT-6.3 Astra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6.2-astra",
                922_000,
                "GPT-6.2 Astra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6.2-sol",
                922_000,
                "GPT-6.2 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6.1-sol",
                922_000,
                "GPT-6.1 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6.1-terra",
                922_000,
                "GPT-6.1 Terra",
                vision=True,
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6-astra",
                922_000,
                "GPT-6 Astra",
                vision=True,
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6-luna",
                922_000,
                "GPT-6 Luna",
                vision=True,
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-6-sol",
                922_000,
                "GPT-6 Sol",
                vision=True,
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.6-sol",
                922_000,
                "GPT-5.6 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.6-terra",
                922_000,
                "GPT-5.6 Terra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.6-luna",
                922_000,
                "GPT-5.6 Luna",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.5",
                922_000,
                "GPT-5.5",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5.4",
                922_000,
                "GPT-5.4",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5.4-pro",
                922_000,
                "GPT-5.4 Pro",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.4-mini",
                272_000,
                "GPT-5.4 mini",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5.4-nano",
                272_000,
                "GPT-5.4 nano",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5.3-codex",
                272_000,
                "GPT-5.3 Codex",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.2",
                272_000,
                "GPT-5.2",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5.2-codex",
                272_000,
                "GPT-5.2 Codex",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.1-codex",
                272_000,
                "GPT-5.1 Codex",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5.1-codex-mini",
                272_000,
                "GPT-5.1 Codex mini",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5.1-codex-max",
                272_000,
                "GPT-5.1 Codex max",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo(
                "gpt-5",
                272_000,
                "GPT-5",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5-mini",
                272_000,
                "GPT-5 mini",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5-nano",
                272_000,
                "GPT-5 nano",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "gpt-5-codex",
                272_000,
                "GPT-5 Codex",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
            ),
            ModelInfo("gpt-4.1", 1_047_576, "GPT-4.1", vision=True),
            ModelInfo("gpt-4.1-mini", 1_047_576, "GPT-4.1 mini", vision=True),
            ModelInfo("gpt-4.1-nano", 1_047_576, "GPT-4.1 nano", vision=True),
            ModelInfo("gpt-4o", 128_000, "GPT-4o", vision=True),
            ModelInfo(
                "gpt-4o-mini",
                128_000,
                "GPT-4o mini (legacy)",
                vision=True,
            ),
            ModelInfo(
                "o3",
                200_000,
                "o3",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
            ModelInfo(
                "o4-mini",
                200_000,
                "o4-mini",
                vision=True,
                reasoning_efforts=_REASONING_BASIC,
            ),
        ),
    ),
    ProviderInfo(
        id="deepseek",
        label="DeepSeek",
        key_env="DEEPSEEK_API_KEY",
        model_env="DEEPSEEK_MODEL",
        base_env="DEEPSEEK_BASE_URL",
        default_model="deepseek-flash",
        default_base_url="https://api.deepseek.com",
        models=(
            ModelInfo("deepseek-flash", 1_000_000, "DeepSeek Flash", vision=True),
            ModelInfo("deepseek-v4-pro", 1_000_000, "DeepSeek V4 Pro"),
        ),
    ),
    ProviderInfo(
        id="qwen",
        label="Qwen (DashScope)",
        key_env="DASHSCOPE_API_KEY",
        model_env="QWEN_MODEL",
        base_env="QWEN_BASE_URL",
        default_model="qwen3.7-plus",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        models=(
            ModelInfo("qwen4-max", 991_808, "Qwen4 Max", vision=True),
            ModelInfo("qwen4-35b-a3b", 991_808, "Qwen4 35B A3B", vision=True),
            ModelInfo("qwen3.8-flash", 991_808, "Qwen3.8 Flash", vision=True),
            ModelInfo("qwen3.7-plus", 991_808, "Qwen3.7 Plus", vision=True),
            ModelInfo(
                "qwen3.8-omni-flash",
                991_808,
                "Qwen3.8 Omni Flash",
                vision=True,
            ),
        ),
    ),
    ProviderInfo(
        id="codex",
        label="Codex (ChatGPT sign-in)",
        key_env="",
        model_env="SORA_CODEX_MODEL",
        base_env="SORA_CODEX_BASE_URL",
        default_model="gpt-6.3-astra",
        default_base_url="https://chatgpt.com/backend-api/codex",
        oauth=True,
        models=(
            ModelInfo(
                "gpt-6.3-astra",
                272_000,
                "GPT-6.3 Astra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="low",
            ),
            ModelInfo(
                "gpt-6.2-astra",
                272_000,
                "GPT-6.2 Astra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="low",
            ),
            ModelInfo(
                "gpt-6.2-sol",
                500_000,
                "GPT-6.2 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="medium",
            ),
            ModelInfo(
                "gpt-6.1-terra",
                500_000,
                "GPT-6.1 Terra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="low",
            ),
            ModelInfo(
                "gpt-6.1-sol",
                500_000,
                "GPT-6.1 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="low",
            ),
            ModelInfo(
                "gpt-6-astra",
                272_000,
                "GPT-6 Astra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="low",
            ),
            ModelInfo(
                "gpt-6-sol",
                272_000,
                "GPT-6 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="medium",
            ),
            ModelInfo(
                "gpt-6-luna",
                272_000,
                "GPT-6 Luna",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="medium",
            ),
            ModelInfo(
                "gpt-5.6-sol",
                272_000,
                "GPT-5.6 Sol",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="low",
            ),
            ModelInfo(
                "gpt-5.6-terra",
                272_000,
                "GPT-5.6 Terra",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="medium",
            ),
            ModelInfo(
                "gpt-5.6-luna",
                272_000,
                "GPT-5.6 Luna",
                vision=True,
                api="responses",
                reasoning_efforts=_REASONING_EFFORTS,
                default_reasoning_effort="medium",
            ),
        ),
    ),
    ProviderInfo(
        id="custom",
        label="Custom OpenAI-compatible",
        key_env="SORA_CUSTOM_API_KEY",
        model_env="SORA_CUSTOM_MODEL",
        base_env="SORA_BASE_URL",
        default_model="",
        default_base_url=None,
        models=(),
        needs_base_url=True,
    ),
)

_BY_ID = {provider.id: provider for provider in PROVIDERS}
_ALIASES = {
    "azure": "openai",
    "dashscope": "qwen",
    "ds": "deepseek",
    "codex-oauth": "codex",
    "openai-compatible": "custom",
}


def canonical_kind(kind: str) -> str:
    """Return the canonical provider id for *kind*, resolving aliases."""
    folded = str(kind or "").strip().lower()
    return _ALIASES.get(folded, folded)


def is_provider_kind(kind: str) -> bool:
    """Return whether *kind* names a supported provider (or alias/mock)."""
    folded = canonical_kind(kind)
    return folded in {"mock", "demo"} or folded in _BY_ID


def provider_info(kind: str) -> ProviderInfo | None:
    folded = canonical_kind(kind)
    if folded in {"mock", "demo"}:
        return MOCK_PROVIDER
    return _BY_ID.get(folded)


def providers() -> tuple[ProviderInfo, ...]:
    return PROVIDERS


def models_for(kind: str) -> tuple[ModelInfo, ...]:
    info = provider_info(kind)
    return info.models if info is not None else ()


def default_model(kind: str) -> str:
    info = provider_info(kind)
    return info.default_model if info is not None else ""


def default_base_url(kind: str) -> str | None:
    info = provider_info(kind)
    return info.default_base_url if info is not None else None


def key_env(kind: str) -> str:
    info = provider_info(kind)
    return info.key_env if info is not None else ""


def model_env(kind: str) -> str:
    info = provider_info(kind)
    return info.model_env if info is not None else "SORA_CUSTOM_MODEL"


def base_env(kind: str) -> str:
    info = provider_info(kind)
    return info.base_env if info is not None else "SORA_BASE_URL"


def context_window_for(kind: str, model: str) -> int | None:
    """Return the known context window, or ``None`` for an unknown model."""
    info = provider_info(kind)
    return info.context_window(model) if info is not None else None


def model_info(kind: str, model: str) -> ModelInfo | None:
    """Return the catalogue entry for *model*, or ``None`` when unlisted."""
    info = provider_info(kind)
    return info.model(model) if info is not None else None


def responses_api_required(kind: str, model: str) -> bool:
    """Return whether *model* must be called through the Responses API."""
    item = model_info(kind, model)
    return bool(item is not None and item.api == "responses")


def supports_vision(kind: str, model: str) -> bool | None:
    """Return image-input support, or ``None`` for an unlisted model."""
    item = model_info(kind, model)
    return None if item is None else item.vision


def reasoning_efforts_for(kind: str, model: str) -> tuple[str, ...]:
    """Return the reasoning effort levels *model* accepts, or ``()``."""
    item = model_info(kind, model)
    return item.reasoning_efforts if item is not None else ()


def default_reasoning_effort_for(kind: str, model: str) -> str:
    """Return the catalogue default effort for *model*, or ``""``."""
    item = model_info(kind, model)
    return item.default_reasoning_effort if item is not None else ""


def format_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        value = tokens / 1_000_000
        return f"{value:.4g}M"
    if tokens >= 1_000:
        value = tokens / 1_000
        return f"{value:.4g}k"
    return f"{tokens:,}"
