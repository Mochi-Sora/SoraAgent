"""Codex OAuth provider backed by the ChatGPT Codex Responses endpoint."""

from __future__ import annotations

import base64
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from .codex_auth import (
    CodexAuthError,
    CodexTokens,
    CodexTokenSource,
    CodexTokenStore,
)
from .model_catalog import default_base_url, default_model
from .providers import (
    Message,
    ModelTurn,
    _check_base_url,
)
from .providers_responses import (
    consume_response_stream,
    responses_payload,
)

if TYPE_CHECKING:
    from .tools import Tool

CODEX_API_BASE_URL = "https://chatgpt.com/backend-api/codex"
CODEX_ORIGINATOR = "codex_cli_rs"
CODEX_USER_AGENT = "codex_cli_rs/0.179.0"
BASE_URL_ENV = "SORA_CODEX_BASE_URL"
MODEL_ENV = "SORA_CODEX_MODEL"


class ResponsePayloadProvider(Protocol):
    def complete_payload(self, payload: dict[str, Any]) -> ModelTurn: ...


def _ignore_delta(_: str) -> None:
    return


def _is_unauthorized(exc: BaseException) -> bool:
    for attr in ("status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value == 401
    name = type(exc).__name__.casefold()
    return "authentication" in name or "unauthorized" in name


class CodexOAuthProvider:
    """ChatGPT/Codex sign-in provider speaking the Responses API.

    The ChatGPT Codex backend expects the Responses API with bearer auth plus
    the ``chatgpt-account-id`` header and always streams its response; the
    provider refreshes the OAuth token on expiry and retries once after a 401.
    """

    def __init__(
        self,
        model: str | None = None,
        token_store: CodexTokenSource | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        resolved_model = (
            (model or "").strip()
            or os.getenv(MODEL_ENV, "").strip()
            or default_model("codex")
            or "gpt-6.3-astra"
        )
        resolved_base = (
            (base_url or "").strip()
            or os.getenv(BASE_URL_ENV, "").strip()
            or default_base_url("codex")
            or CODEX_API_BASE_URL
        )
        _check_base_url(resolved_base)
        self.model = resolved_model
        self.base_url = resolved_base
        self.timeout = timeout
        self.token_store: CodexTokenSource = token_store or CodexTokenStore()

    def complete_turn(
        self, messages: list[Message], tools: list[Tool]
    ) -> ModelTurn:
        payload = responses_payload(
            self.model, messages, tools, stream=True
        )
        return self._run_payload(payload)

    def stream_turn(
        self,
        messages: list[Message],
        tools: list[Tool],
        on_delta: Callable[[str], None],
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> ModelTurn:
        payload = responses_payload(
            self.model, messages, tools, stream=True
        )
        return self._run_payload(
            payload, on_delta=on_delta, should_stop=should_stop
        )

    def complete(self, messages: list[Message], tools: list[Tool]) -> str:
        return self.complete_turn(messages, tools).text

    def complete_payload(self, payload: dict[str, Any]) -> ModelTurn:
        """Run a raw Responses payload (used by the vision describer)."""
        return self._run_payload(payload)

    def _run_payload(
        self,
        payload: dict[str, Any],
        *,
        on_delta: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> ModelTurn:
        request = {**payload, "store": False, "stream": True}
        stream = self._create_stream(request)
        return consume_response_stream(
            stream,
            on_delta or _ignore_delta,
            should_stop=should_stop,
        )

    def _create_stream(self, request: dict[str, Any]) -> Any:
        last_error: BaseException | None = None
        for attempt in (0, 1):
            tokens = self.token_store.ensure_access_token(
                force_refresh=attempt == 1
            )
            if not tokens.account_id:
                raise CodexAuthError(
                    "Codex sign-in has no ChatGPT account id. "
                    "Run: sora login codex"
                )
            client = self._client(tokens)
            try:
                return client.responses.create(**request)
            except Exception as exc:  # re-raised below
                if attempt == 0 and _is_unauthorized(exc):
                    last_error = exc
                    continue
                raise
        if last_error is not None:
            raise last_error
        raise CodexAuthError("Codex request could not be started.")

    def _client(self, tokens: CodexTokens) -> Any:
        try:
            import openai  # pyright: ignore[reportMissingImports]  # lazy optional dependency
        except ImportError as exc:
            raise ImportError(
                "CodexOAuthProvider requires the optional 'openai' package. "
                "Install it with: pip install 'sora-agent[openai]'"
            ) from exc
        return openai.OpenAI(
            api_key=tokens.access_token,
            base_url=self.base_url,
            timeout=self.timeout,
            default_headers={
                "chatgpt-account-id": tokens.account_id,
                "originator": CODEX_ORIGINATOR,
                "User-Agent": CODEX_USER_AGENT,
            },
        )


class CodexVisionDescriber:
    """Describe image attachments through the Codex Responses endpoint."""

    def __init__(
        self,
        model: str,
        provider: ResponsePayloadProvider | None = None,
        *,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.provider = provider or CodexOAuthProvider(
            model=model, timeout=timeout
        )

    def describe(self, attachment: Any) -> str:
        from .files import VISION_PROMPT, FileUnderstandingError

        data = getattr(attachment, "data", None)
        if data is None:
            raise FileUnderstandingError("image data is unavailable")
        mime = getattr(attachment, "mime_type", "") or "image/jpeg"
        encoded = base64.b64encode(data).decode("ascii")
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": VISION_PROMPT},
                        {
                            "type": "input_image",
                            "image_url": f"data:{mime};base64,{encoded}",
                        },
                    ],
                }
            ],
        }
        try:
            turn = self.provider.complete_payload(payload)
        except Exception as exc:  # fall back to OCR
            raise FileUnderstandingError(f"vision request failed: {exc}") from exc
        text = (turn.text or "").strip()
        if not text:
            raise FileUnderstandingError(
                "vision endpoint returned an empty description"
            )
        return text
