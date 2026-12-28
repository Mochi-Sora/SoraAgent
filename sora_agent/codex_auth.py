"""ChatGPT/Codex OAuth sign-in for SoraAgent.

SoraAgent owns its sign-in: ``sora login codex`` runs a PKCE browser flow
against ``auth.openai.com`` (or a device-code flow on headless/SSH hosts) and
stores tokens in ``~/.sora_agent/oauth/codex.json`` (mode 0600, atomic writes).
The Codex OAuth provider uses the stored access token with the ChatGPT Codex
Responses backend and refreshes it through the same OAuth token endpoint when
needed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import parse_qs, urlencode, urlsplit

from .net import urlopen
from .providers import ProviderConfigError
from .settings import DEFAULT_ROOT

OAUTH_ISSUER = "https://auth.openai.com"
OAUTH_AUTHORIZE_URL = f"{OAUTH_ISSUER}/oauth/authorize"
OAUTH_TOKEN_URL = f"{OAUTH_ISSUER}/oauth/token"
OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
OAUTH_SCOPES = (
    "openid profile email offline_access api.connectors.read api.connectors.invoke"
)
OAUTH_ORIGINATOR = "codex_cli_rs"
OAUTH_CALLBACK_PATH = "/auth/callback"
DEFAULT_CALLBACK_PORT = 1455
OAUTH_DEVICE_VERIFY_URL = f"{OAUTH_ISSUER}/codex/device"
OAUTH_DEVICE_USERCODE_URL = f"{OAUTH_ISSUER}/api/accounts/deviceauth/usercode"
OAUTH_DEVICE_TOKEN_URL = f"{OAUTH_ISSUER}/api/accounts/deviceauth/token"
OAUTH_DEVICE_REDIRECT_URI = f"{OAUTH_ISSUER}/deviceauth/callback"
DEVICE_LOGIN_TIMEOUT_SECONDS = 900.0
TOKEN_REFRESH_SKEW_SECONDS = 300.0
AUTH_FILE_ENV = "SORA_CODEX_AUTH_FILE"
CALLBACK_PORT_ENV = "SORA_CODEX_CALLBACK_PORT"


class CodexAuthError(ProviderConfigError):
    """Codex OAuth sign-in is missing, expired, or failed."""


class OAuthHTTPError(CodexAuthError):
    """The OAuth token endpoint returned an HTTP or OAuth error."""

    def __init__(self, status: int, code: str = "", message: str = "") -> None:
        self.status = status
        self.code = code or ""
        detail = f" ({self.code})" if self.code else ""
        super().__init__(message or f"OAuth request failed with HTTP {status}{detail}")


@dataclass
class DeviceCode:
    """One-time code for the device-code sign-in flow."""

    device_auth_id: str
    user_code: str
    interval: float = 5.0
    verification_url: str = OAUTH_DEVICE_VERIFY_URL


@dataclass
class CodexTokens:
    access_token: str
    refresh_token: str = ""
    id_token: str = ""
    account_id: str = ""
    expires_at: float = 0.0
    last_refresh: str = ""
    email: str = ""
    plan_type: str = ""

    def is_expired(
        self, now: float | None = None, skew: float = TOKEN_REFRESH_SKEW_SECONDS
    ) -> bool:
        if not self.access_token or self.expires_at <= 0:
            return True
        current = time.time() if now is None else now
        return self.expires_at <= current + skew


class CodexTokenSource(Protocol):
    def ensure_access_token(
        self, *, force_refresh: bool = False
    ) -> CodexTokens: ...


def codex_auth_path() -> Path:
    override = os.getenv(AUTH_FILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_ROOT / "oauth" / "codex.json"


def _lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            if handle.read(1) == b"":
                handle.write(b"\0")
                handle.flush()
            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# JWT helpers and token conversion
# ---------------------------------------------------------------------------


def _b64url_decode(segment: str) -> bytes:
    padded = segment + "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def jwt_claims(token: str) -> dict[str, Any]:
    """Decode JWT claims without verifying the signature (never trusted)."""
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return {}
        payload = json.loads(_b64url_decode(parts[1]))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _auth_claim(claims: Mapping[str, Any], key: str) -> str:
    nested = claims.get("https://api.openai.com/auth")
    if isinstance(nested, dict):
        value = nested.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    value = claims.get(key)
    return value.strip() if isinstance(value, str) else ""


def _account_id_from_tokens(id_token: str, access_token: str) -> str:
    for token in (id_token, access_token):
        claims = jwt_claims(token)
        account = _auth_claim(claims, "chatgpt_account_id") or _auth_claim(
            claims, "account_id"
        )
        if account:
            return account
    return ""


def _email_from_tokens(id_token: str, access_token: str) -> str:
    for token in (id_token, access_token):
        claims = jwt_claims(token)
        email = claims.get("email")
        if isinstance(email, str) and email.strip():
            return email.strip()
        profile = claims.get("https://api.openai.com/profile")
        if isinstance(profile, dict):
            value = profile.get("email")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _plan_type_from_tokens(id_token: str, access_token: str) -> str:
    for token in (id_token, access_token):
        plan = _auth_claim(jwt_claims(token), "chatgpt_plan_type")
        if plan:
            return plan
    return ""


def _jwt_expiry(token: str) -> float:
    exp = jwt_claims(token).get("exp")
    return float(exp) if isinstance(exp, (int, float)) else 0.0


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).isoformat().replace("+00:00", "Z")


def _tokens_from_payload(
    payload: Mapping[str, Any],
    *,
    previous: CodexTokens | None = None,
    now: float | None = None,
) -> CodexTokens:
    current = time.time() if now is None else now
    access = str(payload.get("access_token") or "").strip()
    if not access and previous is not None:
        access = previous.access_token
    if not access:
        raise CodexAuthError("Codex sign-in response did not include an access token.")
    refresh = str(payload.get("refresh_token") or "").strip()
    if not refresh and previous is not None:
        refresh = previous.refresh_token
    id_token = str(payload.get("id_token") or "").strip()
    if not id_token and previous is not None:
        id_token = previous.id_token

    expires_at = _jwt_expiry(access)
    if expires_at <= 0:
        raw_expires = payload.get("expires_in")
        if isinstance(raw_expires, (int, float)) and raw_expires > 0:
            expires_at = current + float(raw_expires)
    if expires_at <= 0:
        expires_at = current + 3600.0

    account_id = (
        _account_id_from_tokens(id_token, access)
        or (previous.account_id if previous is not None else "")
        or str(payload.get("account_id") or "").strip()
    )
    email = _email_from_tokens(id_token, access) or (
        previous.email if previous is not None else ""
    )
    plan_type = _plan_type_from_tokens(id_token, access) or (
        previous.plan_type if previous is not None else ""
    )
    return CodexTokens(
        access_token=access,
        refresh_token=refresh,
        id_token=id_token,
        account_id=account_id,
        expires_at=expires_at,
        last_refresh=_iso(current),
        email=email,
        plan_type=plan_type,
    )


def load_tokens(path: str | Path | None = None) -> CodexTokens | None:
    target = Path(path) if path is not None else codex_auth_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CodexAuthError(
            f"cannot read Codex credentials at {target}: {exc}"
        ) from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise CodexAuthError(
            f"stored Codex sign-in at {target} is unreadable; run `sora login codex`"
        ) from exc
    if not isinstance(data, dict):
        raise CodexAuthError(
            f"stored Codex sign-in at {target} is unreadable; run `sora login codex`"
        )
    tokens_obj = data.get("tokens")
    if not isinstance(tokens_obj, dict):
        tokens_obj = data
    access = str(tokens_obj.get("access_token") or "").strip()
    refresh = str(tokens_obj.get("refresh_token") or "").strip()
    id_token = str(tokens_obj.get("id_token") or "").strip()
    if not access and not refresh:
        return None
    account_id = (
        str(tokens_obj.get("account_id") or "").strip()
        or str(data.get("account_id") or "").strip()
        or _account_id_from_tokens(id_token, access)
    )
    email = str(tokens_obj.get("email") or "").strip() or _email_from_tokens(
        id_token, access
    )
    plan_type = str(tokens_obj.get("plan_type") or "").strip() or (
        _plan_type_from_tokens(id_token, access)
    )
    raw_expires = tokens_obj.get("expires_at")
    expires_at = (
        float(raw_expires) if isinstance(raw_expires, (int, float)) else 0.0
    )
    if expires_at <= 0:
        expires_at = _jwt_expiry(access)
    last_refresh = str(
        tokens_obj.get("last_refresh") or data.get("last_refresh") or ""
    ).strip()
    return CodexTokens(
        access_token=access,
        refresh_token=refresh,
        id_token=id_token,
        account_id=account_id,
        expires_at=expires_at,
        last_refresh=last_refresh,
        email=email,
        plan_type=plan_type,
    )


def _tokens_record(tokens: CodexTokens) -> dict[str, Any]:
    return {
        "version": 1,
        "issuer": OAUTH_ISSUER,
        "client_id": OAUTH_CLIENT_ID,
        "account_id": tokens.account_id,
        "tokens": {
            "access_token": tokens.access_token,
            "refresh_token": tokens.refresh_token,
            "id_token": tokens.id_token,
            "account_id": tokens.account_id,
            "expires_at": tokens.expires_at,
            "last_refresh": tokens.last_refresh,
            "email": tokens.email,
            "plan_type": tokens.plan_type,
        },
    }


def save_tokens(tokens: CodexTokens, path: str | Path | None = None) -> Path:
    target = Path(path) if path is not None else codex_auth_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    payload = json.dumps(_tokens_record(tokens), indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(
        prefix=".codex-", suffix=".tmp", dir=str(target.parent)
    )
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, target)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return target


def _unlink_tokens(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise CodexAuthError(f"cannot remove Codex credentials at {path}: {exc}") from exc


def clear_tokens(path: str | Path | None = None) -> None:
    target = Path(path) if path is not None else codex_auth_path()
    with _file_lock(_lock_path(target)):
        _unlink_tokens(target)


# ---------------------------------------------------------------------------
# HTTP and token refresh
# ---------------------------------------------------------------------------


def _parse_oauth_error(raw: str, status: int) -> OAuthHTTPError:
    code = ""
    message = ""
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            code = str(error.get("code") or error.get("type") or "")
            message = str(error.get("message") or "")
        elif error:
            code = str(error)
        message = str(
            parsed.get("error_description")
            or parsed.get("message")
            or message
            or raw[:200]
        )
    else:
        message = raw[:200]
    return OAuthHTTPError(status, code, message)


def _send_json_request(
    request: urllib.request.Request, timeout: float
) -> dict[str, Any]:
    try:
        with urlopen(request, timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - best-effort error detail
            raw = ""
        raise _parse_oauth_error(raw, exc.code) from exc
    except (OSError, TimeoutError) as exc:
        raise CodexAuthError(f"Codex sign-in request failed: {exc}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise CodexAuthError("Codex sign-in returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise CodexAuthError("Codex sign-in returned an unexpected response")
    error = payload.get("error")
    if error:
        code = str(error.get("code") or "") if isinstance(error, dict) else str(error)
        message = (
            str(error.get("message") or "")
            if isinstance(error, dict)
            else str(payload.get("error_description") or "")
        )
        raise OAuthHTTPError(400, code, message)
    return payload


def _post_form(
    url: str, fields: Mapping[str, Any], *, timeout: float = 30.0
) -> dict[str, Any]:
    body = urlencode(fields).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": "sora-agent",
        },
        method="POST",
    )
    return _send_json_request(request, timeout)


def _post_json(
    url: str, payload: Mapping[str, Any], *, timeout: float = 30.0
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "sora-agent",
            "originator": OAUTH_ORIGINATOR,
        },
        method="POST",
    )
    return _send_json_request(request, timeout)


class CodexTokenStore:
    """Read, refresh, and persist Codex OAuth tokens."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        timeout: float = 30.0,
        opener: Callable[..., dict[str, Any]] | None = None,
        skew: float = TOKEN_REFRESH_SKEW_SECONDS,
        client_id: str = OAUTH_CLIENT_ID,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.clock = clock
        self.timeout = timeout
        self.opener = opener or _post_form
        self.skew = skew
        self.client_id = client_id
        self._lock = threading.Lock()

    def target(self) -> Path:
        return self.path if self.path is not None else codex_auth_path()

    def load(self) -> CodexTokens | None:
        return load_tokens(self.target())

    def save(self, tokens: CodexTokens) -> None:
        save_tokens(tokens, self.target())

    def clear(self) -> None:
        clear_tokens(self.target())

    def ensure_access_token(self, *, force_refresh: bool = False) -> CodexTokens:
        with self._lock:
            target = self.target()
            with _file_lock(_lock_path(target)):
                tokens = self.load()
                if tokens is None or (
                    not tokens.access_token and not tokens.refresh_token
                ):
                    raise CodexAuthError(
                        "Codex sign-in is not configured. Run: sora login codex"
                    )
                now = self.clock()
                if (
                    not force_refresh
                    and tokens.access_token
                    and not tokens.is_expired(now, self.skew)
                ):
                    return tokens
                if not tokens.refresh_token:
                    raise CodexAuthError(
                        "Codex sign-in expired and has no refresh token. "
                        "Run: sora login codex"
                    )
                refreshed = self._refresh(tokens, now)
                self.save(refreshed)
                return refreshed

    def _refresh(self, tokens: CodexTokens, now: float) -> CodexTokens:
        fields = {
            "grant_type": "refresh_token",
            "client_id": self.client_id,
            "refresh_token": tokens.refresh_token,
        }
        try:
            payload = self.opener(OAUTH_TOKEN_URL, fields, timeout=self.timeout)
        except OAuthHTTPError as exc:
            if exc.status == 401 or (
                exc.status == 400
                and exc.code
                in {"", "invalid_grant", "invalid_token", "refresh_token_reused"}
            ):
                _unlink_tokens(self.target())
                raise CodexAuthError(
                    "Codex sign-in expired or was revoked. Run: sora login codex"
                ) from exc
            raise
        except CodexAuthError:
            raise
        try:
            return _tokens_from_payload(payload, previous=tokens, now=now)
        except CodexAuthError as exc:
            raise CodexAuthError(f"Codex token refresh failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Browser PKCE login
# ---------------------------------------------------------------------------


def generate_pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorize_url(
    *,
    code_challenge: str,
    state: str,
    redirect_uri: str,
    client_id: str = OAUTH_CLIENT_ID,
    scopes: str = OAUTH_SCOPES,
) -> str:
    params = [
        ("response_type", "code"),
        ("client_id", client_id),
        ("redirect_uri", redirect_uri),
        ("scope", scopes),
        ("code_challenge", code_challenge),
        ("code_challenge_method", "S256"),
        ("state", state),
        ("id_token_add_organizations", "true"),
        ("codex_cli_simplified_flow", "true"),
        ("originator", OAUTH_ORIGINATOR),
    ]
    return f"{OAUTH_AUTHORIZE_URL}?{urlencode(params)}"


def exchange_code(
    code: str,
    *,
    code_verifier: str,
    redirect_uri: str,
    opener: Callable[..., dict[str, Any]] | None = None,
    timeout: float = 30.0,
    clock: Callable[[], float] = time.time,
    client_id: str = OAUTH_CLIENT_ID,
) -> CodexTokens:
    fields = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    }
    payload = (opener or _post_form)(OAUTH_TOKEN_URL, fields, timeout=timeout)
    tokens = _tokens_from_payload(payload, now=clock())
    if not tokens.account_id:
        raise CodexAuthError(
            "Codex sign-in response did not include a ChatGPT account id."
        )
    return tokens


def request_device_code(
    *,
    json_opener: Callable[..., dict[str, Any]] | None = None,
    timeout: float = 30.0,
) -> DeviceCode:
    """Request a one-time device code from the Codex auth service."""
    opener = json_opener or _post_json
    try:
        payload = opener(
            OAUTH_DEVICE_USERCODE_URL,
            {"client_id": OAUTH_CLIENT_ID},
            timeout=timeout,
        )
    except OAuthHTTPError as exc:
        if exc.status == 404:
            raise CodexAuthError(
                "Codex device-code sign-in is not enabled for this server. "
                "Use `sora login codex --paste` instead."
            ) from exc
        raise
    device_auth_id = str(payload.get("device_auth_id") or "").strip()
    user_code = str(
        payload.get("user_code") or payload.get("usercode") or ""
    ).strip()
    if not device_auth_id or not user_code:
        raise CodexAuthError("Codex device sign-in returned an invalid response.")
    raw_interval = payload.get("interval", 5)
    try:
        interval = max(1.0, float(raw_interval))
    except (TypeError, ValueError):
        interval = 5.0
    return DeviceCode(
        device_auth_id=device_auth_id,
        user_code=user_code,
        interval=interval,
    )


def poll_device_code(
    device: DeviceCode,
    *,
    timeout: float = DEVICE_LOGIN_TIMEOUT_SECONDS,
    poll_interval: float | None = None,
    json_opener: Callable[..., dict[str, Any]] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    request_timeout: float = 30.0,
) -> dict[str, str]:
    """Poll until the user approves the device code; return code and verifier."""
    opener = json_opener or _post_json
    delay = (
        max(0.0, float(poll_interval))
        if poll_interval is not None
        else device.interval
    )
    started = monotonic()
    while True:
        try:
            payload = opener(
                OAUTH_DEVICE_TOKEN_URL,
                {
                    "device_auth_id": device.device_auth_id,
                    "user_code": device.user_code,
                },
                timeout=request_timeout,
            )
        except OAuthHTTPError as exc:
            if exc.status not in {403, 404}:
                raise
            remaining = timeout - (monotonic() - started)
            if remaining <= 0:
                raise CodexAuthError(
                    "Codex device sign-in timed out. Run `sora login codex` again."
                ) from exc
            sleep(min(delay, remaining))
            continue
        authorization_code = str(payload.get("authorization_code") or "").strip()
        code_verifier = str(payload.get("code_verifier") or "").strip()
        if not authorization_code or not code_verifier:
            raise CodexAuthError(
                "Codex device sign-in returned an invalid response."
            )
        return {
            "authorization_code": authorization_code,
            "code_verifier": code_verifier,
        }


def run_device_login(
    *,
    store: CodexTokenStore | None = None,
    timeout: float = DEVICE_LOGIN_TIMEOUT_SECONDS,
    poll_interval: float | None = None,
    notify: Callable[[str], None] | None = None,
    opener: Callable[..., dict[str, Any]] | None = None,
    json_opener: Callable[..., dict[str, Any]] | None = None,
    exchange_timeout: float = 30.0,
    clock: Callable[[], float] = time.time,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> CodexTokens:
    """Run the device-code flow (for headless/SSH hosts) and save the tokens."""
    say = notify or (lambda message: print(message))
    token_store = store or CodexTokenStore(opener=opener, clock=clock)
    device = request_device_code(json_opener=json_opener)
    say("Open this URL in your browser and sign in with ChatGPT/Codex:")
    say(device.verification_url)
    say(f"Enter this one-time code (expires in 15 minutes): {device.user_code}")
    say("Waiting for sign-in approval...")
    try:
        result = poll_device_code(
            device,
            timeout=timeout,
            poll_interval=poll_interval,
            json_opener=json_opener,
            monotonic=monotonic,
            sleep=sleep,
        )
    except KeyboardInterrupt:
        raise CodexAuthError("Codex sign-in cancelled.") from None
    tokens = exchange_code(
        result["authorization_code"],
        code_verifier=result["code_verifier"],
        redirect_uri=OAUTH_DEVICE_REDIRECT_URI,
        opener=opener or token_store.opener,
        timeout=exchange_timeout,
        clock=clock,
    )
    token_store.save(tokens)
    return tokens


def prefer_device_login() -> bool:
    """Return True on SSH sessions and headless Linux hosts."""
    if any(
        os.getenv(name, "").strip()
        for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")
    ):
        return True
    return (
        sys.platform.startswith("linux")
        and not os.getenv("DISPLAY", "").strip()
        and not os.getenv("WAYLAND_DISPLAY", "").strip()
    )


def _callback_port(port: int | None) -> int:
    if port is not None:
        return int(port)
    raw = os.getenv(CALLBACK_PORT_ENV, "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError as exc:
            raise CodexAuthError(
                f"{CALLBACK_PORT_ENV} must be a port number"
            ) from exc
    return DEFAULT_CALLBACK_PORT


def _parse_pasted_callback(text: str, *, expected_state: str) -> str:
    """Extract the authorization code from a pasted callback URL."""
    value = str(text or "").strip()
    if not value:
        raise CodexAuthError("Codex sign-in cancelled: no callback URL was provided.")
    if value.startswith(("http://", "https://")):
        query = urlsplit(value).query
    elif "?" in value:
        query = value.split("?", 1)[1]
    else:
        query = value.lstrip("?")
    if not query or "=" not in query:
        raise CodexAuthError(
            "The pasted text is not a sign-in callback URL. Paste the full "
            "URL from your browser's address bar (it starts with "
            "http://localhost:1455/auth/callback?)."
        )
    params = parse_qs(query)
    error = (params.get("error") or [""])[0]
    if error:
        description = (params.get("error_description") or [""])[0]
        detail = f"{error}: {description}" if description else error
        raise CodexAuthError(f"Codex sign-in failed: {detail}")
    state = (params.get("state") or [""])[0]
    if state != expected_state:
        if not state:
            raise CodexAuthError(
                "The pasted callback URL is missing its state parameter. Paste "
                "the full URL from your browser's address bar."
            )
        raise CodexAuthError("Codex sign-in failed: state mismatch")
    code = (params.get("code") or [""])[0]
    if not code:
        raise CodexAuthError(
            "Codex sign-in did not return an authorization code."
        )
    return code


class _CallbackHTTPServer(HTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        expected_state: str,
        result: dict[str, str],
        event: threading.Event,
    ) -> None:
        super().__init__(address, _CallbackHandler)
        self.expected_state = expected_state
        self.result = result
        self.event = event


class _CallbackHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _respond(self, status: int, title: str, message: str) -> None:
        body = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{title}</title></head><body "
            "style='font-family:sans-serif;text-align:center;padding:3rem'>"
            f"<h1>{title}</h1><p>{message}</p></body></html>"
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        server = cast(_CallbackHTTPServer, self.server)
        parsed = urlsplit(self.path)
        if parsed.path != OAUTH_CALLBACK_PATH:
            self._respond(404, "Not found", "This is the SoraAgent sign-in callback.")
            return
        params = parse_qs(parsed.query)
        state = (params.get("state") or [""])[0]
        if state != server.expected_state:
            server.result["error"] = "state mismatch"
            server.event.set()
            self._respond(400, "Sign-in failed", "The sign-in state did not match.")
            return
        if params.get("error"):
            error = (params.get("error") or ["error"])[0]
            description = (params.get("error_description") or [""])[0]
            server.result["error"] = (
                f"{error}: {description}" if description else error
            )
            server.event.set()
            self._respond(400, "Sign-in failed", "You can close this window.")
            return
        code = (params.get("code") or [""])[0]
        if not code:
            server.result["error"] = "missing authorization code"
            server.event.set()
            self._respond(400, "Sign-in failed", "No authorization code was returned.")
            return
        server.result["code"] = code
        server.event.set()
        self._respond(200, "Signed in", "You can close this window and return to the terminal.")


def run_login(
    *,
    store: CodexTokenStore | None = None,
    port: int | None = None,
    wait_timeout: float = 300.0,
    open_browser: bool = True,
    manual: bool = False,
    input_fn: Callable[[str], str] | None = None,
    notify: Callable[[str], None] | None = None,
    opener: Callable[..., dict[str, Any]] | None = None,
    exchange_timeout: float = 30.0,
    clock: Callable[[], float] = time.time,
) -> CodexTokens:
    """Run the PKCE flow and save the resulting tokens.

    By default a temporary server on ``localhost:1455`` receives the OAuth
    callback.  ``manual=True`` skips that listener and reads the callback URL
    from the terminal instead, which works on remote/headless hosts where the
    browser's ``localhost`` is not this machine.
    """
    say = notify or (lambda message: print(message))
    token_store = store or CodexTokenStore(opener=opener, clock=clock)
    listen_port = _callback_port(port)
    verifier, challenge = generate_pkce()
    state = secrets.token_urlsafe(24)
    redirect_uri = f"http://localhost:{listen_port}{OAUTH_CALLBACK_PATH}"
    url = build_authorize_url(
        code_challenge=challenge, state=state, redirect_uri=redirect_uri
    )
    if manual:
        say("Open this URL in your browser to sign in with ChatGPT/Codex:")
        say(url)
        say(
            "After you approve, the browser will try to open the localhost "
            "callback address and may show a connection error. Copy the full "
            "URL from the address bar and paste it here."
        )
        reader = input_fn or input
        try:
            pasted = reader("Callback URL: ")
        except EOFError:
            raise CodexAuthError(
                "Codex sign-in cancelled: no callback URL was provided."
            ) from None
        except KeyboardInterrupt:
            raise CodexAuthError("Codex sign-in cancelled.") from None
        code = _parse_pasted_callback(pasted, expected_state=state)
    else:
        result: dict[str, str] = {}
        event = threading.Event()
        try:
            # Bind IPv4 loopback; the redirect host stays "localhost" to match
            # the registered Codex OAuth callback.
            server = _CallbackHTTPServer(
                ("127.0.0.1", listen_port), state, result, event
            )
        except OSError as exc:
            raise CodexAuthError(
                f"cannot listen on localhost:{listen_port} for the Codex sign-in "
                f"callback ({exc}). Close any other sign-in window and try again, "
                "or rerun with `sora login codex --paste`."
            ) from exc
        actual_port = int(server.server_address[1])
        redirect_uri = f"http://localhost:{actual_port}{OAUTH_CALLBACK_PATH}"
        url = build_authorize_url(
            code_challenge=challenge, state=state, redirect_uri=redirect_uri
        )
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        thread.start()
        try:
            say("Open this URL in your browser to sign in with ChatGPT/Codex:")
            say(url)
            if open_browser:
                try:
                    opened = webbrowser.open(url)
                except Exception:  # noqa: BLE001 - headless environments
                    opened = False
                if not opened:
                    say(
                        "Browser launch failed; copy the URL above into a browser. "
                        "On a remote host, rerun with `sora login codex --paste` "
                        "or forward port 1455 over SSH."
                    )
            if not event.wait(wait_timeout):
                raise CodexAuthError(
                    "Codex sign-in timed out. Run `sora login codex` again."
                )
        except KeyboardInterrupt:
            raise CodexAuthError("Codex sign-in cancelled.") from None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        error = result.get("error")
        if error:
            raise CodexAuthError(f"Codex sign-in failed: {error}")
        code = result.get("code")
        if not code:
            raise CodexAuthError(
                "Codex sign-in did not return an authorization code."
            )
    tokens = exchange_code(
        code,
        code_verifier=verifier,
        redirect_uri=redirect_uri,
        opener=opener or token_store.opener,
        timeout=exchange_timeout,
        clock=clock,
    )
    token_store.save(tokens)
    return tokens
