"""Tests for Codex OAuth login, token storage, and refresh."""

from __future__ import annotations

import base64
import hashlib
import json
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from sora_agent.codex_auth import (
    OAUTH_AUTHORIZE_URL,
    OAUTH_CLIENT_ID,
    OAUTH_DEVICE_REDIRECT_URI,
    OAUTH_DEVICE_TOKEN_URL,
    OAUTH_DEVICE_USERCODE_URL,
    OAUTH_DEVICE_VERIFY_URL,
    OAUTH_SCOPES,
    OAUTH_TOKEN_URL,
    CodexAuthError,
    CodexTokens,
    CodexTokenStore,
    OAuthHTTPError,
    build_authorize_url,
    clear_tokens,
    exchange_code,
    generate_pkce,
    load_tokens,
    prefer_device_login,
    request_device_code,
    run_device_login,
    run_login,
    save_tokens,
)

NOW = 1_800_000_000.0


def _jwt(claims: dict) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
    body = (
        base64.urlsafe_b64encode(json.dumps(claims).encode())
        .rstrip(b"=")
        .decode()
    )
    return f"{header}.{body}.sig"


def _tokens(
    *,
    access_exp: float = NOW + 1000,
    refresh: str = "refresh-1",
    account_id: str = "acct-1",
    email: str = "user@example.com",
    plan: str = "plus",
) -> CodexTokens:
    id_token = _jwt(
        {
            "email": email,
            "https://api.openai.com/auth": {
                "chatgpt_account_id": account_id,
                "chatgpt_plan_type": plan,
            },
        }
    )
    access_token = _jwt(
        {
            "exp": int(access_exp),
            "https://api.openai.com/auth": {
                "chatgpt_account_id": account_id,
                "chatgpt_plan_type": plan,
            },
        }
    )
    return CodexTokens(
        access_token=access_token,
        refresh_token=refresh,
        id_token=id_token,
        account_id=account_id,
        expires_at=access_exp,
        email=email,
        plan_type=plan,
    )


class _Opener:
    def __init__(self, responses=None, error: Exception | None = None) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[tuple[str, dict, float]] = []

    def __call__(self, url, fields, *, timeout=30.0):
        self.calls.append((url, dict(fields), timeout))
        if self.error is not None:
            raise self.error
        if not self.responses:
            raise AssertionError("unexpected token request")
        return self.responses.pop(0)


def test_save_and_load_tokens_roundtrip_and_permissions(tmp_path: Path) -> None:
    target = tmp_path / "oauth" / "codex.json"
    tokens = _tokens()
    tokens.last_refresh = "2026-12-28T00:00:00Z"

    save_tokens(tokens, target)
    loaded = load_tokens(target)

    assert loaded is not None
    assert loaded.access_token == tokens.access_token
    assert loaded.refresh_token == "refresh-1"
    assert loaded.account_id == "acct-1"
    assert loaded.email == "user@example.com"
    assert loaded.plan_type == "plus"
    assert loaded.last_refresh == "2026-12-28T00:00:00Z"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700


def test_corrupt_token_file_asks_for_login(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    target.write_text("{not json", encoding="utf-8")

    with pytest.raises(CodexAuthError, match="sora login codex"):
        load_tokens(target)


def test_ensure_access_token_returns_valid_token_without_refresh(
    tmp_path: Path,
) -> None:
    target = tmp_path / "codex.json"
    tokens = _tokens(access_exp=NOW + 1000)
    save_tokens(tokens, target)
    opener = _Opener(error=AssertionError("refresh should not run"))
    store = CodexTokenStore(target, clock=lambda: NOW, opener=opener)

    result = store.ensure_access_token()

    assert result.access_token == tokens.access_token
    assert opener.calls == []


def test_ensure_access_token_refreshes_and_saves_rotated_tokens(
    tmp_path: Path,
) -> None:
    target = tmp_path / "codex.json"
    save_tokens(_tokens(access_exp=NOW - 10, refresh="old-refresh"), target)
    new_access = _tokens(access_exp=NOW + 5000, refresh="new-refresh")
    opener = _Opener(
        responses=[
            {
                "access_token": new_access.access_token,
                "refresh_token": "new-refresh",
                "id_token": new_access.id_token,
                "expires_in": 5000,
            }
        ]
    )
    store = CodexTokenStore(target, clock=lambda: NOW, opener=opener)

    result = store.ensure_access_token()

    assert result.access_token == new_access.access_token
    assert result.refresh_token == "new-refresh"
    assert result.account_id == "acct-1"
    assert opener.calls[0][0] == OAUTH_TOKEN_URL
    assert opener.calls[0][1] == {
        "grant_type": "refresh_token",
        "client_id": OAUTH_CLIENT_ID,
        "refresh_token": "old-refresh",
    }
    reloaded = load_tokens(target)
    assert reloaded is not None
    assert reloaded.refresh_token == "new-refresh"
    assert reloaded.access_token == new_access.access_token


def test_force_refresh_refreshes_a_valid_token(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    save_tokens(_tokens(access_exp=NOW + 1000), target)
    new_access = _tokens(access_exp=NOW + 5000, refresh="refresh-2")
    opener = _Opener(
        responses=[
            {
                "access_token": new_access.access_token,
                "refresh_token": "refresh-2",
                "id_token": new_access.id_token,
            }
        ]
    )
    store = CodexTokenStore(target, clock=lambda: NOW, opener=opener)

    result = store.ensure_access_token(force_refresh=True)

    assert result.access_token == new_access.access_token
    assert len(opener.calls) == 1


def test_invalid_grant_clears_tokens(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    save_tokens(_tokens(access_exp=NOW - 10), target)
    opener = _Opener(error=OAuthHTTPError(400, "invalid_grant", "expired"))
    store = CodexTokenStore(target, clock=lambda: NOW, opener=opener)

    with pytest.raises(CodexAuthError, match="sora login codex"):
        store.ensure_access_token()

    assert not target.exists()


def test_missing_sign_in_asks_for_login(tmp_path: Path) -> None:
    store = CodexTokenStore(tmp_path / "missing.json")

    with pytest.raises(CodexAuthError, match="not configured"):
        store.ensure_access_token()


def test_expired_token_without_refresh_asks_for_login(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    save_tokens(_tokens(access_exp=NOW - 10, refresh=""), target)
    store = CodexTokenStore(target, clock=lambda: NOW)

    with pytest.raises(CodexAuthError, match="no refresh token"):
        store.ensure_access_token()


def test_clear_tokens_removes_file_and_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    save_tokens(_tokens(), target)

    clear_tokens(target)
    clear_tokens(target)

    assert not target.exists()


def test_authorize_url_contains_codex_oauth_parameters() -> None:
    verifier, challenge = generate_pkce()
    assert 43 <= len(verifier) <= 128
    digest = hashlib.sha256(verifier.encode()).digest()
    assert challenge == (
        base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    )

    url = build_authorize_url(
        code_challenge=challenge,
        state="state-1",
        redirect_uri="http://localhost:1455/auth/callback",
    )

    parsed = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qs(parsed.query)
    assert url.startswith(OAUTH_AUTHORIZE_URL + "?")
    assert query["response_type"] == ["code"]
    assert query["client_id"] == [OAUTH_CLIENT_ID]
    assert query["redirect_uri"] == ["http://localhost:1455/auth/callback"]
    assert query["scope"] == [OAUTH_SCOPES]
    assert query["scope"][0] == (
        "openid profile email offline_access "
        "api.connectors.read api.connectors.invoke"
    )
    assert query["code_challenge"] == [challenge]
    assert query["code_challenge_method"] == ["S256"]
    assert query["state"] == ["state-1"]
    assert query["id_token_add_organizations"] == ["true"]
    assert query["codex_cli_simplified_flow"] == ["true"]
    assert query["originator"] == ["codex_cli_rs"]


def test_exchange_code_posts_pkce_fields() -> None:
    tokens = _tokens()
    opener = _Opener(
        responses=[
            {
                "access_token": tokens.access_token,
                "refresh_token": "refresh-1",
                "id_token": tokens.id_token,
                "expires_in": 1000,
            }
        ]
    )

    result = exchange_code(
        "auth-code",
        code_verifier="verifier-1",
        redirect_uri="http://localhost:1455/auth/callback",
        opener=opener,
        clock=lambda: NOW,
    )

    assert result.account_id == "acct-1"
    assert result.expires_at == pytest.approx(NOW + 1000)
    url, fields, _ = opener.calls[0]
    assert url == OAUTH_TOKEN_URL
    assert fields == {
        "grant_type": "authorization_code",
        "client_id": OAUTH_CLIENT_ID,
        "code": "auth-code",
        "redirect_uri": "http://localhost:1455/auth/callback",
        "code_verifier": "verifier-1",
    }


def _callback_browser(urls: list[str], *, code: str = "test-code", error: str = "") -> None:
    for _ in range(300):
        if urls:
            break
        time.sleep(0.01)
    assert urls, "authorize URL was never printed"
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
    redirect = query["redirect_uri"][0]
    state = query["state"][0]
    params = {"state": state}
    if error:
        params["error"] = error
        params["error_description"] = "denied by user"
    else:
        params["code"] = code
    target = redirect.replace("localhost", "127.0.0.1") + "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(target, timeout=5) as response:
            assert response.status in {200, 400}
            response.read()
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
        exc.read()


def test_run_login_completes_pkce_callback_flow(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    tokens = _tokens()
    opener = _Opener(
        responses=[
            {
                "access_token": tokens.access_token,
                "refresh_token": tokens.refresh_token,
                "id_token": tokens.id_token,
                "expires_in": 1000,
            }
        ]
    )
    store = CodexTokenStore(target, clock=lambda: NOW, opener=opener)
    urls: list[str] = []
    browser = threading.Thread(
        target=_callback_browser, args=(urls,), daemon=True
    )
    browser.start()

    def notify(message: str) -> None:
        if message.startswith("http"):
            urls.append(message)

    result = run_login(
        store=store,
        port=0,
        wait_timeout=5,
        open_browser=False,
        notify=notify,
        opener=opener,
        clock=lambda: NOW,
    )

    assert result.account_id == "acct-1"
    assert load_tokens(target) is not None
    browser.join(timeout=2)
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
    verifier = opener.calls[0][1]["code_verifier"]
    computed = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    assert computed == query["code_challenge"][0]


def test_run_login_surfaces_callback_error(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    store = CodexTokenStore(target, opener=_Opener())
    urls: list[str] = []

    def collect(message: str) -> None:
        if message.startswith("http"):
            urls.append(message)

    watcher = threading.Thread(
        target=_callback_browser, args=(urls,), kwargs={"error": "access_denied"}, daemon=True
    )
    watcher.start()

    with pytest.raises(CodexAuthError, match="access_denied"):
        run_login(
            store=store,
            port=0,
            wait_timeout=5,
            open_browser=False,
            notify=collect,
            opener=store.opener,
            clock=lambda: NOW,
        )

    assert not target.exists()


def test_state_mismatch_fails_login(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    store = CodexTokenStore(target, opener=_Opener())
    urls: list[str] = []

    def notify(message: str) -> None:
        if message.startswith("http"):
            urls.append(message)

    def bad_callback() -> None:
        for _ in range(300):
            if urls:
                break
            time.sleep(0.01)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
        target_url = (
            query["redirect_uri"][0].replace("localhost", "127.0.0.1")
            + "?code=abc&state=wrong-state"
        )
        try:
            with urllib.request.urlopen(target_url, timeout=5) as response:
                raise AssertionError(f"unexpected HTTP {response.status}")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            exc.read()

    watcher = threading.Thread(target=bad_callback, daemon=True)
    watcher.start()

    with pytest.raises(CodexAuthError, match="state mismatch"):
        run_login(
            store=store,
            port=0,
            wait_timeout=5,
            open_browser=False,
            notify=notify,
            opener=store.opener,
            clock=lambda: NOW,
        )

    assert not target.exists()


def test_run_login_manual_paste_completes_without_listening(tmp_path: Path) -> None:
    import socket

    target = tmp_path / "codex.json"
    tokens = _tokens()
    opener = _Opener(
        responses=[
            {
                "access_token": tokens.access_token,
                "refresh_token": tokens.refresh_token,
                "id_token": tokens.id_token,
                "expires_in": 1000,
            }
        ]
    )
    store = CodexTokenStore(target, clock=lambda: NOW, opener=opener)
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]
    urls: list[str] = []

    def notify(message: str) -> None:
        if message.startswith("http"):
            urls.append(message)

    def fake_input(_prompt: str) -> str:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
        redirect = query["redirect_uri"][0]
        state = query["state"][0]
        return (
            redirect
            + "?"
            + urllib.parse.urlencode({"code": "pasted-code", "state": state})
        )

    try:
        result = run_login(
            store=store,
            port=busy_port,
            manual=True,
            input_fn=fake_input,
            notify=notify,
            opener=opener,
            clock=lambda: NOW,
        )
    finally:
        blocker.close()

    assert result.account_id == "acct-1"
    assert load_tokens(target) is not None
    fields = opener.calls[0][1]
    assert fields["code"] == "pasted-code"
    assert fields["redirect_uri"] == f"http://localhost:{busy_port}/auth/callback"


def test_run_login_manual_paste_rejects_wrong_state(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    store = CodexTokenStore(target, opener=_Opener())

    with pytest.raises(CodexAuthError, match="state mismatch"):
        run_login(
            store=store,
            port=1455,
            manual=True,
            input_fn=lambda _prompt: (
                "http://localhost:1455/auth/callback?code=abc&state=wrong"
            ),
            notify=lambda _message: None,
            opener=store.opener,
            clock=lambda: NOW,
        )

    assert not target.exists()


def test_run_login_manual_paste_surfaces_oauth_error(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    store = CodexTokenStore(target, opener=_Opener())

    with pytest.raises(CodexAuthError, match="access_denied"):
        run_login(
            store=store,
            port=1455,
            manual=True,
            input_fn=lambda _prompt: (
                "http://localhost:1455/auth/callback"
                "?error=access_denied&error_description=denied+by+user"
            ),
            notify=lambda _message: None,
            opener=store.opener,
            clock=lambda: NOW,
        )

    assert not target.exists()


def test_run_login_manual_paste_requires_callback_url(tmp_path: Path) -> None:
    target = tmp_path / "codex.json"
    store = CodexTokenStore(target, opener=_Opener())

    with pytest.raises(CodexAuthError, match="not a sign-in callback URL"):
        run_login(
            store=store,
            port=1455,
            manual=True,
            input_fn=lambda _prompt: "just-a-code",
            notify=lambda _message: None,
            opener=store.opener,
            clock=lambda: NOW,
        )

    assert not target.exists()


def _device_store(tmp_path: Path) -> tuple[CodexTokenStore, _Opener]:
    tokens = _tokens()
    opener = _Opener(
        responses=[
            {
                "access_token": tokens.access_token,
                "refresh_token": tokens.refresh_token,
                "id_token": tokens.id_token,
                "expires_in": 1000,
            }
        ]
    )
    store = CodexTokenStore(tmp_path / "codex.json", clock=lambda: NOW, opener=opener)
    return store, opener


def test_request_device_code_parses_usercode_response() -> None:
    calls: list[tuple[str, dict, float]] = []

    def fake_json_opener(url, payload, *, timeout=30.0):
        calls.append((url, dict(payload), timeout))
        return {
            "device_auth_id": "deviceauth-1",
            "user_code": "ABCD-EFGHI",
            "interval": "5",
        }

    code = request_device_code(json_opener=fake_json_opener)

    assert code.device_auth_id == "deviceauth-1"
    assert code.user_code == "ABCD-EFGHI"
    assert code.interval == 5.0
    assert code.verification_url == OAUTH_DEVICE_VERIFY_URL
    assert calls == [
        (OAUTH_DEVICE_USERCODE_URL, {"client_id": OAUTH_CLIENT_ID}, 30.0)
    ]


def test_run_device_login_polls_and_exchanges(tmp_path: Path) -> None:
    store, token_opener = _device_store(tmp_path)
    json_calls: list[str] = []
    pending: list[Exception | dict] = [
        OAuthHTTPError(403, "pending", "waiting"),
        {
            "authorization_code": "device-code",
            "code_challenge": "challenge",
            "code_verifier": "device-verifier",
        },
    ]

    def fake_json_opener(url, payload, *, timeout=30.0):
        json_calls.append(url)
        if url == OAUTH_DEVICE_USERCODE_URL:
            return {
                "device_auth_id": "deviceauth-1",
                "user_code": "ABCD-EFGHI",
                "interval": "5",
            }
        item = pending.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    now = [0.0]
    slept: list[float] = []
    messages: list[str] = []

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    tokens = run_device_login(
        store=store,
        json_opener=fake_json_opener,
        opener=token_opener,
        notify=messages.append,
        monotonic=lambda: now[0],
        sleep=fake_sleep,
        clock=lambda: NOW,
        poll_interval=2.0,
    )

    assert tokens.account_id == "acct-1"
    assert load_tokens(store.target()) is not None
    assert any(OAUTH_DEVICE_VERIFY_URL in message for message in messages)
    assert any("ABCD-EFGHI" in message for message in messages)
    assert slept == [2.0]
    assert json_calls == [
        OAUTH_DEVICE_USERCODE_URL,
        OAUTH_DEVICE_TOKEN_URL,
        OAUTH_DEVICE_TOKEN_URL,
    ]
    assert token_opener.calls[0][1] == {
        "grant_type": "authorization_code",
        "client_id": OAUTH_CLIENT_ID,
        "code": "device-code",
        "redirect_uri": OAUTH_DEVICE_REDIRECT_URI,
        "code_verifier": "device-verifier",
    }


def test_run_device_login_times_out(tmp_path: Path) -> None:
    store, _ = _device_store(tmp_path)

    def fake_json_opener(url, payload, *, timeout=30.0):
        if url == OAUTH_DEVICE_USERCODE_URL:
            return {
                "device_auth_id": "deviceauth-1",
                "user_code": "ABCD-EFGHI",
                "interval": "5",
            }
        raise OAuthHTTPError(403, "pending", "waiting")

    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(CodexAuthError, match="timed out"):
        run_device_login(
            store=store,
            json_opener=fake_json_opener,
            notify=lambda _message: None,
            monotonic=lambda: now[0],
            sleep=fake_sleep,
            clock=lambda: NOW,
            timeout=5.0,
        )


def test_prefer_device_login_on_ssh_and_headless_linux(monkeypatch) -> None:
    for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 5555 5.6.7.8 22")
    assert prefer_device_login() is True

    monkeypatch.delenv("SSH_CONNECTION")
    monkeypatch.setattr("sora_agent.codex_auth.sys.platform", "linux")
    assert prefer_device_login() is True

    monkeypatch.setenv("DISPLAY", ":0")
    assert prefer_device_login() is False
