from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from sora_agent.protocol.v2 import (
    ALL_SCOPES,
    CAP_CHAT_HISTORY,
    CLOSE_PROTOCOL_ERROR,
    DEFAULT_PAIRING_SCOPES,
    ERROR_BAD_REQUEST,
    ERROR_UNAUTHORIZED,
    PROTOCOL_VERSION,
    SCOPE_ADMIN,
    SCOPE_CHAT,
    SCOPE_CHAT_READ,
    SCOPE_OBSERVE,
    SCOPE_UPDATE,
    DeviceToken,
    EventFrame,
    ProtocolError,
    ProtocolServer,
    RequestFrame,
    ResponseFrame,
    TokenStore,
    allows,
    encode_frame,
    error_response,
    event_frame,
    negotiate,
    parse_event,
    parse_frame,
    parse_request,
    parse_response,
    request_frame,
    success_response,
)
from sora_agent.protocol.v2.auth import PAIRING_TTL_MS
from sora_agent.protocol.v2.transports.stdio import serve_stdio
from sora_agent.protocol.v2.transports.unix import serve_unix
from sora_agent.protocol.v2.transports.websocket import serve_websocket

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "protocol" / "schema" / "v2" / "fixtures"


def _hello(token: str | None = None, request_id: str = "h-1", caps: list[str] | None = None) -> str:
    return encode_frame(
        request_frame(
            request_id,
            "core.hello",
            {
                "client": {
                    "name": "Test",
                    "product": "test",
                    "version": "1.0",
                    "platform": "linux",
                },
                "protocol": {"min": 2, "max": 2},
                "capabilities": caps or ["core.hello", "core.ping"],
                "auth": {"token": token},
            },
        )
    )


def _server(**kwargs: object) -> ProtocolServer:
    kwargs.setdefault("trust_loopback", True)
    kwargs.setdefault("token_store", TokenStore(now=lambda: 1_000))
    return ProtocolServer(**kwargs)  # type: ignore[arg-type]


def _response(frames: list[dict[str, Any]]) -> ResponseFrame:
    for frame in frames:
        if "ok" in frame:
            parsed = parse_response(encode_frame(frame))
            assert isinstance(parsed, ResponseFrame)
            return parsed
    raise AssertionError("no response frame")


# -- envelope -----------------------------------------------------------------


def test_v2_wire_bytes() -> None:
    assert encode_frame(request_frame("r-1", "core.ping", {"ts": 1})) == (
        '{"v":2,"id":"r-1","type":"core.ping","params":{"ts":1}}'
    )
    assert encode_frame(success_response("r-1", {"ts": 1, "server_time": 2})) == (
        '{"v":2,"id":"r-1","ok":true,"result":{"ts":1,"server_time":2}}'
    )
    assert encode_frame(error_response("r-1", ERROR_BAD_REQUEST, "bad")) == (
        '{"v":2,"id":"r-1","ok":false,"error":{"code":"core.bad_request","message":"bad","retryable":false}}'
    )
    assert encode_frame(event_frame("core.updated", {"phase": "done"}, 3)) == (
        '{"v":2,"type":"core.updated","event":{"phase":"done"},"seq":3}'
    )


def test_parse_request() -> None:
    frame = parse_request(
        '{"v":2,"id":"r-1","type":"core.ping","params":{"ts":1}}'
    )
    assert isinstance(frame, RequestFrame)
    assert frame.id == "r-1"
    assert frame.type == "core.ping"
    assert frame.params == {"ts": 1}
    assert frame.version == PROTOCOL_VERSION


@pytest.mark.parametrize(
    "text, code",
    [
        ('{"v":1,"id":"r","type":"core.ping"}', "core.protocol_mismatch"),
        ('{"v":2,"id":"r","type":"ping"}', "core.bad_request"),
        ('{"v":2,"id":"r","type":"core.ping","params":[]}', "core.bad_request"),
        ('{"v":2,"type":"core.ping"}', "core.bad_request"),
        ("not json", "core.bad_request"),
    ],
)
def test_parse_request_errors(text: str, code: str) -> None:
    with pytest.raises(ProtocolError) as excinfo:
        parse_request(text)
    assert excinfo.value.code == code


def test_parse_response_and_event() -> None:
    response = parse_response(
        '{"v":2,"id":"r-1","ok":false,"error":{"code":"core.bad_request","message":"bad"}}'
    )
    assert isinstance(response, ResponseFrame)
    assert response.ok is False
    assert response.error == {"code": "core.bad_request", "message": "bad"}

    event = parse_event(
        '{"v":2,"type":"core.updated","event":{"phase":"done"},"seq":2}'
    )
    assert isinstance(event, EventFrame)
    assert event.seq == 2


def test_capabilities_negotiate() -> None:
    assert negotiate(
        ["core.hello", "chat.send", "chat.send"],
        ["core.hello", "core.ping"],
    ) == ("core.hello",)


def test_token_scopes() -> None:
    token = TokenStore(now=lambda: 1_000).issue(
        "device", {SCOPE_CHAT, SCOPE_OBSERVE}
    )
    assert allows(token, {SCOPE_CHAT})
    assert allows(token, {SCOPE_OBSERVE})
    assert not allows(token, {SCOPE_UPDATE})
    admin = TokenStore(now=lambda: 1_000).issue("device", {SCOPE_ADMIN})
    assert allows(admin, {SCOPE_UPDATE})


def test_chat_history_capability() -> None:
    assert CAP_CHAT_HISTORY == "chat.history"
    assert SCOPE_CHAT_READ in DEFAULT_PAIRING_SCOPES


def test_legacy_sessions_read_scope_is_aliased_to_chat_read() -> None:
    store = TokenStore(now=lambda: 1_000)
    issued = store.issue("device", {"sessions:read"})
    assert issued.scopes == frozenset({SCOPE_CHAT_READ})
    store.register(
        DeviceToken(
            token="legacy-token",
            device="device",
            scopes=frozenset({"sessions:read"}),
        )
    )
    record = store.authenticate("legacy-token")
    assert record is not None
    assert record.scopes == frozenset({SCOPE_CHAT_READ})
    assert allows(record, {SCOPE_CHAT_READ})
    assert allows(record, {"sessions:read"})


def test_pairing_store() -> None:
    store = TokenStore(now=lambda: 1_000)
    challenge = store.request_pairing("laptop", {SCOPE_CHAT})
    assert store.authenticate(challenge.token) is None
    record = store.approve(challenge.code)
    assert record.token == challenge.token
    assert store.authenticate(record.token) is not None
    assert store.revoke(record.token)
    assert store.authenticate(record.token) is None
    assert not store.deny("missing")


def test_pairing_store_prunes_and_bounds_pending() -> None:
    clock = [1_000]
    store = TokenStore(now=lambda: clock[0], max_pending=2)
    first = store.request_pairing("one", {SCOPE_CHAT})
    second = store.request_pairing("two", {SCOPE_CHAT})
    assert store.pending_count() == 2

    third = store.request_pairing("three", {SCOPE_CHAT})
    assert store.pending(first.code) is None
    assert store.pending(second.code) is not None
    assert store.pending(third.code) is not None
    assert store.pending_count() == 2

    clock[0] += PAIRING_TTL_MS + 1
    assert store.prune_expired() == 2
    assert store.pending_count() == 0


# -- server lifecycle ---------------------------------------------------------


def test_hello_loopback() -> None:
    server = _server()
    session = server.new_session(loopback=True)
    frames = asyncio.run(server.process(session, _hello()))
    response = _response(frames)
    assert response.ok
    result = response.result or {}
    assert result["protocol"] == 2
    assert result["server"]["name"] == "SoraAgent"
    assert result["auth"]["paired"] is True
    assert "chat" in result["auth"]["scopes"]
    assert result["capabilities"] == ["core.hello", "core.ping"]


def test_ping_allowed_before_hello() -> None:
    server = _server()
    session = server.new_session()
    frames = asyncio.run(
        server.process(
            session,
            encode_frame(request_frame("p-1", "core.ping", {"ts": 123})),
        )
    )
    result = _response(frames).result or {}
    assert result["ts"] == 123
    assert isinstance(result["server_time"], int)


def test_protocol_mismatch_closes() -> None:
    server = _server()
    session = server.new_session()
    frames = asyncio.run(
        server.process(
            session,
            encode_frame({"v": 1, "id": "r-1", "type": "core.ping"}),
        )
    )
    response = _response(frames)
    assert response.error is not None
    assert response.error["code"] == "core.protocol_mismatch"
    assert session.close_code == CLOSE_PROTOCOL_ERROR


def test_pairing_flow() -> None:
    server = _server(trust_loopback=False)
    server.register("chat.send", lambda _session, _params: {"accepted": True})
    session = server.new_session(loopback=False)

    response = _response(asyncio.run(server.process(session, _hello())))
    auth = (response.result or {})["auth"]
    assert auth["paired"] is False
    assert auth["reason"] == "missing"
    code = auth["pairing"]["code"]

    not_paired = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(request_frame("c-1", "chat.send", {"text": "hi"})),
            )
        )
    )
    assert not_paired.error is not None
    assert not_paired.error["code"] == "core.not_paired"

    record = server.approve_pairing(code)
    queued = session.drain()
    assert queued and queued[0]["type"] == "core.pairing.approved"
    assert queued[0]["event"]["device_token"] == record.token

    paired = _response(
        asyncio.run(server.process(session, _hello(token=record.token, request_id="h-2")))
    )
    assert (paired.result or {})["auth"]["paired"] is True

    accepted = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(request_frame("c-2", "chat.send", {"text": "hi"})),
            )
        )
    )
    assert accepted.ok
    assert accepted.result == {"accepted": True}


def test_repeated_hello_reuses_pending_pairing() -> None:
    store = TokenStore(now=lambda: 1_000)
    server = _server(trust_loopback=False, token_store=store)
    session = server.new_session(loopback=False)

    first = _response(asyncio.run(server.process(session, _hello())))
    code = (first.result or {})["auth"]["pairing"]["code"]
    second = _response(
        asyncio.run(server.process(session, _hello(request_id="h-2")))
    )
    assert (second.result or {})["auth"]["pairing"]["code"] == code
    assert store.pending_count() == 1


def test_pairing_challenge_expires_and_is_replaced() -> None:
    clock = [1_000]
    store = TokenStore(now=lambda: clock[0])
    server = _server(
        trust_loopback=False,
        token_store=store,
        now=lambda: clock[0],
    )
    session = server.new_session(loopback=False)

    first = _response(asyncio.run(server.process(session, _hello())))
    first_code = (first.result or {})["auth"]["pairing"]["code"]
    clock[0] += PAIRING_TTL_MS + 1
    second = _response(
        asyncio.run(server.process(session, _hello(request_id="h-2")))
    )
    second_code = (second.result or {})["auth"]["pairing"]["code"]
    assert second_code != first_code
    assert store.pending(first_code) is None
    assert store.pending(second_code) is not None


def test_close_session_releases_pending_pairing() -> None:
    store = TokenStore(now=lambda: 1_000)
    server = _server(trust_loopback=False, token_store=store)
    session = server.new_session(loopback=False)
    response = _response(asyncio.run(server.process(session, _hello())))
    code = (response.result or {})["auth"]["pairing"]["code"]
    assert store.pending(code) is not None

    server.close_session(session)
    assert session.pending_code is None
    assert store.pending(code) is None


def test_scope_enforcement() -> None:
    store = TokenStore(now=lambda: 1_000)
    record = store.issue("observer", {SCOPE_OBSERVE})
    server = _server(trust_loopback=False, token_store=store)
    server.register("chat.send", lambda _session, _params: {"accepted": True})
    session = server.new_session(loopback=False)

    _response(asyncio.run(server.process(session, _hello(token=record.token))))
    denied = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(request_frame("c-1", "chat.send", {"text": "hi"})),
            )
        )
    )
    assert denied.error is not None
    assert denied.error["code"] == ERROR_UNAUTHORIZED
    assert denied.error["details"] == {"required": ["chat"]}


def test_default_scopes_cover_specialists_calendar_and_media() -> None:
    store = TokenStore(now=lambda: 1_000)
    observer = store.issue("observer", {SCOPE_OBSERVE})
    member = store.issue("member", {SCOPE_CHAT, SCOPE_CHAT_READ})
    server = _server(trust_loopback=False, token_store=store)
    requests = (
        "specialists.list",
        "specialists.delete",
        "calendar.list",
        "media.upload",
        "media.fetch",
    )
    for name in requests:
        server.register(name, lambda _session, _params: {"ok": True})

    observer_session = server.new_session(loopback=False)
    _response(asyncio.run(server.process(observer_session, _hello(token=observer.token))))
    member_session = server.new_session(loopback=False)
    _response(
        asyncio.run(
            server.process(
                member_session, _hello(token=member.token, request_id="h-2")
            )
        )
    )

    for name in requests:
        denied = _response(
            asyncio.run(
                server.process(
                    observer_session, encode_frame(request_frame("d-1", name, {}))
                )
            )
        )
        assert denied.error is not None, name
        assert denied.error["code"] == ERROR_UNAUTHORIZED, name
        allowed = _response(
            asyncio.run(
                server.process(
                    member_session, encode_frame(request_frame("a-1", name, {}))
                )
            )
        )
        assert allowed.ok, name


def test_unknown_request_is_unsupported() -> None:
    server = _server()
    session = server.new_session(loopback=True)
    _response(asyncio.run(server.process(session, _hello())))
    response = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(request_frame("x-1", "core.nope", {})),
            )
        )
    )
    assert response.error is not None
    assert response.error["code"] == "core.unsupported"


def test_cancel() -> None:
    server = _server()
    session = server.new_session(loopback=True)
    _response(asyncio.run(server.process(session, _hello())))

    calls: list[str] = []
    server.register_canceller("r-42", lambda: calls.append("cancelled") or True)
    result = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(
                    request_frame("c-1", "core.cancel", {"request_id": "r-42"})
                ),
            )
        )
    ).result
    assert result == {"cancelled": True}
    assert calls == ["cancelled"]

    second = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(
                    request_frame("c-2", "core.cancel", {"request_id": "r-42"})
                ),
            )
        )
    ).result
    assert second == {"cancelled": False}


def test_resume_replays_events() -> None:
    server = _server()
    session = server.new_session(loopback=True)
    _response(asyncio.run(server.process(session, _hello())))

    session.send_event("core.updated", {"phase": "one"})
    session.send_event("core.updated", {"phase": "two"})
    session.drain()

    frames = asyncio.run(
        server.process(
            session,
            encode_frame(
                request_frame(
                    "r-1",
                    "core.resume",
                    {"session_id": session.id, "last_seq": 0},
                )
            ),
        )
    )
    events = [frame for frame in frames if frame.get("type") == "core.updated"]
    assert [event["seq"] for event in events] == [1, 2]
    response = _response(frames)
    assert response.result == {"replayed": 2, "last_seq": 2, "truncated": False}


def test_update_handler() -> None:
    server = _server(update_handler=lambda: {"started": True, "restart": True})
    session = server.new_session(loopback=True)
    hello = _response(
        asyncio.run(
            server.process(session, _hello(caps=["core.hello", "core.update"]))
        )
    )
    assert "core.update" in (hello.result or {})["capabilities"]

    response = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(request_frame("u-1", "core.update", {})),
            )
        )
    )
    assert response.result == {"started": True, "restart": True}


def test_update_without_handler_is_unsupported() -> None:
    server = _server()
    session = server.new_session(loopback=True)
    _response(asyncio.run(server.process(session, _hello())))
    response = _response(
        asyncio.run(
            server.process(
                session,
                encode_frame(request_frame("u-1", "core.update", {})),
            )
        )
    )
    assert response.error is not None
    assert response.error["code"] == "core.unsupported"


def test_revoke_token_closes_session() -> None:
    store = TokenStore(now=lambda: 1_000)
    record = store.issue("device", ALL_SCOPES)
    server = _server(trust_loopback=False, token_store=store)
    session = server.new_session(loopback=False)
    _response(asyncio.run(server.process(session, _hello(token=record.token))))

    assert server.revoke_token(record.token)
    queued = session.drain()
    assert queued[0]["type"] == "core.error"
    assert session.close_code == 4401
    assert not session.authenticated


# -- transports ---------------------------------------------------------------


def test_stdio_transport() -> None:
    request = _hello() + "\n" + encode_frame(
        request_frame("p-1", "core.ping", {"ts": 5})
    ) + "\n"
    output = io.StringIO()

    async def run() -> None:
        server = _server()
        await serve_stdio(server, stdin=io.StringIO(request), stdout=output)

    asyncio.run(run())
    frames = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(frames) == 2
    assert frames[0]["ok"] is True
    assert frames[1]["result"]["ts"] == 5


def test_unix_transport() -> None:
    with tempfile.TemporaryDirectory(prefix="sora-v2-", dir="/tmp") as tmp:
        socket_path = os.path.join(tmp, "s.sock")

        async def run() -> list[dict[str, Any]]:
            server = _server()
            task = asyncio.create_task(serve_unix(server, socket_path, loopback=True))
            try:
                for _ in range(200):
                    if os.path.exists(socket_path):
                        break
                    await asyncio.sleep(0.01)
                reader, writer = await asyncio.open_unix_connection(socket_path)
                writer.write((_hello() + "\n").encode("utf-8"))
                writer.write(
                    (
                        encode_frame(request_frame("p-1", "core.ping", {"ts": 9}))
                        + "\n"
                    ).encode("utf-8")
                )
                await writer.drain()
                first = await reader.readline()
                second = await reader.readline()
                writer.close()
                await writer.wait_closed()
                return [json.loads(first), json.loads(second)]
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        frames = asyncio.run(run())
    assert frames[0]["ok"] is True
    assert frames[1]["result"]["ts"] == 9


def test_websocket_transport() -> None:
    websockets = pytest.importorskip("websockets")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async def run() -> list[dict[str, Any]]:
        server = _server()
        task = asyncio.create_task(serve_websocket(server, "127.0.0.1", port))
        try:
            for _ in range(200):
                try:
                    client = await websockets.connect(f"ws://127.0.0.1:{port}")
                    break
                except OSError:
                    await asyncio.sleep(0.01)
            else:
                raise AssertionError("websocket server did not start")
            await client.send(_hello())
            first = json.loads(await client.recv())
            await client.send(
                encode_frame(request_frame("p-1", "core.ping", {"ts": 11}))
            )
            second = json.loads(await client.recv())
            await client.close()
            return [first, second]
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    frames = asyncio.run(run())
    assert frames[0]["ok"] is True
    assert frames[1]["result"]["ts"] == 11


def test_websocket_import_is_lazy() -> None:
    code = (
        "import sora_agent.protocol.v2.transports.websocket, sys; "
        "print('websockets' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_core_does_not_import_websockets() -> None:
    code = (
        "import sora_agent.protocol.v2.server, sys; "
        "print('websockets' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


# -- fixtures and codegen -----------------------------------------------------


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda p: p.name)
def test_fixture_parses(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    frame = parse_frame(text)
    assert frame.version == PROTOCOL_VERSION
    assert encode_frame(json.loads(text))
    if path.name.endswith(".request.json"):
        assert isinstance(frame, RequestFrame)
    elif path.name.endswith(".response.json"):
        assert isinstance(frame, ResponseFrame)
    else:
        assert isinstance(frame, EventFrame)


def test_generated_types_are_current() -> None:
    script = ROOT / "protocol" / "codegen" / "generate.py"
    result = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cross_language_conformance() -> None:
    script = ROOT / "protocol" / "conformance" / "verify.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
