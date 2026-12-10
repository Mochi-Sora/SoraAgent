from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from sora_agent.protocol.v2 import (
    ERROR_BAD_REQUEST,
    ERROR_UNAUTHORIZED,
    ERROR_UNSUPPORTED,
    SCOPE_CHAT,
    SCOPE_OBSERVE,
    SCOPE_PLUGINS,
    Limits,
    PluginError,
    PluginManifest,
    PluginRegistry,
    ProductProfile,
    ProtocolError,
    ProtocolServer,
    TokenStore,
    encode_frame,
    request_frame,
    sign_payload,
)
from sora_agent.protocol.v2.transports.unix import serve_unix

KEY = b"phase-4-test-trust-key"


def _server(**kwargs: object) -> ProtocolServer:
    kwargs.setdefault("trust_loopback", True)
    kwargs.setdefault("token_store", TokenStore(now=lambda: 1_000))
    return ProtocolServer(**kwargs)  # type: ignore[arg-type]


def _hello(
    product: str = "test",
    request_id: str = "h-1",
    caps: list[str] | None = None,
) -> str:
    return encode_frame(
        request_frame(
            request_id,
            "core.hello",
            {
                "client": {
                    "name": "Phase4",
                    "product": product,
                    "version": "1.0",
                    "platform": "linux",
                },
                "protocol": {"min": 2, "max": 2},
                "capabilities": caps or [],
                "auth": {"token": None},
            },
        )
    )


def _request(request_id: str, request_type: str, **params: Any) -> str:
    return encode_frame(request_frame(request_id, request_type, params))


def _response(frames: list[dict[str, Any]], request_id: str) -> dict[str, Any]:
    for frame in frames:
        if frame.get("id") == request_id:
            return frame
    raise AssertionError(f"no response for {request_id}: {frames}")


def _error_code(frames: list[dict[str, Any]], request_id: str) -> str:
    response = _response(frames, request_id)
    assert response["ok"] is False
    return str(response["error"]["code"])


def _events(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [frame for frame in frames if "event" in frame]


def _manifest(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "manifest_version": 1,
        "plugin": "sora-office",
        "namespace": "office",
        "version": "0.1.0",
        "protocol": {"min": 2, "max": 2},
        "transport": {"kind": "unix", "path": "/tmp/sora-office.sock"},
        "methods": ["office.open"],
        "events": ["office.changed"],
        "scopes": ["office"],
    }
    data.update(overrides)
    return data


def _signed(data: dict[str, Any], key: bytes = KEY) -> dict[str, Any]:
    manifest = PluginManifest.from_dict(data)
    signed = manifest.to_dict()
    signed["signature"] = sign_payload(manifest.signing_payload(), key)
    return signed


class EchoTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def request(self, method: str, params: Any) -> dict[str, Any]:
        payload = dict(params)
        self.calls.append((method, payload))
        return {"method": method, "echo": payload}


def _hello_and_subscribe() -> tuple[Any, ...]:
    server = _server(event_topics=("chat", "sessions", "office"))
    subscriber = server.new_session(loopback=True)
    asyncio.run(server.process(subscriber, _hello()))
    frames = asyncio.run(
        server.process(
            subscriber,
            _request("s-1", "events.subscribe", topics=["chat"], filter={"turn_id": "t1"}),
        )
    )
    subscription_id = _response(frames, "s-1")["result"]["subscription_id"]
    return server, subscriber, subscription_id


# -- events -------------------------------------------------------------------


def test_events_subscribe_and_publish() -> None:
    server = _server(event_topics=("chat", "sessions"))
    subscriber = server.new_session(loopback=True)
    other = server.new_session(loopback=True)
    asyncio.run(server.process(subscriber, _hello()))
    asyncio.run(server.process(other, _hello()))

    frames = asyncio.run(
        server.process(subscriber, _request("s-1", "events.subscribe", topics=["chat"]))
    )
    result = _response(frames, "s-1")["result"]
    assert result["topics"] == ["chat"]
    assert result["last_seq"] == 0

    delivered = server.publish("chat", "chat.delta", {"turn_id": "t1", "text": "hi"})
    assert delivered == [subscriber]

    frames = subscriber.drain()
    assert len(frames) == 1
    event = frames[0]
    assert event["type"] == "chat.delta"
    assert event["topic"] == "chat"
    assert event["event_seq"] == 1
    assert event["event"]["text"] == "hi"
    assert other.drain() == []


def test_events_prefix_and_filter() -> None:
    server, subscriber, _ = _hello_and_subscribe()

    assert server.publish("chat", "chat.delta", {"turn_id": "t2"}) == []
    delivered = server.publish("chat.message", "chat.message", {"turn_id": "t1"})
    assert delivered == [subscriber]
    frames = subscriber.drain()
    assert frames[0]["type"] == "chat.message"
    assert frames[0]["topic"] == "chat.message"


def test_events_unknown_topic_and_bad_params() -> None:
    server = _server(event_topics=("chat",))
    session = server.new_session(loopback=True)
    asyncio.run(server.process(session, _hello()))

    frames = asyncio.run(
        server.process(session, _request("s-1", "events.subscribe", topics=["nope"]))
    )
    assert _error_code(frames, "s-1") == ERROR_BAD_REQUEST

    frames = asyncio.run(
        server.process(session, _request("s-2", "events.subscribe", topics=[]))
    )
    assert _error_code(frames, "s-2") == ERROR_BAD_REQUEST

    with pytest.raises(ProtocolError):
        server.publish("undeclared", "chat.delta", {})


def test_events_require_observe_scope() -> None:
    server = _server(event_topics=("chat",))
    session = server.new_session(loopback=True)
    asyncio.run(server.process(session, _hello()))
    session.scopes = frozenset({SCOPE_CHAT})

    frames = asyncio.run(
        server.process(session, _request("s-1", "events.subscribe", topics=["chat"]))
    )
    assert _error_code(frames, "s-1") == ERROR_UNAUTHORIZED


def test_events_replay_since() -> None:
    server = _server(event_topics=("chat",))
    session = server.new_session(loopback=True)
    asyncio.run(server.process(session, _hello()))

    server.publish("chat", "chat.delta", {"turn_id": "t1", "n": 1})
    server.publish("chat", "chat.delta", {"turn_id": "t1", "n": 2})
    session.drain()

    frames = asyncio.run(
        server.process(
            session,
            _request("s-1", "events.subscribe", topics=["chat"], since=0),
        )
    )
    replayed = _events(frames)
    assert [event["event_seq"] for event in replayed] == [1, 2]
    assert _response(frames, "s-1")["result"]["replayed"] == 2

    frames = asyncio.run(
        server.process(
            session,
            _request("r-1", "events.replay", topics=["chat"], since=1),
        )
    )
    replayed = _events(frames)
    assert [event["event_seq"] for event in replayed] == [2]
    assert _response(frames, "r-1")["result"]["replayed"] == 1


def test_events_unsubscribe_and_close() -> None:
    server, subscriber, subscription_id = _hello_and_subscribe()

    frames = asyncio.run(
        server.process(
            subscriber,
            _request("u-1", "events.unsubscribe", subscription_id=subscription_id),
        )
    )
    assert _response(frames, "u-1")["result"]["unsubscribed"] is True
    assert server.publish("chat", "chat.delta", {"turn_id": "t1"}) == []

    asyncio.run(
        server.process(subscriber, _request("s-2", "events.subscribe", topics=["chat"]))
    )
    server.close_session(subscriber)
    assert server.publish("chat", "chat.delta", {"turn_id": "t1"}) == []


def test_events_are_pushed_over_a_transport() -> None:
    async def scenario() -> None:
        server = _server(event_topics=("chat",))
        path = Path(tempfile.mkdtemp(prefix="sora-evt-", dir="/tmp")) / "events.sock"
        task = asyncio.create_task(serve_unix(server, str(path), loopback=True))
        for _ in range(200):
            if path.exists():
                break
            await asyncio.sleep(0.01)

        reader, writer = await asyncio.open_unix_connection(str(path))
        try:
            writer.write((_hello() + "\n").encode())
            await writer.drain()
            hello = json.loads(await reader.readline())
            assert hello["ok"] is True

            writer.write(
                (
                    _request("s-1", "events.subscribe", topics=["chat"]) + "\n"
                ).encode()
            )
            await writer.drain()
            subscribed = json.loads(await reader.readline())
            assert subscribed["ok"] is True

            server.publish("chat", "chat.delta", {"turn_id": "t1", "text": "live"})
            event = json.loads(await asyncio.wait_for(reader.readline(), timeout=2))
            assert event["type"] == "chat.delta"
            assert event["topic"] == "chat"
            assert event["event"]["text"] == "live"
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            path.unlink(missing_ok=True)
            path.parent.rmdir()

    asyncio.run(scenario())


# -- plugins ------------------------------------------------------------------


def test_manifest_validation() -> None:
    PluginManifest.from_dict(_manifest())

    with pytest.raises(PluginError):
        PluginManifest.from_dict(_manifest(manifest_version=2))
    with pytest.raises(PluginError):
        PluginManifest.from_dict(_manifest(namespace="core"))
    with pytest.raises(PluginError):
        PluginManifest.from_dict(_manifest(methods=["chat.send"]))
    with pytest.raises(PluginError):
        PluginManifest.from_dict(_manifest(scopes=["unknown"]))
    with pytest.raises(PluginError):
        PluginManifest.from_dict(_manifest(transport={"kind": "unix"}))
    with pytest.raises(PluginError):
        PluginManifest.from_dict(_manifest(protocol={"min": 3, "max": 3}))


def test_registry_signatures() -> None:
    registry = PluginRegistry(trust_key=KEY)
    with pytest.raises(PluginError):
        registry.register(PluginManifest.from_dict(_manifest()))

    wrong = _signed(_manifest(), key=b"wrong")
    with pytest.raises(PluginError):
        registry.register(PluginManifest.from_dict(wrong))

    manifest = registry.register(PluginManifest.from_dict(_signed(_manifest())))
    assert registry.get(manifest.plugin).namespace == "office"
    assert registry.enabled("sora-office") is False
    assert registry.list()[0]["enabled"] is False


def test_registry_rejects_collisions() -> None:
    registry = PluginRegistry(trust_key=KEY)
    registry.register(PluginManifest.from_dict(_signed(_manifest())))

    with pytest.raises(PluginError):
        registry.register(PluginManifest.from_dict(_signed(_manifest())))

    with pytest.raises(PluginError):
        registry.register(
            PluginManifest.from_dict(
                _signed(_manifest(plugin="another", methods=["office.save"]))
            )
        )


def test_plugins_enable_proxy_and_disable() -> None:
    registry = PluginRegistry(trust_key=KEY)
    registry.register(PluginManifest.from_dict(_signed(_manifest())))
    transport = EchoTransport()
    server = _server(
        event_topics=("office",),
        plugins=registry,
        plugin_transports={"sora-office": transport},
    )
    session = server.new_session(loopback=True)
    asyncio.run(server.process(session, _hello()))

    frames = asyncio.run(
        server.process(session, _request("l-1", "plugins.list"))
    )
    listed = _response(frames, "l-1")["result"]["plugins"]
    assert listed[0]["plugin"] == "sora-office"
    assert listed[0]["enabled"] is False

    frames = asyncio.run(
        server.process(session, _request("o-1", "office.open", name="notes"))
    )
    assert _error_code(frames, "o-1") == ERROR_UNSUPPORTED

    frames = asyncio.run(
        server.process(
            session, _request("e-1", "plugins.enable", plugin="sora-office")
        )
    )
    assert _response(frames, "e-1")["result"]["enabled"] is True
    assert "office" in server.namespaces

    frames = asyncio.run(
        server.process(session, _request("o-2", "office.open", name="notes"))
    )
    result = _response(frames, "o-2")["result"]
    assert result["method"] == "office.open"
    assert result["echo"] == {"name": "notes"}
    assert transport.calls == [("office.open", {"name": "notes"})]

    frames = asyncio.run(
        server.process(session, _request("h-1", "plugins.health"))
    )
    health = _response(frames, "h-1")["result"]["plugins"][0]
    assert health["healthy"] is True

    frames = asyncio.run(
        server.process(
            session, _request("d-1", "plugins.disable", plugin="sora-office")
        )
    )
    assert _response(frames, "d-1")["result"]["enabled"] is False
    assert "office" not in server.namespaces

    frames = asyncio.run(
        server.process(session, _request("o-3", "office.open"))
    )
    assert _error_code(frames, "o-3") == ERROR_UNSUPPORTED


def test_plugin_unix_transport() -> None:
    async def scenario() -> None:
        path = Path(tempfile.mkdtemp(prefix="sora-plugin-", dir="/tmp")) / "p.sock"

        async def handle(reader: Any, writer: Any) -> None:
            line = await reader.readline()
            request = json.loads(line)
            response = {
                "id": request["id"],
                "ok": True,
                "result": {"echo": request["params"]},
            }
            writer.write((json.dumps(response) + "\n").encode("utf-8"))
            await writer.drain()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

        plugin_server = await asyncio.start_unix_server(handle, path=str(path))
        try:
            registry = PluginRegistry(trust_key=KEY)
            registry.register(
                PluginManifest.from_dict(
                    _signed(_manifest(transport={"kind": "unix", "path": str(path)}))
                )
            )
            server = _server(plugins=registry)
            session = server.new_session(loopback=True)
            await server.process(session, _hello())
            await server.process(
                session, _request("e-1", "plugins.enable", plugin="sora-office")
            )
            frames = await server.process(
                session, _request("o-1", "office.open", name="notes")
            )
            assert _response(frames, "o-1")["result"]["echo"] == {"name": "notes"}
        finally:
            plugin_server.close()
            await plugin_server.wait_closed()
            path.unlink(missing_ok=True)
            path.parent.rmdir()

    asyncio.run(scenario())


def test_plugins_scopes() -> None:
    registry = PluginRegistry(trust_key=KEY)
    registry.register(PluginManifest.from_dict(_signed(_manifest())))
    server = _server(plugins=registry)
    session = server.new_session(loopback=True)
    asyncio.run(server.process(session, _hello()))

    session.scopes = frozenset({SCOPE_PLUGINS})
    frames = asyncio.run(
        server.process(session, _request("l-1", "plugins.list"))
    )
    assert _response(frames, "l-1")["ok"] is True

    frames = asyncio.run(
        server.process(
            session, _request("e-1", "plugins.enable", plugin="sora-office")
        )
    )
    assert _error_code(frames, "e-1") == ERROR_UNAUTHORIZED


# -- product profiles ---------------------------------------------------------


def test_product_profile_caps_scopes_and_limits() -> None:
    server = _server(
        event_topics=("chat",),
        products={
            "soraavatar": ProductProfile(
                scopes=frozenset({SCOPE_OBSERVE}),
                limits=Limits(max_upload_bytes=1024),
            )
        },
    )
    server.register("chat.send", lambda _session, _params: {})
    session = server.new_session(loopback=True)
    frames = asyncio.run(server.process(session, _hello(product="soraavatar")))
    result = _response(frames, "h-1")["result"]
    assert result["auth"]["scopes"] == ["observe"]
    assert result["limits"]["max_upload_bytes"] == 1024

    frames = asyncio.run(
        server.process(session, _request("s-1", "events.subscribe", topics=["chat"]))
    )
    assert _response(frames, "s-1")["ok"] is True

    frames = asyncio.run(
        server.process(session, _request("c-1", "chat.send", text="hi"))
    )
    assert _error_code(frames, "c-1") == ERROR_UNAUTHORIZED


def test_product_profile_remote_pairing_uses_the_cap() -> None:
    server = _server(
        trust_loopback=False,
        products={"soraavatar": ProductProfile(scopes=frozenset({SCOPE_OBSERVE}))},
    )
    session = server.new_session(loopback=False)
    frames = asyncio.run(server.process(session, _hello(product="soraavatar")))
    result = _response(frames, "h-1")["result"]
    assert result["auth"]["paired"] is False

    code = result["auth"]["pairing"]["code"]
    record = server.approve_pairing(code)
    assert record.scopes == frozenset({SCOPE_OBSERVE})
    assert session.authenticated is True
    assert session.scopes == frozenset({SCOPE_OBSERVE})


def test_product_profile_does_not_leak_to_other_products() -> None:
    server = _server(
        products={"soraavatar": ProductProfile(scopes=frozenset({SCOPE_OBSERVE}))}
    )
    session = server.new_session(loopback=True)
    frames = asyncio.run(server.process(session, _hello(product="soradesk")))
    scopes = _response(frames, "h-1")["result"]["auth"]["scopes"]
    assert "admin" in scopes
    assert "chat" in scopes
