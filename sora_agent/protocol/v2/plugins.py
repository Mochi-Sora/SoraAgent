"""Dynamic plugin manifests for Sora Protocol v2.

Plugins declare a namespace, methods, events, scopes, and a transport in a
signed JSON manifest. Registration is default-deny: a manifest is accepted only
when its signature verifies against a trusted key, its namespace is not
reserved, and it does not collide with a registered plugin or method.

Signing is HMAC-SHA256 with a local trust key. The core stays standard-library
only; an asymmetric scheme can be layered on later without changing the manifest
shape or the registry API.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import re
import secrets
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .auth import ALL_SCOPES

MANIFEST_VERSION = 1

RESERVED_NAMESPACES = frozenset(
    {
        "core",
        "chat",
        "sessions",
        "memory",
        "calendar",
        "media",
        "specialists",
        "events",
        "plugins",
        "diagnostics",
    }
)

_PLUGIN_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_NAMESPACE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_METHOD_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")


class PluginError(Exception):
    """A manifest is invalid, untrusted, or collides with another plugin."""


class PluginTransportError(PluginError):
    """A plugin transport failed to answer a request."""


def canonical_json(payload: Mapping[str, Any]) -> bytes:
    """Stable JSON bytes used for signing and verification."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sign_payload(payload: Mapping[str, Any], key: bytes) -> str:
    """Return a hex HMAC-SHA256 signature over ``payload``."""
    return hmac.new(key, canonical_json(payload), hashlib.sha256).hexdigest()


def verify_signature(payload: Mapping[str, Any], signature: str, key: bytes) -> bool:
    """Constant-time signature check."""
    expected = sign_payload(payload, key)
    return hmac.compare_digest(expected, signature)


def generate_trust_key() -> str:
    """Return a new 32-byte trust key as hex."""
    return secrets.token_bytes(32).hex()


def load_trust_key(path: str | Path) -> bytes:
    """Load a trust key from a hex or raw-text file."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if re.fullmatch(r"[0-9a-fA-F]{64}", text):
        return bytes.fromhex(text)
    return text.encode("utf-8")


@dataclass(frozen=True)
class PluginManifest:
    """A validated plugin manifest."""

    plugin: str
    namespace: str
    methods: tuple[str, ...]
    events: tuple[str, ...]
    scopes: tuple[str, ...]
    transport: Mapping[str, Any] = field(default_factory=dict)
    version: str | None = None
    manifest_version: int = MANIFEST_VERSION
    protocol_min: int = 2
    protocol_max: int = 2
    signature: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PluginManifest:
        if not isinstance(data, Mapping):
            raise PluginError("manifest must be a JSON object")

        manifest_version = data.get("manifest_version", MANIFEST_VERSION)
        if manifest_version != MANIFEST_VERSION:
            raise PluginError(
                f"unsupported manifest_version: {manifest_version!r}"
            )

        plugin = data.get("plugin")
        if not isinstance(plugin, str) or not _PLUGIN_RE.match(plugin):
            raise PluginError("plugin must be a lowercase identifier")

        namespace = data.get("namespace")
        if not isinstance(namespace, str) or not _NAMESPACE_RE.match(namespace):
            raise PluginError("namespace must be a lowercase identifier")
        if namespace in RESERVED_NAMESPACES:
            raise PluginError(f"namespace {namespace!r} is reserved for the core")

        protocol = data.get("protocol", {"min": 2, "max": 2})
        if not isinstance(protocol, Mapping):
            raise PluginError("protocol must be an object")
        protocol_min = protocol.get("min", 2)
        protocol_max = protocol.get("max", 2)
        for label, value in (("min", protocol_min), ("max", protocol_max)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise PluginError(f"protocol.{label} must be an integer")
        if not (protocol_min <= 2 <= protocol_max):
            raise PluginError("plugin does not support Sora Protocol v2")

        raw_methods = data.get("methods", [])
        raw_events = data.get("events", [])
        if not isinstance(raw_methods, list) or not isinstance(raw_events, list):
            raise PluginError("methods and events must be arrays")
        methods = tuple(_validate_member(namespace, item, "method") for item in raw_methods)
        events = tuple(_validate_member(namespace, item, "event") for item in raw_events)

        raw_scopes = data.get("scopes", [])
        if not isinstance(raw_scopes, list):
            raise PluginError("scopes must be an array")
        scopes: list[str] = []
        for scope in raw_scopes:
            if not isinstance(scope, str):
                raise PluginError("scopes must be strings")
            if scope not in ALL_SCOPES:
                raise PluginError(f"unknown scope: {scope!r}")
            scopes.append(scope)

        transport = data.get("transport", {})
        if not isinstance(transport, Mapping):
            raise PluginError("transport must be an object")
        kind = transport.get("kind")
        if not isinstance(kind, str) or not kind:
            raise PluginError("transport.kind is required")
        if kind == "unix" and not isinstance(transport.get("path"), str):
            raise PluginError("a unix transport needs a path")

        version = data.get("version")
        if version is not None and not isinstance(version, str):
            raise PluginError("version must be a string")

        signature = data.get("signature")
        if signature is not None and not isinstance(signature, str):
            raise PluginError("signature must be a string")

        return cls(
            plugin=plugin,
            namespace=namespace,
            methods=methods,
            events=events,
            scopes=tuple(sorted(set(scopes))),
            transport=dict(transport),
            version=version,
            manifest_version=manifest_version,
            protocol_min=protocol_min,
            protocol_max=protocol_max,
            signature=signature,
        )

    def signing_payload(self) -> dict[str, Any]:
        """The manifest body covered by the signature."""
        payload: dict[str, Any] = {
            "manifest_version": self.manifest_version,
            "plugin": self.plugin,
            "namespace": self.namespace,
            "protocol": {"min": self.protocol_min, "max": self.protocol_max},
            "transport": dict(self.transport),
            "methods": list(self.methods),
            "events": list(self.events),
            "scopes": list(self.scopes),
        }
        if self.version is not None:
            payload["version"] = self.version
        return payload

    def to_dict(self) -> dict[str, Any]:
        data = self.signing_payload()
        if self.signature is not None:
            data["signature"] = self.signature
        return data


def _validate_member(namespace: str, value: object, kind: str) -> str:
    if not isinstance(value, str) or not _METHOD_RE.match(value):
        raise PluginError(f"{kind} must be a dotted lowercase name")
    if not value.startswith(f"{namespace}."):
        raise PluginError(f"{kind} {value!r} is outside namespace {namespace!r}")
    return value


class PluginRegistry:
    """Validated, default-deny plugin registry."""

    def __init__(
        self,
        *,
        trust_key: bytes | None = None,
        require_signature: bool = True,
    ) -> None:
        if require_signature and trust_key is None:
            raise PluginError("a trust key is required when signatures are enforced")
        self.trust_key = trust_key
        self.require_signature = require_signature
        self._plugins: dict[str, PluginManifest] = {}
        self._namespaces: dict[str, str] = {}
        self._methods: dict[str, str] = {}
        self._events: dict[str, str] = {}
        self._enabled: set[str] = set()
        self._enabled_methods: set[str] = set()

    # -- registration ---------------------------------------------------------

    def register(self, manifest: PluginManifest) -> PluginManifest:
        """Validate and add a manifest. Registration is default-deny."""
        if self.require_signature:
            if not manifest.signature:
                raise PluginError(f"plugin {manifest.plugin!r} is unsigned")
            if self.trust_key is None or not verify_signature(
                manifest.signing_payload(), manifest.signature, self.trust_key
            ):
                raise PluginError(f"plugin {manifest.plugin!r} has an invalid signature")

        if manifest.plugin in self._plugins:
            raise PluginError(f"plugin {manifest.plugin!r} is already registered")

        owner = self._namespaces.get(manifest.namespace)
        if owner is not None:
            raise PluginError(
                f"namespace {manifest.namespace!r} is already owned by {owner!r}"
            )

        for method in manifest.methods:
            if method in self._methods:
                raise PluginError(f"method {method!r} is already registered")
        for event in manifest.events:
            if event in self._events:
                raise PluginError(f"event {event!r} is already registered")

        self._plugins[manifest.plugin] = manifest
        self._namespaces[manifest.namespace] = manifest.plugin
        for method in manifest.methods:
            self._methods[method] = manifest.plugin
        for event in manifest.events:
            self._events[event] = manifest.plugin
        return manifest

    def load_file(self, path: str | Path) -> PluginManifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return self.register(PluginManifest.from_dict(data))

    # -- lookup ---------------------------------------------------------------

    def get(self, plugin: str) -> PluginManifest:
        try:
            return self._plugins[plugin]
        except KeyError as exc:
            raise PluginError(f"unknown plugin: {plugin!r}") from exc

    def manifests(self) -> tuple[PluginManifest, ...]:
        return tuple(sorted(self._plugins.values(), key=lambda item: item.plugin))

    def enabled(self, plugin: str) -> bool:
        return plugin in self._enabled

    def enable(self, plugin: str) -> PluginManifest:
        manifest = self.get(plugin)
        self._enabled.add(plugin)
        self._enabled_methods.update(manifest.methods)
        return manifest

    def disable(self, plugin: str) -> PluginManifest:
        manifest = self.get(plugin)
        self._enabled.discard(plugin)
        self._enabled_methods.difference_update(manifest.methods)
        return manifest

    def health(self) -> list[dict[str, Any]]:
        return [
            {
                "plugin": manifest.plugin,
                "namespace": manifest.namespace,
                "enabled": self.enabled(manifest.plugin),
                "signed": manifest.signature is not None,
                "version": manifest.version,
            }
            for manifest in self.manifests()
        ]

    def list(self) -> list[dict[str, Any]]:
        """Describe every registered plugin, enabled or not."""
        return [
            {
                "plugin": manifest.plugin,
                "namespace": manifest.namespace,
                "version": manifest.version,
                "enabled": self.enabled(manifest.plugin),
                "transport": manifest.transport.get("kind"),
                "scopes": list(manifest.scopes),
                "methods": list(manifest.methods),
                "events": list(manifest.events),
            }
            for manifest in self.manifests()
        ]


class PluginTransport(Protocol):
    """Minimal request/response contract for an out-of-process plugin."""

    async def request(
        self, method: str, params: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...


class UnixPluginTransport:
    """One-request-per-connection newline-delimited JSON over a Unix socket."""

    def __init__(self, path: str, *, timeout: float = 10.0) -> None:
        self.path = path
        self.timeout = timeout

    async def request(
        self, method: str, params: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        import asyncio

        request_id = uuid.uuid4().hex
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.path), timeout=self.timeout
            )
        except OSError as exc:
            raise PluginTransportError(f"cannot reach plugin socket: {exc}") from exc
        try:
            payload = json.dumps(
                {"id": request_id, "method": method, "params": dict(params)},
                separators=(",", ":"),
            )
            writer.write((payload + "\n").encode("utf-8"))
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=self.timeout)
            if not line:
                raise PluginTransportError("plugin closed the connection")
            response = json.loads(line.decode("utf-8"))
            if not isinstance(response, Mapping):
                raise PluginTransportError("plugin response is not an object")
            if response.get("id") != request_id:
                raise PluginTransportError("plugin response id does not match")
            if not response.get("ok", False):
                error = response.get("error")
                if isinstance(error, Mapping):
                    raise PluginTransportError(
                        str(error.get("message") or "plugin request failed")
                    )
                raise PluginTransportError("plugin request failed")
            result = response.get("result", {})
            if not isinstance(result, Mapping):
                raise PluginTransportError("plugin result is not an object")
            return result
        except (asyncio.TimeoutError, json.JSONDecodeError) as exc:
            raise PluginTransportError(f"plugin transport failed: {exc}") from exc
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()


def transport_for_manifest(manifest: PluginManifest) -> PluginTransport | None:
    """Build the declared transport, or ``None`` when the kind is unsupported."""
    kind = manifest.transport.get("kind")
    if kind == "unix":
        path = manifest.transport.get("path")
        if isinstance(path, str):
            return UnixPluginTransport(path)
    return None


# -- manifest tooling ---------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sora_agent.protocol.v2.plugins",
        description="Generate trust keys and sign or verify plugin manifests.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    key_parser = sub.add_parser("generate-key", help="create a local trust key")
    key_parser.add_argument("--out", required=True, help="path to write the hex key")

    sign_parser = sub.add_parser("sign", help="sign a manifest in place or to stdout")
    sign_parser.add_argument("manifest", help="path to the manifest JSON")
    sign_parser.add_argument("--key", required=True, help="path to the trust key")
    sign_parser.add_argument("--write", help="write the signed manifest to this path")

    verify_parser = sub.add_parser("verify", help="verify a signed manifest")
    verify_parser.add_argument("manifest", help="path to the manifest JSON")
    verify_parser.add_argument("--key", required=True, help="path to the trust key")

    args = parser.parse_args(argv)

    if args.command == "generate-key":
        Path(args.out).write_text(generate_trust_key() + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
        return 0

    if args.command == "sign":
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        manifest = PluginManifest.from_dict(data)
        key = load_trust_key(args.key)
        signed = manifest.to_dict()
        signed["signature"] = sign_payload(manifest.signing_payload(), key)
        text = json.dumps(signed, indent=2, sort_keys=True) + "\n"
        if args.write:
            Path(args.write).write_text(text, encoding="utf-8")
            print(f"wrote {args.write}")
        else:
            print(text, end="")
        return 0

    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    manifest = PluginManifest.from_dict(data)
    if not manifest.signature:
        print("manifest is unsigned", file=sys.stderr)
        return 1
    if not verify_signature(
        manifest.signing_payload(), manifest.signature, load_trust_key(args.key)
    ):
        print("signature does not verify", file=sys.stderr)
        return 1
    print(f"ok: {manifest.plugin} ({manifest.namespace})")
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(_main())


__all__ = [
    "MANIFEST_VERSION",
    "RESERVED_NAMESPACES",
    "PluginError",
    "PluginManifest",
    "PluginRegistry",
    "PluginTransport",
    "PluginTransportError",
    "UnixPluginTransport",
    "canonical_json",
    "generate_trust_key",
    "load_trust_key",
    "sign_payload",
    "transport_for_manifest",
    "verify_signature",
]
