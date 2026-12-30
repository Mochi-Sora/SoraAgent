# Sora Protocol v2 — Specification

| Field | Value |
|---|---|
| Status | 2.3.0 — Published 2026-12-30 |
| Version | 2.3.0 |
| Owner | SoraAgent |
| Canonical location | This document (`sora_agent/docs/protocol/v2.md`) |
| Supersedes | SoraDesk ⇄ SoraAgent bridge protocol v1 (frozen) |
| Related | [v1-to-v2.md](./v1-to-v2.md) (migration guide) |

> Published with SoraAgent 0.4.3; v1 was removed in 0.4.4 and SoraDesk now speaks
> v2 only. SoraAvatar uses the `events.subscribe` surface. Items marked **Open
> item** are non-normative details (mostly payload schemas) that may evolve
> additively without a major version change.
>
> **2.1.0 (SoraAgent 0.5.6):** SoraAgent now has one unified conversation; the
> wire `session_id` is the constant `main`. `chat.history` was added, `chat.send`
> ignores client-supplied `session_id`, the `sessions` namespace is deprecated
> (bridges keep `sessions.list`/`sessions.history` shims for older clients and no
> longer emit `sessions.updated`), and `sessions:read` is accepted as a legacy
> alias for `chat:read`. The frame version remains `2`.
>
> **2.2.0 (SoraAgent 0.5.7):** the `sessions` namespace is removed. `sessions.list`
> and `sessions.history` are no longer part of the protocol (requests fail with
> `core.unsupported`), adapters no longer declare a `sessions` namespace or
> topic, and no server default includes `sessions`-specific scopes. Tokens that
> carry the legacy `sessions:read` scope are still normalized to `chat:read`.
> The unified conversation file now lives at
> `~/.sora_agent/session/history.json` (`paths.session_root` /
> `SORA_SESSION_ROOT`) and retains `limits.max_history_messages` messages
> (default 500, config-only). The frame version remains `2`.
>
> **2.2.1 (SoraAgent 0.5.8):** clarifies scope enforcement — `specialists.*`
> and `media.upload` require `chat`, while `chat.history`, `calendar.list`, and
> `media.fetch` require `chat:read`; invalid `chat.history` `limit`/`before`
> values return `core.bad_request`. No wire shape changes; the frame version
> remains `2`.
>
> **2.2.2 (SoraAgent 0.5.9):** documents pairing-challenge lifetime: a
> repeated `core.hello` reuses a live pending challenge, servers expire and
> bound pending challenges, and closing a session releases its pending code.
> Adds the `max_outbox` limit and defines the per-connection outbox overflow
> policy (oldest queued event frames are dropped first). The frame version
> remains `2`.
>
> **2.3.0 (SoraAgent 0.6.0):** adds live model/reasoning control and message
> editing: `chat.options` (read provider/model/reasoning options + catalog),
> `chat.options.set` (persist `model`/`reasoning_effort`, rebuild the
> provider, broadcast `chat.options.updated`), `chat.edit` (replace a stored
> user message, drop the suffix, start a new turn) and `chat.message.edited`.
> Unified history messages now carry stable persisted `message_id` values
> (`m-…`, derived deterministically for legacy entries). Capabilities
> `chat.options` and `chat.edit` are advertised by bridges that implement
> them; the frame version remains `2`.

---

## 1. Scope

Sora Protocol v2 is the single contract between SoraAgent and every product that
consumes its runtime: SoraDesk, SoraAvatar, SoraOffice, plugins, CLI tools, and
future products.

It defines:

- the frame envelope and transport rules;
- connection lifecycle, authentication, and scopes;
- capability negotiation;
- namespaced request and event families;
- streaming, sequencing, cancellation, resume, and replay;
- errors, close codes, limits, and versioning.

It does not define product UI, storage formats, or model behavior.

---

## 2. Conventions

- **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT**, and **MAY** are used as in RFC 2119.
- JSON is UTF-8. Integers are JSON numbers without fractional parts.
- Timestamps minted by the protocol are Unix epoch milliseconds.
- Product pass-through values (for example SoraAgent calendar ISO-8601 strings) are documented at the method.
- Unknown fields MUST be ignored.
- Unknown request types MUST return `core.unsupported`.
- Unknown event types MUST be ignored.
- The major version is the integer `v`.

---

## 3. Versioning and naming

- Protocol name: **Sora Protocol v2**.
- Major version: `2`.
- The `v` field is the only major-version marker.
- Additive changes do not bump `v`.
- Breaking changes require v3.
- Request and event types are dotted: `namespace.method` and `namespace.event`.
- Capabilities are dotted strings, for example `chat.streaming` and `media.fetch`.

---

## 4. Transports

All transports carry the same envelopes and lifecycle. Transport details MUST NOT
change namespace semantics.

### 4.1 WebSocket

- Text frames, UTF-8, one JSON object per frame.
- Loopback MAY use `ws://`; non-loopback MUST use `wss://`.
- Default endpoint: `ws://127.0.0.1:18791`.
- SSH mode is a tunnel only; it dials loopback exactly like local mode.

### 4.2 stdio

- Newline-delimited JSON on stdin/stdout.
- Logs MUST go to stderr, never stdout.
- Intended for plugins, CLI tools, and child processes.

### 4.3 Unix-domain socket

- Filesystem path owned by the current user.
- Permissions MUST be owner-only (`0600` or stricter).
- Intended for local daemons and out-of-process plugins.

### 4.4 Optional dependency

The protocol core and the stdio/Unix-socket transports use only the Python
standard library. WebSocket support is an optional extra.

---

## 5. Frame envelope

### 5.1 Request

```json
{"v": 2, "id": "r-1", "type": "chat.send", "params": {"text": "Hello"}}
```

- `id`: string or integer, unique per connection for the request lifetime.
- `type`: dotted request name.
- `params`: object; MAY be omitted when empty.

### 5.2 Response

```json
{"v": 2, "id": "r-1", "ok": true, "result": {"session_id": "main", "turn_id": "t-1"}}
```

```json
{"v": 2, "id": "r-1", "ok": false, "error": {"code": "chat.busy", "message": "turn already running", "retryable": true}}
```

- A response carries exactly one of `result` or `error`.
- `id` echoes the request id.

### 5.3 Event

```json
{"v": 2, "type": "chat.delta", "event": {"session_id": "main", "turn_id": "t-1", "seq": 7, "text": "Hel"}, "seq": 7}
```

- Events have no `id`.
- Streamed events carry `seq`.
- Terminal events are documented per namespace.

### 5.4 Unknown content

- Unknown fields MUST be ignored.
- Unknown request types return `core.unsupported`.
- Unknown events MUST be ignored, not treated as errors.

---

## 6. Connection lifecycle

State machine: `connecting → hello → authenticated → active → closing`.

### 6.1 First frame

The first client frame MUST be `core.hello`. Before a successful hello, every
request except `core.ping` fails with `core.not_paired`.

If no hello arrives within the hello timeout, the server closes with `4408`.
The timeout uses the server-wide `hello_timeout_ms`, because a product profile
is only selected by `core.hello`. After hello, the connection may stay idle for
as long as the transport allows.

### 6.2 `core.hello`

Request:

```json
{
  "v": 2,
  "id": "h-1",
  "type": "core.hello",
  "params": {
    "client": {"name": "SoraDesk", "product": "soradesk", "version": "0.3.1", "platform": "macos"},
    "protocol": {"min": 2, "max": 2},
    "capabilities": ["chat.streaming", "specialists"],
    "auth": {"token": null}
  }
}
```

Result:

```json
{
  "v": 2,
  "id": "h-1",
  "ok": true,
  "result": {
    "server": {"name": "SoraAgent", "version": "0.5.9", "adapter": "sora-desktop", "adapter_version": "0.3.4"},
    "protocol": 2,
    "namespaces": ["core", "chat", "memory", "calendar", "media", "specialists", "events"],
    "capabilities": ["chat.streaming", "chat.history", "specialists", "core.update"],
    "limits": {"max_frame_bytes": 1048576, "max_upload_bytes": 26214400, "max_inflight": 8},
    "auth": {"paired": true, "scopes": ["chat", "chat:read", "memory:read"], "expires_at": 1796274001000},
    "resume": {"supported": true, "replay_window": 256}
  }
}
```

Rules:

- The server selects a major version in the client’s requested range.
- A v2 server MAY accept v1 through the shim during deprecation.
- Missing or unknown capabilities are unsupported, never an error.
- The server MUST NOT require a frame the negotiated version does not define.

### 6.3 Authentication and pairing

- Tokens are scoped device tokens.
- Loopback trust MAY be configured; it still produces scopes.
- A missing, unknown, or revoked token yields `auth.paired: false` plus a pairing
  object and a `reason` of `missing`, `unknown`, or `revoked`.
- A repeated `core.hello` on the same connection while its pairing challenge is
  still live SHOULD reuse that challenge and return the same `pairing` object
  instead of issuing a new code.
- Pending pairing challenges MUST expire after their TTL. Servers SHOULD bound
  the number of pending challenges they retain and MAY drop the oldest pending
  challenge when the bound is reached.
- Closing a connection with an unapproved pending challenge releases that
  challenge; a later `core.hello` requests a new code.
- After approval the server emits `core.pairing.approved`; the client re-sends
  `core.hello` with the new token.
- A token revoked while connected produces `core.unauthorized` and MAY close `4401`.
- Non-loopback connections require TLS and a token.
- A product profile MAY cap scopes and override limits. `core.hello` applies the
  profile selected by `client.product`; loopback tokens are issued with the cap
  and authenticated tokens are intersected with it.

Pairing, expiry, and revocation are implemented in the v2 core. Token
rotation and refresh remain open.

### 6.4 Active

- Only negotiated namespaces and scopes may be used.
- One active turn per conversation (`session_id`).
- `max_inflight` bounds concurrent requests.

### 6.5 Closing

- Servers SHOULD send `core.error` before an abnormal close when a frame can still
  be delivered.
- Close codes are defined in §16.

---

## 7. Capabilities and negotiation

- Capabilities are dotted strings.
- The client sends the capabilities it supports; the server sends the intersection
  it will honor.
- Capabilities gate optional methods and events, not core lifecycle.
- A product MUST hide or disable a surface whose capability was not negotiated.

Core capabilities are implemented. Product-namespace minimums are added by
adapters.

---

## 8. Namespace map

| Namespace | Status | Purpose |
|---|---|---|
| `core` | Stable | Handshake, auth, ping, cancel, resume, updates |
| `chat` | Stable | Turns, streaming, history, approvals, tools |
| `memory` | Stable | Memory diagnostics and search |
| `calendar` | Stable | Read-only calendar |
| `media` | Stable | Uploads and fetches |
| `specialists` | Stable | Delegation agents |
| `events` | Stable | Topic subscriptions and replay |
| `plugins` | Stable | Dynamic manifest lifecycle |
| `office` | Plugin | Provided by an enabled SoraOffice plugin |
| `diagnostics` | Planned | Loopback-only operational data |

Rules:

- Built-in namespaces are reserved.
- Product namespaces MUST be documented and MUST NOT shadow built-ins.
- New methods/events inside a namespace are additive.

---

## 9. `core` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `core.hello` | request | Stable | See §6.2 |
| `core.ping` | request | Stable | `{ts}` → `{ts, server_time}` |
| `core.cancel` | request | Stable | Cancel a request or turn owned by the caller (or via `admin`) |
| `core.resume` | request | Stable | Replay after reconnect for the same session principal |
| `core.update` | request | Stable | Requires `update` scope |
| `core.pairing.approved` | event | Stable | `{device_token}` |
| `core.pairing.denied` | event | Stable | `{reason?}` |
| `core.error` | event | Stable | Terminal or out-of-band error |
| `core.updated` | event | Planned | Update progress |

The `core.cancel`, `core.resume`, `core.update`, and `core.updated` payloads are
implemented in the v2 core.

- Cancellers are associated with the session that registered them (or its
  device principal). Another connection may cancel them only when it matches
  the owner or holds the `admin` scope.
- Replay buffers live in a server-level store keyed by `session_id`, so a new
  connection authenticated as the same principal may resume the session after
  reconnect. Replay requires ownership of the stored session: a different
  principal gets `core.unauthorized`. Unknown or expired sessions replay
  nothing and return `truncated: true` so the client performs a full refresh.

---

## 10. `chat` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `chat.send` | request | Stable | `text`, `attachments?`; client `session_id` is deprecated and ignored |
| `chat.history` | request | Stable | `limit?`, `before?`; returns the unified conversation history; scope `chat:read` |
| `chat.options` | request | Stable (2.3.0) | Read provider, model, reasoning options and catalog; scope `chat:read`; capability `chat.options` |
| `chat.options.set` | request | Stable (2.3.0) | `model?`, `reasoning_effort?` (null clears); persists and rebuilds the provider; scope `chat`; capability `chat.options` |
| `chat.edit` | request | Stable (2.3.0) | `message_id`, `text`; replaces a stored user message, drops the suffix, starts a new turn; scope `chat`; capability `chat.edit` |
| `chat.inject` | request | Experimental | Mid-turn steering; capability-gated |
| `chat.interrupt` | request | Stable | `session_id`, `turn_id` |
| `chat.approve` | request | Stable | `approval_id` |
| `chat.deny` | request | Stable | `approval_id`, `reason?` |
| `chat.message` | event | Stable | Complete message, authoritative |
| `chat.delta` | event | Stable | Streaming text |
| `chat.reasoning.delta` | event | Stable | Streaming reasoning |
| `chat.reasoning.end` | event | Stable | Close reasoning block |
| `chat.tool` | event | Stable | Tool lifecycle |
| `chat.file_edit` | event | Stable | File edit lifecycle |
| `chat.progress` | event | Stable | Ephemeral status |
| `chat.approval` | event | Stable | Awaiting approve/deny |
| `chat.turn.end` | event | Stable | Terminal per turn |
| `chat.options.updated` | event | Stable (2.3.0) | New options snapshot after `chat.options.set` (topic `chat`) |
| `chat.message.edited` | event | Stable (2.3.0) | A stored user message was replaced and the suffix dropped (topic `chat`) |

Streaming rules:

1. The user message echo precedes assistant output.
2. Deltas are optional; a final `chat.message` is mandatory.
3. Clients replace accumulated text on the final message.
4. `chat.turn.end` is sent exactly once per turn.
5. Ordering is guaranteed within a conversation, not between sessions.

SoraAgent has one unified conversation. Chat results and events carry the
constant `session_id: "main"`; clients do not select or create conversations.
`chat.history` returns the conversation transcript:

```json
{"v": 2, "id": "h-1", "type": "chat.history", "params": {"limit": 100, "before": null}}
```

```json
{
  "v": 2,
  "id": "h-1",
  "ok": true,
  "result": {
    "session_id": "main",
    "messages": [
      {"message_id": "h-1a2b", "role": "user", "text": "Hello", "ts": 1796274001000},
      {"message_id": "h-3c4d", "role": "assistant", "text": "Hi", "ts": 1796274002000}
    ],
    "next_cursor": null
  }
}
```

- `limit` is clamped to 1–500 (default 100). `before` is an opaque cursor from a
  previous `next_cursor`; omit or pass `null` for the latest window.
- `messages` uses the `HistoryMessage` shape: `message_id`, `role`, `text`,
  `ts`, optional `reasoning`, `tools`, `file_edits`, `continued`, and
  `attachments`.
- `chat.history` reads the unified conversation file fresh on every request, so
  turns appended by another surface or written to a shared session folder are
  visible without reconnecting.
- Invalid `limit`/`before` types return `core.bad_request`. An empty
  conversation returns an empty `messages` list and `next_cursor: null`.

**Open item:** payload schemas, replacement semantics, and approval deadlines.

### 10.1 `chat.options` and `chat.options.set` (2.3.0)

`chat.options` returns the active provider/model and the reasoning choices
for the current provider's catalog. Manual model ids (configured but not in
the catalog) are reported as the current model but not listed in `models`.

```json
{
  "v": 2, "id": "o-1", "type": "chat.options", "params": {}
}
```

```json
{
  "v": 2, "id": "o-1", "ok": true,
  "result": {
    "provider": "codex",
    "provider_label": "Codex (ChatGPT sign-in)",
    "model": "gpt-6.3-astra",
    "reasoning_effort": null,
    "effective_reasoning_effort": "low",
    "default_reasoning_effort": "low",
    "supported_efforts": ["low", "medium", "high", "xhigh", "max"],
    "models": [
      {
        "id": "gpt-6.3-astra",
        "label": "GPT-6.3 Astra",
        "context_window": 272000,
        "vision": true,
        "reasoning_efforts": ["low", "medium", "high", "xhigh", "max"],
        "default_reasoning_effort": "low"
      }
    ]
  }
}
```

- `reasoning_effort` is the configured override (`null` when the model
default applies); `effective_reasoning_effort` is what a turn will use
(`reasoning_effort ?? default_reasoning_effort`).
- `chat.options.set` accepts `model` (non-empty string, or `null` to reset to
the provider default) and `reasoning_effort` (`low|medium|high|xhigh|max`,
or `null` to clear). At least one key is required.
- Values are persisted to SoraAgent's config and the provider is rebuilt in
place; the request returns the same snapshot shape as `chat.options` and a
`chat.options.updated` event is published on the `chat` topic.
- Unsupported efforts, models without reasoning support, environment or
command-line overrides, or a model reset with no provider default return
`core.bad_request`; nothing changes.
- `chat.options` requires scope `chat:read`; `chat.options.set` requires
`chat`. Both advertise capability `chat.options`.

### 10.2 `chat.edit` and `chat.message.edited` (2.3.0)

```json
{
  "v": 2, "id": "e-1", "type": "chat.edit",
  "params": {"message_id": "m-1a2b3c4d5e6f7788", "text": "Corrected question"}
}
```

```json
{
  "v": 2, "id": "e-1", "ok": true,
  "result": {"session_id": "main", "turn_id": "turn-…", "message_id": "m-1a2b3c4d5e6f7788"}
}
```

- `chat.edit` targets a stored **user** message by persisted `message_id`.
  The message's text is replaced, every later message is dropped, and a new
  turn is started from the edited history (the user message is not appended
  again).
- While a turn is running the request fails with `chat.busy`.
- Unknown ids, non-user targets, or empty text return `core.bad_request`.
- Before new turn events stream, `chat.message.edited` is published on the
  `chat` topic: `{session_id, message_id, text, ts}`. Clients update the
  target bubble in place and remove everything after it.
- Attachments recorded for that message id in a media sidecar stay attached;
  editing is text-only.
- Editing does not rewrite daily memory already recorded for the old turn.

---

## 11. `sessions` namespace (removed in 2.2.0)

Removed. SoraAgent has one unified conversation, so there is no namespace for
listing or addressing conversations:

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `sessions.list` | request | Removed (2.2.0) | Requests fail with `core.unsupported` |
| `sessions.history` | request | Removed (2.2.0) | Use `chat.history` |
| `sessions.updated` | event | Removed (2.1.0) | Not emitted; adapters publish `chat` topics only |

Adapters do not declare a `sessions` namespace or topic. The legacy
`sessions:read` scope name is still accepted and normalized to `chat:read` for
tokens issued before 2.2.0.

**Open item:** `SessionMeta` is no longer used; `HistoryMessage` is defined
under `chat`.

---

## 12. `memory` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `memory.stats` | request | Stable | Diagnostics and byte counts |
| `memory.search` | request | Experimental | Read-only search; scope `memory:read` |

**Open item:** decide whether `memory.search` ships in v2.0 or later.

---

## 13. `calendar` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `calendar.list` | request | Stable | Read-only; ISO-8601 pass-through |

**Open item:** decide whether date-range filters are added.

---

## 14. `media` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `media.upload` | request | Stable | Base64 payload, idempotency key optional |
| `media.fetch` | request | Stable | Whole file in one frame; `attachment_id` (optional `session_id` ignored) |

**Open item:** size limits, TTL, ownership, and `details.limit_bytes`.

---

## 15. `specialists` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `specialists.list` | request | Stable | |
| `specialists.set_status` | request | Stable | active / paused |
| `specialists.delete` | request | Stable | |
| `specialists.promote` | request | Stable | Clears provisional marker |

**Open item:** rename the record `version` field to avoid confusion with the
protocol version.

---

## 16. `events` namespace

| Method / event | Kind | Status | Notes |
|---|---|---|---|
| `events.subscribe` | request | Stable | `topics`, `filter?`, `since?`; scope `observe` |
| `events.unsubscribe` | request | Stable | `subscription_id` |
| `events.replay` | request | Stable | `topics?`, `since`; scope `observe` |

Rules:

- Subscriptions are read-only and require the `observe` scope.
- Topics are dotted lowercase labels declared by the adapter. The SoraDesk
  bridge declares `chat` (older bridges also declared `sessions`).
- Subscribing to `chat` receives `chat` and every `chat.*` topic. Filters are
  top-level equality matches on the event payload.
- Unknown or undeclared topics are rejected with `core.bad_request`.
- Events fan out as ordinary event frames with two extra fields:
  - `topic`: the routing label the event was published under;
  - `event_seq`: a server-wide sequence independent of the per-connection
    `seq` used by `core.resume`.
- `events.subscribe` returns `subscription_id`, the accepted `topics`, the
  current `last_seq`, and replay counts.
- `since` (and `events.replay`) replays matching events from a bounded in-memory
  log; `truncated` reports a gap.
- Disconnecting or closing a session drops its subscriptions.
- The originating client remains the owner of its turns; adapters exclude it
  when they already deliver the event on its own channel.

## 17. `plugins` namespace and manifests

| Method | Scope | Status | Notes |
|---|---|---|---|
| `plugins.list` | `plugins` | Stable | Registered manifests and enabled state |
| `plugins.health` | `plugins` | Stable | Enabled, signed, and transport readiness |
| `plugins.enable` | `admin` | Stable | Registers declared methods |
| `plugins.disable` | `admin` | Stable | Removes declared methods |

Manifest shape (validated by `PluginManifest` and
`protocol/schema/v2/plugins.json`):

```json
{
  "manifest_version": 1,
  "plugin": "sora-office",
  "namespace": "office",
  "version": "0.1.0",
  "protocol": {"min": 2, "max": 2},
  "transport": {"kind": "unix", "path": "/run/user/501/sora/office.sock"},
  "methods": ["office.open"],
  "events": ["office.changed"],
  "scopes": ["office"],
  "signature": "…"
}
```

Rules:

- Manifests validate against the schema and are signed with HMAC-SHA256 over
  the canonical JSON body (excluding `signature`), using a local trust key.
  An asymmetric scheme can replace HMAC without changing the manifest shape.
- Registration is default-deny: unsigned or badly signed manifests are rejected.
- Reserved namespaces (`core`, `chat`, `sessions`, `memory`, `calendar`,
  `media`, `specialists`, `events`, `plugins`, `diagnostics`) cannot be claimed.
- Namespace, method, and event collisions are rejected.
- Methods must live under the manifest namespace; scopes must be known.
- Plugins run out of process and never import core code. The built-in transport
  is newline-delimited JSON over a Unix socket: `{id, method, params}` and
  `{id, ok, result|error}`.
- Enabling a plugin registers its methods with the declared scopes (or the
  namespace default, for example `office` → `office`). Disabling removes them.
- Manifests are generated and verified with
  `python -m sora_agent.protocol.v2.plugins {generate-key,sign,verify}`.

## 18. `office` namespace

`office.*` is provided by a plugin; no methods are normative in v2.0. A signed
manifest with `namespace: "office"` registers its methods and events when
enabled, and `office` joins the advertised namespaces at that point.

---

## 19. `diagnostics` namespace

Loopback-only operational data. Scope `admin`. Exact methods are an **open item**.

---

## 20. Errors

Error object:

```json
{"code": "chat.busy", "message": "a turn is already running", "retryable": true, "details": {"turn_id": "t-1"}}
```

Rules:

- Codes are dotted and stable.
- Unknown codes MUST be surfaced generically.
- `details` shapes are defined per code.
- v2 adds `retryable` and structured details.

Core error codes are implemented. Product codes and their details schemas are
added by adapters.

---

## 21. Authentication and scopes

| Scope | Grants |
|---|---|
| `chat` | Send turns, approvals, interrupts; manage specialists; upload media |
| `chat:read` | Read conversation history (`chat.history`), calendar (`calendar.list`), and stored media (`media.fetch`); `sessions:read` is a legacy alias normalized to `chat:read` |
| `memory:read` | Memory statistics and search |
| `observe` | Subscribe to events |
| `office` | Office namespaces |
| `plugins` | Plugin lifecycle |
| `update` | Framework and bridge updates |
| `admin` | Diagnostics, token management, configuration |

- A token may carry multiple scopes.
- Out-of-scope requests return `core.unauthorized`.
- Non-loopback connections require TLS and a token.
- `specialists.*` and `media.upload` require `chat`; `calendar.list` and
  `media.fetch` require `chat:read`. Observer-only tokens are rejected for
  these requests.

Expiry and revocation are implemented in the in-memory store. Persistent storage
and rotation remain open.

---

## 22. Limits and flow control

| Limit | Meaning |
|---|---|
| `max_frame_bytes` | Maximum ordinary frame size |
| `max_upload_bytes` | Maximum upload payload |
| `max_fetch_bytes` | Maximum fetched file |
| `max_inflight` | Maximum concurrent requests |
| `replay_window` | Number of events retained for resume |
| `hello_timeout_ms` | Time allowed for `core.hello` |
| `max_outbox` | Maximum queued outbound frames per connection |

- Limits are advertised in `core.hello` and enforced by the server and its
  transports.
- Inbound frames larger than `max_frame_bytes` (measured as UTF-8 bytes) close
  with `1009`. The Unix and WebSocket transports configure their read limits
  from the server's limits; product profiles may lower or raise the per-session
  limit enforced by the server.
- `max_inflight` bounds concurrent requests per connection. Excess requests
  return `core.rate_limited` with `retryable: true`.
- `hello_timeout_ms` closes unauthenticated connections that do not send
  `core.hello` in time with `4408`.
- `replay_window` bounds the per-session events retained by `core.resume`; the
  server replay store also expires idle sessions and caps the number of
  retained sessions.
- `max_outbox` bounds frames waiting to be written on a connection. When the
  outbox is full the server drops the oldest queued event frame (response
  frames are preferred); dropped events remain in the replay window and can be
  recovered with `core.resume` or `events.replay`. A value of `0` disables the
  bound.
- Per-stream flow control (bounded queues with explicit backpressure
  signalling) remains an **open item**.

---

## 23. Streaming, sequencing, and replay

- Each turn has a `turn_id`.
- Each stream has a monotonically increasing `seq`.
- Each stream ends with exactly one terminal event.
- `core.resume` replays missed events from the server-level bounded buffer for
  `session_id`, continuing the session sequence on the resuming connection.
- The resuming connection must be authenticated as the same principal (same
  device token, or loopback trust for the same remote).
- Mutating requests MAY carry `idempotency_key` for safe retries.
- A replay gap (`truncated: true`) forces a full refresh.

Replay buffer bounds and gap signaling are implemented in the v2 core.
Snapshot markers remain open.

---

## 24. Versioning and deprecation

| Change | Version impact |
|---|---|
| New namespace, method, event, field, error code, or capability | Additive — stays v2 |
| Changed frame meaning, removed method, auth change | Breaking — v3 |

Rules:

- Deprecations are announced in `core.hello` and the change log.
- A deprecated method remains for at least one minor release cycle.
- v1 was removed in SoraAgent 0.4.4; no v1 translation remains in the server.

### Compatibility timeline

| SoraAgent version | v1 | v2 |
|---|---|---|
| ≤ 0.4.2 | Supported | Core available |
| 0.4.3 | Deprecated | Default |
| 0.4.4+ | Removed | Only supported protocol |

Spec revisions: 2.0.0 published 2026-12-10 with SoraAgent 0.4.3; 2.1.0 published
2026-12-26 with SoraAgent 0.5.6 (unified conversation, `chat.history`,
`sessions` namespace deprecated); 2.2.0 published 2026-12-26 with SoraAgent
0.5.7 (single-session history file at `~/.sora_agent/session/history.json`,
`sessions` namespace removed); 2.2.1 published 2026-12-27 with SoraAgent 0.5.8
(scope enforcement clarified for `specialists.*`, `calendar.*`, and `media.*`;
`chat.history` invalid-parameter errors documented as `core.bad_request`);
2.2.2 published 2026-12-27 with SoraAgent 0.5.9 (pairing challenge
reuse/expiry/bounds and the `max_outbox` limit); 2.3.0 published 2026-12-30
with SoraAgent 0.6.0 (`chat.options`, `chat.options.set`,
`chat.options.updated`, `chat.edit`, `chat.message.edited`, stable history
`message_id` values).

---

## 25. History of v1

- v1 was deprecated in SoraAgent 0.4.3 and removed in 0.4.4.
- The v1 contract remains available in git history and in the migration guide.

See [v1-to-v2.md](./v1-to-v2.md).

---

## 26. Security considerations

- TLS for every non-loopback transport.
- Owner-only permissions for Unix sockets.
- Scoped tokens with least privilege.
- Signed plugin manifests and a default-deny registry.
- No shell interpolation; commands are fixed and never client-supplied.
- Frame-size and in-flight limits to bound resource use.
- Audit events for pairing, updates, and plugin changes.

---

## 27. Open items after Phase 2

1. Final capability registry and per-namespace minimums.
2. Full JSON Schemas for every frame and fixture.
3. Pairing object schema, token rotation, expiry, and revocation.
4. Phase 2 done: `core.cancel`, `core.resume`, and `core.update` payloads are implemented.
5. Phase 2 done: replay buffer bounds and gap signaling are implemented.
6. Topic grammar for `events.subscribe`.
7. Plugin manifest signature algorithm and trust store.
8. Phase 2 done: generated types live in `protocol/generated/`.
9. Phase 2 done: lazy WebSocket import and dependency tests are in place.
10. v1 shim conformance suite.
11. Resolved: the v2 field is `capabilities`; `features` is accepted as a v1 compatibility alias.

---

## 28. Change log

| Date | Change |
|---|---|
| 2026-12-08 | Phase 0 draft skeleton created |
| 2026-12-09 | Phase 2 core released in SoraAgent 0.4.2; open items updated |
| 2026-12-10 | Published 2.0.0 with SoraAgent 0.4.3; v2 is the SoraDesk default; v1 deprecated |
| 2026-12-10 | v1 removed in SoraAgent 0.4.4; v2 is the only supported protocol |
| 2026-12-30 | Published 2.3.0 with SoraAgent 0.6.0: `chat.options`, `chat.options.set`, `chat.options.updated`, `chat.edit`, `chat.message.edited`, stable history message ids |
