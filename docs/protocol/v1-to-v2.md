# Migrating from Sora Protocol v1 to v2

| Field | Value |
|---|---|
| Status | Published — migration guide for v2.0.0 |
| Source | Frozen v1 contract (removed in SoraAgent 0.4.4; preserved in git history) |
| v1 status | Removed in SoraAgent 0.4.4 after the 0.4.3 deprecation window |
| Target | Sora Protocol v2 (2.0.0) |
| Principle | Clean break with a translation shim, not a v1 superset |
| Spec | [v2.md](./v2.md) |

> **Note (2.2.0):** the `sessions` namespace was removed. The v1
> `sessions.list` and `sessions.history` requests no longer exist in v2; SoraAgent
> has one unified conversation and its transcript is read with `chat.history`.

---

## 1. Mapping principles

1. **v2 is a clean break.** Field names, envelope shape, capability strings, and
   error codes are free to change.
2. **v1 is preserved by a shim.** The shim translates v1 frames to v2 handlers and
   back, so existing clients keep working during deprecation.
3. **No v1 semantics leak into v2.** The shim adapts; the v2 core stays clean.
4. **Additive v2 changes do not bump the major version.** New methods, events,
   fields, features, and error codes stay within v2.
5. **The shim is removed after the deprecation window.**

---

## 2. Envelope mapping

| v1 | v2 | Notes |
|---|---|---|
| `{"v":1,"id","type",...params}` | `{"v":2,"id","type","params":{...}}` | Params move under `params` |
| `{"v":1,"id","ok","result"}` | `{"v":2,"id","ok","result"}` | Same response shape |
| `{"v":1,"id","ok":false,"error"}` | `{"v":2,"id","ok":false,"error"}` | Error object gains `retryable` and structured `details` |
| `{"v":1,"type","event"}` | `{"v":2,"type","event","seq"?}` | Events gain `seq` for streamed types |
| Flat `type` (`chat.send`) | Dotted `type` (`chat.send`) | Namespaces are explicit but names may stay the same |
| No envelope version negotiation | `core.hello` exchanges `min`/`max` | First frame still selects the version |

---

## 3. Lifecycle and authentication mapping

| v1 | v2 |
|---|---|
| First frame `hello` | First frame `core.hello` |
| `hello.device_token` | `core.hello.params.auth.token` |
| `hello.client` | `core.hello.params.client` |
| — | `core.hello.params.protocol: {min, max}` |
| — | `core.hello.params.features: string[]` |
| `hello.result.paired` | `core.hello.result.auth.paired` |
| `hello.result.device_token` | `core.hello.result.auth.token` |
| `hello.result.pairing` | `core.hello.result.auth.pairing` |
| `hello.result.limits` | `core.hello.result.limits` |
| `hello.result.features` | `core.hello.result.features` |
| `hello.result.bridge_version` | `core.hello.result.server.adapter_version` |
| `hello.result.gateway` | `core.hello.result.server` |
| `not_paired` | `core.not_paired` |
| `protocol_mismatch` | `core.protocol_mismatch` |
| `unauthorized` | `core.unauthorized` |
| 10 s hello timeout, close 4408 | Same, advertised in `core.hello.result.limits` |
| Loopback trust | Same policy, expressed as `auth.scopes` |

v2 adds scoped tokens. The shim maps a v1 token to a v2 token with the scopes the
v1 bridge implicitly granted.

---

## 4. Request mapping

| v1 request | v2 request | Notes |
|---|---|---|
| `hello` | `core.hello` | Auth, protocol range, features, limits |
| `ping` | `core.ping` | Same semantics |
| `chat.send` | `chat.send` | Params: `session_id`, `text`, `attachments?` |
| `chat.inject` | `chat.inject` | Optional; currently unsupported by the bridge |
| `turn.interrupt` | `chat.interrupt` | Same params |
| `approve` | `chat.approve` | Same params |
| `deny` | `chat.deny` | Same params |
| `sessions.list` | `sessions.list` | Same paging |
| `sessions.history` | `sessions.history` | Same paging |
| `memory.stats` | `memory.stats` | Same result, typed |
| `calendar.list` | `calendar.list` | Read-only; ISO-8601 pass-through |
| `media.upload` | `media.upload` | Same base64 payload; add `idempotency_key?` |
| `media.fetch` | `media.fetch` | Same whole-file semantics |
| `specialists.list` | `specialists.list` | Rename record `version` in the result type |
| `specialists.set_status` | `specialists.set_status` | Same |
| `specialists.delete` | `specialists.delete` | Same |
| `specialists.promote` | `specialists.promote` | Same |
| `framework.update` | `core.update` | Requires `update` scope |
| `events.subscribe` | `events.subscribe` | Gains `topics`, `filter`, `since` |
| `events.unsubscribe` | `events.unsubscribe` | Gains `subscription_id` |
| — | `core.cancel` | New: cancel a request or turn |
| — | `core.resume` | New: replay after reconnect |
| — | `plugins.*` | New: dynamic manifest lifecycle |
| — | `office.*` | New: reserved product namespace |

---

## 5. Event mapping

| v1 event | v2 event | Notes |
|---|---|---|
| `pairing.approved` | `core.pairing.approved` | Same payload |
| `pairing.denied` | `core.pairing.denied` | Same payload |
| `message` | `chat.message` | Gains `seq` |
| `delta` | `chat.delta` | Gains `seq` |
| `reasoning_delta` | `chat.reasoning.delta` | Gains `seq` |
| `reasoning_end` | `chat.reasoning.end` | Gains `seq` |
| `tool` | `chat.tool` | Gains `seq` |
| `file_edit` | `chat.file_edit` | Gains `seq` |
| `progress` | `chat.progress` | Gains `seq` |
| `approval` | `chat.approval` | Gains `seq` |
| `turn.end` | `chat.turn.end` | Gains `seq`; terminal |
| `session.updated` | `sessions.updated` | Renamed |
| — | `core.error` | New: out-of-band terminal error |
| — | `core.updated` | New: framework update progress |

---

## 6. Error mapping

| v1 code | v2 code |
|---|---|
| `protocol_mismatch` | `core.protocol_mismatch` |
| `unauthorized` | `core.unauthorized` |
| `not_paired` | `core.not_paired` |
| `bad_request` | `core.bad_request` |
| `unsupported` | `core.unsupported` |
| `busy` | `chat.busy` |
| `no_session` | `sessions.not_found` |
| `no_turn` | `chat.no_turn` |
| `no_approval` | `chat.no_approval` |
| `no_attachment` | `media.not_found` |
| `media_gone` | `media.gone` |
| `too_large` | `media.too_large` |
| `rate_limited` | `core.rate_limited` |
| `internal` | `core.internal` |

v2 errors add:

- `retryable: boolean`
- `details: object` with a schema per code
- `request_id` when the failure is tied to a specific request

---

## 7. Close code mapping

| v1 | v2 | Meaning |
|---|---|---|
| `4400` | `4400` | Protocol error or version mismatch |
| `4401` | `4401` | Unauthorized or revoked token |
| `4408` | `4408` | Hello timeout |
| `1009` | `1009` | Frame too large |
| `1011` | `1011` | Internal error |

Close codes are preserved for client compatibility; v2 adds no new codes in the
first release.

---

## 8. Capability and feature mapping

| v1 feature / detection | v2 capability |
|---|---|
| `features: ["specialists"]` | `specialists` |
| `features: ["framework_update"]` | `core.update` |
| `limits.max_fetch_bytes` present | `media.fetch` |
| `limits.max_upload_bytes` present | `media.upload` |
| `events.subscribe` success | `events` |
| — | `chat.streaming` |
| — | `chat.approvals` |
| — | `sessions.history` |
| — | `memory.stats` |
| — | `plugins.manifest` |
| — | `resume` |

v2 uses dotted capability strings and a structured capability map. The shim maps
old flat features to the corresponding v2 capabilities.

---

## 9. Transport mapping

| v1 | v2 |
|---|---|
| WebSocket only | WebSocket, stdio, Unix-domain socket |
| `ws://127.0.0.1:18791` | Same default WebSocket endpoint |
| SSH tunnel → loopback WebSocket | Same, transport-independent |
| Direct IP requires `wss://` | Same |
| Binary frames unused | JSON text on all transports in v2.0 |

The shim only needs to support WebSocket, because v1 clients only use WebSocket.

---

## 10. Breaking changes introduced by v2

1. `v` becomes `2`.
2. Request params move under `params`.
3. Types become dotted namespaces.
4. `hello` becomes `core.hello` with a different result shape.
5. Auth moves under `auth` and becomes scoped.
6. `features` becomes a namespaced capability map.
7. Errors gain `retryable`, `details`, and dotted codes.
8. Events gain `seq` for streamed types.
9. `events.subscribe` requires topics and the `observe` scope.
10. `framework.update` becomes `core.update` and requires the `update` scope.
11. `session.updated` becomes `sessions.updated`.
12. Resume, cancellation, and idempotency become first-class.

---

## 11. Shim behavior

The v1 shim is a server-side adapter that runs alongside v2 handlers:

1. Inspect the first frame’s `v`.
2. If `v` is `1`, enter v1 mode for that connection.
3. Translate each v1 request into the equivalent v2 request:
   - lift top-level params into `params`
   - map `hello` to `core.hello`
   - map feature detection to capabilities
   - grant the scopes v1 implied
4. Dispatch through the v2 registry.
5. Translate v2 results, events, and errors back to v1 shapes:
   - strip `seq`
   - flatten params where v1 expects them
   - map dotted error codes back
6. Never expose v2-only methods or events to a v1 connection.

The shim does not add v2 features to v1 clients, and it is removed in Phase 6.

---

## 12. Migration checklist

- [x] Every v1 request has a v2 mapping.
- [x] Every v1 event has a v2 mapping.
- [x] Every v1 error code has a v2 mapping.
- [x] Close codes are preserved.
- [x] The shim passed the v1 smoke suite unchanged while it existed.
- [x] A v2 client and a v1 client could connect to the same bridge during the deprecation window.
- [x] v1 deprecation was announced in SoraAgent 0.4.3.
- [x] The v1 shim was removed in SoraAgent 0.4.4.
