# Changelog

All notable changes to SoraAgent are documented here.

Versions before 0.2.0 were development builds: they were not tagged or published
as GitHub releases, so the 0.1.x entries below are history rather than
installable tags.

Unreleased work is listed under `[Unreleased]` and renamed to the release
version (with its date) when the tag is cut.

## [0.6.4] - 2027-01-01

### Changed

- **Prompt text is tighter and memory recall is recommended.**
  `SYSTEM_PROMPT`, `CHAT_SYSTEM_PROMPT`, persona guidance, the `AGENT.md`
  primer, tool/memory/untrusted policies, identity/state/clock sections, and
  the specialist, scheduled, memory-consolidation, insight, wake, and judge
  prompts were compressed for token efficiency (about 19% fewer characters)
  with protocol markers, JSON shapes, and safety rules preserved.
  `MEMORY_POLICY` now presents `memory_recall` as optional but recommended
  before answering unless the task is self-contained, noting that daily
  memory stores recent user/assistant messages and long-term memory stores
  consolidated facts, preferences, decisions, and events, while session state
  is only a compact summary.

### Compatibility

- Protocol spec unchanged at 2.3.0; `sora-desktop` bridge stays 0.3.7;
  SoraDesk 0.3.7 compatible.

## [0.6.3] - 2026-12-31

### Fixed

- **State-first context is previous-exchange-only by default.**
  `limits.max_turns` now defaults to 1 (it was 80 in the recommended preset
  and 40 in the legacy and advanced presets, and `ChatHandler` defaulted to
  40), so the model gets only the previous user/assistant exchange plus the
  state document instead of replaying a 40–80-turn window. Older conversation
  stays reachable through `memory_recall` — the daily store keeps a 7-day
  verbatim horizon and dream consolidates the rest into long-term memory —
  with no transcript compression involved. Config version 1 files that still
  carry the old 40/80 defaults are migrated to 1 on load; config version is
  now 2, and an explicit `limits.max_turns` in a version-2 file is honored.
  `--max-turns` and the setup prompt still allow overrides (`0` keeps no cap).

## [0.6.2] - 2026-12-31

### Fixed

- **Memory maintenance reclaims FTS space.** `sora-memory optimize [--vacuum]`
  now runs FTS5 `optimize` on every FTS5 index in the active CortexDB
  (`messages_fts`, `messages_fts_cjk`, `chunks_fts`, `chunks_fts_cjk`, or any
  other FTS5 table) to merge tombstones left by bulk deletes before
  `PRAGMA optimize`, `ANALYZE`, and the optional `VACUUM`. The result reports
  `bytes_before`, `bytes`, and `fts_optimized`. On the VPS memory database
  this shrinks the file from 10.0 MiB to 7.3 MiB immediately after the 0.6.1
  legacy rebuild; the remaining ~5.9 MiB is CortexDB's `change_log` (7-day
  change feed, mostly the legacy deletes), which prunes itself automatically
  and is reclaimed by a later vacuum.

### Compatibility

- Protocol spec unchanged at 2.3.0; `sora-desktop` bridge stays 0.3.7;
  SoraDesk 0.3.7 compatible.

## [0.6.1] - 2026-12-31

### Fixed

- **Dream memory is now real consolidation, not verbatim transfer.** The
  nightly dream previously copied every chat row into CortexDB as `sora_kind:
  verbatim`, built the graph from capitalized tokens (`Hey`, `Whenever`, …),
  merged duplicates by inserting a third row, lost timestamps, and created then
  deleted `dream:link` inferences every run. Dream now sends each pre-filtered
  (and redacted) day transcript to the configured provider/model and stores
  curated, self-contained memories with `observed_at`, `source_days`,
  `last_seen`, and `sora_memory_kind`. A malformed JSON reply gets one repair
  attempt; provider failures keep the daily rows for the next night. The
  heuristic fallback (mock provider or `consolidation_mode=heuristic`) still
  works offline and writes no graph data.
- **Duplicates and conflicts are resolved at write time.** Memory ids are
  content hashes (`mem:<sha256[:16]>`) and exact hits update in place. Near
  duplicates (token Jaccard ≥ `consolidate_merge_jaccard` = 0.65 or
  containment) update the existing row with the richer content, max
  importance, unioned source days/ids/entities/topics, earliest `observed_at`,
  and `last_seen`; within-batch duplicates are folded first. Near matches with
  differing numbers or weekdays write a durable `dream:conflict:<hash>`
  (importance 0.8, `wake_requested=true`, optional wake model) and then
  hard-delete the superseded row. `dream_max_conflicts` caps conflicts per run.
- **Durable kinds.** `preference`, `decision`, and `fact` memories carry
  `durable: true`, no `sora_expires_at`, and never decay or expire; `event`,
  `task`, `note`, and `insight` keep the 90-day TTL and ×0.98/day decay.
- **Recall noise and relevance.** Recall now matches canonical entity names
  and aliases from `graph_list_all` instead of extracting capitalized tokens;
  renders graph facts only for typed predicates (never `co_occurs`), capped at
  `recall_max_graph_facts` (5) with dedupe/redaction; filters lexical
  long-term hits to significant query terms with a single-term retry when the
  sidecar's coverage floor rejects a long question; boosts same-community
  memories and adds at most one two-entity neighbour; uses `observed_at` for
  recency; labels long-term lines with provenance (`[fact · YYYY-MM-DD]`,
  `[insight · inferred]`); records `recall_count`/`last_recalled_at` and a
  `+0.02` importance write-back; and honors `recall_min_score`,
  `recall_graph_facts`, and `recall_community_boost`.
- **Owner principal unification.** Desktop, CLI chat, and Scheduled now share
  `features.memory.owner_id` (default `sora`; env `SORA_MEMORY_OWNER_ID`,
  with `SORA_MEMORY_USER_ID` honored as a legacy fallback). External channel
  principals remain `<channel>:<sender_id>`. `sora-memory recall` and
  `daily-search` accept `--user`.

### Added

- **Graph-native knowledge pipeline.** Consolidation emits canonical typed
  entities and typed relations that are written through CortexDB's native
  memory graph (no `co_occurs`). The dream projects memory↔entity mentions into
  a memory graph, runs deterministic Louvain community detection, persists
  `dream_community` labels on memories, and reports per-community members, top
  entities, and top topics. Candidate two-hop pairs within a community and
  principal (≥2 shared neighbours, not directly connected, capped at
  `dream_max_inference_candidates`) are judged by the model for implied
  insights; accepted items (confidence ≥ 0.6, ≤ `dream_max_insights`,
  deduped/updated by hash) are saved as `kind: "insight"`,
  `origin: "inference"` with source memory ids, confidence, and the normal TTL.
- **Legacy rebuild and migration.** `sora-memory rebuild [--dry-run] [--day
  YYYY-MM-DD ...]` reconstructs legacy verbatim days from CortexDB
  (`source_day`/`source_message_id`, `dream:merge` only when sources are
  missing), consolidates them under `owner_id`, deletes legacy
  verbatim/merge/link rows after their day succeeds, and cleans the legacy
  graph (all `co_occurs` edges plus orphan `entity:*`/`memory:*` nodes not
  referenced by kept memories) with the sidecar stopped under the dream lock
  and pre/post active snapshots. Re-running is idempotent. The first 0.6.1
  nightly dream auto-runs the rebuild when legacy rows are detected and sets
  `legacy_rebuilt: true` in the report.
- **Doctor visibility.** `sora-memory doctor` reports consolidation mode/model,
  counts by `sora_kind`, known principals, graph entity/relation counts,
  embedder state, and a legacy-verbatim warning; `sora doctor`'s memory row
  shows consolidation mode/model and warns when legacy verbatim rows remain.
- **Consolidation configuration:** `SORA_MEMORY_CONSOLIDATION_MODE` (`llm` \|
  `heuristic`), `SORA_MEMORY_DREAM_MODEL`, `SORA_MEMORY_DREAM_MAX_ITEMS` (12),
  `DREAM_MAX_INPUT_CHARS` (24000), `DREAM_MAX_ITEM_CHARS` (600),
  `DREAM_ROW_MAX_CHARS` (4000), `DREAM_MAX_ROWS` (200), `DREAM_MAX_ENTITIES`
  (30), `DREAM_MAX_RELATIONS` (20), `DREAM_MAX_INFERENCE_CANDIDATES` (20),
  `DREAM_MAX_INSIGHTS` (5), `CONSOLIDATE_MERGE_JACCARD` (0.65),
  `RECALL_GRAPH_FACTS`, `RECALL_MAX_GRAPH_FACTS` (5),
  `RECALL_COMMUNITY_BOOST`, `RECALL_MIN_SCORE`, and `DREAM_MAX_UPDATES` raised
  to 600; `DREAM_ROUNDS`, `DREAM_MAX_INFERENCES`, `DREAM_EDGE`,
  `DREAM_MERGE`, and `DREAM_MAX_MERGES` remain accepted as deprecated keys.

### Changed

- **Dream artifacts.** The transient `dream:link` create-then-delete pass is
  removed; cleanup only deletes legacy `dream:link` rows, while rebuild removes
  legacy merge/link rows and the garbage graph. Protocol stays 2.3.0 and the
  `sora-desktop` bridge stays pinned to 0.3.7; SoraDesk 0.3.7 is compatible.

## [0.6.0] - 2026-12-30

### Fixed

- **Responses prompt caching:** `responses_payload()` hoisted every system
  message into `instructions`, including the trailing `## CURRENT TIME` message,
  which reordered messages and invalidated the cached prompt prefix on every
  turn and step. Only leading system messages stay in `instructions`; later
  system messages are sent inline as `developer` items at their original
  position, so the static prefix is byte-identical across turns.
- **Codex OAuth cache misses:** Codex and Responses requests now send
  `prompt_cache_key` derived from the unified session, stable `session-id` /
  `thread-id` headers, and `include: ["reasoning.encrypted_content"]`, and
  replay encrypted reasoning items on the next turn. This stops the usage
  meter from charging full prompt tokens every turn.
- **Reasoning replay:** identity and state provider wrappers preserve
  `provider_items`, and the final turn's reasoning items are persisted on the
  assistant message in the unified session history (never exposed to clients).
- **Usage accounting:** `TokenUsage` gains `cached_tokens` and
  `reasoning_tokens`, parsed from Responses and Chat usage details and shown in
  `/status`, run metrics, and `sora doctor`.
- **Context budget:** `ChatHandler` now counts identity, state, and clock
  prompt text when trimming history and attachments, so a large `USER.md` /
  `SOUL.md` or state document can no longer overflow the context window.
- **Calendar / memory / tools audit:** the 0.6.0 review confirmed window and
  due-time parsing, memory catch-up math, and turn/session lock lifecycle were
  sound; regression coverage was added where behavior was delicate.

### Added

- **`Scheduled` check-in (hidden):** every interval (default 3 hours) SoraAgent
  privately asks itself *"Are there anything you should ask or tell or remind
  the user about?"* with a read-only tool allowlist (`calendar_list`,
  `memory_recall` by default) and stays silent on `NO`. On a clear `YES` it
  composes one message; only that delivered message is appended to the unified
  session (visible in SoraDesk on the next `chat.history` load) and recorded
  once to daily memory. Hidden prompts, answers, tool output, and drafts never
  reach history, memory, event streams, or logs.
  - Config: `features.scheduled` (`enabled`, `interval_hours`, `tools`);
    `sora setup` asks about it (Recommended Setup offers it on).
  - Env: `SORA_SCHEDULED`, `SORA_SCHEDULED_INTERVAL_HOURS`.
  - CLI: `sora scheduled status` and `sora scheduled run-now [--dry-run]`;
    `sora doctor` shows interval, next run, and last outcome.
  - State: `~/.sora_agent/scheduled/state.json` (atomic, cross-process tick
    lock, one catch-up run after downtime, recent-notification dedupe).
  - Hosts: the gateway daemon thread and the SoraDesk bridge start the
    scheduler; gateway deliveries go to the last active chat.
- **Live reasoning effort:** `provider.reasoning_effort`
  (`low|medium|high|xhigh|max`) with `SORA_REASONING_EFFORT`, model-catalog
  reasoning metadata (per-model choices and defaults), and a new `/reasoning`
  chat command in terminal chat and every connected channel:
  `/reasoning` shows the current model/effort/choices,
  `/reasoning <level>` persists and applies a new effort, and
  `/reasoning default` clears the override. `sora doctor` shows configured vs
  model-default effort.
- **Live provider resolver:** `ProviderResolver` watches `config.json` and
  `secrets.env` and rebuilds the provider (and its wrapped identity/state/
  clock layers) when they change, so edits from `/reasoning` or the SoraDesk
  selector apply to running CLI, gateway, and bridge handlers without a restart.
- **Stable message ids:** unified session history entries now carry a
  persisted `message_id` (`m-...`; deterministic ids for legacy entries),
  returned by `chat.history` and used for message editing.

### Changed

- **Protocol 2.3.0 (additive):** adds `chat.options`, `chat.options.set`,
  `chat.edit`, the `chat.options.updated` / `chat.message.edited` events, and
  the `chat.options` / `chat.edit` capabilities, plus stable message ids in
  history. Frame version remains `2`.
- **Performance:** OpenAI Chat/Responses and Codex providers cache their HTTP
  clients across turns; the unified session store skips reparsing
  `history.json` until its mtime or size changes; chat context budgeting moved
  to `channels/context_budget.py`. `dev/microbench.py` reports CLI import time,
  a mock turn, session load/append, and payload build timings.
- **SoraDesk bridge pin:** the bundled/installer bridge version is now
  `0.3.7` (matching SoraDesk v0.3.7 and protocol 2.3.0).

## [0.5.13] - 2026-12-28

### Fixed

- **Codex OAuth scopes:** the authorize URL now requests the scopes the Codex
  client accepts (`openid profile email offline_access api.connectors.read
  api.connectors.invoke`) instead of an invalid bare `api` scope, which made
  OpenAI return `invalid_scope` after approving sign-in. The authorize request
  also sends `originator=codex_cli_rs`.

### Added

- **Device-code Codex sign-in:** `sora login codex --device` (alias
  `--device-auth`) prints `https://auth.openai.com/codex/device` and a one-time
  code, polls the device authorization endpoint until the code is approved, and
  exchanges the returned authorization code with the device redirect URI. On
  SSH sessions and headless Linux hosts, plain `sora login codex` selects this
  flow automatically; `sora setup` offers device, local browser, and pasted
  callback methods and defaults to device on headless hosts.

## [0.5.12] - 2026-12-28

### Added

- **Headless Codex sign-in (`--paste`):** `sora login codex --paste` completes
  the browser PKCE flow without binding a localhost listener: it prints the
  authorize URL, then reads the `http://localhost:1455/auth/callback?code=...&state=...`
  URL pasted from a browser on another machine (for example a VPS or SSH host).
  The callback `state` is verified, OAuth errors are surfaced, and the code is
  exchanged from the remote host. `sora setup` asks which method to use and
  defaults to paste on a headless Linux host; the regular browser flow now
  suggests `--paste` or an SSH port forward when the browser cannot launch.

## [0.5.11] - 2026-12-28

### Added

- **OpenAI model catalog refresh:** added the current GPT-6.3 / 6.2 / 6.1 / 6
  series, GPT-5.6 Sol/Terra/Luna, GPT-5.4 Pro, the GPT-5.3 / 5.2 / 5.1 / 5
  Codex models, GPT-5/mini/nano, and GPT-4.1 mini/nano. Defaults stay
  `gpt-5.4-mini`, `deepseek-flash`, and `qwen3.7-plus`; setup still accepts a
  manual model id through **Other**, and `sora config set provider.model`
  accepts any id. Unlisted ids use Chat Completions.
- **OpenAI Responses API path:** models whose catalog entry requires the
  Responses API (`gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`,
  `gpt-6.1-sol`, `gpt-5.6-sol`/`-terra`/`-luna`, `gpt-5.4-pro`, and the Codex
  models) now use a dedicated Responses provider with streaming text,
  function-call assembly, and usage accounting. No sampling temperature is
  sent on that path.
- **DeepSeek vision:** `deepseek-flash` now auto-selects as the attachment
  vision model, matching its native image input support.
- **Qwen catalog:** added `qwen4-max` and `qwen4-35b-a3b`; retained the
  current `qwen3.8-flash`, `qwen3.7-plus`, and `qwen3.8-omni-flash` entries.
- **Catalog capability metadata:** `ModelInfo` now records image input and the
  API surface (`chat` or `responses`), used by provider routing, vision
  selection, and memory wake.
- **Codex OAuth provider:** new `codex` provider (alias `codex-oauth`, label
  "Codex (ChatGPT sign-in)") backed by the ChatGPT Codex Responses endpoint.
  SoraAgent owns the sign-in flow: `sora login codex` runs a browser PKCE flow
  against `auth.openai.com` and stores tokens in `~/.sora_agent/oauth/codex.json`
  (mode `0600`, atomic writes; auto-refresh, forced refresh and one retry after
  a 401); `sora logout codex` removes them and `sora login codex --no-browser`
  prints the URL. The catalog covers `gpt-6.3-astra` (default), `gpt-6.2-astra`,
  `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6-astra`, `gpt-6-sol`,
  `gpt-6-luna`, and `gpt-5.6-sol`/`-terra`/`-luna` with 272k/500k context
  windows and vision; manual ids work through `SORA_CODEX_MODEL` or setup.
- **Codex vision and memory wake:** with `codex` as the main provider, image
  attachments use `CodexVisionDescriber` (Responses input image parts) and the
  memory wake reviewer uses `ProviderWakeGate`, both through the Codex OAuth
  sign-in; `SORA_VISION_MODEL` / `SORA_MEMORY_WAKE_MODEL` select another Codex
  model.
- **CLI integration:** setup offers the Codex provider and runs sign-in instead
  of asking for an API key; `sora login` / `sora logout` commands; `sora
  doctor` shows the signed-in account, plan, and token state; setup review
  shows OAuth status; `sora set-key` points Codex users at `sora login codex`.

### Fixed

- **Web search rate limiting:** `web_search` now retries DuckDuckGo through the
  lite endpoint when the HTML endpoint returns a challenge (HTTP 202), falls
  through to a configured custom/Tavily/Brave/SearXNG backend when DuckDuckGo
  stays blocked (noting which provider answered), and caches successful
  results in memory for five minutes (up to 128 queries). Added a first-class
  `searxng` provider (`SORA_SEARXNG_URL`, `features.web_search.searxng_url`, a
  setup wizard option, and `sora doctor` reporting) for a self-hosted SearXNG
  instance with the JSON API enabled.

### Removed

- Retired/non-current catalog entries: DeepSeek `deepseek-chat`,
  `deepseek-reasoner`, and `deepseek-v4-flash`; Qwen `qwen3.8-max`,
  `qwen3-coder-plus`, `qwen3-vl-plus`, `qwen3-max`, `qwen-plus`, and
  `qwen-turbo`; bare `gpt-5.6` (replaced by Sol/Terra/Luna).

### Changed

- `SORADESK_BRIDGE_VERSION` is now `0.3.6`, matching SoraDesk 0.3.6 (Markdown
  rendering in chat); `sora update` refreshes an older installed `sora-desktop`
  bridge to that version.
- For OpenAI API-key models, memory wake is skipped when the selected model
  requires the Responses API (set `SORA_MEMORY_WAKE_MODEL` to a chat-completions
  model to keep it enabled) and automatic vision selection only uses
  image-capable Chat Completions models. The `codex` provider serves both via
  its OAuth Responses path.
- Documentation: described Responses-routed models, manual model ids, current
  model lists, the Codex OAuth provider and commands, Qwen regional base URLs,
  and the limitation that `azure` is a base-URL-only alias without Azure
  `api-version`/`api-key` handling.

### Security

- Codex OAuth tokens are stored only in `~/.sora_agent/oauth/codex.json`
  (`0600`, atomic writes), refreshed under a file lock, never written to
  `config.json`/`secrets.env`, and never logged; `sora doctor` shows the
  account and plan without exposing token values.

## [0.5.10] - 2026-12-27

### Fixed

- **Bridge stays in sync on update:** `sora update` now checks for an installed
  `sora-desktop` bridge in the same environment and upgrades it to the pinned
  `SORADESK_BRIDGE_VERSION` when it is older. Previously SoraAgent updates left
  an old bridge (for example 0.3.0 from a 0.5.3-era install) running, which made
  SoraDesk report `history: unknown request type: chat.history` because the
  bridge predates that request.

### Changed

- `SORADESK_BRIDGE_VERSION` is now `0.3.5`, matching SoraDesk 0.3.5, whose
  bridge also upgrades non-editable installs during `sora-desktop update`.

## [0.5.9] - 2026-12-27

### Changed

- **Protocol (spec 2.2.2):** a repeated `core.hello` reuses its live
  pairing challenge instead of issuing a new code; `TokenStore` prunes expired
  challenges, bounds the pending table (`max_pending=64`), and releases the
  pending challenge when a session closes. Added `Limits.max_outbox` (default
  1024) to bound `Session.outbox` (oldest queued event frame dropped first,
  `dropped_frames` reported), and `close_session` removes canceller entries
  owned by the session (`unregister_canceller` added). Schema, generated
  types, and protocol docs updated.
- **Webhook JWT verification:** Teams and Google Chat webhook tokens must now
  include an `exp` claim; tokens without expiry are rejected.
- **Installer:** the standalone Python fallback now downloads a pinned `uv`
  release archive (0.14.0) from GitHub and verifies its SHA-256 before
  unpacking instead of executing the remote `uv` installer script. The shell
  installer is shellcheck-clean.
- **CI:** adds pyright (Python 3.12), `dev/check_versions.py` metadata checks,
  and `shellcheck install.sh`.
- **Refactor:** `sora_agent/cli/setup.py` and `sora_agent/identity.py` are now
  packages (`sora_agent/cli/setup/`, `sora_agent/identity/`) with re-exporting
  `__init__.py` modules; all previous module and package attributes remain
  importable.


## [0.5.8] - 2026-12-27

### Fixed

- **Migration safety:** first-run legacy migration archives only recognized
  legacy session files. Unrelated files and subdirectories in
  `paths.session_root` or the legacy folder are left untouched, and a legacy
  directory is removed only when it is empty.
- **Protocol scopes:** `specialists.*` and `media.upload` now require the
  `chat` scope, and `calendar.list` / `media.fetch` require `chat:read`.
  Previously any authenticated session (including observe-only companion
  tokens) could call these endpoints.
- **Reset handling:** `/reset` during a failing turn no longer restores the
  pre-reset user message. The reset check and history append now share one
  lock, and concurrent `ChatHandler.handle()` calls are serialized by a turn
  lock.
- **History store:** write failures now propagate instead of only logging;
  `save([])` empties the history file instead of leaving the old record in
  place.
- **Protocol docs:** `chat.history` invalid-parameter errors are documented as
  `core.bad_request`, matching the implementation, and the scope
  requirements for `specialists.*`, `calendar.*`, and `media.*` are listed.

## [0.5.7] - 2026-12-26

### Changed

- **Single-session history file:** the unified conversation now lives in a
  dedicated `~/.sora_agent/session/` folder as `history.json` (version 2 record
  with `session_id: "main"` and per-message UTC timestamps). Point
  `paths.session_root` or `SORA_SESSION_ROOT` at a shared folder to carry the
  same conversation across machines. Legacy `sessions/<hash>.json` files are
  migrated (newest `desktop:` session preferred) and archived under
  `session/archive/`; `SORA_SESSIONS_ROOT` is still read as a fallback.
- **History retention cap:** `limits.max_history_messages` (default 500,
  clamped to 1–5000) bounds the history file. It is config-file only — setup
  does not prompt for it — and is independent of `limits.max_turns`.
- **`sessions.*` removed:** the protocol server no longer registers
  `sessions.list` or `sessions.history` (requests fail with
  `core.unsupported`), bridges no longer get a `sessions` scope or namespace,
  and the unused `no_session` error mapping is gone. `sessions:read` tokens are
  still normalized to `chat:read`.
- **Sora Protocol v2 spec 2.2.0:** documents the single-session history file,
  the retention cap, and the removal of the `sessions` namespace.
- **Setup and doctor:** the conversation-history directory prompt and doctor
  report use the new `~/.sora_agent/session` location; setup pins the SoraDesk
  bridge at 0.3.3.

### Fixed

- **Dream consolidation:** CortexDB `memory_save` payloads now send the
  supported `ttl_seconds` field instead of a top-level `expires_at` (rejected
  with HTTP 400), so daily transfers, merged records, and conflict records work
  against the real sidecar with the default TTL. CortexDB 4xx validation errors
  no longer delete daily rows through the second-night forget path, daily-only
  fallbacks report the backend error, and a stale or unverified `cortexdb-grpc`
  binary is re-downloaded when auto-download is enabled.
- **Dream lifecycle and backups:** lifecycle passes now list the full store
  instead of only the `dream_max_memories` window; capped decay/mark passes
  rotate by last-run time and expiries run earliest-first so memories are no
  longer starved. Memory snapshots fall back to plain `.db` files when zstd
  support is unavailable (restore handles both formats), so dreaming and daily
  consolidation work on Python 3.11–3.13 without `zstandard`.

## [0.5.6] - 2026-12-26

### Changed

- **Unified conversation:** SoraAgent now keeps one persistent conversation
  shared by `sora chat`, the gateway channels, and the SoraDesk bridge. The
  session key is the constant `desktop:main`; `sora run` stays stateless.
  Channel auth (`allow_from`), reply routing, and sender principals are
  unchanged.
- **Migration:** on first start with persistence enabled, the newest legacy
  session (preferring the newest `desktop:` session) is promoted to the unified
  conversation; other legacy session files are moved to `sessions/archive/`
  (never deleted). Daily memory rows are rewritten to the unified session and
  the migrated state document is seeded when present.
- **Conversation history and state:** `/reset` clears the unified conversation;
  one state document, one todo list, and one turn lock are shared across all
  surfaces. The conversation rate limit is global (20 turns/minute).
- **Sora Protocol v2 spec 2.1.0:** adds `chat.history` (scope `chat:read`),
  makes `chat.send` ignore client-supplied `session_id`, deprecates the
  `sessions` namespace (`sessions.list`/`sessions.history` shims remain in the
  SoraDesk bridge; `sessions.updated` is no longer emitted), and normalizes the
  legacy `sessions:read` scope to `chat:read`. Protocol frame version stays 2.
- **Setup and doctor:** wording now describes conversation history; setup pins
  the SoraDesk bridge at 0.3.2.
- `features.sessions`, `paths.sessions_root`, `SORA_SESSIONS`, and
  `SORA_SESSIONS_ROOT` keep their names for compatibility.

## [0.5.5] - 2026-12-23

### Fixed

- **Installers:** `install.ps1` accepts the documented `-NoSetup`, `-NoDeps`,
  `-WithBridge`, and `-NoBridge` switches; `install.sh` reuses a provisioned
  standalone Python/venv on re-runs (including `--no-deps`), recognizes
  `.sora-agent-runtime` during uninstall, probes matching pip/venv packages on
  dnf/yum, backs up non-managed wrappers instead of overwriting them, removes
  setup-created `sora-desktop` wrappers, avoids truncating rc files with an
  unmatched marker, and skips the CLI probe for core-only installs.
- **Setup and providers:** switching providers resets the model and context
  window to the new provider's defaults; the `custom` provider uses
  `SORA_CUSTOM_API_KEY` and never borrows `OPENAI_API_KEY`; Advanced Setup
  includes the core tool pack section; numeric prompts enforce their upper
  bounds; the post-setup gateway command is valid; provider kinds are
  validated; and invalid UTF-8 config/secrets raise `SettingsError`.
- **Doctor and bridge:** channel warnings follow the active channel, the
  memory probe no longer downloads/starts the CortexDB sidecar, and bridge
  version detection queries the discovered command instead of stale metadata.
- **Memory:** `features.memory.sidecar=false` selects daily-only mode without
  starting the sidecar; `features.memory.backup=false` suppresses dream/daily
  backups; gateway and chat agree on daily-only mode; parallel recall keeps its
  session/principal context; and the daily LIKE fallback keeps session filters
  parenthesized.
- **Runtime safety:** a stopped or denied tool call prevents later calls in
  the same turn from executing; `patch` refuses truncated or non-UTF-8 files
  instead of corrupting them; specialists no longer inherit calendar tools or
  parent identity/clock wrappers, and their manifest approval policy is
  applied; the edit gate no longer treats generic `I'm`/`state:` phrases as
  explicit identity/state requests; and hidden core tools must be loaded
  through `find_tools` before execution.
- **Channels:** Telegram retries plain text when markup is rejected, approval
  prompts preserve channel routing metadata, and iMessage downloads attachments
  when `download_attachments` is enabled.
- **Protocol v2:** `core.resume` replays events across reconnects with session
  ownership checks, `core.cancel` enforces session/principal ownership, and
  advertised frame/inflight/hello limits are enforced.
- **Updater:** GitHub API failures are reported instead of falling back to
  `main`; `--check` compares explicit tags; checkout updates honor `--repo`.
- The SoraDesk bridge pin is 0.3.1, matching the current SoraDesk release.

## [0.5.4] - 2026-12-15

### Fixed

- The macOS/Linux one-line installer now provisions Python 3.11+ correctly on
  distributions whose default `python3` is older than 3.11. `dnf`/`yum` selects
  versioned AppStream packages such as `python3.12`, `apt-get` refreshes its
  package index before probing, and `zypper` probes versioned packages. When
  the system repositories still only ship an older Python (for example Oracle
  Linux 9 without AppStream Python or Ubuntu 22.04), the installer falls back
  to a managed standalone Python build through `uv` under the install root.
- The Windows installer no longer runs `winget` when `SORA_PYTHON` is set, and
  `Find-Python` checks the standard per-user and machine-wide Python install
  directories after a winget install.
- Fixed the `get-pip` bootstrap `mktemp` template so it is unique on macOS/BSD.
- Updated the installer notes and website mirrors for the standalone Python
  fallback.

## [0.5.3] - 2026-12-14

### Changed

- The one-line installers now detect and install missing system prerequisites
  before installing SoraAgent: `curl`/`wget`, `tar`, and Python 3.11+ through
  apt, dnf/yum, pacman, zypper, apk, or brew, and Python plus pip through winget
  on Windows. Windows also runs `ensurepip` when the interpreter lacks pip.
  Pass `--no-deps` / `-NoDeps` or set `SORA_NO_DEPS=1` to manage prerequisites
  yourself.

## [0.5.2] - 2026-12-11

### Fixed

- Cleared all pyright diagnostics across `sora_agent`, `tests`, and `bench`.
  The fixes are typing-only: rename a shadowed local in `execute_code`, initialize
  the dream save error before its retry loop, align the Teams transport protocol
  with its implementation, narrow test unions, and declare test-server
  attributes. No runtime behavior changed.
- `sora update` uses the explicit safe tar branch instead of an untyped keyword
  spread.

### Changed

- `pyrightconfig.json` now includes `bench` and adds the repository root to
  `extraPaths`, so the benchmark script resolves the local package.

## [0.5.1] - 2026-12-11

### Fixed

- `sora update` extracts archives with the `data` tar filter on Python 3.11.4+.
  This applies the standard safe-extraction policy and removes the Python 3.14
  `tarfile` deprecation warning; path and link checks still run first.

### Changed

- Typer callbacks use PEP 604 unions (`str | None`) directly now that Python 3.11
  is the floor. This is an internal cleanup with no behavior change.

## [0.5.0] - 2026-12-11

### Changed

- **Python 3.11 or newer is now required.** Python 3.10 reached end of life;
  the async channel runtimes, the v2 protocol session, and the SoraDesk bridge
  rely on 3.11 behavior. The installers, `pyproject.toml`, `pyrightconfig.json`,
  and docs now enforce 3.11, and `python3.10` is no longer considered a usable
  interpreter. The SoraDesk bridge now requires `>=3.11` as well.
- **Delegation runs in parallel by default.** `delegate_task` executes up to four
  goals concurrently, preserves result order, isolates per-goal errors, and
  falls back to sequential execution when approval is `ask`. Configure with
  `delegation.parallel` and `delegation.max_parallel` (1–4).
- **Recall merges sources by reciprocal rank fusion.** RRF across daily,
  long-term, and graph results replaces per-source max-normalization, so a
  single weak hit can no longer be promoted to relevance 1.0.
  `recall_fusion = "normalized"` restores the 0.4.x ordering.
- **Recall is a soft tool, not an automatic step.** `memory_recall` remains
  visible and the prompt explains when it is worth calling, but the runtime no
  longer injects a recall before every run. Self-contained tasks skip
  retrieval, and tool results are still awaited before the next model turn.
- **The static prompt is cache-stable and smaller.** One `static_prompt()`
  builder fixes the section order, removes duplicated tool-discovery, memory,
  and untrusted-content rules, and cuts the static prefix from 2,134 to 1,908
  characters (~11%). Discovered tools are appended, never re-sorted mid-turn.
- **Read-only tools in one turn may run concurrently.** `read_file`,
  `search_files`, `web_search`, `web_extract`, `find_tools`, `memory_recall`,
  `calendar_list`, and specialist `recall_daily` execute in a bounded pool;
  consequential calls and approval-gated tools stay sequential. Disable with
  `RunSpec.parallel_read_only=False`.
- **Daily memory databases upgrade in place** to schema v3 on first open (FTS
  rebuild, trigram index, `user_id` column) with no manual migration.
- Backup and sidecar checksums use `hashlib.file_digest` instead of manual chunk
  loops.

### Added

- GitHub Actions CI on Python 3.11, 3.12, 3.13, and 3.14, running `ruff` and the
  full test suite.
- Memory settings: `recall_daily_days` (7), `recall_fusion`, `recall_cache_ttl`
  (300 s), `recall_rerank`, and `dream_merge_jaccard` (0.92), with matching
  `SORA_MEMORY_*` variables.
- A trigram FTS index for substring and CJK daily search, plus `mmap_size`,
  `synchronous=NORMAL`, and `temp_store=MEMORY` pragmas on daily databases.
- `sora doctor` prints a prompt-size table (per section and total).
- `sora-memory doctor` reports fusion mode, hint-cache TTL, rerank, and the last
  recall's latency, per-source hit counts, duplicate count, and redaction count.
- `sora delegate run <id> "<goal>"`; specialist manifests accept `tags` and
  `examples` for routing; specialist runners expose `on_event` and `last_run`.
- Dream merges near-duplicate memories by token Jaccard, not only exact matches.

### Fixed

- `delegate_task` advertised parallel execution but ran goals sequentially.
- `ChannelManager` leaked one `asyncio.Lock` per session key; locks are now
  refcounted and removed when the last waiter leaves.
- `UnavailableSpecialistRunner` did not match the `SpecialistRunner` signature.
- Specialist creation wrote the manifest twice, and auto-created packs could
  grant write tools; auto-create is read-only and `files` is opt-in.
- Daily memory search failures were swallowed silently; they are logged with the
  source and exception.
- Specialist discovery rescanned the filesystem on every scheduler tick; it is
  now cached by root mtime and TTL.
- The first `rate_limited` warning was never emitted on a fresh host because of
  a zero monotonic-clock sentinel.

### Performance

- `Tool.schema` and argument validation are memoized per tool; tool-search
  documents are cached.
- Daily store opens skip DDL via a schema-version gate, reuse search expressions
  across the day window, and search four or more day files in a bounded pool.
- Recall computes `graph_hints` once per call and caches hints per
  `(query, user)`; near-duplicate suppression runs before ranking.
- The CortexDB client uses pooled keep-alive connections instead of one
  connection and a global lock per request, caches `health()` for 30 s and
  `info()` for 5 minutes, and retries idempotent calls once.
- Delegation caches providers, scoped registries, and specialist manifest reads
  per store.

## [0.4.8] - 2026-12-11

### Changed

- **Python 3.10 or newer is now required.** Python 3.9 is end-of-life, and the
  async channel runtimes, the v2 protocol session, and the SoraDesk bridge
  create `asyncio` primitives that only bind correctly on 3.10+. The
  installers, `pyproject.toml`, and docs now enforce 3.10; the one-line
  installer reports the requirement and picks the newest interpreter it finds.
- The installers no longer consider `python3.9` a usable interpreter.

## [0.4.7] - 2026-12-11

### Fixed

- **Channel selection stores the canonical kind.** `prompts.select` expects
  `(title, value)` tuples, but the wizard passed `(kind, label)`, so choosing
  the SoraDesk entry saved `"Desktop app (SoraDesk)"` as `channel.kind`. The
  gateway then tried to import `sora_agent.channels.desktop app (soradesk)`.
  Setup now passes `(label, kind)`, which also fixes multi-word channels such
  as WhatsApp, Microsoft Teams, Google Chat, and Feishu / Lark.
- `ChannelSettings` normalizes a stored display label back to its canonical
  kind on load, so configs written by earlier builds heal without re-running
  setup.

### Added

- `sora_agent.channel_kinds` is the single source of truth for channel kinds
  and labels, shared by setup, settings, and the gateway.

## [0.4.6] - 2026-12-11

### Fixed

- **`sora` starts on Python 3.9 again.** Typer resolves command
  annotations with `typing.get_type_hints()` at runtime, where PEP 604
  unions (`str | None`) raise `TypeError` before Python 3.10. The `update`
  command and the `todo_list` tool schema now use `Optional[...]`, so fresh
  3.9 installs no longer crash before setup. The tool-schema builder also
  uses `get_type_hints()`, so the planning tools keep correct array types
  on 3.9.
- Added a regression test that rejects PEP 604 unions in Typer command
  callbacks.

## [0.4.5] - 2026-12-11

### Added

- Both setup paths (**Recommended** and **Advanced**) now include a SoraDesk
  bridge step. It detects the installed bridge, offers to upgrade it to the
  matching 0.3.0 release, installs it from the pinned SoraDesk tag (git, with an
  archive fallback), links `sora-desktop` into `~/.local/bin`, and starts it.
- The one-line installers accept `--with-bridge` and `--no-bridge`, and the
  `SORA_BRIDGE=install|start|skip` environment variable, to pre-answer the
  bridge step.
- The setup review and next-steps screens show the bridge version and state.

### Changed

- The bridge is offered independently of the chat channel, so SoraDesk works
  alongside Telegram or any other channel.

## [0.4.4] - 2026-12-10

### Removed

- The v1 bridge protocol. `sora_agent.protocol` no longer ships the v1 frame
  builder/parser, error constants, or loopback auth helpers; the shared
  registry, value helpers, and version constants remain. `PROTOCOL_VERSION` is
  now `2`, and `SUPPORTED_VERSIONS` contains only v2.
- SoraDesk's v1 wire path and the v1-only bridge observer. SoraDesk 0.3.0 speaks
  Sora Protocol v2 only, and the bridge no longer accepts v1 frames.
- The v1 reference mock gateway and its 69-check conformance suite.

Sora Protocol v2 remains published at
[`docs/protocol/v2.md`](docs/protocol/v2.md). The
[`v1-to-v2.md`](docs/protocol/v1-to-v2.md) guide is kept for historical
migrations.

## [0.4.3] - 2026-12-10

Sora Protocol v2 is now the published contract. SoraDesk defaults to it, and the
canonical specification and migration guide live in [`docs/protocol/`](docs/protocol/).

### Added

- General `events.subscribe`, `events.unsubscribe`, and `events.replay` in the
  v2 core. Adapters declare topics; subscribers need the `observe` scope; events
  carry `topic` and a server-wide `event_seq`, and a bounded log supports
  `since` replay.
- Signed plugin manifests for the v2 `plugins` namespace: HMAC-SHA256 over
  canonical JSON with a local trust key, default-deny registration, reserved
  namespace and collision checks, allowlisted scopes, and an out-of-process
  newline-delimited JSON Unix-socket transport. `office.*` is the first
  plugin-provided namespace.
- Product profiles in `core.hello`: per-product scope caps and limit overrides,
  selected by `client.product`.
- Manifest tooling: `python -m sora_agent.protocol.v2.plugins` can generate a
  trust key and sign or verify manifests.
- JSON Schemas and generated types for the `events` and `plugins` namespaces.
- Canonical [`docs/protocol/v2.md`](docs/protocol/v2.md) and
  [`docs/protocol/v1-to-v2.md`](docs/protocol/v1-to-v2.md).

### Deprecated

- The v1 bridge protocol (`sora_agent.protocol`, and the v1 path in the SoraDesk
  bridge) is deprecated as of 0.4.3. It remained supported through 0.4.x for
  compatibility and was removed in **0.4.4**. New integrations use Sora Protocol
  v2.

## [0.4.2] - 2026-12-09

### Added

- Sora Protocol v2 core under `sora_agent.protocol.v2`: a dotted envelope with
  `params` and `seq`, a transport-agnostic `ProtocolServer`, capability and
  version negotiation, scoped device tokens and pairing, bounded event replay,
  and the `core.hello`, `core.ping`, `core.cancel`, `core.resume`, and
  `core.update` handlers.
- WebSocket, stdio, and Unix-domain socket transports over one dispatcher.
  WebSocket support is an optional extra (`sora-agent[protocol-websocket]`); the
  core and the local transports remain standard-library only.
- JSON Schemas, golden fixtures, and generated TypeScript, Rust, and Python
  types for the v2 core, plus cross-language conformance checks.

### Changed

- The SoraDesk bridge now imports the protocol core from `sora_agent.protocol`;
  `bridge/sora_desktop/protocol.py` remains a compatibility shim.
- v1 remains frozen and supported. v2 is available for adapters while product
  migration continues.

## [0.4.1] - 2026-12-03

### Added

- Every system prompt now includes a small framework primer loaded from
  `sora_agent/AGENT.md`. It tells the model that `USER.md` is the only home for
  durable user facts, that long-term memory differs from the short-term
  verbatim daily store, and that hidden tools are reached through `find_tools`.
  The primer is cached, fail-open, and shipped in the wheel.

## [0.4.0] - 2026-11-19

### Added

- The setup wizard now offers all ten chat channels plus **Desktop app
  (SoraDesk)** in both Recommended and Advanced flows. Non-Telegram channels
  prompt for their required credentials; Desktop starts `sora-desktop` when it
  is installed and points the user at `ws://127.0.0.1:18791`.
- Channel credentials saved during setup are consumed by the Discord, Slack,
  WhatsApp, Teams, Signal, Google Chat, Matrix, Feishu/Lark, and iMessage
  config builders.
- `sora-gateway` explains that the desktop channel is served by the SoraDesk
  bridge instead of trying to load a missing channel plugin.
- `sora doctor` reports the selected channel and its credential status.

## [0.3.2] - 2026-11-18

### Fixed

- The Windows one-line installer now parses under PowerShell: `$InstallDir:` in a
  double-quoted message was interpreted as a scoped variable and made every run
  fail before installation started. The `irm ... | iex` one-liner is tested with
  PowerShell 7.7 and remains PowerShell 5.1-compatible.

## [0.3.1] - 2026-11-17

### Fixed

- The daily LIKE fallback now uses OR semantics and ranks by the number of
  matched tokens instead of requiring every token as a substring. CJK and
  mixed-language queries no longer miss otherwise matching messages.

## [0.3.0] - 2026-11-17

### Added

- Session state is now wired into `sora chat`, `sora-gateway`, and the SoraDesk
  bridge. Each conversation gets a stable hashed state id; the default root is
  `~/.sora_agent/state`.
- `features.state`, `paths.state_root`, `SORA_STATE`, and `SORA_STATE_ROOT`.
- `sora doctor` reports the state root and whether state is enabled.

### Fixed

- The recall renderer is clamped below the configured tool-result cap instead
  of producing 6000 characters that the tool layer later truncates to 4000.
  `sora doctor` now reports when the sidecar has no embedder.
- Recall now fuses daily and long-term hits by normalized relevance, recency,
  and importance; the old fixed half-daily/half-long-term quota is gone.
  Duplicate content is collapsed, graph facts get a small reserved budget, and
  rendering follows the ranked order so daily messages cannot truncate the
  long-term section away.
- Dream decay now applies to every memory once per UTC day, including records
  that have completed their dream rounds; the old sub-0.01 skip that froze
  importance at 0.49 is gone.
- Transferred memories receive `expires_at` from `SORA_MEMORY_TTL_DAYS`
  (default 90; `0` disables). Expiry also retroactively applies to old records
  that carry `source_day`. Expired records are excluded from marking, avoiding
  the previous delete-then-update 404.
- Dream merge and conflict records are now durable. Sources are marked
  superseded, the canonical merge/conflict record is retained, and cleanup no
  longer deletes the only surviving record. Dedupe and conflict detection are
  scoped by principal so one user's memories cannot be merged into another's.

### Security

- Shell and `execute_code` processes are terminated as soon as the bounded
  output cap is reached; they no longer continue until the command timeout.
- Channel attachment totals are enforced again after unknown-size downloads;
  excess data is released and marked with an error.
- Real vision-model descriptions and real OCR now run in child processes with
  an `image_timeout` (default 60s), so a slow provider or OCR engine cannot
  block the turn. Injected test/custom vision or OCR callables still run locally.
- `execute_code` now drains stdout/stderr through bounded readers instead of
  buffering the whole stream before clipping.
- Document conversion now runs in a child process with a 30-second deadline.
  A pathological DOCX/PDF/archive/CSV parser can be killed instead of blocking
  the turn; conversion failures and timeouts become attachment notes.
- `web_extract` now runs in a child process with a hard deadline
  (`web_timeout + 3s`), so a slow DNS/TLS lookup cannot block the turn. The
  child still enforces public URL, redirect, and peer checks.
- Inbound channels now cap attachments at 20 per message and 100 MiB of known
  size before starting any download; extra items are marked with an error.
- Shell output is now bounded while it is being read, for both foreground and
  background processes. A command that prints megabytes no longer buffers the
  whole stream in memory before the output cap is applied.
- Web extraction and token-bearing attachment downloads now validate the
  connected peer address, not only the hostname resolution. This closes the
  DNS-rebinding gap where the pre-flight lookup was public but the connection
  landed on loopback/private space.
- Chat approvals now require exact words (`approve`/`reject` and their listed
  inflections). Ambiguous replies such as `ok`, `go`, `yes`, `yeah`, `stop`, or
  `no` no longer resolve a pending approval.
- Calendar mutations now require approval, and the calendar directory/database
  are created with private permissions.
- Teams and Google Chat attachment downloads now use a platform host
  allowlist (`SORA_TEAMS_ATTACHMENT_HOSTS` /
  `SORA_GOOGLE_CHAT_ATTACHMENT_HOSTS`), reject private destinations, and never
  follow redirects. The Teams bearer token is only sent to an allowed host.
- The iMessage webhook now requires `SORA_IMESSAGE_WEBHOOK_SECRET` by default,
  accepts it only in the `x-webhook-secret` header, and compares it in constant
  time. `SORA_IMESSAGE_ALLOW_UNVERIFIED=1` is the explicit opt-out.
- Teams JWT verification now reads the Bot Framework lowercase `serviceurl`
  claim, so verified mode no longer fails or pushes operators toward
  unverified mode.
- `search_files` now skips symlinks and re-resolves every walked file against
  the configured workspace roots before opening it. A symlink inside the
  workspace can no longer read a file outside it.
- `search_files` runs its regex in a child process with
  `SORA_TOOLPACK_SEARCH_TIMEOUT` (default 30s), so catastrophic backtracking
  is terminated instead of hanging the turn.
- State reads reject symlinks, accept UTF-8 BOM files, and take a cross-process
  lock during accepted writes.
- Specialist deletion rejects path-traversal ids.
- Identity secret checks catch embedded credentials, and the memory firewall
  removes natural-language password/API-key phrases.
- Session files reject injected `system` roles; non-loopback WebSockets require
  `wss://`.
- Every executed tool result is now wrapped in a per-run `<untrusted>` boundary;
  skipped and approval-rejection notices remain harness text.
- `web_extract` validates redirect targets before following them, and custom
  `web_search` URLs go through the public-URL guard.
- Identity and session-state edits are now provenance-gated. A turn containing
  tool output or untrusted user content cannot persist an edit unless the
  user's own message explicitly requests an identity/state update. This closes
  the persistent prompt-injection path through web/file/memory/delegation
  content.

### Fixed

- Daily recall is now scoped to the active conversation. `MemoryHook` binds the
  current session for the duration of a run, and `DailyStore.search` filters
  by `session_id` for both FTS and LIKE paths.
- Long-term memory is now keyed by principal. Channel messages use
  `<channel>:<sender_id>`; CLI/local uses `SORA_MEMORY_USER_ID`. Daily rows carry
  the principal into the dream transfer, and recall passes it to CortexDB.

### Changed

- Session state is inserted into the leading system-message block (before the
  conversation), not appended after the user turn, so providers that forward
  only leading system messages still receive it.
- State text now includes the active state-file path.
- Unreadable primary state files now try a valid `.bak` before falling back to
  a synthetic recovery document.

### Tests

- Added per-chat state isolation and safe session-id mapping coverage.

## [0.2.3] - 2026-11-16

### Added

- Dream clustering now projects CortexDB's native memory→entity `mentions`
  graph into memory-to-memory edges before Louvain. The lexical token-overlap
  graph remains the fallback for backends without graph tools.

### Changed

- The benchmark's deterministic feature suite now covers graph extraction,
  graph-aware recall output, native graph projection, transient inferred-link
  cleanup, and missing-memory HTTP 404 handling (39 checks total).

## [0.2.2] - 2026-11-16

### Added

- Recall now includes a bounded **Graph facts** section from CortexDB's native
  entity/relation graph. These are untrusted, redacted recall items and are
  capped by the normal recall budget.

### Documentation

- Clarified that SoraAgent's `dream:link` inferred two-hop records are transient
  diagnostics: they are generated and reported, then removed by artifact
  cleanup. Durable graph relationships come from CortexDB entities/relations.
- Clarified that `dream_community` labels are persisted as metadata but are not
  currently consumed by recall or clustering decisions.

## [0.2.1] - 2026-11-16

### Fixed

- CortexDB `get_memory` now treats HTTP 404 as a normal missing-memory lookup
  instead of raising. This was blocking every real daily transfer because the
  dream idempotency check could not query an absent id.
- CortexDB `delete_memory` now treats 404 as already deleted.
- Sidecar downloads verify the release archive checksum but pin the checksum of
  the extracted `cortexdb-grpc` binary. Previously the archive checksum was
  written as the executable pin, so the downloaded sidecar failed its own
  verification and could not start.
- Added regression coverage for the missing-memory lookup and binary pin.

## [0.2.0] - 2026-11-16

### Added

- Persistent specialists (delegation agents): a filesystem registry with
  manifests, lexical routing, `find_delegates` / `delegate_to_agent`, scoped
  tool grants, a dedicated workspace, read-only global memory recall,
  specialist daily stores, and specialist-to-worker spawning. Chat surfaces
  expose the two routing tools at the start of every turn.
- `sora delegate create/list/show/promote/pause/resume/delete`.
- Optional `features.delegation.create_mode: auto` (Advanced Setup, default
  off) for provisional, quota-limited specialist creation by the main agent.
- `Agent(system_prompt=...)` for specialist role prompts.
- Specialist daily stores now use the main SQLite `DailyStore`; dreams transfer
  them into unified long-term memory with provenance and half-done rounds.
- Retry/forget handling for failed daily transfers: two attempts on the first
  night, one retry on the next midnight, then a reported drop.
- Daily-only memory mode: when long-term memory is disabled or unavailable,
  daily stores are consolidated (dedupe + compact) and the previous snapshot is
  archived losslessly beside the store. No relationships/facts/decay run.
- Specialist daily backups under `memory backup/specialists/<id>/`; long-term
  memory now takes a post-consolidation snapshot as well.
- `sora setup` runs `sora doctor` after saving so unavailable long-term memory
  (and other selected features) is visible immediately.
- A document conversion pipeline in `sora_agent/documents/`: a converter
  registry, a shared `Document`/`Block` model, and Markdown rendering. The
  file understander is now a façade over it.
- ODT/ODS/ODP, EPUB, EML, and RTF adapters; ZIP/TAR conversion now recursively
  converts text/document members instead of only listing entries.
- Structured DOCX (headings, lists, tables), PPTX (slide tables, speaker
  notes), and XLSX (sheet names, formulas, merged-cell HTML tables) output.
- RTF text extraction and an actionable legacy-OLE capability message.
- `sora delegate` scoped workspace writes (`write_file` / `patch`) and
  durable daily notes via `remember_daily` / `recall_daily`.

### Changed

- `sora doctor` reports the active document converters, whether PDF text
  (`pypdf`) and image OCR are available, and the specialist registry.
- Desktop first-run defaults now register the core tool pack.
- Legacy `.doc/.xls/.ppt` and scanned PDFs are reported as capability gaps
  rather than silently rendered as binary/preview text.

### Fixed

- Specialist `remember_daily` passes through the identity redactor before the
  daily store write.
- Daily-store consolidation closes its SQLite connection; the full suite now
  passes with `-W error`.

## [0.1.5] - 2026-11-15

### Added

- Keyless DuckDuckGo search as the default `web_search` provider, with
  `duckduckgo`, `auto`, `tavily`, `brave`, `custom`, and `off` choices in
  `sora setup` and config.  Tavily and Brave keys are read from the
  environment or `secrets.env`, so daemon-launched gateways and bridges no
  longer need exported keys.
- Multiple workspace roots for the file tools (`SORA_TOOLPACK_ROOTS`) and an
  opt-in OS temp directory (`SORA_TOOLPACK_ALLOW_TMP`).

### Added

- Optional `http` (`requests`) and `scientific` (`numpy`) extras for
  `execute_code`. Recommended Setup never installs them; Advanced Setup asks
  before running pip, and `sora update --extras http,scientific` is the
  non-interactive path. `sora update` preserves them once present.

### Changed

- `build_registry()` accepts the secrets mapping; `sora doctor` now reports the
  workspace roots, web-search provider, Python version, optional code packages,
  and registered file tools.
- Workspace-boundary errors name the allowed roots and the variable that adds
  another directory.

## [0.1.4] - 2026-11-14

### Fixed

- Identity edit blocks (`<user_edit>` / `<soul_edit>`) are filtered from
  streamed deltas, so a live chat view no longer shows the raw block or
  presents the cleaned final answer as a duplicate second message.
- Identity prompts ask for unique bullet keys and a single line per
  multi-value fact, reducing rejected edits and repair turns.

## [0.1.3] - 2026-11-13

### Fixed

- Load configs written before 0.1.2, where `features.tools` held a tool-set
  name (`demo` or `none`) instead of a boolean. Those values now map to
  `true`/`false`, so upgrading no longer fails gateway startup with
  `expected a boolean, got 'demo'`. Existing installs can also edit
  `~/.sora_agent/config.json` directly; after this release no manual change
  is required.

## [0.1.2] - 2026-11-12

### Added

- **Built-in core tool pack** (`sora_agent/toolpack/`) with 12 hidden tools:
  `read_file`, `write_file`, `patch`, `search_files`, `terminal`,
  `process_manage`, `web_search`, `web_extract`, `todo_list`, `clarify`,
  `execute_code`, and `delegate_task`.
- `delegate_task` support in `Agent` and `ChatHandler`. A child agent receives
  the same provider and approval gate but no memory, identity, clock, calendar,
  or delegation tool, so it cannot recurse or read the parent conversation.
- Configurable clarification through a `ClarificationGate`; the terminal gets
  a console gate and headless surfaces fail soft with an `undelivered` result.
- Persistent `features.tools` setting, `SORA_TOOLPACK` switch, setup-wizard
  toggle, and `sora doctor` status row.
- `Tool(dedupe=True)` and per-run tool-call deduplication for idempotent
  consequential actions.
- `CHANGELOG.md`.

### Changed

- **Prompt ordering for cacheability:** the per-turn clock and session state
  are now trailing system messages after the conversation. The order is static
  system prompt → identity → conversation → state → clock.
- **Stable tool catalog:** the `find_tools` catalog no longer shrinks when a
  tool is loaded, so the tool-definition prefix remains stable across turns.
- **Action completion:** the system prompt now states that consequential tools
  are approval-gated and that the model must not substitute research for a
  requested action.
- **Memory retrieval:** daily search filters stopwords, tries AND before OR,
  and applies a recency tie-break. Long-term recall filters stopwords. The
  memory policy tells the model to retry with translated/original-language
  terms when a query is empty.
- Tool arguments are matched case-insensitively with ISO-8601 timestamp
  normalization in the benchmark scorer.
- Setup and doctor output expose the core tool pack.
- Recommended setup enables the core pack; Advanced setup starts with it off.

### Fixed

- Tool outputs and background-process pipes are closed cleanly, removing the
  unclosed-file `ResourceWarning`.
- Daily memory no longer treats common stopwords as OR terms, eliminating the
  no-answer false-positive behavior.
- Duplicate consequential calls no longer execute twice when a tool is marked
  idempotent.
- Calendar/action matching no longer fails solely because of title casing or
  equivalent ISO timestamp formatting.

### Validation

- 779 SoraAgent tests pass.
- Ruff lint and formatting checks pass.
- Full live benchmark on DeepSeek V4.1 Flash (`deepseek-flash`):
  overall 82.4/100, tool use 91.1, memory 94.8, dreaming 100, speed 74.0,
  autonomy 62.9, prompt caching 84.3.

## [0.1.1] - 2026-11-11

- Installer launches the setup wizard; release 0.1.1.
- Adopted running CortexDB sidecars across restarts.
- Restored token streaming and added the ten chat channel transports.

## [0.1.0] - 2026-10-26

- Initial public release.
