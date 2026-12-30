"""Durable single-session conversation history.

SoraAgent has exactly one conversation shared by every surface (CLI, gateway
channels, and the SoraDesk bridge). It is stored as one version-2 JSON record at
``<session root>/history.json`` (default ``~/.sora_agent/session/history.json``).
There is no session-keyed API and no way for the agent to create a second
session.

The store is deliberately independent of the memory subsystem: memory is
optional and summarizes, while this file is the exact conversation the model
replays. Writes take a cross-process lock and merge against the current on-disk
record, so a turn from the CLI, the gateway, and the SoraDesk bridge cannot
overwrite each other's history.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..providers import Message, ToolCall

log = logging.getLogger(__name__)

HISTORY_VERSION = 2
#: Stable wire identifier reported by ``chat.history``.
UNIFIED_SESSION_ID = "main"
#: Stable internal key for state, approvals, and context-scoped tools.
UNIFIED_SESSION_KEY = "desktop:main"
HISTORY_FILENAME = "history.json"
LOCK_FILENAME = "history.lock"
ARCHIVE_DIRNAME = "archive"
DEFAULT_MAX_MESSAGES = 500
MAX_MESSAGES_CAP = 5000
_ROLE_ALLOWED = frozenset({"user", "assistant", "tool"})


def default_root() -> Path:
    """Return the default single-session folder."""

    configured = (
        os.getenv("SORA_SESSION_ROOT", "").strip()
        or os.getenv("SORA_SESSIONS_ROOT", "").strip()
    )
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".sora_agent" / "session"


def legacy_root() -> Path:
    """Return the pre-0.5.7 keyed-sessions folder, used once for migration."""

    return Path.home() / ".sora_agent" / "sessions"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _iso(moment: datetime) -> str:
    return _as_utc(moment).isoformat()


def _parse_iso(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _as_utc(parsed)


@dataclass(frozen=True)
class SessionEntry:
    """One stored message and its UTC timestamp."""

    message: Message
    ts: str = ""


class UnifiedSessionStore:
    """Load, append to, and clear the one unified conversation record."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        enabled: bool = True,
        max_messages: int = DEFAULT_MAX_MESSAGES,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(root).expanduser() if root is not None else default_root()
        self.enabled = bool(enabled)
        try:
            limit = int(max_messages)
        except (TypeError, ValueError):
            limit = DEFAULT_MAX_MESSAGES
        self.max_messages = max(1, min(limit, MAX_MESSAGES_CAP))
        self.clock = clock or _utcnow
        self._record_cache: dict[str, Any] | None = None
        self._record_stamp: tuple[int, int] | None = None

    @property
    def history_path(self) -> Path:
        return self.root / HISTORY_FILENAME

    @property
    def lock_path(self) -> Path:
        return self.root / LOCK_FILENAME

    def path(self, _legacy_session_key: str | None = None) -> Path:
        """Return the history file path.

        The optional argument is accepted and ignored only so older SoraDesk
        bridges that still call ``path(UNIFIED_SESSION_KEY)`` keep reading the
        single history file. It never selects another session.
        """

        return self.history_path

    def load(self, _legacy_session_key: str | None = None) -> list[Message]:
        """Return the stored messages, or ``[]`` when missing/corrupt."""

        return [entry.message for entry in self.entries()]

    def entries(self) -> list[SessionEntry]:
        """Return stored messages with timestamps (old records get fallbacks)."""

        if not self.enabled:
            return []
        record = self._read_record()
        if record is None:
            return []
        raw_items = record.get("messages")
        if not isinstance(raw_items, list):
            return []
        objects = [item for item in raw_items if isinstance(item, dict)]
        fallback = _fallback_timestamp(record, self.history_path)
        entries: list[SessionEntry] = []
        total = len(objects)
        for index, item in enumerate(objects):
            try:
                message = _message_from_dict(item)
            except (TypeError, ValueError, KeyError) as exc:
                log.warning("conversation history entry ignored: %s", exc)
                continue
            ts = str(item.get("ts") or "").strip() or fallback(index, total)
            if not message.message_id:
                message.message_id = _legacy_message_id(message)
            entries.append(SessionEntry(message=message, ts=ts))
        return entries

    def save(
        self,
        messages: Sequence[Message],
        *,
        timestamps: Sequence[str] | None = None,
    ) -> None:
        """Replace the stored history with ``messages`` (trimmed to the cap)."""

        if not self.enabled:
            return
        with self._locked():
            self._save_unlocked(messages, timestamps)

    def append(self, messages: Sequence[Message]) -> None:
        """Merge new messages into the stored history under the file lock."""

        additions = _clean_messages(messages)
        if not self.enabled or not additions:
            return
        for message in additions:
            if not message.message_id:
                message.message_id = new_message_id()
        stamp = _iso(self.clock())
        with self._locked():
            current = self.entries()
            merged = [(entry.message, entry.ts) for entry in current]
            merged.extend((message, stamp) for message in additions)
            merged = merged[-self.max_messages :]
            self._write_entries(merged)

    def edit_user_message(self, message_id: str, text: str) -> SessionEntry | None:
        """Replace one stored user message and drop everything after it.

        Returns the updated entry, or ``None`` when the id is unknown or does
        not belong to a user message.
        """

        if not self.enabled:
            return None
        target_id = str(message_id or "").strip()
        cleaned = str(text)
        if not target_id or not cleaned.strip():
            return None
        with self._locked():
            entries = self.entries()
            for index, entry in enumerate(entries):
                message = entry.message
                if message.role != "user" or message.message_id != target_id:
                    continue
                edited = Message(
                    role="user", content=cleaned, message_id=target_id
                )
                self._write_entries(
                    [
                        *((item.message, item.ts) for item in entries[:index]),
                        (edited, entry.ts),
                    ]
                )
                return SessionEntry(message=edited, ts=entry.ts)
        return None

    def clear(self, _legacy_session_key: str | None = None) -> None:
        if not self.enabled:
            return
        with self._locked():
            try:
                self.history_path.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("conversation history could not be cleared: %s", exc)
            self._record_cache = None
            self._record_stamp = None

    # -- internals -------------------------------------------------------------

    def _read_record(self) -> dict[str, Any] | None:
        try:
            stat = self.history_path.stat()
        except FileNotFoundError:
            self._record_cache = None
            self._record_stamp = None
            return None
        except OSError as exc:
            log.warning("conversation history could not be read: %s", exc)
            return None
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._record_stamp and self._record_cache is not None:
            return self._record_cache
        try:
            raw = self.history_path.read_text(encoding="utf-8")
        except OSError as exc:
            log.warning("conversation history could not be read: %s", exc)
            return None
        try:
            record = json.loads(raw)
        except ValueError as exc:
            log.warning("conversation history is corrupt: %s", exc)
            self._record_cache = None
            self._record_stamp = None
            return None
        if not isinstance(record, dict):
            return None
        if record.get("version") not in (1, HISTORY_VERSION):
            return None
        if not isinstance(record.get("messages"), list):
            return None
        self._record_cache = record
        self._record_stamp = stamp
        return record

    def _save_unlocked(
        self,
        messages: Sequence[Message],
        timestamps: Sequence[str] | None = None,
    ) -> None:
        stamped: list[tuple[Message, str]] = []
        provided = list(timestamps or ())
        for index, message in enumerate(messages):
            if message.role not in _ROLE_ALLOWED:
                continue
            if not message.message_id:
                message.message_id = new_message_id()
            ts = ""
            if index < len(provided):
                ts = str(provided[index] or "").strip()
            stamped.append((message, ts))
        if not stamped:
            self.history_path.unlink(missing_ok=True)
            self._record_cache = None
            self._record_stamp = None
            return
        stamped = stamped[-self.max_messages :]
        fallback = _iso(self.clock())
        self._write_entries(
            [(message, ts or fallback) for message, ts in stamped]
        )

    def _write_entries(self, entries: Sequence[tuple[Message, str]]) -> None:
        if not entries:
            return
        for message, _ts in entries:
            if not message.message_id:
                message.message_id = new_message_id()
        updated_at = entries[-1][1] or _iso(self.clock())
        record = {
            "version": HISTORY_VERSION,
            "session_id": UNIFIED_SESSION_ID,
            "updated_at": updated_at,
            "messages": [
                _message_to_dict(message, ts=ts) for message, ts in entries
            ],
        }
        text = json.dumps(record, ensure_ascii=False, indent=2, default=str)
        self._atomic_write(self.history_path, text)
        self._cache_written(text)

    def _cache_written(self, text: str) -> None:
        try:
            stat = self.history_path.stat()
            parsed = json.loads(text)
        except (OSError, ValueError):
            self._record_cache = None
            self._record_stamp = None
            return
        self._record_cache = parsed
        self._record_stamp = (stat.st_mtime_ns, stat.st_size)

    def _prepare_root(self) -> None:
        existed = self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        if not existed:
            try:
                os.chmod(self.root, 0o700)
            except OSError:
                pass

    def _atomic_write(self, target: Path, text: str) -> None:
        self._prepare_root()
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(self.root),
        )
        temporary_path = Path(temporary)
        try:
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temporary_path, 0o600)
            except OSError:
                pass
            os.replace(temporary_path, target)
        finally:
            if temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError:
                    pass

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self._prepare_root()
        with open(self.lock_path, "a+") as handle:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


#: Backwards-compatible name for older SoraDesk bridges.
SessionStore = UnifiedSessionStore


def migrate_session_history(
    store: UnifiedSessionStore,
    *,
    legacy_roots: Sequence[Path] | None = None,
    daily_dir: str | Path | None = None,
    state_root: str | Path | None = None,
) -> dict[str, Any]:
    """Promote the old keyed-session store into ``store`` (once, idempotent).

    The newest unified record wins; otherwise the newest ``desktop:*`` legacy
    session is promoted, then the newest legacy session. All recognized legacy
    session files are moved into
    ``<store root>/archive/legacy-sessions-<UTC stamp>/`` and never deleted;
    unrelated files are left untouched. If the new history file already exists
    this is a no-op.
    """

    report: dict[str, Any] = {
        "migrated": False,
        "source": None,
        "archived": 0,
        "messages": 0,
        "daily": 0,
        "state": False,
    }
    if not store.enabled:
        return report
    roots: list[Path] = []
    for candidate in [store.root, *(legacy_roots or [legacy_root()])]:
        path = Path(candidate).expanduser()
        if path not in roots:
            roots.append(path)
    with store._locked():
        if store.history_path.exists():
            return report
        candidates: list[tuple[float, Path, str, list[Any]]] = []
        legacy_files: list[tuple[int, Path]] = []
        for index, root in enumerate(roots):
            if not root.is_dir():
                continue
            for path in sorted(root.glob("*.json")):
                if path.name.startswith(".") or path.name == HISTORY_FILENAME:
                    continue
                parsed = _read_legacy_record(path)
                if parsed is None:
                    continue
                key, raw_messages = parsed
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    mtime = 0.0
                candidates.append((mtime, path, key, raw_messages))
                legacy_files.append((index, path))
        if not candidates:
            return report
        unified = [
            item for item in candidates if item[2] == UNIFIED_SESSION_KEY
        ]
        desktops = [
            item for item in candidates if item[2].startswith("desktop:")
        ]
        pool = unified or desktops or candidates
        pool.sort(key=lambda item: item[0], reverse=True)
        mtime, source_path, source_key, raw_messages = pool[0]
        messages: list[Message] = []
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            try:
                messages.append(_message_from_dict(item))
            except (TypeError, ValueError, KeyError):
                continue
        if not messages:
            return report
        messages = messages[-store.max_messages :]
        end = datetime.fromtimestamp(mtime, tz=UTC) if mtime > 0 else store.clock()
        count = len(messages)
        stamps = [
            _iso(end - timedelta(seconds=max(0, count - 1 - index)))
            for index in range(count)
        ]
        store._save_unlocked(messages, stamps)
        report.update(
            {
                "migrated": True,
                "source": source_key or str(source_path),
                "messages": count,
            }
        )
        report["archived"] = _archive_legacy_roots(
            store, legacy_files, roots=roots
        )
        if daily_dir is not None:
            report["daily"] = _migrate_daily_sessions(
                Path(daily_dir).expanduser(), UNIFIED_SESSION_KEY
            )
        if state_root is not None and source_key and source_key != UNIFIED_SESSION_KEY:
            report["state"] = _seed_unified_state(
                Path(state_root).expanduser(), source_key
            )
        log.info(
            "unified session migrated from %s (%s messages, archived %s legacy "
            "entries, rewrote %s daily rows, state seeded: %s)",
            report["source"],
            count,
            report["archived"],
            report["daily"],
            report["state"],
        )
        return report


def _clean_messages(messages: Sequence[Message]) -> list[Message]:
    return [
        message
        for message in messages
        if isinstance(message, Message) and message.role in _ROLE_ALLOWED
    ]


def _read_legacy_record(path: Path) -> tuple[str, list[Any]] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") not in (1, HISTORY_VERSION):
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    key = payload.get("session_key")
    return (str(key) if isinstance(key, str) and key.strip() else ""), messages


def _archive_legacy_roots(
    store: UnifiedSessionStore,
    legacy_files: Sequence[tuple[int, Path]],
    *,
    roots: Sequence[Path],
) -> int:
    """Move recognized legacy session files out of their roots.

    Only the files discovered as legacy records are archived; unrelated files
    and subdirectories are never touched. A legacy root directory is removed
    only when it becomes empty.
    """

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    archive_root = store.root / ARCHIVE_DIRNAME / f"legacy-sessions-{stamp}"
    moved = 0
    for index, child in legacy_files:
        if not child.is_file():
            continue
        target_root = (
            archive_root if len(roots) == 1 else archive_root / f"root-{index}"
        )
        try:
            target_root.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(archive_root.parent, 0o700)
                os.chmod(archive_root, 0o700)
                os.chmod(target_root, 0o700)
            except OSError:
                pass
            destination = target_root / child.name
            if destination.exists():
                destination = (
                    target_root / f"{child.stem}-{int(time.time() * 1000)}{child.suffix}"
                )
            shutil.move(str(child), str(destination))
            moved += 1
        except OSError as exc:
            log.warning("could not archive legacy session file %s: %s", child, exc)
    for root in roots:
        if root == store.root:
            continue
        try:
            root.rmdir()
        except OSError:
            pass
    return moved


def new_message_id() -> str:
    """Return a fresh stable identifier for a persisted message."""

    return f"m-{uuid.uuid4().hex[:16]}"


def _legacy_message_id(message: Message) -> str:
    """Derive a deterministic id for history entries stored before ids existed."""

    calls = ",".join(f"{call.id}:{call.name}" for call in message.tool_calls)
    seed = f"{UNIFIED_SESSION_ID}\x00{message.role}\x00{message.content}\x00{calls}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"m-{digest}"


def _message_to_dict(message: Message, *, ts: str = "") -> dict[str, Any]:
    record: dict[str, Any] = {
        "role": message.role,
        "content": message.content,
        "ts": ts,
        "tool_calls": [
            {
                "id": call.id,
                "name": call.name,
                "arguments": call.arguments,
                "raw_arguments": call.raw_arguments,
                "error": call.error,
            }
            for call in message.tool_calls
        ],
        "tool_call_id": message.tool_call_id,
        "name": message.name,
    }
    # Opaque provider replay items (for example encrypted reasoning) are kept
    # for model continuity only; they are never rendered to users.
    if message.message_id:
        record["message_id"] = message.message_id
    if message.provider_items:
        record["provider_items"] = [
            dict(item) for item in message.provider_items if isinstance(item, dict)
        ]
    return record


def _message_from_dict(item: Any) -> Message:
    if not isinstance(item, dict):
        raise TypeError("session message must be an object")
    role = item.get("role")
    if not isinstance(role, str) or role not in _ROLE_ALLOWED:
        raise TypeError("session message role must be user, assistant, or tool")
    calls = []
    for raw in item.get("tool_calls") or []:
        if not isinstance(raw, dict):
            continue
        arguments = raw.get("arguments")
        calls.append(
            ToolCall(
                id=str(raw.get("id") or ""),
                name=str(raw.get("name") or ""),
                arguments=arguments if isinstance(arguments, dict) else {},
                raw_arguments=str(raw.get("raw_arguments") or ""),
                error=str(raw.get("error") or ""),
            )
        )
    return Message(
        role=role,
        content=str(item.get("content") or ""),
        tool_calls=calls,
        tool_call_id=str(item.get("tool_call_id") or ""),
        name=str(item.get("name") or ""),
        provider_items=[
            dict(entry)
            for entry in item.get("provider_items") or []
            if isinstance(entry, dict)
        ],
        message_id=str(item.get("message_id") or ""),
    )


def _fallback_timestamp(
    record: dict[str, Any], path: Path
) -> Callable[[int, int], str]:
    moment = _parse_iso(record.get("updated_at")) or _parse_iso(
        record.get("created_at")
    )
    if moment is None:
        try:
            moment = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        except OSError:
            moment = None
    if moment is None:
        return lambda _index, _count: ""

    def stamp(index: int, count: int) -> str:
        return _iso(moment - timedelta(seconds=max(0, count - 1 - index)))

    return stamp


def _migrate_daily_sessions(daily_dir: Path, unified_key: str) -> int:
    if not daily_dir.is_dir():
        return 0
    updated = 0
    for path in sorted(daily_dir.glob("*.db")):
        try:
            conn = sqlite3.connect(str(path), timeout=5.0)
        except sqlite3.Error as exc:
            log.warning("daily session migration skipped for %s: %s", path, exc)
            continue
        try:
            with conn:
                cursor = conn.execute(
                    "UPDATE messages SET session_id = ? WHERE session_id <> ?",
                    (unified_key, unified_key),
                )
                updated += max(0, int(cursor.rowcount or 0))
        except sqlite3.Error as exc:
            log.warning("daily session migration failed for %s: %s", path, exc)
        finally:
            conn.close()
    return updated


def _seed_unified_state(state_root: Path, source_key: str) -> bool:
    try:
        from ..state import StateStore, state_session_id

        store = StateStore(state_root)
        source_id = state_session_id(source_key)
        target_id = state_session_id(UNIFIED_SESSION_KEY)
        if store.exists(target_id):
            return False
        text = store.read(source_id)
        if not text or not text.strip():
            return False
        store.write_atomic(target_id, text)
        return True
    except Exception as exc:  # noqa: BLE001 - migration must not fail startup
        log.warning("state seed for the unified session skipped: %s", exc)
        return False
