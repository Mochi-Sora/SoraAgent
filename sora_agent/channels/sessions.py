"""Durable unified conversation history.

SoraAgent has one conversation shared by every surface (CLI, gateway channels,
and the SoraDesk bridge).  It is stored as a single version-1 JSON record whose
key is :data:`UNIFIED_SESSION_KEY`; the keyed helpers remain for compatibility
with older bridges and tests.

The store is deliberately independent of the memory subsystem: memory is
optional and summarizes, while this file is the exact conversation the model
replays.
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
from pathlib import Path
from typing import Any

from ..providers import Message, ToolCall

log = logging.getLogger(__name__)

_VERSION = 1
UNIFIED_SESSION_KEY = "desktop:main"
_MIGRATE_LOCK = ".migrate.lock"
_MIGRATE_LOCK_STALE_SECONDS = 60.0


def default_root() -> Path:
    configured = os.getenv("SORA_SESSIONS_ROOT")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".sora_agent" / "sessions"


class SessionStore:
    """Load and save one conversation per session key."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.root = Path(root) if root is not None else default_root()
        self.enabled = enabled

    def path(self, session_key: str) -> Path:
        digest = hashlib.sha256(session_key.encode("utf-8")).hexdigest()[:32]
        return self.root / f"{digest}.json"

    def load(self, session_key: str) -> list[Message]:
        if not self.enabled:
            return []
        try:
            raw = self.path(session_key).read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError as exc:
            log.warning("session %s could not be read: %s", session_key, exc)
            return []
        try:
            record = json.loads(raw)
            if not isinstance(record, dict) or record.get("version") != _VERSION:
                return []
            items = record.get("messages")
            if not isinstance(items, list):
                return []
            return [_message_from_dict(item) for item in items]
        except (ValueError, TypeError, KeyError) as exc:
            log.warning("session %s is corrupt: %s", session_key, exc)
            return []

    def save(self, session_key: str, messages: list[Message]) -> None:
        if not self.enabled or not messages:
            return
        record = {
            "version": _VERSION,
            "session_key": session_key,
            "messages": [_message_to_dict(item) for item in messages],
        }
        text = json.dumps(record, ensure_ascii=False, indent=2, default=str)
        self._atomic_write(self.path(session_key), text)

    def clear(self, session_key: str) -> None:
        if not self.enabled:
            return
        try:
            self.path(session_key).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("session %s could not be cleared: %s", session_key, exc)

    def _atomic_write(self, target: Path, text: str) -> None:
        root_existed = self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        if not root_existed:
            try:
                os.chmod(self.root, 0o700)
            except OSError:
                pass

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
        except OSError as exc:
            log.warning("session write failed: %s", exc)
        finally:
            if temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError:
                    pass


def _message_to_dict(message: Message) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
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


def _message_from_dict(item: Any) -> Message:
    if not isinstance(item, dict):
        raise TypeError("session message must be an object")
    role = item.get("role")
    if not isinstance(role, str) or role not in {"user", "assistant", "tool"}:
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
    )


def migrate_legacy_sessions(
    store: SessionStore,
    *,
    daily_dir: str | Path | None = None,
    state_root: str | Path | None = None,
) -> dict[str, Any]:
    """Promote the newest legacy session to the unified conversation.

    Safe to call repeatedly: it is a no-op when persistence is disabled, when
    the root is missing, or when a unified record already exists.  Legacy files
    are archived under ``<root>/archive/<UTC timestamp>/`` and never deleted.
    """
    report: dict[str, Any] = {
        "migrated": False,
        "source": None,
        "archived": 0,
        "daily": 0,
        "state": False,
    }
    if not getattr(store, "enabled", True):
        return report
    root = Path(store.root)
    target = store.path(UNIFIED_SESSION_KEY)
    if target.exists() or not root.is_dir():
        return report

    candidates: list[tuple[float, Path, str]] = []
    for path in root.glob("*.json"):
        if path.name.startswith(".") or path == target:
            continue
        key = _legacy_session_key(path)
        if key is None:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, path, key))
    if not candidates:
        return report

    lock_path = root / _MIGRATE_LOCK
    lock_fd = _acquire_migrate_lock(lock_path)
    if lock_fd is None:
        return report
    try:
        if target.exists():
            return report
        candidates.sort(key=lambda item: item[0], reverse=True)
        desktop = [item for item in candidates if item[2].startswith("desktop:")]
        _mtime, _path, source_key = desktop[0] if desktop else candidates[0]
        messages = store.load(source_key)
        if not messages:
            return report
        store.save(UNIFIED_SESSION_KEY, messages)

        archive_dir = root / "archive" / time.strftime(
            "%Y%m%dT%H%M%SZ", time.gmtime()
        )
        archived = 0
        for _candidate_mtime, path, _key in candidates:
            try:
                archive_dir.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(archive_dir.parent, 0o700)
                    os.chmod(archive_dir, 0o700)
                except OSError:
                    pass
                destination = archive_dir / path.name
                if destination.exists():
                    stamp = int(time.time() * 1000)
                    destination = archive_dir / f"{path.stem}-{stamp}{path.suffix}"
                shutil.move(str(path), str(destination))
                archived += 1
            except OSError as exc:
                log.warning(
                    "could not archive legacy session %s: %s", path, exc
                )
        report.update(
            {
                "migrated": True,
                "source": source_key,
                "archived": archived,
            }
        )
        if daily_dir is not None:
            report["daily"] = _migrate_daily_sessions(
                Path(daily_dir).expanduser(), UNIFIED_SESSION_KEY
            )
        if state_root is not None:
            report["state"] = _seed_unified_state(
                Path(state_root).expanduser(), source_key
            )
        log.info(
            "unified session migrated from %s (archived %s legacy files, "
            "rewrote %s daily rows, state seeded: %s)",
            source_key,
            archived,
            report["daily"],
            report["state"],
        )
        return report
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _legacy_session_key(path: Path) -> str | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("version") != _VERSION:
        return None
    key = payload.get("session_key")
    if not isinstance(key, str) or not key.strip():
        return None
    if not isinstance(payload.get("messages"), list):
        return None
    return key


def _acquire_migrate_lock(path: Path) -> int | None:
    for _ in range(2):
        try:
            fd = os.open(
                str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except OSError:
                age = 0.0
            if age <= _MIGRATE_LOCK_STALE_SECONDS:
                return None
            try:
                path.unlink()
            except OSError:
                return None
            continue
        except OSError:
            return None
        try:
            os.write(fd, f"{os.getpid()} {time.time():.0f}\n".encode("ascii"))
        except OSError:
            pass
        return fd
    return None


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
