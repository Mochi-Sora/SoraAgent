"""Short-lived verbatim conversation memory.

One SQLite database per UTC day, searched with FTS5 when SQLite provides it
and with a small token index otherwise. Only user and assistant messages are
written here; tool output and system prompts are deliberately excluded.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

_DAY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.db$")
_TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "all",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "give",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "need",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "show",
        "some",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)
_SCHEMA_VERSION = 3
_PARALLEL_DAYS = 4
_MMAP_BYTES = 134217728

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT 'sora',
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts);
CREATE TABLE IF NOT EXISTS transfer_attempts (
    day TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (day, message_id)
);
"""

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    content='messages',
    content_rowid='id',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
        VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
        VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
"""

# Substring/CJK search. The trigram tokenizer needs SQLite 3.34+, so the table
# is created opportunistically and the LIKE scan remains the fallback.
_TRIGRAM_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts_tri USING fts5(
    content,
    content='messages',
    content_rowid='id',
    tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS messages_ai_tri AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts_tri(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad_tri AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts_tri(messages_fts_tri, rowid, content)
        VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au_tri AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts_tri(messages_fts_tri, rowid, content)
        VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts_tri(rowid, content) VALUES (new.id, new.content);
END;
"""


@dataclass(frozen=True)
class DailyHit:
    day: date
    message_id: int
    ts: str
    role: str
    content: str
    score: float
    source: str = "daily"


def utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def day_string(day: date) -> str:
    return day.isoformat()


class DailyStore:
    def __init__(
        self,
        root: Path,
        session_id: str = "default",
        user_id: str = "sora",
        clock: Callable[[], datetime] | None = None,
        use_fts: bool = True,
    ) -> None:
        self.root = Path(root)
        self.session_id = session_id
        self.user_id = user_id
        self.clock = clock or utcnow
        self.use_fts = use_fts
        self.root.mkdir(parents=True, exist_ok=True)

    def now(self) -> datetime:
        return _as_utc(self.clock())

    def day_for(self, moment: datetime | None = None) -> date:
        return _as_utc(moment or self.now()).date()

    def path_for(self, day: date) -> Path:
        return self.root / (day_string(day) + ".db")

    def append(
        self,
        role: str,
        content: str,
        session_id: str | None = None,
        ts: datetime | None = None,
        user_id: str | None = None,
    ) -> int:
        if role not in {"user", "assistant"}:
            raise ValueError("daily memory stores only user and assistant messages")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("daily memory content must not be empty")
        moment = _as_utc(ts or self.now())
        day = moment.date()
        path = self.path_for(day)
        stamp = moment.isoformat()
        with self._open(path) as conn:
            cur = conn.execute(
                "INSERT INTO messages(ts, session_id, user_id, role, content) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    stamp,
                    session_id or self.session_id,
                    user_id or self.user_id,
                    role,
                    content,
                ),
            )
            row_id = cur.lastrowid
            if row_id is None:
                raise RuntimeError("daily memory insert did not return a row id")
            return int(row_id)

    def search(
        self,
        query: str,
        k: int = 8,
        days: int = 2,
        session_ids: Sequence[str] | None = None,
        user_ids: Sequence[str] | None = None,
    ) -> list[DailyHit]:
        tokens = [token for token in _tokens(query) if token not in _STOPWORDS][:16]
        if not tokens:
            return []
        scope = tuple(
            str(item) for item in (session_ids or ()) if str(item).strip()
        )
        principals = tuple(
            str(item) for item in (user_ids or ()) if str(item).strip()
        )
        limit = max(1, min(int(k), 50))
        today = self.day_for()
        wanted: list[date] = []
        for offset in range(max(1, min(int(days), 366))):
            wanted.append(today - timedelta(days=offset))
        existing = [
            day for day in wanted if self.path_for(day).exists()
        ]
        quoted = ['"' + token.replace('"', '""') + '"' for token in tokens[:16]]
        expressions = (
            " AND ".join(quoted),
            " OR ".join(quoted),
        )
        hits: list[DailyHit] = []
        if len(existing) >= _PARALLEL_DAYS:
            # Daily files are independent databases, so a bounded pool is safe
            # and keeps a 7-day window off the critical path.
            with ThreadPoolExecutor(max_workers=min(4, len(existing))) as pool:
                results = pool.map(
                    lambda day: self._search_day(
                        day, tokens, limit, scope, expressions, principals
                    ),
                    existing,
                )
                for day_hits in results:
                    hits.extend(day_hits)
        else:
            for day in existing:
                hits.extend(
                    self._search_day(
                        day, tokens, limit, scope, expressions, principals
                    )
                )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:limit]

    def _search_day(
        self,
        day: date,
        tokens: Sequence[str],
        limit: int,
        session_ids: Sequence[str] = (),
        expressions: Sequence[str] = (),
        user_ids: Sequence[str] = (),
    ) -> list[DailyHit]:
        path = self.path_for(day)
        with self._open(path) as conn:
            if self.use_fts and self._has_fts(conn):
                if all(token.isascii() for token in tokens):
                    hits = self._search_fts(
                        conn, day, limit, session_ids, expressions, user_ids=user_ids
                    )
                elif (
                    all(len(token) >= 3 for token in tokens)
                    and self._has_table(conn, "messages_fts_tri")
                ):
                    hits = self._search_fts(
                        conn,
                        day,
                        limit,
                        session_ids,
                        expressions,
                        table="messages_fts_tri",
                        user_ids=user_ids,
                    )
                else:
                    hits = []
                if hits:
                    return hits
            return self._search_like(
                conn, day, tokens, limit, session_ids, user_ids=user_ids
            )

    def _search_fts(
        self,
        conn: sqlite3.Connection,
        day: date,
        limit: int,
        session_ids: Sequence[str] = (),
        expressions: Sequence[str] = (),
        table: str = "messages_fts",
        user_ids: Sequence[str] = (),
    ) -> list[DailyHit]:
        for expr in expressions:
            try:
                scoped = ""
                params: list[Any] = [expr]
                if session_ids:
                    marks = ",".join("?" for _ in session_ids)
                    scoped = f" AND m.session_id IN ({marks})"
                    params.extend(session_ids)
                if user_ids:
                    marks = ",".join("?" for _ in user_ids)
                    scoped += f" AND m.user_id IN ({marks})"
                    params.extend(user_ids)
                params.append(limit)
                rows = conn.execute(
                    f"""
                    SELECT m.id, m.ts, m.role, m.content, bm25({table}) AS rank
                    FROM {table}
                    JOIN messages m ON m.id = {table}.rowid
                    WHERE {table} MATCH ?{scoped}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            if rows:
                return [
                    DailyHit(
                        day=day,
                        message_id=int(row[0]),
                        ts=str(row[1]),
                        role=str(row[2]),
                        content=str(row[3]),
                        score=-float(row[4]) + day.toordinal() * 1e-6,
                    )
                    for row in rows
                ]
        return []

    def _search_like(
        self,
        conn: sqlite3.Connection,
        day: date,
        tokens: Sequence[str],
        limit: int,
        session_ids: Sequence[str] = (),
        user_ids: Sequence[str] = (),
    ) -> list[DailyHit]:
        clauses = "(" + " OR ".join("lower(content) LIKE ?" for _ in tokens) + ")"
        params: list[Any] = ["%" + token.lower() + "%" for token in tokens]
        if session_ids:
            marks = ",".join("?" for _ in session_ids)
            clauses += f" AND session_id IN ({marks})"
            params.extend(session_ids)
        if user_ids:
            marks = ",".join("?" for _ in user_ids)
            clauses += f" AND user_id IN ({marks})"
            params.extend(user_ids)
        params.append(limit)
        rows = conn.execute(
            f"""
            SELECT id, ts, role, content
            FROM messages
            WHERE {clauses}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [
            DailyHit(
                day=day,
                message_id=int(row[0]),
                ts=str(row[1]),
                role=str(row[2]),
                content=str(row[3]),
                score=float(
                    sum(
                        1
                        for token in tokens
                        if token.lower() in str(row[3]).lower()
                    )
                )
                + day.toordinal() * 1e-6,
            )
            for row in rows
        ]

    def principals(self) -> list[str]:
        """Return the distinct principals that wrote daily rows."""

        found: set[str] = set()
        for day in self.all_days():
            with self._open(self.path_for(day)) as conn:
                for row in conn.execute(
                    "SELECT DISTINCT user_id FROM messages WHERE user_id <> ''"
                ):
                    found.add(str(row[0]))
        return sorted(found)

    def pending_days(self, now: datetime | None = None) -> list[date]:
        today = self.day_for(now)
        pending: list[date] = []
        for path in self.root.glob("*.db"):
            match = _DAY_RE.fullmatch(path.name)
            if not match:
                continue
            try:
                day = date.fromisoformat(match.group(1))
            except ValueError:
                continue
            if day < today and self.count(day) > 0:
                pending.append(day)
        return sorted(pending)

    def all_days(self) -> list[date]:
        days: list[date] = []
        for path in self.root.glob("*.db"):
            match = _DAY_RE.fullmatch(path.name)
            if match:
                try:
                    days.append(date.fromisoformat(match.group(1)))
                except ValueError:
                    pass
        return sorted(days)

    def read_day(self, day: date) -> list[dict[str, Any]]:
        path = self.path_for(day)
        if not path.exists():
            return []
        with self._open(path) as conn:
            rows = conn.execute(
                "SELECT id, ts, session_id, user_id, role, content "
                "FROM messages ORDER BY id"
            ).fetchall()
        return [
            {
                "id": int(row[0]),
                "ts": str(row[1]),
                "session_id": str(row[2]),
                "user_id": str(row[3]),
                "role": str(row[4]),
                "content": str(row[5]),
            }
            for row in rows
        ]

    def transfer_failures(self, day: date) -> dict[int, int]:
        path = self.path_for(day)
        if not path.exists():
            return {}
        with self._open(path) as conn:
            rows = conn.execute(
                "SELECT message_id, attempts FROM transfer_attempts WHERE day = ?",
                (day.isoformat(),),
            ).fetchall()
        return {int(row[0]): int(row[1]) for row in rows}

    def record_transfer_failure(
        self, day: date, message_ids: Sequence[int], error: str
    ) -> dict[int, int]:
        identifiers = [int(value) for value in message_ids]
        if not identifiers:
            return {}
        path = self.path_for(day)
        stamp = utcnow().isoformat()
        with self._open(path) as conn:
            for message_id in identifiers:
                conn.execute(
                    """
                    INSERT INTO transfer_attempts
                        (day, message_id, attempts, last_error, updated_at)
                    VALUES (?, ?, 1, ?, ?)
                    ON CONFLICT(day, message_id) DO UPDATE SET
                        attempts = transfer_attempts.attempts + 1,
                        last_error = excluded.last_error,
                        updated_at = excluded.updated_at
                    """,
                    (day.isoformat(), message_id, str(error)[:1000], stamp),
                )
            rows = conn.execute(
                "SELECT message_id, attempts FROM transfer_attempts WHERE day = ?",
                (day.isoformat(),),
            ).fetchall()
        return {int(row[0]): int(row[1]) for row in rows}

    def clear_transfer_failures(self, day: date, message_ids: Sequence[int]) -> int:
        identifiers = [int(value) for value in message_ids]
        if not identifiers:
            return 0
        path = self.path_for(day)
        if not path.exists():
            return 0
        placeholders = ",".join("?" for _ in identifiers)
        with self._open(path) as conn:
            cursor = conn.execute(
                f"DELETE FROM transfer_attempts WHERE day = ? AND message_id IN ({placeholders})",
                (day.isoformat(), *identifiers),
            )
            return max(0, int(cursor.rowcount or 0))

    def forget_messages(self, day: date, message_ids: Sequence[int]) -> int:
        """Drop failed rows after their final retry, with their failure state."""
        identifiers = [int(value) for value in message_ids]
        if not identifiers:
            return 0
        path = self.path_for(day)
        if not path.exists():
            return 0
        placeholders = ",".join("?" for _ in identifiers)
        with self._open(path) as conn:
            conn.execute(
                f"DELETE FROM transfer_attempts WHERE day = ? AND message_id IN ({placeholders})",
                (day.isoformat(), *identifiers),
            )
            cursor = conn.execute(
                f"DELETE FROM messages WHERE id IN ({placeholders})",
                tuple(identifiers),
            )
        return max(0, int(cursor.rowcount or 0))

    def compact(self, day: date) -> None:
        path = self.path_for(day)
        if not path.exists():
            return
        conn = sqlite3.connect(str(path))
        try:
            conn.execute("VACUUM")
        finally:
            conn.close()

    def count(self, day: date | None = None) -> int:
        path = self.path_for(day or self.day_for())
        if not path.exists():
            return 0
        with self._open(path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM messages").fetchone()
        return int(row[0]) if row else 0

    def delete_day(self, day: date) -> bool:
        path = self.path_for(day)
        removed = False
        for candidate in (
            path,
            Path(str(path) + "-wal"),
            Path(str(path) + "-shm"),
        ):
            try:
                candidate.unlink()
                removed = True
            except FileNotFoundError:
                pass
        return removed

    def delete_messages(self, day: date, message_ids: Sequence[int]) -> int:
        """Delete only the listed rows, leaving concurrent appends intact."""
        identifiers = [int(value) for value in message_ids]
        if not identifiers:
            return 0
        path = self.path_for(day)
        if not path.exists():
            return 0
        placeholders = ",".join("?" for _ in identifiers)
        with self._open(path) as conn:
            cursor = conn.execute(
                f"DELETE FROM messages WHERE id IN ({placeholders})",
                tuple(identifiers),
            )
            return max(0, int(cursor.rowcount or 0))

    @contextmanager
    def _open(self, path: Path):
        conn = self._connect(path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _connect(self, path: Path) -> sqlite3.Connection:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute(f"PRAGMA mmap_size={_MMAP_BYTES}")
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version >= _SCHEMA_VERSION and self.use_fts and not self._has_fts(conn):
            # Fast path: the schema and FTS triggers already exist. Only repair
            # a missing FTS table, which can happen after an interrupted build.
            version = 0
        if version < _SCHEMA_VERSION:
            conn.executescript(_SCHEMA)
            columns = {
                str(row[1])
                for row in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "user_id" not in columns:
                conn.execute(
                    "ALTER TABLE messages ADD COLUMN user_id TEXT NOT NULL DEFAULT 'sora'"
                )
            if self.use_fts:
                try:
                    conn.executescript(_FTS_SCHEMA)
                    conn.execute(
                        "INSERT INTO messages_fts(messages_fts) VALUES('rebuild')"
                    )
                except sqlite3.OperationalError:
                    self.use_fts = False
            if self.use_fts:
                try:
                    conn.executescript(_TRIGRAM_SCHEMA)
                    conn.execute(
                        "INSERT INTO messages_fts_tri(messages_fts_tri) "
                        "VALUES('rebuild')"
                    )
                except sqlite3.OperationalError:
                    # Older SQLite without the trigram tokenizer; LIKE covers it.
                    pass
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        return conn

    @staticmethod
    def _has_fts(conn: sqlite3.Connection) -> bool:
        return DailyStore._has_table(conn, "messages_fts")

    @staticmethod
    def _has_table(conn: sqlite3.Connection, name: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return row is not None


def _tokens(text: str) -> list[str]:
    seen = set()
    out: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out
