"""Offline SQLite maintenance for the active memory database."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .config import MemoryConfig


def optimize_active(config: MemoryConfig, vacuum: bool = False) -> dict[str, Any]:
    path = Path(config.db_path)
    if not path.exists():
        return {"ok": False, "reason": "database does not exist", "path": str(path)}
    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        size_before = path.stat().st_size
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        optimized = _optimize_fts_tables(conn)
        conn.execute("PRAGMA optimize")
        conn.execute("ANALYZE")
        conn.commit()
        if vacuum:
            conn.execute("VACUUM")
            conn.commit()
    finally:
        conn.close()
    return {
        "ok": True,
        "path": str(path),
        "vacuumed": bool(vacuum),
        "bytes_before": size_before,
        "bytes": path.stat().st_size,
        "fts_optimized": optimized,
    }


def _optimize_fts_tables(conn: sqlite3.Connection) -> list[str]:
    """Merge FTS5 b-trees so tombstones from bulk deletes stop wasting pages."""

    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND lower(COALESCE(sql, '')) LIKE '%using fts5%' "
        "ORDER BY name"
    ).fetchall()
    optimized: list[str] = []
    for (name,) in rows:
        table = str(name or "")
        quoted = '"' + table.replace('"', '""') + '"'
        try:
            conn.execute(f"INSERT INTO {quoted}({quoted}) VALUES('optimize')")
        except sqlite3.Error:
            continue
        optimized.append(table)
    return optimized
