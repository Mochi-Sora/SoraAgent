"""Rebuild legacy verbatim memories and clean the legacy entity graph."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

_DAY_IN_ID_RE = re.compile(r"^daily:(\d{4}-\d{2}-\d{2}):")
_DAY_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_LEGACY_KINDS = {"verbatim", "merged", "inferred_link"}
_LINK_KINDS = {"inferred_link"}
_MERGE_KINDS = {"merged"}


@dataclass
class LegacyInventory:
    verbatim_by_day: dict[date, list[dict[str, Any]]] = field(
        default_factory=dict
    )
    merge_by_day: dict[date, list[dict[str, Any]]] = field(default_factory=dict)
    orphan_ids: list[str] = field(default_factory=list)
    verbatim_ids: set[str] = field(default_factory=set)
    merge_ids: set[str] = field(default_factory=set)
    undated_verbatim: int = 0

    @property
    def days(self) -> list[date]:
        return sorted(set(self.verbatim_by_day) | set(self.merge_by_day))

    @property
    def legacy_rows(self) -> int:
        return (
            len(self.verbatim_ids)
            + len(self.merge_ids)
            + len(self.orphan_ids)
            + self.undated_verbatim
        )

    def delete_ids_for_day(self, day: date) -> list[str]:
        ids = [
            str(record.get("id"))
            for record in self.verbatim_by_day.get(day, [])
            if record.get("id")
        ]
        ids.extend(
            str(record.get("id"))
            for record in self.merge_by_day.get(day, [])
            if record.get("id")
        )
        return ids

    def transcript_records(self, day: date) -> list[dict[str, Any]]:
        verbatim = self.verbatim_by_day.get(day)
        if verbatim:
            return verbatim
        return self.merge_by_day.get(day, [])


def metadata_of(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def legacy_kind(record: dict[str, Any]) -> str:
    metadata = metadata_of(record)
    kind = str(metadata.get("sora_kind") or "").strip().lower()
    memory_id = str(record.get("id") or "")
    if kind in _LEGACY_KINDS:
        return kind
    if memory_id.startswith("dream:merge:"):
        return "merged"
    if memory_id.startswith("dream:link:"):
        return "inferred_link"
    return ""


def is_legacy_record(record: dict[str, Any]) -> bool:
    return bool(legacy_kind(record))


def classify_legacy(records: list[dict[str, Any]]) -> LegacyInventory:
    inventory = LegacyInventory()
    for record in records:
        if not isinstance(record, dict) or not record.get("id"):
            continue
        kind = legacy_kind(record)
        if not kind:
            continue
        memory_id = str(record.get("id"))
        if kind in _LINK_KINDS:
            inventory.orphan_ids.append(memory_id)
            continue
        day = record_day(record)
        if kind in _MERGE_KINDS:
            if day is None:
                inventory.orphan_ids.append(memory_id)
                continue
            inventory.merge_by_day.setdefault(day, []).append(record)
            inventory.merge_ids.add(memory_id)
            continue
        inventory.verbatim_ids.add(memory_id)
        if day is None:
            inventory.undated_verbatim += 1
            continue
        inventory.verbatim_by_day.setdefault(day, []).append(record)
    for day_records in inventory.verbatim_by_day.values():
        day_records.sort(key=_record_order)
    for day_records in inventory.merge_by_day.values():
        day_records.sort(key=_record_order)
    inventory.orphan_ids.sort()
    return inventory


def record_day(record: dict[str, Any]) -> date | None:
    metadata = metadata_of(record)
    candidates: list[str] = []
    source_day = str(metadata.get("source_day") or "").strip()
    if source_day:
        candidates.append(source_day)
    memory_id = str(record.get("id") or "")
    match = _DAY_IN_ID_RE.match(memory_id)
    if match:
        candidates.append(match.group(1))
    sources = metadata.get("sources")
    if isinstance(sources, list):
        for source in sources:
            source_match = _DAY_IN_ID_RE.match(str(source or ""))
            if source_match:
                candidates.append(source_match.group(1))
                break
    created = str(record.get("created_at") or "").strip()
    match = _DAY_PREFIX_RE.match(created)
    if match:
        candidates.append(match.group(1))
    for candidate in candidates:
        try:
            return date.fromisoformat(candidate)
        except ValueError:
            continue
    return None


def transcript_rows(
    records: list[dict[str, Any]], day: date, owner_id: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    used_ids: set[int] = set()
    next_id = 1
    for record in sorted(records, key=_record_order):
        metadata = metadata_of(record)
        content = str(record.get("content") or "").strip()
        if not content:
            continue
        raw_id = metadata.get("source_message_id")
        if raw_id is None or raw_id == "":
            turn_id = next_id
        else:
            try:
                turn_id = int(str(raw_id))
            except (TypeError, ValueError):
                turn_id = next_id
        while turn_id in used_ids:
            turn_id += 1
        used_ids.add(turn_id)
        next_id = max(next_id, turn_id + 1)
        role = str(
            metadata.get("sora_role") or record.get("role") or "user"
        ).strip().lower()
        if role not in {"user", "assistant"}:
            role = "user"
        rows.append(
            {
                "id": turn_id,
                "ts": f"{day.isoformat()}T00:00:00+00:00",
                "role": role,
                "content": content,
                "user_id": owner_id,
                "session_id": "default",
            }
        )
    return rows


def cleanup_legacy_graph(
    db_path: Path, keep_memory_ids: list[str]
) -> dict[str, int]:
    """Delete legacy co_occurs edges and entity/memory nodes not in use.

    Must run with the CortexDB sidecar stopped. The caller takes a backup
    before stopping it and restarts it afterwards.
    """

    result = {"nodes_removed": 0, "edges_removed": 0, "protected_entities": 0}
    path = Path(db_path)
    if not path.exists():
        return result
    conn = sqlite3.connect(str(path), timeout=30)
    try:
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if not {"graph_nodes", "graph_edges"} <= tables:
            return result
        cur = conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.execute("DELETE FROM graph_edges WHERE edge_type = 'co_occurs'")
            result["edges_removed"] += max(0, cur.rowcount)
            live_nodes = {f"memory:{memory_id}" for memory_id in keep_memory_ids}
            rows = cur.execute(
                "SELECT id FROM graph_nodes "
                "WHERE node_type = 'memory' OR id LIKE 'memory:%'"
            ).fetchall()
            dead_memory_nodes = [
                str(row[0]) for row in rows if str(row[0]) not in live_nodes
            ]
            _delete_nodes(cur, dead_memory_nodes, result)
            protected: set[str] = set()
            if live_nodes:
                marks = ",".join("?" for _ in live_nodes)
                params = [*sorted(live_nodes), *sorted(live_nodes)]
                for left, right in cur.execute(
                    "SELECT from_node_id, to_node_id FROM graph_edges "
                    f"WHERE edge_type = 'mentions' AND "
                    f"(from_node_id IN ({marks}) OR to_node_id IN ({marks}))",
                    params,
                ):
                    left_id = str(left)
                    right_id = str(right)
                    if left_id in live_nodes:
                        protected.add(right_id)
                    elif right_id in live_nodes:
                        protected.add(left_id)
            result["protected_entities"] = len(protected)
            entity_rows = cur.execute(
                "SELECT id FROM graph_nodes WHERE id LIKE 'entity:%'"
            ).fetchall()
            dead_entities = [
                str(row[0]) for row in entity_rows if str(row[0]) not in protected
            ]
            _delete_nodes(cur, dead_entities, result)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()
    return result


def _delete_nodes(
    cur: sqlite3.Cursor, node_ids: list[str], result: dict[str, int]
) -> None:
    for offset in range(0, len(node_ids), 200):
        chunk = node_ids[offset : offset + 200]
        if not chunk:
            continue
        marks = ",".join("?" for _ in chunk)
        cur.execute(
            f"DELETE FROM graph_edges WHERE from_node_id IN ({marks}) "
            f"OR to_node_id IN ({marks})",
            [*chunk, *chunk],
        )
        result["edges_removed"] += max(0, cur.rowcount)
        cur.execute(
            f"DELETE FROM graph_nodes WHERE id IN ({marks})", chunk
        )
        result["nodes_removed"] += max(0, cur.rowcount)


def _record_order(record: dict[str, Any]) -> tuple[int, str]:
    metadata = metadata_of(record)
    try:
        message_id = int(metadata.get("source_message_id") or 0)
    except (TypeError, ValueError):
        message_id = 0
    return (message_id, str(record.get("id") or ""))
