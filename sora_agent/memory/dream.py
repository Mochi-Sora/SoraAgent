"""Nightly consolidation of daily memory into active memory."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from typing import Any

from .backup import BackupManager
from .client import MemoryBackend
from .config import MemoryConfig
from .consolidate_llm import (
    ConsolidationResult,
    Consolidator,
    HeuristicConsolidator,
    MemoryCandidate,
    memory_id_for,
    normalize_content,
    normalize_timestamp,
    prefilter_turns,
    redact_result,
)
from .daily import DailyStore
from .dedupe import classify_match, is_durable_kind, markers, more_informative
from .entities import clean_entity_name, graph_entity_catalog, valid_entity_name
from .louvain import louvain_communities
from .rebuild import (
    classify_legacy,
    cleanup_legacy_graph,
    is_legacy_record,
    transcript_rows,
)
from .specialists import SpecialistSource

_ARTIFACT_KINDS = {"inferred_link"}
_ARTIFACT_PREFIXES = ("dream:link:",)
# Lifecycle passes apply to every stored memory, not only the dream cohort
# cap, so listing is bounded generously instead of by dream_max_memories.
_LIFECYCLE_LIST_LIMIT = 1_000_000
_NEAR_SEARCH_LIST_LIMIT = 5_000
_HUB_MEMBERS = 100
_MIN_UTC = datetime.min.replace(tzinfo=UTC)


class DreamError(RuntimeError):
    pass


class DreamBusy(DreamError):
    pass


class DreamRunner:
    def __init__(
        self,
        config: MemoryConfig,
        daily: DailyStore,
        backend: MemoryBackend,
        backup: BackupManager | None = None,
        wake: Callable[[dict[str, Any]], str] | None = None,
        consolidator: Consolidator | None = None,
        clock: Callable[[], datetime] | None = None,
        redactor: Callable[[str], str] | None = None,
        specialists: list[SpecialistSource] | None = None,
        sidecar_stop: Callable[[], None] | None = None,
        sidecar_start: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        self.daily = daily
        self.backend = backend
        self.backup = backup or BackupManager(config, clock=clock)
        self.wake = wake
        self.consolidator: Consolidator = consolidator or HeuristicConsolidator(config)
        self.clock = clock or (lambda: datetime.now(UTC))
        self.redactor = redactor
        self.specialists = list(specialists or [])
        self.sidecar_stop = sidecar_stop
        self.sidecar_start = sidecar_start
        self.started = time.monotonic()
        self.report: dict[str, Any] = {}
        self._known_entities_cache: list[dict[str, str]] | None = None
        self._conflicts_written = 0

    def now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def run(self, dry_run: bool = False, include_today: bool = False) -> dict[str, Any]:
        config = self.config
        config.ensure_directories()
        now = self.now()
        self.started = time.monotonic()
        self._conflicts_written = 0
        run_id = (
            now.strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + str(os.getpid())
            + "-"
            + str(time.time_ns() % 1_000_000)
        )
        report: dict[str, Any] = {
            "run_id": run_id,
            "started_at": now.isoformat(),
            "finished_at": "",
            "dry_run": dry_run,
            "consolidated_days": [],
            "actions": [],
            "conflicts": [],
            "communities": [],
            "inferences": [],
            "artifacts_removed": [],
            "errors": [],
            "caps_hit": [],
            "warnings": [],
            "wake_requested": False,
            "wake_response": "",
            "legacy_rebuilt": False,
        }
        self.report = report
        with self._lock():
            backup_enabled = bool(getattr(config, "backup", True))
            if not dry_run and backup_enabled and config.db_path.exists():
                try:
                    manifest = self.backup.snapshot_active()
                    report["actions"].append(
                        {
                            "op": "backup",
                            "phase": "pre_consolidation",
                            "file": manifest.get("file"),
                            "inverse": "restore from this snapshot",
                        }
                    )
                except Exception as exc:
                    raise DreamError("active snapshot failed: " + str(exc)) from exc
            self._consolidate_days(report, now, dry_run, include_today)
            try:
                memories = self.backend.list_memories(_LIFECYCLE_LIST_LIMIT)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append("list memories: " + str(exc))
                memories = []
            by_id = {
                str(item.get("id")): item
                for item in memories
                if isinstance(item, dict) and item.get("id")
            }
            legacy_records = [
                record for record in by_id.values() if is_legacy_record(record)
            ]
            if legacy_records:
                if dry_run:
                    report["warnings"].append(
                        f"legacy memory rows detected: {len(legacy_records)} "
                        "(run sora-memory rebuild)"
                    )
                else:
                    self._rebuild_locked(report, None, dry_run, now)
                    report["legacy_rebuilt"] = True
                    try:
                        memories = self.backend.list_memories(
                            _LIFECYCLE_LIST_LIMIT
                        )
                    except Exception as exc:  # noqa: BLE001
                        report["errors"].append("list memories: " + str(exc))
                        memories = []
                    by_id = {
                        str(item.get("id")): item
                        for item in memories
                        if isinstance(item, dict) and item.get("id")
                    }
            self._decay(report, list(by_id.values()), now, dry_run)
            expired = self._expire(report, list(by_id.values()), now, dry_run)
            remaining = [
                record
                for memory_id, record in by_id.items()
                if memory_id not in expired
            ]
            labels = self._communities_pass(report, remaining, dry_run)
            self._insights_pass(report, remaining, labels, now, dry_run)
            if self.config.dream_rules:
                self._rules(report, dry_run)
            if not dry_run and backup_enabled and config.db_path.exists():
                try:
                    manifest = self.backup.snapshot_active()
                    report["actions"].append(
                        {
                            "op": "backup",
                            "phase": "post_consolidation",
                            "file": manifest.get("file"),
                            "inverse": "restore from this snapshot",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append("post-consolidation snapshot: " + str(exc))
            if not dry_run and hasattr(self.backend, "sweep_expired"):
                try:
                    self.backend.sweep_expired()
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append("sweep_expired: " + str(exc))
            report["finished_at"] = self.now().isoformat()
            report["elapsed_seconds"] = round(time.monotonic() - self.started, 3)
            if self.wake is not None and report["wake_requested"]:
                try:
                    report["wake_response"] = self.wake(report) or ""
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append("wake gate: " + str(exc))
            report["artifacts_cleanup"] = self._cleanup_artifacts(
                report, by_id, dry_run
            )
            self._write_report(report)
            return report

    def rebuild(
        self,
        days: Sequence[date] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        config = self.config
        config.ensure_directories()
        now = self.now()
        self.started = time.monotonic()
        self._conflicts_written = 0
        run_id = (
            now.strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + str(os.getpid())
            + "-"
            + str(time.time_ns() % 1_000_000)
        )
        report: dict[str, Any] = {
            "run_id": run_id,
            "started_at": now.isoformat(),
            "finished_at": "",
            "dry_run": dry_run,
            "mode": "rebuild",
            "consolidated_days": [],
            "actions": [],
            "conflicts": [],
            "communities": [],
            "inferences": [],
            "artifacts_removed": [],
            "errors": [],
            "caps_hit": [],
            "warnings": [],
            "wake_requested": False,
            "wake_response": "",
            "legacy_rebuilt": False,
            "rebuild": {},
        }
        self.report = report
        with self._lock():
            backup_enabled = bool(getattr(config, "backup", True))
            if not dry_run and backup_enabled and config.db_path.exists():
                try:
                    manifest = self.backup.snapshot_active()
                    report["actions"].append(
                        {
                            "op": "backup",
                            "phase": "pre_rebuild",
                            "file": manifest.get("file"),
                            "inverse": "restore from this snapshot",
                        }
                    )
                except Exception as exc:
                    raise DreamError("active snapshot failed: " + str(exc)) from exc
            self._rebuild_locked(report, days, dry_run, now)
            if not dry_run and backup_enabled and config.db_path.exists():
                try:
                    manifest = self.backup.snapshot_active()
                    report["actions"].append(
                        {
                            "op": "backup",
                            "phase": "post_rebuild",
                            "file": manifest.get("file"),
                            "inverse": "restore from this snapshot",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append("post-rebuild snapshot: " + str(exc))
            report["finished_at"] = self.now().isoformat()
            report["elapsed_seconds"] = round(
                time.monotonic() - self.started, 3
            )
            self._write_report(report)
            return report

    def _rebuild_locked(
        self,
        report: dict[str, Any],
        days: Sequence[date] | None,
        dry_run: bool,
        now: datetime,
    ) -> None:
        try:
            memories = self.backend.list_memories(_LIFECYCLE_LIST_LIMIT)
        except Exception as exc:  # noqa: BLE001
            report["errors"].append("rebuild list memories: " + str(exc))
            return
        inventory = classify_legacy(
            [record for record in memories if isinstance(record, dict)]
        )
        wanted = set(days or [])
        selected = [
            day for day in inventory.days if not wanted or day in wanted
        ]
        summary = report.setdefault("rebuild", {})
        summary.update(
            {
                "legacy_rows": inventory.legacy_rows,
                "legacy_days": [day.isoformat() for day in inventory.days],
                "orphans": len(inventory.orphan_ids),
                "undated_verbatim": inventory.undated_verbatim,
                "selected_days": [day.isoformat() for day in selected],
                "days_consolidated": 0,
                "deleted": 0,
                "delete_planned": 0,
                "graph_nodes_removed": 0,
                "graph_edges_removed": 0,
                "dry_run": dry_run,
            }
        )
        succeeded: list[date] = []
        for day in selected:
            rows = transcript_rows(
                inventory.transcript_records(day), day, self.config.owner_id
            )
            if not rows:
                continue
            entry = self._consolidate_group(
                report, "rebuild", "", day, self.config.owner_id, rows, now, dry_run
            )
            report["consolidated_days"].append(entry)
            if not entry.get("failed"):
                succeeded.append(day)
        summary["days_consolidated"] = len(succeeded)
        delete_ids: list[str] = list(inventory.orphan_ids)
        for day in succeeded:
            delete_ids.extend(inventory.delete_ids_for_day(day))
        delete_ids = list(dict.fromkeys(delete_ids))
        summary["delete_planned"] = len(delete_ids)
        if dry_run:
            summary["delete_ids"] = delete_ids
            return
        for memory_id in delete_ids:
            try:
                self.backend.delete_memory(memory_id)
                summary["deleted"] += 1
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"rebuild delete {memory_id}: {exc}")
        self._cleanup_rebuild_graph(report, summary)

    def _cleanup_rebuild_graph(
        self, report: dict[str, Any], summary: dict[str, Any]
    ) -> None:
        if self.sidecar_stop is None or self.sidecar_start is None:
            return
        if not self.config.db_path.exists():
            return
        try:
            keep = [
                str(item.get("id"))
                for item in self.backend.list_memories(_LIFECYCLE_LIST_LIMIT)
                if isinstance(item, dict) and item.get("id")
            ]
        except Exception as exc:  # noqa: BLE001
            report["errors"].append("rebuild graph list memories: " + str(exc))
            return
        stopped = False
        try:
            self.sidecar_stop()
            stopped = True
            counts = cleanup_legacy_graph(self.config.db_path, keep)
            summary["graph_nodes_removed"] = counts["nodes_removed"]
            summary["graph_edges_removed"] = counts["edges_removed"]
            summary["protected_entities"] = counts["protected_entities"]
        except Exception as exc:  # noqa: BLE001
            report["errors"].append("rebuild graph cleanup: " + str(exc))
        finally:
            if stopped:
                try:
                    new_backend = self.sidecar_start()
                    if new_backend is not None:
                        self.backend = new_backend
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append("rebuild sidecar restart: " + str(exc))

    def _consolidate_days(
        self,
        report: dict[str, Any],
        now: datetime,
        dry_run: bool,
        include_today: bool,
    ) -> None:
        for label, store, agent_id in self._sources():
            for day in self._pending_days_for(store, now, include_today):
                if self._over_budget(report):
                    break
                self._consolidate_day(
                    report, label, store, agent_id, day, now, dry_run
                )

    def _consolidate_day(
        self,
        report: dict[str, Any],
        label: str,
        store: DailyStore,
        agent_id: str,
        day: date,
        now: datetime,
        dry_run: bool,
    ) -> None:
        rows = store.read_day(day)
        if not rows:
            report["consolidated_days"].append(
                {
                    "source": label,
                    "day": day.isoformat(),
                    "user_id": "",
                    "messages": 0,
                    "rows_filtered": 0,
                    "items": 0,
                    "saved": 0,
                    "updated": 0,
                    "skipped": 0,
                    "entities": 0,
                    "relations": 0,
                    "consolidated_with": self._mode_label(),
                    "deleted": False,
                    "failed": False,
                }
            )
            return
        if not dry_run and bool(getattr(self.config, "backup", True)):
            try:
                self._backup_day(store, agent_id, day)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(
                    f"backup {label} {day.isoformat()}: {exc}"
                )
                return
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            user_id = str(
                row.get("user_id") or self.config.owner_id or "sora"
            )[:200] or "sora"
            groups.setdefault(user_id, []).append(row)
        entries: list[dict[str, Any]] = []
        failed = False
        for user_id, group_rows in groups.items():
            entry = self._consolidate_group(
                report, label, agent_id, day, user_id, group_rows, now, dry_run
            )
            entries.append(entry)
            if entry.get("failed"):
                failed = True
        report["consolidated_days"].extend(entries)
        if dry_run or failed:
            return
        identifiers = [int(row["id"]) for row in rows]
        store.clear_transfer_failures(day, identifiers)
        store.delete_messages(day, identifiers)
        for entry in entries:
            entry["deleted"] = True

    def _consolidate_group(
        self,
        report: dict[str, Any],
        label: str,
        agent_id: str,
        day: date,
        user_id: str,
        rows: list[dict[str, Any]],
        now: datetime,
        dry_run: bool,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "source": label,
            "day": day.isoformat(),
            "user_id": user_id,
            "messages": len(rows),
            "rows_filtered": 0,
            "items": 0,
            "saved": 0,
            "updated": 0,
            "skipped": 0,
            "conflicts": 0,
            "entities": 0,
            "relations": 0,
            "consolidated_with": self._mode_label(),
            "deleted": False,
            "failed": False,
        }
        turns, filtered = prefilter_turns(
            rows,
            max_rows=self.config.dream_max_rows,
            row_max_chars=self.config.dream_row_max_chars,
        )
        entry["rows_filtered"] = filtered
        if not turns:
            return entry
        try:
            result = self.consolidator(day, turns, self._known_entities())
        except Exception as exc:  # noqa: BLE001 - keep daily rows for retry
            report["errors"].append(
                f"consolidate {label} {day.isoformat()}: {exc}"
            )
            entry["failed"] = True
            return entry
        result = redact_result(result, self.redactor)
        report["warnings"].extend(result.warnings)
        entry["entities"] = len(result.entities)
        entry["relations"] = len(result.relations)
        session_id = str(rows[0].get("session_id") or "")
        if agent_id:
            session_id = f"specialist:{agent_id}"
        elif not session_id:
            session_id = "default"
        payloads = [
            self._memory_payload(
                candidate, result, day, now, user_id, session_id, agent_id
            )
            for candidate in result.memories
        ]
        payloads = _merge_batch_duplicates(
            payloads, self.config.consolidate_merge_jaccard
        )
        entry["items"] = len(payloads)
        if dry_run:
            entry["planned"] = [
                {
                    "memory_id": payload["memory_id"],
                    "kind": payload["metadata"].get("kind"),
                    "content": payload["content"],
                    "importance": payload["importance"],
                    "entities": [
                        item["name"] for item in payload.get("entities", [])
                    ],
                    "relations": [
                        item["type"] for item in payload.get("relations", [])
                    ],
                }
                for payload in payloads
            ]
            for payload in payloads:
                report["actions"].append(
                    {
                        "op": "dry_run",
                        "memory_id": payload["memory_id"],
                        "kind": payload["metadata"].get("kind"),
                    }
                )
            return entry
        for payload in payloads:
            if not self._apply_payload(report, entry, payload):
                return entry
        return entry

    def _apply_payload(
        self,
        report: dict[str, Any],
        entry: dict[str, Any],
        payload: dict[str, Any],
    ) -> bool:
        """Write one consolidated memory; False keeps the daily rows."""

        memory_id = payload["memory_id"]
        try:
            existing = self.backend.get_memory(memory_id)
            if existing is not None:
                self._update_existing(report, entry, payload, existing, "exact")
                return True
            match = self._find_near_match(payload)
            if match is not None:
                kind, record = match
                if kind == "conflict":
                    return self._resolve_conflict(report, entry, payload, record)
                self._update_existing(report, entry, payload, record, "near")
                return True
            self._save_new(report, entry, payload)
            return True
        except Exception as exc:  # noqa: BLE001 - keep daily rows for retry
            self._record_error(report, entry, "save", memory_id, exc)
            return False

    def _find_near_match(
        self, payload: dict[str, Any]
    ) -> tuple[str, dict[str, Any]] | None:
        content = str(payload.get("content") or "")
        user_id = str(payload.get("user_id") or "")
        threshold = self.config.consolidate_merge_jaccard
        for record in self._near_candidates(content, user_id):
            if not isinstance(record, dict) or not record.get("id"):
                continue
            if str(record.get("id")) == payload["memory_id"]:
                continue
            metadata = _metadata(record)
            if metadata.get("sora_kind") != "consolidated":
                continue
            if _is_artifact(str(record["id"]), _kind(metadata), metadata):
                continue
            record_user = _record_user_id(record, "")
            if record_user and record_user != user_id:
                continue
            kind = classify_match(
                str(record.get("content") or ""), content, threshold
            )
            if kind is not None:
                return kind, record
        return None

    def _near_candidates(
        self, content: str, user_id: str
    ) -> list[dict[str, Any]]:
        search = getattr(self.backend, "search_memory", None)
        if callable(search):
            try:
                response = search(
                    content,
                    top_k=5,
                    user_id=user_id,
                    scope="user",
                    retrieval_mode="lexical",
                )
            except Exception as exc:  # noqa: BLE001 - fall back to listing
                report = self.report
                report.setdefault("warnings", []).append(
                    "dedupe search failed: " + str(exc)
                )
            else:
                results = (
                    response.get("results")
                    if isinstance(response, dict)
                    else None
                )
                if isinstance(results, list):
                    return [
                        hit["memory"]
                        for hit in results
                        if isinstance(hit, dict)
                        and isinstance(hit.get("memory"), dict)
                    ]
        try:
            return list(self.backend.list_memories(_NEAR_SEARCH_LIST_LIMIT))
        except Exception as exc:  # noqa: BLE001 - dedupe is best-effort
            report = self.report
            report.setdefault("warnings", []).append(
                "dedupe listing failed: " + str(exc)
            )
            return []

    def _update_existing(
        self,
        report: dict[str, Any],
        entry: dict[str, Any],
        payload: dict[str, Any],
        existing: dict[str, Any],
        match: str,
    ) -> None:
        memory_id = str(existing.get("id") or payload["memory_id"])
        old_content = str(existing.get("content") or "")
        content = more_informative(old_content, str(payload.get("content") or ""))
        metadata = _merge_metadata(existing, payload)
        importance = max(_importance(existing), float(payload["importance"]))
        updates: dict[str, Any] = {
            "importance": importance,
            "metadata": metadata,
        }
        if content and content != old_content:
            updates["content"] = content
        if metadata.get("durable"):
            updates["ttl_seconds"] = 0
        elif payload.get("ttl_seconds"):
            updates["ttl_seconds"] = int(payload["ttl_seconds"])
        self.backend.update_memory(memory_id, **updates)
        entry["updated"] += 1
        report["actions"].append(
            {
                "op": "update",
                "memory_id": memory_id,
                "kind": payload["metadata"].get("kind"),
                "match": match,
            }
        )

    def _save_new(
        self,
        report: dict[str, Any],
        entry: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        self.backend.save_memory(payload)
        entry["saved"] += 1
        report["actions"].append(
            {
                "op": "save",
                "memory_id": payload["memory_id"],
                "kind": payload["metadata"].get("kind"),
            }
        )

    def _resolve_conflict(
        self,
        report: dict[str, Any],
        entry: dict[str, Any],
        payload: dict[str, Any],
        existing: dict[str, Any],
    ) -> bool:
        if self._conflicts_written >= self.config.dream_max_conflicts:
            if "dream_max_conflicts" not in report["caps_hit"]:
                report["caps_hit"].append("dream_max_conflicts")
            entry["skipped"] += 1
            report["actions"].append(
                {
                    "op": "conflict_skipped",
                    "memory_id": str(existing.get("id") or ""),
                    "candidate": payload["memory_id"],
                }
            )
            return True
        existing_id = str(existing.get("id") or "")
        existing_content = str(existing.get("content") or "")
        conflict = self._conflict_payload(payload, existing_id, existing_content)
        try:
            self.backend.save_memory(conflict)
            refreshed = dict(payload)
            metadata = dict(payload.get("metadata") or {})
            metadata["supersedes"] = existing_id
            refreshed["metadata"] = metadata
            self.backend.save_memory(refreshed)
            if existing_id:
                self.backend.delete_memory(existing_id)
        except Exception as exc:  # noqa: BLE001 - keep daily rows for retry
            self._record_error(report, entry, "conflict", conflict["memory_id"], exc)
            return False
        self._conflicts_written += 1
        entry["saved"] += 1
        entry["conflicts"] += 1
        report["conflicts"].append(
            {
                "memory_id": conflict["memory_id"],
                "superseded_id": existing_id,
                "new_id": payload["memory_id"],
                "existing": _brief(existing_content),
                "candidate": _brief(str(payload.get("content") or "")),
            }
        )
        report["wake_requested"] = True
        report["actions"].append(
            {
                "op": "save",
                "memory_id": payload["memory_id"],
                "kind": payload["metadata"].get("kind"),
                "match": "conflict",
            }
        )
        report["actions"].append(
            {
                "op": "supersede",
                "memory_id": existing_id,
                "replaced_by": payload["memory_id"],
            }
        )
        return True

    def _conflict_payload(
        self,
        payload: dict[str, Any],
        existing_id: str,
        existing_content: str,
    ) -> dict[str, Any]:
        old = existing_content.strip()
        new = str(payload.get("content") or "").strip()
        digest = hashlib.sha256(
            (normalize_content(old) + "\n" + normalize_content(new)).encode("utf-8")
        ).hexdigest()[:16]
        source_metadata = dict(payload.get("metadata") or {})
        metadata: dict[str, Any] = {
            "sora_kind": "conflict",
            "sora_memory_kind": "conflict",
            "kind": "conflict",
            "durable": True,
            "wake_requested": True,
            "conflict": {
                "existing_id": existing_id,
                "existing_content": old,
                "candidate_content": new,
                "existing_markers": sorted(markers(old)),
                "candidate_markers": sorted(markers(new)),
            },
            "source_day": source_metadata.get("source_day", ""),
            "source_days": list(source_metadata.get("source_days") or []),
            "source_ids": list(source_metadata.get("source_ids") or []),
            "observed_at": source_metadata.get("observed_at", ""),
            "last_seen": source_metadata.get("last_seen", ""),
            "last_decay": source_metadata.get("last_decay", ""),
            "dream_last_run": source_metadata.get("dream_last_run", ""),
            "dream_run_id": source_metadata.get("dream_run_id", ""),
        }
        if source_metadata.get("profile_redacted"):
            metadata["profile_redacted"] = True
        content = (
            f'Conflicting memory needs confirmation: "{_brief(old, 400)}" '
            f'vs "{_brief(new, 400)}"'
        )
        return {
            "memory_id": "dream:conflict:" + digest,
            "user_id": payload["user_id"],
            "session_id": payload["session_id"],
            "scope": "user",
            "role": "memory",
            "content": content,
            "importance": 0.8,
            "metadata": metadata,
        }

    def _record_error(
        self,
        report: dict[str, Any],
        entry: dict[str, Any],
        op: str,
        memory_id: str,
        exc: Exception,
    ) -> None:
        report["errors"].append(
            f"consolidate {entry['source']} {entry['day']}: {op} {memory_id}: {exc}"
        )
        entry["failed"] = True

    def _memory_payload(
        self,
        candidate: MemoryCandidate,
        result: ConsolidationResult,
        day: date,
        now: datetime,
        user_id: str,
        session_id: str,
        agent_id: str,
    ) -> dict[str, Any]:
        entity_map = {entity.name.casefold(): entity for entity in result.entities}
        ordered_names: list[str] = []
        for name in candidate.entities:
            entity = entity_map.get(name.casefold())
            if entity is not None and entity.name not in ordered_names:
                ordered_names.append(entity.name)
        relations_payload: list[dict[str, str]] = []
        for relation in candidate.relations:
            source = entity_map.get(relation.source.casefold())
            target = entity_map.get(relation.target.casefold())
            if source is None or target is None:
                continue
            for entity in (source, target):
                if entity.name not in ordered_names:
                    ordered_names.append(entity.name)
            relations_payload.append(
                {"from": source.name, "to": target.name, "type": relation.type}
            )
        metadata: dict[str, Any] = {
            "sora_kind": "consolidated",
            "sora_memory_kind": candidate.kind,
            "kind": candidate.kind,
            "source": "specialist" if agent_id else "dream",
            "source_day": day.isoformat(),
            "source_days": [day.isoformat()],
            "source_ids": list(candidate.source_ids),
            "observed_at": normalize_timestamp(candidate.observed_at, day),
            "last_seen": now.isoformat(),
            "last_decay": now.isoformat(),
            "dream_last_run": now.isoformat(),
            "dream_run_id": str(self.report.get("run_id") or ""),
        }
        if ordered_names:
            metadata["entities"] = ordered_names
        if candidate.topics:
            metadata["topics"] = list(candidate.topics)
        if candidate.quote:
            metadata["quote"] = candidate.quote
        if candidate.profile_redacted:
            metadata["profile_redacted"] = True
        if agent_id:
            metadata["specialist_id"] = agent_id
            metadata["specialist_name"] = self._specialist_name(agent_id)
        ttl_seconds = 0
        if is_durable_kind(candidate.kind):
            metadata["durable"] = True
        elif self.config.ttl_days > 0:
            expires_moment = datetime.combine(
                day + timedelta(days=self.config.ttl_days),
                clock_time(hour=0, minute=0),
                tzinfo=UTC,
            )
            metadata["sora_expires_at"] = expires_moment.isoformat()
            ttl_seconds = max(1, int((expires_moment - now).total_seconds()))
        payload: dict[str, Any] = {
            "memory_id": memory_id_for(candidate.content),
            "user_id": user_id,
            "session_id": session_id,
            "scope": "user",
            "role": "memory",
            "content": candidate.content,
            "importance": candidate.importance,
            "metadata": metadata,
        }
        if ttl_seconds:
            payload["ttl_seconds"] = ttl_seconds
        if ordered_names:
            payload["entities"] = [
                {
                    "name": entity_map[name.casefold()].name,
                    "type": entity_map[name.casefold()].type,
                }
                for name in ordered_names
            ]
        if relations_payload:
            payload["relations"] = relations_payload
        return payload

    def _known_entities(self) -> list[dict[str, str]]:
        if self._known_entities_cache is not None:
            return self._known_entities_cache
        result: list[dict[str, str]] = []
        call = getattr(self.backend, "call_tool", None)
        payload: Any = None
        if callable(call):
            try:
                payload = call("graph_list_all", {"limit": 5000})
            except Exception:  # noqa: BLE001 - graph context is optional
                payload = None
        result = [
            {"name": item["name"], "type": item["type"]}
            for item in graph_entity_catalog(payload)[:60]
        ]
        self._known_entities_cache = result
        return result

    def _mode_label(self) -> str:
        if isinstance(self.consolidator, HeuristicConsolidator):
            return "heuristic"
        return "llm"

    def _sources(self):
        yield "main", self.daily, ""
        for source in self.specialists:
            yield f"specialist:{source.agent_id}", source.store, source.agent_id

    def _pending_days_for(
        self, store: DailyStore, now: datetime, include_today: bool
    ) -> list[date]:
        pending = store.pending_days(now)
        if include_today and store.count() > 0:
            today = store.day_for(now)
            if today not in pending:
                pending.append(today)
        return sorted(pending)

    def _backup_day(self, store: DailyStore, agent_id: str, day: date) -> None:
        source = store.path_for(day)
        if agent_id:
            self.backup.snapshot_specialist_daily(agent_id, source, day)
        else:
            self.backup.snapshot_daily(source, day)

    def _specialist_name(self, agent_id: str) -> str:
        for source in self.specialists:
            if source.agent_id == agent_id:
                return source.name or source.agent_id
        return agent_id

    def _graph(self, records: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
        return self._native_graph(records)

    def _native_graph(
        self, records: list[dict[str, Any]]
    ) -> list[tuple[str, str, float]]:
        """Project CortexDB's entity graph onto this dream cohort.

        The sidecar exposes memory -> entity ``mentions`` edges.  Two memories
        are neighbors when they mention the same entity; the edge weight is
        the number of shared entities.  A backend without graph tools (or a
        sidecar without a graph) falls back to the lexical graph.
        """
        call = getattr(self.backend, "call_tool", None)
        if not callable(call):
            return []
        try:
            payload = call("graph_list_all", {"limit": 5000})
        except Exception:  # noqa: BLE001 - graph projection is optional
            return []
        if not isinstance(payload, dict):
            return []
        edges = payload.get("edges")
        if not isinstance(edges, list) or not edges:
            return []
        wanted = {str(item.get("id")) for item in records}
        mentions: dict[str, set[str]] = {}
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            if str(edge.get("type") or "") != "mentions":
                continue
            left = str(edge.get("from") or "")
            right = str(edge.get("to") or "")
            if left.startswith("memory:"):
                memory_id = left[len("memory:") :]
                entity = right
            elif right.startswith("memory:"):
                memory_id = right[len("memory:") :]
                entity = left
            else:
                continue
            if memory_id not in wanted or not entity.startswith("entity:"):
                continue
            mentions.setdefault(memory_id, set()).add(entity)
        by_entity: dict[str, list[str]] = {}
        for memory_id, entities in mentions.items():
            for entity in entities:
                by_entity.setdefault(entity, []).append(memory_id)
        weights: dict[tuple[str, str], float] = {}
        for entity_memories in by_entity.values():
            members = sorted(set(entity_memories))
            if len(members) < 2:
                continue
            # Avoid a quadratic blow-up from a pathological hub.
            if len(members) > 100:
                continue
            for index, left in enumerate(members):
                for right in members[index + 1 :]:
                    key = (left, right)
                    weights[key] = weights.get(key, 0.0) + 1.0
        return sorted(
            (left, right, weight) for (left, right), weight in weights.items()
        )

    def _communities_pass(
        self,
        report: dict[str, Any],
        records: list[dict[str, Any]],
        dry_run: bool,
    ) -> dict[str, int]:
        if not records:
            return {}
        edges = self._graph(records)
        if not edges:
            return {}
        labels = louvain_communities(edges)
        if not labels:
            return {}
        self._communities(report, records, labels, dry_run)
        return labels

    def _communities(
        self,
        report: dict[str, Any],
        records: list[dict[str, Any]],
        communities: dict[str, int],
        dry_run: bool,
    ) -> None:
        groups: dict[int, list[str]] = {}
        for memory_id, label in communities.items():
            groups.setdefault(int(label), []).append(memory_id)
        by_id = {str(record.get("id")): record for record in records}
        report["communities"] = [
            {
                "label": label,
                "members": sorted(members),
                "entities": _top_values(
                    (by_id.get(member) for member in members), "entities"
                ),
                "topics": _top_values(
                    (by_id.get(member) for member in members), "topics"
                ),
            }
            for label, members in sorted(groups.items())
        ]
        updated = 0
        for record in records:
            memory_id = str(record.get("id"))
            label = communities.get(memory_id)
            if label is None or updated >= self.config.dream_max_updates:
                continue
            metadata = _metadata(record)
            if metadata.get("dream_community") == label:
                continue
            report["actions"].append(
                {
                    "op": "community",
                    "memory_id": memory_id,
                    "community": label,
                    "inverse": "remove dream_community",
                }
            )
            updated += 1
            if dry_run:
                continue
            try:
                self.backend.update_memory(
                    memory_id, metadata={"dream_community": label}
                )
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(
                    f"community {memory_id}: {exc}"
                )

    def _insights_pass(
        self,
        report: dict[str, Any],
        records: list[dict[str, Any]],
        labels: dict[str, int],
        now: datetime,
        dry_run: bool,
    ) -> None:
        if dry_run or self.config.dream_max_insights <= 0:
            return
        judge = getattr(self.consolidator, "judge_insights", None)
        if not callable(judge):
            return
        candidates, allowed = self._insight_candidates(records, labels)
        if not candidates:
            return
        try:
            result = judge(candidates)
        except Exception as exc:  # noqa: BLE001 - insights are optional
            report["warnings"].append("insights: " + str(exc))
            return
        report["warnings"].extend(getattr(result, "warnings", ()) or ())
        insights = list(getattr(result, "insights", ()) or ())[
            : self.config.dream_max_insights
        ]
        if not insights:
            return
        by_id = {str(record.get("id")): record for record in records}
        redactor = self.redactor
        for insight in insights:
            content = str(getattr(insight, "content", "") or "").strip()
            if not content:
                continue
            if redactor is not None:
                redacted = redactor(content)
                if not isinstance(redacted, str) or not redacted.strip():
                    continue
                content = " ".join(redacted.split())
            source_ids = [
                str(value)
                for value in getattr(insight, "source_ids", ()) or ()
                if str(value) in allowed and str(value) in by_id
            ]
            if not source_ids:
                continue
            payload = self._insight_payload(
                insight,
                content,
                source_ids,
                [by_id[source_id] for source_id in source_ids],
                now,
            )
            memory_id = payload["memory_id"]
            try:
                existing = self.backend.get_memory(memory_id)
                if existing is not None:
                    metadata = _merge_metadata(existing, payload)
                    importance = max(
                        _importance(existing), float(payload["importance"])
                    )
                    self.backend.update_memory(
                        memory_id, importance=importance, metadata=metadata
                    )
                    action = "update"
                else:
                    self.backend.save_memory(payload)
                    action = "save"
            except Exception as exc:  # noqa: BLE001 - insights are optional
                report["errors"].append(f"insight {memory_id}: {exc}")
                continue
            report["inferences"].append(
                {
                    "memory_id": memory_id,
                    "kind": "insight",
                    "content": _brief(content),
                    "confidence": payload["metadata"].get("confidence"),
                    "source_ids": source_ids,
                }
            )
            report["actions"].append(
                {"op": "insight", "action": action, "memory_id": memory_id}
            )

    def _insight_candidates(
        self,
        records: list[dict[str, Any]],
        labels: dict[str, int],
    ) -> tuple[list[dict[str, Any]], set[str]]:
        consolidated: dict[str, dict[str, Any]] = {}
        for record in records:
            memory_id = str(record.get("id") or "")
            metadata = _metadata(record)
            if not memory_id or metadata.get("sora_kind") != "consolidated":
                continue
            entities = [
                str(name).casefold()
                for name in metadata.get("entities") or []
                if str(name).strip()
            ]
            if not entities:
                continue
            consolidated[memory_id] = {
                "record": record,
                "entities": entities,
                "user_id": _record_user_id(record, self.config.owner_id),
                "community": labels.get(memory_id),
            }
        by_entity: dict[str, list[str]] = {}
        for memory_id, item in consolidated.items():
            for entity in item["entities"]:
                by_entity.setdefault(entity, []).append(memory_id)
        adjacency: dict[str, set[str]] = {
            memory_id: set() for memory_id in consolidated
        }
        for members in by_entity.values():
            if len(members) < 2 or len(members) > _HUB_MEMBERS:
                continue
            for index, left in enumerate(members):
                for right in members[index + 1 :]:
                    adjacency[left].add(right)
                    adjacency[right].add(left)
        candidates: list[dict[str, Any]] = []
        allowed: set[str] = set()
        ids = sorted(consolidated)
        for index, left in enumerate(ids):
            left_item = consolidated[left]
            label = left_item["community"]
            if label is None:
                continue
            for right in ids[index + 1 :]:
                right_item = consolidated[right]
                if right_item["community"] != label:
                    continue
                if right_item["user_id"] != left_item["user_id"]:
                    continue
                if right in adjacency[left]:
                    continue
                if len(adjacency[left] & adjacency[right]) < 2:
                    continue
                candidates.append(
                    {
                        "community": label,
                        "memories": [
                            _insight_memory_view(left, left_item["record"]),
                            _insight_memory_view(right, right_item["record"]),
                        ],
                    }
                )
                allowed.add(left)
                allowed.add(right)
                if len(candidates) >= self.config.dream_max_inference_candidates:
                    return candidates, allowed
        return candidates, allowed

    def _insight_payload(
        self,
        insight: Any,
        content: str,
        source_ids: list[str],
        sources: list[dict[str, Any]],
        now: datetime,
    ) -> dict[str, Any]:
        confidence = max(
            0.0, min(1.0, float(getattr(insight, "confidence", 0.0) or 0.0))
        )
        entity_names: list[str] = []
        redactor = self.redactor
        for raw_name in getattr(insight, "entity_names", ()) or ():
            name = clean_entity_name(str(raw_name or ""))
            if not valid_entity_name(name) or name in entity_names:
                continue
            if redactor is not None and redactor(name) != name:
                continue
            entity_names.append(name)
        days: list[str] = []
        observed_values: list[str] = []
        for source in sources:
            source_metadata = _metadata(source)
            for day in source_metadata.get("source_days") or []:
                if str(day) and str(day) not in days:
                    days.append(str(day))
            single_day = str(source_metadata.get("source_day") or "").strip()
            if single_day and single_day not in days:
                days.append(single_day)
            observed = str(source_metadata.get("observed_at") or "").strip()
            if observed:
                observed_values.append(observed)
        observed_at = max(observed_values) if observed_values else now.date().isoformat()
        metadata: dict[str, Any] = {
            "sora_kind": "consolidated",
            "sora_memory_kind": "insight",
            "kind": "insight",
            "origin": "inference",
            "source": "dream",
            "source_day": now.date().isoformat(),
            "source_days": sorted(days) or [now.date().isoformat()],
            "source_ids": list(source_ids),
            "observed_at": normalize_timestamp(observed_at, now.date()),
            "last_seen": now.isoformat(),
            "last_decay": now.isoformat(),
            "dream_last_run": now.isoformat(),
            "dream_run_id": str(self.report.get("run_id") or ""),
            "confidence": round(confidence, 3),
        }
        if entity_names:
            metadata["entities"] = entity_names
        payload: dict[str, Any] = {
            "memory_id": memory_id_for(content),
            "user_id": _record_user_id(sources[0], self.config.owner_id),
            "session_id": str(sources[0].get("session_id") or "default"),
            "scope": "user",
            "role": "memory",
            "content": content,
            "importance": round(min(0.7, max(0.5, 0.5 + 0.2 * confidence)), 3),
            "metadata": metadata,
        }
        if self.config.ttl_days > 0:
            expires_moment = datetime.combine(
                now.date() + timedelta(days=self.config.ttl_days),
                clock_time(hour=0, minute=0),
                tzinfo=UTC,
            )
            metadata["sora_expires_at"] = expires_moment.isoformat()
            payload["ttl_seconds"] = max(
                1, int((expires_moment - now).total_seconds())
            )
        if entity_names:
            type_map = {
                entity["name"].casefold(): entity.get("type") or "topic"
                for entity in self._known_entities()
            }
            payload["entities"] = [
                {
                    "name": name,
                    "type": type_map.get(name.casefold(), "topic"),
                }
                for name in entity_names
            ]
        return payload

    def _rules(self, report: dict[str, Any], dry_run: bool) -> None:
        try:
            preview = self.backend.rules_apply(
                rules=list(self.config.dream_rules),
                dry_run=True,
                max_derived=1000,
            )
            report["actions"].append(
                {"op": "rules_preview", "result": preview}
            )
            if not dry_run:
                applied = self.backend.rules_apply(
                    rules=list(self.config.dream_rules),
                    dry_run=False,
                    max_derived=1000,
                )
                report["actions"].append(
                    {
                        "op": "rules_apply",
                        "result": applied,
                        "inverse": "inference_explain",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            report["errors"].append("rules_apply: " + str(exc))

    def _decay(
        self,
        report: dict[str, Any],
        records: list[dict[str, Any]],
        now: datetime,
        dry_run: bool,
    ) -> None:
        updates = 0
        # Rotate the capped pass so every memory is reached over time: records
        # that have never decayed (or decayed longest ago) go first.
        ordered = sorted(
            records,
            key=lambda record: (
                _timestamp_or_min(_metadata(record).get("last_decay")),
                str(record.get("id")),
            ),
        )
        for record in ordered:
            if updates >= self.config.dream_max_updates:
                report["caps_hit"].append("dream_max_updates")
                break
            memory_id = str(record.get("id"))
            metadata = _metadata(record)
            if metadata.get("durable"):
                continue
            last = metadata.get("last_decay")
            if last:
                try:
                    if _parse_iso(str(last)).date() >= now.date():
                        continue
                except (TypeError, ValueError):
                    pass
            previous = _importance(record)
            candidate = max(
                self.config.dream_min_importance,
                round(previous * self.config.dream_decay, 4),
            )
            if candidate >= previous:
                continue
            report["actions"].append(
                {
                    "op": "decay",
                    "memory_id": memory_id,
                    "from": previous,
                    "to": candidate,
                    "inverse": previous,
                }
            )
            updates += 1
            if dry_run:
                continue
            try:
                self.backend.update_memory(
                    memory_id,
                    importance=candidate,
                    metadata={
                        "last_decay": now.isoformat(),
                        "last_decay_from": previous,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"decay {memory_id}: {exc}")

    def _expire(
        self,
        report: dict[str, Any],
        records: list[dict[str, Any]],
        now: datetime,
        dry_run: bool,
    ) -> set[str]:
        removed = 0
        removed_ids: set[str] = set()
        expiring: list[tuple[datetime, dict[str, Any]]] = []
        for record in records:
            moment = _expiry_moment(record, self.config.ttl_days)
            if moment is None or moment > now:
                continue
            expiring.append((moment, record))
        # Earliest expiry first keeps the capped pass deterministic and lets
        # the next run continue with whatever did not fit in this one.
        expiring.sort(key=lambda item: (item[0], str(item[1].get("id"))))
        for _, record in expiring:
            if removed >= self.config.dream_max_updates:
                report["caps_hit"].append("dream_max_updates")
                break
            memory_id = str(record.get("id"))
            report["actions"].append(
                {
                    "op": "expire",
                    "memory_id": memory_id,
                    "inverse": "restore saved content",
                }
            )
            removed += 1
            removed_ids.add(memory_id)
            if dry_run:
                continue
            try:
                self.backend.delete_memory(memory_id)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"expire {memory_id}: {exc}")
        return removed_ids

    def _cleanup_artifacts(
        self,
        report: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        dry_run: bool,
    ) -> dict[str, Any]:
        """Remove transient dream artifacts after their report is complete."""

        expired = {
            str(action.get("memory_id"))
            for action in report["actions"]
            if action.get("op") == "expire"
        }
        planned = 0
        removed = 0
        for memory_id in sorted(by_id):
            record = by_id[memory_id]
            kind = _kind(_metadata(record))
            if (
                not _is_artifact(memory_id, kind, _metadata(record))
                or memory_id in expired
            ):
                continue
            planned += 1
            report["actions"].append(
                {
                    "op": "cleanup",
                    "memory_id": memory_id,
                    "kind": kind,
                    "inverse": "recreate from the dream report and sources",
                }
            )
            if dry_run:
                continue
            try:
                self.backend.delete_memory(memory_id)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"cleanup {memory_id}: {exc}")
                continue
            report["artifacts_removed"].append(memory_id)
            removed += 1
        return {"planned": planned, "removed": removed, "dry_run": dry_run}

    def _pending_days(self, now: datetime, include_today: bool) -> list[date]:
        pending = self.daily.pending_days(now)
        if include_today and self.daily.day_for(now) not in pending:
            pending.append(self.daily.day_for(now))
        return sorted(pending)

    def _over_budget(self, report: dict[str, Any]) -> bool:
        if time.monotonic() - self.started >= self.config.dream_budget_seconds:
            report["caps_hit"].append("time_budget")
            return True
        return False

    def _write_report(self, report: dict[str, Any]) -> None:
        self.config.ensure_directories()
        path = self.config.report_dir / (report["run_id"] + ".json")
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        try:
            temp.chmod(0o600)
        except OSError:
            pass
        os.replace(str(temp), str(path))
        report["report_path"] = str(path)

    @contextmanager
    def _lock(self):
        self.config.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config.lock_path, "a+") as handle:
            try:
                if os.name == "nt":
                    import msvcrt

                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    except OSError as exc:
                        raise DreamBusy("another dream is running") from exc
                else:
                    import fcntl

                    try:
                        fcntl.flock(
                            handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                        )
                    except OSError as exc:
                        raise DreamBusy("another dream is running") from exc
                yield
            finally:
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _timestamp_or_min(value: Any) -> datetime:
    if not value:
        return _MIN_UTC
    try:
        return _parse_iso(str(value))
    except (TypeError, ValueError):
        return _MIN_UTC


def _expiry_moment(
    record: dict[str, Any], ttl_days: int
) -> datetime | None:
    metadata = _metadata(record)
    if metadata.get("durable"):
        return None
    expires = (
        record.get("expires_at")
        or metadata.get("sora_expires_at")
        or metadata.get("expires_at")
    )
    if not expires and ttl_days > 0:
        source_day = str(metadata.get("source_day") or "").strip()
        if source_day:
            try:
                expires = (
                    date.fromisoformat(source_day) + timedelta(days=ttl_days)
                ).isoformat()
            except ValueError:
                expires = None
    if not expires:
        return None
    try:
        return _parse_iso(str(expires))
    except (TypeError, ValueError):
        return None


def _merge_metadata(existing: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    old = dict(_metadata(existing))
    new = dict(payload.get("metadata") or {})
    merged: dict[str, Any] = {**old, **new}
    days: list[str] = []
    old_days = old.get("source_days")
    if isinstance(old_days, list):
        candidates = [str(item) for item in old_days if item]
    elif old.get("source_day"):
        candidates = [str(old.get("source_day"))]
    else:
        candidates = []
    new_days = new.get("source_days")
    if isinstance(new_days, list):
        candidates.extend(str(item) for item in new_days if item)
    for item in candidates:
        if item not in days:
            days.append(item)
    if days:
        merged["source_days"] = sorted(days)
    source_ids = _union_values(old.get("source_ids"), new.get("source_ids"))
    if source_ids:
        merged["source_ids"] = source_ids
    entity_names = _union_values(old.get("entities"), new.get("entities"))
    if entity_names:
        merged["entities"] = entity_names
    topics = _union_values(old.get("topics"), new.get("topics"))
    if topics:
        merged["topics"] = topics
    old_observed = _timestamp_or_min(old.get("observed_at"))
    new_observed = _timestamp_or_min(new.get("observed_at"))
    if old.get("observed_at") and (
        not new.get("observed_at") or old_observed <= new_observed
    ):
        merged["observed_at"] = old.get("observed_at")
    if old.get("durable") or new.get("durable"):
        merged["durable"] = True
        merged.pop("sora_expires_at", None)
    if old.get("profile_redacted") or new.get("profile_redacted"):
        merged["profile_redacted"] = True
    return merged


def _union_values(
    old: Any, new: Any
) -> list[Any]:
    merged: list[Any] = []
    for source in (old, new):
        if isinstance(source, list):
            for item in source:
                if item not in merged:
                    merged.append(item)
    return merged


def _merge_batch_duplicates(
    payloads: list[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    """Fold near-duplicate candidates of one batch before any write."""

    prepared: list[dict[str, Any]] = []
    for payload in payloads:
        duplicate_of = None
        for existing in prepared:
            if existing.get("user_id") != payload.get("user_id"):
                continue
            if (
                classify_match(
                    str(existing.get("content") or ""),
                    str(payload.get("content") or ""),
                    threshold,
                )
                == "duplicate"
            ):
                duplicate_of = existing
                break
        if duplicate_of is None:
            prepared.append(payload)
        else:
            _merge_payloads(duplicate_of, payload)
    return prepared


def _merge_payloads(primary: dict[str, Any], incoming: dict[str, Any]) -> None:
    content = more_informative(
        str(primary.get("content") or ""), str(incoming.get("content") or "")
    )
    if content != str(primary.get("content") or ""):
        primary["content"] = content
        primary["memory_id"] = memory_id_for(content)
    primary["importance"] = max(
        float(primary.get("importance") or 0.0),
        float(incoming.get("importance") or 0.0),
    )
    primary["metadata"] = _merge_metadata(primary, incoming)
    primary["entities"] = _union_entities(
        primary.get("entities"), incoming.get("entities")
    )
    primary["relations"] = _union_relations(
        primary.get("relations"), incoming.get("relations")
    )
    if primary["metadata"].get("durable"):
        primary.pop("ttl_seconds", None)
    elif incoming.get("ttl_seconds"):
        primary["ttl_seconds"] = max(
            int(primary.get("ttl_seconds") or 0), int(incoming["ttl_seconds"])
        )


def _union_entities(old: Any, new: Any) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in (old, new):
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            key = name.casefold()
            if not name or key in seen:
                continue
            seen.add(key)
            merged.append(dict(item))
    return merged


def _union_relations(old: Any, new: Any) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for source in (old, new):
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("from") or ""),
                str(item.get("to") or ""),
                str(item.get("type") or ""),
            )
            if not all(key) or key in seen:
                continue
            seen.add(key)
            merged.append(dict(item))
    return merged


def _is_artifact(memory_id: str, kind: str, metadata: dict[str, Any] | None = None) -> bool:
    if (metadata or {}).get("durable"):
        return False
    return kind in _ARTIFACT_KINDS or memory_id.startswith(_ARTIFACT_PREFIXES)


def _metadata(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _record_user_id(record: dict[str, Any], fallback: str = "sora") -> str:
    metadata = _metadata(record)
    value = record.get("user_id") or metadata.get("user_id") or fallback
    return str(value or fallback)[:200]


def _kind(metadata: dict[str, Any]) -> str:
    value = metadata.get("sora_kind") or metadata.get("kind") or ""
    return str(value)


def _importance(record: dict[str, Any]) -> float:
    try:
        return float(record.get("importance") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _top_values(records: Any, key: str, limit: int = 5) -> list[str]:
    counts: dict[str, int] = {}
    labels: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        values = _metadata(record).get(key)
        if not isinstance(values, list):
            continue
        for value in values:
            text = str(value or "").strip()
            if not text:
                continue
            folded = text.casefold()
            labels.setdefault(folded, text)
            counts[folded] = counts.get(folded, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [labels[folded] for folded, _count in ranked[:limit]]


def _insight_memory_view(
    memory_id: str, record: dict[str, Any]
) -> dict[str, Any]:
    metadata = _metadata(record)
    return {
        "id": memory_id,
        "content": str(record.get("content") or ""),
        "entities": [
            str(name)
            for name in metadata.get("entities") or []
            if str(name).strip()
        ],
        "observed_at": str(metadata.get("observed_at") or ""),
    }


def _brief(text: str, limit: int = 180) -> str:
    value = " ".join(text.split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _parse_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
