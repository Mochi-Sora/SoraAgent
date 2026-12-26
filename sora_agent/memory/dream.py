"""Nightly consolidation of daily memory into active memory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from typing import Any, Self

from .backup import BackupManager
from .client import CortexDBError, MemoryBackend
from .config import MemoryConfig
from .daily import DailyStore
from .entities import entity_payloads, graph_hints, relation_payloads
from .louvain import louvain_communities
from .specialists import SpecialistSource

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_ARTIFACT_KINDS = {"merged", "conflict", "inferred_link"}
_ARTIFACT_PREFIXES = ("dream:merge:", "dream:conflict:", "dream:link:")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
# Lifecycle passes apply to every stored memory, not only the dream cohort
# cap, so listing is bounded generously instead of by dream_max_memories.
_LIFECYCLE_LIST_LIMIT = 1_000_000
_MIN_UTC = datetime.min.replace(tzinfo=UTC)


class DreamError(RuntimeError):
    pass


class DreamBusy(DreamError):
    pass


class _TransferError(str):
    """A str error message that remembers whether a retry can ever succeed."""

    permanent: bool

    def __new__(cls, message: str, *, permanent: bool = False) -> Self:
        value = super().__new__(cls, message)
        value.permanent = permanent
        return value


class DreamRunner:
    def __init__(
        self,
        config: MemoryConfig,
        daily: DailyStore,
        backend: MemoryBackend,
        backup: BackupManager | None = None,
        wake: Callable[[dict[str, Any]], str] | None = None,
        clock: Callable[[], datetime] | None = None,
        redactor: Callable[[str], str] | None = None,
        specialists: list[SpecialistSource] | None = None,
    ) -> None:
        self.config = config
        self.daily = daily
        self.backend = backend
        self.backup = backup or BackupManager(config, clock=clock)
        self.wake = wake
        self.clock = clock or (lambda: datetime.now(UTC))
        self.redactor = redactor
        self.specialists = list(specialists or [])
        self.started = time.monotonic()
        self.report: dict[str, Any] = {}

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
            "transferred_days": [],
            "actions": [],
            "conflicts": [],
            "communities": [],
            "inferences": [],
            "artifacts_removed": [],
            "errors": [],
            "failed_transfers": [],
            "forgotten": [],
            "wake_requested": False,
            "wake_response": "",
            "caps_hit": [],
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
            self._transfer(report, now, dry_run, include_today)
            try:
                # The whole store is listed (newest first, paged by the
                # client) because lifecycle work below applies to every
                # memory; dream_max_memories caps the cohort, not the view.
                memories = self.backend.list_memories(_LIFECYCLE_LIST_LIMIT)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append("list memories: " + str(exc))
                memories = []
            by_id = {
                str(item.get("id")): item
                for item in memories
                if isinstance(item, dict) and item.get("id")
            }
            cohort, rounds = self._cohort(by_id, now)
            report["cohort"] = sorted(cohort)
            pipeline_ok = self._pipeline(
                report, by_id, cohort, rounds, now, dry_run
            )
            # Lifecycle work applies to every memory, not only the cohort that
            # is still within its dream rounds.
            self._decay(report, list(by_id.values()), now, dry_run)
            expired = self._expire(
                report, list(by_id.values()), now, dry_run
            )
            if pipeline_ok:
                self._mark(
                    report,
                    by_id,
                    cohort,
                    rounds,
                    now,
                    dry_run,
                    skip=expired,
                )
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

    def _transfer(
        self,
        report: dict[str, Any],
        now: datetime,
        dry_run: bool,
        include_today: bool,
    ) -> None:
        next_due = self._next_midnight(now).isoformat()
        for label, store, agent_id in self._sources():
            for day in self._pending_days_for(store, now, include_today):
                messages = store.read_day(day)
                if not messages:
                    report["transferred_days"].append(
                        {
                            "source": label,
                            "day": day.isoformat(),
                            "messages": 0,
                            "deleted": False,
                        }
                    )
                    continue
                if not dry_run and bool(getattr(self.config, "backup", True)):
                    try:
                        self._backup_day(store, agent_id, day)
                    except Exception as exc:  # noqa: BLE001
                        report["errors"].append(
                            f"backup {label} {day.isoformat()}: {exc}"
                        )
                        continue
                failures = store.transfer_failures(day)
                saved = 0
                failed = 0
                forgotten = 0
                for message in messages:
                    message_id = int(message["id"])
                    attempts = failures.get(message_id, 0)
                    payload, error = self._payload_for(
                        store,
                        label,
                        agent_id,
                        day,
                        message,
                        next_due,
                        dry_run,
                        attempts,
                    )
                    if payload is None:
                        if dry_run:
                            continue
                        new_attempts = attempts + 1
                        store.record_transfer_failure(day, [message_id], error)
                        # A 4xx validation error will not fix itself on retry,
                        # and the verbatim daily row must never be discarded
                        # because of a request-shape mismatch.  Transient
                        # failures keep the documented second-night forget.
                        permanent = bool(getattr(error, "permanent", False))
                        if new_attempts >= 2 and not permanent:
                            store.forget_messages(day, [message_id])
                            report["forgotten"].append(
                                {
                                    "source": label,
                                    "day": day.isoformat(),
                                    "message_id": message_id,
                                    "attempts": new_attempts,
                                    "error": error,
                                }
                            )
                            forgotten += 1
                        else:
                            report["failed_transfers"].append(
                                {
                                    "source": label,
                                    "day": day.isoformat(),
                                    "message_id": message_id,
                                    "attempts": new_attempts,
                                    "error": error,
                                }
                            )
                            failed += 1
                        report["errors"].append(error)
                        continue
                    if dry_run:
                        saved += 1
                        report["actions"].append(
                            {
                                "op": "dry_run",
                                "memory_id": payload["memory_id"],
                                "inverse": "none",
                            }
                        )
                        continue
                    store.clear_transfer_failures(day, [message_id])
                    store.delete_messages(day, [message_id])
                    saved += 1
                    report["actions"].append(
                        {
                            "op": "save",
                            "memory_id": payload["memory_id"],
                            "inverse": "delete " + payload["memory_id"],
                        }
                    )
                report["transferred_days"].append(
                    {
                        "source": label,
                        "day": day.isoformat(),
                        "messages": saved,
                        "deleted": not dry_run,
                        "failed": failed,
                        "forgotten": forgotten,
                    }
                )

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

    def _payload_for(
        self,
        store: DailyStore,
        label: str,
        agent_id: str,
        day: date,
        message: dict[str, Any],
        next_due: str,
        dry_run: bool,
        attempts_before: int = 0,
    ) -> tuple[dict[str, Any] | None, str]:
        message_id = int(message["id"])
        if agent_id:
            memory_id = f"specialist:{agent_id}:daily:{day.isoformat()}:{message_id}"
            session_id = f"specialist:{agent_id}"
            role = "assistant"
        else:
            memory_id = f"daily:{day.isoformat()}:{message_id}"
            session_id = str(message.get("session_id") or "default")
            role = str(message.get("role") or "")
        user_id = str(
            message.get("user_id") or self.config.user_id or "sora"
        )[:200]
        content = str(message.get("content") or "")
        redacted = False
        if self.redactor is not None:
            try:
                new_content = self.redactor(content)
            except Exception as exc:  # noqa: BLE001
                return None, f"redact {memory_id}: {exc}"
            if not new_content.strip():
                new_content = "[profile details withheld]"
            if new_content != content:
                redacted = True
            content = new_content
        if _already_redacted(content):
            redacted = True
        metadata: dict[str, Any] = {
            "sora_kind": "verbatim",
            "sora_role": role,
            "source": "specialist" if agent_id else "daily",
            "source_day": day.isoformat(),
            "source_message_id": message_id,
            "dream_round": 0,
            "dream_due": next_due,
        }
        if agent_id:
            metadata["specialist_id"] = agent_id
            metadata["specialist_name"] = self._specialist_name(agent_id)
        if redacted:
            metadata["profile_redacted"] = True
        # CortexDB's memory_save schema takes a relative ttl_seconds integer;
        # it rejects an absolute top-level expires_at field with HTTP 400.
        ttl_seconds = 0
        if self.config.ttl_days > 0:
            expires_moment = datetime.combine(
                day + timedelta(days=self.config.ttl_days),
                clock_time(hour=0, minute=0),
                tzinfo=UTC,
            )
            metadata["sora_expires_at"] = expires_moment.isoformat()
            ttl_seconds = max(
                1, int((expires_moment - self.now()).total_seconds())
            )
        entity_names, relations = ([], []) if dry_run else graph_hints(
            self.backend, content
        )
        payload: dict[str, Any] = {
            "memory_id": memory_id,
            "user_id": user_id,
            "session_id": session_id,
            "scope": "user",
            "role": role,
            "content": content,
            "importance": 0.5,
            "metadata": metadata,
        }
        if ttl_seconds:
            payload["ttl_seconds"] = ttl_seconds
        if entity_names:
            payload["entities"] = entity_payloads(entity_names)
        if relations:
            payload["relations"] = relation_payloads(relations)
        if dry_run:
            return payload, ""
        attempts = 2 if attempts_before <= 0 else 1
        error: _TransferError = _TransferError(
            f"save {memory_id}: no attempt ran"
        )
        for _ in range(attempts):
            try:
                existing = self.backend.get_memory(memory_id)
                if existing is None:
                    self.backend.save_memory(payload)
                    if self.backend.get_memory(memory_id) is None:
                        raise DreamError("verification failed for " + memory_id)
                return payload, ""
            except Exception as exc:  # noqa: BLE001 - retry on the spot
                permanent = _is_permanent_save_error(exc)
                error = _TransferError(
                    f"save {memory_id}: {exc}", permanent=permanent
                )
                if permanent:
                    break
        return None, error

    def _specialist_name(self, agent_id: str) -> str:
        for source in self.specialists:
            if source.agent_id == agent_id:
                return source.name or source.agent_id
        return agent_id

    def _cohort(
        self, by_id: dict[str, dict[str, Any]], now: datetime
    ) -> tuple[list[str], dict[str, int]]:
        cohort: list[str] = []
        rounds: dict[str, int] = {}
        for memory_id in sorted(by_id):
            record = by_id[memory_id]
            metadata = _metadata(record)
            try:
                current_round = int(metadata.get("dream_round") or 0)
            except (TypeError, ValueError):
                current_round = 0
            due = metadata.get("dream_due")
            if current_round <= 0:
                cohort.append(memory_id)
                rounds[memory_id] = 1
            elif current_round < self.config.dream_rounds:
                eligible = True
                if due:
                    try:
                        eligible = _parse_iso(str(due)) <= now
                    except (TypeError, ValueError):
                        eligible = True
                if eligible:
                    cohort.append(memory_id)
                    rounds[memory_id] = current_round + 1
        return cohort[: self.config.dream_max_memories], rounds

    def _pipeline(
        self,
        report: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        cohort: list[str],
        rounds: dict[str, int],
        now: datetime,
        dry_run: bool,
    ) -> bool:
        records = [by_id[memory_id] for memory_id in cohort if memory_id in by_id]
        if not records:
            return True
        if self._over_budget(report):
            return False
        self._dedupe(report, by_id, records, rounds, now, dry_run)
        self._conflicts(report, by_id, records, rounds, now, dry_run)
        if self._over_budget(report):
            return False
        graph = self._graph(records)
        communities = louvain_communities(graph)
        self._communities(report, records, communities, dry_run)
        self._inferences(report, by_id, records, graph, communities, rounds, now, dry_run)
        if self.config.dream_rules:
            self._rules(report, dry_run)
        return True

    def _dedupe(
        self,
        report: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        records: list[dict[str, Any]],
        rounds: dict[str, int],
        now: datetime,
        dry_run: bool,
    ) -> None:
        threshold = self.config.dream_merge_jaccard
        groups: list[list[dict[str, Any]]] = []
        group_tokens: list[set[str]] = []
        group_texts: list[set[str]] = []
        group_users: list[str] = []
        for record in records:
            metadata = _metadata(record)
            if _kind(metadata) in {"merged", "conflict", "inferred_link"}:
                continue
            normalized = _normalize(str(record.get("content") or ""))
            if len(normalized) < 40:
                continue
            record_tokens = _tokens(record)
            user_id = _record_user_id(record, self.config.user_id)
            for index, group in enumerate(groups):
                if group_users[index] != user_id:
                    continue
                if (
                    normalized not in group_texts[index]
                    and _jaccard(group_tokens[index], record_tokens) < threshold
                ):
                    continue
                group.append(record)
                group_tokens[index] |= record_tokens
                group_texts[index].add(normalized)
                break
            else:
                groups.append([record])
                group_tokens.append(set(record_tokens))
                group_texts.append({normalized})
                group_users.append(user_id)
        created = 0
        for group in groups:
            if len(group) < 2 or created >= self.config.dream_max_merges:
                continue
            ids = sorted(str(item.get("id")) for item in group)
            merged_id = "dream:merge:" + _digest("|".join(ids))
            if merged_id in by_id:
                continue
            target_round = max(rounds.get(memory_id, 1) for memory_id in ids)
            canonical = max(
                group,
                key=lambda item: (
                    str(item.get("created_at") or ""),
                    len(str(item.get("content") or "")),
                ),
            )
            metadata = {
                "sora_kind": "merged",
                "durable": True,
                "sources": ids,
                "dream_round": target_round,
                "dream_due": self._due_for(target_round, now),
            }
            payload = {
                "memory_id": merged_id,
                "user_id": _record_user_id(canonical, self.config.user_id),
                "scope": "user",
                "content": str(canonical.get("content") or ""),
                "importance": max(_importance(item) for item in group),
                "metadata": metadata,
                "supersedes": ids,
            }
            if self.config.ttl_days > 0:
                expires = now + timedelta(days=self.config.ttl_days)
                metadata["sora_expires_at"] = expires.isoformat()
                payload["ttl_seconds"] = int(self.config.ttl_days * 86400)
            report["actions"].append(
                {
                    "op": "merge",
                    "memory_id": merged_id,
                    "sources": ids,
                    "inverse": "delete merged memory; superseded sources remain stored",
                }
            )
            created += 1
            if dry_run:
                continue
            try:
                self.backend.save_memory(payload)
                by_id[merged_id] = {
                    "id": merged_id,
                    "content": payload["content"],
                    "metadata": metadata,
                    "importance": payload["importance"],
                }
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"merge {merged_id}: {exc}")

    def _conflicts(
        self,
        report: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        records: list[dict[str, Any]],
        rounds: dict[str, int],
        now: datetime,
        dry_run: bool,
    ) -> None:
        candidates = [
            record
            for record in records
            if _kind(_metadata(record)) not in {"conflict", "inferred_link"}
        ]
        tokens = {str(item.get("id")): _tokens(item) for item in candidates}
        created = 0
        for left_index, left in enumerate(candidates):
            if created >= self.config.dream_max_conflicts:
                break
            left_id = str(left.get("id"))
            left_text = str(left.get("content") or "")
            left_user = _record_user_id(left, self.config.user_id)
            for right in candidates[left_index + 1:]:
                if created >= self.config.dream_max_conflicts:
                    break
                right_id = str(right.get("id"))
                right_text = str(right.get("content") or "")
                if left_user != _record_user_id(right, self.config.user_id):
                    continue
                if _jaccard(tokens[left_id], tokens[right_id]) < 0.7:
                    continue
                if _numbers(left_text) == _numbers(right_text):
                    continue
                conflict_id = "dream:conflict:" + _digest(
                    "|".join(sorted([left_id, right_id]))
                )
                if conflict_id in by_id:
                    continue
                target_round = max(
                    rounds.get(left_id, 1), rounds.get(right_id, 1)
                )
                content = f"Conflicting records:\n- [{left_id}] {_brief(left_text)}\n- [{right_id}] {_brief(right_text)}"
                metadata = {
                    "sora_kind": "conflict",
                    "durable": True,
                    "sources": [left_id, right_id],
                    "dream_round": target_round,
                    "dream_due": self._due_for(target_round, now),
                }
                payload = {
                    "memory_id": conflict_id,
                    "user_id": left_user,
                    "scope": "user",
                    "content": content,
                    "importance": 0.8,
                    "supersedes": [left_id, right_id],
                    "metadata": metadata,
                }
                if self.config.ttl_days > 0:
                    expires = now + timedelta(days=self.config.ttl_days)
                    metadata["sora_expires_at"] = expires.isoformat()
                    payload["ttl_seconds"] = int(self.config.ttl_days * 86400)
                report["conflicts"].append(
                    {
                        "memory_id": conflict_id,
                        "sources": [left_id, right_id],
                    }
                )
                report["wake_requested"] = True
                report["actions"].append(
                    {
                        "op": "conflict",
                        "memory_id": conflict_id,
                        "sources": [left_id, right_id],
                        "inverse": "delete " + conflict_id,
                    }
                )
                created += 1
                if dry_run:
                    continue
                try:
                    self.backend.save_memory(payload)
                    by_id[conflict_id] = {
                        "id": conflict_id,
                        "content": content,
                        "metadata": payload["metadata"],
                        "importance": 0.8,
                    }
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append(
                        f"conflict {conflict_id}: {exc}"
                    )

    def _graph(self, records: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
        native = self._native_graph(records)
        if native:
            return native
        token_sets = {str(item.get("id")): _tokens(item) for item in records}
        ids = sorted(token_sets)
        edges: list[tuple[str, str, float]] = []
        for index, left in enumerate(ids):
            for right in ids[index + 1:]:
                shared = token_sets[left] & token_sets[right]
                if len(shared) < 2:
                    continue
                weight = _jaccard(token_sets[left], token_sets[right])
                if weight >= self.config.dream_edge_jaccard:
                    edges.append((left, right, weight))
        edges.sort()
        return edges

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
        report["communities"] = [
            sorted(members) for _, members in sorted(groups.items())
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

    def _inferences(
        self,
        report: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        records: list[dict[str, Any]],
        graph: list[tuple[str, str, float]],
        communities: dict[str, int],
        rounds: dict[str, int],
        now: datetime,
        dry_run: bool,
    ) -> None:
        adjacency: dict[str, set[str]] = {}
        for left, right, _ in graph:
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)
        created = 0
        for middle in sorted(adjacency):
            if created >= self.config.dream_max_inferences:
                break
            neighbours = sorted(adjacency[middle])
            for index, left in enumerate(neighbours):
                for right in neighbours[index + 1:]:
                    if right in adjacency.get(left, set()):
                        continue
                    if communities.get(left) != communities.get(right):
                        continue
                    left_user = _record_user_id(
                        by_id.get(left, {}), self.config.user_id
                    )
                    if left_user != _record_user_id(
                        by_id.get(right, {}), self.config.user_id
                    ):
                        continue
                    link_id = "dream:link:" + _digest(
                        "|".join(sorted([left, right]))
                    )
                    if link_id in by_id:
                        continue
                    target_round = max(
                        rounds.get(left, 1), rounds.get(right, 1)
                    )
                    left_text = _brief(str(by_id.get(left, {}).get("content") or ""))
                    right_text = _brief(str(by_id.get(right, {}).get("content") or ""))
                    content = (
                        f"Inferred two-hop relation through {middle}: [{left}] {left_text} <-> [{right}] {right_text}"
                    )
                    payload = {
                        "memory_id": link_id,
                        "user_id": left_user,
                        "scope": "user",
                        "content": content,
                        "importance": 0.4,
                        "metadata": {
                            "sora_kind": "inferred_link",
                            "sources": [left, middle, right],
                            "dream_round": target_round,
                            "dream_due": self._due_for(target_round, now),
                        },
                    }
                    report["inferences"].append(
                        {"memory_id": link_id, "sources": [left, middle, right]}
                    )
                    report["actions"].append(
                        {
                            "op": "infer",
                            "memory_id": link_id,
                            "sources": [left, middle, right],
                            "inverse": "delete " + link_id,
                        }
                    )
                    created += 1
                    if dry_run:
                        continue
                    try:
                        self.backend.save_memory(payload)
                        by_id[link_id] = {
                            "id": link_id,
                            "content": content,
                            "metadata": payload["metadata"],
                            "importance": 0.4,
                        }
                    except Exception as exc:  # noqa: BLE001
                        report["errors"].append(
                            f"inference {link_id}: {exc}"
                        )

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

    def _mark(
        self,
        report: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        cohort: list[str],
        rounds: dict[str, int],
        now: datetime,
        dry_run: bool,
        *,
        skip: set[str] | None = None,
    ) -> None:
        updates = 0
        skipped = skip or set()
        # Rotate the capped pass by last mark time so memories beyond the
        # update cap are not starved by a stable ID ordering.
        ordered = sorted(
            cohort,
            key=lambda memory_id: (
                _timestamp_or_min(
                    _metadata(by_id.get(memory_id, {})).get("dream_last_run")
                ),
                memory_id,
            ),
        )
        for memory_id in ordered:
            if memory_id in skipped:
                continue
            if updates >= self.config.dream_max_updates:
                report["caps_hit"].append("dream_max_updates")
                break
            target_round = rounds.get(memory_id, 1)
            completed = min(target_round, max(1, self.config.dream_rounds))
            next_due = (
                self._next_midnight(now).isoformat()
                if completed < self.config.dream_rounds
                else None
            )
            report["actions"].append(
                {
                    "op": "mark",
                    "memory_id": memory_id,
                    "dream_round": completed,
                    "dream_due": next_due,
                    "inverse": _metadata(by_id.get(memory_id, {})),
                }
            )
            updates += 1
            if dry_run:
                continue
            try:
                self.backend.update_memory(
                    memory_id,
                    metadata={
                        "dream_round": completed,
                        "dream_due": next_due,
                        "dream_last_run": now.isoformat(),
                        "dream_run_id": report["run_id"],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"mark {memory_id}: {exc}")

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

    def _next_midnight(self, now: datetime) -> datetime:
        tomorrow = now.date() + timedelta(days=1)
        return datetime.combine(
            tomorrow,
            clock_time(hour=max(0, min(23, self.config.dream_hour_utc))),
            tzinfo=UTC,
        )

    def _due_for(self, target_round: int, now: datetime) -> str | None:
        if target_round < self.config.dream_rounds:
            return self._next_midnight(now).isoformat()
        return None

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


def _is_permanent_save_error(exc: Exception) -> bool:
    if not isinstance(exc, CortexDBError):
        return False
    status = int(exc.status or 0)
    return 400 <= status < 500 and status not in {408, 429}


def _already_redacted(content: str) -> bool:
    """True when daily content was written after passing the firewall."""

    return "[profile details withheld]" in content or "[profile]" in content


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


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _tokens(record: dict[str, Any]) -> set[str]:
    return set(_TOKEN_RE.findall(str(record.get("content") or "").lower()))


def _numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / float(len(left | right))


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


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
