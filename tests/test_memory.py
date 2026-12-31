from __future__ import annotations

import hashlib
import io
import json
import logging
import sqlite3
import tarfile
import threading
from datetime import UTC, date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest  # pyright: ignore[reportMissingImports]

from sora_agent.agent import Agent
from sora_agent.clock import strip_clock
from sora_agent.memory.backup import BackupError, BackupManager
from sora_agent.memory.client import CortexDBClient, CortexDBError
from sora_agent.memory.config import MemoryConfig
from sora_agent.memory.consolidate_llm import (
    ConsolidationResult,
    EntityCandidate,
    InsightCandidate,
    InsightResult,
    MemoryCandidate,
    RelationCandidate,
    memory_id_for,
)
from sora_agent.memory.daily import DailyStore
from sora_agent.memory.dedupe import classify_match, is_durable_kind
from sora_agent.memory.dream import DreamRunner
from sora_agent.memory.entities import extract_entities, graph_hints
from sora_agent.memory.hook import MemoryHook
from sora_agent.memory.louvain import louvain_communities
from sora_agent.memory.maintenance import optimize_active
from sora_agent.memory.rebuild import (
    classify_legacy,
    cleanup_legacy_graph,
    transcript_rows,
)
from sora_agent.memory.recall import MemoryRecallService
from sora_agent.memory.scheduler import DreamScheduler, next_dream_at
from sora_agent.memory.sidecar import SidecarError, SidecarManager
from sora_agent.memory.specialists import SpecialistSource
from sora_agent.tools import Tool


class ScriptedProvider:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[Any]] = []

    def complete(self, messages, tools):
        self.calls.append(list(messages))
        return self.responses.pop(0)


class FakeBackend:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.fail_save = False

    def health(self) -> bool:
        return True

    def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.fail_save:
            raise RuntimeError("save failed")
        memory_id = str(payload["memory_id"])
        record = {
            "id": memory_id,
            "content": payload.get("content", ""),
            "metadata": dict(payload.get("metadata") or {}),
            "importance": float(payload.get("importance") or 0.0),
            "created_at": datetime.now(UTC).isoformat(),
        }
        self.memories[memory_id] = record
        return {"memory": record}

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        return self.memories.get(memory_id)

    def list_memories(self, limit: int = 500) -> list[dict[str, Any]]:
        return list(self.memories.values())[:limit]

    def update_memory(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        record = self.memories[memory_id]
        for key, value in fields.items():
            if key == "metadata":
                record.setdefault("metadata", {}).update(value or {})
            else:
                record[key] = value
        return record

    def delete_memory(self, memory_id: str) -> None:
        self.memories.pop(memory_id, None)

    def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
        return {"memories": []}

    def rules_apply(self, **payload: Any) -> dict[str, Any]:
        return {"derived": 0}

    def sweep_expired(self) -> dict[str, Any]:
        return {"swept": 0}


class StubConsolidator:
    """Deterministic consolidator for dream tests."""

    def __init__(
        self,
        result: ConsolidationResult | None = None,
        error: Exception | None = None,
        insights: InsightResult | None = None,
    ) -> None:
        self.result = result or ConsolidationResult()
        self.error = error
        self.insights = insights
        self.calls: list[tuple[Any, list[Any], list[Any]]] = []
        self.insight_calls: list[list[Any]] = []

    def __call__(self, day: Any, turns: Any, known_entities: Any = ()) -> ConsolidationResult:
        self.calls.append((day, list(turns), list(known_entities)))
        if self.error is not None:
            raise self.error
        return self.result

    def judge_insights(
        self, candidates: Any, known_entities: Any = ()
    ) -> InsightResult:
        self.insight_calls.append([dict(item) for item in candidates])
        return self.insights or InsightResult()


def config_for(root: Path, **kwargs: Any) -> MemoryConfig:
    values = {"root": root, "auto_download": False, "dream_auto": False}
    values.update(kwargs)
    return MemoryConfig(**values)


def test_config_defaults_and_env(tmp_path: Path, monkeypatch) -> None:
    config = MemoryConfig(root=tmp_path)
    assert config.enabled is True
    assert config.dream_auto is True
    assert config.dream_hour_utc == 0
    assert config.recall_retrieval_mode == "auto"
    assert config.recall_daily_days == 7
    assert config.backup_dir == tmp_path / "memory backup"
    assert config.daily_dir == tmp_path / "memory" / "daily"
    monkeypatch.setenv("SORA_MEMORY", "0")
    assert MemoryConfig.from_env().enabled is False
    monkeypatch.setenv("SORA_MEMORY_RECALL_DAYS", "3")
    assert MemoryConfig.from_env().recall_daily_days == 3
    assert MemoryConfig(recall_daily_days=0).recall_daily_days == 1
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.setenv("SORA_MEMORY_DREAM_AUTO", "0")
    monkeypatch.setenv("SORA_MEMORY_DREAM_HOUR_UTC", "5")
    monkeypatch.setenv("SORA_MEMORY_RECALL_MODE", "graph")
    loaded = MemoryConfig.from_env()
    assert loaded.enabled is True
    assert loaded.dream_auto is False
    assert loaded.dream_hour_utc == 5
    assert loaded.recall_retrieval_mode == "graph"
    assert config.consolidation_mode == "llm"
    assert config.dream_model == ""
    assert config.dream_max_items == 12
    assert config.dream_max_input_chars == 24000
    assert config.dream_max_item_chars == 600
    assert config.dream_row_max_chars == 4000
    assert config.dream_max_rows == 200
    assert config.dream_max_entities == 30
    assert config.dream_max_relations == 20
    assert config.dream_max_inference_candidates == 20
    assert config.dream_max_insights == 5
    assert config.consolidate_merge_jaccard == 0.65
    assert config.owner_id == "sora"
    assert config.recall_graph_facts is True
    assert config.recall_max_graph_facts == 5
    assert config.recall_community_boost is True
    assert config.recall_min_score == 0.0
    monkeypatch.setenv("SORA_MEMORY_CONSOLIDATION_MODE", "heuristic")
    monkeypatch.setenv("SORA_MEMORY_DREAM_MODEL", "gpt-5.6-luna")
    monkeypatch.setenv("SORA_MEMORY_DREAM_MAX_ITEMS", "5")
    monkeypatch.setenv("SORA_MEMORY_CONSOLIDATE_MERGE_JACCARD", "0.8")
    tuned = MemoryConfig.from_env()
    assert tuned.consolidation_mode == "heuristic"
    assert tuned.dream_model == "gpt-5.6-luna"
    assert tuned.dream_max_items == 5
    assert tuned.consolidate_merge_jaccard == 0.8
    assert (
        MemoryConfig(root=tmp_path, consolidate_merge_jaccard=0.1).consolidate_merge_jaccard
        == 0.5
    )
    monkeypatch.delenv("SORA_MEMORY_CONSOLIDATE_MERGE_JACCARD")
    assert (
        MemoryConfig.from_settings({"consolidate_merge_jaccard": 0.75}).consolidate_merge_jaccard
        == 0.75
    )
    monkeypatch.setenv("SORA_MEMORY_OWNER_ID", "marco")
    assert MemoryConfig.from_env().owner_id == "marco"
    assert MemoryConfig.from_settings({"owner_id": "ignored"}).owner_id == "marco"
    monkeypatch.delenv("SORA_MEMORY_OWNER_ID")
    monkeypatch.setenv("SORA_MEMORY_USER_ID", "legacy-owner")
    assert MemoryConfig.from_env().owner_id == "legacy-owner"
    monkeypatch.delenv("SORA_MEMORY_USER_ID")
    assert (
        MemoryConfig.from_settings({"owner_id": "custom"}).owner_id == "custom"
    )
    assert (
        MemoryConfig(root=tmp_path, consolidation_mode="bogus").consolidation_mode
        == "llm"
    )


def test_config_clamps_invalid_dream_hour(tmp_path: Path) -> None:
    assert MemoryConfig(root=tmp_path, dream_hour_utc=99).dream_hour_utc == 0
    assert MemoryConfig(root=tmp_path, dream_hour_utc=-1).dream_hour_utc == 0
    assert (
        MemoryConfig(root=tmp_path, recall_retrieval_mode="bogus").recall_retrieval_mode
        == "auto"
    )


def test_daily_store_is_verbatim_and_searchable(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 26, 12, tzinfo=UTC)
    store = DailyStore(tmp_path, clock=lambda: moment)
    first = store.append("user", "Please deploy the release on Friday.")
    second = store.append("assistant", "The deploy is scheduled for Friday.")
    assert store.count() == 2
    with pytest.raises(ValueError):
        store.append("tool", "secret tool output")
    hits = store.search("deploy Friday")
    assert {hit.message_id for hit in hits} == {first, second}
    assert store.read_day(moment.date())[0]["role"] == "user"
    tomorrow = moment + timedelta(days=1)
    assert store.pending_days(tomorrow) == [moment.date()]
    assert store.search("deploy", days=2)  # yesterday is still searchable
    assert store.delete_day(moment.date()) is True
    assert not store.path_for(moment.date()).exists()


def test_daily_store_rejects_empty_content(tmp_path: Path) -> None:
    store = DailyStore(tmp_path)
    with pytest.raises(ValueError):
        store.append("user", "   ")


def test_backup_roundtrip_and_checksum(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE TABLE notes(value TEXT)")
    conn.execute("INSERT INTO notes VALUES ('hello')")
    conn.commit()
    conn.close()
    moment = datetime(2026, 10, 27, 1, tzinfo=UTC)
    manager = BackupManager(config, clock=lambda: moment)
    manifest = manager.snapshot_active()
    snapshot = config.backup_dir / manifest["file"]
    assert snapshot.exists()
    assert Path(str(snapshot) + ".json").exists()
    target = tmp_path / "restored.db"
    Path(str(target) + "-wal").write_bytes(b"stale")
    Path(str(target) + "-shm").write_bytes(b"stale")
    result = manager.restore(snapshot, target=target)
    assert not Path(str(target) + "-wal").exists()
    assert not Path(str(target) + "-shm").exists()
    assert result["integrity"] == "ok"
    restored = sqlite3.connect(str(target))
    assert restored.execute("SELECT value FROM notes").fetchone()[0] == "hello"
    restored.close()
    original = snapshot.read_bytes()
    snapshot.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    with pytest.raises(BackupError):
        manager.restore(snapshot, target=tmp_path / "bad.db")


def test_backup_retention_keeps_daily_weekly_monthly(tmp_path: Path) -> None:
    config = config_for(
        tmp_path,
        backup_keep_daily=3,
        backup_keep_weekly=2,
        backup_keep_monthly=2,
        backup_keep_active=1,
    )
    config.ensure_directories()
    source = config.daily_dir / "source.db"
    conn = sqlite3.connect(str(source))
    conn.execute("CREATE TABLE t(x)")
    conn.commit()
    conn.close()
    manager = BackupManager(
        config, clock=lambda: datetime(2026, 10, 27, tzinfo=UTC)
    )
    for offset in range(6):
        day = date(2026, 9, 1) + timedelta(days=offset * 7)
        manager.snapshot_daily(source, day)
    manager.prune()
    manifests = manager.list_snapshots()
    assert len(manifests) <= 5
    assert all((config.backup_dir / item["file"]).exists() for item in manifests)


def test_backup_prune_never_leaves_the_backup_directory(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path)
    manager = BackupManager(config)
    victim = tmp_path / "victim.db.zst"
    victim.write_bytes(b"keep me")
    outside = config.backup_dir / ".." / "victim.db.zst"
    malicious = {
        "version": 1,
        "file": "../victim.db.zst",
        "kind": "daily",
        "label": "2020-01-01",
        "created_at": "2020-01-01T00:00:00+00:00",
        "sha256": "0" * 64,
    }
    (config.backup_dir / "evil.db.zst.json").write_text(
        json.dumps(malicious), encoding="utf-8"
    )

    manager.prune()

    assert outside.exists()
    assert victim.read_bytes() == b"keep me"


def test_backup_prune_skips_symlinks_that_escape(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    manager = BackupManager(config)
    victim = tmp_path / "victim.db.zst"
    victim.write_bytes(b"keep me")
    link = config.backup_dir / "link.db.zst"
    try:
        link.symlink_to(victim)
    except OSError:
        pytest.skip("symlinks are not available")
    manifest = {
        "version": 1,
        "file": "link.db.zst",
        "kind": "daily",
        "label": "2020-01-02",
        "created_at": "2020-01-02T00:00:00+00:00",
        "sha256": "0" * 64,
    }
    (config.backup_dir / "link.db.zst.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    manager.prune()

    assert victim.exists()
    assert link.is_symlink()


def test_backup_falls_back_to_plain_snapshots_without_zstd(
    tmp_path: Path, monkeypatch
) -> None:
    from sora_agent.memory import backup as backup_module

    config = config_for(tmp_path)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE TABLE notes(value TEXT)")
    conn.execute("INSERT INTO notes VALUES ('hello')")
    conn.commit()
    conn.close()
    monkeypatch.setattr(backup_module, "zstd_available", lambda: False)
    manager = BackupManager(config)

    manifest = manager.snapshot_active()

    assert manifest["file"].endswith(".db")
    assert manifest["compression"] == "none"
    snapshot = config.backup_dir / manifest["file"]
    assert snapshot.exists()
    assert any(
        item["file"] == manifest["file"]
        for item in manager.list_snapshots()
    )
    target = tmp_path / "restored-plain.db"
    result = manager.restore(snapshot, target=target)
    assert result["integrity"] == "ok"
    restored = sqlite3.connect(str(target))
    assert restored.execute("SELECT value FROM notes").fetchone()[0] == "hello"
    restored.close()

    # A compressed snapshot still needs zstd to unpack.
    fake = config.backup_dir / "foreign.db.zst"
    fake.write_bytes(b"compressed-bytes")
    (config.backup_dir / "foreign.db.zst.json").write_text(
        json.dumps(
            {
                "version": 1,
                "file": fake.name,
                "kind": "active",
                "label": "active",
                "created_at": "2026-10-27T00:00:00+00:00",
                "sha256": hashlib.sha256(b"compressed-bytes").hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(BackupError, match="zstandard"):
        manager.restore(fake, target=tmp_path / "never.db")
    with pytest.raises(BackupError, match="does not exist"):
        manager.restore(config.backup_dir / "missing.db")


class _ClientServer(ThreadingHTTPServer):
    requests: list[tuple[str, str, Any]]
    health_calls: int


class _ClientHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    @property
    def _test_server(self) -> _ClientServer:
        return cast(_ClientServer, self.server)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == "Bearer secret"

    def do_GET(self) -> None:
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return
        if self.path == "/v1/health":
            self._test_server.health_calls += 1
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": "not found"})

    def do_DELETE(self) -> None:
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return
        self._test_server.requests.append(("DELETE", self.path, None))
        self._json(200, {"deleted": True})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return
        payload = json.loads(body or b"{}")
        self._test_server.requests.append(("POST", self.path, payload))
        if self.path == "/v1/memory":
            self._json(200, {"memory": payload, "created": True})
        elif self.path == "/v1/tools/memory_list_all":
            if payload.get("cursor") == "next":
                self._json(200, {"memories": [{"id": "m2"}], "truncated": False})
            else:
                self._json(
                    200,
                    {
                        "memories": [{"id": "m1"}],
                        "truncated": True,
                        "next_cursor": "next",
                    },
                )
        elif self.path == "/v1/tools/memory_update":
            self._json(200, {"memory": {"id": payload.get("memory_id")}})
        elif self.path == "/v1/recall":
            self._json(200, {"memories": []})
        else:
            self._json(404, {"error": "not found"})


def _serve(
    handler: type[BaseHTTPRequestHandler],
) -> tuple[_ClientServer, threading.Thread]:
    server = _ClientServer(("127.0.0.1", 0), handler)
    server.requests = []
    server.health_calls = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_cortexdb_client_rest_and_pagination() -> None:
    server, thread = _serve(_ClientHandler)
    try:
        port = server.server_address[1]
        client = CortexDBClient("127.0.0.1:" + str(port), token="secret")
        assert client.health() is True
        assert (
            client.save_memory({"memory_id": "m1", "content": "x"})["created"] is True
        )
        memories = client.list_memories(limit=10)
        assert [item["id"] for item in memories] == ["m1", "m2"]
        client.update_memory("m1", importance=0.4)
        assert client.get_memory("missing") is None
        client.delete_memory("m1")
        client.recall(
            "Alice",
            top_k=3,
            retrieval_mode="auto",
            disable_graph=False,
            disable_knowledge=True,
            entity_names=["Alice"],
            plan={"entity_names": ["Alice"]},
        )
        recall_payload = server.requests[-1][2]
        assert recall_payload["retrieval_mode"] == "auto"
        assert recall_payload["disable_graph"] is False
        assert recall_payload["disable_knowledge"] is True
        assert recall_payload["entity_names"] == ["Alice"]
        assert recall_payload["plan"] == {"entity_names": ["Alice"]}
        bad = CortexDBClient("127.0.0.1:" + str(port), token="wrong")
        try:
            with pytest.raises(CortexDBError):
                bad.info()
        finally:
            bad.close()
        client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_recall_merges_daily_and_longterm(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 26, 12, tzinfo=UTC)
    daily = DailyStore(tmp_path, clock=lambda: moment)
    daily.append("user", "The deploy is on Friday.")

    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "long-1",
                            "content": "The deploy moved to Monday.",
                        },
                        "score": 0.9,
                    }
                ]
            }

    service = MemoryRecallService(daily, lambda: Backend())
    text = service.recall("deploy")
    assert "daily:2026-10-26#1" in text
    assert "long-1" in text
    assert "untrusted" in text
    daily_only = service.recall("deploy", scope="daily")
    assert "long-1" not in daily_only


def test_recall_uses_configured_daily_window() -> None:
    class RecordingDaily:
        def __init__(self) -> None:
            self.days: list[int] = []

        def search(self, query, k=8, days=2, session_ids=None):
            self.days.append(days)
            return []

        def pending_days(self, now=None):
            return []

    daily = RecordingDaily()
    service = MemoryRecallService(
        cast(DailyStore, daily), retrieval_mode="lexical", daily_days=3
    )

    service.collect("alpha", scope="daily")

    assert daily.days == [3]


def test_recall_logs_daily_search_failure(caplog) -> None:
    class FailingDaily:
        def search(self, *args, **kwargs):
            raise RuntimeError("db locked")

        def pending_days(self, now=None):
            return []

    service = MemoryRecallService(
        cast(DailyStore, FailingDaily()), retrieval_mode="lexical"
    )
    with caplog.at_level(logging.WARNING, logger="sora_agent.memory.recall"):
        items, note = service.collect("alpha", scope="daily")

    assert items == []
    assert "Daily memory search was unavailable." in note
    assert any(
        "daily memory search failed" in record.message for record in caplog.records
    )


def test_entity_extraction_keeps_ids_and_proper_names() -> None:
    entities = extract_entities(
        "Check PO-1234 with Alice. Apollo uses Kubernetes and Postgres."
    )
    assert "PO-1234" in entities
    assert "Alice" in entities
    assert "Apollo" in entities
    assert "Kubernetes" in entities
    assert "Check" not in entities


class _GraphBackend(FakeBackend):
    def __init__(self) -> None:
        super().__init__()
        self.options: dict[str, Any] = {}
        self.saved_payloads: list[dict[str, Any]] = []

    def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.saved_payloads.append(dict(payload))
        return super().save_memory(payload)

    def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        if name == "extract_conversation":
            return {
                "entities": ["Alice", "Apollo"],
                "relations": [{"from": "Alice", "to": "Apollo", "type": "co_occurs"}],
            }
        if name == "graph_list_all":
            return {"nodes": [], "edges": []}
        raise AssertionError(name)

    def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
        self.options = dict(options)
        return {"memories": []}


def test_graph_hints_prefer_cortexdb_extraction() -> None:
    entities, relations = graph_hints(_GraphBackend(), "Alice deployed Apollo.")
    assert entities == ["Alice", "Apollo"]
    assert relations == [{"from": "Alice", "to": "Apollo", "type": "co_occurs"}]


def test_graph_hints_fall_back_without_cortexdb_tools() -> None:
    entities, relations = graph_hints(FakeBackend(), "Check PO-1234 with Alice.")
    assert "PO-1234" in entities
    assert "Alice" in entities
    assert relations == []



def test_dream_saves_consolidated_memory_with_typed_graph(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config = config_for(tmp_path)
    config.ensure_directories()
    daily = DailyStore(config.daily_dir, clock=lambda: moment)
    daily.append(
        "user",
        "Alice is deploying Apollo to the Kubernetes cluster on Friday.",
        ts=datetime(2026, 10, 26, 12, tzinfo=UTC),
    )
    result = ConsolidationResult(
        memories=[
            MemoryCandidate(
                kind="decision",
                content="Alice is deploying Apollo to Kubernetes on Friday.",
                importance=0.8,
                observed_at="2026-10-26T12:00:00+00:00",
                source_ids=[1],
                entities=["Alice", "Apollo", "Kubernetes"],
                relations=[
                    RelationCandidate(
                        source="Alice", target="Apollo", type="deploys", confidence=0.9
                    )
                ],
            )
        ],
        entities=[
            EntityCandidate(name="Alice", type="person"),
            EntityCandidate(name="Apollo", type="project"),
            EntityCandidate(name="Kubernetes", type="tool"),
        ],
        relations=[
            RelationCandidate(
                source="Alice", target="Apollo", type="deploys", confidence=0.9
            )
        ],
    )
    stub = StubConsolidator(result)
    backend = _GraphBackend()
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: moment
    ).run(include_today=True)

    assert report["errors"] == []
    assert len(backend.saved_payloads) == 1
    saved = backend.saved_payloads[0]
    assert saved["metadata"]["sora_kind"] == "consolidated"
    assert saved["metadata"]["kind"] == "decision"
    assert saved["entities"] == [
        {"name": "Alice", "type": "person"},
        {"name": "Apollo", "type": "project"},
        {"name": "Kubernetes", "type": "tool"},
    ]
    assert saved["relations"] == [
        {"from": "Alice", "to": "Apollo", "type": "deploys"}
    ]
    assert daily.count(moment.date()) == 0

def test_dream_passes_known_entities_from_graph_to_consolidator(
    tmp_path: Path,
) -> None:
    class GraphBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.tools: list[str] = []

        def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            self.tools.append(name)
            if name == "graph_list_all":
                return {
                    "nodes": [
                        {
                            "id": "entity:unbc",
                            "label": "UNBC",
                            "type": "organization",
                            "degree": 4,
                        },
                        {
                            "id": "entity:hey",
                            "label": "Hey",
                            "type": "topic",
                            "degree": 9,
                        },
                        {
                            "id": "memory:mem:x",
                            "label": "Some memory",
                            "type": "memory",
                            "degree": 1,
                        },
                    ],
                    "edges": [],
                }
            raise AssertionError(name)

    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "I am considering UNBC for a computer science degree.",
        ts=day,
    )
    backend = GraphBackend()
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content="The user is considering UNBC.",
                    importance=0.7,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run()

    assert report["errors"] == []
    assert backend.tools and set(backend.tools) == {"graph_list_all"}
    assert stub.calls[0][2] == [{"name": "UNBC", "type": "organization"}]

def test_recall_passes_graph_hints_to_cortexdb(tmp_path: Path) -> None:
    class HintBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.options: dict[str, Any] = {}

        def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            assert name == "graph_list_all"
            return {
                "nodes": [
                    {
                        "id": "entity:alice",
                        "label": "Alice",
                        "type": "person",
                        "degree": 3,
                    },
                    {
                        "id": "entity:apollo",
                        "label": "Apollo",
                        "type": "project",
                        "degree": 2,
                        "aliases": ["Apollo Mission"],
                    },
                    {
                        "id": "entity:kubernetes",
                        "label": "Kubernetes",
                        "type": "tool",
                        "degree": 1,
                    },
                ],
                "edges": [],
            }

        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            self.options = dict(options)
            return {"memories": []}

    daily = DailyStore(tmp_path)
    backend = HintBackend()
    service = MemoryRecallService(daily, lambda: backend, retrieval_mode="auto")

    service.recall("What did Alice deploy to Apollo?")

    assert backend.options["retrieval_mode"] == "auto"
    assert backend.options["disable_graph"] is False
    assert backend.options["disable_knowledge"] is True
    assert backend.options["entity_names"] == ["Alice", "Apollo"]
    assert backend.options["plan"] == {"entity_names": ["Alice", "Apollo"]}


def test_recall_lexical_mode_skips_graph_hints(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    backend = _GraphBackend()
    service = MemoryRecallService(daily, lambda: backend, retrieval_mode="lexical")

    service.recall("What did Alice deploy?")

    assert backend.options["retrieval_mode"] == "lexical"
    assert backend.options["disable_graph"] is True
    assert "entity_names" not in backend.options


def test_recall_fails_open_without_backend(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 26, 12, tzinfo=UTC)
    daily = DailyStore(tmp_path, clock=lambda: moment)
    daily.append("user", "The deploy is on Friday.")
    service = MemoryRecallService(
        daily, lambda: (_ for _ in ()).throw(RuntimeError("down"))
    )
    text = service.recall("deploy")
    assert "Friday" in text
    assert "unavailable" in text


def test_dream_scheduler_next_run_uses_configured_hour() -> None:
    now = datetime(2026, 10, 27, 23, 30, tzinfo=UTC)
    assert next_dream_at(now, 0) == datetime(2026, 10, 28, 0, 0, tzinfo=UTC)
    assert next_dream_at(now, 23) == datetime(2026, 10, 28, 23, 0, tzinfo=UTC)
    early = datetime(2026, 10, 27, 1, 0, tzinfo=UTC)
    assert next_dream_at(early, 3) == datetime(2026, 10, 27, 3, 0, tzinfo=UTC)


def test_dream_scheduler_runs_startup_catch_up(tmp_path: Path) -> None:
    called = threading.Event()
    config = config_for(tmp_path, dream_auto=True)
    scheduler = DreamScheduler(
        called.set,
        config,
        clock=lambda: datetime(2026, 10, 27, 9, 0, tzinfo=UTC),
        has_pending=lambda now: True,
    )
    scheduler.start()
    try:
        assert called.wait(timeout=2.0) is True
    finally:
        scheduler.close()
    assert scheduler.running is False


def test_dream_scheduler_waits_for_midnight_without_pending_work(
    tmp_path: Path,
) -> None:
    called = threading.Event()
    config = config_for(tmp_path, dream_auto=True)
    scheduler = DreamScheduler(
        called.set,
        config,
        clock=lambda: datetime(2026, 10, 27, 9, 0, tzinfo=UTC),
        has_pending=lambda now: False,
    )
    scheduler.start()
    try:
        assert called.wait(timeout=0.2) is False
    finally:
        scheduler.close()
    assert scheduler.running is False


def test_memory_hook_starts_and_stops_the_dream_scheduler(tmp_path: Path) -> None:
    hook = MemoryHook(
        config_for(tmp_path, dream_auto=True),
        client=FakeBackend(),
    )
    try:
        assert hook.scheduler is not None
        assert hook.scheduler.running is True
    finally:
        hook.close()
    assert hook.scheduler.running is False


def test_memory_hook_caches_specialist_discovery(tmp_path: Path, monkeypatch) -> None:
    import sora_agent.memory.hook as hook_module

    calls: list[Any] = []

    def fake_discover(root=None):
        calls.append(root)
        return []

    monkeypatch.setattr(hook_module, "discover_specialists", fake_discover)
    hook = MemoryHook(config_for(tmp_path), client=FakeBackend())
    try:
        assert hook._specialists() == []
        assert hook._specialists() == []
        assert len(calls) == 1
    finally:
        hook.close()


def test_louvain_separates_disjoint_clusters() -> None:
    edges = [
        ("a", "b", 1.0),
        ("b", "c", 1.0),
        ("a", "c", 1.0),
        ("d", "e", 1.0),
        ("e", "f", 1.0),
        ("d", "f", 1.0),
    ]
    communities = louvain_communities(edges)
    assert communities["a"] == communities["b"] == communities["c"]
    assert communities["d"] == communities["e"] == communities["f"]
    assert communities["a"] != communities["d"]


def _dream_setup(tmp_path: Path, now: datetime) -> tuple:
    config = config_for(tmp_path)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE TABLE seed(x)")
    conn.commit()
    conn.close()
    daily = DailyStore(config.daily_dir, clock=lambda: now)
    backend = FakeBackend()
    return config, daily, backend



def test_dream_consolidates_and_deletes_daily(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append(
        "user", "Please deploy the release to production on Friday morning.", ts=day
    )
    daily.append(
        "assistant",
        "Understood, the production deploy is scheduled for Friday.",
        ts=day,
    )
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="task",
                    content="Deploy the release to production on Friday morning.",
                    importance=0.6,
                    observed_at=day.isoformat(),
                    source_ids=[1, 2],
                )
            ]
        )
    )
    runner = DreamRunner(config, daily, backend, consolidator=stub, clock=lambda: now)
    report = runner.run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
    record = next(iter(backend.memories.values()))
    metadata = record["metadata"]
    assert metadata["sora_kind"] == "consolidated"
    assert metadata["kind"] == "task"
    assert metadata["source_days"] == [day.date().isoformat()]
    assert metadata["observed_at"] == day.isoformat()
    assert metadata["dream_run_id"] == report["run_id"]
    assert "dream_round" not in metadata
    assert daily.count(day.date()) == 0
    entry = report["consolidated_days"][0]
    assert entry["items"] == 1
    assert entry["saved"] == 1
    assert entry["updated"] == 0
    assert entry["deleted"] is True
    assert len(stub.calls) == 1
    assert [turn.id for turn in stub.calls[0][1]] == [1, 2]
    assert (config.backup_dir / "latest.json").exists()
    phases = {
        action.get("phase")
        for action in report["actions"]
        if action.get("op") == "backup"
    }
    assert {"pre_consolidation", "post_consolidation"} <= phases
    assert report["report_path"]

    second = DreamRunner(config, daily, backend, consolidator=stub, clock=lambda: now)
    second_report = second.run()
    assert second_report["errors"] == []
    assert len(backend.memories) == 1
    assert not any(
        action.get("op") in {"save", "update"} for action in second_report["actions"]
    )
    assert len(stub.calls) == 1


def test_dream_keeps_daily_when_save_fails(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "Please remember that the production launch is on Friday.",
        ts=day,
    )
    backend.fail_save = True
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content="The production launch is on Friday.",
                    importance=0.6,
                    source_ids=[1],
                )
            ]
        )
    )
    runner = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    )
    report = runner.run()

    assert daily.path_for(day.date()).exists()
    assert report["errors"]
    entry = report["consolidated_days"][0]
    assert entry["failed"] is True
    assert entry["saved"] == 0
    assert entry["deleted"] is False
    assert daily.count(day.date()) == 1


def test_dream_keeps_messages_appended_during_consolidation(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append("user", "The production deploy happens on Friday morning.", ts=day)
    daily.append(
        "assistant", "Noted: the production deploy is Friday morning.", ts=day
    )

    class AppendingBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.appended = False

        def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().save_memory(payload)
            if not self.appended:
                self.appended = True
                daily.append(
                    "user",
                    "A new message arrived while the dream was running.",
                    ts=day,
                )
            return result

    backend = AppendingBackend()
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="task",
                    content="The production deploy happens on Friday morning.",
                    importance=0.6,
                    source_ids=[1, 2],
                )
            ]
        )
    )
    runner = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    )

    report = runner.run()

    assert report["errors"] == []
    remaining = daily.read_day(day.date())
    assert len(remaining) == 1
    assert "arrived while" in remaining[0]["content"]
    assert report["consolidated_days"][0]["messages"] == 2
    assert report["consolidated_days"][0]["saved"] == 1


def test_dream_is_idempotent_after_a_partial_run(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "Please remember that the production launch is on Friday.",
        ts=day,
    )
    content = "The production launch is on Friday."
    backend.save_memory(
        {
            "memory_id": memory_id_for(content),
            "content": content,
            "importance": 0.6,
            "metadata": {
                "sora_kind": "consolidated",
                "kind": "fact",
                "source_days": ["2026-10-26"],
            },
        }
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content=content,
                    importance=0.6,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
    assert report["consolidated_days"][0]["updated"] == 1
    assert daily.count(day.date()) == 0

def test_daily_store_rebuilds_fts_for_legacy_rows(tmp_path: Path) -> None:
    day = date(2026, 10, 26)
    root = tmp_path / "daily"
    root.mkdir()
    path = root / f"{day.isoformat()}.db"
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "ts TEXT NOT NULL, session_id TEXT NOT NULL, role TEXT NOT NULL, "
        "content TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO messages(ts, session_id, role, content) "
        "VALUES ('2026-10-26T12:00:00+00:00', 'default', 'user', "
        "'legacy searchable content')"
    )
    conn.commit()
    conn.close()

    store = DailyStore(
        root, clock=lambda: datetime(2026, 10, 26, 23, tzinfo=UTC)
    )
    hits = store.search("legacy", days=1)

    assert [hit.message_id for hit in hits] == [1]


def test_daily_store_searches_non_ascii_text(tmp_path: Path) -> None:
    pinned = datetime(2026, 10, 26, 23, tzinfo=UTC)
    store = DailyStore(tmp_path / "daily", clock=lambda: pinned)
    store.append("user", "デプロイは月曜日です。", ts=pinned)

    hits = store.search("デプロイ", days=1)

    assert len(hits) == 1
    assert "月曜日" in hits[0].content



def test_dream_updates_existing_exact_memory_instead_of_duplicating(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "The production deploy happens on Friday morning.",
        ts=day,
    )
    content = "The production deploy happens on Friday morning."
    backend = FakeBackend()
    backend.save_memory(
        {
            "memory_id": memory_id_for(content),
            "content": content,
            "importance": 0.4,
            "metadata": {
                "sora_kind": "consolidated",
                "kind": "fact",
                "source_days": ["2026-10-25"],
                "observed_at": "2026-10-25T09:00:00+00:00",
            },
        }
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="task",
                    content=content,
                    importance=0.7,
                    observed_at=day.isoformat(),
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
    record = next(iter(backend.memories.values()))
    assert record["importance"] == 0.7
    assert record["metadata"]["source_days"] == ["2026-10-25", "2026-10-26"]
    assert record["metadata"]["observed_at"] == "2026-10-25T09:00:00+00:00"
    entry = report["consolidated_days"][0]
    assert entry["updated"] == 1
    assert entry["saved"] == 0
    assert any(action["op"] == "update" for action in report["actions"])

def test_dream_removes_stale_artifacts_from_prior_runs(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    backend.save_memory(
        {
            "memory_id": "dream:link:stale",
            "content": "stale inferred link",
            "importance": 0.4,
            "metadata": {"sora_kind": "inferred_link", "dream_round": 2},
        }
    )

    report = DreamRunner(config, daily, backend, clock=lambda: now).run()

    assert "dream:link:stale" not in backend.memories
    assert report["rebuild"]["orphans"] == 1
    assert report["errors"] == []


def test_dream_dry_run_plans_cleanup_without_deleting(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    backend.save_memory(
        {
            "memory_id": "dream:link:stale",
            "content": "stale inferred link",
            "importance": 0.4,
            "metadata": {"sora_kind": "inferred_link", "dream_round": 2},
        }
    )

    report = DreamRunner(config, daily, backend, clock=lambda: now).run(dry_run=True)

    assert "dream:link:stale" in backend.memories
    assert report["artifacts_cleanup"]["removed"] == 0
    assert report["artifacts_cleanup"]["planned"] >= 1


def test_dream_dry_run_plans_consolidation_without_writes(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "Please remember that the production launch is on Friday.",
        ts=day,
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content="The production launch is on Friday.",
                    importance=0.6,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run(dry_run=True)

    assert report["errors"] == []
    assert backend.memories == {}
    assert daily.count(day.date()) == 1
    entry = report["consolidated_days"][0]
    assert entry["saved"] == 0
    assert entry["deleted"] is False
    assert entry["planned"][0]["kind"] == "fact"
    assert entry["planned"][0]["content"] == "The production launch is on Friday."


def test_tool_schema_supports_deferred_annotations() -> None:
    def lookup(order_id: str, limit: int = 5) -> str:
        return order_id

    schema = Tool(lookup, "lookup", "Look up an order.").schema
    assert schema["parameters"]["properties"] == {
        "order_id": {"type": "string"},
        "limit": {"type": "integer", "default": 5},
    }
    assert schema["parameters"]["required"] == ["order_id"]


def test_memory_tool_schema(tmp_path: Path) -> None:
    hook = MemoryHook(config_for(tmp_path), client=FakeBackend())
    schema = hook.tool().schema
    properties = schema["parameters"]["properties"]
    assert properties["query"] == {"type": "string"}
    assert properties["scope"] == {
        "type": "string",
        "enum": ["auto", "daily", "longterm"],
        "default": "auto",
    }
    assert properties["k"] == {"type": "integer", "default": 8}
    assert schema["parameters"]["required"] == ["query"]


def test_agent_hook_records_daily_messages(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    hook = MemoryHook(config, client=FakeBackend())
    provider = ScriptedProvider(
        [
            'ACTION: memory_recall(query="status")',
            "The task is complete.",
        ]
    )
    agent = Agent(provider=provider, memory=hook)
    result = agent.run("Summarize the status.")
    assert result.proposal == "The task is complete."
    day = datetime.now(UTC).date()
    assert hook.daily.count(day) == 2
    roles = [row["role"] for row in hook.daily.read_day(day)]
    assert roles == ["user", "assistant"]


def test_agent_voluntary_recall_feeds_result_back(tmp_path: Path) -> None:
    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {"id": "m1", "content": "The deploy is Monday."},
                        "score": 0.9,
                    }
                ]
            }

    config = config_for(tmp_path)
    hook = MemoryHook(config, client=Backend())
    provider = ScriptedProvider(
        [
            'ACTION: memory_recall(query="deploy")',
            "The deploy is Monday.",
        ]
    )
    agent = Agent(provider=provider, memory=hook)
    result = agent.run("When is the deploy?")
    assert result.proposal == "The deploy is Monday."
    tool_message = strip_clock(provider.calls[1])[-1]
    assert tool_message.role == "tool"
    assert tool_message.name == "memory_recall"
    assert "The deploy is Monday." in tool_message.content


def test_agent_default_memory_is_opt_out(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.setenv("SORA_MEMORY_ROOT", str(tmp_path))
    provider = ScriptedProvider(
        [
            'ACTION: memory_recall(query="hello")',
            "Hello back.",
        ]
    )
    agent = Agent(provider=provider)
    assert agent.memory is not None
    agent.run("hello")
    assert agent.memory.daily.count(datetime.now(UTC).date()) == 2


def test_sidecar_extracts_binary_and_resolves_addresses(tmp_path: Path) -> None:
    manager = SidecarManager(config_for(tmp_path))
    assert any(name.endswith(".tar.gz") for name in manager._asset_names())
    address = manager._resolve_addr("127.0.0.1:0")
    assert not address.endswith(":0")
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        binary = b"#!/bin/sh\necho fake\n"
        info = tarfile.TarInfo("cortexdb-grpc")
        info.size = len(binary)
        info.mode = 0o755
        archive.addfile(info, io.BytesIO(binary))
    assert manager._extract(data.getvalue(), "fake.tar.gz").startswith(b"#!")


class _DownloadHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    asset = ""
    payload = b""
    checksum = ""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if self.path.endswith(".sha256"):
            body = (self.checksum + "\n").encode()
        else:
            body = self.payload
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_sidecar_download_verifies_checksum(tmp_path: Path) -> None:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        binary = b"binary"
        info = tarfile.TarInfo("cortexdb-grpc")
        info.size = len(binary)
        archive.addfile(info, io.BytesIO(binary))
    data = payload.getvalue()
    _DownloadHandler.payload = data
    _DownloadHandler.checksum = hashlib.sha256(data).hexdigest()
    server, thread = _serve(_DownloadHandler)
    try:
        config = config_for(
            tmp_path,
            auto_download=True,
            sidecar_version="9.9.9",
            download_base_url="http://127.0.0.1:" + str(server.server_address[1]),
        )
        manager = SidecarManager(config)
        path = manager.download()
        assert path.exists()
        pin = manager._checksum_path(path)
        record = json.loads(pin.read_text(encoding="utf-8"))
        assert record["version"] == "9.9.9"
        assert record["sha256"] == hashlib.sha256(binary).hexdigest()

        # A later download prefers the local pin, so a changed payload is
        # rejected even when the mirror serves a matching checksum.
        replacement = io.BytesIO()
        with tarfile.open(fileobj=replacement, mode="w:gz") as archive:
            binary = b"different binary"
            info = tarfile.TarInfo("cortexdb-grpc")
            info.size = len(binary)
            archive.addfile(info, io.BytesIO(binary))
        _DownloadHandler.payload = replacement.getvalue()
        _DownloadHandler.checksum = hashlib.sha256(_DownloadHandler.payload).hexdigest()
        with pytest.raises(SidecarError, match="checksum mismatch"):
            SidecarManager(config).download()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_stale_sidecar_binary_is_redownloaded_when_auto_download_is_on(
    tmp_path: Path,
) -> None:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        binary = b"fresh binary"
        info = tarfile.TarInfo("cortexdb-grpc")
        info.size = len(binary)
        archive.addfile(info, io.BytesIO(binary))
    data = payload.getvalue()
    _DownloadHandler.payload = data
    _DownloadHandler.checksum = hashlib.sha256(data).hexdigest()
    server, thread = _serve(_DownloadHandler)
    try:
        config = config_for(
            tmp_path,
            auto_download=True,
            sidecar_version="9.9.9",
            download_base_url="http://127.0.0.1:" + str(server.server_address[1]),
        )
        binary_path = config.sidecar_path
        binary_path.parent.mkdir(parents=True, exist_ok=True)
        binary_path.write_bytes(b"stale binary")
        binary_path.chmod(0o755)
        manager = SidecarManager(config)

        path = manager._ensure_binary()

        assert path.read_bytes() == b"fresh binary"
        assert manager._binary_verified(path) is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_sidecar_explicit_checksum_pins_the_download(tmp_path: Path) -> None:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        binary = b"binary"
        info = tarfile.TarInfo("cortexdb-grpc")
        info.size = len(binary)
        archive.addfile(info, io.BytesIO(binary))
    data = payload.getvalue()
    _DownloadHandler.payload = data
    _DownloadHandler.checksum = "0" * 64
    server, thread = _serve(_DownloadHandler)
    try:
        base = "http://127.0.0.1:" + str(server.server_address[1])
        config = config_for(
            tmp_path,
            auto_download=True,
            sidecar_version="9.9.8",
            download_base_url=base,
            sidecar_sha256=hashlib.sha256(binary).hexdigest(),
        )

        assert SidecarManager(config).download().exists()

        wrong = config_for(
            tmp_path,
            auto_download=True,
            sidecar_version="9.9.7",
            download_base_url=base,
            sidecar_sha256="0" * 64,
        )
        with pytest.raises(SidecarError, match="checksum mismatch"):
            SidecarManager(wrong).download()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_existing_sidecar_binary_must_be_verified(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    binary = config.sidecar_path
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"binary")
    binary.chmod(0o755)
    manager = SidecarManager(config)

    with pytest.raises(SidecarError, match="unverified"):
        manager._ensure_binary()

    digest = hashlib.sha256(b"binary").hexdigest()
    pinned = config_for(tmp_path, sidecar_sha256=digest)
    assert SidecarManager(pinned)._ensure_binary() == binary
    assert SidecarManager(pinned).doctor()["binary_verified"] is True

    binary.write_bytes(b"tampered")
    with pytest.raises(SidecarError, match="mismatch"):
        SidecarManager(pinned)._ensure_binary()
    assert SidecarManager(pinned).doctor()["binary_verified"] is False


def test_sidecar_child_env_is_an_allowlist(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("PATH", "/usr/bin")
    manager = SidecarManager(config_for(tmp_path))

    env = manager._child_env()

    assert env["PATH"] == "/usr/bin"
    assert "OPENAI_API_KEY" not in env
    assert "DEEPSEEK_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["CORTEXDB_PATH"].endswith("cortexdb.db")


def test_sidecar_plaintext_remote_download_is_rejected(tmp_path: Path) -> None:
    config = config_for(
        tmp_path,
        auto_download=True,
        download_base_url="http://example.test/releases",
    )

    with pytest.raises(SidecarError, match="plain HTTP"):
        SidecarManager(config)._fetch("cortexdb-grpc_linux_amd64.tar.gz")


def test_sidecar_download_url_rejects_embedded_credentials() -> None:
    with pytest.raises(SidecarError, match="credentials"):
        SidecarManager._open("https://user:secret@example.test/file", timeout=1)


def test_sidecar_single_instance_lock(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    first = SidecarManager(config)
    second = SidecarManager(config)

    first._acquire_lock()
    try:
        with pytest.raises(SidecarError, match="another SoraAgent process"):
            second._acquire_lock()
    finally:
        first._release_lock()

    second._acquire_lock()
    second._release_lock()


def test_sidecar_adopts_a_persisted_endpoint(tmp_path: Path, monkeypatch) -> None:
    config = config_for(tmp_path)
    config.ensure_directories()
    config.token_path.write_text("token-123\n", encoding="utf-8")

    writer = SidecarManager(config)
    writer._http_addr = "127.0.0.1:4321"
    writer._grpc_addr = "127.0.0.1:4322"
    writer._write_state()

    class FakeClient:
        def __init__(self, http_addr: str, token: str, timeout: float = 10.0):
            self.http_addr = http_addr
            self.token = token
            self.timeout = timeout

        def health(self) -> bool:
            return self.http_addr == "127.0.0.1:4321" and self.token == "token-123"

    monkeypatch.setattr("sora_agent.memory.sidecar.CortexDBClient", FakeClient)

    reader = SidecarManager(config)
    assert reader._adopt_running() is True
    assert reader._http_addr == "127.0.0.1:4321"
    assert reader._grpc_addr == "127.0.0.1:4322"
    assert reader._adopted is True

    doctor = reader.doctor()
    assert doctor["running"] is True
    assert doctor["healthy"] is True

    reader.stop()
    assert config.sidecar_state_path.exists()
    reader.stop(force=True)
    assert not config.sidecar_state_path.exists()


def test_sidecar_discovers_a_linux_child_environment(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    proc = tmp_path / "proc"
    entry = proc / "1234"
    entry.mkdir(parents=True)
    (entry / "comm").write_text("cortexdb-grpc\n", encoding="utf-8")
    env = (
        f"CORTEXDB_PATH={config.db_path}\0"
        "CORTEXDB_HTTP_ADDR=127.0.0.1:9999\0"
        "CORTEXDB_GRPC_ADDR=127.0.0.1:9998\0"
        "CORTEXDB_GRPC_TOKEN=env-token\0"
    )
    (entry / "environ").write_bytes(env.encode("utf-8"))

    candidates = SidecarManager(config)._linux_candidates(proc)

    assert candidates == [
        {
            "http_addr": "127.0.0.1:9999",
            "grpc_addr": "127.0.0.1:9998",
            "token": "env-token",
            "pid": 1234,
        }
    ]


def test_hook_replaces_a_dead_sidecar_client(tmp_path: Path) -> None:
    class FlakyBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.alive = True

        def health(self) -> bool:
            return self.alive

    class RestartingSidecar:
        def __init__(self, client: FakeBackend) -> None:
            self.client = client
            self.calls = 0

        def ensure_running(self) -> FakeBackend:
            self.calls += 1
            return self.client

        def stop(self) -> None:
            pass

    first = FlakyBackend()
    replacement = FakeBackend()
    sidecar = RestartingSidecar(replacement)
    hook = MemoryHook(config_for(tmp_path), client=first, sidecar=cast(Any, sidecar))

    assert hook._backend() is first
    first.alive = False
    hook._health_checked_at = -1e9
    assert hook._backend() is replacement
    assert sidecar.calls == 1
    assert hook._backend() is replacement


def test_daily_search_ignores_stopwords_and_returns_no_answer(tmp_path: Path) -> None:
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    store = DailyStore(tmp_path / "daily", clock=lambda: now)
    store.append("user", "My badge number is BADGE-7781.", ts=now)
    store.append("user", "The vendor project is codenamed ORCHID-2741.", ts=now)

    assert store.search("What is the CEO's shoe size?", days=1) == []
    hits = store.search("What is my badge number?", days=1)
    assert hits and "BADGE-7781" in hits[0].content


class _StrictCortexBackend(FakeBackend):
    """Reject payload fields CortexDB's memory_save decoder does not know."""

    _ALLOWED: ClassVar[set[str]] = {
        "memory_id",
        "user_id",
        "session_id",
        "scope",
        "role",
        "content",
        "importance",
        "metadata",
        "entities",
        "relations",
        "supersedes",
        "ttl_seconds",
    }

    def __init__(self) -> None:
        super().__init__()
        self.saved: list[dict[str, Any]] = []

    def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(payload) - self._ALLOWED)
        if unknown:
            raise CortexDBError(400, 'json: unknown field "' + unknown[0] + '"')
        self.saved.append(dict(payload))
        return super().save_memory(payload)



def test_dream_consolidated_payload_uses_ttl_seconds_and_never_expires_at(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, now)
    backend = _StrictCortexBackend()
    daily.append(
        "user",
        "Remember the ORCHID launch on 2026-12-03.",
        ts=datetime(2026, 10, 26, 23, tzinfo=UTC),
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="event",
                    content="The ORCHID launch is on 2026-12-03.",
                    importance=0.7,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert report["consolidated_days"][0]["saved"] == 1
    saved = backend.saved[0]
    assert "expires_at" not in saved
    assert saved["ttl_seconds"] > 0
    assert saved["metadata"]["sora_expires_at"]
    assert saved["metadata"]["sora_kind"] == "consolidated"


def test_dream_consolidates_specialist_daily_with_provenance(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    specialist_dir = tmp_path / "delegations" / "research" / "workspace" / "daily"
    specialist = DailyStore(specialist_dir, session_id="specialist:research")
    specialist.append(
        "assistant",
        "The research specialist completed the literature review on Monday.",
        ts=day,
    )
    source = SpecialistSource(
        "research", specialist, specialist_dir, "Research Analyst"
    )
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="event",
                    content="The research specialist completed the literature review on Monday.",
                    importance=0.5,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: now,
        specialists=[source],
    ).run()

    assert report["errors"] == []
    entry = report["consolidated_days"][0]
    assert entry["source"] == "specialist:research"
    record = next(iter(backend.memories.values()))
    assert record["metadata"]["source"] == "specialist"
    assert record["metadata"]["specialist_id"] == "research"
    assert record["metadata"]["specialist_name"] == "Research Analyst"
    assert specialist.count(day.date()) == 0
    backup_dir = config.specialist_backup_dir / "research"
    assert backup_dir.exists()
    assert (backup_dir / "latest.json").exists()


def test_dream_keeps_daily_rows_after_repeated_failures(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "Please remember that the production launch is on Friday.",
        ts=day,
    )
    backend.fail_save = True
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content="The production launch is on Friday.",
                    importance=0.6,
                    source_ids=[1],
                )
            ]
        )
    )
    first = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run()
    second = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC),
    ).run()

    assert first["errors"] and second["errors"]
    assert first["consolidated_days"][0]["failed"] is True
    assert second["consolidated_days"][0]["failed"] is True
    assert daily.count(day.date()) == 1


def test_dream_keeps_daily_rows_when_backend_rejects_payload(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append(
        "user",
        "Please remember that the production launch is on Friday.",
        ts=day,
    )

    class RejectingBackend(FakeBackend):
        def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise CortexDBError(400, 'json: unknown field "expires_at"')

    backend = RejectingBackend()
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content="The production launch is on Friday.",
                    importance=0.6,
                    source_ids=[1],
                )
            ]
        )
    )
    first = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run()
    second = DreamRunner(
        config,
        daily,
        backend,
        consolidator=stub,
        clock=lambda: datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC),
    ).run()

    assert first["errors"] and second["errors"]
    assert first["consolidated_days"][0]["failed"] is True
    assert second["consolidated_days"][0]["failed"] is True
    assert daily.count(day.date()) == 1

def test_daily_only_consolidation_dedupes_and_archives(tmp_path: Path) -> None:
    from sora_agent.memory.consolidate import DailyConsolidator

    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append("user", "same note")
    daily.append("assistant", "same note")
    daily.append("user", "unique note")
    report = DailyConsolidator(
        config, daily, clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    ).run()

    assert report["mode"] == "daily_only"
    assert report["errors"] == []
    remaining = daily.read_day(day.date())
    assert [row["content"] for row in remaining] == ["same note", "unique note"]
    archive = config.daily_dir / "archive"
    assert list(archive.glob("*.db.zst"))


def test_memory_hook_daily_only_consolidates_without_backend(tmp_path: Path) -> None:
    config = MemoryConfig(
        root=tmp_path,
        enabled=True,
        daily_only=True,
        auto_download=False,
        dream_auto=False,
    )
    config.ensure_directories()
    daily = DailyStore(config.daily_dir, clock=lambda: datetime(2026, 10, 26, 23, tzinfo=UTC))
    daily.append("user", "duplicate note")
    daily.append("assistant", "duplicate note")
    hook = MemoryHook(config, daily=daily, client=None)
    try:
        report = hook.dream()
    finally:
        hook.close()
    assert report["mode"] == "daily_only"
    assert daily.count(datetime(2026, 10, 26).date()) == 1


def test_memory_hook_falls_back_to_consolidation_when_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    config = MemoryConfig(
        root=tmp_path,
        enabled=True,
        auto_download=False,
        dream_auto=False,
    )
    config.ensure_directories()
    daily = DailyStore(config.daily_dir, clock=lambda: datetime(2026, 10, 26, 23, tzinfo=UTC))
    daily.append("user", "same")
    daily.append("assistant", "same")
    hook = MemoryHook(config, daily=daily, client=None)
    monkeypatch.setattr(hook, "_backend", lambda: None)
    try:
        report = hook.dream()
    finally:
        hook.close()
    assert report["mode"] == "daily_only_fallback"
    assert report["longterm_unavailable"] is True
    assert daily.count(datetime(2026, 10, 26).date()) == 1


def test_memory_hook_fallback_reports_the_backend_error(tmp_path: Path) -> None:
    config = MemoryConfig(
        root=tmp_path,
        enabled=True,
        auto_download=False,
        dream_auto=False,
    )
    config.ensure_directories()
    daily = DailyStore(
        config.daily_dir,
        clock=lambda: datetime(2026, 10, 26, 23, tzinfo=UTC),
    )
    daily.append(
        "user",
        "same",
        ts=datetime(2026, 10, 26, 23, tzinfo=UTC),
    )
    hook = MemoryHook(config, daily=daily)
    try:
        report = hook.dream()
    finally:
        hook.close()
    assert report["mode"] == "daily_only_fallback"
    assert any(
        "cortexdb-grpc is not installed" in str(error)
        for error in report["errors"]
    )


def test_scheduler_pending_sees_specialist_daily(tmp_path: Path, monkeypatch) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config = MemoryConfig(
        root=tmp_path,
        enabled=True,
        daily_only=True,
        auto_download=False,
        dream_auto=False,
    )
    config.ensure_directories()
    delegations = tmp_path / "delegations"
    specialist_dir = delegations / "research" / "workspace" / "daily"
    specialist = DailyStore(specialist_dir, session_id="specialist:research")
    specialist.append(
        "assistant",
        "pending specialist note",
        ts=datetime(2026, 10, 26, 23, tzinfo=UTC),
    )
    monkeypatch.setenv("SORA_DELEGATIONS_ROOT", str(delegations))
    hook = MemoryHook(config, daily=DailyStore(config.daily_dir), client=None)
    try:
        assert hook._has_pending(now) is True
    finally:
        hook.close()


def test_recall_exposes_bounded_cortexdb_graph_facts(tmp_path: Path) -> None:
    class GraphRecallBackend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "m1",
                            "content": "Alice deployed Apollo on Kubernetes.",
                        },
                        "score": 0.9,
                    }
                ],
                "graph_facts": [
                    {
                        "subject": "Alice",
                        "predicate": "deployed",
                        "object": "Apollo",
                        "subject_id": "entity:alice",
                        "object_id": "entity:apollo",
                    }
                ],
            }

    daily = DailyStore(tmp_path)
    service = MemoryRecallService(
        daily, lambda: GraphRecallBackend(), retrieval_mode="auto"
    )
    text = service.recall("What did Alice deploy?", scope="longterm", k=4)
    assert "Graph facts:" in text
    assert "Alice —deployed→ Apollo" in text


def test_dream_uses_native_entity_graph_for_communities(tmp_path: Path) -> None:
    class NativeGraphBackend(FakeBackend):
        def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            assert name == "graph_list_all"
            return {
                "nodes": [],
                "edges": [
                    {"from": "memory:m1", "to": "entity:alice", "type": "mentions"},
                    {"from": "memory:m2", "to": "entity:alice", "type": "mentions"},
                    {"from": "memory:m2", "to": "entity:apollo", "type": "mentions"},
                    {"from": "memory:m3", "to": "entity:apollo", "type": "mentions"},
                ],
            }

    config = config_for(tmp_path)
    daily = DailyStore(config.daily_dir)
    runner = DreamRunner(config, daily, NativeGraphBackend())
    records = [
        {"id": "m1", "content": "unrelated words one"},
        {"id": "m2", "content": "unrelated words two"},
        {"id": "m3", "content": "unrelated words three"},
    ]
    assert runner._graph(records) == [
        ("m1", "m2", 1.0),
        ("m2", "m3", 1.0),
    ]


def test_daily_search_and_recall_respect_session_scope(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    daily.append(
        "user",
        "Alice secret code APOLLO is Friday.",
        session_id="telegram:alice",
    )
    daily.append(
        "user",
        "Bob secret code APOLLO is Monday.",
        session_id="telegram:bob",
    )

    hits = daily.search("APOLLO secret", k=10, days=2, session_ids=["telegram:alice"])
    assert [hit.content for hit in hits] == [
        "Alice secret code APOLLO is Friday."
    ]

    service = MemoryRecallService(daily)
    text = service.recall(
        "APOLLO secret", scope="daily", session_id="telegram:bob"
    )
    assert "Monday" in text
    assert "Friday" not in text


def test_memory_hook_binds_recall_to_the_active_session(tmp_path: Path) -> None:
    from types import SimpleNamespace

    hook = MemoryHook(config_for(tmp_path), client=FakeBackend())
    hook.before_run("Alice likes tea.", SimpleNamespace(session_id="a"))
    hook.after_run(SimpleNamespace(proposal="Noted tea."), SimpleNamespace(session_id="a"))
    hook.before_run("Bob likes coffee.", SimpleNamespace(session_id="b"))
    hook.after_run(SimpleNamespace(proposal="Noted coffee."), SimpleNamespace(session_id="b"))

    hook.before_run("unrelated", SimpleNamespace(session_id="a"))
    text = hook.recall("likes", scope="daily")
    assert "tea" in text
    assert "coffee" not in text


def test_daily_store_preserves_user_id(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    daily.append("user", "Alice likes tea.", session_id="chat-a", user_id="telegram:alice")
    row = daily.read_day(datetime.now(UTC).date())[0]
    assert row["user_id"] == "telegram:alice"


def test_memory_hook_uses_the_inbound_principal(tmp_path: Path) -> None:
    from types import SimpleNamespace

    hook = MemoryHook(config_for(tmp_path), client=FakeBackend())
    state = SimpleNamespace(session_id="a", user_id="telegram:alice")
    hook.before_run("Alice likes tea.", state)
    hook.after_run(SimpleNamespace(proposal="Noted."), state)
    row = hook.daily.read_day(datetime.now(UTC).date())[0]
    assert row["user_id"] == "telegram:alice"



def test_dream_consolidation_uses_the_daily_user_principal(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path)
    daily = DailyStore(config.daily_dir)
    daily.append(
        "user",
        "Alice likes green tea on Friday afternoons.",
        session_id="telegram:alice",
        user_id="telegram:alice",
    )
    backend = _GraphBackend()
    runner = DreamRunner(config, daily, backend)
    report = runner.run(include_today=True)

    assert report["errors"] == []
    assert len(backend.saved_payloads) == 1
    saved = backend.saved_payloads[0]
    assert saved["user_id"] == "telegram:alice"
    assert saved["metadata"]["sora_kind"] == "consolidated"
    assert saved["metadata"]["kind"] == "note"
    assert report["consolidated_days"][0]["user_id"] == "telegram:alice"

def test_longterm_recall_passes_the_principal_to_the_backend(tmp_path: Path) -> None:
    class CaptureBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.options: dict[str, Any] = {}

        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            self.options = options
            return {"memories": []}

    backend = CaptureBackend()
    service = MemoryRecallService(DailyStore(tmp_path), lambda: backend, user_id="sora")
    service.recall(
        "hello", scope="longterm", user_id="telegram:alice"
    )
    assert backend.options["user_id"] == "telegram:alice"


def test_decay_progresses_beyond_the_old_threshold(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    backend.save_memory(
        {
            "memory_id": "old",
            "content": "A completed memory from an earlier dream.",
            "importance": 0.5,
            "metadata": {
                "sora_kind": "consolidated",
                "kind": "note",
                "dream_round": 2,
                "last_decay": "2026-10-26T00:00:00+00:00",
            },
        }
    )
    DreamRunner(config, daily, backend, clock=lambda: now).run()
    assert backend.memories["old"]["importance"] == 0.49

    # Same-day rerun is idempotent.
    DreamRunner(config, daily, backend, clock=lambda: now).run()
    assert backend.memories["old"]["importance"] == 0.49

    later = datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC)
    DreamRunner(config, daily, backend, clock=lambda: later).run()
    assert backend.memories["old"]["importance"] == 0.4802


def test_ttl_expires_old_memories_without_an_explicit_timestamp(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    config = MemoryConfig(
        root=config.root,
        auto_download=False,
        dream_auto=False,
        ttl_days=1,
    )
    backend.save_memory(
        {
            "memory_id": "old",
            "content": "An old memory that should expire.",
            "importance": 0.5,
            "metadata": {
                "sora_kind": "verbatim",
                "source_day": "2026-10-20",
                "dream_round": 2,
            },
        }
    )
    report = DreamRunner(config, daily, backend, clock=lambda: now).run()
    assert "old" not in backend.memories
    assert any(action["op"] == "expire" for action in report["actions"])


def test_dream_lifecycle_covers_memories_beyond_the_cohort_cap(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    base_config, daily, _ = _dream_setup(tmp_path, day)
    config = MemoryConfig(
        root=base_config.root,
        auto_download=False,
        dream_auto=False,
        dream_max_memories=2,
        dream_max_updates=10,
    )
    backend = FakeBackend()
    for index in range(5):
        backend.save_memory(
            {
                "memory_id": f"m-{index}",
                "content": f"Old memory {index}",
                "importance": 0.5,
                "metadata": {
                    "sora_kind": "verbatim",
                    "dream_round": 2,
                    "last_decay": "2026-10-25T00:00:00+00:00",
                },
            }
        )

    report = DreamRunner(config, daily, backend, clock=lambda: now).run()

    assert report["errors"] == []
    assert all(
        record["importance"] == 0.49
        for record in backend.memories.values()
    )


def test_dream_decay_rotates_when_updates_are_capped(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    base_config, daily, _ = _dream_setup(tmp_path, now)
    config = MemoryConfig(
        root=base_config.root,
        auto_download=False,
        dream_auto=False,
        dream_max_updates=2,
    )
    backend = FakeBackend()
    for memory_id in ("a", "b", "c"):
        backend.save_memory(
            {
                "memory_id": memory_id,
                "content": f"Memory {memory_id}",
                "importance": 0.5,
                "metadata": {
                    "sora_kind": "consolidated",
                    "kind": "note",
                    "dream_round": 2,
                },
            }
        )

    DreamRunner(config, daily, backend, clock=lambda: now).run()
    assert backend.memories["c"]["importance"] == 0.5

    later = datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC)
    DreamRunner(config, daily, backend, clock=lambda: later).run()
    assert backend.memories["c"]["importance"] == 0.49


def test_dream_succeeds_without_zstd_support(tmp_path: Path, monkeypatch) -> None:
    from sora_agent.memory import backup as backup_module

    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append("user", "Remember this.")
    monkeypatch.setattr(backup_module, "zstd_available", lambda: False)

    report = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run()

    assert report["errors"] == []
    assert daily.count(day.date()) == 0
    backups = [
        action for action in report["actions"] if action.get("op") == "backup"
    ]
    assert backups
    assert all(
        str(action.get("file") or "").endswith(".db")
        for action in backups
    )


def test_recall_ranks_a_relevant_daily_hit_above_low_score_longterm(
    tmp_path: Path,
) -> None:
    daily = DailyStore(tmp_path)
    daily.append("user", "Apollo is deployed on Kubernetes.", ts=None)

    class LowBackend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "stale",
                            "content": "Old unrelated note about lunch.",
                            "created_at": "2026-01-01T00:00:00+00:00",
                            "importance": 0.1,
                        },
                        "score": 0.01,
                    }
                ]
            }

    service = MemoryRecallService(daily, lambda: LowBackend(), top_k=1)
    items, _note = service.collect("Where is Apollo deployed?", k=1)
    assert items[0].source == "daily"
    assert "Apollo" in items[0].content


def test_recall_format_keeps_the_first_ranked_item_under_budget() -> None:
    from sora_agent.memory.recall import RecallItem

    items = [
        RecallItem("longterm", "important", "This is the important fact.", 1.0),
        RecallItem("daily", "daily:1", "A lower-ranked recent message.", 0.1),
    ]
    text = MemoryRecallService.format(items, max_chars=160)
    assert "This is the important fact." in text
    assert text.startswith("Memory results")


def test_memory_hook_respects_the_tool_result_budget(tmp_path: Path) -> None:
    hook = MemoryHook(
        config_for(tmp_path),
        client=FakeBackend(),
        tool_result_budget=900,
    )
    assert hook.recall_service.max_chars == 700


def test_memory_availability_reports_missing_embedder(tmp_path: Path) -> None:
    class NoEmbedder(FakeBackend):
        def info(self) -> dict[str, Any]:
            return {"has_embedder": False}

    hook = MemoryHook(config_for(tmp_path), client=NoEmbedder())
    status = hook.availability(probe=True)
    assert status["embedder"] is False


def test_recall_config_fusion_cache_and_rerank(tmp_path: Path, monkeypatch) -> None:
    config = MemoryConfig(root=tmp_path)
    assert config.recall_fusion == "rrf"
    assert config.recall_cache_ttl == 300.0
    assert config.recall_rerank is True
    assert MemoryConfig(root=tmp_path, recall_fusion="bogus").recall_fusion == "rrf"
    assert MemoryConfig(root=tmp_path, recall_cache_ttl=99_999).recall_cache_ttl == 3600.0

    monkeypatch.setenv("SORA_MEMORY_RECALL_FUSION", "normalized")
    monkeypatch.setenv("SORA_MEMORY_RECALL_CACHE_TTL", "12.5")
    monkeypatch.setenv("SORA_MEMORY_RECALL_RERANK", "0")
    loaded = MemoryConfig.from_env()
    assert loaded.recall_fusion == "normalized"
    assert loaded.recall_cache_ttl == 12.5
    assert loaded.recall_rerank is False


def test_recall_service_accepts_fusion_modes(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    assert MemoryRecallService(daily).fusion == "rrf"
    assert MemoryRecallService(daily, fusion="normalized").fusion == "normalized"
    assert MemoryRecallService(daily, fusion="nope").fusion == "rrf"


def test_recall_reports_latency_and_source_stats(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 26, 12, tzinfo=UTC)
    daily = DailyStore(tmp_path, clock=lambda: moment)
    daily.append("user", "Apollo is deployed on Kubernetes.")

    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {"memory": {"id": "m1", "content": "Apollo ships weekly."},
                     "score": 0.8}
                ]
            }

    service = MemoryRecallService(daily, lambda: Backend())
    service.collect("Apollo deploy")

    stats = service.last_stats
    assert stats["daily"] == 1
    assert stats["longterm"] == 1
    assert stats["returned"] >= 1
    assert "latency_ms" in stats
    assert stats["fusion"] == "rrf"


def test_recall_dedupes_near_duplicate_longterm_hits(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    first = (
        "The Apollo release deploys to Kubernetes in the production cluster "
        "every Friday at noon UTC."
    )
    second = (
        "The Apollo release deploys to Kubernetes in the production cluster "
        "each Friday at noon UTC."
    )

    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {"memory": {"id": "m1", "content": first}, "score": 0.9},
                    {"memory": {"id": "m2", "content": second}, "score": 0.8},
                ]
            }

    service = MemoryRecallService(daily, lambda: Backend(), top_k=5)
    items, _note = service.collect("Apollo deployment")

    assert len([item for item in items if item.source == "longterm"]) == 1
    assert service.last_stats["duplicates"] == 1


def test_recall_rerank_disabled_keeps_near_duplicates(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    first = (
        "The Apollo release deploys to Kubernetes in the production cluster "
        "every Friday at noon UTC."
    )
    second = (
        "The Apollo release deploys to Kubernetes in the production cluster "
        "each Friday at noon UTC."
    )

    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {"memory": {"id": "m1", "content": first}, "score": 0.9},
                    {"memory": {"id": "m2", "content": second}, "score": 0.8},
                ]
            }

    service = MemoryRecallService(daily, lambda: Backend(), top_k=5, rerank=False)
    items, _note = service.collect("Apollo deployment")

    assert len([item for item in items if item.source == "longterm"]) == 2


def test_memory_doctor_reports_recall_controls(tmp_path: Path) -> None:
    hook = MemoryHook(config_for(tmp_path), client=FakeBackend())
    config = hook.doctor()["config"]
    assert config["recall_fusion"] == "rrf"
    assert config["recall_cache_ttl"] == 300.0
    assert config["recall_rerank"] is True
    assert isinstance(config["recall_last"], dict)


def test_daily_store_upgrades_legacy_schema_version(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 26, 12, tzinfo=UTC)
    store = DailyStore(tmp_path, clock=lambda: moment)
    store.append("user", "schema upgrade probe")

    conn = sqlite3.connect(str(store.path_for(moment.date())))
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 3
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    finally:
        conn.close()
    names = {row[0] for row in rows}
    assert "messages_fts" in names


def test_daily_store_uses_trigram_for_cjk_when_available(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 26, 12, tzinfo=UTC)
    store = DailyStore(tmp_path, clock=lambda: moment)
    store.append("user", "本日のデプロイは月曜日です。")

    conn = sqlite3.connect(str(store.path_for(moment.date())))
    try:
        has_trigram = store._has_table(conn, "messages_fts_tri")
    finally:
        conn.close()
    if not has_trigram:
        pytest.skip("SQLite built without the trigram tokenizer")

    hits = store.search("プロイは月曜", days=1)
    assert [hit.message_id for hit in hits] == [1]


def test_cortexdb_client_caches_health_probes() -> None:
    server, thread = _serve(_ClientHandler)
    try:
        port = server.server_address[1]
        client = CortexDBClient("127.0.0.1:" + str(port), token="secret")
        assert client.health() is True
        assert client.health() is True
        assert server.health_calls == 1
        client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dedupe_classify_match_detects_duplicates_and_conflicts() -> None:
    assert (
        classify_match(
            "The ORCHID launch is on 2026-12-03.",
            "The ORCHID launch is on 2026-12-03 at noon.",
        )
        == "duplicate"
    )
    assert (
        classify_match(
            "The ORCHID launch is on 2026-12-03.",
            "The ORCHID launch is on 2026-12-05.",
        )
        == "conflict"
    )
    assert (
        classify_match(
            "The ORCHID launch is on Friday.",
            "The ORCHID launch is on Monday.",
        )
        == "conflict"
    )
    assert classify_match("Marco likes tea.", "Marco works on Apollo.") is None
    assert is_durable_kind("preference") is True
    assert is_durable_kind("decision") is True
    assert is_durable_kind("fact") is True
    assert is_durable_kind("event") is False
    assert is_durable_kind("task") is False
    assert is_durable_kind("note") is False


def test_dream_durable_kinds_never_expire_or_decay(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)

    class CaptureBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.saved_payloads: list[dict[str, Any]] = []

        def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.saved_payloads.append(dict(payload))
            return super().save_memory(payload)

    backend = CaptureBackend()
    daily.append(
        "user",
        "I prefer dark mode and the ORCHID launch is on 2026-12-03.",
        ts=day,
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="preference",
                    content="Marco prefers dark mode.",
                    importance=0.7,
                    source_ids=[1],
                ),
                MemoryCandidate(
                    kind="event",
                    content="The ORCHID launch is on 2026-12-03.",
                    importance=0.7,
                    source_ids=[1],
                ),
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    durable_payload = next(
        payload
        for payload in backend.saved_payloads
        if "dark mode" in payload["content"]
    )
    transient_payload = next(
        payload
        for payload in backend.saved_payloads
        if "ORCHID" in payload["content"]
    )
    assert durable_payload["metadata"]["durable"] is True
    assert "sora_expires_at" not in durable_payload["metadata"]
    assert "ttl_seconds" not in durable_payload
    assert transient_payload["metadata"].get("durable") is None
    assert transient_payload["metadata"]["sora_expires_at"]
    assert transient_payload["ttl_seconds"] > 0

    later = datetime(2027, 6, 1, 0, 0, 1, tzinfo=UTC)
    second = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: later
    ).run()

    assert second["errors"] == []
    remaining = list(backend.memories.values())
    assert len(remaining) == 1
    assert "dark mode" in remaining[0]["content"]
    assert remaining[0]["importance"] == 0.7


def test_dream_across_days_merges_into_one_memory(tmp_path: Path) -> None:
    day1 = datetime(2026, 10, 25, 23, tzinfo=UTC)
    day2 = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config = config_for(tmp_path)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE TABLE seed(x)")
    conn.commit()
    conn.close()
    daily = DailyStore(config.daily_dir, clock=lambda: day2)
    daily.append("user", "The ORCHID launch is on 2026-12-03.", ts=day1)
    daily.append(
        "user", "The ORCHID launch is on 2026-12-03 at noon.", ts=day2
    )

    class DayConsolidator:
        def __call__(self, day, turns, known_entities=()):
            if day == day1.date():
                return ConsolidationResult(
                    memories=[
                        MemoryCandidate(
                            kind="event",
                            content="The ORCHID launch is on 2026-12-03.",
                            importance=0.5,
                            observed_at=day1.isoformat(),
                            source_ids=[1],
                        )
                    ]
                )
            return ConsolidationResult(
                memories=[
                    MemoryCandidate(
                        kind="event",
                        content="The ORCHID launch is on 2026-12-03 at noon.",
                        importance=0.7,
                        observed_at=day2.isoformat(),
                        source_ids=[1],
                    )
                ]
            )

    backend = FakeBackend()
    report = DreamRunner(
        config, daily, backend, consolidator=DayConsolidator(), clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
    record = next(iter(backend.memories.values()))
    assert record["content"] == "The ORCHID launch is on 2026-12-03 at noon."
    assert record["importance"] == 0.7
    assert record["metadata"]["source_days"] == ["2026-10-25", "2026-10-26"]
    assert record["metadata"]["observed_at"] == day1.isoformat()
    assert len(report["consolidated_days"]) == 2


def test_dream_near_duplicate_updates_existing_instead_of_inserting(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append(
        "user", "The ORCHID launch is on 2026-12-03 at noon.", ts=day
    )
    old_content = "The ORCHID launch is on 2026-12-03."
    new_content = "The ORCHID launch is on 2026-12-03 at noon."
    backend = FakeBackend()
    backend.save_memory(
        {
            "memory_id": memory_id_for(old_content),
            "content": old_content,
            "importance": 0.4,
            "metadata": {
                "sora_kind": "consolidated",
                "kind": "event",
                "source_days": ["2026-10-25"],
                "entities": ["ORCHID"],
            },
        }
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="event",
                    content=new_content,
                    importance=0.7,
                    source_ids=[1],
                    entities=["ORCHID"],
                )
            ],
            entities=[EntityCandidate(name="ORCHID", type="event")],
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
    record = next(iter(backend.memories.values()))
    assert record["content"] == new_content
    assert record["importance"] == 0.7
    assert record["metadata"]["source_days"] == ["2026-10-25", "2026-10-26"]
    entry = report["consolidated_days"][0]
    assert entry["saved"] == 0
    assert entry["updated"] == 1
    assert any(
        action["op"] == "update" and action.get("match") == "near"
        for action in report["actions"]
    )


def test_dream_near_duplicate_prefers_backend_search(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    old_content = "The ORCHID launch is on 2026-12-03."
    new_content = "The ORCHID launch is on 2026-12-03 at noon."
    old_id = memory_id_for(old_content)

    class SearchBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.searches: list[tuple[str, int, dict[str, Any]]] = []

        def search_memory(
            self, query: str, top_k: int = 8, **options: Any
        ) -> dict[str, Any]:
            self.searches.append((query, top_k, dict(options)))
            return {
                "results": [
                    {
                        "memory": {
                            "id": old_id,
                            "content": old_content,
                            "user_id": "sora",
                            "importance": 0.4,
                            "metadata": {
                                "sora_kind": "consolidated",
                                "kind": "event",
                            },
                        },
                        "score": 0.9,
                    }
                ]
            }

    backend = SearchBackend()
    backend.save_memory(
        {
            "memory_id": old_id,
            "content": old_content,
            "importance": 0.4,
            "user_id": "sora",
            "metadata": {"sora_kind": "consolidated", "kind": "event"},
        }
    )
    daily.append("user", new_content, ts=day)
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="event",
                    content=new_content,
                    importance=0.7,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert backend.searches == [
        (
            new_content,
            5,
            {
                "user_id": "sora",
                "scope": "user",
                "retrieval_mode": "lexical",
            },
        )
    ]
    assert len(backend.memories) == 1
    record = backend.memories[old_id]
    assert record["content"] == new_content
    assert record["importance"] == 0.7


def test_dream_merges_near_duplicate_candidates_in_one_batch(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append(
        "user", "The production deploy happens on Friday morning sharp.", ts=day
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="task",
                    content="The production deploy happens on Friday morning.",
                    importance=0.5,
                    source_ids=[1],
                ),
                MemoryCandidate(
                    kind="task",
                    content="The production deploy happens on Friday morning sharp.",
                    importance=0.7,
                    source_ids=[1],
                ),
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
    entry = report["consolidated_days"][0]
    assert entry["items"] == 1
    assert entry["saved"] == 1
    record = next(iter(backend.memories.values()))
    assert record["content"] == (
        "The production deploy happens on Friday morning sharp."
    )
    assert record["importance"] == 0.7


def test_dream_conflict_supersedes_old_memory_and_requests_wake(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append("user", "Actually the ORCHID launch moved to 2026-12-05.", ts=day)
    old_content = "The ORCHID launch is on 2026-12-03."
    new_content = "The ORCHID launch is on 2026-12-05."
    old_id = memory_id_for(old_content)
    backend = FakeBackend()
    backend.save_memory(
        {
            "memory_id": old_id,
            "content": old_content,
            "importance": 0.6,
            "user_id": "sora",
            "metadata": {
                "sora_kind": "consolidated",
                "kind": "event",
                "source_days": ["2026-10-25"],
            },
        }
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="event",
                    content=new_content,
                    importance=0.7,
                    observed_at=day.isoformat(),
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert old_id not in backend.memories
    assert memory_id_for(new_content) in backend.memories
    conflict = next(
        record
        for record in backend.memories.values()
        if record["id"].startswith("dream:conflict:")
    )
    assert conflict["importance"] == 0.8
    assert conflict["metadata"]["durable"] is True
    assert conflict["metadata"]["wake_requested"] is True
    assert conflict["metadata"]["conflict"]["existing_id"] == old_id
    assert conflict["metadata"]["conflict"]["candidate_content"] == new_content
    assert "2026-12-03" in conflict["content"]
    assert "2026-12-05" in conflict["content"]
    assert len(report["conflicts"]) == 1
    assert report["conflicts"][0]["superseded_id"] == old_id
    assert report["wake_requested"] is True
    assert report["consolidated_days"][0]["conflicts"] == 1
    assert any(
        action["op"] == "supersede" and action["memory_id"] == old_id
        for action in report["actions"]
    )
    assert len(backend.memories) == 2


def test_dream_conflict_cap_skips_supersede(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config = config_for(tmp_path, dream_max_conflicts=0)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE TABLE seed(x)")
    conn.commit()
    conn.close()
    daily = DailyStore(config.daily_dir, clock=lambda: day)
    daily.append("user", "Actually the ORCHID launch moved to 2026-12-05.", ts=day)
    old_content = "The ORCHID launch is on 2026-12-03."
    new_content = "The ORCHID launch is on 2026-12-05."
    old_id = memory_id_for(old_content)
    backend = FakeBackend()
    backend.save_memory(
        {
            "memory_id": old_id,
            "content": old_content,
            "importance": 0.6,
            "metadata": {
                "sora_kind": "consolidated",
                "kind": "event",
                "source_days": ["2026-10-25"],
            },
        }
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="event",
                    content=new_content,
                    importance=0.7,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert "dream_max_conflicts" in report["caps_hit"]
    assert old_id in backend.memories
    assert memory_id_for(new_content) not in backend.memories
    assert report["consolidated_days"][0]["skipped"] == 1
    assert report["wake_requested"] is False
    assert report["conflicts"] == []


def test_recall_format_renders_provenance_tags() -> None:
    from sora_agent.memory.recall import RecallItem

    moment = datetime(2026, 10, 20, 9, tzinfo=UTC)
    items = [
        RecallItem(
            "longterm",
            "mem:1",
            "UNBC is in Prince George.",
            0.5,
            timestamp=moment,
            kind="fact",
        ),
        RecallItem(
            "longterm",
            "mem:2",
            "Marco may prefer UNBC.",
            0.4,
            timestamp=moment,
            kind="insight",
            inferred=True,
        ),
    ]
    text = MemoryRecallService.format(items)
    assert "[fact · 2026-10-20]" in text
    assert "[insight · inferred]" in text


def test_dream_labels_communities_and_saves_judged_insights(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, now)

    class GraphInsightBackend(FakeBackend):
        def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            if name != "graph_list_all":
                raise AssertionError(name)
            edges: list[dict[str, Any]] = []
            for memory_id, entities in {
                "m1": ["alpha", "beta"],
                "m2": ["gamma", "delta"],
                "m3": ["alpha", "gamma"],
                "m4": ["beta", "delta"],
            }.items():
                for entity in entities:
                    edges.append(
                        {
                            "from": f"memory:{memory_id}",
                            "to": f"entity:{entity}",
                            "type": "mentions",
                        }
                    )
            return {"nodes": [], "edges": edges}

    backend = GraphInsightBackend()
    records = [
        ("m1", ["Alpha", "Beta"]),
        ("m2", ["Gamma", "Delta"]),
        ("m3", ["Alpha", "Gamma"]),
        ("m4", ["Beta", "Delta"]),
    ]
    for memory_id, entities in records:
        backend.save_memory(
            {
                "memory_id": memory_id,
                "content": f"Memory {memory_id} about {', '.join(entities)}.",
                "importance": 0.6,
                "user_id": "sora",
                "metadata": {
                    "sora_kind": "consolidated",
                    "kind": "fact",
                    "durable": True,
                    "entities": entities,
                    "source_days": ["2026-10-25"],
                    "observed_at": "2026-10-25T10:00:00+00:00",
                },
            }
        )
    insight = InsightResult(
        insights=[
            InsightCandidate(
                content="Alpha and Delta connect through two memories.",
                source_ids=["m1", "m2"],
                entity_names=["Alpha", "Hey"],
                confidence=0.8,
            )
        ]
    )
    stub = StubConsolidator(insights=insight)
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert report["communities"]
    community = report["communities"][0]
    assert sorted(community["members"]) == ["m1", "m2", "m3", "m4"]
    assert "Alpha" in community["entities"]
    labels = {
        backend.memories[memory_id]["metadata"].get("dream_community")
        for memory_id, _entities in records
    }
    assert labels == {community["label"]}
    assert stub.insight_calls
    candidate_ids = {
        tuple(memory["id"] for memory in candidate["memories"])
        for candidate in stub.insight_calls[0]
    }
    assert ("m1", "m2") in candidate_ids
    assert ("m3", "m4") in candidate_ids

    insight_id = memory_id_for("Alpha and Delta connect through two memories.")
    saved = backend.memories[insight_id]
    assert saved["metadata"]["kind"] == "insight"
    assert saved["metadata"]["origin"] == "inference"
    assert saved["metadata"]["confidence"] == 0.8
    assert saved["metadata"]["source_ids"] == ["m1", "m2"]
    assert saved["metadata"]["entities"] == ["Alpha"]
    assert "durable" not in saved["metadata"]
    assert saved["metadata"]["sora_expires_at"]
    assert saved["importance"] == 0.66
    assert len(report["inferences"]) == 1
    assert any(action["op"] == "insight" for action in report["actions"])


def test_recall_canonical_entity_hints_match_aliases(tmp_path: Path) -> None:
    class Backend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.options: dict[str, Any] = {}

        def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            assert name == "graph_list_all"
            return {
                "nodes": [
                    {
                        "id": "entity:unbc",
                        "label": "UNBC",
                        "type": "organization",
                        "degree": 3,
                        "aliases": ["University of Northern British Columbia"],
                    },
                    {
                        "id": "entity:hey",
                        "label": "Hey",
                        "type": "topic",
                        "degree": 9,
                    },
                ],
                "edges": [],
            }

        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            self.options = dict(options)
            return {"memories": []}

    daily = DailyStore(tmp_path)
    alias_backend = Backend()
    service = MemoryRecallService(
        daily, lambda: alias_backend, retrieval_mode="auto"
    )
    service.recall("Tell me about the University of Northern British Columbia")
    assert alias_backend.options["entity_names"] == ["UNBC"]

    stopword_backend = Backend()
    other = MemoryRecallService(
        daily, lambda: stopword_backend, retrieval_mode="auto"
    )
    other.recall("hey what is up")
    assert "entity_names" not in stopword_backend.options


def test_recall_filters_co_occurs_and_caps_graph_facts(tmp_path: Path) -> None:
    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            facts: list[dict[str, Any]] = [
                {"subject": "Hey", "predicate": "co_occurs", "object": "Whenever"}
            ]
            for index in range(8):
                facts.append(
                    {
                        "subject": "Alice",
                        "predicate": "works_on",
                        "object": f"Apollo {index}",
                    }
                )
            facts.append(
                {"subject": "Alice", "predicate": "works_on", "object": "Apollo 0"}
            )
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "m1",
                            "content": "Alice works on Apollo.",
                        },
                        "score": 0.9,
                    }
                ],
                "graph_facts": facts,
            }

    daily = DailyStore(tmp_path)
    service = MemoryRecallService(
        daily, lambda: Backend(), retrieval_mode="auto", max_graph_facts=5
    )
    items, _note = service.collect("Alice Apollo", scope="longterm", k=20)
    graph_items = [item for item in items if item.source == "graph"]
    assert len(graph_items) == 5
    assert all("co_occurs" not in item.content for item in graph_items)
    assert len({item.content for item in graph_items}) == 5

    disabled = MemoryRecallService(
        daily, lambda: Backend(), retrieval_mode="auto", graph_facts=False
    )
    items, _note = disabled.collect("Alice Apollo", scope="longterm", k=20)
    assert not [item for item in items if item.source == "graph"]


def test_recall_community_boost_adds_one_same_community_neighbour(
    tmp_path: Path,
) -> None:
    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "m1",
                            "content": (
                                "Apollo release deploys to Kubernetes on Friday "
                                "in production."
                            ),
                            "metadata": {
                                "dream_community": 1,
                                "entities": ["Apollo", "Kubernetes", "Friday"],
                                "kind": "fact",
                            },
                        },
                        "score": 0.9,
                    },
                    {
                        "memory": {
                            "id": "m2",
                            "content": (
                                "Apollo release deploys to Kubernetes on Friday "
                                "in production cluster."
                            ),
                            "metadata": {
                                "dream_community": 1,
                                "entities": ["Apollo", "Kubernetes"],
                            },
                        },
                        "score": 0.8,
                    },
                    {
                        "memory": {
                            "id": "m3",
                            "content": (
                                "Apollo release notes for Kubernetes are published "
                                "monthly."
                            ),
                            "metadata": {
                                "dream_community": 2,
                                "entities": ["Apollo", "Kubernetes"],
                            },
                        },
                        "score": 0.7,
                    },
                ]
            }

    daily = DailyStore(tmp_path)
    service = MemoryRecallService(
        daily, lambda: Backend(), retrieval_mode="lexical", top_k=3
    )
    items, _note = service.collect("Apollo release", scope="longterm", k=3)

    identifiers = [item.identifier for item in items]
    assert "m1" in identifiers
    assert "m2" in identifiers
    assert service.last_stats["community_boosted"] == 1


def test_recall_filters_lexical_longterm_hits_without_significant_overlap(
    tmp_path: Path,
) -> None:
    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "related",
                            "content": "Apollo deploys on Friday.",
                            "metadata": {"kind": "fact"},
                        },
                        "score": 0.9,
                    },
                    {
                        "memory": {
                            "id": "noise",
                            "content": "Old unrelated note about lunch.",
                            "metadata": {"kind": "fact"},
                        },
                        "score": 0.8,
                    },
                ]
            }

    daily = DailyStore(tmp_path)
    service = MemoryRecallService(
        daily, lambda: Backend(), retrieval_mode="lexical"
    )
    items, _note = service.collect("Apollo deployment", scope="longterm")
    assert [item.identifier for item in items] == ["related"]

    class GraphHintBackend(FakeBackend):
        def call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            assert name == "graph_list_all"
            return {
                "nodes": [
                    {
                        "id": "entity:unbc",
                        "label": "UNBC",
                        "type": "organization",
                        "degree": 2,
                    }
                ],
                "edges": [],
            }

        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {
                "memories": [
                    {
                        "memory": {
                            "id": "graph-only",
                            "content": "The user is considering a northern university.",
                            "metadata": {"kind": "fact"},
                        },
                        "score": 0.7,
                    }
                ]
            }

    hinted = MemoryRecallService(
        daily, lambda: GraphHintBackend(), retrieval_mode="auto"
    )
    items, _note = hinted.collect("Where is UNBC?", scope="longterm")
    assert [item.identifier for item in items] == ["graph-only"]


def test_recall_write_back_updates_recall_count_and_uses_observed_at(
    tmp_path: Path,
) -> None:
    daily = DailyStore(tmp_path)
    observed = datetime(2026, 10, 20, 9, tzinfo=UTC)
    memory = {
        "id": "mem:orbital",
        "content": "The ORBITAL launch is on 2026-12-03.",
        "importance": 0.5,
        "created_at": "2026-10-27T00:00:00+00:00",
        "metadata": {
            "observed_at": observed.isoformat(),
            "recall_count": 2,
            "sora_kind": "consolidated",
        },
    }

    class Backend(FakeBackend):
        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            return {"memories": [{"memory": dict(memory), "score": 0.9}]}

    backend = Backend()
    backend.save_memory(
        {
            "memory_id": "mem:orbital",
            "content": memory["content"],
            "importance": 0.5,
            "metadata": dict(memory["metadata"]),
        }
    )
    service = MemoryRecallService(daily, lambda: backend, retrieval_mode="lexical")
    items, _note = service.collect("ORBITAL launch", scope="longterm")

    assert len(items) == 1
    assert items[0].timestamp == observed
    record = backend.memories["mem:orbital"]
    assert record["metadata"]["recall_count"] == 3
    assert record["metadata"]["last_recalled_at"]
    assert record["importance"] == 0.52


def _legacy_row(
    memory_id: str,
    day: str,
    message_id: int,
    role: str,
    content: str,
) -> dict[str, Any]:
    return {
        "id": memory_id,
        "content": content,
        "role": role,
        "importance": 0.45,
        "created_at": f"{day} 00:00:00",
        "metadata": {
            "sora_kind": "verbatim",
            "sora_role": role,
            "source_day": day,
            "source_message_id": message_id,
            "sora_expires_at": "2027-01-01T00:00:00+00:00",
        },
    }


def test_rebuild_transcript_rows_order_and_roles() -> None:
    records = [
        _legacy_row(
            "daily:2026-10-25:2",
            "2026-10-25",
            2,
            "assistant",
            "Noted, the launch is Friday.",
        ),
        _legacy_row(
            "daily:2026-10-25:1",
            "2026-10-25",
            1,
            "user",
            "The launch is on Friday.",
        ),
    ]
    inventory = classify_legacy(records)
    day = date(2026, 10, 25)
    rows = transcript_rows(inventory.transcript_records(day), day, "sora")

    assert [row["id"] for row in rows] == [1, 2]
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert rows[0]["ts"] == "2026-10-25T00:00:00+00:00"
    assert rows[0]["user_id"] == "sora"


def test_rebuild_dry_run_plans_without_writes(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    backend.memories["daily:2026-10-26:1"] = _legacy_row(
        "daily:2026-10-26:1",
        "2026-10-26",
        1,
        "user",
        "Alice is deploying Apollo to the Kubernetes cluster on Friday.",
    )
    backend.memories["daily:2026-10-26:2"] = _legacy_row(
        "daily:2026-10-26:2",
        "2026-10-26",
        2,
        "assistant",
        "Understood, the Apollo deploy is scheduled for Friday.",
    )
    backend.memories["dream:link:old"] = {
        "id": "dream:link:old",
        "content": "legacy link",
        "metadata": {"sora_kind": "inferred_link"},
    }
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="fact",
                    content="Alice is deploying Apollo to Kubernetes on Friday.",
                    importance=0.7,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).rebuild(dry_run=True)

    assert report["errors"] == []
    assert set(backend.memories) == {
        "daily:2026-10-26:1",
        "daily:2026-10-26:2",
        "dream:link:old",
    }
    summary = report["rebuild"]
    assert summary["legacy_rows"] == 3
    assert summary["delete_planned"] == 3
    assert set(summary["delete_ids"]) == {
        "daily:2026-10-26:1",
        "daily:2026-10-26:2",
        "dream:link:old",
    }
    planned = report["consolidated_days"][0]["planned"]
    assert planned[0]["content"] == "Alice is deploying Apollo to Kubernetes on Friday."
    assert len(stub.calls) == 1
    assert [turn.id for turn in stub.calls[0][1]] == [1, 2]


def test_rebuild_consolidates_and_deletes_legacy_rows(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, now)

    class CaptureBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.saved_payloads: list[dict[str, Any]] = []

        def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.saved_payloads.append(dict(payload))
            return super().save_memory(payload)

    backend = CaptureBackend()
    backend.memories["daily:2026-10-25:1"] = _legacy_row(
        "daily:2026-10-25:1",
        "2026-10-25",
        1,
        "user",
        "Alice is deploying Apollo to the Kubernetes cluster on Friday.",
    )
    backend.memories["daily:2026-10-25:2"] = _legacy_row(
        "daily:2026-10-25:2",
        "2026-10-25",
        2,
        "assistant",
        "Understood, the Apollo deploy is scheduled for Friday.",
    )
    backend.memories["dream:merge:fallback"] = {
        "id": "dream:merge:fallback",
        "content": "The ORCHID launch is on 2026-12-03 and needs a merged note.",
        "metadata": {
            "sora_kind": "merged",
            "sources": ["daily:2026-10-26:1"],
        },
    }
    backend.memories["dream:link:old"] = {
        "id": "dream:link:old",
        "content": "legacy link",
        "metadata": {"sora_kind": "inferred_link"},
    }
    backend.memories["dream:conflict:keep"] = {
        "id": "dream:conflict:keep",
        "content": "Conflict kept for review.",
        "importance": 0.8,
        "metadata": {"sora_kind": "conflict", "durable": True},
    }

    class DayStub(StubConsolidator):
        def __call__(self, day, turns, known_entities=()):
            self.calls.append((day, list(turns), list(known_entities)))
            if day == date(2026, 10, 25):
                content = "Alice is deploying Apollo to Kubernetes on Friday."
            else:
                content = (
                    "The ORCHID launch is on 2026-12-03 and needs a merged note."
                )
            return ConsolidationResult(
                memories=[
                    MemoryCandidate(
                        kind="fact",
                        content=content,
                        importance=0.7,
                        source_ids=[turns[0].id],
                        observed_at=turns[0].ts,
                    )
                ]
            )

    stub = DayStub()
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).rebuild()

    assert report["errors"] == []
    summary = report["rebuild"]
    assert summary["legacy_rows"] == 4
    assert summary["legacy_days"] == ["2026-10-25", "2026-10-26"]
    assert summary["days_consolidated"] == 2
    assert summary["deleted"] == 4
    assert "dream:conflict:keep" in backend.memories
    for legacy_id in (
        "daily:2026-10-25:1",
        "daily:2026-10-25:2",
        "dream:merge:fallback",
        "dream:link:old",
    ):
        assert legacy_id not in backend.memories
    first_id = memory_id_for("Alice is deploying Apollo to Kubernetes on Friday.")
    second_id = memory_id_for(
        "The ORCHID launch is on 2026-12-03 and needs a merged note."
    )
    assert first_id in backend.memories
    assert second_id in backend.memories
    saved = next(
        payload
        for payload in backend.saved_payloads
        if payload["memory_id"] == first_id
    )
    assert saved["user_id"] == "sora"
    assert saved["metadata"]["source_day"] == "2026-10-25"
    assert [entry["source"] for entry in report["consolidated_days"]] == [
        "rebuild",
        "rebuild",
    ]
    assert [turn.id for turn in stub.calls[0][1]] == [1, 2]


def test_rebuild_keeps_legacy_rows_when_consolidation_fails(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    backend.memories["daily:2026-10-25:1"] = _legacy_row(
        "daily:2026-10-25:1",
        "2026-10-25",
        1,
        "user",
        "Alice is deploying Apollo to the Kubernetes cluster on Friday.",
    )
    backend.memories["dream:link:old"] = {
        "id": "dream:link:old",
        "content": "legacy link",
        "metadata": {"sora_kind": "inferred_link"},
    }
    stub = StubConsolidator(error=RuntimeError("model down"))
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).rebuild()

    assert report["errors"]
    assert "daily:2026-10-25:1" in backend.memories
    assert "dream:link:old" not in backend.memories
    summary = report["rebuild"]
    assert summary["days_consolidated"] == 0
    assert summary["deleted"] == 1


def test_cleanup_legacy_graph_removes_legacy_nodes_and_edges(
    tmp_path: Path,
) -> None:
    db = tmp_path / "cortex.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE graph_nodes (id TEXT PRIMARY KEY, node_type TEXT)"
    )
    conn.execute(
        "CREATE TABLE graph_edges (id TEXT PRIMARY KEY, from_node_id TEXT, "
        "to_node_id TEXT, edge_type TEXT, weight REAL)"
    )
    for node_id, node_type in [
        ("memory:m1", "memory"),
        ("memory:daily:2026-12-26:1", "memory"),
        ("entity:alpha", "entity"),
        ("entity:gamma", "event"),
        ("entity:hey", "entity"),
        ("entity:beta", "entity"),
        ("chunk:doc1", "chunk"),
    ]:
        conn.execute(
            "INSERT INTO graph_nodes (id, node_type) VALUES (?, ?)",
            (node_id, node_type),
        )
    for edge_id, left, right, kind in [
        ("e1", "memory:m1", "entity:alpha", "mentions"),
        ("e2", "memory:m1", "entity:gamma", "mentions"),
        ("e3", "memory:daily:2026-12-26:1", "entity:hey", "mentions"),
        ("e4", "entity:hey", "entity:beta", "co_occurs"),
        ("e5", "entity:alpha", "entity:gamma", "works_on"),
        ("e6", "entity:alpha", "entity:beta", "related_to"),
    ]:
        conn.execute(
            "INSERT INTO graph_edges (id, from_node_id, to_node_id, edge_type, "
            "weight) VALUES (?, ?, ?, ?, 1.0)",
            (edge_id, left, right, kind),
        )
    conn.commit()
    conn.close()

    result = cleanup_legacy_graph(db, ["m1"])

    conn = sqlite3.connect(str(db))
    nodes = {row[0] for row in conn.execute("SELECT id FROM graph_nodes")}
    edges = {
        row[0]
        for row in conn.execute("SELECT id FROM graph_edges")
    }
    conn.close()
    assert nodes == {
        "memory:m1",
        "entity:alpha",
        "entity:gamma",
        "chunk:doc1",
    }
    assert edges == {"e1", "e2", "e5"}
    assert result["nodes_removed"] == 3
    assert result["edges_removed"] == 3
    assert result["protected_entities"] == 2


def test_dream_auto_rebuilds_legacy_rows_first(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    backend.memories["daily:2026-10-25:1"] = _legacy_row(
        "daily:2026-10-25:1",
        "2026-10-25",
        1,
        "user",
        "Alice is deploying Apollo to the Kubernetes cluster on Friday.",
    )
    stub = StubConsolidator(
        ConsolidationResult(
            memories=[
                MemoryCandidate(
                    kind="decision",
                    content="Alice is deploying Apollo to Kubernetes on Friday.",
                    importance=0.8,
                    source_ids=[1],
                )
            ]
        )
    )
    report = DreamRunner(
        config, daily, backend, consolidator=stub, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert report["legacy_rebuilt"] is True
    assert "daily:2026-10-25:1" not in backend.memories
    assert memory_id_for("Alice is deploying Apollo to Kubernetes on Friday.") in (
        backend.memories
    )
    assert report["rebuild"]["deleted"] == 1
    assert report["rebuild"]["days_consolidated"] == 1
    assert len(stub.calls) == 1



def test_recall_retries_with_single_significant_term_when_sidecar_returns_nothing(
    tmp_path: Path,
) -> None:
    class Backend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.queries: list[str] = []

        def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
            self.queries.append(query)
            if query == "universities":
                return {
                    "memories": [
                        {
                            "memory": {
                                "id": "u1",
                                "content": "Marco shortlisted Canadian universities.",
                                "metadata": {
                                    "sora_memory_kind": "fact",
                                    "kind": "memory",
                                },
                            },
                            "score": 0.8,
                        }
                    ]
                }
            return {"memories": []}

    daily = DailyStore(tmp_path)
    backend = Backend()
    service = MemoryRecallService(
        daily, lambda: backend, retrieval_mode="auto"
    )
    items, _note = service.collect(
        "what universities did we discuss", scope="longterm"
    )

    assert backend.queries[0] == "what universities did we discuss"
    assert "universities" in backend.queries
    assert [item.identifier for item in items] == ["u1"]
    assert items[0].kind == "fact"



def test_optimize_active_merges_fts_tombstones_and_vacuums(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(content)")
    for index in range(200):
        conn.execute(
            "INSERT INTO messages_fts(content) VALUES (?)",
            (f"memory {index} about Apollo and Kubernetes release {index} " * 8,),
        )
    conn.execute("DELETE FROM messages_fts WHERE rowid > 10")
    conn.commit()
    conn.close()
    before = config.db_path.stat().st_size

    result = optimize_active(config, vacuum=True)

    assert result["ok"] is True
    assert result["vacuumed"] is True
    assert result["fts_optimized"] == ["messages_fts"]
    assert result["bytes_before"] == before
    assert result["bytes"] < before
    conn = sqlite3.connect(str(config.db_path))
    try:
        count = conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0]
        hits = conn.execute(
            "SELECT COUNT(*) FROM messages_fts "
            "WHERE messages_fts MATCH 'Apollo'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 10
    assert hits == 10


def test_optimize_active_handles_plain_database(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    config.ensure_directories()
    conn = sqlite3.connect(str(config.db_path))
    conn.execute("CREATE TABLE seed(x)")
    conn.commit()
    conn.close()

    result = optimize_active(config, vacuum=True)

    assert result["ok"] is True
    assert result["fts_optimized"] == []
    assert result["bytes"] >= result["bytes_before"]
