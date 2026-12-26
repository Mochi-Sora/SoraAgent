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
from sora_agent.memory.daily import DailyStore
from sora_agent.memory.dream import DreamRunner
from sora_agent.memory.entities import extract_entities, graph_hints
from sora_agent.memory.hook import MemoryHook
from sora_agent.memory.louvain import louvain_communities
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
        assert name == "extract_conversation"
        return {
            "entities": ["Alice", "Apollo"],
            "relations": [{"from": "Alice", "to": "Apollo", "type": "co_occurs"}],
        }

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


def test_dream_attaches_graph_entities_to_active_memories(tmp_path: Path) -> None:
    moment = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config = config_for(tmp_path)
    config.ensure_directories()
    daily = DailyStore(config.daily_dir, clock=lambda: moment)
    daily.append("user", "Alice deployed Apollo.")
    backend = _GraphBackend()

    report = DreamRunner(config, daily, backend, clock=lambda: moment).run(
        include_today=True
    )

    assert report["errors"] == []
    saved = [
        payload
        for payload in backend.saved_payloads
        if str(payload.get("memory_id", "")).startswith("daily:")
    ]
    assert len(saved) == 1
    assert saved[0]["entities"] == [
        {"name": "Alice", "type": "entity"},
        {"name": "Apollo", "type": "entity"},
    ]
    assert saved[0]["relations"] == [
        {"from": "Alice", "to": "Apollo", "type": "co_occurs"}
    ]


def test_recall_passes_graph_hints_to_cortexdb(tmp_path: Path) -> None:
    daily = DailyStore(tmp_path)
    backend = _GraphBackend()
    service = MemoryRecallService(daily, lambda: backend, retrieval_mode="auto")

    service.recall("What did Alice deploy?")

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


def test_dream_transfers_marks_and_deletes_daily(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append("user", "Please deploy the release on Friday.")
    daily.append("assistant", "Understood, Friday it is.")
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    runner = DreamRunner(config, daily, backend, clock=lambda: now)
    report = runner.run()
    assert report["errors"] == []
    assert len(backend.memories) == 2
    assert daily.count(day.date()) == 0
    for record in backend.memories.values():
        assert record["metadata"]["dream_round"] == 1
        assert record["metadata"]["dream_due"] == "2026-10-28T00:00:00+00:00"
    assert (config.backup_dir / "latest.json").exists()
    phases = {
        action.get("phase")
        for action in report["actions"]
        if action.get("op") == "backup"
    }
    assert {"pre_consolidation", "post_consolidation"} <= phases
    assert report["report_path"]
    second = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC),
    )
    second_report = second.run()
    assert second_report["errors"] == []
    for record in backend.memories.values():
        assert record["metadata"]["dream_round"] == 2
        assert record["metadata"]["dream_due"] is None


def test_dream_keeps_daily_when_transfer_fails(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append("user", "Remember this.")
    backend.fail_save = True
    runner = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    )
    report = runner.run()
    assert daily.path_for(day.date()).exists()
    assert report["errors"]
    assert report["transferred_days"][0]["messages"] == 0
    assert report["transferred_days"][0]["failed"] == 1
    assert daily.count(day.date()) == 1


def test_dream_keeps_messages_appended_during_transfer(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append("user", "First message.")
    daily.append("assistant", "Second message.")

    class AppendingBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.appended = False

        def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().save_memory(payload)
            if not self.appended:
                self.appended = True
                daily.append("user", "Arrived during transfer.", ts=day)
            return result

    backend = AppendingBackend()
    runner = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    )

    report = runner.run()

    assert report["errors"] == []
    remaining = daily.read_day(day.date())
    assert len(remaining) == 1
    assert remaining[0]["content"] == "Arrived during transfer."
    assert report["transferred_days"][0]["messages"] == 2


def test_dream_retry_is_idempotent_after_a_partial_run(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append("user", "Remember this.")
    messages = daily.read_day(day.date())
    memory_id = "daily:{}:{}".format(day.date().isoformat(), messages[0]["id"])
    # Simulate a crash after the transfer but before the row deletion.
    backend.save_memory(
        {
            "memory_id": memory_id,
            "content": "Remember this.",
            "metadata": {},
        }
    )
    runner = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    )

    report = runner.run()

    assert report["errors"] == []
    assert len(backend.memories) == 1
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


def test_dream_creates_merge_and_conflict_records(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    for memory_id, content in (
        ("a", "The release date is 2026-11-01 and the owner is Alice."),
        ("b", "The release date is 2026-11-01 and the owner is Alice."),
        ("c", "The release date is 2026-12-01 and the owner is Alice."),
    ):
        backend.save_memory(
            {
                "memory_id": memory_id,
                "content": content,
                "importance": 0.5,
                "metadata": {"sora_kind": "verbatim", "dream_round": 0},
            }
        )
    report = DreamRunner(config, daily, backend, clock=lambda: now).run()
    operations = {action["op"] for action in report["actions"]}
    assert "merge" in operations
    assert "conflict" in operations
    assert report["wake_requested"] is True
    assert report["conflicts"]
    durable = {
        record["metadata"].get("sora_kind")
        for record in backend.memories.values()
        if record["metadata"].get("durable")
    }
    assert {"merged", "conflict"} <= durable
    assert not any(
        record["metadata"].get("sora_kind") == "inferred_link"
        for record in backend.memories.values()
    )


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
    assert "dream:link:stale" in report["artifacts_removed"]
    assert report["errors"] == []


def test_dream_dry_run_plans_cleanup_without_deleting(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, now)
    backend.save_memory(
        {
            "memory_id": "dream:merge:stale",
            "content": "stale merge",
            "importance": 0.4,
            "metadata": {"sora_kind": "merged", "dream_round": 2},
        }
    )

    report = DreamRunner(config, daily, backend, clock=lambda: now).run(dry_run=True)

    assert "dream:merge:stale" in backend.memories
    assert report["artifacts_cleanup"]["removed"] == 0
    assert report["artifacts_cleanup"]["planned"] >= 1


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


def test_dream_uses_cortexdb_ttl_seconds_and_never_sends_expires_at(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, now)
    backend = _StrictCortexBackend()
    for memory_id, content in (
        ("a", "The release date is 2026-11-01 and the owner is Alice."),
        ("b", "The release date is 2026-11-01 and the owner is Alice."),
        ("c", "The release date is 2026-12-01 and the owner is Alice."),
    ):
        backend.save_memory(
            {
                "memory_id": memory_id,
                "content": content,
                "importance": 0.5,
                "metadata": {"sora_kind": "verbatim", "dream_round": 0},
            }
        )
    daily.append(
        "user",
        "Remember the ORCHID launch on 2026-12-03.",
        ts=datetime(2026, 10, 26, 23, tzinfo=UTC),
    )
    report = DreamRunner(
        config, daily, backend, clock=lambda: now
    ).run()

    assert report["errors"] == []
    assert report["transferred_days"][0]["messages"] == 1
    transferred = next(
        payload
        for payload in backend.saved
        if str(payload["memory_id"]).startswith("daily:")
    )
    assert "expires_at" not in transferred
    assert transferred["ttl_seconds"] > 0
    assert transferred["metadata"]["sora_expires_at"]
    merged = next(
        payload
        for payload in backend.saved
        if payload["metadata"].get("sora_kind") == "merged"
    )
    assert "expires_at" not in merged
    assert merged["ttl_seconds"] == config.ttl_days * 86400
    conflict = next(
        payload
        for payload in backend.saved
        if payload["metadata"].get("sora_kind") == "conflict"
    )
    assert "expires_at" not in conflict
    assert conflict["ttl_seconds"] == config.ttl_days * 86400


def test_dream_transfers_specialist_daily_with_provenance(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    specialist_dir = tmp_path / "delegations" / "research" / "workspace" / "daily"
    specialist = DailyStore(specialist_dir, session_id="specialist:research")
    specialist.append("assistant", "Specialist note for tomorrow.", ts=day)
    source = SpecialistSource(
        "research", specialist, specialist_dir, "Research Analyst"
    )
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    report = DreamRunner(
        config, daily, backend, clock=lambda: now, specialists=[source]
    ).run()

    assert report["errors"] == []
    assert report["transferred_days"][0]["source"] == "specialist:research"
    memory_id = f"specialist:research:daily:{day.date().isoformat()}:1"
    record = backend.memories[memory_id]
    assert record["metadata"]["source"] == "specialist"
    assert record["metadata"]["specialist_id"] == "research"
    assert record["metadata"]["specialist_name"] == "Research Analyst"
    assert record["metadata"]["dream_round"] == 1
    assert specialist.count(day.date()) == 0
    backup_dir = config.specialist_backup_dir / "research"
    assert backup_dir.exists()
    assert (backup_dir / "latest.json").exists()


def test_dream_forgets_a_row_after_the_final_retry(tmp_path: Path) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, backend = _dream_setup(tmp_path, day)
    daily.append("user", "Remember this.")
    backend.fail_save = True
    runner = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    )
    first = runner.run()
    assert first["transferred_days"][0]["failed"] == 1
    assert daily.count(day.date()) == 1
    second = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC),
    ).run()
    assert second["forgotten"]
    assert daily.count(day.date()) == 0


def test_dream_never_forgets_a_row_after_a_validation_error(
    tmp_path: Path,
) -> None:
    day = datetime(2026, 10, 26, 23, tzinfo=UTC)
    config, daily, _ = _dream_setup(tmp_path, day)
    daily.append("user", "Remember this.")

    class RejectingBackend(FakeBackend):
        def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise CortexDBError(400, 'json: unknown field "expires_at"')

    backend = RejectingBackend()
    first = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC),
    ).run()
    second = DreamRunner(
        config,
        daily,
        backend,
        clock=lambda: datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC),
    ).run()

    assert first["failed_transfers"][0]["attempts"] == 1
    assert second["forgotten"] == []
    assert second["failed_transfers"][0]["attempts"] == 2
    assert second["errors"]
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


def test_dream_transfer_uses_the_daily_user_id(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    daily = DailyStore(config.daily_dir)
    daily.append(
        "user",
        "Alice likes tea.",
        session_id="telegram:alice",
        user_id="telegram:alice",
    )
    backend = FakeBackend()
    runner = DreamRunner(config, daily, backend)
    payload, error = runner._payload_for(
        daily,
        "main",
        "",
        datetime.now(UTC).date(),
        daily.read_day(datetime.now(UTC).date())[0],
        "2026-11-18T00:00:00+00:00",
        False,
    )
    assert error == ""
    assert payload is not None
    assert payload["user_id"] == "telegram:alice"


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
                "sora_kind": "verbatim",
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
                "metadata": {"sora_kind": "verbatim", "dream_round": 2},
            }
        )

    DreamRunner(config, daily, backend, clock=lambda: now).run()
    assert backend.memories["c"]["importance"] == 0.5

    later = datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC)
    DreamRunner(config, daily, backend, clock=lambda: later).run()
    assert backend.memories["c"]["importance"] == 0.49


def test_dream_mark_rotates_when_updates_are_capped(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    base_config, daily, _ = _dream_setup(tmp_path, now)
    config = MemoryConfig(
        root=base_config.root,
        auto_download=False,
        dream_auto=False,
        dream_max_updates=2,
        dream_rounds=3,
    )
    backend = FakeBackend()
    for memory_id in ("a", "b", "c"):
        backend.save_memory(
            {
                "memory_id": memory_id,
                "content": f"Memory {memory_id}",
                "importance": 0.5,
                "metadata": {
                    "sora_kind": "verbatim",
                    "dream_round": 1,
                    "dream_due": "2026-10-26T00:00:00+00:00",
                },
            }
        )

    DreamRunner(config, daily, backend, clock=lambda: now).run()
    assert backend.memories["a"]["metadata"]["dream_round"] == 2
    assert backend.memories["b"]["metadata"]["dream_round"] == 2
    assert backend.memories["c"]["metadata"]["dream_round"] == 1

    later = datetime(2026, 10, 28, 0, 0, 1, tzinfo=UTC)
    DreamRunner(config, daily, backend, clock=lambda: later).run()
    assert backend.memories["c"]["metadata"]["dream_round"] == 2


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


def test_dream_merges_near_duplicate_memories(tmp_path: Path) -> None:
    now = datetime(2026, 10, 27, 0, 0, 1, tzinfo=UTC)
    config = config_for(tmp_path, dream_merge_jaccard=0.85)
    config.ensure_directories()
    daily = DailyStore(config.daily_dir, clock=lambda: now)
    backend = FakeBackend()
    first = (
        "The Apollo release deploys to Kubernetes in the production cluster "
        "every Friday at noon UTC."
    )
    second = (
        "The Apollo release deploys to Kubernetes in the production cluster "
        "each Friday at noon UTC."
    )
    for memory_id, content in (("a", first), ("b", second)):
        backend.save_memory(
            {
                "memory_id": memory_id,
                "content": content,
                "importance": 0.5,
                "metadata": {"sora_kind": "verbatim", "dream_round": 0},
            }
        )

    report = DreamRunner(config, daily, backend, clock=lambda: now).run()

    merges = [action for action in report["actions"] if action["op"] == "merge"]
    assert len(merges) == 1
    assert merges[0]["sources"] == ["a", "b"]
