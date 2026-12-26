"""Minimal REST client for the CortexDB sidecar.

The sidecar is the only process that touches the active database. This client
speaks JSON over loopback so the memory subsystem needs no gRPC/protobuf
runtime dependency.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import threading
import time
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

# Read-only POST endpoints; safe to retry once after a transport failure.
_IDEMPOTENT_PATHS = {
    "/v1/recall",
    "/v1/memory/search",
    "/v1/tools/memory_list_all",
}


class CortexDBError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"CortexDB HTTP {status}: {message}")
        self.status = status
        self.message = message


class CortexDBUnavailable(CortexDBError):
    def __init__(self, message: str) -> None:
        super().__init__(0, message)


class MemoryBackend(Protocol):
    def health(self) -> bool: ...
    def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def get_memory(self, memory_id: str) -> dict[str, Any] | None: ...
    def list_memories(self, limit: int = 500) -> list[dict[str, Any]]: ...
    def update_memory(self, memory_id: str, **fields: Any) -> dict[str, Any]: ...
    def delete_memory(self, memory_id: str) -> None: ...
    def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]: ...
    def rules_apply(self, **payload: Any) -> dict[str, Any]: ...
    def sweep_expired(self) -> dict[str, Any]: ...


class CortexDBClient:
    def __init__(
        self,
        http_addr: str = "127.0.0.1:47822",
        token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        parsed = urlsplit(http_addr if "://" in http_addr else "http://" + http_addr)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 47822
        self.token = token or ""
        self.timeout = float(timeout)
        self._idle: list[http.client.HTTPConnection] = []
        self._idle_lock = threading.Lock()
        self._max_idle = 4
        self._clock = time.monotonic
        self._health: tuple[float, bool] | None = None
        self._health_success_ttl = 30.0
        self._health_failure_ttl = 5.0
        self._info: tuple[float, dict[str, Any]] | None = None
        self._info_ttl = 300.0

    def _new_connection(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _acquire(self) -> http.client.HTTPConnection:
        with self._idle_lock:
            if self._idle:
                return self._idle.pop()
        return self._new_connection()

    def _release(self, conn: http.client.HTTPConnection) -> None:
        with self._idle_lock:
            if len(self._idle) < self._max_idle:
                self._idle.append(conn)
                return
        self._discard(conn)

    @staticmethod
    def _discard(conn: http.client.HTTPConnection) -> None:
        with contextlib.suppress(Exception):  # closing a broken socket is best-effort
            conn.close()

    def close(self) -> None:
        """Drop pooled connections. Safe to call more than once."""
        with self._idle_lock:
            idle, self._idle = self._idle, []
        for conn in idle:
            self._discard(conn)

    def _perform(
        self,
        conn: http.client.HTTPConnection,
        method: str,
        path: str,
        body: bytes | None,
        headers: dict[str, str],
    ) -> tuple[int, bytes, bool]:
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, raw, bool(getattr(response, "will_close", True))

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        if params:
            query = urlencode({k: v for k, v in params.items() if v is not None})
            if query:
                path = path + ("&" if "?" in path else "?") + query
        body = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        target = path.split("?", 1)[0]
        retryable = method in {"GET", "DELETE"} or target in _IDEMPOTENT_PATHS
        attempts = 2 if retryable else 1
        status = 0
        raw = b""
        failure: Exception | None = None
        for _ in range(attempts):
            conn = self._acquire()
            try:
                status, raw, will_close = self._perform(
                    conn, method, path, body, headers
                )
            except (OSError, http.client.HTTPException) as exc:
                self._discard(conn)
                failure = exc
                continue
            if will_close:
                self._discard(conn)
            else:
                self._release(conn)
            failure = None
            break
        if failure is not None:
            self._health = (self._clock(), False)
            raise CortexDBUnavailable(str(failure)) from failure
        text = raw.decode("utf-8", errors="replace")
        if status < 200 or status >= 300:
            message = text
            try:
                decoded = json.loads(text)
                if isinstance(decoded, dict):
                    message = str(decoded.get("error") or decoded.get("message") or text)
            except ValueError:
                pass
            raise CortexDBError(status, message)
        if not text:
            return {}
        try:
            return json.loads(text)
        except ValueError as exc:
            raise CortexDBError(status, "invalid JSON response") from exc

    def health(self) -> bool:
        now = self._clock()
        cached = self._health
        if cached is not None:
            checked, ok = cached
            ttl = self._health_success_ttl if ok else self._health_failure_ttl
            if now - checked < ttl:
                return ok
        try:
            payload = self._request("GET", "/v1/health")
            ok = bool(payload.get("ok", True)) if isinstance(payload, dict) else True
        except CortexDBError:
            ok = False
        self._health = (self._clock(), ok)
        return ok

    def info(self, force: bool = False) -> dict[str, Any]:
        now = self._clock()
        cached = self._info
        if not force and cached is not None and now - cached[0] < self._info_ttl:
            return dict(cached[1])
        payload = self._request("GET", "/v1/info")
        result = payload if isinstance(payload, dict) else {}
        self._info = (self._clock(), result)
        return dict(result)

    def save_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._request("POST", "/v1/memory", payload)
        return response if isinstance(response, dict) else {}

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        try:
            response = self._request(
                "GET", "/v1/memory", params={"memory_id": memory_id}
            )
        except CortexDBError as exc:
            # A missing memory is a normal negative lookup, not a backend
            # failure.  CortexDB returns 404 with a context-dependent message.
            if exc.status == 404:
                return None
            raise
        if isinstance(response, dict):
            memory = response.get("memory")
            return memory if isinstance(memory, dict) else None
        return None

    def list_memories(self, limit: int = 500) -> list[dict[str, Any]]:
        memories: list[dict[str, Any]] = []
        cursor = ""
        limit = max(1, int(limit))
        page_limit = min(limit, 500)
        max_pages = min(10_000, (limit + page_limit - 1) // page_limit + 1)
        for _ in range(max_pages):
            payload: dict[str, Any] = {"limit": page_limit}
            if cursor:
                payload["cursor"] = cursor
            response = self._request(
                "POST", "/v1/tools/memory_list_all", payload
            )
            if not isinstance(response, dict):
                break
            page = response.get("memories")
            if isinstance(page, list):
                memories.extend(item for item in page if isinstance(item, dict))
            if not response.get("truncated"):
                break
            cursor = str(response.get("next_cursor") or "")
            if not cursor:
                break
            if len(memories) >= limit:
                break
        return memories[:limit]

    def update_memory(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        payload = dict(fields)
        payload["memory_id"] = memory_id
        response = self._request("POST", "/v1/tools/memory_update", payload)
        return response if isinstance(response, dict) else {}

    def delete_memory(self, memory_id: str) -> None:
        try:
            self._request(
                "DELETE", "/v1/memory", params={"memory_id": memory_id}
            )
        except CortexDBError as exc:
            if exc.status == 404:
                return
            raise

    def recall(self, query: str, top_k: int = 8, **options: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "top_k_memories": top_k,
            "retrieval_mode": options.pop("retrieval_mode", "lexical"),
            "disable_knowledge": options.pop("disable_knowledge", True),
            "disable_graph": options.pop("disable_graph", True),
        }
        payload.update(options)
        response = self._request("POST", "/v1/recall", payload)
        return response if isinstance(response, dict) else {}

    def search_memory(
        self, query: str, top_k: int = 8, **options: Any
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        payload.update(options)
        response = self._request("POST", "/v1/memory/search", payload)
        return response if isinstance(response, dict) else {}

    def rules_apply(self, **payload: Any) -> dict[str, Any]:
        response = self._request("POST", "/v1/tools/rules_apply", payload)
        return response if isinstance(response, dict) else {}

    def sweep_expired(self) -> dict[str, Any]:
        response = self._request("POST", "/v1/tools/sweep_expired", {})
        return response if isinstance(response, dict) else {}

    def call_tool(self, name: str, payload: dict[str, Any]) -> Any:
        return self._request("POST", "/v1/tools/" + name, payload)
