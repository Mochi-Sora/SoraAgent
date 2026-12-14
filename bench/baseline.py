"""Baseline micro-benchmarks for the v0.5.0 optimizations.

Run from the repository root with the development environment:

    .venv/bin/python bench/baseline.py

The numbers are intentionally rough; they only need to show the direction of
change before and after a cache/refactor.
"""

from __future__ import annotations

import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

# The benchmark runs against the installed package (`.venv/bin/python
# bench/baseline.py`), so these imports are resolved at runtime. Some editors
# analyze `bench/` outside the project's configured extra paths.
from sora_agent.memory.daily import (  # pyright: ignore[reportMissingImports]
    DailyStore,
)
from sora_agent.toolpack.delegation import (  # pyright: ignore[reportMissingImports]
    register_delegation_tools,
)
from sora_agent.tools import (  # pyright: ignore[reportMissingImports]
    Tool,
    ToolRegistry,
)


def _timed(label: str, func, repeats: int = 1) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        func()
    elapsed = time.perf_counter() - start
    total = elapsed / repeats
    print(f"{label:<38} {total * 1000:9.3f} ms/op  ({elapsed:.3f}s / {repeats})")
    return total


def bench_schema() -> None:
    def sample(
        required: str,
        limit: int = 5,
        ratio: float = 1.5,
        enabled: bool = False,
        note: str = "",
    ) -> str:
        return required

    tool = Tool(sample, "sample", "A sample tool with several parameters.")

    print("\n== Tool.schema (memoized in 0.5.0)")
    _timed("schema access", lambda: tool.schema, repeats=2000)


def bench_daily_search() -> None:
    with tempfile.TemporaryDirectory(prefix="sora-bench-daily-") as tmp:
        store = DailyStore(Path(tmp) / "daily")
        now = datetime.now(UTC)
        for day_offset in range(7):
            for index in range(30):
                store.append(
                    "user" if index % 2 else "assistant",
                    f"alpha widget {index} for day {day_offset} with notes",
                    ts=now - timedelta(days=day_offset, seconds=index),
                )
        print("\n== DailyStore.search (7 days, cold connections each call)")
        _timed("search", lambda: store.search("alpha widget", k=8, days=7), repeats=50)


def bench_delegate_task() -> None:
    def make_tool(parallel: bool):
        registry = ToolRegistry()

        def slow_runner(goal: str) -> str:
            time.sleep(0.05)
            return f"done: {goal}"

        register_delegation_tools(
            registry,
            None,
            delegate_runner=slow_runner,
            parallel=parallel,
        )
        return registry.get("delegate_task")

    tasks = ["one", "two", "three", "four"]
    sequential = make_tool(False)
    parallel = make_tool(True)

    print("\n== delegate_task (4 goals, 50 ms each)")
    _timed("sequential", lambda: sequential.call(tasks=tasks), repeats=3)
    _timed("parallel", lambda: parallel.call(tasks=tasks), repeats=3)


def main() -> None:
    print("SoraAgent v0.5.0 baseline benchmarks")
    bench_schema()
    bench_daily_search()
    bench_delegate_task()


if __name__ == "__main__":
    main()
