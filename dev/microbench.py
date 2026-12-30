#!/usr/bin/env python3
"""Small reproducible microbench for SoraAgent performance work.

Measures:
- CLI import time (fresh interpreter importing the Typer entrypoint)
- mock agent turn latency through the Runner
- unified session load/append cost with a full 500-message history
- OpenAI Responses payload construction cost (per-step hot path)

Run: .venv/bin/python dev/microbench.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The microbench runs against the repo checkout (`.venv/bin/python
# dev/microbench.py`), so these imports are resolved at runtime. Some editors
# analyze `dev/` outside the project's configured extra paths.


def time_call(fn, iterations: int) -> float:
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    return (time.perf_counter() - started) / iterations * 1000.0


def bench_cli_import() -> float:
    code = "import sora_agent.cli.main"
    best = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        best = min(best, (time.perf_counter() - started) * 1000.0)
    return best


def bench_mock_turn() -> float:
    from sora_agent.providers import (  # pyright: ignore[reportMissingImports]
        Message,
        MockProvider,
    )
    from sora_agent.runner import (  # pyright: ignore[reportMissingImports]
        Runner,
        RunSpec,
    )
    from sora_agent.tools import (  # pyright: ignore[reportMissingImports]
        Tool,
        ToolExecutor,
        ToolRegistry,
    )

    registry = ToolRegistry()
    registry.add(Tool(lambda: "ok", "ping", "Ping."))
    provider = MockProvider()
    executor = ToolExecutor(registry)
    runner = Runner(provider, executor)
    messages = [Message("system", "S"), Message("user", "hello there")]

    def one() -> None:
        runner.run(RunSpec(messages=list(messages), tools=[], max_steps=1))

    return time_call(one, 20)


def bench_sessions() -> tuple[float, float]:
    from sora_agent.channels.sessions import (  # pyright: ignore[reportMissingImports]
        UnifiedSessionStore,
    )
    from sora_agent.providers import Message  # pyright: ignore[reportMissingImports]

    with tempfile.TemporaryDirectory() as tmp:
        store = UnifiedSessionStore(Path(tmp), max_messages=500)
        history = [
            Message(
                "user" if index % 2 == 0 else "assistant",
                f"message {index}: " + "x" * 200,
            )
            for index in range(500)
        ]
        store.save(history)
        load_ms = time_call(lambda: store.load(), 30)
        append_ms = time_call(
            lambda: store.append([Message("user", "next question")]), 20
        )
    return load_ms, append_ms


def bench_responses_payload() -> float:
    from sora_agent.providers import Message  # pyright: ignore[reportMissingImports]
    from sora_agent.providers_responses import (  # pyright: ignore[reportMissingImports]
        responses_payload,
    )

    messages = [Message("system", "S" * 4000)]
    for index in range(40):
        role = "user" if index % 2 == 0 else "assistant"
        messages.append(Message(role, f"turn {index} " + "y" * 200))
    messages.append(Message("system", "## CURRENT TIME\nnow"))

    return time_call(
        lambda: responses_payload(
            "gpt-6.3-astra",
            messages,
            [],
            stream=True,
            prompt_cache_key="bench",
        ),
        200,
    )


def main() -> int:
    results: dict[str, float] = {}
    results["cli_import_ms"] = bench_cli_import()
    results["mock_turn_ms"] = bench_mock_turn()
    load_ms, append_ms = bench_sessions()
    results["session_load_ms"] = load_ms
    results["session_append_ms"] = append_ms
    results["responses_payload_ms"] = bench_responses_payload()
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
