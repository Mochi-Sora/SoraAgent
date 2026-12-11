"""Subagent delegation tool.

The tool is deliberately runtime-agnostic.  A caller supplies a runner that
executes one isolated goal and returns a summary; the pack does not create a
provider or share the parent conversation.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Protocol

from ..tools import Tool, ToolRegistry

# One process-wide cap across every delegate_task call, on top of the per-call
# worker bound, so nested or concurrent callers cannot flood the provider.
_PARALLEL_SLOTS = threading.BoundedSemaphore(4)


class DelegateRunner(Protocol):
    def __call__(self, goal: str) -> str: ...


class UnavailableDelegateRunner:
    def __call__(self, goal: str) -> str:
        return (
            "error: delegation is not configured on this surface; no subagent "
            "runner was supplied"
        )


class DelegationRuntime:
    """Mutable runner slot so an Agent can wire delegation after registry build."""

    def __init__(self, runner: DelegateRunner | None = None) -> None:
        self.runner: DelegateRunner = runner or UnavailableDelegateRunner()

    def run(self, goal: str) -> str:
        return str(self.runner(goal))


def register_delegation_tools(
    registry: ToolRegistry,
    config: Any,
    *,
    delegate_runner: DelegateRunner | None = None,
    parallel: bool = False,
    max_parallel: int = 4,
) -> list[Tool]:
    runtime = DelegationRuntime(delegate_runner)
    added: list[Tool] = []
    workers_cap = max(1, min(int(max_parallel), 4))

    def _run_goal(item: str) -> str:
        try:
            return runtime.run(item)
        except Exception as exc:  # noqa: BLE001 - a child failure is data
            return f"error: subagent failed: {exc}"

    def _run_goal_limited(item: str) -> str:
        with _PARALLEL_SLOTS:
            return _run_goal(item)

    def delegate_task(
        goal: Annotated[str, "A self-contained goal for one subagent"] = "",
        tasks: Annotated[
            list[str] | None, "Independent goals to run in parallel (max 4)"
        ] = None,
    ) -> str:
        goals = [str(item).strip() for item in (tasks or []) if str(item).strip()]
        if goal.strip():
            goals.insert(0, goal.strip())
        if not goals:
            return "error: provide goal or tasks"
        goals = goals[:4]
        if parallel and len(goals) > 1:
            with ThreadPoolExecutor(
                max_workers=min(workers_cap, len(goals)),
                thread_name_prefix="sora-delegate",
            ) as pool:
                results = list(pool.map(_run_goal_limited, goals))
        else:
            results = [_run_goal(item) for item in goals]
        lines = [
            f"Subagent {index}: {item}\n{result}"
            for index, (item, result) in enumerate(
                zip(goals, results, strict=True), 1
            )
        ]
        return "\n\n".join(lines)

    definition = Tool(
        delegate_task,
        "delegate_task",
        "Spawn isolated subagents for independent goals and return their summaries.",
        aliases=("delegate", "subagent", "parallel task", "spawn agent"),
    )
    definition.delegation_runtime = runtime  # type: ignore[attr-defined]
    if not registry.has(definition.name):
        registry.add(definition)
        added.append(definition)
    return added
