"""Run-scoped context and per-agent state.

Replaces the old module-level globals (``interrupted``, ``global_shared_state``)
with explicit objects threaded through the call graph.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .browser.manager import BrowserManager
    from .config import Settings
    from .logging_setup import SessionLogger
    from .memory.system import MemorySystem
    from .metrics import MetricsLogger


class BudgetExceeded(Exception):
    """Raised when a run exceeds its token or wall-clock budget."""


@dataclass
class RunContext:
    """One per process invocation. Shared read-mostly services + interrupt flag."""

    config: "Settings"
    log: "SessionLogger"
    browser: "BrowserManager"
    memory: "MemorySystem"
    session_id: str
    llm: Any = None
    struct_log: Any = None
    interrupt: asyncio.Event = field(default_factory=asyncio.Event)
    # Set once the user chooses to end the run at a pause prompt; makes a stop unwind
    # cleanly through nested subagents without prompting again at each level.
    stop: bool = False
    _start: float = field(default_factory=time.monotonic)
    output_tokens: int = 0

    def note_tokens(self, n: int) -> None:
        self.output_tokens += n

    def check_budget(self) -> None:
        cfg = self.config
        if cfg.token_budget is not None and self.output_tokens >= cfg.token_budget:
            raise BudgetExceeded(f"token budget {cfg.token_budget} reached")
        if cfg.wall_clock_budget_s is not None:
            elapsed = time.monotonic() - self._start
            if elapsed >= cfg.wall_clock_budget_s:
                raise BudgetExceeded(f"wall-clock budget {cfg.wall_clock_budget_s}s reached")

    @property
    def interrupted(self) -> bool:
        return self.interrupt.is_set()


@dataclass
class AgentState:
    """Per-agent mutable state (one per orchestrator/subagent instance)."""

    task_complete: bool = False
    summary: str = ""
    verification_proof: str = ""
    scratchpad: str = ""                       # free-form working memory (overwritable, injected)
    notes: list[str] = field(default_factory=list)  # append-only notebook (NOT injected)
    task_list: list[dict] = field(default_factory=list)
    request_visual_next_turn: bool = False
    abort_chain: bool = False
    loaded_skill: tuple[str, int] | None = None  # (slug, version) of a skill loaded this run
    metrics: "MetricsLogger | None" = None
