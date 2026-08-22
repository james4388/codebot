"""Per-run metrics + a compressed trajectory for the LLM judge.

Fixes vs. the old version:
* ``total_output_tokens`` now *accumulates* across turns (was overwritten each turn).
* input tokens are tracked separately.
* error counting is driven by the structured :class:`ToolResult.ok`, not substring
  matching on free text.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RunRecord:
    """The durable summary of a finished run — the unit the memory layer learns from."""

    session_id: str
    task: str
    task_category: str = ""
    success: bool = False
    summary: str = ""
    verification_proof: str = ""
    turns: int = 0
    total_output_tokens: int = 0
    total_input_tokens: int = 0
    tool_calls: int = 0
    errors_encountered: int = 0
    human_interventions: int = 0
    duration_seconds: float = 0.0
    domains_visited: list[str] = field(default_factory=list)
    trajectory: list[str] = field(default_factory=list)
    skill_slug: str = ""       # the skill the agent loaded this run (provenance for A/B)
    skill_version: int = 0


class MetricsLogger:
    def __init__(self, session_id: str, logs_dir: Path):
        self.session_id = session_id
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = logs_dir / f"run_{session_id}.jsonl"
        self.metrics_summary_path = logs_dir / f"metrics_{session_id}.json"

        self.total_output_tokens = 0
        self.total_input_tokens = 0
        self.tool_calls = 0
        self.errors_encountered = 0
        self.human_interventions = 0
        self.turns = 0
        self.domains_visited: list[str] = []
        self.start_time = time.time()
        self.trajectory_summary: list[str] = []

    def log_event(self, event_type: str, data: dict) -> None:
        event = {"timestamp": time.time(), "type": event_type, **data}
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")

        if event_type == "tool_call":
            self.trajectory_summary.append(f"Action: {data.get('name')}({data.get('args', '')})"[:160])
        elif event_type == "tool_result":
            status = "ERROR" if data.get("is_error") else "OK"
            self.trajectory_summary.append(f"  -> {status}: {str(data.get('preview', ''))[:120]}")
        elif event_type == "text":
            preview = str(data.get("text", ""))[:120].replace("\n", " ")
            self.trajectory_summary.append(f"Thought: {preview}")

    def note_tokens(self, output: int = 0, input_: int = 0) -> None:
        self.total_output_tokens += output or 0
        self.total_input_tokens += input_ or 0

    def note_domain(self, domain: str) -> None:
        if domain and domain not in self.domains_visited:
            self.domains_visited.append(domain)

    def get_trajectory_summary(self, max_lines: int = 120) -> str:
        lines = self.trajectory_summary[-max_lines:]
        return "\n".join(lines)

    def build_record(self, task: str, success: bool, summary: str,
                     verification_proof: str = "", task_category: str = "") -> RunRecord:
        return RunRecord(
            session_id=self.session_id,
            task=task,
            task_category=task_category,
            success=success,
            summary=summary,
            verification_proof=verification_proof,
            turns=self.turns,
            total_output_tokens=self.total_output_tokens,
            total_input_tokens=self.total_input_tokens,
            tool_calls=self.tool_calls,
            errors_encountered=self.errors_encountered,
            human_interventions=self.human_interventions,
            duration_seconds=round(time.time() - self.start_time, 2),
            domains_visited=list(self.domains_visited),
            trajectory=list(self.trajectory_summary),
        )

    def finish(self, record: RunRecord) -> RunRecord:
        with self.metrics_summary_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(record), f, indent=2, default=str)
        return record
