"""LLM-as-judge.

Unlike the original (which wrote a prose review to a file that was never read
again), this returns a *structured* verdict. The verdict drives two things:
the Reflexion retry decision, and the memory write path (lesson extraction lives
in :mod:`codebot.memory`, but the judge supplies the raw signal).
"""

from __future__ import annotations

from ..metrics import RunRecord
from ..session import RunContext

_SYSTEM = (
    "You are a ruthless evaluator grading an autonomous browser agent from its compressed action "
    "trajectory and metrics. Penalize repeated mistakes, inefficiency, and especially HALLUCINATION — "
    "fabricating visual evidence, inventing tool results, or marking a task complete without solid, "
    "non-hallucinated verification proof (that alone should score < 5). "
    "Respond with ONLY a JSON object: "
    '{"score": <int 1-10>, "passed": <bool>, "hallucination_suspected": <bool>, '
    '"intent_label": "<short-kebab-case job name, e.g. leetcode-daily>", "review": "<=60 words", '
    '"what_worked": ["..."], "what_failed": ["..."], "do_differently": ["..."]}. '
    "`passed` must be false if the verification proof is weak or absent. Set "
    "`hallucination_suspected` true if the agent invented tool results or visual evidence."
)


async def evaluate_run(ctx: RunContext, record: RunRecord) -> dict:
    trajectory = "\n".join(record.trajectory[-120:])
    user = (
        f"Task: {record.task}\n"
        f"Category: {record.task_category}\n"
        f"Agent-reported success: {record.success}\n"
        f"Verification proof: {record.verification_proof or '(none)'}\n"
        f"Metrics: {record.tool_calls} tools, {record.errors_encountered} errors, "
        f"{record.human_interventions} interventions, {record.turns} turns.\n\n"
        f"Trajectory:\n{trajectory}"
    )
    try:
        verdict = await ctx.llm.complete_json([
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user},
        ])
    except Exception as e:  # noqa: BLE001
        ctx.log.print(f"[bold red]Judge failed: {e}[/bold red]")
        verdict = {}

    # Normalize / defensive defaults.
    verdict.setdefault("score", 5 if record.success else 2)
    verdict.setdefault("passed", bool(record.success))
    verdict.setdefault("review", "(judge unavailable)")
    verdict["hallucination"] = bool(verdict.get("hallucination_suspected", False))
    for k in ("what_worked", "what_failed", "do_differently"):
        v = verdict.get(k)
        verdict[k] = v if isinstance(v, list) else ([v] if v else [])

    # Persist the raw review alongside the metrics for auditing.
    try:
        (ctx.config.logs_dir / f"review_{record.session_id}.json").write_text(
            __import__("json").dumps(verdict, indent=2))
    except Exception:
        pass
    return verdict
