"""LLM-as-judge.

Unlike the original (which wrote a prose review to a file that was never read
again), this returns a *structured* verdict. The verdict drives two things:
the Reflexion retry decision, and the memory write path (lesson extraction lives
in :mod:`codebot.memory`, but the judge supplies the raw signal).
"""

from __future__ import annotations

from ..llm import _extract_json
from ..metrics import RunRecord
from ..session import RunContext

_SYSTEM = (
    "You are a ruthless evaluator grading an autonomous browser agent from its compressed action "
    "trajectory and metrics. Penalize repeated mistakes, inefficiency, and especially HALLUCINATION — "
    "fabricating visual evidence, inventing tool results, or marking a task complete without solid, "
    "non-hallucinated verification proof (that alone should score < 5). "
    "Do NOT penalize bookkeeping/meta tools — update_memory, take_note, review_notes, "
    "manage_task_list, load_skill, browser_request_visual, browser_list_tabs — they are free "
    "housekeeping, never counted as inefficiency; the reported tool count already excludes them. "
    "Respond with ONLY a JSON object: "
    '{"score": <int 1-10>, "passed": <bool>, "hallucination_suspected": <bool>, '
    '"intent_label": "<short-kebab-case job name, e.g. leetcode-daily>", "review": "<=60 words", '
    '"what_worked": ["..."], "what_failed": ["..."], "do_differently": ["..."]}. '
    "`passed` must be false if the verification proof is weak or absent. Set "
    "`hallucination_suspected` true if the agent invented tool results or visual evidence."
)


async def _judge_once(ctx: RunContext, user: str, extra: str = "") -> tuple[dict, str]:
    """One judge call. Returns (parsed_verdict, raw_reply) — raw is kept so we can SEE it."""
    raw = ""
    try:
        raw = await ctx.llm.complete(
            [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user + extra}],
            temperature=0.0, max_tokens=700)
    except Exception as e:  # noqa: BLE001
        ctx.log.print(f"[bold red]Judge call failed: {e}[/bold red]")
        return {}, ""
    return _extract_json(raw), raw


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
    verdict, raw = await _judge_once(ctx, user)
    if "score" not in verdict:  # local model didn't emit parseable JSON — one stricter retry
        ctx.log.print("[yellow]Judge output was not valid JSON; retrying once (strict).[/yellow]")
        verdict, raw = await _judge_once(
            ctx, user, extra="\n\nReturn ONLY the single JSON object described above — no prose, "
            "no markdown fences, no <think> blocks.")
    available = "score" in verdict

    # Show the judge's actual output (its "thinking") so failures are visible, not silent.
    if raw:
        ctx.log.print(f"[dim magenta][Judge raw output]:\n{raw.strip()[:1800]}[/dim magenta]")
    if not available:
        ctx.log.print("[bold yellow]Judge unavailable (unparseable output) — the independent "
                      "verifier will decide eligibility for a confirmed run.[/bold yellow]")

    # Normalize / defensive defaults.
    verdict.setdefault("score", 5 if record.success else 2)
    verdict.setdefault("passed", bool(record.success))
    verdict.setdefault("review", "(judge unavailable)")
    verdict["available"] = available
    verdict["hallucination"] = bool(verdict.get("hallucination_suspected", False))
    for k in ("what_worked", "what_failed", "do_differently"):
        v = verdict.get(k)
        verdict[k] = v if isinstance(v, list) else ([v] if v else [])

    # Persist the raw reply + parsed verdict for auditing ("see everything").
    try:
        import json
        (ctx.config.logs_dir / f"review_{record.session_id}.json").write_text(
            json.dumps({"parsed": verdict, "raw": raw}, indent=2))
    except Exception:
        pass
    return verdict
