"""The execution loop.

* ``_execute`` runs a single agent attempt: the streaming turn loop, with hard
  turn/token/wall-clock caps (the root loop was previously unbounded), throttled
  gibberish detection, screenshot-as-bytes vision feedback, and interrupt handling.
* ``run_root_task`` wraps the root attempt in the **Reflexion** loop: run → judge →
  self-reflect → retry-with-reflection, and drives the memory **write path** after
  every attempt.
"""

from __future__ import annotations

import asyncio
import itertools

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types

from ..evaluation.evaluator import evaluate_run
from ..metrics import MetricsLogger
from ..session import AgentState, BudgetExceeded, RunContext
from .agent import CodebotAgent
from .guards import GibberishThrottle
from .tools import META_TOOLS

_subagent_counter = itertools.count(1)

_INTERJECTION = (
    "[USER INTERJECTION]: The user pressed Ctrl-C to interrupt and gave you a new "
    "instruction to follow right now, before anything else:\n\n{instruction}\n\n"
    "Adjust your plan accordingly and continue the task."
)


async def _pause_for_instruction(ctx: RunContext, prefix: str) -> str | None:
    """On Ctrl-C, pause the run and ask the user for a steering instruction.

    Returns the instruction to inject (the run resumes), or ``None`` to stop the run.
    The interrupt flag is cleared only when resuming, so a stop still halts predictably.
    """
    if ctx.stop:  # a nested level already decided to stop — unwind without re-prompting
        return None
    loop = asyncio.get_running_loop()
    ctx.log.print(f"\n[bold yellow]{prefix} Paused. Enter an instruction to steer the agent, "
                  "or leave it empty / type 'stop' to end the run.[/bold yellow]")
    try:
        text = await loop.run_in_executor(
            None, ctx.log.input, "[bold cyan]Instruction (empty = stop): [/bold cyan]")
    except (EOFError, KeyboardInterrupt):
        text = ""
    text = (text or "").strip()
    if not text or text.lower() in {"stop", "quit", "exit", "q"}:
        ctx.stop = True
        return None
    ctx.interrupt.clear()  # resume the run
    return text


async def _create_session(service, app_name, user_id, session_id):
    try:
        return await service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
    except TypeError:  # some ADK versions are sync
        return service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)


async def _user_content(ctx, text: str, *, with_screenshot: bool = True, force: bool = False):
    """Build a user message, attaching a fresh screenshot when appropriate.

    ``force`` attaches a screenshot even with proactive vision off — used to satisfy an
    explicit browser_request_visual (on-demand vision). Otherwise a screenshot is attached
    only when ``proactive_vision`` is enabled.
    """
    parts = [types.Part.from_text(text=text)]
    if force or (with_screenshot and ctx.config.proactive_vision):
        try:
            img = await ctx.browser.get_screenshot_bytes()
            if img:
                parts.append(types.Part.from_bytes(data=img, mime_type="image/jpeg"))
        except Exception:
            pass
    return types.Content(role="user", parts=parts)


def _finish_return(agent: CodebotAgent, state: AgentState, full_text: str) -> str:
    summary = state.summary
    if state.verification_proof:
        summary = f"{summary}\nVerification: {state.verification_proof}"
    if agent.depth > 0:
        # Subagents hand back their full generated text too (it carries code blocks).
        return f"{summary}\n\n[Subagent generated text]:\n{full_text}"
    return summary


async def _execute(ctx: RunContext, agent: CodebotAgent, task: str,
                   adk_session_id: str, max_turns: int | None) -> tuple[str, AgentState, MetricsLogger]:
    cfg = ctx.config
    metrics = MetricsLogger(adk_session_id, cfg.logs_dir)
    agent.state = AgentState(metrics=metrics)  # fresh state per attempt
    adk_agent = await agent.create_adk_agent(task)

    service = InMemorySessionService()
    app_name = "codebot_app"
    await _create_session(service, app_name, "cli_user", adk_session_id)
    runner = Runner(agent=adk_agent, app_name=app_name, session_service=service)

    content = await _user_content(ctx, task)
    prefix = f"[{agent.role}({agent.depth})]"
    ctx.log.print(f"[bold cyan]{prefix} is thinking...[/bold cyan]")

    state = agent.state
    full_text = ""
    turns = 0

    while not state.task_complete:
        if ctx.interrupted:
            instruction = await _pause_for_instruction(ctx, prefix)
            if instruction is None:
                ctx.log.print(f"\n[bold red]{prefix} Execution interrupted by user.[/bold red]")
                return "Execution interrupted by user.", state, metrics
            ctx.log.print(f"[bold green]{prefix} Resuming with your instruction.[/bold green]")
            content = await _user_content(ctx, _INTERJECTION.format(instruction=instruction))
        if max_turns and turns >= max_turns:
            ctx.log.print(f"\n[bold red]{prefix} exceeded max turns ({max_turns}).[/bold red]")
            return f"Failed: exceeded max turns ({max_turns}).", state, metrics
        try:
            ctx.check_budget()
        except BudgetExceeded as e:
            ctx.log.print(f"\n[bold red]{prefix} {e}.[/bold red]")
            return f"Failed: {e}.", state, metrics

        turns += 1
        metrics.turns = turns
        state.abort_chain = False
        throttle = GibberishThrottle()
        turn_text = ""
        runaway_reason = ""
        # ADK runs a full multi-step tool loop inside ONE run_async. abort_chain must
        # only span the parallel tool calls of a SINGLE LLM response, so we reset it at
        # each LLM-step boundary (a step ends with a usage_metadata event) — otherwise a
        # navigation in an early step wrongly aborts every later step's tool calls.
        llm_step_active = False

        try:
            async for event in runner.run_async(
                user_id="cli_user", session_id=adk_session_id, new_message=content,
                run_config=RunConfig(
                    streaming_mode=StreamingMode.SSE,
                    get_session_config=GetSessionConfig(num_recent_events=cfg.history_turns * 2),
                ),
            ):
                if ctx.interrupted:
                    # Stop consuming this turn's events and yield to the pause handler at the
                    # top of the loop (same break-and-resume pattern as on-demand vision).
                    break

                # On-demand vision: the instant browser_request_visual fires, cut the turn
                # off so the model can't hallucinate the incoming screenshot message (the
                # source of the <|tool_response> / "loader-content-missing" garbage).
                if state.request_visual_next_turn:
                    break

                if not llm_step_active:
                    state.abort_chain = False
                    llm_step_active = True

                if getattr(event, "content", None) and getattr(event.content, "parts", None):
                    for part in event.content.parts:
                        if getattr(part, "text", None):
                            ctx.log.stream(part.text)
                            turn_text += part.text
                            full_text += part.text
                            hit, reason = throttle.check(turn_text)
                            if hit:
                                ctx.log.print(f"\n\n[bold red][HARNESS]: degenerate output ({reason}); "
                                              "aborting stream.[/bold red]")
                                runaway_reason = reason
                                break
                        if getattr(part, "function_call", None):
                            from rich.markup import escape
                            fc = part.function_call
                            ctx.log.print(
                                f"[bold magenta]\n{prefix} [TOOL CALL] {fc.name}({escape(str(fc.args))})[/bold magenta]")
                            if fc.name not in META_TOOLS:  # bookkeeping tools are free — don't count them
                                metrics.tool_calls += 1
                            metrics.log_event("tool_call", {"name": fc.name, "args": str(fc.args)[:300]})
                    if runaway_reason:
                        break

                if getattr(event, "usage_metadata", None):
                    llm_step_active = False  # LLM step boundary -> next step resets abort_chain
                    um = event.usage_metadata
                    out = getattr(um, "candidates_token_count", 0) or 0
                    inp = getattr(um, "prompt_token_count", 0) or 0
                    metrics.note_tokens(output=out, input_=inp)
                    ctx.note_tokens(out)
                    metrics.log_event("telemetry", {"output_tokens": out, "input_tokens": inp})
                    ctx.log.print(f"\n[dim cyan]{prefix} [tokens] out={out} in={inp}[/dim cyan]")

            if turn_text.strip():
                ctx.log.log_raw(f"\n{prefix}\n{turn_text.strip()}\n")
                metrics.log_event("text", {"text": turn_text})
            ctx.log.print("")

            if state.task_complete:
                ctx.log.print(f"[bold green]{prefix} Task finished: {state.summary}[/bold green]")
                return _finish_return(agent, state, full_text), state, metrics

            # On-demand vision: deliver the requested screenshot as a clean, standalone
            # user message (the model's turn was already cut off above).
            if state.request_visual_next_turn:
                state.request_visual_next_turn = False
                content = await _user_content(ctx, "Here is the screenshot of the current page you requested.",
                                              force=True)
                continue

            if runaway_reason:
                content = await _user_content(ctx, (
                    f"[HARNESS]: Your last turn degenerated into a loop/gibberish ({runaway_reason}) and was "
                    "stopped. Compose yourself and output ONE single tool call immediately, with no "
                    "introductory text."), with_screenshot=False)
                continue

            if ctx.interrupted:
                # Interrupted mid-turn: loop back so the pause handler collects the user's
                # instruction and sets the next message (skip the default continuation).
                continue

            content = await _user_content(ctx, (
                "Continue the task, or call finish_task if it is genuinely complete. Call "
                "browser_request_visual when you need to see the page, or browser_read_page to read its text. "
                "If a page looks mid-load or blank, browser_wait first."))

        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            ctx.log.print(f"[bold red]{prefix} Error during agent run: {e}[/bold red]")
            if ctx.struct_log:
                ctx.struct_log.exception("agent_run_error", error=str(e))
            return f"Error: {e}", state, metrics

    return _finish_return(agent, state, full_text), state, metrics


def make_subagent_callback(ctx: RunContext, depth: int):
    """Factory: returns the callback a depth-`depth` agent uses to spawn depth+1 subagents."""

    async def callback(role: str, persona: str, task: str) -> str:
        ctx.log.print(f"\n[bold magenta]>>> Spawning subagent (depth {depth + 1}, role '{role}') >>>[/bold magenta]")
        sub = CodebotAgent(ctx, depth=depth + 1, role=role, persona=persona,
                           invoke_subagent_callback=make_subagent_callback(ctx, depth + 1))
        sid = f"sub_{ctx.session_id}_{depth + 1}_{next(_subagent_counter)}"
        result, _, _ = await _execute(ctx, sub, task, sid, max_turns=ctx.config.max_subagent_turns)
        ctx.log.print(f"\n[bold magenta]<<< Subagent '{role}' finished <<<[/bold magenta]")
        return result

    return callback


async def run_root_task(ctx: RunContext, task: str) -> str:
    """Run the root task with the Reflexion loop + memory write path."""
    cfg = ctx.config
    last_result = ""
    max_attempts = 1 + cfg.reflexion_max_retries

    for attempt in range(max_attempts):
        if attempt > 0:
            ctx.log.print(f"\n[bold yellow]== Reflexion retry {attempt}/{cfg.reflexion_max_retries} =="
                          "[/bold yellow]")
        agent = CodebotAgent(ctx, depth=0, invoke_subagent_callback=make_subagent_callback(ctx, 0))
        sid = f"root_{ctx.session_id}_a{attempt}"
        last_result, state, metrics = await _execute(ctx, agent, task, sid, max_turns=cfg.max_root_turns)

        # On a user interrupt, stop immediately — don't fire the judge / memory write
        # (more LLM calls the user just asked to stop).
        if ctx.interrupted:
            ctx.log.print("[bold yellow]Interrupted — skipping evaluation and retries.[/bold yellow]")
            break

        # --- build the durable record + classify the task ---
        record = metrics.build_record(
            task=task, success=state.task_complete, summary=state.summary,
            verification_proof=state.verification_proof)
        record.task_category = await ctx.memory.classify_task(task)  # provisional (for the judge prompt)
        if state.loaded_skill:  # provenance for skill-version A/B measurement
            record.skill_slug, record.skill_version = state.loaded_skill

        # --- judge (always, success or fail) ---
        verdict = await evaluate_run(ctx, record)
        # Finalize the intent from the strongest available signal so learning is filed under a
        # stable bucket (the loaded skill / judge's canonical label) — not the raw prompt wording.
        record.task_category = (ctx.memory.resolve_intent(state.loaded_skill, verdict.get("intent_label"))
                                or record.task_category)
        metrics.finish(record)
        avail = "" if verdict.get("available", True) else " [UNAVAILABLE → verifier decides]"
        ctx.log.print(
            f"[bold magenta]--- Judge (score {verdict.get('score', '?')}/10, "
            f"pass={verdict.get('passed')}, halluc={verdict.get('hallucination')}){avail} ---\n"
            f"{verdict.get('review', '')}[/bold magenta]")
        for label, key in (("worked", "what_worked"), ("failed", "what_failed"),
                           ("do-differently", "do_differently")):
            for item in verdict.get(key, []) or []:
                ctx.log.print(f"[dim]  · {label}: {item}[/dim]")

        # --- capture LIVE page text + a screenshot for the independent verifier
        #     (read straight from the browser — never the agent's own claim; "pic or it
        #     didn't happen"). The screenshot is saved as proof and fed to the QA verifier. ---
        verify_text, current_url, verify_shot = "", "", None
        if state.task_complete:
            try:
                verify_text = await ctx.browser.read_page_text()
                current_url = ctx.browser.get_url()
                verify_shot = await ctx.browser.get_screenshot_bytes()
                if verify_shot:
                    proof = cfg.logs_dir / f"proof_{sid}.jpg"
                    proof.write_bytes(verify_shot)
                    ctx.log.print(f"[dim]Saved completion-proof screenshot: {proof}[/dim]")
            except Exception:
                pass

        # --- WRITE PATH: turn this run into durable memory ---
        await ctx.memory.on_run_finished(record, verdict, verify_text, current_url, verify_shot)

        # Milestone: once enough verified runs of this intent have accrued, look back across
        # them (distill a candidate skill version + A/B-promote/roll back). Fires periodically
        # (every Nth verified run) to keep the extra LLM cost bounded.
        try:
            vcount = ctx.memory.store.verified_count_for_intent(record.task_category)
            if vcount >= cfg.consolidate_min_runs and vcount % cfg.consolidate_min_runs == 0:
                ctx.log.print("[dim cyan]Consolidating skill memory for this task…[/dim cyan]")
                summary = await ctx.memory.consolidate(record.task_category)
                import json as _json
                ctx.log.print(f"[dim cyan]Consolidation result:\n"
                              f"{_json.dumps(summary, indent=2, default=str)}[/dim cyan]")
        except Exception:
            pass

        if ctx.interrupted:
            break
        score = int(verdict.get("score", 0) or 0)
        passed = bool(verdict.get("passed", state.task_complete))
        # Don't restart a run that actually reached completion with a decent score — a full
        # re-run redoes login/navigation/every slide just to fix a soft gap. Only genuine
        # failures (low score, or never completed) are worth the restart.
        substantially_ok = state.task_complete and score >= cfg.reflexion_min_score
        if passed or substantially_ok or attempt == max_attempts - 1:
            if substantially_ok and not passed:
                ctx.log.print("[bold yellow]Task completed (judge flagged minor gaps) — NOT restarting a "
                              "substantially-successful run.[/bold yellow]")
            break

        # --- Reflexion: reflect on the failure; the reflection is persisted and
        #     recall() will inject it into the next attempt's prompt. ---
        reflection = await ctx.memory.reflect(record, verdict)
        if reflection:
            ctx.log.print(f"[bold yellow][Reflexion]: {reflection}[/bold yellow]")

    return last_result
