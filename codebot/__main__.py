"""Codebot CLI entry point.

    python -m codebot --prompt "solve the leetcode daily"

Config precedence: CLI flags > CODEBOT_* env vars > defaults (see codebot/config.py).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import logging
import os
import signal

# Disable OpenTelemetry BEFORE importing google-adk. ADK instruments its run loop
# with OTel spans whose context tokens fail to detach when we abandon the run_async
# generator on a Ctrl-C interrupt (noisy "Failed to detach context" traceback).
# We don't use tracing, so turn it off at the source.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from rich.panel import Panel

from .agent.runner import run_root_task
from .browser import BrowserManager
from .config import Settings
from .llm import LLMClient
from .logging_setup import SessionLogger, configure_structlog
from .memory import MemorySystem
from .session import RunContext


def _quiet_noisy_loggers() -> None:
    # Suppress residual OTel/ADK cleanup noise on interrupt (harmless generator teardown).
    logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
    logging.getLogger("google_adk").setLevel(logging.ERROR)


def _build_settings(args) -> Settings:
    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.url:
        overrides["base_url"] = args.url
    if args.headless:
        overrides["headless"] = True
    if args.allow:
        overrides["allowed_domains"] = args.allow
    if args.max_turns is not None:
        overrides["max_root_turns"] = args.max_turns
    if args.reflexion_retries is not None:
        overrides["reflexion_max_retries"] = args.reflexion_retries
    if args.token_budget is not None:
        overrides["token_budget"] = args.token_budget
    if args.embed_model:
        overrides["embed_model"] = args.embed_model
    return Settings(**overrides)


def _install_verbose_llm(log_path):
    """Optional raw-request logging via a scoped httpx patch (debug only)."""
    import json
    import httpx

    log_path.write_text(f"LLM raw requests — {datetime.datetime.now()}\n")
    old_send = httpx.AsyncClient.send

    async def new_send(self, request, **kwargs):
        await request.aread()
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n\n{'=' * 50}\n[{datetime.datetime.now()}] REQUEST {request.url}\n")
            try:
                f.write(json.dumps(json.loads(request.content.decode()), indent=2) + "\n")
            except Exception:
                f.write("[unreadable request body]\n")
        response = await old_send(self, request, **kwargs)
        await response.aread()
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now()}] RESPONSE\n")
            try:
                f.write(json.dumps(json.loads(response.content.decode()), indent=2) + "\n")
            except Exception:
                f.write("[unreadable response body]\n")
        return response

    httpx.AsyncClient.send = new_send


async def main_async():
    parser = argparse.ArgumentParser(description="Codebot — local self-improving browser agent")
    parser.add_argument("--prompt", type=str, help="The task to accomplish")
    parser.add_argument("--url", type=str, help="Local OpenAI-compatible base URL (Ollama)")
    parser.add_argument("--model", type=str, help="LiteLLM model id")
    parser.add_argument("--embed-model", type=str, help="Embedding model id (optional)")
    parser.add_argument("--headless", action="store_true", help="Run the browser headless")
    parser.add_argument("--allow", nargs="*", help="Domain allowlist (space separated)")
    parser.add_argument("--max-turns", type=int, help="Hard cap on root-agent turns")
    parser.add_argument("--reflexion-retries", type=int, help="Reflexion retries on failure")
    parser.add_argument("--token-budget", type=int, help="Per-run output-token ceiling")
    parser.add_argument("--verbose-llm", action="store_true", help="Log raw LLM requests")
    parser.add_argument("--reflect", nargs="?", const="", default=None, metavar="INTENT",
                        help="Offline: consolidate skills for an intent (or all if omitted). No browser.")
    parser.add_argument("--rollback", nargs="+", metavar="SLUG",
                        help="Offline: roll a skill slug back to a prior version (default: best prior).")
    args = parser.parse_args()

    config = _build_settings(args)
    config.ensure_dirs()

    _quiet_noisy_loggers()
    session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = SessionLogger(config.logs_dir / f"run_{session_id}.log")
    struct_log = configure_structlog(config.logs_dir / f"debug_{session_id}.jsonl")

    if args.verbose_llm:
        _install_verbose_llm(config.logs_dir / f"llm_raw_{session_id}.log")

    log.print(Panel.fit("[bold green]Codebot — local self-improving browser agent[/bold green]"))

    # Offline reflection: consolidate / roll back skills without launching a browser.
    if args.reflect is not None or args.rollback:
        llm = LLMClient(config.model, config.base_url, config.api_key,
                        embed_model=config.embed_model, logger=log)
        memory = MemorySystem(config, logger=log, llm=llm)
        await memory.startup()
        try:
            if args.rollback:
                slug = args.rollback[0]
                ver = int(args.rollback[1]) if len(args.rollback) > 1 else None
                res = await memory.rollback(slug, ver)
            else:
                res = await memory.consolidate(args.reflect or None)
            log.print(Panel.fit(f"[bold green]{res}[/bold green]"))
        finally:
            await memory.close()
        return

    prompt = args.prompt or log.input("[bold cyan]Enter your prompt:[/bold cyan] ")

    log.print("[bold yellow]Initializing LLM, memory, and browser...[/bold yellow]")
    llm = LLMClient(config.model, config.base_url, config.api_key,
                    embed_model=config.embed_model, logger=log)
    memory = MemorySystem(config, logger=log, llm=llm)
    await memory.startup()
    if not config.allowed_domains:
        log.print("[dim yellow]No domain allowlist set — the agent may navigate anywhere. "
                  "Set CODEBOT_ALLOWED_DOMAINS or --allow to restrict.[/dim yellow]")
    browser = BrowserManager(user_data_dir=config.user_data_dir, logger=log,
                             headless=config.headless, allowed_domains=config.allowed_domains,
                             nav_timeout_ms=config.nav_timeout_ms)

    ctx = RunContext(config=config, log=log, browser=browser, memory=memory,
                     session_id=session_id, llm=llm, struct_log=struct_log)

    loop = asyncio.get_running_loop()

    def on_sigint():
        if ctx.interrupt.is_set():
            log.print("\n[bold red]Forced exit.[/bold red]")
            import os
            os._exit(1)
        ctx.interrupt.set()
        log.print("\n[bold yellow]Agent paused. Waiting for the current operation to yield...[/bold yellow]")

    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
    except NotImplementedError:
        pass

    try:
        await browser.start()
        await run_root_task(ctx, prompt)
    finally:
        log.print("[bold yellow]Cleaning up...[/bold yellow]")
        await browser.close()
        await memory.close()
        log.print(f"[bold cyan]Session log: {log.log_file}[/bold cyan]")
        log.print("[bold green]Done.[/bold green]")


def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
