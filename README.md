# Codebot

A **local, self-improving autonomous browser agent**. It drives a real Chrome
browser (Playwright, humanized input), plans-and-executes with recursive
subagents, and — the point of this version — **learns from every run** so it does
the same job (and similar jobs) better next time.

Runs entirely against a **local** OpenAI-compatible LLM endpoint (e.g. Ollama).
No cloud calls, no extra services. Embeddings are optional and degrade to a
pure-python fallback.

## Quick start

```bash
./setup.sh                       # venv + deps + chromium
# or with uv:
uv sync && uv run playwright install chromium

python -m codebot --prompt "solve the leetcode daily challenge"
# or:  uv run python -m codebot --prompt "..."
```

Configuration is via CLI flags or `CODEBOT_*` env vars (see `codebot/config.py`):

```bash
python -m codebot \
  --model openai/qwen2.5:14b-instruct \
  --url http://localhost:11434/v1 \
  --allow leetcode.com \
  --reflexion-retries 2 \
  --prompt "solve the leetcode daily challenge"
```

Credentials for `type_credential` live in `.credentials.json` (git-ignored):

```json
{ "leetcode.com": { "username": "you@example.com", "password": "..." } }
```

## Architecture

```
codebot/
  __main__.py         CLI entry point + signal handling
  config.py           pydantic-settings (all knobs, no globals)
  session.py          RunContext + AgentState (replaces module globals)
  results.py          typed ToolResult (no more string-sniffing for errors)
  metrics.py          per-run metrics + RunRecord (the unit memory learns from)
  llm.py              async LiteLLM client + offline hashing embeddings
  logging_setup.py    rich console mirror + optional structlog JSONL
  browser/manager.py  Playwright control (humanized, domain allowlist)
  agent/
    agent.py          builds the ADK LlmAgent (endpoint passed to LiteLlm directly)
    prompts.py        system-prompt construction (+ RECALLED MEMORY block)
    tools.py          tool registry (typed results, selector cache, chain-abort)
    guards.py         throttled gibberish/loop detection
    runner.py         streaming loop + Reflexion retry + write-path hookup
  evaluation/
    evaluator.py      LLM-as-judge -> STRUCTURED verdict
  memory/             ← the self-improvement subsystem (see below)
    store.py          sqlite tiers (WAL)
    skills.py         SKILL.md library (disk = canonical)
    system.py         MemorySystem facade: read/write/reflexion/verifier
```

## The self-improvement loop

Two loops that were dead in the original are now closed: the judge's review is
turned into durable memory, and successful runs are distilled into reusable skills.

**Write path (after every run):**
1. **Structured judge** grades the run (score, pass/fail, hallucination flag,
   what worked / failed / do-differently).
2. **Independent verifier** re-reads the *live page* for the task's success signal
   (e.g. `Accepted` on leetcode.com). The agent's own `finish_task` claim is never
   trusted — this is what stops a hallucinated success from poisoning memory.
3. **Trust gate**: a durable "what worked" write requires `passed & score≥7 &
   !hallucination & verifier-confirmed` (visual tasks with no text signal fall back
   to a stricter judge-only bar). Failures always contribute "what failed" lessons.
4. **Lessons** are stored in **quarantine** (`candidate`) and only **promoted to
   `active`** — i.e. injectable into a future plan — once a *second* trust-gate-passing
   run confirms them.
5. **Skill induction**: a verifier-confirmed high-quality run is distilled (secrets
   scrubbed) into a generalized `SKILL.md` via the previously-dead `save_skill`.
6. **Selector stats**: durable selectors that worked are cached per domain
   (ephemeral `data-agent-id` selectors are skipped).

**Read path (at plan time, root agent only):** a budget-capped
`=== RECALLED MEMORY ===` block injects only **active** lessons + a one-line
"prior success" anchor + a fast-path pointer to any induced skill. Skills are
listed by title (semantically ranked) and expanded on demand via `load_skill`, so
a large library costs only a few lines of context.

**Reflexion:** on a failed run the agent writes a one-line self-reflection, which is
persisted (quarantined) and fed into the retry — self-correction both within a run
and across runs.

### Safety guards
- Hallucinated success can't poison memory (independent live verifier + quarantine).
- Stale/ephemeral selectors are never cached; only durable ones.
- Memory operations are fully wrapped — a memory failure can never crash a run.
- Domain allowlist, per-run turn/token/wall-clock budgets, throttled loop detection.
- Human-authored `SKILL.md` files (`auto=0`) are never overwritten by induction.

### Not yet enabled
Deterministic **macro replay** (executing a recorded selector sequence with zero
LLM tokens) is scaffolded (`macros` table + recording) but intentionally *not*
wired to drive credentials autonomously — it's the natural next step once the
recorded recipes have proven out in shadow. See `codebot/memory/` and the design
notes in the commit history.

## Tests

```bash
uv run pytest
```
