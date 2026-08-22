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
  --model openai/gemma4:31b \
  --url http://localhost:11434/v1 \
  --allow leetcode.com \
  --reflexion-retries 2 \
  --prompt "solve the leetcode daily challenge"
```

**Offline reflection** (no browser, no prompt) — look back over accumulated runs and
evolve skills:

```bash
uv run python -m codebot --reflect                    # consolidate every ready intent
uv run python -m codebot --reflect leetcode-daily     # just this intent
uv run python -m codebot --rollback leetcode-daily-auto      # revert to the best prior version
uv run python -m codebot --rollback leetcode-daily-auto 1    # revert to a specific version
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
2. **Independent verifier** confirms success against the *live page* — never the agent's
   own `finish_task` claim (that's what stops a hallucinated success from poisoning memory).
   It's a **ladder**, and verification is declared **per skill** (no hardcoded domains):

   1. **Declared signal** — a phrase/URL fragment matched against the live page (deterministic,
      no LLM). Put it in frontmatter, or as `signal:` lines under a `## Verification` section:

      ```yaml
      ---
      name: leetcode-daily-optimal
      domain: leetcode.com          # optional: applies the signal to the whole domain
      success_signal: accepted
      ---
      ```
   2. **QA verifier** — when no crisp signal is declared, an *independent* LLM reads the live
      page text (and a **completion screenshot** — "pic or it didn't happen") against the skill's
      `## Verification` criteria and rules success in/out. Freaky-good for tasks with no exact
      string (a training that just needs to reach a completion screen).
   3. **Fallback** — if neither can judge, the run falls back to a stricter judge-only bar.

   The completion screenshot is saved every run as `logs/proof_<run>.jpg`.
3. **Trust gate**: a durable "what worked" write requires `passed & score≥7 &
   !hallucination & verifier-confirmed` (visual tasks with no text signal fall back
   to a stricter judge-only bar). Failures always contribute "what failed" lessons.
4. **Lessons** are stored in **quarantine** (`candidate`) and only **promoted to
   `active`** — i.e. injectable into a future plan — once a *second* trust-gate-passing
   run confirms them.
5. **Evidence-weighted lessons**: the tips a run actually *used* (recalled active
   lessons) are reinforced when it produced a cheap, verified win and eroded when it
   was present during a genuine failure — promotion is measured, not just counted.
6. **Skill induction**: the first verifier-confirmed run bootstraps a **candidate
   version** (`v1`) of a separate `{intent}-auto` skill (secrets scrubbed, generalized).
   A single run never makes a version authoritative — that's the consolidator's job.
7. **Metric facts**: durable selectors that worked are cached per domain, a per-run
   **cost** scalar is stored, and the full **trajectory** is persisted so cross-run
   reflection can read it (ephemeral `data-agent-id` selectors are skipped).

**Read path (at plan time, root agent only):** a budget-capped recall block injects
only **active** lessons, the **selectors that worked** on the domain, a one-line
"prior success" cost anchor, and a fast-path pointer to any proven skill. Skills are
listed by title — tagged `[human]` vs `(auto·v2·candidate)` so a small model trusts
them differently — and expanded on demand via `load_skill`.

**Cross-run consolidation (`--reflect`):** offline (or at a run-count milestone), the
consolidator reads *many* traces + their metrics for one intent, distills a new
**candidate skill version** along the cheapest reliable path, and runs an **A/B check**.
Traces are stored as a one-line-per-event skeleton (no screenshots/HTML), and any run
longer than the trace budget is **map-reduced** (head+tail summarized into a short recipe)
before the final distill, so a 100-slide run can't blow a small model's context. The check:
a version becomes `active` only after it beats the incumbent over several runs, and the
active pointer **auto-rolls back** to a better prior version if it regresses. Every
version body is kept on disk (`skills/<slug>/versions/vN.md`) for rollback.

**Reflexion:** on a failed run the agent writes a one-line self-reflection, which is
persisted (quarantined) and fed into the retry — self-correction both within a run
and across runs.

### Safety guards
- Hallucinated success can't poison memory (independent live verifier + quarantine).
- Stale/ephemeral selectors are never cached; only durable ones.
- Memory operations are fully wrapped — a memory failure can never crash a run.
- Domain allowlist, per-run turn/token/wall-clock budgets, throttled loop detection.
- Human-authored `SKILL.md` files (`auto=0`) are never overwritten; agent-invented
  skills live under a distinct `{intent}-auto` slug and are tagged as such.
- An auto-skill version only becomes authoritative after proving itself over several
  runs (A/B on measured cost), and rolls back automatically on regression.

## Tests

```bash
uv run pytest
```
