"""Central configuration.

All settings are overridable via ``CODEBOT_*`` environment variables or the CLI.
No module-level globals and no ``os.environ`` mutation for wiring — everything the
app needs is passed explicitly from this object.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODEBOT_", extra="ignore")

    # --- LLM wiring (local OpenAI-compatible endpoint, e.g. Ollama) ---
    model: str = "openai/gemma4:31b"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # dummy for local endpoints

    # Embeddings for semantic recall. If the endpoint doesn't serve embeddings,
    # the memory layer falls back to a pure-python hashing embedder automatically.
    embed_model: str | None = None  # e.g. "openai/nomic-embed-text"

    # --- Budgets / safety rails (enforced in code, not just prompt text) ---
    max_root_turns: int = 60          # hard cap on the root agent loop (was unbounded)
    max_subagent_turns: int = 15
    max_depth: int = 3
    token_budget: int | None = None   # per-run output-token ceiling; None = unlimited
    wall_clock_budget_s: int | None = None
    history_turns: int = 8
    max_tool_result_chars: int = 4000

    # Within-run self-correction (Reflexion). Default 0: a failed run is NOT auto-restarted
    # from scratch (that re-does login/navigation on long stateful browser tasks). Cross-run
    # learning still happens. Opt in with --reflexion-retries N for stateless tasks.
    reflexion_max_retries: int = 0
    # Even with retries enabled, never restart a run that reached completion with a judge
    # score >= this — a mostly-successful long task shouldn't be thrown away over a soft gap.
    reflexion_min_score: int = 5

    # Independent QA verifier: when a task has no deterministic success signal declared, a
    # separate LLM reads the LIVE page (not the agent's claim) against the skill's ## Verification
    # criteria and rules success in/out. Keeps a hallucinated finish_task from poisoning memory.
    qa_verify: bool = True

    # Vision is ON-DEMAND by default: the model calls browser_request_visual when it needs
    # to look, and the harness cuts its turn off immediately and delivers the screenshot next
    # turn. Every-turn screenshots are far slower for local vision models. Set True to opt in.
    proactive_vision: bool = False

    # --- Browser ---
    headless: bool = False
    nav_timeout_ms: int = 15000
    # Domain allowlist. Empty list => allow all (a warning is logged). Populate to
    # restrict where the agent may navigate.
    allowed_domains: list[str] = Field(default_factory=list)

    # --- Paths (relative to project root by default) ---
    user_data_dir: Path = PROJECT_ROOT / ".browser_profile"
    skills_dir: Path = PROJECT_ROOT / "skills"
    data_dir: Path = PROJECT_ROOT / "data"          # sqlite lives here (gitignored)
    logs_dir: Path = PROJECT_ROOT / "logs"
    credentials_path: Path = PROJECT_ROOT / ".credentials.json"

    # --- Memory recall injection budget (small models: keep this tight) ---
    recall_max_lessons: int = 4
    recall_max_episodes: int = 2
    recall_max_skills: int = 4
    recall_max_selectors: int = 4     # top durable selectors surfaced per run (metric-based)
    recall_max_chars: int = 2200      # total chars injected into the system prompt

    # --- Cross-run consolidation / skill versioning (offline reflection engine) ---
    consolidate_min_runs: int = 3     # verified runs of an intent before consolidate() fires
    skill_promote_min_runs: int = 3   # runs a candidate skill version must prove itself over
    skill_rollback_margin: float = 0.1  # fractional cost improvement required to flip active
    # Long runs blow a small model's context, so each trajectory over the budget is first
    # map-reduced (head+tail summarized) into a short recipe before the final distill call.
    consolidate_trace_budget: int = 1800   # per-trace char budget fed to the distill prompt
    consolidate_max_map_calls: int = 8     # cap on summarization sub-calls per consolidation

    def ensure_dirs(self) -> None:
        for d in (self.user_data_dir, self.skills_dir, self.data_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "codebot.sqlite3"
