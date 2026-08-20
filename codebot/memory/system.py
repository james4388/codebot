"""The memory facade held by ``RunContext.memory``.

This is where the two dead loops from the old codebase are closed:
* the judge's verdict now becomes durable, retrievable **lessons** (was: written
  to a file and never read again), and
* successful runs are distilled into reusable **skills** (was: ``save_skill`` existed
  but was never called).

Safety is the spine of the design (see the design-panel synthesis):
* an independent, no-LLM **verifier** re-checks the *live page* for the intent's
  success signal — the agent's own ``finish_task`` claim is never sufficient, so a
  hallucinated success cannot poison memory;
* every lesson enters **quarantine** (``candidate``) and is only injected into a
  future plan once a *second* trust-gate-passing run confirms it (``active``);
* every memory operation is wrapped so a memory failure can never crash a run.
"""

from __future__ import annotations

import hashlib
import re
import time

from ..llm import cosine
from ..metrics import RunRecord
from .skills import SkillsManager
from .store import Store

# Default success signals used by the independent verifier when a skill/intent
# doesn't register its own. Text is matched case-insensitively against live page text.
_DEFAULT_SUCCESS_SIGNALS = {
    "leetcode.com": "accepted",
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_\-]{24,}\b")
_DURABLE_SKIP_PREFIX = "[data-agent-id"
_MAX_LESSONS_PER_KEY = 25


def _slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n] or "task"


def _scrub(text: str) -> str:
    """Redact obvious secrets/PII before anything durable is written."""
    text = _EMAIL_RE.sub("<email>", text)
    text = _LONG_TOKEN_RE.sub("<token>", text)
    return text


def _text_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text.strip().lower()).encode()).hexdigest()


class MemorySystem:
    def __init__(self, config, logger=print, llm=None):
        self.config = config
        self.logger = logger
        self.llm = llm
        self.store = Store(config.db_path)
        self.skills = SkillsManager(config.skills_dir, logger=logger)
        self._embed_cache: dict[str, list[float]] = {}
        self._category_cache: dict[str, str] = {}

    async def startup(self) -> None:
        """Index existing SKILL.md files (human skills => auto=0, never overwritten)."""
        try:
            for skill in await self.skills.load_all():
                slug = _slug(skill["title"])
                existing = self.store.get_skill_index(slug)
                checksum = _text_hash(skill["steps"])
                if existing and existing.get("checksum") == checksum:
                    continue
                emb = await self._embed(f"{skill['title']} {skill['description']}")
                # Skills already on disk at startup are treated as human-authored.
                self.store.upsert_skill_index(
                    slug=slug, name=skill["title"], description=skill["description"],
                    domain="", intent=slug, auto=0 if not existing else existing.get("auto", 0),
                    status="active", success_signal=None, checksum=checksum, embedding=emb)
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] startup indexing failed: {e}")

    async def close(self) -> None:
        self.store.close()

    # --- embeddings (offline-safe) ----------------------------------------
    async def _embed(self, text: str) -> list[float]:
        key = _text_hash(text)
        if key in self._embed_cache:
            return self._embed_cache[key]
        vec = None
        if self.llm:
            try:
                vec = (await self.llm.embed([text]))[0]
            except Exception:
                vec = None
        if vec is None:
            from ..llm import hashing_embed
            vec = hashing_embed(text)
        self._embed_cache[key] = vec
        return vec

    async def _rank(self, query_vec, rows, limit):
        scored = []
        for r in rows:
            emb = r.get("embedding")
            if isinstance(emb, str):
                import json
                try:
                    emb = json.loads(emb)
                except Exception:
                    emb = None
            sim = cosine(query_vec, emb) if emb else 0.0
            scored.append((sim, r))
        scored.sort(key=lambda x: (x[0], x[1].get("confidence", 0)), reverse=True)
        return [r for _, r in scored[:limit]]

    # --- task classification / key resolution -----------------------------
    async def classify_task(self, task: str) -> str:
        if task in self._category_cache:
            return self._category_cache[task]
        category = _slug(task)
        # Prefer an existing skill/intent if the task clearly matches one.
        try:
            qv = await self._embed(task)
            skills = self.store.all_skills_index()
            best = await self._rank(qv, skills, 1)
            if best:
                sim = cosine(qv, self._parse_emb(best[0].get("embedding")))
                if sim > 0.55:
                    category = best[0]["intent"] or best[0]["slug"]
        except Exception:
            pass
        self._category_cache[task] = category
        return category

    @staticmethod
    def _parse_emb(emb):
        if isinstance(emb, str):
            import json
            try:
                return json.loads(emb)
            except Exception:
                return None
        return emb

    async def _resolve_key(self, task: str, domain: str) -> tuple[str, str]:
        intent = await self.classify_task(task)
        return domain or "", intent

    # --- skills (read) -----------------------------------------------------
    async def skills_context(self, task: str) -> str:
        """The 'Available skills' listing, semantically ranked for this task."""
        skills = await self.skills.load_all()
        if not skills:
            return "No prior skills available."
        try:
            qv = await self._embed(task)
            idx = {s["name"].lower(): s for s in skills}
            ranked_idx = await self._rank(qv, self.store.all_skills_index(),
                                          self.config.recall_max_skills * 3)
            ordered, seen = [], set()
            for row in ranked_idx:
                s = idx.get((row.get("name") or "").lower())
                if s and s["title"] not in seen:
                    ordered.append(s)
                    seen.add(s["title"])
            for s in skills:
                if s["title"] not in seen:
                    ordered.append(s)
            skills = ordered
        except Exception:
            pass
        lines = ["Available skills (use the `load_skill` tool to view a skill's detailed steps):"]
        for s in skills:
            lines.append(f"- {s['title']}: {s['description']}")
        return "\n".join(lines)

    async def get_skill(self, title: str) -> str:
        return await self.skills.get_details(title)

    # --- recall (plan-time read path) -------------------------------------
    async def recall(self, task: str, depth: int) -> str:
        if depth != 0:
            return ""
        try:
            return await self._recall(task)
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] recall failed: {e}")
            return ""

    async def _recall(self, task: str) -> str:
        cfg = self.config
        domain, intent = await self._resolve_key(task, domain="")
        qv = await self._embed(task)
        sections: list[str] = []

        # 1) Active lessons only (candidates are quarantined out of plan-time context).
        active = self.store.lessons_for_key(domain, intent, status="active")
        top = await self._rank(qv, active, cfg.recall_max_lessons)
        if top:
            lines = ["KNOWN PITFALLS / TIPS FOR THIS TASK (learned from past runs):"]
            for l in top:
                lines.append(f"- {l['text'][:160]}")
                self.store.touch_lesson(l["id"])
            sections.append("\n".join(lines))

        # 2) Episode anchor — feasibility/cost signal, one line, no trajectory.
        ep = self.store.best_episode(domain, intent) if domain else None
        if ep:
            sections.append(f"Prior verified success on this task: {ep['tool_calls']} tool calls, "
                            f"judge score {ep['judge_score']}/10.")

        # 3) Fast-path pointer to an induced skill/macro (referenced, never inlined).
        macro = self.store.get_macro(domain, intent) if domain else None
        if macro and macro.get("status") == "active":
            sections.append("FAST PATH: a verified skill exists for this exact task — "
                            "load it first with `load_skill` before improvising.")

        if not sections:
            return ""
        block = "\n\n".join(sections)
        return block[: cfg.recall_max_chars]

    # --- mid-run reflexion recall -----------------------------------------
    async def get_lesson_for_error(self, domain: str, intent: str, tool: str, selector: str) -> str | None:
        try:
            trigger = f"{tool}|{selector}"
            rows = self.store.lessons_by_trigger(domain, intent, trigger)
            return rows[0]["text"] if rows else None
        except Exception:
            return None

    # --- selector cache (write, every run) --------------------------------
    async def record_action(self, domain: str, tool: str, selector: str, ok: bool) -> None:
        if not domain or not selector:
            return
        # Only durable selectors are worth caching — the random per-load data-agent-id
        # is useless next time and would just pollute the table.
        if selector.startswith(_DURABLE_SKIP_PREFIX):
            return
        try:
            self.store.record_selector(domain, tool, selector, ok)
        except Exception:
            pass

    # --- independent verifier (anti-hallucination) ------------------------
    def _success_signal(self, domain: str, intent: str) -> str | None:
        idx = self.store.get_skill_index(intent)
        if idx and idx.get("success_signal"):
            return idx["success_signal"]
        for dom, sig in _DEFAULT_SUCCESS_SIGNALS.items():
            if domain == dom or domain.endswith("." + dom):
                return sig
        return None

    def verify_success(self, domain: str, intent: str, verify_text: str, current_url: str):
        """Return (verified, method).

        verified is True/False when a signal is registered and can be checked against
        the *live* page; None when no signal exists (e.g. purely visual tasks) — the
        caller then falls back to a stricter judge-only bar.
        """
        signal = self._success_signal(domain, intent)
        if not signal:
            return None, "no-signal"
        hay = f"{verify_text}\n{current_url}".lower()
        return (signal.lower() in hay), f"signal:{signal}"

    # --- write path -------------------------------------------------------
    async def on_run_finished(self, record: RunRecord, verdict: dict,
                              verify_text: str = "", current_url: str = "") -> None:
        try:
            await self._on_run_finished(record, verdict, verify_text, current_url)
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] write path failed (ignored): {e}")

    async def _on_run_finished(self, record, verdict, verify_text, current_url):
        if self.store.has_run(record.session_id):
            return  # idempotent: never double-apply a run's side effects

        domain = record.domains_visited[-1] if record.domains_visited else ""
        intent = record.task_category or await self.classify_task(record.task)
        score = int(verdict.get("score", 0) or 0)
        hallucination = bool(verdict.get("hallucination"))
        judge_pass = bool(verdict.get("passed"))

        verified, method = self.verify_success(domain, intent, verify_text, current_url)

        # Trust gate — the single guard on every positive durable write.
        judge_ok = judge_pass and score >= 7 and not hallucination
        if verified is True:
            eligible = judge_ok
        elif verified is None:  # visual/unverifiable task -> stricter judge-only bar
            eligible = judge_pass and score >= 8 and not hallucination
        else:  # a signal was registered but is absent from the live page -> reject
            eligible = False

        # 1) episodic ledger row (agent_success stored, never gates)
        self.store.add_run(
            run_id=record.session_id, task=record.task, task_category=intent, domain=domain,
            intent=intent, agent_success=int(record.success), judge_score=score,
            judge_verdict=verdict.get("review", "")[:200], hallucination=int(hallucination),
            verified=int(verified is True), turns=record.turns, tool_calls=record.tool_calls,
            errors=record.errors_encountered, interventions=record.human_interventions,
            output_tokens=record.total_output_tokens, duration=record.duration_seconds,
            summary=record.summary[:500], created_at=time.time(),
            embedding=await self._embed(record.task))

        # 2) lessons (failures are recorded too — richest source of corrections)
        await self._write_lessons(domain, intent, verdict, record.session_id, eligible)

        # 3) skill induction — only on a verifier-confirmed, high-quality run
        if eligible and verified is True:
            await self._maybe_induce_skill(domain, intent, record, verdict, score)

        self.logger(f"[Memory] run stored (eligible={eligible}, verified={verified} [{method}], "
                    f"score={score}).")

    async def _write_lessons(self, domain, intent, verdict, run_id, eligible):
        items: list[tuple[str, str]] = []
        for t in verdict.get("what_failed", []):
            items.append(("pitfall", t))
        for t in verdict.get("do_differently", []):
            items.append(("tip", t))
        if eligible:
            for t in verdict.get("what_worked", []):
                items.append(("tip", t))

        for kind, text in items:
            text = _scrub(str(text)).strip()
            if not text or len(text) < 8:
                continue
            text = text[:160]
            h = _text_hash(f"{intent}:{text}")
            existing = self.store.lesson_by_hash(h)
            if existing:
                # A second gate-passing run promotes a quarantined lesson to active.
                self.store.reinforce_lesson(
                    existing["id"], promote=eligible and existing["support"] + 1 >= 2)
            else:
                emb = await self._embed(text)
                self.store.add_lesson(
                    domain=domain, intent=intent, scope="cross_run", kind=kind, trigger_key="",
                    text=text, text_hash=h, source="judge", status="candidate",
                    confidence=0.6, source_run_id=run_id, embedding=emb)
        try:
            self.store.prune_lessons(domain, intent, _MAX_LESSONS_PER_KEY)
        except Exception:
            pass

    async def _maybe_induce_skill(self, domain, intent, record, verdict, score):
        # Never overwrite a human-authored skill.
        existing = self.store.get_skill_index(intent)
        if existing and existing.get("auto") == 0:
            return
        if existing and score <= existing.get("best_score", 0):
            return  # incumbent auto-skill is at least as good
        if not self.llm:
            return
        try:
            steps = await self._distill_skill(record, verdict)
            if not steps:
                return
            title = f"{intent} (auto)"
            description = (verdict.get("review", "") or f"Auto-induced from a successful {intent} run.")[:200]
            path = await self.skills.save(title, description, steps)
            signal = self._success_signal(domain, intent)
            emb = await self._embed(f"{title} {description}")
            self.store.upsert_skill_index(
                slug=_slug(title), name=title, description=description, domain=domain,
                intent=intent, auto=1, status="candidate", success_signal=signal,
                checksum=_text_hash(steps), best_score=score, embedding=emb)
            self.logger(f"[Memory] induced skill '{title}' -> {path}")
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] skill induction failed: {e}")

    async def _distill_skill(self, record: RunRecord, verdict: dict) -> str:
        trajectory = _scrub("\n".join(record.trajectory[-120:]))
        msgs = [
            {"role": "system", "content":
             "You distill a successful browser-agent run into a reusable, generalized SKILL. "
             "Output ONLY markdown steps (a '### 1. ...' numbered list). Keep exact tool names, "
             "durable CSS selectors, and URLs. GENERALIZE away the specific problem/answer/data "
             "(use placeholders). Never include passwords, emails, or tokens. Include a final "
             "verification step. Be concise."},
            {"role": "user", "content":
             f"Task: {record.task}\nWhat worked: {verdict.get('what_worked')}\n\n"
             f"Action trajectory:\n{trajectory}"},
        ]
        return (await self.llm.complete(msgs, temperature=0.2, max_tokens=900)).strip()

    # --- reflexion (called by the runner between attempts) ----------------
    async def reflect(self, record: RunRecord, verdict: dict) -> str:
        try:
            domain = record.domains_visited[-1] if record.domains_visited else ""
            intent = record.task_category or ""
            trajectory = _scrub("\n".join(record.trajectory[-60:]))
            msgs = [
                {"role": "system", "content":
                 "You are the agent reflecting on a FAILED attempt. In 1-2 sentences, state the single "
                 "most important concrete thing to do differently next time. Be specific and actionable."},
                {"role": "user", "content":
                 f"Task: {record.task}\nWhy it failed: {verdict.get('what_failed')}\n"
                 f"Judge: {verdict.get('review')}\n\nTrajectory:\n{trajectory}"},
            ]
            text = _scrub((await self.llm.complete(msgs, temperature=0.3, max_tokens=160)).strip())[:200]
            if text:
                # Persist as a candidate lesson (quarantined) + a reflection note, so the
                # correction can cross the run boundary once a later run confirms it.
                h = _text_hash(f"{intent}:reflect:{text}")
                if not self.store.lesson_by_hash(h):
                    self.store.add_lesson(
                        domain=domain, intent=intent, scope="within_run", kind="correction",
                        trigger_key="", text=text, text_hash=h, source="reflexion",
                        status="candidate", confidence=0.4, source_run_id=record.session_id,
                        embedding=await self._embed(text))
                self.store.add_reflection(domain, intent, text, record.session_id)
            return text
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] reflect failed: {e}")
            return ""
