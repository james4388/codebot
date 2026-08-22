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

# No hardcoded domain→signal map: verification is declared per-skill (frontmatter
# success_signal(s) / a ## Verification section) and, when nothing crisp is declared,
# confirmed by an independent QA verifier that inspects the live page/screenshot.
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
        self._recalled_lesson_ids: list[int] = []  # lessons injected into the in-flight run

    async def startup(self) -> None:
        """Index existing SKILL.md files (human skills => auto=0, never overwritten)."""
        try:
            import json
            for skill in await self.skills.load_all():
                slug = _slug(skill["title"])
                existing = self.store.get_skill_index(slug)
                checksum = _text_hash(skill["steps"])
                # Verification declared in the SKILL.md (frontmatter signals + ## Verification).
                signals = skill.get("success_signals") or []
                signal_json = json.dumps(signals) if signals else None
                if existing and existing.get("checksum") == checksum:
                    if existing.get("success_signal") != signal_json:
                        self.store.set_skill_signal(slug, signal_json)
                    continue
                emb = await self._embed(f"{skill['title']} {skill['description']}")
                # Skills already on disk at startup are treated as human-authored.
                self.store.upsert_skill_index(
                    slug=slug, name=skill["title"], description=skill["description"],
                    domain=skill.get("domain") or "", intent=slug,
                    auto=0 if not existing else existing.get("auto", 0),
                    status="active", success_signal=signal_json,
                    qa_criteria=skill.get("verification") or "", checksum=checksum, embedding=emb)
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
        index = {r["slug"]: r for r in self.store.all_skills_index()}
        for s in skills:
            row = index.get(_slug(s["title"]))
            if row and row.get("auto") == 0:
                tag = "[human]"                      # battle-tested, author-written — trust it
            elif row:
                tag = f"(auto·v{row.get('version', 1)}·{row.get('status', 'candidate')})"
            else:
                tag = "[human]" if s.get("origin", "human") == "human" else "(auto)"
            lines.append(f"- {s['title']} {tag}: {s['description']}")
        return "\n".join(lines)

    async def get_skill(self, title: str) -> str:
        return await self.skills.get_details(title)

    def resolve_skill_ref(self, title: str) -> tuple[str, int]:
        """Map a loaded skill title to its (slug, active-version) for run provenance."""
        slug = _slug(title)
        idx = self.store.get_skill_index(slug)
        version = int(idx.get("version", 1) or 1) if idx else 1
        return slug, version

    def resolve_intent(self, loaded_skill, judge_label) -> str | None:
        """Pick a STABLE intent bucket so re-worded tasks share learning.

        Priority: the skill the agent actually loaded (strongest signal) > the judge's canonical
        ``intent_label`` > None (caller falls back to classifying the raw task). Auto-skill slugs
        (``X-auto``) resolve to their base intent ``X`` so human/auto learning stays unified.
        """
        if loaded_skill:
            slug = loaded_skill[0] if isinstance(loaded_skill, (tuple, list)) else loaded_skill
            if slug:
                idx = self.store.get_skill_index(slug)
                if idx and idx.get("intent"):
                    return idx["intent"]
                return slug
        if judge_label:
            s = _slug(str(judge_label))
            if s and s != "task":
                return s
        return None

    # --- run cost (the 'which approach is cheaper' metric) ----------------
    @staticmethod
    def _run_cost(rec) -> float:
        """A single scalar: lower is better at equal success. Accepts a RunRecord or a runs row."""
        def g(*names, default=0):
            for n in names:
                v = rec.get(n) if isinstance(rec, dict) else getattr(rec, n, None)
                if v is not None:
                    return v
            return default
        tool_calls = g("tool_calls", default=0)
        errors = g("errors_encountered", "errors", default=0)
        interventions = g("human_interventions", "interventions", default=0)
        tokens = g("total_output_tokens", "output_tokens", default=0)
        return float(tool_calls) + 2.0 * float(errors) + float(interventions) + float(tokens) / 1000.0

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
        # Recall runs before the first navigation, so the query-domain is empty. Resolve the
        # likely domain from history to unlock the domain-keyed selector/episode/macro tiers.
        if not domain:
            domain = self.store.best_run_domain(intent) or ""
        qv = await self._embed(task)
        sections: list[str] = []
        self._recalled_lesson_ids = []  # reset per recall; consumed by the write path (evidence)

        # 1) Active lessons only (candidates are quarantined out of plan-time context).
        active = self.store.lessons_for_key(domain, intent, status="active")
        top = await self._rank(qv, active, cfg.recall_max_lessons)
        if top:
            lines = ["KNOWN PITFALLS / TIPS FOR THIS TASK (learned from past runs):"]
            for l in top:
                lines.append(f"- {l['text'][:160]}")
                self.store.touch_lesson(l["id"])
                self._recalled_lesson_ids.append(l["id"])
            sections.append("\n".join(lines))

        # 2) Selector reliability — hard, metric-based (no LLM), highest-trust recall.
        if domain:
            sels = self.store.best_selectors(domain, cfg.recall_max_selectors)
            if sels:
                lines = [f"SELECTORS THAT WORKED ON {domain} (prefer these, they clicked before):"]
                for s in sels:
                    lines.append(f"- {s['tool']} → {s['selector']} ({s['success']}x)")
                sections.append("\n".join(lines))

        # 3) Episode anchor — feasibility/cost signal, one line, no trajectory.
        ep = self.store.best_episode(domain, intent) if domain else None
        if ep:
            sections.append(f"Prior verified success on this task: {ep['tool_calls']} tool calls, "
                            f"judge score {ep['judge_score']}/10.")

        # 4) Fast-path pointer to an induced skill/macro (referenced, never inlined).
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
    @staticmethod
    def _parse_signals(raw) -> list[str]:
        """A skills_index success_signal cell holds a JSON list (or a legacy plain string)."""
        if not raw:
            return []
        if isinstance(raw, (list, tuple)):
            return [str(s).strip() for s in raw if str(s).strip()]
        s = str(raw).strip()
        if s.startswith("["):
            try:
                import json
                v = json.loads(s)
                if isinstance(v, list):
                    return [str(x).strip() for x in v if str(x).strip()]
            except Exception:
                pass
        return [s] if s else []

    def _success_signals(self, domain: str, intent: str) -> list[str]:
        """Signals declared by the intent's skill AND by any skill scoped to this domain.

        Fully generic — no hardcoded domains. A skill opts into domain-wide verification by
        declaring ``domain:`` + ``success_signal(s)`` (that's how leetcode's "accepted" is set now).
        """
        out, seen = [], set()

        def add(raw):
            for sig in self._parse_signals(raw):
                k = sig.lower()
                if k not in seen:
                    seen.add(k)
                    out.append(sig)

        idx = self.store.get_skill_index(intent)
        if idx:
            add(idx.get("success_signal"))
        if domain:
            for row in self.store.all_skills_index():
                dom = (row.get("domain") or "").strip().lower()
                if dom and (domain == dom or domain.endswith("." + dom)):
                    add(row.get("success_signal"))
        return out

    def _signals_json(self, domain: str, intent: str) -> str | None:
        import json
        sigs = self._success_signals(domain, intent)
        return json.dumps(sigs) if sigs else None

    async def verify_success(self, domain: str, intent: str, verify_text: str,
                             current_url: str, screenshot: bytes | None = None):
        """Independently confirm success — the agent's own finish_task claim is never trusted.

        Ladder: (1) a declared signal matched against the live page/URL — deterministic, no LLM;
        (2) if none is declared, an independent QA verifier reads the live page (and screenshot,
        "pic or it didn't happen") against the skill's ## Verification criteria. Returns
        (True/False, method), or (None, ...) when nothing can judge — caller uses a stricter bar.
        """
        signals = self._success_signals(domain, intent)
        if signals:
            hay = f"{verify_text}\n{current_url}".lower()
            hit = next((s for s in signals if s.lower() in hay), None)
            return (hit is not None), (f"signal:{hit}" if hit else "signals-absent")

        if self.config.qa_verify and self.llm:
            idx = self.store.get_skill_index(intent)
            criteria = (idx.get("qa_criteria") if idx else "") or ""
            passed = await self._qa_verify(intent, criteria, verify_text, current_url, screenshot)
            if passed is not None:
                return passed, ("qa-visual" if screenshot else "qa-text")
        return None, "no-signal"

    async def _qa_verify(self, intent, criteria, verify_text, current_url, screenshot):
        """One independent LLM call: does the LIVE page prove the task really succeeded?"""
        try:
            criteria_txt = criteria.strip() or f"The task '{intent}' is clearly completed/confirmed on the page."
            user_text = (f"SUCCESS CRITERIA:\n{criteria_txt}\n\nURL: {current_url}\n\n"
                         f"ACTUAL FINAL PAGE TEXT (ground truth, not the agent's claim):\n"
                         f"{_scrub(verify_text or '')[:4000]}")
            content = [{"type": "text", "text": user_text}]
            if screenshot:
                import base64
                b64 = base64.b64encode(screenshot).decode()
                content.append({"type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            msgs = [
                {"role": "system", "content":
                 "You are an INDEPENDENT QA verifier. Decide ONLY from the provided page text"
                 " and screenshot (never assume) whether the task genuinely succeeded. Be"
                 " skeptical: if completion is not clearly shown, it did NOT pass. Reply strict"
                 ' JSON: {"passed": true|false, "reason": "<short>"}.'},
                {"role": "user", "content": content},
            ]
            verdict = await self.llm.complete_json(msgs, temperature=0.0)
            if isinstance(verdict, dict) and "passed" in verdict:
                return bool(verdict["passed"])
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] QA verify failed (treated as unknown): {e}")
        return None

    # --- write path -------------------------------------------------------
    async def on_run_finished(self, record: RunRecord, verdict: dict, verify_text: str = "",
                              current_url: str = "", verify_shot: bytes | None = None) -> None:
        try:
            await self._on_run_finished(record, verdict, verify_text, current_url, verify_shot)
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] write path failed (ignored): {e}")

    async def _on_run_finished(self, record, verdict, verify_text, current_url, verify_shot=None):
        if self.store.has_run(record.session_id):
            return  # idempotent: never double-apply a run's side effects

        domain = record.domains_visited[-1] if record.domains_visited else ""
        intent = record.task_category or await self.classify_task(record.task)
        score = int(verdict.get("score", 0) or 0)
        hallucination = bool(verdict.get("hallucination"))
        judge_pass = bool(verdict.get("passed"))
        judge_available = bool(verdict.get("available", True))

        verified, method = await self.verify_success(domain, intent, verify_text, current_url, verify_shot)
        # Snapshot the bar BEFORE this run is inserted, so we can tell if it improved on history.
        prior_best_cost = self.store.best_cost_for_intent(intent)
        this_cost = self._run_cost(record)

        # Trust gate — the single guard on every positive durable write.
        judge_ok = judge_pass and score >= 7 and not hallucination
        if verified is True:
            # The independent verifier already confirmed real success from the live page/screenshot,
            # so a judge that couldn't produce a parseable verdict must NOT veto learning from it.
            eligible = judge_ok or not judge_available
        elif verified is None:  # visual/unverifiable task -> stricter judge-only bar
            eligible = judge_pass and score >= 8 and not hallucination
        else:  # a signal was registered but is absent from the live page -> reject
            eligible = False

        # 1) episodic ledger row (agent_success stored, never gates). The full trajectory is
        #    persisted here (canonical format) so cross-run consolidation can read it later.
        self.store.add_run(
            run_id=record.session_id, task=record.task, task_category=intent, domain=domain,
            intent=intent, agent_success=int(record.success), judge_score=score,
            judge_verdict=verdict.get("review", "")[:200], hallucination=int(hallucination),
            verified=int(verified is True), turns=record.turns, tool_calls=record.tool_calls,
            errors=record.errors_encountered, interventions=record.human_interventions,
            output_tokens=record.total_output_tokens, duration=record.duration_seconds,
            summary=record.summary[:500], created_at=time.time(),
            trajectory="\n".join(record.trajectory[-160:])[:12000],
            skill_slug=record.skill_slug, skill_version=record.skill_version,
            cost=self._run_cost(record), embedding=await self._embed(record.task))

        # 2) lessons (failures are recorded too — richest source of corrections)
        await self._write_lessons(domain, intent, verdict, record.session_id, eligible)

        # 2b) evidence-weighted feedback on the lessons this run actually USED. Recall injects
        #     only active lessons, so this reinforces the ones that helped a cheap verified win
        #     and erodes confidence in ones present during a genuine failure — measured, not counted.
        self._reweight_recalled_lessons(eligible, this_cost, prior_best_cost, score, record.success)

        # 3) skill induction — only on a verifier-confirmed, high-quality run
        if eligible and verified is True:
            await self._maybe_induce_skill(domain, intent, record, verdict, score)

        gate = f"eligible={eligible}, verified={verified} [{method}], score={score}, judge_available={judge_available}"
        if eligible and verified is True and not judge_available:
            gate += " (verifier overrode an unavailable judge)"
        self.logger(f"[Memory] run stored ({gate}, intent='{intent}', cost={this_cost:.1f}).")

    def _reweight_recalled_lessons(self, eligible, this_cost, prior_best_cost, score, success):
        recalled = list(getattr(self, "_recalled_lesson_ids", []))
        if not recalled:
            return
        cheap_win = eligible and (prior_best_cost is None or this_cost <= prior_best_cost)
        failed = (not success) or score < 5
        for lid in recalled:
            try:
                if cheap_win:
                    self.store.reinforce_lesson(lid, promote=True)   # it helped a cheap, verified win
                elif failed:
                    self.store.contradict_lesson(lid)                # present during a real failure
            except Exception:
                pass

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
        """Distill this run into a *candidate version* of the intent's auto-skill.

        A separate ``{intent}-auto`` skill (never the human one) accumulates versions; a
        version only becomes the active/loaded body via consolidate()'s A/B check across
        several runs — never on the strength of a single run.
        """
        if not self.llm:
            return
        auto_slug = f"{_slug(intent)}-auto"
        idx = self.store.get_skill_index(auto_slug)
        if idx and idx.get("auto") == 0:
            return  # defensive: never overwrite a human-authored skill
        if self.store.skill_versions_for(auto_slug):
            return  # v1 already bootstrapped; consolidate() evolves later versions across runs
        try:
            steps = await self._distill_skill(record, verdict)
            if not steps:
                return
            checksum = _text_hash(steps)
            title = f"{intent} (auto)"
            description = (verdict.get("review", "") or f"Auto-induced from a successful {intent} run.")[:200]
            version = self.store.next_skill_version(auto_slug)
            body_path = await self.skills.save_version(auto_slug, title, description, steps, version)
            self.store.add_skill_version(
                auto_slug, version, checksum, body_path, [record.session_id], status="candidate",
                notes=f"induced from {record.session_id} (score {score}, cost {self._run_cost(record):.1f})")

            if self.store.active_skill_version(auto_slug) is None:
                # First version: nothing to A/B against yet, so make it the loadable body now.
                await self.skills.activate_version(auto_slug, version)
                self.store.set_active_version(auto_slug, version, note="first induced version")
                emb = await self._embed(f"{title} {description}")
                self.store.upsert_skill_index(
                    slug=auto_slug, name=title, description=description, domain=domain, intent=intent,
                    auto=1, status="candidate", success_signal=self._signals_json(domain, intent),
                    checksum=checksum, best_score=score, version=version, embedding=emb)
            self.logger(f"[Memory] induced skill '{title}' v{version} (candidate) -> {body_path}")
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

    # --- offline consolidation (cross-run reflection: A/B + rollback) ------
    async def consolidate(self, intent: str | None = None) -> dict:
        """Look back over MANY runs of an intent, distill a candidate skill version, and
        promote/roll back the active version on measured evidence (never on one run).

        Runs offline (``--reflect``) or at the run-count milestone. All-wrapped so a failure
        here never affects a live run.
        """
        try:
            intents = [intent] if intent else self.store.intents_with_verified_runs(
                self.config.consolidate_min_runs)
            report = {}
            for it in intents:
                report[it] = await self._consolidate_intent(it)
            return report or {"note": "no intents ready for consolidation"}
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] consolidate failed: {e}")
            return {"error": str(e)}

    async def _consolidate_intent(self, intent: str) -> dict:
        domain = self.store.best_run_domain(intent) or ""
        auto_slug = f"{_slug(intent)}-auto"
        idx = self.store.get_skill_index(auto_slug)
        if idx and idx.get("auto") == 0:
            return {"skipped": "human skill"}
        result: dict = {"auto_slug": auto_slug, "actions": []}

        # 1) distill a fresh candidate version from multiple winners/losers
        new_v = await self._distill_candidate_version(intent, domain, auto_slug)
        if new_v:
            result["actions"].append(f"induced candidate v{new_v}")

        # 2) refresh every version's A/B metrics (usage runs, else source-run proxy)
        versions = self.store.skill_versions_for(auto_slug)
        for v in versions:
            self.store.update_version_metrics(auto_slug, v["version"])
        versions = self.store.skill_versions_for(auto_slug)
        if not versions:
            return result

        # 3) decide the active version (covers both promotion and rollback)
        decision = self._decide_active_version(auto_slug, versions)
        if decision:
            action, target_v, note = decision
            await self.skills.activate_version(auto_slug, target_v)
            self.store.set_active_version(auto_slug, target_v, note=note)
            ck = self.store.get_skill_version(auto_slug, target_v)["checksum"]
            self.store.update_skill_index_active(auto_slug, "active", target_v, ck)
            self._write_macro_fastpath(domain, intent, auto_slug, target_v)
            result["actions"].append(f"{action}: active -> v{target_v} ({note})")
        result["versions"] = [
            {"v": v["version"], "status": v["status"], "n": v["sample_size"],
             "avg_cost": round(v["avg_cost"], 1), "avg_score": round(v["avg_score"], 1)}
            for v in self.store.skill_versions_for(auto_slug)]
        return result

    def _decide_active_version(self, auto_slug: str, versions: list[dict]):
        """Return (action, version, note) to flip the active body, or None to keep it.

        The same rule serves promotion (a cheaper new candidate) and rollback (a cheaper
        prior version once the active one regresses): pick the lowest-cost version that has
        proven itself over >= skill_promote_min_runs and beats the incumbent by the margin.
        """
        cfg = self.config
        by_v = {v["version"]: v for v in versions}
        active_v = self.store.active_skill_version(auto_slug)
        eligible = [v for v in versions if (v["sample_size"] or 0) >= cfg.skill_promote_min_runs]
        if not eligible:
            return None
        best = min(eligible, key=lambda v: (v["avg_cost"], -v["avg_score"]))
        if active_v is None:
            return ("promote", best["version"],
                    f"first proven version (cost {best['avg_cost']:.1f}, n={best['sample_size']})")
        if best["version"] == active_v:
            return None
        active = by_v.get(active_v)
        active_cost = active["avg_cost"] if active and (active["sample_size"] or 0) > 0 else None
        if active_cost is not None and best["avg_score"] + 0.5 < active["avg_score"]:
            return None  # cheaper but meaningfully lower quality — don't switch
        if active_cost is None or best["avg_cost"] <= active_cost * (1 - cfg.skill_rollback_margin):
            action = "rollback" if best["version"] < active_v else "promote"
            base = f"{active_cost:.1f}" if active_cost is not None else "no metrics"
            note = f"v{best['version']} cost {best['avg_cost']:.1f} (n={best['sample_size']}) beats v{active_v} {base}"
            return (action, best["version"], note)
        return None

    async def _distill_candidate_version(self, intent: str, domain: str, auto_slug: str):
        if not self.llm:
            return None
        winners = self.store.recent_runs(intent, limit=12, verified_only=True)
        if not winners:
            return None
        losers = [r for r in self.store.recent_runs(intent, limit=12) if not r["verified"]][:3]
        tool_rel = self.store.tool_reliability(domain) if domain else []
        fail_tally = self._failure_tally(losers + winners)
        # MAP step: long traces are summarized (head+tail) into short recipes before the final
        # REDUCE (distill) call, so a 100-slide run can't blow the small model's context window.
        self._map_calls_left = self.config.consolidate_max_map_calls
        win_traces = [(r, await self._condense_trace(_scrub(r.get("trajectory") or ""))) for r in winners[:4]]
        lose_traces = [(r, await self._condense_trace(_scrub(r.get("trajectory") or ""))) for r in losers]
        steps = await self._distill_skill_from_runs(intent, win_traces, lose_traces, tool_rel, fail_tally)
        if not steps:
            return None
        checksum = _text_hash(steps)
        if any(v["checksum"] == checksum for v in self.store.skill_versions_for(auto_slug)):
            return None  # identical to a version we already have
        title = f"{intent} (auto)"
        description = f"Consolidated from {len(winners)} verified runs of {intent}."
        version = self.store.next_skill_version(auto_slug)
        body_path = await self.skills.save_version(auto_slug, title, description, steps, version)
        self.store.add_skill_version(
            auto_slug, version, checksum, body_path, [r["run_id"] for r in winners[:4]],
            status="candidate", notes="consolidated from multiple runs")
        if self.store.active_skill_version(auto_slug) is None:
            # No incumbent to A/B against — make this the loadable body immediately.
            await self.skills.activate_version(auto_slug, version)
            self.store.set_active_version(auto_slug, version, note="first consolidated version")
            emb = await self._embed(f"{title} {description}")
            if self.store.get_skill_index(auto_slug) is None:
                self.store.upsert_skill_index(
                    slug=auto_slug, name=title, description=description, domain=domain, intent=intent,
                    auto=1, status="candidate", success_signal=self._signals_json(domain, intent),
                    checksum=checksum, best_score=0, version=version, embedding=emb)
            else:
                self.store.update_skill_index_active(auto_slug, "candidate", version, checksum)
        return version

    @staticmethod
    def _failure_tally(rows):
        from collections import Counter
        c: Counter = Counter()
        for r in rows:
            for line in (r.get("trajectory") or "").splitlines():
                if "-> ERROR" in line:
                    c[line.strip()[:80]] += 1
        return c.most_common(5)

    async def _condense_trace(self, traj: str) -> str:
        """MAP step of the reflection: compress ONE over-budget trajectory into a short recipe.

        Keeps the head AND tail (the repetitive middle of a long run is the least informative,
        and head-only truncation drops the completion/verification at the very end). Bounded:
        one LLM call per long trace, capped globally by ``consolidate_max_map_calls``; falls
        back to a no-LLM head+tail slice when the cap is hit.
        """
        budget = self.config.consolidate_trace_budget
        if len(traj) <= budget:
            return traj
        head_tail = traj[:budget] + "\n…[middle elided]…\n" + traj[-budget:]
        if not self.llm or getattr(self, "_map_calls_left", 0) <= 0:
            return head_tail
        self._map_calls_left -= 1
        try:
            msgs = [
                {"role": "system", "content":
                 "Compress this browser-agent action log into 4-6 ordered bullet lines: the key "
                 "steps and the FINAL outcome/verification. Keep tool names and durable selectors. "
                 "No preamble — bullets only."},
                {"role": "user", "content": head_tail},
            ]
            s = (await self.llm.complete(msgs, temperature=0.1, max_tokens=180)).strip()
            return s or head_tail
        except Exception:
            return head_tail

    async def _distill_skill_from_runs(self, intent, win_traces, lose_traces, tool_rel, fail_tally):
        win_txt = "\n\n".join(
            f"[win cost={r.get('cost') or 0:.0f} score={r.get('judge_score') or 0}]\n{t}"
            for r, t in win_traces) or "(none)"
        lose_txt = "\n\n".join(f"[fail]\n{t}" for _, t in lose_traces) or "(none)"
        tools_txt = ", ".join(
            f"{t['tool']} {t['success']}/{(t['success'] or 0) + (t['fail'] or 0)}" for t in tool_rel) or "(n/a)"
        fails_txt = "; ".join(f"{k} x{n}" for k, n in fail_tally) or "(none)"
        msgs = [
            {"role": "system", "content":
             "You distill MULTIPLE successful runs of the SAME browser task into ONE reusable, "
             "generalized SKILL that follows the cheapest reliable path. Output ONLY markdown steps "
             "('### 1. ...'). Keep exact tool names, durable CSS selectors, URLs; generalize away "
             "specific data with placeholders; avoid the listed failure modes; end with a "
             "verification step. Never include passwords, emails, or tokens."},
            {"role": "user", "content":
             f"Task intent: {intent}\nMost reliable tools: {tools_txt}\nKnown failure modes: {fails_txt}\n\n"
             f"SUCCESSFUL runs:\n{win_txt}\n\nFAILED runs (avoid these):\n{lose_txt}"},
        ]
        return (await self.llm.complete(msgs, temperature=0.2, max_tokens=1000)).strip()

    def _write_macro_fastpath(self, domain, intent, auto_slug, version):
        try:
            self.store.upsert_macro(
                domain or "", intent, steps=[f"load_skill {auto_slug} (v{version})"],
                success_signal=self._signals_json(domain, intent), status="active",
                source_run_id="consolidate")
        except Exception:
            pass

    async def rollback(self, slug: str, version: int | None = None) -> dict:
        """Manually flip the active version back (``--rollback``). None => best-metric prior."""
        try:
            versions = self.store.skill_versions_for(slug)
            if not versions:
                return {"error": f"no versions for {slug}"}
            active = self.store.active_skill_version(slug)
            if version is None:
                priors = [v for v in versions if v["version"] != active]
                measured = [v for v in priors if (v["sample_size"] or 0) > 0] or priors
                if not measured:
                    return {"error": "no prior version to roll back to"}
                version = min(measured, key=lambda v: (v["avg_cost"] or 1e9, -v["avg_score"]))["version"]
            if self.store.get_skill_version(slug, version) is None:
                return {"error": f"{slug} has no v{version}"}
            await self.skills.activate_version(slug, version)
            self.store.set_active_version(slug, version, note="manual rollback")
            ck = self.store.get_skill_version(slug, version)["checksum"]
            self.store.update_skill_index_active(slug, "active", version, ck)
            self.logger(f"[Memory] rolled {slug} back to v{version}")
            return {"slug": slug, "active": version}
        except Exception as e:  # noqa: BLE001
            self.logger(f"[Memory] rollback failed: {e}")
            return {"error": str(e)}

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
