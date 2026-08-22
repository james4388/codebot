"""SQLite persistence for the memory tiers (stdlib only, WAL).

Tiers (per the design panel synthesis):
* ``runs``           — episodic ledger, one row per finished run. ``agent_success``
                       is stored but NEVER gates a write; ``verified`` (independent,
                       no-LLM check) and ``judge_score`` do.
* ``lessons``        — semantic corrections keyed (domain, intent), with a
                       candidate→active quarantine so an unconfirmed (possibly
                       hallucinated) lesson can never reach the plan-time prompt.
* ``reflections``    — Reflexion notes (verbal self-critique).
* ``selector_stats`` — durable-selector reliability per (domain, tool, selector).
* ``skills_index``   — metadata/embeddings for SKILL.md files (disk stays canonical).
* ``macros``         — recorded deterministic recipes for recurring jobs (fast-path).

Embeddings are stored inline as JSON (``embedding`` columns) so retrieval never
re-embeds the corpus and never blocks on the /embeddings endpoint.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, task TEXT, task_category TEXT, domain TEXT, intent TEXT,
    agent_success INTEGER, judge_score INTEGER, judge_verdict TEXT,
    hallucination INTEGER DEFAULT 0, verified INTEGER DEFAULT 0,
    turns INTEGER, tool_calls INTEGER, errors INTEGER, interventions INTEGER,
    output_tokens INTEGER, duration REAL, summary TEXT, created_at REAL, embedding TEXT,
    trajectory TEXT, skill_slug TEXT DEFAULT '', skill_version INTEGER DEFAULT 0, cost REAL
);
CREATE INDEX IF NOT EXISTS idx_runs_key ON runs(domain, intent);
-- NOTE: the index on (skill_slug, skill_version) is created in _migrate(), AFTER those
-- columns are guaranteed to exist (an old DB's runs table won't have them at this point).

CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT DEFAULT '', intent TEXT DEFAULT '', scope TEXT DEFAULT 'cross_run',
    kind TEXT DEFAULT 'tip', trigger_key TEXT DEFAULT '', text TEXT, text_hash TEXT UNIQUE,
    source TEXT, status TEXT DEFAULT 'candidate', confidence REAL DEFAULT 0.5,
    support INTEGER DEFAULT 1, contradictions INTEGER DEFAULT 0,
    uses INTEGER DEFAULT 0, source_run_id TEXT, created_at REAL, last_used REAL, embedding TEXT
);
CREATE INDEX IF NOT EXISTS idx_lessons_key ON lessons(domain, intent, status);

CREATE TABLE IF NOT EXISTS reflections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT, intent TEXT, text TEXT, source_run_id TEXT, created_at REAL
);

CREATE TABLE IF NOT EXISTS selector_stats (
    domain TEXT, tool TEXT, selector TEXT,
    success INTEGER DEFAULT 0, fail INTEGER DEFAULT 0, last_used REAL,
    PRIMARY KEY (domain, tool, selector)
);

CREATE TABLE IF NOT EXISTS skills_index (
    slug TEXT PRIMARY KEY, name TEXT, description TEXT,
    domain TEXT DEFAULT '', intent TEXT DEFAULT '', auto INTEGER DEFAULT 1,
    status TEXT DEFAULT 'candidate', success_signal TEXT, checksum TEXT,
    best_score INTEGER DEFAULT 0, uses INTEGER DEFAULT 0, embedding TEXT, updated_at REAL,
    version INTEGER DEFAULT 1, qa_criteria TEXT
);

-- Per-version history for auto-induced skills: A/B metrics + rollback provenance.
CREATE TABLE IF NOT EXISTS skill_versions (
    slug TEXT, version INTEGER, checksum TEXT, body_path TEXT,
    source_run_ids TEXT, sample_size INTEGER DEFAULT 0,
    avg_score REAL DEFAULT 0, avg_cost REAL DEFAULT 0,
    status TEXT DEFAULT 'candidate', notes TEXT DEFAULT '',
    created_at REAL, updated_at REAL,
    PRIMARY KEY (slug, version)
);

CREATE TABLE IF NOT EXISTS macros (
    domain TEXT, intent TEXT, steps TEXT, success_signal TEXT,
    status TEXT DEFAULT 'candidate', success_count INTEGER DEFAULT 0, fail_count INTEGER DEFAULT 0,
    source_run_id TEXT, created_at REAL, updated_at REAL,
    PRIMARY KEY (domain, intent)
);
"""


class Store:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=3000")
        self.conn.executescript(_SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Idempotently add columns/tables introduced after a DB was first created.

        ``CREATE TABLE IF NOT EXISTS`` never alters an existing table, so a DB made by an
        older version is missing the newer columns — add them here (safe to run every start).
        """
        def col_names(table: str) -> set[str]:
            return {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}

        run_cols = col_names("runs")
        for col, ddl in (("trajectory", "TEXT"), ("skill_slug", "TEXT DEFAULT ''"),
                         ("skill_version", "INTEGER DEFAULT 0"), ("cost", "REAL")):
            if col not in run_cols:
                self.conn.execute(f"ALTER TABLE runs ADD COLUMN {col} {ddl}")
        skill_cols = col_names("skills_index")
        if "version" not in skill_cols:
            self.conn.execute("ALTER TABLE skills_index ADD COLUMN version INTEGER DEFAULT 1")
        if "qa_criteria" not in skill_cols:
            self.conn.execute("ALTER TABLE skills_index ADD COLUMN qa_criteria TEXT")
        # Safe now that skill_slug/skill_version are guaranteed to exist on runs.
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_skill ON runs(skill_slug, skill_version)")
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    # --- runs (episodic) ---------------------------------------------------
    def has_run(self, run_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is not None

    def add_run(self, **k) -> None:
        k["embedding"] = json.dumps(k.get("embedding"))
        cols = ",".join(k.keys())
        qs = ",".join("?" * len(k))
        self.conn.execute(f"INSERT OR REPLACE INTO runs ({cols}) VALUES ({qs})", tuple(k.values()))
        self.conn.commit()

    def best_episode(self, domain: str, intent: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM runs WHERE domain=? AND intent=? AND verified=1 "
            "ORDER BY judge_score DESC, tool_calls ASC LIMIT 1", (domain, intent)).fetchone()
        return dict(row) if row else None

    def verified_run_count(self, domain: str, intent: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) c FROM runs WHERE domain=? AND intent=? AND verified=1",
            (domain, intent)).fetchone()
        return row["c"] if row else 0

    def verified_count_for_intent(self, intent: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) c FROM runs WHERE intent=? AND verified=1", (intent,)).fetchone()
        return row["c"] if row else 0

    def best_cost_for_intent(self, intent: str) -> float | None:
        """Lowest cost among verified runs of this intent (the bar a new run must beat)."""
        row = self.conn.execute(
            "SELECT MIN(cost) c FROM runs WHERE intent=? AND verified=1 AND cost IS NOT NULL",
            (intent,)).fetchone()
        return row["c"] if row and row["c"] is not None else None

    def recent_runs(self, intent: str, limit: int = 20, verified_only: bool = False) -> list[dict]:
        """Newest-first runs for an intent (with trajectory + cost) — the reflection corpus."""
        q = "SELECT * FROM runs WHERE intent=?"
        if verified_only:
            q += " AND verified=1"
        q += " ORDER BY created_at DESC LIMIT ?"
        return [dict(r) for r in self.conn.execute(q, (intent, limit)).fetchall()]

    def runs_for_skill(self, slug: str, version: int | None = None) -> list[dict]:
        q = "SELECT * FROM runs WHERE skill_slug=?"
        args: list = [slug]
        if version is not None:
            q += " AND skill_version=?"
            args.append(version)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in self.conn.execute(q, tuple(args)).fetchall()]

    def best_run_domain(self, intent: str) -> str | None:
        """The domain of the best verified run for this intent.

        Recall runs before the first navigation (domain unknown), so we resolve the
        likely domain from history to unlock the domain-keyed selector/episode tiers.
        """
        row = self.conn.execute(
            "SELECT domain FROM runs WHERE intent=? AND verified=1 AND domain!='' "
            "ORDER BY judge_score DESC, tool_calls ASC LIMIT 1", (intent,)).fetchone()
        return row["domain"] if row else None

    # --- lessons -----------------------------------------------------------
    def lesson_by_hash(self, text_hash: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM lessons WHERE text_hash=?", (text_hash,)).fetchone()
        return dict(row) if row else None

    def add_lesson(self, **k) -> int:
        k["embedding"] = json.dumps(k.get("embedding"))
        k.setdefault("created_at", time.time())
        cols = ",".join(k.keys())
        qs = ",".join("?" * len(k))
        cur = self.conn.execute(f"INSERT INTO lessons ({cols}) VALUES ({qs})", tuple(k.values()))
        self.conn.commit()
        return cur.lastrowid

    def reinforce_lesson(self, lesson_id: int, *, promote: bool) -> None:
        self.conn.execute(
            "UPDATE lessons SET support=support+1, confidence=MIN(1.0, confidence+0.2) WHERE id=?",
            (lesson_id,))
        if promote:
            self.conn.execute("UPDATE lessons SET status='active' WHERE id=?", (lesson_id,))
        self.conn.commit()

    def contradict_lesson(self, lesson_id: int) -> None:
        self.conn.execute(
            "UPDATE lessons SET contradictions=contradictions+1, confidence=MAX(0.0, confidence-0.3) "
            "WHERE id=?", (lesson_id,))
        self.conn.commit()

    def lessons_for_key(self, domain: str, intent: str, status: str | None = None) -> list[dict]:
        # Intent is the primary key (encodes the job). Domain is a soft filter: an
        # empty query-domain (unknown at plan time, before the first navigation)
        # matches lessons for this intent regardless of the domain they were stored under.
        q = "SELECT * FROM lessons WHERE (intent=? OR intent='')"
        args: list = [intent]
        if domain:
            q += " AND (domain=? OR domain='')"
            args.append(domain)
        if status:
            q += " AND status=?"
            args.append(status)
        q += " ORDER BY confidence DESC, support DESC"
        return [dict(r) for r in self.conn.execute(q, tuple(args)).fetchall()]

    def lessons_by_trigger(self, domain: str, intent: str, trigger_key: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM lessons WHERE trigger_key=? AND (domain=? OR domain='') "
            "AND (intent=? OR intent='') ORDER BY confidence DESC",
            (trigger_key, domain, intent)).fetchall()]

    def touch_lesson(self, lesson_id: int) -> None:
        self.conn.execute("UPDATE lessons SET uses=uses+1, last_used=? WHERE id=?",
                          (time.time(), lesson_id))
        self.conn.commit()

    def prune_lessons(self, domain: str, intent: str, keep: int) -> None:
        rows = self.conn.execute(
            "SELECT id FROM lessons WHERE domain=? AND intent=? ORDER BY confidence DESC, support DESC",
            (domain, intent)).fetchall()
        stale = [(r["id"],) for r in rows[keep:]]
        if stale:
            self.conn.executemany("DELETE FROM lessons WHERE id=?", stale)
            self.conn.commit()

    # --- reflections -------------------------------------------------------
    def add_reflection(self, domain, intent, text, source_run_id) -> None:
        self.conn.execute(
            "INSERT INTO reflections (domain, intent, text, source_run_id, created_at) VALUES (?,?,?,?,?)",
            (domain, intent, text, source_run_id, time.time()))
        self.conn.commit()

    # --- selector stats ----------------------------------------------------
    def record_selector(self, domain: str, tool: str, selector: str, ok: bool) -> None:
        col = "success" if ok else "fail"
        self.conn.execute(
            f"INSERT INTO selector_stats (domain, tool, selector, {col}, last_used) VALUES (?,?,?,1,?) "
            f"ON CONFLICT(domain, tool, selector) DO UPDATE SET {col}={col}+1, last_used=?",
            (domain, tool, selector, time.time(), time.time()))
        self.conn.commit()

    def best_selectors(self, domain: str, limit: int = 6) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM selector_stats WHERE domain=? AND success>fail "
            "ORDER BY success DESC, last_used DESC LIMIT ?", (domain, limit)).fetchall()]

    def tool_reliability(self, domain: str, limit: int = 8) -> list[dict]:
        """Per-tool hit rate on a domain (aggregate over selectors) — 'which approach works'."""
        return [dict(r) for r in self.conn.execute(
            "SELECT tool, SUM(success) AS success, SUM(fail) AS fail FROM selector_stats "
            "WHERE domain=? GROUP BY tool ORDER BY success DESC LIMIT ?", (domain, limit)).fetchall()]

    # --- skills index ------------------------------------------------------
    def get_skill_index(self, slug: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM skills_index WHERE slug=?", (slug,)).fetchone()
        return dict(row) if row else None

    def all_skills_index(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM skills_index").fetchall()]

    def upsert_skill_index(self, **k) -> None:
        k["embedding"] = json.dumps(k.get("embedding"))
        k.setdefault("updated_at", time.time())
        cols = ",".join(k.keys())
        qs = ",".join("?" * len(k))
        updates = ",".join(f"{c}=excluded.{c}" for c in k if c != "slug")
        self.conn.execute(
            f"INSERT INTO skills_index ({cols}) VALUES ({qs}) "
            f"ON CONFLICT(slug) DO UPDATE SET {updates}", tuple(k.values()))
        self.conn.commit()

    # --- skill versions (A/B history + rollback) ---------------------------
    def add_skill_version(self, slug, version, checksum, body_path, source_run_ids,
                          status="candidate", notes="") -> None:
        now = time.time()
        self.conn.execute(
            "INSERT OR REPLACE INTO skill_versions (slug, version, checksum, body_path, source_run_ids, "
            "sample_size, avg_score, avg_cost, status, notes, created_at, updated_at) "
            "VALUES (?,?,?,?,?,0,0,0,?,?,?,?)",
            (slug, version, checksum, body_path, json.dumps(source_run_ids), status, notes, now, now))
        self.conn.commit()

    def skill_versions_for(self, slug: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM skill_versions WHERE slug=? ORDER BY version", (slug,)).fetchall()]

    def get_skill_version(self, slug: str, version: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM skill_versions WHERE slug=? AND version=?", (slug, version)).fetchone()
        return dict(row) if row else None

    def next_skill_version(self, slug: str) -> int:
        row = self.conn.execute("SELECT MAX(version) m FROM skill_versions WHERE slug=?", (slug,)).fetchone()
        return (row["m"] or 0) + 1

    def active_skill_version(self, slug: str) -> int | None:
        row = self.conn.execute(
            "SELECT version FROM skill_versions WHERE slug=? AND status='active' "
            "ORDER BY version DESC LIMIT 1", (slug,)).fetchone()
        return row["version"] if row else None

    def set_active_version(self, slug: str, version: int, note: str = "") -> None:
        """Flip the active version: demote the prior active to retired, promote this one."""
        now = time.time()
        self.conn.execute("UPDATE skill_versions SET status='retired', updated_at=? "
                          "WHERE slug=? AND status='active' AND version!=?", (now, slug, version))
        self.conn.execute("UPDATE skill_versions SET status='active', notes=?, updated_at=? "
                          "WHERE slug=? AND version=?", (note, now, slug, version))
        self.conn.execute("UPDATE skills_index SET version=?, updated_at=? WHERE slug=?", (version, now, slug))
        self.conn.commit()

    def update_version_metrics(self, slug: str, version: int) -> dict:
        """Recompute a version's A/B metrics.

        Prefer runs that actually *loaded* this version. A freshly-distilled candidate has none
        yet, so fall back to the runs it was distilled from (``source_run_ids``) — that trace is
        exactly what the version encodes, so its cost/score is a fair proxy until live runs arrive.
        """
        row = self.conn.execute(
            "SELECT COUNT(*) n, AVG(judge_score) s, AVG(cost) c FROM runs "
            "WHERE skill_slug=? AND skill_version=?", (slug, version)).fetchone()
        n, s, c = (row["n"] or 0), (row["s"] or 0.0), (row["c"] or 0.0)
        if n == 0:
            v = self.get_skill_version(slug, version)
            ids = json.loads(v["source_run_ids"] or "[]") if v and v.get("source_run_ids") else []
            if ids:
                qs = ",".join("?" * len(ids))
                r2 = self.conn.execute(
                    f"SELECT COUNT(*) n, AVG(judge_score) s, AVG(cost) c FROM runs WHERE run_id IN ({qs})",
                    tuple(ids)).fetchone()
                n, s, c = (r2["n"] or 0), (r2["s"] or 0.0), (r2["c"] or 0.0)
        self.conn.execute("UPDATE skill_versions SET sample_size=?, avg_score=?, avg_cost=?, updated_at=? "
                          "WHERE slug=? AND version=?", (n, s, c, time.time(), slug, version))
        self.conn.commit()
        return {"n": n, "avg_score": s, "avg_cost": c}

    def set_skill_signal(self, slug: str, signal: str | None) -> None:
        self.conn.execute("UPDATE skills_index SET success_signal=?, updated_at=? WHERE slug=?",
                          (signal, time.time(), slug))
        self.conn.commit()

    def update_skill_index_active(self, slug: str, status: str, version: int, checksum: str) -> None:
        self.conn.execute(
            "UPDATE skills_index SET status=?, version=?, checksum=?, updated_at=? WHERE slug=?",
            (status, version, checksum, time.time(), slug))
        self.conn.commit()

    def intents_with_verified_runs(self, min_count: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT intent, COUNT(*) c FROM runs WHERE verified=1 AND intent!='' "
            "GROUP BY intent HAVING c >= ?", (min_count,)).fetchall()
        return [r["intent"] for r in rows]

    # --- macros ------------------------------------------------------------
    def get_macro(self, domain: str, intent: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM macros WHERE domain=? AND intent=?",
                                (domain, intent)).fetchone()
        return dict(row) if row else None

    def upsert_macro(self, domain, intent, steps, success_signal, status, source_run_id) -> None:
        self.conn.execute(
            "INSERT INTO macros (domain, intent, steps, success_signal, status, source_run_id, "
            "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(domain, intent) DO UPDATE SET steps=excluded.steps, "
            "success_signal=excluded.success_signal, status=excluded.status, updated_at=excluded.updated_at",
            (domain, intent, json.dumps(steps), success_signal, status, source_run_id,
             time.time(), time.time()))
        self.conn.commit()
