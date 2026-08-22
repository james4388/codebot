"""Procedural skill library — one directory per skill, each with a ``SKILL.md``.

Format is preserved exactly from the original so the two existing skills
(``leetcode-daily-optimal``, ``complete-herbalife-training``) keep working:

    ---
    name: <slug>
    description: >-
      <one-liner>
    ---
    # <Title>
    ## Steps
    ...

New in this version: skills are *induced* automatically from successful runs
(see :meth:`MemorySystem._maybe_induce_skill`) and retrieved semantically.
"""

from __future__ import annotations

import asyncio
import glob
import os
import re

import yaml

# A verify/QA section in the body can declare signals too (generic, human-readable):
#   ## Verification
#   signal: course complete
#   signal: /certificate
_VERIFY_HEADING = re.compile(r"(?im)^\s*#{2,}\s*(verification|verify|qa)\b.*$")
_NEXT_HEADING = re.compile(r"(?m)^\s*#{1,}\s+\S")
_SIGNAL_LINE = re.compile(r"(?im)^\s*[-*]?\s*signal:\s*(.+?)\s*$")


def _verification_section(content: str) -> str:
    """The raw text under a ## Verification/Verify/QA heading (criteria for the QA verifier)."""
    m = _VERIFY_HEADING.search(content)
    if not m:
        return ""
    rest = content[m.end():]
    nxt = _NEXT_HEADING.search(rest)
    return (rest[: nxt.start()] if nxt else rest).strip()


def _extract_body_signals(content: str) -> list[str]:
    """Collect ``signal:`` phrases under a ## Verification/Verify/QA heading."""
    section = _verification_section(content)
    return [s.group(1).strip().strip("'\"") for s in _SIGNAL_LINE.finditer(section)] if section else []


def _extract_verification_text(content: str) -> str:
    """Free-form criteria the independent QA verifier uses when no crisp signal is declared."""
    return _verification_section(content)[:600]


def _norm_signals(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


class SkillsManager:
    def __init__(self, skills_dir, logger=print):
        self.logger = logger
        self.skills_dir = str(skills_dir)
        os.makedirs(self.skills_dir, exist_ok=True)

    async def load_all(self) -> list[dict]:
        def _read():
            out = []
            for filepath in glob.glob(os.path.join(self.skills_dir, "*", "SKILL.md")):
                try:
                    content = open(filepath, encoding="utf-8").read()
                except Exception as e:
                    self.logger(f"[Skills] Error loading {filepath}: {e}")
                    continue
                title, description = "Untitled Skill", "No description provided."
                # Absent origin ⇒ human (the field predates auto-induction); auto skills stamp it.
                origin, version, status = "human", 1, "active"
                meta = {}
                if content.startswith("---"):
                    parts = content.split("---", 2)
                    if len(parts) >= 3:
                        try:
                            meta = yaml.safe_load(parts[1]) or {}
                            if not isinstance(meta, dict):
                                meta = {}
                            title = meta.get("name", title)
                            description = meta.get("description", description)
                            origin = meta.get("origin", origin)
                            version = meta.get("version", version)
                            status = meta.get("status", status)
                        except yaml.YAMLError as e:
                            self.logger(f"[Skills] YAML error in {filepath}: {e}")
                # Verification is declared generically (no hardcoded domains): frontmatter
                # success_signal(s) and/or `signal:` lines under a ## Verification section.
                signals = _norm_signals(meta.get("success_signal")) + \
                    _norm_signals(meta.get("success_signals")) + _extract_body_signals(content)
                domain = str(meta.get("domain") or "").strip()
                out.append({"title": title, "description": description, "steps": content,
                            "origin": origin, "version": version, "status": status,
                            "success_signals": list(dict.fromkeys(signals)), "domain": domain,
                            "verification": _extract_verification_text(content)})
            return out
        return await asyncio.to_thread(_read)

    async def get_details(self, title: str) -> str:
        for skill in await self.load_all():
            if skill["title"].lower() == title.lower():
                return skill["steps"]
        return f"Skill '{title}' not found."

    async def save(self, title: str, description: str, steps: str) -> str:
        safe = re.sub(r"[^a-z0-9]", "-", title.lower()).strip("-")
        skill_dir = os.path.join(self.skills_dir, safe)
        os.makedirs(skill_dir, exist_ok=True)
        filepath = os.path.join(skill_dir, "SKILL.md")
        content = (f"---\nname: {safe}\ndescription: >-\n  {description}\n---\n\n"
                   f"# {title}\n\n## Steps\n{steps}\n")

        def _write():
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
        await asyncio.to_thread(_write)
        return filepath

    # --- versioned auto-skills (A/B + rollback) ----------------------------
    def _version_path(self, slug: str, version: int) -> str:
        return os.path.join(self.skills_dir, slug, "versions", f"v{version}.md")

    @staticmethod
    def _body(slug, title, description, steps, origin, version, status) -> str:
        return (f"---\nname: {slug}\norigin: {origin}\nversion: {version}\nstatus: {status}\n"
                f"description: >-\n  {description}\n---\n\n# {title}\n\n## Steps\n{steps}\n")

    async def save_version(self, slug: str, title: str, description: str, steps: str,
                           version: int, status: str = "candidate") -> str:
        """Write an agent-invented skill body to versions/vN.md (kept for A/B + rollback)."""
        vpath = self._version_path(slug, version)
        body = self._body(slug, title, description, steps, "agent", version, status)

        def _write():
            os.makedirs(os.path.dirname(vpath), exist_ok=True)
            with open(vpath, "w", encoding="utf-8") as f:
                f.write(body)
        await asyncio.to_thread(_write)
        return vpath

    async def activate_version(self, slug: str, version: int) -> str:
        """Copy versions/vN.md → SKILL.md (the body the agent loads), stamping status: active."""
        vpath = self._version_path(slug, version)
        skill_md = os.path.join(self.skills_dir, slug, "SKILL.md")

        def _copy():
            with open(vpath, encoding="utf-8") as f:
                body = f.read()
            body = re.sub(r"(?m)^status:.*$", "status: active", body)
            with open(skill_md, "w", encoding="utf-8") as f:
                f.write(body)
        await asyncio.to_thread(_copy)
        return skill_md
