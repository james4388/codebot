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
                if content.startswith("---"):
                    parts = content.split("---", 2)
                    if len(parts) >= 3:
                        try:
                            meta = yaml.safe_load(parts[1]) or {}
                            if isinstance(meta, dict):
                                title = meta.get("name", title)
                                description = meta.get("description", description)
                        except yaml.YAMLError as e:
                            self.logger(f"[Skills] YAML error in {filepath}: {e}")
                out.append({"title": title, "description": description, "steps": content})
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
