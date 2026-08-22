"""Shared test helpers. Tests use ``asyncio.run`` directly so no pytest-asyncio dep."""

from __future__ import annotations

import tempfile
from pathlib import Path

from codebot.config import Settings


class FakeLLM:
    async def complete(self, messages, temperature=0.2, max_tokens=1024):
        return "### 1. Navigate\n- browser_goto https://example.com\n### 2. Verify\n- read Accepted"

    async def complete_json(self, messages, temperature=0.1):
        return {}

    async def embed(self, texts):
        raise RuntimeError("no embed endpoint")  # force the pure-python fallback


def temp_settings() -> Settings:
    tmp = Path(tempfile.mkdtemp())
    cfg = Settings(data_dir=tmp / "data", skills_dir=tmp / "skills", logs_dir=tmp / "logs")
    cfg.ensure_dirs()
    return cfg


def write_skill(cfg, slug, *, domain=None, signal=None, description="test skill",
                steps="1. do it", verification=None) -> Path:
    """Write a SKILL.md so verification is declared in-skill (no hardcoded domain map)."""
    d = cfg.skills_dir / slug
    d.mkdir(parents=True, exist_ok=True)
    fm = [f"name: {slug}"]
    if domain:
        fm.append(f"domain: {domain}")
    if signal:
        fm.append(f"success_signal: {signal}")
    fm.append(f"description: >-\n  {description}")
    body = f"# {slug}\n\n## Steps\n{steps}\n"
    if verification:
        body += f"\n## Verification\n{verification}\n"
    (d / "SKILL.md").write_text("---\n" + "\n".join(fm) + "\n---\n\n" + body)
    return d


def verdict(score, passed, worked=None, failed=None, diff=None, halluc=False):
    return {"score": score, "passed": passed, "hallucination": halluc, "review": "test",
            "what_worked": worked or [], "what_failed": failed or [], "do_differently": diff or []}
