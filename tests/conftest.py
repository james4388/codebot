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


def verdict(score, passed, worked=None, failed=None, diff=None, halluc=False):
    return {"score": score, "passed": passed, "hallucination": halluc, "review": "test",
            "what_worked": worked or [], "what_failed": failed or [], "do_differently": diff or []}
