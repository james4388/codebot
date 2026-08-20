"""Typed tool results.

Every browser/agent tool returns a :class:`ToolResult` instead of a bare string.
Success/failure is a real boolean — no more sniffing for the substring "Error" in
free text (which produced false positives and poisoned the metrics/judge).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str | None = None
    # True when this call changed the page (real navigation or a new tab); used by
    # the chain-abort logic so a model can inspect the new state before continuing.
    navigated: bool = False
    new_tab: bool = False
    meta: dict = field(default_factory=dict)

    @classmethod
    def success(cls, output: str = "Success", **kw) -> "ToolResult":
        return cls(ok=True, output=output, **kw)

    @classmethod
    def fail(cls, error: str, **kw) -> "ToolResult":
        return cls(ok=False, error=error, **kw)

    def to_agent_text(self, max_chars: int) -> str:
        """Render the single string the LLM sees for this tool call."""
        body = self.output if self.ok else f"Failed: {self.error}"
        if len(body) > max_chars:
            body = body[:max_chars] + "\n... [truncated for agent context]"
        return body
