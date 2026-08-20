"""Console + structured logging.

Two channels, cleanly separated:

* ``SessionLogger`` — the human-facing rich console, mirrored verbatim to a plain
  text session log. (This replaces the old ``dual_print`` which was riddled with
  literal ``\\n`` bugs from double-escaping inside f-strings.)
* ``structlog`` — machine-readable JSONL for debugging/observability.
"""

from __future__ import annotations

import logging
from pathlib import Path

from rich.console import Console
from rich.text import Text

try:
    import structlog
except ImportError:  # structured logging is a nice-to-have, not a hard dep
    structlog = None


class _NoopLog:
    def __getattr__(self, _):
        def _noop(*a, **k):
            return None
        return _noop


def configure_structlog(debug_path: Path):
    if structlog is None:
        return _NoopLog()
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(debug_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger("codebot")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False

    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    return structlog.get_logger("codebot")


class SessionLogger:
    """Rich console output mirrored to a plain-text log file (real newlines)."""

    def __init__(self, log_file: Path):
        self.console = Console()
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def _plain(self, value: object) -> str:
        if isinstance(value, str):
            try:
                return Text.from_markup(value).plain
            except Exception:
                return value
        return str(value)

    def print(self, *args, **kwargs) -> None:
        self.console.print(*args, **kwargs)
        end = kwargs.get("end", "\n")
        text = self._plain(args[0]) if args else ""
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(text + end)

    def stream(self, text: str) -> None:
        """Write a raw streaming token straight to stdout (no markup parsing)."""
        self.console.file.write(text)
        self.console.file.flush()

    def log_raw(self, text: str) -> None:
        """Append raw text to the session log file only (not the console)."""
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(text)

    def input(self, prompt_text: str) -> str:
        answer = self.console.input(prompt_text)
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(self._plain(prompt_text) + answer + "\n")
        return answer

    # Callable sugar so existing `logger(...)` call-sites keep working.
    def __call__(self, *args, **kwargs) -> None:
        self.print(*args, **kwargs)
