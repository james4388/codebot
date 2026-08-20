"""Runtime guardrails against degenerate LLM output.

``is_gibberish_or_loop`` detects autoregressive collapse (punctuation floods,
letter-salad, chanting loops). Unlike the original — which re-scanned the entire
growing turn on *every* streamed chunk (quadratic) — the runner only calls this on
a throttled cadence via :class:`GibberishThrottle`.
"""

from __future__ import annotations

import re
from collections import Counter

_FLOOD_RE = re.compile(r"([!?)(\]\/\\~|]){8,}")
_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}\b")


def is_gibberish_or_loop(text: str) -> tuple[bool, str]:
    flood = _FLOOD_RE.search(text)
    if flood:
        return True, f"Punctuation flood detected ('{flood.group(0)[:8]}...')"

    words = text.split()
    total = len(words)
    if total < 30:
        return False, ""

    single_char = sum(1 for w in words if len(w) == 1 and w.isalpha())
    if total >= 50 and (single_char / total) > 0.30:
        return True, f"Letter-salad gibberish ({int(single_char / total * 100)}% single-char words)"

    clean = [w.lower() for w in _WORD_RE.findall(text)]
    if len(clean) >= 30:
        trigrams = [tuple(clean[i:i + 3]) for i in range(len(clean) - 2)]
        counts = Counter(trigrams)
        if counts:
            (tri, cnt) = counts.most_common(1)[0]
            if cnt >= 15 and (cnt / len(trigrams)) > 0.05:
                return True, f"Repetitive chanting loop ('{' '.join(tri)}' x{cnt})"
        for w, c in Counter(clean).items():
            if len(w) >= 5 and c >= 20 and (c / len(clean)) > 0.10:
                return True, f"Word chanting loop ('{w}' x{c})"
    return False, ""


class GibberishThrottle:
    """Only re-run the (linear-ish) scan every ``step`` new characters."""

    def __init__(self, step: int = 500, min_len: int = 200):
        self.step = step
        self.min_len = min_len
        self._next_at = min_len

    def check(self, turn_text: str) -> tuple[bool, str]:
        n = len(turn_text)
        if n < self._next_at:
            return False, ""
        self._next_at = n + self.step
        return is_gibberish_or_loop(turn_text)
