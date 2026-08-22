"""Thin async LLM client over LiteLLM.

Used for the *auxiliary* reasoning around the agent — task classification, the
LLM-as-judge, lesson extraction, skill induction — and for embeddings used by
semantic recall. Everything degrades gracefully offline: if the local endpoint
serves no ``/embeddings``, :meth:`embed` falls back to a deterministic pure-python
hashing embedder so recall keeps working with zero extra services.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HASH_DIM = 512


def hashing_embed(text: str, dim: int = _HASH_DIM) -> list[float]:
    """Deterministic bag-of-words hashing embedding, L2-normalized."""
    vec = [0.0] * dim
    for tok in _TOKEN_RE.findall(text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 1) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class LLMClient:
    def __init__(self, model, base_url, api_key="ollama", embed_model=None, logger=print):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.embed_model = embed_model
        self.logger = logger
        self._embed_endpoint_dead = False  # latch: stop retrying a missing endpoint

    async def complete(self, messages, temperature=0.2, max_tokens=1024) -> str:
        import litellm
        resp = await litellm.acompletion(
            model=self.model, messages=messages, api_base=self.base_url,
            api_key=self.api_key, temperature=temperature, max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    async def complete_json(self, messages, temperature=0.1) -> dict:
        """Complete and best-effort parse a JSON object out of the reply."""
        raw = await self.complete(messages, temperature=temperature)
        return _extract_json(raw)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self.embed_model and not self._embed_endpoint_dead:
            try:
                import litellm
                resp = await litellm.aembedding(
                    model=self.embed_model, input=texts,
                    api_base=self.base_url, api_key=self.api_key,
                )
                return [d["embedding"] for d in resp["data"]]
            except Exception as e:
                self._embed_endpoint_dead = True
                self.logger(f"[LLM] Embedding endpoint unavailable ({e}); "
                            "falling back to local hashing embedder.")
        return [hashing_embed(t) for t in texts]


def _json_candidates(s: str) -> list[str]:
    """Substrings that might be the JSON object, most-likely first."""
    s = s.strip()
    out = [s]
    start = s.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    out.append(s[start:i + 1])  # first balanced object
                    break
        end = s.rfind("}")
        if end > start:
            out.append(s[start:end + 1])  # greedy first-brace..last-brace
    return out


def _extract_json(raw: str) -> dict:
    """Best-effort parse of a JSON object from a (possibly chatty) local-model reply.

    Local models wrap JSON in prose, ```fences```, or reasoning blocks (<think>…</think>,
    <|special|> tokens). Strip those, then try the whole string, a fenced block, and a
    balanced-brace scan before giving up.
    """
    if not raw:
        return {}
    raw = re.sub(r"(?is)<think>.*?</think>", "", raw)
    raw = re.sub(r"(?is)<thinking>.*?</thinking>", "", raw)
    raw = re.sub(r"<\|[^>]*\|>", "", raw).strip()

    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1))
    candidates += _json_candidates(raw)

    for cand in candidates:
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except Exception:
            continue
    return {}
