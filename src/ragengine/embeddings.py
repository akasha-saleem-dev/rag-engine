"""Pluggable embedding backends.

The interface is deliberately narrow (`encode(list[str]) -> np.ndarray`) so the
retrieval and eval layers never learn which provider is in use. The hashing
backend exists so the full pipeline and its test suite run offline, with no API
key and no model download -- CI should not depend on a vendor's uptime.
"""
from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from .retrievers.dense import l2_normalize


class Embedder(ABC):
    dim: int

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised embeddings."""

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])


class HashingEmbedder(Embedder):
    """Deterministic bag-of-ngrams projection. No network, no model weights.

    This is a real (if weak) lexical embedder, not a stub: it produces stable
    vectors where similar texts land near each other, which is enough to
    exercise fusion, MMR, caching and the eval harness end to end.
    """

    def __init__(self, dim: int = 384, ngram: int = 3) -> None:
        self.dim = dim
        self.ngram = ngram

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = text.lower()
        tokens = t.split()
        grams = tokens + [
            t[i : i + self.ngram] for i in range(max(0, len(t) - self.ngram + 1))
        ]
        for g in grams:
            h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            v[idx] += sign
        return v

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.vstack([self._vec(t) for t in texts]))


class SentenceTransformerEmbedder(Embedder):
    """Local transformer embeddings via sentence-transformers.

    Default model is BGE-small: 384-dim, ~130MB, and consistently within a
    point or two of models 10x its size on retrieval benchmarks.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "pip install sentence-transformers to use this backend"
            ) from exc
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self._is_bge = "bge" in model_name.lower()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(texts, batch_size=32, show_progress_bar=False)
        return l2_normalize(np.asarray(vecs, dtype=np.float32))

    def encode_query(self, text: str) -> np.ndarray:
        # BGE models are trained with an asymmetric query prefix; omitting it
        # costs a measurable chunk of recall.
        prefix = "Represent this sentence for searching relevant passages: "
        return self.encode([prefix + text]) if self._is_bge else self.encode([text])


class CachedEmbedder(Embedder):
    """Memoising decorator around any embedder.

    Re-embedding an unchanged corpus on every run is the most common avoidable
    cost in a RAG pipeline, whether you pay it in dollars or in GPU minutes.
    """

    def __init__(self, inner: Embedder, maxsize: int = 100_000) -> None:
        self.inner = inner
        self.dim = inner.dim
        self._cache: dict[str, np.ndarray] = {}
        self._maxsize = maxsize
        self.hits = 0
        self.misses = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            fresh = self.inner.encode(missing)
            for t, v in zip(missing, fresh, strict=True):
                if len(self._cache) < self._maxsize:
                    self._cache[t] = v
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        return np.vstack(
            [self._cache.get(t, self.inner.encode([t])[0]) for t in texts]
        ).astype(np.float32)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@lru_cache(maxsize=4)
def get_embedder(name: str = "hashing", **kwargs) -> Embedder:
    """Factory. Honours RAG_EMBEDDER env var so deployments can swap backends."""
    name = os.getenv("RAG_EMBEDDER", name)
    if name == "hashing":
        return HashingEmbedder(**kwargs)
    if name in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder(**kwargs)
    raise ValueError(f"unknown embedder {name!r}")
