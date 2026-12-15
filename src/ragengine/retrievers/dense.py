"""Dense vector retrieval with an exact flat index.

Exact search is the right default below ~10^6 vectors: it is fast enough,
has zero recall loss, and removes ANN tuning as a confound when you are trying
to measure whether a retrieval change actually helped. Swap in the HNSW index
from the `vector-search-service` project when the corpus outgrows it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def l2_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-normalise so inner product == cosine similarity."""
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


@dataclass
class DenseIndex:
    """Flat cosine-similarity index over L2-normalised embeddings."""

    dim: int
    doc_ids: list[str] = field(default_factory=list)
    _vectors: np.ndarray | None = field(default=None, repr=False)

    def add(self, doc_ids: list[str], vectors: np.ndarray) -> None:
        vectors = l2_normalize(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        if len(doc_ids) != vectors.shape[0]:
            raise ValueError("doc_ids and vectors length mismatch")
        self.doc_ids.extend(doc_ids)
        self._vectors = (
            vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        )

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        if self._vectors is None or not self.doc_ids:
            return []
        q = l2_normalize(query_vec)[0]
        sims = self._vectors @ q
        k = min(top_k, len(self.doc_ids))
        # argpartition for O(n) top-k, then sort only the k survivors.
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.doc_ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self.doc_ids)


def mmr(
    query_vec: np.ndarray,
    cand_vecs: np.ndarray,
    cand_ids: list[str],
    *,
    top_k: int = 5,
    lambda_mult: float = 0.6,
) -> list[str]:
    """Maximal Marginal Relevance re-selection.

    RAG retrieval routinely returns five near-duplicate chunks that burn the
    context window on one fact. MMR trades a little relevance for coverage:
    lambda_mult=1.0 is pure relevance, 0.0 is pure diversity.
    """
    if len(cand_ids) == 0:
        return []
    q = l2_normalize(query_vec)[0]
    C = l2_normalize(cand_vecs)
    rel = C @ q

    selected: list[int] = []
    remaining = set(range(len(cand_ids)))
    while len(selected) < min(top_k, len(cand_ids)):
        best_i, best_score = None, -np.inf
        # Iterate in sorted order so exact score ties -- which do occur, e.g.
        # at lambda_mult=0.5 when relevance and redundancy cancel -- break
        # deterministically toward the better-ranked candidate.
        for i in sorted(remaining):
            if selected:
                redundancy = float(np.max(C[i] @ C[selected].T))
            else:
                redundancy = 0.0
            score = lambda_mult * float(rel[i]) - (1.0 - lambda_mult) * redundancy
            if score > best_score:
                best_i, best_score = i, score
        selected.append(best_i)
        remaining.discard(best_i)
    return [cand_ids[i] for i in selected]
