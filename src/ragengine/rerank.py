"""Second-stage reranking.

Retrieval optimises recall at k=50; the generator can only read k=5. A reranker
is what closes that gap, and it is usually worth more than any amount of
further embedding-model tuning.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .retrievers.bm25 import tokenize


class Reranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, candidates: list[tuple[str, str]], top_k: int = 5
    ) -> list[tuple[str, float]]:
        """candidates: list of (doc_id, text). Returns (doc_id, score) sorted."""


class LexicalOverlapReranker(Reranker):
    """Dependency-free reranker scoring term coverage and proximity.

    Not competitive with a cross-encoder, but it is honest about why it works:
    it rewards passages that contain *all* query terms close together, which is
    precisely the failure mode bi-encoders have.
    """

    def __init__(self, proximity_weight: float = 0.3) -> None:
        self.proximity_weight = proximity_weight

    def rerank(self, query, candidates, top_k=5):
        q_terms = set(tokenize(query))
        if not q_terms:
            return [(doc_id, 0.0) for doc_id, _ in candidates[:top_k]]

        scored: list[tuple[str, float]] = []
        for doc_id, text in candidates:
            toks = tokenize(text)
            if not toks:
                scored.append((doc_id, 0.0))
                continue
            positions = {t: i for i, t in enumerate(toks) if t in q_terms}
            coverage = len(positions) / len(q_terms)
            if len(positions) > 1:
                span = max(positions.values()) - min(positions.values()) + 1
                proximity = len(positions) / span
            else:
                proximity = 1.0 if positions else 0.0
            score = (1 - self.proximity_weight) * coverage + self.proximity_weight * proximity
            scored.append((doc_id, float(score)))
        return sorted(scored, key=lambda kv: -kv[1])[:top_k]


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranking -- query and passage encoded jointly.

    Roughly 100x the per-pair cost of a bi-encoder, which is why it only ever
    runs over the top ~50 candidates rather than the corpus.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("pip install sentence-transformers") from exc
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, top_k=5):
        if not candidates:
            return []
        pairs = [[query, text] for _, text in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip([c[0] for c in candidates], map(float, scores), strict=True), key=lambda kv: -kv[1]
        )
        return ranked[:top_k]
