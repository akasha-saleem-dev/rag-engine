"""Fusion of lexical and dense retrieval.

Dense retrieval loses to BM25 on exact identifiers, error codes, product names
and rare tokens; BM25 loses on paraphrase. Fusing them is close to free and is
usually the biggest single retrieval win available.
"""
from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Combine ranked lists by rank position rather than by score.

    RRF is the right default because it needs no score calibration: BM25 scores
    are unbounded and cosine scores sit in [-1, 1], so any score-level blend
    requires normalisation that drifts as the corpus changes. Rank is immune.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match number of rankings")

    fused: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] += w / (k + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]


def normalized_score_fusion(
    rankings: list[list[tuple[str, float]]],
    *,
    weights: list[float] | None = None,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Min-max normalise each ranking, then take a weighted sum.

    Preserves score *margins* (RRF discards them), which helps when you want a
    confidence threshold for "no good answer". More brittle than RRF.
    """
    if weights is None:
        weights = [1.0] * len(rankings)

    fused: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights, strict=True):
        if not ranking:
            continue
        scores = [s for _, s in ranking]
        lo, hi = min(scores), max(scores)
        span = (hi - lo) or 1.0
        for doc_id, s in ranking:
            fused[doc_id] += w * ((s - lo) / span)
    return sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
