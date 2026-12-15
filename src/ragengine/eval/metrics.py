"""Retrieval and generation metrics.

Implemented from first principles so the definitions are inspectable -- most
RAG "benchmarks" disagree because they quietly disagree about what recall@k
means when a query has multiple relevant documents.
"""
from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant docs that appear in the top k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant doc is in the top k. The metric users actually feel."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            hits += 1
            score += hits / i
    return score / len(relevant)


def dcg_at_k(gains: list[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(retrieved: list[str], relevance: dict[str, float], k: int) -> float:
    """Graded relevance. Use when "relevant" is a scale, not a boolean."""
    gains = [relevance.get(doc, 0.0) for doc in retrieved]
    ideal = sorted(relevance.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return (dcg_at_k(gains, k) / idcg) if idcg > 0 else 0.0


def context_precision(retrieved_texts: list[str], answer: str) -> float:
    """Share of retrieved chunks that contribute tokens to the answer.

    A cheap, deterministic proxy for "did we retrieve junk". Low precision with
    high recall means the context window is being wasted on noise.
    """
    if not retrieved_texts:
        return 0.0
    answer_tokens = set(answer.lower().split())
    if not answer_tokens:
        return 0.0
    useful = sum(
        1 for t in retrieved_texts
        if len(set(t.lower().split()) & answer_tokens) >= 3
    )
    return useful / len(retrieved_texts)


def answer_groundedness(answer: str, context: str, ngram: int = 3) -> float:
    """Fraction of answer n-grams that actually appear in the context.

    A blunt but un-gameable hallucination signal: it cannot tell you the answer
    is *correct*, only whether the model stayed inside the evidence it was
    given. Pair it with an LLM judge, never replace one.
    """
    def ngrams(text: str) -> set[tuple[str, ...]]:
        toks = text.lower().split()
        return {tuple(toks[i : i + ngram]) for i in range(len(toks) - ngram + 1)}

    a, c = ngrams(answer), ngrams(context)
    if not a:
        return 0.0
    return len(a & c) / len(a)


def aggregate(per_query: list[dict[str, float]]) -> dict[str, float]:
    """Mean each metric across queries, ignoring missing keys."""
    if not per_query:
        return {}
    keys = {k for row in per_query for k in row}
    out = {}
    for k in sorted(keys):
        vals = [row[k] for row in per_query if k in row]
        out[k] = sum(vals) / len(vals) if vals else 0.0
    return out
