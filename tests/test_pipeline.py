import numpy as np
import pytest

from ragengine import HashingEmbedder, PipelineConfig, RAGPipeline
from ragengine.embeddings import CachedEmbedder
from ragengine.eval import EvalCase, evaluate
from ragengine.eval.metrics import (
    answer_groundedness,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

CORPUS = [
    ("attention", "The transformer attention mechanism scales quadratically with sequence "
                  "length. Flash attention reduces memory by tiling the computation."),
    ("training", "Gradient descent optimises parameters via backpropagation. Learning rate "
                 "warmup stabilises early training of large models."),
    ("serving", "Model serving requires batching to saturate the GPU. Continuous batching "
                "improves throughput for autoregressive decoding."),
    ("retrieval", "Hybrid retrieval fuses BM25 with dense embeddings. Reciprocal rank "
                  "fusion requires no score calibration between retrievers."),
]


@pytest.fixture
def pipeline():
    p = RAGPipeline(
        embedder=HashingEmbedder(dim=256),
        config=PipelineConfig(retrieve_k=10, rerank_k=3),
    )
    p.ingest(CORPUS)
    return p


def test_ingest_indexes_chunks(pipeline):
    s = pipeline.stats()
    assert s["chunks"] > 0
    assert s["documents"] == 4
    assert s["bm25_terms"] > 10


def test_retrieve_before_ingest_raises():
    with pytest.raises(RuntimeError, match="ingest"):
        RAGPipeline().retrieve("anything")


def test_retrieve_returns_requested_count(pipeline):
    assert len(pipeline.retrieve("flash attention tiling", top_k=2)) == 2


def test_retrieve_finds_relevant_document(pipeline):
    hits = pipeline.retrieve("reciprocal rank fusion calibration", top_k=3)
    assert "retrieval" in {h.doc_id for h in hits}


def test_timings_are_recorded(pipeline):
    pipeline.retrieve("batching throughput")
    assert "dense" in pipeline.last_timings
    assert "rerank" in pipeline.last_timings
    assert all(v >= 0 for v in pipeline.last_timings.values())


def test_context_is_citation_numbered(pipeline):
    ctx = pipeline.build_context(pipeline.retrieve("gradient descent", top_k=2))
    assert "[1]" in ctx and "source:" in ctx


def test_context_respects_char_budget():
    p = RAGPipeline(
        embedder=HashingEmbedder(dim=128),
        config=PipelineConfig(retrieve_k=10, rerank_k=5, max_context_chars=120),
    )
    p.ingest(CORPUS)
    ctx = p.build_context(p.retrieve("attention", top_k=5))
    assert len(ctx) <= 300  # budget enforced before appending the next block


def test_hybrid_and_dense_only_both_work():
    for use_hybrid in (True, False):
        p = RAGPipeline(
            embedder=HashingEmbedder(dim=128),
            config=PipelineConfig(use_hybrid=use_hybrid, retrieve_k=8, rerank_k=2),
        )
        p.ingest(CORPUS)
        assert len(p.retrieve("attention mechanism")) == 2


def test_mmr_path_executes():
    p = RAGPipeline(
        embedder=HashingEmbedder(dim=128),
        config=PipelineConfig(use_mmr=True, retrieve_k=8, rerank_k=2),
    )
    p.ingest(CORPUS)
    assert p.retrieve("attention")
    assert "mmr" in p.last_timings


def test_cached_embedder_reports_hits():
    emb = CachedEmbedder(HashingEmbedder(dim=64))
    emb.encode(["alpha", "beta"])
    emb.encode(["alpha", "beta"])
    assert emb.hit_rate == 0.5


def test_hashing_embedder_is_deterministic():
    e = HashingEmbedder(dim=64)
    assert np.allclose(e.encode(["same text"]), e.encode(["same text"]))


def test_hashing_embedder_empty_input():
    assert HashingEmbedder(dim=32).encode([]).shape == (0, 32)


# ------------------------------------------------------------------ metrics
def test_recall_and_precision():
    assert recall_at_k(["a", "b", "c"], {"a", "d"}, 3) == 0.5
    assert precision_at_k(["a", "b"], {"a"}, 2) == 0.5


def test_recall_with_no_relevant_docs():
    assert recall_at_k(["a"], set(), 3) == 0.0


def test_reciprocal_rank_positions():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b"], {"a": 3.0, "b": 1.0}, 2) == pytest.approx(1.0)


def test_ndcg_reversed_ranking_is_lower():
    good = ndcg_at_k(["a", "b"], {"a": 3.0, "b": 1.0}, 2)
    bad = ndcg_at_k(["b", "a"], {"a": 3.0, "b": 1.0}, 2)
    assert bad < good


def test_groundedness_detects_unsupported_claims():
    ctx = "flash attention reduces memory usage via tiling"
    assert answer_groundedness("flash attention reduces memory usage", ctx) == 1.0
    assert answer_groundedness("the model was trained on mars rocks", ctx) == 0.0


def test_eval_harness_produces_report(pipeline):
    cases = [
        EvalCase(query="flash attention memory", relevant_doc_ids=["attention"]),
        EvalCase(query="reciprocal rank fusion", relevant_doc_ids=["retrieval"]),
        EvalCase(query="continuous batching gpu", relevant_doc_ids=["serving"]),
    ]
    report = evaluate(pipeline, cases, ks=(1, 3))
    assert report.n_cases == 3
    assert "recall@1" in report.aggregate
    assert 0.0 <= report.aggregate["recall@3"] <= 1.0
    assert report.latency_ms["mean"] >= 0
    assert "Evaluated 3 queries" in report.summary()
