import numpy as np
import pytest

from ragengine.retrievers import BM25Index, DenseIndex, reciprocal_rank_fusion
from ragengine.retrievers.dense import l2_normalize, mmr
from ragengine.retrievers.hybrid import normalized_score_fusion

DOCS = {
    "a": "transformer attention mechanism scales quadratically with sequence length",
    "b": "flash attention reduces memory usage via tiling and recomputation",
    "c": "gradient descent optimises model parameters using backpropagation",
    "d": "the cat sat on the mat in the warm afternoon sun",
}


@pytest.fixture
def bm25():
    idx = BM25Index()
    for k, v in DOCS.items():
        idx.add(k, v)
    return idx.build()


def test_bm25_ranks_exact_term_match_first(bm25):
    hits = bm25.search("flash attention tiling", top_k=3)
    assert hits[0][0] == "b"


def test_bm25_ignores_unknown_terms(bm25):
    assert bm25.search("zzzznonexistent", top_k=5) == []


def test_bm25_requires_build():
    idx = BM25Index()
    idx.add("a", "hello world")
    with pytest.raises(RuntimeError, match="build"):
        idx.search("hello")


def test_bm25_empty_index_returns_empty():
    assert BM25Index().build().search("anything") == []


def test_bm25_idf_is_never_negative(bm25):
    assert all(v >= 0 for v in bm25._idf.values())


def test_bm25_length_normalisation_applies(bm25):
    short, long = BM25Index(), BM25Index()
    for idx in (short, long):
        idx.add("short", "attention")
        idx.add("long", "attention " + "filler words here " * 50)
    hits = short.build().search("attention", top_k=2)
    assert hits[0][0] == "short"  # shorter doc wins at equal term frequency


def test_l2_normalize_unit_length():
    v = l2_normalize(np.array([[3.0, 4.0]]))
    assert np.isclose(np.linalg.norm(v[0]), 1.0)


def test_l2_normalize_handles_zero_vector():
    v = l2_normalize(np.zeros((1, 4)))
    assert np.all(np.isfinite(v))


def test_dense_index_retrieves_nearest():
    idx = DenseIndex(dim=3)
    idx.add(["x", "y", "z"], np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]], dtype=np.float32))
    hits = idx.search(np.array([1.0, 0.0, 0.0]), top_k=2)
    assert hits[0][0] == "x"
    assert hits[1][0] == "z"


def test_dense_index_rejects_wrong_dim():
    idx = DenseIndex(dim=3)
    with pytest.raises(ValueError, match="dim"):
        idx.add(["x"], np.zeros((1, 5), dtype=np.float32))


def test_dense_index_rejects_length_mismatch():
    idx = DenseIndex(dim=3)
    with pytest.raises(ValueError, match="mismatch"):
        idx.add(["x", "y"], np.zeros((1, 3), dtype=np.float32))


def test_dense_empty_search():
    assert DenseIndex(dim=4).search(np.zeros(4)) == []


def test_rrf_rewards_consensus():
    r1 = [("a", 9.0), ("b", 8.0), ("c", 7.0)]
    r2 = [("b", 9.0), ("a", 1.0), ("d", 0.5)]
    fused = reciprocal_rank_fusion([r1, r2], top_k=4)
    # 'a' and 'b' both rank highly in both lists; they must lead.
    assert set(x[0] for x in fused[:2]) == {"a", "b"}


def test_rrf_is_scale_invariant():
    r1 = [("a", 1000.0), ("b", 999.0)]
    r2 = [("a", 0.001), ("b", 0.0009)]
    a = reciprocal_rank_fusion([r1, r2])
    scaled = reciprocal_rank_fusion([[(d, s * 1e6) for d, s in r1], r2])
    assert [x[0] for x in a] == [x[0] for x in scaled]


def test_rrf_weight_mismatch_raises():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[("a", 1.0)]], weights=[1.0, 2.0])


def test_normalized_fusion_handles_flat_scores():
    out = normalized_score_fusion([[("a", 5.0), ("b", 5.0)]])
    assert len(out) == 2


def test_mmr_promotes_diversity():
    q = np.array([1.0, 0.0])
    # x1 and x2 are near-duplicates; y is different.
    vecs = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], dtype=np.float32)
    picked = mmr(q, vecs, ["x1", "x2", "y"], top_k=2, lambda_mult=0.3)
    assert picked[0] == "x1"
    assert picked[1] == "y"  # diversity beats the near-duplicate


def test_mmr_tie_point_is_deterministic():
    """At lambda=0.5 relevance and redundancy cancel exactly for a duplicate.

    The result must still be stable across runs rather than depending on set
    iteration order, so ablation benchmarks stay reproducible.
    """
    q = np.array([1.0, 0.0])
    vecs = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], dtype=np.float32)
    runs = {
        tuple(mmr(q, vecs, ["x1", "x2", "y"], top_k=3, lambda_mult=0.5))
        for _ in range(20)
    }
    assert len(runs) == 1


def test_mmr_pure_relevance_keeps_duplicates():
    q = np.array([1.0, 0.0])
    vecs = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], dtype=np.float32)
    picked = mmr(q, vecs, ["x1", "x2", "y"], top_k=2, lambda_mult=1.0)
    assert picked == ["x1", "x2"]


def test_mmr_empty_candidates():
    assert mmr(np.array([1.0, 0.0]), np.zeros((0, 2)), [], top_k=3) == []
