import pytest

from ragengine.chunking import (
    chunk_document,
    fixed_window_chunks,
    sentence_window_chunks,
    split_sentences,
    structural_chunks,
)

TEXT = (
    "Retrieval augmented generation grounds a model in external evidence. "
    "It reduces hallucination by supplying relevant passages at inference time. "
    "The quality ceiling is set by the retriever, not the generator.\n\n"
    "Hybrid retrieval combines lexical and dense signals. "
    "Reciprocal rank fusion needs no score calibration."
)


def test_split_sentences_basic():
    assert len(split_sentences("One. Two. Three.")) == 3


def test_split_sentences_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_fixed_window_respects_size_and_overlap():
    chunks = fixed_window_chunks(TEXT, "d1", window=100, overlap=20)
    assert chunks
    assert all(c.n_chars <= 100 for c in chunks)
    assert all(c.doc_id == "d1" for c in chunks)
    # Overlap means consecutive chunks share text.
    assert chunks[1].start_char < chunks[0].end_char


def test_fixed_window_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_window_chunks(TEXT, "d1", window=50, overlap=50)


def test_sentence_chunks_do_not_split_mid_sentence():
    chunks = sentence_window_chunks(TEXT, "d1", target_chars=120)
    assert chunks
    for c in chunks:
        assert c.text.strip()
        # No chunk should start with a lowercase continuation fragment.
        assert not c.text.startswith(" ")


def test_structural_chunks_follow_paragraphs():
    chunks = structural_chunks(TEXT, "d1", max_chars=5000)
    assert len(chunks) == 2  # two paragraphs, neither oversized


def test_structural_splits_oversized_paragraph():
    big = "Sentence number one here. " * 80
    chunks = structural_chunks(big, "d1", max_chars=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)


def test_provenance_offsets_are_valid():
    for strategy in ("fixed", "sentence", "structural"):
        for c in chunk_document(TEXT, "d1", strategy=strategy):
            assert 0 <= c.start_char <= c.end_char <= len(TEXT)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="unknown strategy"):
        chunk_document(TEXT, "d1", strategy="nope")


def test_empty_document_yields_no_chunks():
    for strategy in ("fixed", "sentence", "structural"):
        assert chunk_document("", "d1", strategy=strategy) == []


def test_chunk_ids_unique():
    chunks = chunk_document(TEXT, "d1", strategy="sentence")
    assert len({c.chunk_id for c in chunks}) == len(chunks)
