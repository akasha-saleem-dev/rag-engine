"""Document chunking strategies.

Chunk quality is the single highest-leverage knob in a RAG system: retrieval
can only ever be as good as the units it indexes. This module implements three
strategies with different cost/quality tradeoffs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text plus provenance back to its source."""

    text: str
    doc_id: str
    chunk_id: str
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return self.end_char - self.start_char


def split_sentences(text: str) -> list[str]:
    """Split on sentence boundaries.

    Deliberately regex-based rather than model-based: a dependency on a parser
    costs ~200ms/doc at ingest and measurably changes nothing downstream for
    the chunk sizes we target.
    """
    parts = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def fixed_window_chunks(
    text: str,
    doc_id: str,
    *,
    window: int = 512,
    overlap: int = 64,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Fixed-size character windows with overlap.

    The baseline every other strategy must beat. Fast, predictable, and it
    severs sentences mid-clause -- which is exactly why we measure against it.
    """
    if overlap >= window:
        raise ValueError(f"overlap ({overlap}) must be < window ({window})")
    if not text.strip():
        return []

    chunks: list[Chunk] = []
    stride = window - overlap
    for i, start in enumerate(range(0, len(text), stride)):
        end = min(start + window, len(text))
        piece = text[start:end]
        if piece.strip():
            chunks.append(
                Chunk(
                    text=piece,
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}::fixed::{i}",
                    start_char=start,
                    end_char=end,
                    metadata=dict(metadata or {}),
                )
            )
        if end == len(text):
            break
    return chunks


def sentence_window_chunks(
    text: str,
    doc_id: str,
    *,
    target_chars: int = 512,
    overlap_sentences: int = 1,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Pack whole sentences up to a target size, overlapping by N sentences.

    Preserves clause boundaries, which keeps embeddings cleaner than fixed
    windows at effectively identical ingest cost.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    # Locate each sentence in the original text so provenance survives.
    spans: list[tuple[int, int]] = []
    cursor = 0
    for sent in sentences:
        idx = text.find(sent, cursor)
        if idx == -1:
            idx = cursor
        spans.append((idx, idx + len(sent)))
        cursor = idx + len(sent)

    chunks: list[Chunk] = []
    i = 0
    n = 0
    while i < len(sentences):
        acc: list[str] = []
        size = 0
        j = i
        while j < len(sentences) and (size + len(sentences[j]) <= target_chars or not acc):
            acc.append(sentences[j])
            size += len(sentences[j]) + 1
            j += 1

        start = spans[i][0]
        end = spans[j - 1][1]
        chunks.append(
            Chunk(
                text=" ".join(acc),
                doc_id=doc_id,
                chunk_id=f"{doc_id}::sent::{n}",
                start_char=start,
                end_char=end,
                metadata=dict(metadata or {}),
            )
        )
        n += 1
        if j >= len(sentences):
            break
        i = max(i + 1, j - overlap_sentences)
    return chunks


def structural_chunks(
    text: str,
    doc_id: str,
    *,
    max_chars: int = 1024,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Respect paragraph/section structure, splitting only when oversized.

    Best quality on well-formatted sources (docs, wikis, manuals); degrades to
    sentence windowing on walls of unstructured text.
    """
    if not text.strip():
        return []

    chunks: list[Chunk] = []
    n = 0
    cursor = 0
    for para in _PARAGRAPH_RE.split(text):
        if not para.strip():
            continue
        start = text.find(para, cursor)
        if start == -1:
            start = cursor
        cursor = start + len(para)

        if len(para) <= max_chars:
            chunks.append(
                Chunk(
                    text=para.strip(),
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}::struct::{n}",
                    start_char=start,
                    end_char=start + len(para),
                    metadata=dict(metadata or {}),
                )
            )
            n += 1
        else:
            for sub in sentence_window_chunks(
                para, doc_id, target_chars=max_chars, metadata=metadata
            ):
                chunks.append(
                    Chunk(
                        text=sub.text,
                        doc_id=doc_id,
                        chunk_id=f"{doc_id}::struct::{n}",
                        start_char=start + sub.start_char,
                        end_char=start + sub.end_char,
                        metadata=dict(metadata or {}),
                    )
                )
                n += 1
    return chunks


STRATEGIES = {
    "fixed": fixed_window_chunks,
    "sentence": sentence_window_chunks,
    "structural": structural_chunks,
}


def chunk_document(text: str, doc_id: str, strategy: str = "sentence", **kwargs) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[strategy](text, doc_id, **kwargs)


def chunk_corpus(
    docs: Iterable[tuple[str, str]], strategy: str = "sentence", **kwargs
) -> list[Chunk]:
    out: list[Chunk] = []
    for doc_id, text in docs:
        out.extend(chunk_document(text, doc_id, strategy=strategy, **kwargs))
    return out
