"""End-to-end RAG pipeline wiring: ingest -> retrieve -> fuse -> rerank -> pack."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .chunking import Chunk, chunk_corpus
from .embeddings import Embedder, get_embedder
from .rerank import LexicalOverlapReranker, Reranker
from .retrievers import BM25Index, DenseIndex, reciprocal_rank_fusion
from .retrievers.dense import mmr

log = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float
    doc_id: str
    metadata: dict = field(default_factory=dict)


@dataclass
class PipelineConfig:
    chunk_strategy: str = "sentence"
    chunk_size: int = 512
    chunk_overlap: int = 64
    retrieve_k: int = 50      # wide first stage: optimise recall here
    rerank_k: int = 5         # narrow second stage: optimise precision here
    use_hybrid: bool = True
    use_mmr: bool = False
    mmr_lambda: float = 0.6
    rrf_k: int = 60
    dense_weight: float = 1.0
    lexical_weight: float = 1.0
    max_context_chars: int = 8000


class RAGPipeline:
    """Composable RAG pipeline.

    Every stage is measurable in isolation -- `retrieve()` returns scored
    results and `last_timings` exposes per-stage latency, because "RAG is slow"
    and "RAG is wrong" are different bugs with different fixes.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.embedder = embedder or get_embedder("hashing")
        self.reranker = reranker or LexicalOverlapReranker()
        self.bm25 = BM25Index()
        self.dense = DenseIndex(dim=self.embedder.dim)
        self.chunks: dict[str, Chunk] = {}
        self._chunk_vectors: dict[str, np.ndarray] = {}
        self.last_timings: dict[str, float] = {}
        self._built = False

    # ---------------------------------------------------------------- ingest
    def ingest(self, docs: list[tuple[str, str]]) -> int:
        """Chunk, embed and index documents. Returns chunk count."""
        t0 = time.perf_counter()
        chunks = chunk_corpus(
            docs,
            strategy=self.config.chunk_strategy,
            **(
                {"target_chars": self.config.chunk_size}
                if self.config.chunk_strategy == "sentence"
                else {"max_chars": self.config.chunk_size}
                if self.config.chunk_strategy == "structural"
                else {"window": self.config.chunk_size, "overlap": self.config.chunk_overlap}
            ),
        )
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        vectors = self.embedder.encode(texts)

        for c in chunks:
            self.chunks[c.chunk_id] = c
            self.bm25.add(c.chunk_id, c.text)
        for c, v in zip(chunks, vectors, strict=True):
            self._chunk_vectors[c.chunk_id] = v
        self.dense.add([c.chunk_id for c in chunks], vectors)

        self.bm25.build()
        self._built = True
        log.info("ingested %d chunks from %d docs in %.2fs",
                 len(chunks), len(docs), time.perf_counter() - t0)
        return len(chunks)

    # -------------------------------------------------------------- retrieve
    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        if not self._built:
            raise RuntimeError("ingest() before retrieve()")
        top_k = top_k or self.config.rerank_k
        timings: dict[str, float] = {}

        t = time.perf_counter()
        q_vec = (
            self.embedder.encode_query(query)
            if hasattr(self.embedder, "encode_query")
            else self.embedder.encode([query])
        )
        timings["embed"] = time.perf_counter() - t

        t = time.perf_counter()
        dense_hits = self.dense.search(q_vec, top_k=self.config.retrieve_k)
        timings["dense"] = time.perf_counter() - t

        if self.config.use_hybrid:
            t = time.perf_counter()
            lex_hits = self.bm25.search(query, top_k=self.config.retrieve_k)
            timings["lexical"] = time.perf_counter() - t
            candidates = reciprocal_rank_fusion(
                [dense_hits, lex_hits],
                k=self.config.rrf_k,
                weights=[self.config.dense_weight, self.config.lexical_weight],
                top_k=self.config.retrieve_k,
            )
        else:
            candidates = dense_hits

        if self.config.use_mmr and candidates:
            t = time.perf_counter()
            cand_ids = [cid for cid, _ in candidates]
            cand_vecs = np.vstack([self._chunk_vectors[cid] for cid in cand_ids])
            kept = set(mmr(q_vec, cand_vecs, cand_ids,
                           top_k=min(len(cand_ids), self.config.retrieve_k // 2),
                           lambda_mult=self.config.mmr_lambda))
            candidates = [(cid, s) for cid, s in candidates if cid in kept]
            timings["mmr"] = time.perf_counter() - t

        t = time.perf_counter()
        pairs = [(cid, self.chunks[cid].text) for cid, _ in candidates]
        reranked = self.reranker.rerank(query, pairs, top_k=top_k)
        timings["rerank"] = time.perf_counter() - t
        self.last_timings = timings

        out: list[RetrievalResult] = []
        for cid, score in reranked:
            c = self.chunks[cid]
            out.append(
                RetrievalResult(
                    chunk_id=cid, text=c.text, score=score,
                    doc_id=c.doc_id, metadata=c.metadata,
                )
            )
        return out

    # ------------------------------------------------------------ build ctx
    def build_context(self, results: list[RetrievalResult]) -> str:
        """Pack results into a context block with inline citation markers.

        Citations are emitted at pack time rather than asked of the model,
        because a model asked to invent its own citation keys will do exactly
        that -- invent them.
        """
        parts, used = [], 0
        for i, r in enumerate(results, start=1):
            block = f"[{i}] (source: {r.doc_id})\n{r.text}"
            if used + len(block) > self.config.max_context_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def stats(self) -> dict:
        return {
            "chunks": len(self.chunks),
            "documents": len({c.doc_id for c in self.chunks.values()}),
            "bm25_terms": len(self.bm25.postings),
            "embedding_dim": self.embedder.dim,
            "avg_chunk_chars": (
                sum(len(c.text) for c in self.chunks.values()) / len(self.chunks)
                if self.chunks else 0
            ),
        }
