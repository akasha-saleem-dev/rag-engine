"""FastAPI service exposing the pipeline over HTTP."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .embeddings import CachedEmbedder, get_embedder
from .pipeline import PipelineConfig, RAGPipeline

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger(__name__)

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = PipelineConfig(
        retrieve_k=int(os.getenv("RETRIEVE_K", "50")),
        rerank_k=int(os.getenv("RERANK_K", "5")),
        use_hybrid=os.getenv("USE_HYBRID", "1") == "1",
    )
    embedder = CachedEmbedder(get_embedder(os.getenv("RAG_EMBEDDER", "hashing")))
    STATE["pipeline"] = RAGPipeline(embedder=embedder, config=cfg)
    log.info("pipeline ready: %s", cfg)
    yield
    STATE.clear()


app = FastAPI(
    title="rag-engine",
    version="0.4.0",
    description="Hybrid-retrieval RAG service with reranking and evaluation.",
    lifespan=lifespan,
)


class Document(BaseModel):
    doc_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class IngestRequest(BaseModel):
    documents: list[Document]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(5, ge=1, le=50)
    include_context: bool = False


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float


class QueryResponse(BaseModel):
    query: str
    hits: list[Hit]
    context: str | None = None
    latency_ms: float
    stage_timings_ms: dict[str, float]


def _pipeline() -> RAGPipeline:
    p = STATE.get("pipeline")
    if p is None:
        raise HTTPException(503, "pipeline not initialised")
    return p


@app.get("/health")
def health() -> dict:
    p = STATE.get("pipeline")
    return {"status": "ok", "indexed": bool(p and p.chunks)}


@app.get("/stats")
def stats() -> dict:
    return _pipeline().stats()


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    if not req.documents:
        raise HTTPException(400, "no documents supplied")
    t0 = time.perf_counter()
    n = _pipeline().ingest([(d.doc_id, d.text) for d in req.documents])
    return {
        "chunks_indexed": n,
        "documents": len(req.documents),
        "elapsed_ms": (time.perf_counter() - t0) * 1000,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    p = _pipeline()
    if not p.chunks:
        raise HTTPException(409, "index is empty; POST /ingest first")
    t0 = time.perf_counter()
    try:
        results = p.retrieve(req.query, top_k=req.top_k)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return QueryResponse(
        query=req.query,
        hits=[
            Hit(chunk_id=r.chunk_id, doc_id=r.doc_id, text=r.text, score=r.score)
            for r in results
        ],
        context=p.build_context(results) if req.include_context else None,
        latency_ms=(time.perf_counter() - t0) * 1000,
        stage_timings_ms={k: v * 1000 for k, v in p.last_timings.items()},
    )
