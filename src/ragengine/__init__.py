"""rag-engine: a production-shaped retrieval-augmented generation pipeline."""
from .chunking import Chunk, chunk_corpus, chunk_document
from .embeddings import CachedEmbedder, HashingEmbedder, get_embedder
from .pipeline import PipelineConfig, RAGPipeline, RetrievalResult

__version__ = "0.4.0"
__all__ = [
    "Chunk", "CachedEmbedder", "HashingEmbedder", "PipelineConfig",
    "RAGPipeline", "RetrievalResult", "chunk_corpus", "chunk_document",
    "get_embedder",
]
