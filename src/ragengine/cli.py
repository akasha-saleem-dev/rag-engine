"""Command-line entry point: index a corpus and run an eval set against it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .embeddings import get_embedder
from .eval import evaluate, load_cases
from .pipeline import PipelineConfig, RAGPipeline


def build_pipeline(args) -> RAGPipeline:
    cfg = PipelineConfig(
        chunk_strategy=args.chunk_strategy,
        retrieve_k=args.retrieve_k,
        rerank_k=args.top_k,
        use_hybrid=not args.dense_only,
        use_mmr=args.mmr,
    )
    pipe = RAGPipeline(embedder=get_embedder(args.embedder), config=cfg)
    docs = [
        (d["doc_id"], d["text"])
        for d in map(json.loads, filter(None, map(str.strip,
            Path(args.corpus).read_text(encoding="utf-8").splitlines())))
    ]
    n = pipe.ingest(docs)
    print(f"indexed {n} chunks from {len(docs)} documents")
    return pipe


def main() -> int:
    ap = argparse.ArgumentParser(prog="rag-eval", description="rag-engine CLI")
    ap.add_argument("--corpus", required=True, help="JSONL with doc_id and text fields")
    ap.add_argument("--eval-set", help="JSONL eval cases; omit to enter query mode")
    ap.add_argument("--query", help="single query to run")
    ap.add_argument("--embedder", default="hashing")
    ap.add_argument("--chunk-strategy", default="sentence",
                    choices=["fixed", "sentence", "structural"])
    ap.add_argument("--retrieve-k", type=int, default=50)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--dense-only", action="store_true")
    ap.add_argument("--mmr", action="store_true")
    ap.add_argument("--report", help="write the JSON eval report here")
    args = ap.parse_args()

    pipe = build_pipeline(args)

    if args.query:
        for i, r in enumerate(pipe.retrieve(args.query), start=1):
            print(f"\n[{i}] {r.doc_id}  score={r.score:.4f}\n    {r.text[:220]}...")
        return 0

    if args.eval_set:
        report = evaluate(pipe, load_cases(args.eval_set))
        print("\n" + report.summary())
        if args.report:
            report.to_json(args.report)
            print(f"\nwrote {args.report}")
        return 0

    ap.error("supply --query or --eval-set")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
