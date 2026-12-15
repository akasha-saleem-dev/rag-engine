#!/usr/bin/env python
"""Ablation benchmark across retrieval configurations.

Doubles as the CI regression gate: `--fail-under` exits non-zero if the best
configuration drops below a recall floor, so a retrieval regression breaks the
build instead of quietly shipping.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragengine import HashingEmbedder, PipelineConfig, RAGPipeline  # noqa: E402
from ragengine.eval import evaluate, load_cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ABLATIONS = {
    # Both single-retriever arms are here on purpose: "hybrid wins" is only a
    # claim if you can see what each half scores alone.
    "bm25-only":         dict(use_hybrid=True,  use_mmr=False, dense_weight=0.0),
    "dense-only":        dict(use_hybrid=False, use_mmr=False),
    "hybrid-rrf":        dict(use_hybrid=True,  use_mmr=False),
    "hybrid-mmr":        dict(use_hybrid=True,  use_mmr=True),
    "hybrid-fixed-chunk": dict(use_hybrid=True, use_mmr=False, chunk_strategy="fixed"),
    "hybrid-struct-chunk": dict(use_hybrid=True, use_mmr=False, chunk_strategy="structural"),
}


def load_corpus(path: Path) -> list[tuple[str, str]]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            docs.append((d["doc_id"], d["text"]))
    return docs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.jsonl"))
    ap.add_argument("--eval-set", default=str(ROOT / "data" / "eval_set.jsonl"))
    ap.add_argument("--metric", default="recall@5")
    ap.add_argument("--fail-under", type=float, default=None,
                    help="exit non-zero if the best config scores below this")
    ap.add_argument("--out", default=str(ROOT / "reports" / "benchmark.json"))
    args = ap.parse_args()

    docs = load_corpus(Path(args.corpus))
    cases = load_cases(Path(args.eval_set))
    print(f"corpus: {len(docs)} docs | eval set: {len(cases)} queries\n")

    rows, reports = [], {}
    for name, overrides in ABLATIONS.items():
        cfg = PipelineConfig(retrieve_k=20, rerank_k=10, **overrides)
        pipe = RAGPipeline(embedder=HashingEmbedder(dim=384), config=cfg)
        pipe.ingest(docs)
        report = evaluate(pipe, cases, ks=(1, 3, 5, 10))
        reports[name] = {"aggregate": report.aggregate, "latency_ms": report.latency_ms}
        rows.append((
            name,
            report.aggregate.get("recall@1", 0),
            report.aggregate.get("recall@3", 0),
            report.aggregate.get("recall@5", 0),
            report.aggregate.get("mrr", 0),
            report.aggregate.get("ndcg@10", 0),
            report.latency_ms.get("p50", 0),
        ))

    hdr = f"{'config':<22}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}{'nDCG':>7}{'p50 ms':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: -x[3]):
        print(f"{r[0]:<22}{r[1]:>7.3f}{r[2]:>7.3f}{r[3]:>7.3f}{r[4]:>7.3f}{r[5]:>7.3f}{r[6]:>9.2f}")

    best_name, best_score = max(
        ((n, d["aggregate"].get(args.metric, 0.0)) for n, d in reports.items()),
        key=lambda kv: kv[1],
    )
    print(f"\nbest: {best_name} ({args.metric} = {best_score:.3f})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    if args.fail_under is not None and best_score < args.fail_under:
        print(f"FAIL: {args.metric} {best_score:.3f} < floor {args.fail_under}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
