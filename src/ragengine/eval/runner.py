"""Evaluation harness: run a labelled query set through a pipeline.

The point of this module is regression safety. Any change to chunking, fusion
weights or the reranker should be accepted or rejected on numbers from here,
not on how three hand-picked queries happen to look.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import metrics as M


@dataclass
class EvalCase:
    query: str
    relevant_doc_ids: list[str]
    relevance_grades: dict[str, float] = field(default_factory=dict)
    expected_answer: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "EvalCase":
        return cls(
            query=d["query"],
            relevant_doc_ids=list(d.get("relevant_doc_ids", [])),
            relevance_grades=dict(d.get("relevance_grades", {})),
            expected_answer=d.get("expected_answer"),
        )


@dataclass
class EvalReport:
    n_cases: int
    aggregate: dict[str, float]
    per_case: list[dict]
    latency_ms: dict[str, float]
    config: dict

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def summary(self) -> str:
        lines = [f"Evaluated {self.n_cases} queries", "-" * 46]
        for k, v in self.aggregate.items():
            lines.append(f"  {k:<28} {v:.4f}")
        lines.append("-" * 46)
        for k, v in self.latency_ms.items():
            lines.append(f"  latency.{k:<20} {v:8.2f} ms")
        return "\n".join(lines)


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load JSONL eval cases."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


def evaluate(pipeline, cases: list[EvalCase], ks: tuple[int, ...] = (1, 3, 5, 10)) -> EvalReport:
    per_case: list[dict] = []
    latencies: list[float] = []
    stage_times: dict[str, list[float]] = {}

    for case in cases:
        t0 = time.perf_counter()
        results = pipeline.retrieve(case.query, top_k=max(ks))
        latencies.append((time.perf_counter() - t0) * 1000)
        for stage, secs in pipeline.last_timings.items():
            stage_times.setdefault(stage, []).append(secs * 1000)

        # Score at document granularity: a chunk hit means its document is hit.
        retrieved_docs, seen = [], set()
        for r in results:
            if r.doc_id not in seen:
                seen.add(r.doc_id)
                retrieved_docs.append(r.doc_id)

        relevant = set(case.relevant_doc_ids)
        row: dict[str, float] = {}
        for k in ks:
            row[f"recall@{k}"] = M.recall_at_k(retrieved_docs, relevant, k)
            row[f"precision@{k}"] = M.precision_at_k(retrieved_docs, relevant, k)
            row[f"hit_rate@{k}"] = M.hit_rate_at_k(retrieved_docs, relevant, k)
        row["mrr"] = M.reciprocal_rank(retrieved_docs, relevant)
        row["map"] = M.average_precision(retrieved_docs, relevant)
        if case.relevance_grades:
            row["ndcg@10"] = M.ndcg_at_k(retrieved_docs, case.relevance_grades, 10)
        if case.expected_answer:
            ctx = pipeline.build_context(results)
            row["groundedness"] = M.answer_groundedness(case.expected_answer, ctx)
            row["context_precision"] = M.context_precision(
                [r.text for r in results], case.expected_answer
            )

        per_case.append({"query": case.query, **row})

    numeric = [{k: v for k, v in row.items() if isinstance(v, (int, float))}
               for row in per_case]
    latency_summary = {
        "mean": statistics.fmean(latencies) if latencies else 0.0,
        "p50": statistics.median(latencies) if latencies else 0.0,
        "p95": (sorted(latencies)[int(len(latencies) * 0.95)]
                if len(latencies) > 1 else (latencies[0] if latencies else 0.0)),
    }
    for stage, vals in stage_times.items():
        latency_summary[f"stage.{stage}"] = statistics.fmean(vals)

    return EvalReport(
        n_cases=len(cases),
        aggregate=M.aggregate(numeric),
        per_case=per_case,
        latency_ms=latency_summary,
        config=vars(pipeline.config).copy(),
    )


def compare(baseline: EvalReport, candidate: EvalReport, metric: str = "recall@5") -> dict:
    """Diff two reports on one metric. Used as the CI regression gate."""
    b = baseline.aggregate.get(metric, 0.0)
    c = candidate.aggregate.get(metric, 0.0)
    return {
        "metric": metric,
        "baseline": b,
        "candidate": c,
        "delta": c - b,
        "pct_change": ((c - b) / b * 100) if b else 0.0,
        "regression": c < b - 1e-9,
    }
