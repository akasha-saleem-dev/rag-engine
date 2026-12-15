"""Generate the evaluation corpus.

The first version of this repo shipped ten hand-written documents. That was
enough to exercise the code and useless for measuring it: with ten documents
every configuration retrieved the right answer in its top five, so recall@5
was 1.000 everywhere and the benchmark could not distinguish a good retriever
from a bad one.

This builds a corpus large enough for the metrics to carry signal, with the
three properties that make retrieval genuinely hard:

  * **Lexical overlap between topics.** Documents about quantisation and about
    distillation both talk about "compression", "latency" and "accuracy
    degradation". A retriever that only matches surface terms gets punished.
  * **Near-duplicates within a topic.** Each topic has several documents
    covering adjacent sub-aspects, so the top-k fills with plausible wrong
    answers. This is what makes reranking and MMR worth measuring.
  * **Graded relevance.** The target document scores 3.0, its siblings score
    1.0-2.0. Binary relevance hides the difference between ranking a sibling
    second and ranking an unrelated document second.

Deterministic: a fixed seed produces a byte-identical corpus, so benchmark
numbers are reproducible across machines and CI runs.

    python scripts/generate_corpus.py --docs 2000 --queries 400
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Each topic: slug, human name, the terms that should uniquely identify it,
# and the terms it deliberately shares with neighbouring topics.
TOPICS = [
    ("attention", "attention mechanisms",
     ["self-attention", "query-key product", "softmax normalisation", "attention head",
      "causal mask", "positional encoding", "rotary embedding", "context window"],
     ["quadratic complexity", "memory bandwidth", "sequence length", "throughput"]),
    ("flash-attention", "IO-aware attention kernels",
     ["FlashAttention", "SRAM tiling", "HBM traffic", "kernel fusion",
      "online softmax", "recomputation in the backward pass", "block-sparse tiling"],
     ["quadratic complexity", "memory bandwidth", "wall-clock speedup", "throughput"]),
    ("lora", "low-rank adaptation",
     ["LoRA", "rank decomposition", "adapter matrices", "alpha scaling",
      "frozen base weights", "merged adapter", "trainable parameter count"],
     ["fine-tuning", "memory footprint", "optimizer state", "catastrophic forgetting"]),
    ("qlora", "quantised fine-tuning",
     ["QLoRA", "NF4", "double quantisation", "paged optimizer",
      "block-wise absmax", "4-bit base weights", "dequantisation on the fly"],
     ["fine-tuning", "memory footprint", "optimizer state", "quantisation error"]),
    ("ptq", "post-training quantisation",
     ["post-training quantisation", "calibration set", "per-channel scale",
      "GPTQ", "AWQ", "outlier channels", "activation range"],
     ["quantisation error", "accuracy degradation", "compression ratio", "latency"]),
    ("distillation", "knowledge distillation",
     ["knowledge distillation", "teacher logits", "temperature softening",
      "student capacity", "soft targets", "KL divergence loss"],
     ["compression ratio", "accuracy degradation", "latency", "training cost"]),
    ("pruning", "structured and unstructured pruning",
     ["magnitude pruning", "structured sparsity", "2:4 sparsity pattern",
      "lottery ticket", "iterative pruning schedule", "sparsity mask"],
     ["compression ratio", "accuracy degradation", "latency", "hardware support"]),
    ("bm25", "lexical retrieval",
     ["BM25", "inverse document frequency", "term saturation", "length normalisation",
      "Okapi weighting", "inverted index", "posting list"],
     ["ranking function", "retrieval quality", "query terms", "vocabulary mismatch"]),
    ("dense-retrieval", "dense vector retrieval",
     ["bi-encoder", "dense embedding", "cosine similarity", "contrastive training",
      "hard negative mining", "embedding dimensionality"],
     ["ranking function", "retrieval quality", "vocabulary mismatch", "index size"]),
    ("hybrid-retrieval", "hybrid lexical-dense fusion",
     ["reciprocal rank fusion", "score normalisation", "fusion weight",
      "complementary failure modes", "rank aggregation"],
     ["ranking function", "retrieval quality", "query terms", "recall ceiling"]),
    ("reranking", "cross-encoder reranking",
     ["cross-encoder", "joint query-document encoding", "reranking depth",
      "latency budget for reranking", "pairwise scoring"],
     ["retrieval quality", "precision at k", "latency", "candidate pool"]),
    ("chunking", "document chunking strategies",
     ["fixed-window chunking", "sentence-window chunking", "structural chunking",
      "chunk overlap", "provenance offsets", "boundary truncation"],
     ["retrieval quality", "context window", "document structure", "recall ceiling"]),
    ("hnsw", "graph-based approximate search",
     ["HNSW", "proximity graph", "layer assignment", "ef_search",
      "neighbour selection heuristic", "greedy descent", "entry point"],
     ["approximate search", "recall-latency tradeoff", "index size", "build time"]),
    ("ivf", "inverted-file ANN indexes",
     ["IVF", "coarse quantiser", "cell probing", "nprobe",
      "centroid assignment", "cluster imbalance"],
     ["approximate search", "recall-latency tradeoff", "index size", "build time"]),
    ("pq", "product quantisation",
     ["product quantisation", "subspace decomposition", "codebook",
      "asymmetric distance computation", "residual quantisation"],
     ["approximate search", "compression ratio", "index size", "recall"]),
    ("filtering", "filtered vector search",
     ["pre-filtering", "post-filtering", "filter selectivity", "metadata predicate",
      "crossover point", "graph connectivity under filters"],
     ["approximate search", "recall", "query planning", "latency"]),
    ("batching", "dynamic request batching",
     ["dynamic batching", "batch window", "queue depth", "fill rate",
      "size-or-deadline trigger", "padding waste"],
     ["throughput", "tail latency", "serving cost", "concurrency"]),
    ("continuous-batching", "iteration-level scheduling",
     ["continuous batching", "iteration-level scheduling", "prefill and decode phases",
      "KV cache eviction", "preemption", "slot allocation"],
     ["throughput", "tail latency", "serving cost", "concurrency"]),
    ("kv-cache", "key-value cache management",
     ["KV cache", "paged attention", "block table", "cache fragmentation",
      "prefix sharing", "cache hit rate"],
     ["memory footprint", "throughput", "context window", "serving cost"]),
    ("speculative", "speculative decoding",
     ["speculative decoding", "draft model", "acceptance rate", "verification step",
      "rejection sampling", "tree attention"],
     ["throughput", "tail latency", "decoding speed", "accuracy preservation"]),
    ("load-shedding", "admission control",
     ["admission control", "load shedding", "backpressure", "queue timeout",
      "concurrency limit", "graceful degradation"],
     ["tail latency", "availability", "serving cost", "overload"]),
    ("circuit-breaker", "failure isolation",
     ["circuit breaker", "half-open probe", "failure threshold", "cascading failure",
      "bulkhead isolation", "retry budget"],
     ["availability", "overload", "fault tolerance", "dependency health"]),
    ("feature-store", "feature storage and serving",
     ["feature store", "online store", "offline store", "feature registry",
      "materialisation job", "entity key"],
     ["training-serving skew", "data freshness", "point-in-time", "consistency"]),
    ("point-in-time", "point-in-time correctness",
     ["point-in-time join", "as-of join", "event time versus created time",
      "late-arriving data", "label leakage", "temporal join key"],
     ["training-serving skew", "data freshness", "backfill", "consistency"]),
    ("drift", "distribution drift detection",
     ["population stability index", "Kolmogorov-Smirnov statistic", "covariate shift",
      "concept drift", "drift threshold", "reference window"],
     ["model degradation", "monitoring", "retraining trigger", "data quality"]),
    ("retraining", "retraining policy",
     ["retraining trigger", "rate limiting between retrains", "champion-challenger",
      "shadow evaluation", "promotion gate"],
     ["model degradation", "monitoring", "deployment risk", "rollback"]),
    ("model-registry", "model registry and promotion",
     ["model registry", "stage transition", "promotion gate", "model lineage",
      "artifact hash", "rollback to previous version"],
     ["deployment risk", "reproducibility", "governance", "audit trail"]),
    ("reproducibility", "experiment reproducibility",
     ["run fingerprint", "content-addressed artifact", "dataset hash",
      "environment capture", "seed control", "deterministic kernels"],
     ["reproducibility", "audit trail", "experiment tracking", "governance"]),
    ("eval-stats", "statistical evaluation",
     ["paired permutation test", "bootstrap confidence interval", "effect size",
      "statistical power", "multiple comparisons", "sample size"],
     ["evaluation rigour", "false positive", "benchmark noise", "significance"]),
    ("llm-judge", "model-based evaluation",
     ["LLM judge", "position bias", "rubric specification", "pairwise comparison",
      "inter-rater agreement", "Cohen's kappa"],
     ["evaluation rigour", "benchmark noise", "annotation cost", "subjectivity"]),
    ("hallucination", "groundedness and attribution",
     ["groundedness score", "citation attribution", "unsupported claim",
      "faithfulness metric", "evidence span"],
     ["evaluation rigour", "retrieval quality", "trust", "factuality"]),
    ("prompt-injection", "prompt injection defence",
     ["prompt injection", "instruction hierarchy", "content provenance",
      "tool output sanitisation", "privilege separation"],
     ["trust", "security boundary", "agent safety", "untrusted input"]),
    ("agents", "tool-using agent loops",
     ["agent loop", "tool schema", "argument validation", "execution trace",
      "step budget", "approval gate"],
     ["agent safety", "untrusted input", "reliability", "cost control"]),
    ("function-calling", "structured tool invocation",
     ["JSON schema generation", "enum constraint", "argument coercion",
      "malformed tool call recovery", "parallel tool calls"],
     ["reliability", "cost control", "agent safety", "structured output"]),
    ("two-tower", "two-tower retrieval models",
     ["two-tower architecture", "in-batch negatives", "logQ correction",
      "sampled softmax", "item tower precomputation"],
     ["retrieval quality", "popularity bias", "training efficiency", "catalogue size"]),
    ("recsys-bias", "popularity and exposure bias",
     ["popularity bias", "exposure bias", "catalogue coverage", "long tail",
      "feedback loop amplification"],
     ["popularity bias", "fairness", "catalogue size", "engagement metrics"]),
    ("cold-start", "cold-start handling",
     ["cold start", "content features", "side information", "bootstrapping strategy",
      "item embedding initialisation"],
     ["catalogue size", "coverage", "data sparsity", "personalisation"]),
    ("embeddings", "embedding model selection",
     ["embedding dimensionality", "Matryoshka representation", "pooling strategy",
      "domain adaptation", "embedding drift"],
     ["index size", "retrieval quality", "storage cost", "model updates"]),
    ("doc-layout", "document layout analysis",
     ["reading order", "column detection", "bounding box clustering",
      "whitespace projection", "line grouping"],
     ["document structure", "extraction accuracy", "OCR quality", "table recovery"]),
    ("table-extraction", "table structure recovery",
     ["column boundary detection", "cell alignment", "header inference",
      "spanning cells", "table confidence score"],
     ["document structure", "extraction accuracy", "OCR quality", "schema validation"]),
    ("schema-validation", "extraction validation",
     ["cross-field validation rule", "confidence routing", "straight-through processing",
      "human review queue", "field-level confidence"],
     ["extraction accuracy", "schema validation", "automation rate", "error cost"]),
    ("data-quality", "data quality checks",
     ["null rate check", "range constraint", "referential integrity",
      "schema evolution", "anomaly threshold"],
     ["data quality", "pipeline reliability", "monitoring", "silent failure"]),
    ("streaming", "stream processing windows",
     ["tumbling window", "sliding window", "watermark", "out-of-order events",
      "window boundary semantics"],
     ["data freshness", "pipeline reliability", "event time", "state size"]),
    ("gradient-checkpointing", "activation memory reduction",
     ["gradient checkpointing", "activation recomputation", "memory-compute tradeoff",
      "checkpoint granularity"],
     ["memory footprint", "training cost", "throughput", "batch size"]),
    ("mixed-precision", "numerical precision in training",
     ["mixed precision", "bfloat16", "loss scaling", "master weights",
      "numerical overflow", "gradient underflow"],
     ["training cost", "throughput", "numerical stability", "accuracy degradation"]),
    ("distributed-training", "parallelism strategies",
     ["data parallelism", "tensor parallelism", "pipeline parallelism",
      "ZeRO sharding", "all-reduce bandwidth", "bubble overhead"],
     ["training cost", "throughput", "scaling efficiency", "communication overhead"]),
    ("lr-schedules", "learning rate scheduling",
     ["warmup steps", "cosine decay", "linear decay", "peak learning rate",
      "schedule-free optimisation"],
     ["training stability", "convergence speed", "hyperparameter tuning", "training cost"]),
    ("optimizers", "optimiser choice",
     ["AdamW", "decoupled weight decay", "optimizer state memory",
      "gradient clipping", "second-moment estimate"],
     ["training stability", "convergence speed", "memory footprint", "hyperparameter tuning"]),
    ("tokenization", "tokenisation",
     ["byte-pair encoding", "vocabulary size", "token fertility",
      "unicode normalisation", "special token handling"],
     ["sequence length", "throughput", "multilingual coverage", "preprocessing"]),
    ("context-extension", "long-context methods",
     ["position interpolation", "YaRN scaling", "sliding-window attention",
      "retrieval-augmented context", "needle-in-a-haystack evaluation"],
     ["context window", "sequence length", "memory footprint", "retrieval quality"]),
    ("caching", "inference caching layers",
     ["prompt caching", "semantic cache", "cache invalidation",
      "embedding-based lookup", "cache hit rate"],
     ["serving cost", "latency", "cache hit rate", "staleness"]),
]

ASPECTS = [
    ("mechanics", "How {core0} actually works",
     "{Core0} is the mechanism at the centre of {name}. In practice it operates on "
     "{core1}, and the implementation detail that matters most is {core2}. Getting "
     "this wrong does not usually produce an error; it produces a system that works "
     "on small inputs and degrades quietly as {shared0} grows."),
    ("tradeoff", "The {shared0} tradeoff in {name}",
     "Every deployment of {name} trades {shared0} against {shared1}. Tuning {core0} "
     "moves the system along that curve, and {core1} sets where the curve bends. "
     "Teams that treat this as a single default value usually pick one that was "
     "right for someone else's workload."),
    ("failure", "Common failure modes of {core0}",
     "The characteristic failure of {name} is that {core1} looks correct in testing "
     "and breaks under production distribution. {Core2} is the usual culprit. The "
     "symptom is a gradual regression in {shared0} rather than an outright error, "
     "which is why it is often caught late."),
    ("measurement", "Measuring {name} properly",
     "Reported numbers for {name} are frequently incomparable because {core0} and "
     "{core1} were configured differently. A measurement is only meaningful "
     "alongside {shared0} and {shared1}, and against a baseline that was tuned with "
     "the same effort. {Core2} is the parameter most often left unreported."),
    ("tuning", "Tuning {core0} and {core1}",
     "{Core0} and {core1} interact, so tuning them independently finds a local "
     "optimum. Start from {core2}, hold {shared0} fixed, and sweep one parameter at "
     "a time. The sweep is cheap compared to the cost of running the wrong "
     "configuration for a quarter."),
    ("scaling", "How {name} behaves at scale",
     "{Core0} scales differently from {core1}, and the crossover is where most "
     "capacity planning goes wrong. Below that point {shared0} dominates; above it "
     "{shared1} does. Benchmarks run at a single size cannot tell you which regime "
     "you are in."),
    ("alternatives", "When not to use {name}",
     "{Name} is not free. If {shared0} is not actually your bottleneck, {core0} adds "
     "operational complexity for no measurable gain. The honest comparison is "
     "against the simplest baseline that could work, measured on {shared1}."),
    ("integration", "Integrating {core0} into an existing pipeline",
     "Adding {name} to a running system mostly costs work at the boundaries: "
     "{core1} has to be threaded through, and {core2} has to stay consistent across "
     "both paths. The migration is usually dominated by {shared0}, not by the "
     "algorithm itself."),
    ("debugging", "Debugging {name} in production",
     "When {name} misbehaves, the first thing to check is {core0}, because it fails "
     "silently. Instrument {core1} before you need it. Reconstructing {shared0} "
     "after the fact from logs that were not designed for it is the expensive path."),
    ("pitfall", "A subtle pitfall in {core1}",
     "A common mistake is assuming {core1} is independent of {core2}. It is not, and "
     "the coupling shows up as an unexplained regression in {shared1}. The fix is "
     "usually to make the dependency explicit rather than to tune around it."),
]

TAILS = [
    "Benchmarks on a workload resembling production are worth more than published "
    "numbers from a different one.",
    "The default configuration is a starting point, not a recommendation.",
    "Measure before and after; an improvement you cannot demonstrate is a hypothesis.",
    "This interacts with {shared1} more than most documentation admits.",
    "In a system under real load the effect is usually smaller than a microbenchmark "
    "suggests.",
    "Teams underestimate how much of the win comes from {core0} alone.",
    "Keep the baseline runnable; you will want to re-measure after the next change.",
]

# Queries are keyed to the document's aspect, not just its topic. Without
# that, a query like "how does BM25 work" matches all 39 documents in the BM25
# topic equally and the target is unidentifiable -- the benchmark then measures
# luck, and every configuration scores the same near-chance number. The aspect
# plus the specific term rotation is what makes exactly one document correct.
QUERY_FORMS = {
    "mechanics": [
        "how does {core0} actually work internally",
        "explain the mechanism behind {core0} and {core1}",
    ],
    "tradeoff": [
        "{core0} tradeoff between {shared0} and {shared1}",
        "balancing {shared0} against {shared1} when tuning {core0}",
    ],
    "failure": [
        "{core1} works in testing but breaks in production",
        "why does {core0} regress on {shared0} after deployment",
    ],
    "measurement": [
        "how to measure {core0} fairly against a baseline",
        "why are published {core0} numbers not comparable",
    ],
    "tuning": [
        "how to tune {core0} and {core1} together",
        "sweeping {core0} while holding {shared0} fixed",
    ],
    "scaling": [
        "how does {core0} behave at scale versus {core1}",
        "crossover point between {shared0} and {shared1} for {core0}",
    ],
    "alternatives": [
        "when should I not use {core0}",
        "is {core0} worth the complexity if {shared0} is not the bottleneck",
    ],
    "integration": [
        "integrating {core0} into an existing pipeline",
        "migration cost of adding {core1} to a running system",
    ],
    "debugging": [
        "debugging {core0} failing silently in production",
        "what to instrument for {core1} before it breaks",
    ],
    "pitfall": [
        "is {core1} independent of {core2}",
        "unexplained {shared1} regression from {core1} coupling",
    ],
}


def build_corpus(n_docs: int, seed: int):
    rng = random.Random(seed)
    docs = []
    per_topic = max(1, n_docs // len(TOPICS))

    for slug, name, core, shared in TOPICS:
        for i in range(per_topic):
            aspect_key, title_t, body_t = ASPECTS[i % len(ASPECTS)]
            # Rotate the vocabulary so sibling documents in a topic are close
            # but not identical -- that is what makes the top-k hard to fill.
            c = [core[(i + j) % len(core)] for j in range(3)]
            s = [shared[(i + j) % len(shared)] for j in range(2)]
            fields = {
                "name": name, "core0": c[0], "core1": c[1], "core2": c[2],
                "Core0": c[0][0].upper() + c[0][1:], "Core2": c[2][0].upper() + c[2][1:],
                "Name": name[0].upper() + name[1:],
                "shared0": s[0], "shared1": s[1],
            }
            title = title_t.format(**fields)
            body = body_t.format(**fields)
            tail = " ".join(rng.sample(TAILS, 2)).format(**fields)
            extra = (f"Related considerations include {rng.choice(core)} and "
                     f"{rng.choice(shared)}.")
            docs.append({
                "doc_id": f"{slug}-{aspect_key}-{i:03d}",
                "topic": slug,
                "title": title,
                "text": f"{title}. {body} {extra} {tail}",
            })

    rng.shuffle(docs)
    return docs[:n_docs]


def build_eval_set(docs, n_queries: int, seed: int):
    rng = random.Random(seed + 1)
    by_topic: dict[str, list[dict]] = {}
    for d in docs:
        by_topic.setdefault(d["topic"], []).append(d)

    topic_meta = {slug: (name, core, shared) for slug, name, core, shared in TOPICS}
    queries = []
    candidates = [d for d in docs if len(by_topic[d["topic"]]) > 1]
    rng.shuffle(candidates)

    for target in candidates:
        if len(queries) >= n_queries:
            break
        slug = target["topic"]
        name, core, shared = topic_meta[slug]
        _, aspect, idx_s = target["doc_id"].rsplit("-", 2)
        idx = int(idx_s)

        # Reuse the document's own term rotation so the query is answerable,
        # phrased the way a user would type it rather than quoting the text.
        c = [core[(idx + j) % len(core)] for j in range(3)]
        sh = [shared[(idx + j) % len(shared)] for j in range(2)]
        form = rng.choice(QUERY_FORMS[aspect])
        query = form.format(name=name, core0=c[0], core1=c[1], core2=c[2],
                            shared0=sh[0], shared1=sh[1])

        siblings = [d for d in by_topic[slug] if d["doc_id"] != target["doc_id"]]
        graded = {target["doc_id"]: 3.0}
        for sib in rng.sample(siblings, min(3, len(siblings))):
            graded[sib["doc_id"]] = rng.choice([1.0, 1.0, 2.0])

        queries.append({
            "query": query,
            "relevant_doc_ids": [target["doc_id"]],
            "relevance_grades": graded,
        })

    return queries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", type=int, default=2000)
    ap.add_argument("--queries", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    docs = build_corpus(args.docs, args.seed)
    queries = build_eval_set(docs, args.queries, args.seed)

    with (out / "corpus.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (out / "eval_set.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for q in queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    topics = len({d["topic"] for d in docs})
    words = sum(len(d["text"].split()) for d in docs)
    vocab = len({w.lower().strip(".,") for d in docs for w in d["text"].split()})
    print(f"corpus      {len(docs):>6,} docs across {topics} topics")
    print(f"vocabulary  {vocab:>6,} distinct terms, {words:,} words total")
    print(f"eval set    {len(queries):>6,} graded queries")
    print(f"written to  {out}")


if __name__ == "__main__":
    main()
