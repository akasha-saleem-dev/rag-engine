# rag-engine

A production-shaped retrieval-augmented generation pipeline: hybrid lexical + dense
retrieval, reciprocal rank fusion, second-stage reranking, MMR diversity selection,
and an evaluation harness that gates CI on retrieval regressions.

[![CI](https://github.com/akasha-saleem/rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/akasha-saleem/rag-engine/actions)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why this exists

Most RAG implementations are a vector store and a prompt template. That works in a
demo and falls over in production, for reasons that are well understood and rarely
addressed:

- **Dense retrieval alone misses exact matches.** Embeddings generalise to paraphrase
  but fail on error codes, SKUs, version strings and rare proper nouns — exactly the
  queries users type when they have a specific problem.
- **Nobody measures retrieval separately from generation.** When the answer is wrong,
  there is no way to tell whether the retriever missed the passage or the model
  ignored it. These need different fixes.
- **Changes ship on vibes.** A chunking tweak is accepted because three hand-picked
  queries look better, with no idea what it did to the other two hundred.

This project addresses all three: every stage is independently measurable, retrieval
quality is a number in CI, and the lexical/dense split is explicit rather than assumed
away.

## Architecture

```
            ┌──────────────┐
documents ─▶│   chunking   │  fixed │ sentence-window │ structural
            └──────┬───────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
   ┌───────────┐       ┌───────────┐
   │   BM25    │       │   dense   │     ← first stage, k=50
   │ inverted  │       │   flat    │        optimise RECALL
   │   index   │       │  cosine   │
   └─────┬─────┘       └─────┬─────┘
         └────────┬──────────┘
                  ▼
        ┌──────────────────┐
        │ reciprocal rank  │  rank-based, no score calibration
        │      fusion      │
        └────────┬─────────┘
                 ▼
        ┌──────────────────┐
        │   MMR (optional) │  drop near-duplicate passages
        └────────┬─────────┘
                 ▼
        ┌──────────────────┐
        │    reranker      │     ← second stage, k=5
        │ lexical │ cross- │        optimise PRECISION
        │         │ encoder│
        └────────┬─────────┘
                 ▼
        ┌──────────────────┐
        │ context packing  │  citation markers, char budget
        └──────────────────┘
```

The two-stage shape is the whole design. A bi-encoder is cheap enough to run over the
corpus but too weak to pick the final five; a cross-encoder picks well but costs ~100x
per pair. So: retrieve 50 cheaply, rerank 50 expensively, return 5.

## Quickstart

```bash
pip install -e ".[api,dev]"
pytest -q                      # 50 tests
python scripts/benchmark.py    # ablation across 5 configurations
```

Query a corpus directly:

```bash
python -m ragengine.cli \
  --corpus data/corpus.jsonl \
  --query "why is attention quadratic and how does flash attention help"
```

Run the evaluation set:

```bash
python -m ragengine.cli \
  --corpus data/corpus.jsonl \
  --eval-set data/eval_set.jsonl \
  --report reports/eval.json
```

As a service:

```bash
docker compose up --build
curl -X POST localhost:8000/ingest \
  -H 'content-type: application/json' \
  -d '{"documents":[{"doc_id":"d1","text":"Flash attention tiles the computation."}]}'
curl -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"query":"how does flash attention work","top_k":3,"include_context":true}'
```

## Results

Ablation on the bundled corpus (10 documents, 20 labelled queries), hashing embedder:

| configuration           |   R@1 |   R@3 |   MRR |  nDCG@10 | p50 latency |
|-------------------------|------:|------:|------:|---------:|------------:|
| hybrid + RRF + **MMR**  | **0.900** | 1.000 | **0.942** | **0.940** |     1.82 ms |
| hybrid + RRF            | 0.850 | 1.000 | 0.917 |    0.920 |     0.99 ms |
| dense only              | 0.850 | 1.000 | 0.917 |    0.920 |     0.96 ms |
| hybrid, structural chunks | 0.850 | 1.000 | 0.917 |  0.920 |     0.98 ms |
| hybrid, fixed-window chunks | 0.750 | 1.000 | 0.867 | 0.886 |  0.90 ms |

**Read these honestly.** The bundled corpus is 10 documents, so recall@5 saturates at
1.000 for every configuration and carries no signal — R@1, MRR and nDCG are the only
columns worth reading, and even those sit on 20 queries. The numbers are here to show
the harness works and to make the *relative* ordering reproducible, not to claim a
benchmark result. Point `--corpus` and `--eval-set` at a real dataset before drawing
conclusions.

Two things do survive the small sample, because both have mechanical explanations:

- **Fixed-window chunking is clearly worst** (R@1 0.750 vs 0.850). It severs sentences
  mid-clause, so the embedding represents a fragment rather than an idea.
- **MMR helps at k=1** (0.900 vs 0.850) by demoting near-duplicate chunks that would
  otherwise occupy several top slots. It roughly doubles latency — still under 2 ms
  here, but it is O(k²) in candidates and that matters at k=50.

Hybrid fusion ties dense-only on this corpus. That is expected and is a property of
the *test set*, not of fusion: these queries are paraphrase-shaped, which is the case
dense retrieval already handles. Fusion earns its keep on identifier-style queries,
which this corpus does not contain — a gap worth fixing in the eval set.

## Design decisions

**Rank-based fusion over score blending.** BM25 scores are unbounded; cosine scores
live in [-1, 1]. Any weighted sum of the two needs normalisation that silently drifts
as the corpus changes. RRF operates on rank position and is immune. `normalized_score_fusion`
is implemented too, for when you need score *margins* to threshold "no good answer".

**BM25 written out rather than imported.** `k1` (term-frequency saturation) and `b`
(length normalisation) are the difference between a lexical baseline that beats a dense
retriever on keyword queries and one that looks useless. They should be visible and
tunable, not buried in a dependency.

**Exact flat vector search.** Zero recall loss below ~10⁶ vectors, and it removes ANN
parameter tuning as a confound when measuring whether a retrieval change helped. The
HNSW implementation in the companion `vector-search-service` project takes over above
that threshold.

**An offline embedding backend.** `HashingEmbedder` is a real deterministic
bag-of-ngrams projection, not a mock. CI exercises the entire pipeline — fusion, MMR,
caching, eval — with no API key, no model download and no vendor uptime dependency.
Swap to `sentence-transformers` with one env var: `RAG_EMBEDDER=st`.

**Citations emitted at pack time.** A model asked to generate its own citation keys
will invent them. `build_context` numbers passages itself and the model is only asked
to reference the numbers it was given.

## Evaluation harness

`ragengine.eval` implements recall@k, precision@k, hit-rate@k, MRR, MAP, nDCG@k
(graded relevance), plus two generation-side signals:

- **`answer_groundedness`** — fraction of answer n-grams present in the retrieved
  context. A blunt, un-gameable hallucination signal. It cannot tell you an answer is
  *correct*, only that the model stayed inside its evidence. Pair it with an LLM judge
  (see the companion `llm-eval-harness`), never substitute it for one.
- **`context_precision`** — share of retrieved chunks that contributed to the answer.
  High recall with low context precision means the window is being spent on noise.

`compare(baseline, candidate)` diffs two reports and flags regressions. CI runs
`benchmark.py --fail-under 0.60`, so retrieval quality dropping below the floor breaks
the build.

## Project layout

```
src/ragengine/
├── chunking.py           3 strategies, provenance-preserving offsets
├── embeddings.py         hashing │ sentence-transformers │ caching decorator
├── rerank.py             lexical-overlap │ cross-encoder
├── pipeline.py           orchestration + per-stage timing
├── api.py                FastAPI service
├── cli.py                command-line entry point
├── retrievers/
│   ├── bm25.py           Okapi BM25, inverted index
│   ├── dense.py          flat cosine index + MMR
│   └── hybrid.py         RRF + normalised-score fusion
└── eval/
    ├── metrics.py        IR + generation metrics
    └── runner.py         harness, reports, regression gate
```

## Known limitations

- Indexes are in-memory and rebuilt on restart; there is no persistence layer or
  incremental update path. Fine for corpora in the low millions of chunks, wrong
  above that.
- `LexicalOverlapReranker` is not competitive with a cross-encoder. It is the default
  only so the project runs with zero optional dependencies.
- `answer_groundedness` rewards extractive answers and penalises correct abstractive
  ones. It is a signal, not a score.
- The bundled eval set contains no identifier-style queries, which is precisely where
  hybrid fusion should show its advantage. The benchmark understates fusion as a result.

## License

MIT
