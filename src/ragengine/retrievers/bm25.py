"""BM25 (Okapi) lexical retrieval, implemented from scratch.

Written out rather than pulled from a library because the scoring parameters
matter: `k1` and `b` are the difference between a BM25 baseline that beats a
dense retriever on keyword-heavy queries and one that looks useless.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Kept deliberately small. Aggressive stoplists hurt on technical corpora where
# tokens like "not", "no" and "all" carry real meaning.
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will", "with"]
)


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


@dataclass
class BM25Index:
    """Inverted-index BM25.

    k1 controls term-frequency saturation; b controls length normalisation.
    Defaults (1.5, 0.75) are the standard Robertson/Walker values and are a
    sane starting point for prose. For short, title-like fields drop b to ~0.3.
    """

    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.term_freqs: list[Counter] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.doc_freq: Counter = Counter()
        self.avg_len: float = 0.0
        self._idf: dict[str, float] = {}

    def add(self, doc_id: str, text: str) -> None:
        toks = tokenize(text)
        idx = len(self.doc_ids)
        tf = Counter(toks)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(toks))
        self.term_freqs.append(tf)
        for term in tf:
            self.postings[term].append(idx)
            self.doc_freq[term] += 1

    def build(self) -> BM25Index:
        """Finalise corpus statistics. Must be called before `search`."""
        n = len(self.doc_ids)
        self.avg_len = (sum(self.doc_len) / n) if n else 0.0
        # Robertson/Sparck-Jones IDF with the +0.5 smoothing and a floor, so
        # terms appearing in >half the corpus can't contribute negative score.
        self._idf = {
            term: max(1e-6, math.log(1.0 + (n - df + 0.5) / (df + 0.5)))
            for term, df in self.doc_freq.items()
        }
        return self

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        if not self._idf:
            raise RuntimeError("call build() before search()")

        q_terms = tokenize(query)
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx in self.postings[term]:
                freq = self.term_freqs[idx][term]
                norm = 1.0 - self.b + self.b * (self.doc_len[idx] / (self.avg_len or 1.0))
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * norm)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(self.doc_ids[i], s) for i, s in ranked]

    def __len__(self) -> int:
        return len(self.doc_ids)
