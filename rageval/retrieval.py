"""BM25, a dense retriever, and RRF to combine them (hybrid)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Protocol, Sequence

from .chunking import Chunk
from .text import tokens

Ranked = list[tuple[str, float]]  # (chunk id, score), best first


class Retriever(Protocol):
    def search(self, query: str, k: int) -> Ranked: ...


class BM25:
    """Okapi BM25, standard k1/b values."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.ids = [c.id for c in chunks]
        self.docs = [Counter(tokens(c.text)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        self.k1, self.b = k1, b
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: list[str], i: int) -> float:
        d, length = self.docs[i], self.lens[i]
        s = 0.0
        for t in query_tokens:
            tf = d.get(t, 0)
            if tf:
                s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg))
        return s

    def search(self, query: str, k: int) -> Ranked:
        q = tokens(query)
        scored = [(self.ids[i], self.score(q, i)) for i in range(len(self.ids))]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class Dense:
    """Cosine similarity. embed = any function text -> vector (I use Gemini embeddings)."""

    def __init__(self, chunks: Sequence[Chunk], embed: Callable[[str], list[float]]):
        self.ids = [c.id for c in chunks]
        self.embed = embed
        self.vecs = [_unit(embed(c.text)) for c in chunks]

    def search(self, query: str, k: int) -> Ranked:
        q = _unit(self.embed(query))
        scored = [(cid, sum(a * b for a, b in zip(q, v))) for cid, v in zip(self.ids, self.vecs)]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class Hybrid:
    """Reciprocal rank fusion. Works on ranks so no need to normalise BM25 vs cosine scores."""

    def __init__(self, retrievers: Sequence[Retriever], k0: int = 60, depth: int = 30):
        self.retrievers, self.k0, self.depth = retrievers, k0, depth

    def search(self, query: str, k: int) -> Ranked:
        return rrf([r.search(query, self.depth) for r in self.retrievers], self.k0)[:k]


def rrf(rankings: Sequence[Ranked], k0: int = 60) -> Ranked:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k0 + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


def _unit(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]
