"""Retrievers: dense (FAISS), sparse (BM25) and hybrid via Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .ingestion.chunking import Chunk
from .vectorstore import FaissStore

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    "a an the of to in on for and or is are be was were what which who whom how when where why "
    "do does did can could should would will may might must i we you our your my it its this that "
    "with by at as from about into than then there their they them he she his her not no if any".split()
)


def _stem(t: str) -> str:
    """Very light plural stemming (passwords → password, policies → policy)."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None


class VectorRetriever:
    name = "vector"

    def __init__(self, store: FaissStore, embedder: Embedder):
        self.store, self.embedder = store, embedder

    def search(self, query: str, k: int) -> list[Hit]:
        qv = self.embedder.embed([query])[0]
        return [Hit(self.store.chunks[i], s, vector_score=s) for i, s in self.store.search(qv, k)]


class BM25Retriever:
    name = "bm25"

    def __init__(self, store: FaissStore):
        self.store = store
        corpus = [tokenize(c.text) for c in store.chunks]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[Hit]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(self.store.chunks[i], float(scores[i]), bm25_score=float(scores[i])) for i in top if scores[i] > 0]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(d) = Σ 1 / (rrf_k + rank_r(d)).

    Rank-based, so it needs no score calibration between cosine similarity and BM25.
    """

    name = "hybrid"

    def __init__(self, vector: VectorRetriever, bm25: BM25Retriever, rrf_k: int = 60, fetch_k: int = 20):
        self.vector, self.bm25, self.rrf_k, self.fetch_k = vector, bm25, rrf_k, fetch_k

    def search(self, query: str, k: int) -> list[Hit]:
        fused: dict[str, Hit] = {}
        for retriever in (self.vector, self.bm25):
            for rank, hit in enumerate(retriever.search(query, self.fetch_k), start=1):
                cid = hit.chunk.id
                h = fused.setdefault(cid, Hit(hit.chunk, 0.0))
                h.score += 1.0 / (self.rrf_k + rank)
                h.vector_score = hit.vector_score if hit.vector_score is not None else h.vector_score
                h.bm25_score = hit.bm25_score if hit.bm25_score is not None else h.bm25_score
        return sorted(fused.values(), key=lambda h: h.score, reverse=True)[:k]


def build_retriever(kind: str, store: FaissStore, embedder: Embedder):
    if kind == "vector":
        return VectorRetriever(store, embedder)
    if kind == "bm25":
        return BM25Retriever(store)
    if kind == "hybrid":
        return HybridRetriever(VectorRetriever(store, embedder), BM25Retriever(store))
    raise ValueError(f"unknown retriever {kind!r}")
