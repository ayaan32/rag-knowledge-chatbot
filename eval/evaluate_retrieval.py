"""Compare chunking strategies × retrievers on the labelled QA set.

Metrics (a hit = a retrieved chunk comes from the expected source document):
  hit@1, hit@k, MRR@k, and p50/p95 retrieval latency.

Usage:
  uv run python -m eval.evaluate_retrieval            # uses RAGBOT_PROVIDER from .env
  uv run python -m eval.evaluate_retrieval --provider fake
"""

from __future__ import annotations

import argparse
import time

from ragbot.config import Settings
from ragbot.embeddings import get_embedder
from ragbot.ingestion.chunking import chunk_documents, get_chunker
from ragbot.ingestion.loaders import load_path
from ragbot.retrieval import build_retriever
from ragbot.vectorstore import FaissStore

from .common import KB, RESULTS, load_qa, percentile


def run(provider: str | None, k: int, size: int, overlap: int) -> str:
    settings = Settings(**({"provider": provider} if provider else {}))
    embedder = get_embedder(settings)
    docs = load_path(KB)
    qa = load_qa()
    rows = []
    for strategy in ("fixed", "recursive", "markdown"):
        chunks = chunk_documents(docs, get_chunker(strategy, size, overlap))
        store = FaissStore(embedder_name=embedder.name)
        store.add(chunks, embedder.embed([c.text for c in chunks]))
        for kind in ("vector", "bm25", "hybrid"):
            retriever = build_retriever(kind, store, embedder)
            h1 = hk = rr = 0.0
            lat = []
            for item in qa:
                t0 = time.perf_counter()
                hits = retriever.search(item["question"], k)
                lat.append((time.perf_counter() - t0) * 1000)
                ranks = [i for i, h in enumerate(hits, 1) if h.chunk.metadata["source"] == item["source"]]
                if ranks:
                    hk += 1
                    rr += 1 / ranks[0]
                    h1 += ranks[0] == 1
            n = len(qa)
            rows.append((strategy, len(chunks), kind, h1 / n, hk / n, rr / n, percentile(lat, 50), percentile(lat, 95)))

    lines = [
        f"Embedder: `{embedder.name}` · chunk_size={size} · overlap={overlap} · k={k} · {len(qa)} questions\n",
        f"| Chunking | #chunks | Retriever | hit@1 | hit@{k} | MRR | p50 ms | p95 ms |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    best = max(rows, key=lambda r: (r[5], r[3]))
    for r in rows:
        mark = " **★**" if r == best else ""
        lines.append(f"| {r[0]} | {r[1]} | {r[2]}{mark} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.3f} | {r[6]:.1f} | {r[7]:.1f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai", "azure", "fake"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=20)
    a = ap.parse_args()
    table = run(a.provider, a.k, a.chunk_size, a.overlap)
    print(table)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
