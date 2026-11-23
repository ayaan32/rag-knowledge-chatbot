"""High-level façade wiring config → store → retriever → graph. Used by the API, CLI and evals."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .graph import build_graph
from .ingestion.chunking import get_chunker
from .ingestion.pipeline import IngestReport, ingest
from .llm import LLM, get_llm
from .retrieval import Hit, build_retriever
from .vectorstore import FaissStore

log = logging.getLogger(__name__)


class RAGService:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self.llm = llm or get_llm(self.settings)
        self.store = self._load_store()
        self._rebuild()

    def _load_store(self) -> FaissStore:
        d = self.settings.index_dir
        if FaissStore.exists(d):
            store = FaissStore.load(d)
            if store.embedder_name == self.embedder.name:
                return store
            log.warning("index at %s was built with %s, not %s; starting fresh", d, store.embedder_name, self.embedder.name)
        return FaissStore(embedder_name=self.embedder.name)

    def _rebuild(self) -> None:
        self.retriever = build_retriever(self.settings.retriever, self.store, self.embedder)
        self.graph = build_graph(self.retriever, self.llm, self.settings.top_k, self.settings.max_rewrites)

    def ingest(self, path: str | Path, force: bool = False) -> IngestReport:
        chunker = get_chunker(self.settings.chunk_strategy, self.settings.chunk_size, self.settings.chunk_overlap)
        report = ingest(path, self.store, self.embedder, chunker, self.settings.index_dir, force=force)
        self._rebuild()  # BM25 statistics depend on the full corpus
        return report

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        return self.retriever.search(query, k or self.settings.top_k)

    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()
        state = self.graph.invoke({"question": question, "rewrites": 0, "trace": [], "timings": {}})
        timings = dict(state.get("timings", {}))
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": state["answer"],
            "citations": state.get("citations", []),
            "grounded": bool(state.get("citations")),
            "rewritten_query": state.get("query"),
            "trace": state.get("trace", []),
            "latency_ms": timings,
        }
