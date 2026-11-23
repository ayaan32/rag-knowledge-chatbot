"""Ingestion pipeline: load → clean → chunk → dedupe → embed (batched) → index → persist.

Incremental: files whose content hash is unchanged since the last run are skipped; changed
files have their old chunks removed before the new ones are added.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from ..embeddings import Embedder
from ..vectorstore import FaissStore
from .chunking import Chunker, chunk_documents
from .loaders import Document, load_path

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    files_seen: int
    files_indexed: int
    files_skipped: int
    chunks_added: int
    chunks_removed: int
    total_chunks: int
    seconds: float


def ingest(
    path: str | Path,
    store: FaissStore,
    embedder: Embedder,
    chunker: Chunker,
    index_dir: Path | None = None,
    force: bool = False,
) -> IngestReport:
    t0 = time.perf_counter()
    docs = load_path(path)

    by_source: dict[str, list[Document]] = {}
    for d in docs:
        by_source.setdefault(d.metadata["source"], []).append(d)

    known = store.source_hashes()
    changed = {
        s for s, ds in by_source.items() if force or known.get(s) != ds[0].metadata["file_hash"]
    }
    removed = store.remove_sources(changed & set(known))

    new_docs = [d for s in changed for d in by_source[s]]
    chunks = chunk_documents(new_docs, chunker)
    for c in chunks:
        c.metadata["chunker"] = chunker.name
    if chunks:
        log.info("embedding %d chunks from %d files", len(chunks), len(changed))
        store.add(chunks, embedder.embed([c.text for c in chunks]))

    if index_dir is not None:
        store.save(index_dir)

    return IngestReport(
        files_seen=len(by_source),
        files_indexed=len(changed),
        files_skipped=len(by_source) - len(changed),
        chunks_added=len(chunks),
        chunks_removed=removed,
        total_chunks=len(store),
        seconds=round(time.perf_counter() - t0, 3),
    )
