"""FAISS-backed vector store with a JSON metadata sidecar.

Raw vectors are persisted alongside the index so that incremental re-ingestion can drop
the chunks of a changed file and rebuild the index without re-embedding everything else.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from .ingestion.chunking import Chunk


class FaissStore:
    def __init__(self, dim: int | None = None, embedder_name: str | None = None):
        self.dim = dim
        self.embedder_name = embedder_name
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, dim or 0), dtype=np.float32)
        self.index: faiss.Index | None = faiss.IndexFlatIP(dim) if dim else None

    def __len__(self) -> int:
        return len(self.chunks)

    # ---- mutation -------------------------------------------------------
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        if self.dim is None:
            self.dim = vectors.shape[1]
            self.vectors = np.zeros((0, self.dim), dtype=np.float32)
            self.index = faiss.IndexFlatIP(self.dim)
        if vectors.shape != (len(chunks), self.dim):
            raise ValueError(f"expected vectors of shape {(len(chunks), self.dim)}, got {vectors.shape}")
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors])
        self.index.add(vectors)

    def remove_sources(self, sources: set[str]) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.metadata.get("source") not in sources]
        removed = len(self.chunks) - len(keep)
        if removed:
            self.chunks = [self.chunks[i] for i in keep]
            self.vectors = self.vectors[keep]
            self.index = faiss.IndexFlatIP(self.dim)
            if len(keep):
                self.index.add(self.vectors)
        return removed

    def source_hashes(self) -> dict[str, str]:
        return {c.metadata["source"]: c.metadata.get("file_hash", "") for c in self.chunks}

    # ---- query ----------------------------------------------------------
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    # ---- persistence ----------------------------------------------------
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        payload = {
            "dim": self.dim,
            "embedder": self.embedder_name,
            "chunks": [{"text": c.text, "metadata": c.metadata} for c in self.chunks],
        }
        (directory / "chunks.json").write_text(json.dumps(payload, indent=1))

    @classmethod
    def load(cls, directory: Path) -> "FaissStore":
        directory = Path(directory)
        payload = json.loads((directory / "chunks.json").read_text())
        store = cls(payload["dim"], payload.get("embedder"))
        chunks = [Chunk(c["text"], c["metadata"]) for c in payload["chunks"]]
        if chunks:
            store.add(chunks, np.load(directory / "vectors.npy"))
        return store

    @staticmethod
    def exists(directory: Path) -> bool:
        return (Path(directory) / "chunks.json").exists()
