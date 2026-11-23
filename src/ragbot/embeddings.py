"""Embedding providers. All return L2-normalised float32 matrices so inner product == cosine."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import Settings


def normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class OpenAIEmbedder:
    """Works for both OpenAI and Azure OpenAI (for Azure, `model` is the deployment name)."""

    def __init__(self, client, model: str, batch_size: int = 64):
        self.client, self.model, self.batch_size = client, model, batch_size
        self.name = f"openai:{model}"

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=batch)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t.replace("\n", " ") for t in texts[i : i + self.batch_size]]
            vectors.extend(self._embed_batch(batch))
        return normalize(np.array(vectors))


_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Deterministic, offline embedder (feature-hashed unigrams + bigrams).

    Not semantic, but lexically meaningful, so tests and offline evals exercise the
    real retrieval code paths without network access or API cost.
    """

    name = "fake:hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = [w for w in _WORD.findall(text.lower()) if len(w) > 2]
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return v

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.stack([self._vec(t) for t in texts]))


def make_openai_client(settings: Settings):
    if settings.provider == "azure":
        from openai import AzureOpenAI

        return AzureOpenAI(
            azure_endpoint=settings.azure_endpoint,
            api_key=settings.azure_api_key,
            api_version=settings.azure_api_version,
        )
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key)


def get_embedder(settings: Settings) -> Embedder:
    if settings.provider == "fake":
        return FakeEmbedder()
    return OpenAIEmbedder(make_openai_client(settings), settings.embedding_model, settings.embedding_batch_size)
