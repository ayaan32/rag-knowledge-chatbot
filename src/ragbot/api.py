"""FastAPI service exposing ingestion, retrieval and grounded chat."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import RAGService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="RAG Knowledge Chatbot", version="0.1.0")
_service: RAGService | None = None


def get_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService()
    return _service


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Citation(BaseModel):
    ref: int
    source: str | None
    page: int | None = None
    section: str | None = None
    text: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    rewritten_query: str | None = None
    trace: list[str]
    latency_ms: dict[str, float]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)


class IngestRequest(BaseModel):
    path: str = "data/kb"
    force: bool = False


@app.get("/health")
def health(svc: RAGService = Depends(get_service)):
    return {
        "status": "ok",
        "chunks": len(svc.store),
        "embedder": svc.embedder.name,
        "llm": svc.llm.name,
        "retriever": svc.settings.retriever,
    }


@app.post("/ingest")
def ingest(req: IngestRequest, svc: RAGService = Depends(get_service)):
    p = Path(req.path)
    if not p.exists():
        raise HTTPException(404, f"path not found: {req.path}")
    return svc.ingest(p, force=req.force).__dict__


@app.post("/search")
def search(req: SearchRequest, svc: RAGService = Depends(get_service)):
    t0 = time.perf_counter()
    hits = svc.search(req.query, req.k)
    return {
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "results": [
            {"score": h.score, "vector_score": h.vector_score, "bm25_score": h.bm25_score, "text": h.chunk.text, **h.chunk.metadata}
            for h in hits
        ],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, svc: RAGService = Depends(get_service)):
    if len(svc.store) == 0:
        raise HTTPException(409, "knowledge base is empty; POST /ingest first")
    return svc.ask(req.question)
