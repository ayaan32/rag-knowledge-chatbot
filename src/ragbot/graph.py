"""LangGraph orchestration of the RAG flow.

    retrieve ──► grade ──┬─► generate ──► END
        ▲                ├─► rewrite ──► retrieve   (no relevant passages, retries left)
        └────────────────┘
                         └─► refuse ───► END        (no relevant passages, no retries left)

Grading before generation is what keeps answers grounded: if nothing relevant was retrieved,
the bot refuses instead of letting the LLM improvise.
"""

from __future__ import annotations

import json
import re
import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import prompts
from .llm import LLM
from .retrieval import Hit


class RAGState(TypedDict, total=False):
    question: str
    query: str
    hits: list[Hit]
    relevant: list[Hit]
    answer: str
    citations: list[dict]
    rewrites: int
    timings: dict[str, float]
    trace: list[str]


def _timed(state: RAGState, key: str, t0: float) -> dict[str, float]:
    timings = dict(state.get("timings") or {})
    timings[key] = round(timings.get(key, 0.0) + (time.perf_counter() - t0) * 1000, 1)
    return timings


def build_graph(retriever, llm: LLM, top_k: int = 5, max_rewrites: int = 1):
    def retrieve(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        hits = retriever.search(state.get("query") or state["question"], top_k)
        return {"hits": hits, "timings": _timed(state, "retrieve_ms", t0), "trace": state.get("trace", []) + ["retrieve"]}

    def grade(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        hits = state["hits"]
        relevant: list[Hit] = []
        if hits:
            raw = llm.complete(
                prompts.GRADE_SYSTEM,
                prompts.GRADE_USER.format(question=state["question"], context=prompts.format_context([h.chunk.text for h in hits])),
                json_mode=True,
            )
            try:
                idx = json.loads(raw).get("relevant", [])
            except (json.JSONDecodeError, AttributeError):
                idx = list(range(1, len(hits) + 1))  # fail open: let the answer prompt decide
            # Models return ids as ints or numeric strings ("1"); accept both, drop anything else.
            ids = [int(i) for i in idx if isinstance(i, int) or (isinstance(i, str) and i.strip().isdigit())]
            relevant = [hits[i - 1] for i in dict.fromkeys(ids) if 1 <= i <= len(hits)]
        return {"relevant": relevant, "timings": _timed(state, "grade_ms", t0), "trace": state["trace"] + ["grade"]}

    def route(state: RAGState) -> str:
        if state["relevant"]:
            return "generate"
        if state.get("rewrites", 0) < max_rewrites:
            return "rewrite"
        return "refuse"

    def rewrite(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        query = llm.complete(prompts.REWRITE_SYSTEM, state["question"]).strip() or state["question"]
        return {
            "query": query,
            "rewrites": state.get("rewrites", 0) + 1,
            "timings": _timed(state, "rewrite_ms", t0),
            "trace": state["trace"] + ["rewrite"],
        }

    def generate(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        rel = state["relevant"]
        answer = llm.complete(
            prompts.ANSWER_SYSTEM,
            prompts.ANSWER_USER.format(context=prompts.format_context([h.chunk.text for h in rel]), question=state["question"]),
        ).strip()
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(rel)})
        citations = [
            {
                "ref": n,
                "source": rel[n - 1].chunk.metadata.get("source"),
                "page": rel[n - 1].chunk.metadata.get("page"),
                "section": rel[n - 1].chunk.metadata.get("section"),
                "text": rel[n - 1].chunk.text,
            }
            for n in cited
        ]
        return {"answer": answer, "citations": citations, "timings": _timed(state, "generate_ms", t0), "trace": state["trace"] + ["generate"]}

    def refuse(state: RAGState) -> RAGState:
        return {"answer": prompts.REFUSAL, "citations": [], "trace": state["trace"] + ["refuse"]}

    g = StateGraph(RAGState)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("generate", generate), ("refuse", refuse)]:
        g.add_node(name, fn)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()
