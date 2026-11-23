"""End-to-end answer evaluation.

Per question: does the answer contain the expected fact, does it cite the right document,
and (when a real LLM is configured) does an LLM judge rate it faithful to the cited passages.
Also checks that unanswerable questions are refused.

Usage:  uv run python -m eval.evaluate_answers [--provider fake]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from ragbot.config import Settings
from ragbot.service import RAGService

from .common import KB, NEGATIVES, RESULTS, load_qa, percentile

JUDGE_SYSTEM = """You grade a RAG answer for faithfulness. Given passages and an answer, decide whether
every claim in the answer is supported by the passages. Return JSON: {"faithful": true|false, "reason": "..."}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai", "azure", "fake"])
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        overrides = {"index_dir": Path(tmp)} | ({"provider": a.provider} if a.provider else {})
        svc = RAGService(Settings(**overrides))
        svc.ingest(KB)
        judge = svc.llm if svc.settings.provider != "fake" else None

        rows, lat = [], []
        for item in load_qa():
            r = svc.ask(item["question"])
            lat.append(r["latency_ms"]["total_ms"])
            correct = any(s.lower() in r["answer"].lower() for s in item["answer_contains"])
            cited = any(c["source"] == item["source"] for c in r["citations"])
            faithful = None
            if judge and r["citations"]:
                passages = "\n\n".join(f"[{c['ref']}] {c['text']}" for c in r["citations"])
                verdict = judge.complete(JUDGE_SYSTEM, f"Passages:\n{passages}\n\nAnswer: {r['answer']}", json_mode=True)
                faithful = bool(json.loads(verdict).get("faithful"))
            rows.append({"q": item["question"], "answer": r["answer"], "correct": correct, "cited": cited, "faithful": faithful})

        refused = sum(svc.ask(q)["answer"].startswith("I don't know") for q in NEGATIVES)

    n = len(rows)
    judged = [r["faithful"] for r in rows if r["faithful"] is not None]
    summary = {
        "llm": svc.llm.name,
        "questions": n,
        "answer_accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "citation_accuracy": round(sum(r["cited"] for r in rows) / n, 3),
        "faithfulness": round(sum(judged) / len(judged), 3) if judged else "n/a (needs a real LLM)",
        "refusal_rate_on_unanswerable": f"{refused}/{len(NEGATIVES)}",
        "latency_p50_ms": round(percentile(lat, 50), 1),
        "latency_p95_ms": round(percentile(lat, 95), 1),
    }
    print(json.dumps(summary, indent=2))
    for r in rows:
        if not (r["correct"] and r["cited"]):
            print(f"  ✗ {r['q']}\n    → {r['answer'][:160]}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "answers.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
