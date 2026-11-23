import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "data" / "kb"
QA = ROOT / "data" / "eval" / "qa.jsonl"
RESULTS = ROOT / "eval" / "results"

# Questions the knowledge base cannot answer: the bot should refuse.
NEGATIVES = [
    "What is the capital of France?",
    "Who won the 2022 football World Cup?",
    "What is the company's stock price today?",
    "How do I bake sourdough bread?",
]


def load_qa() -> list[dict]:
    return [json.loads(line) for line in QA.read_text().splitlines() if line.strip()]


def percentile(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
