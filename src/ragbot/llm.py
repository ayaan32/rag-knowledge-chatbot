"""Chat-completion wrapper with OpenAI / Azure OpenAI / offline fake implementations."""

from __future__ import annotations

import json
import re
from typing import Protocol

from tenacity import retry, stop_after_attempt, wait_exponential

from . import prompts
from .config import Settings
from .retrieval import tokenize


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, json_mode: bool = False) -> str: ...


class OpenAIChat:
    def __init__(self, client, model: str, temperature: float = 0.0):
        self.client, self.model, self.temperature = client, model, temperature
        self.name = f"openai:{model}"

    @retry(wait=wait_exponential(min=1, max=20), stop=stop_after_attempt(4), reraise=True)
    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"} if json_mode else None,
        )
        return resp.choices[0].message.content or ""


class FakeLLM:
    """Deterministic stand-in so the full graph runs offline in tests and CI.

    - grading: a passage is relevant if it shares >= 2 content words with the question
    - generation: extractive — returns the best-overlapping sentence from passage [1..n] with a citation
    - rewrite: returns the question unchanged
    """

    name = "fake:extractive"

    @staticmethod
    def _parse(user: str) -> tuple[str, list[str]]:
        q = re.search(r"Question: (.*)", user)
        question = q.group(1).strip() if q else ""
        passages = re.findall(r"^\[(\d+)\] (.*?)(?=^\[\d+\] |^Question: |\Z)", user, re.S | re.M)
        return question, [p for _, p in passages]

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        if system == prompts.REWRITE_SYSTEM:
            return user
        question, passages = self._parse(user)
        q = set(tokenize(question))
        if system == prompts.GRADE_SYSTEM:
            rel = [i for i, p in enumerate(passages, 1) if len(q & set(tokenize(p))) >= 2]
            return json.dumps({"relevant": rel})
        best, best_score = None, 0
        for i, p in enumerate(passages, 1):
            for sent in re.split(r"(?<=[.!?])\s+|\n", p):
                if not sent.strip().endswith((".", "!", "?")):  # skip heading-path lines
                    continue
                score = len(q & set(tokenize(sent)))
                if score > best_score:
                    best, best_score = (i, sent.strip()), score
        if not best:
            return prompts.REFUSAL
        return f"{best[1]} [{best[0]}]"


def get_llm(settings: Settings) -> LLM:
    if settings.provider == "fake":
        return FakeLLM()
    from .embeddings import make_openai_client

    return OpenAIChat(make_openai_client(settings), settings.chat_model)
