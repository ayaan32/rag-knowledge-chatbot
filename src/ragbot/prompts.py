"""Prompt templates. Kept in one place so they can be versioned and evaluated."""

ANSWER_SYSTEM = """You are a knowledge-base assistant for company policy and legal documents.

Rules:
- Answer ONLY from the numbered context passages provided. Do not use outside knowledge.
- Cite every factual claim with the passage number in square brackets, e.g. [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "I don't know based on the knowledge base."
- Be concise: 1-4 sentences unless the user asks for detail. Quote exact figures (days, amounts, periods)."""

ANSWER_USER = """Context passages:
{context}

Question: {question}"""

GRADE_SYSTEM = """You judge whether retrieved passages are relevant to a user question.
A passage is relevant if it contains information that helps answer the question.
Return JSON only: {"relevant": [<passage numbers>]}. Use an empty list if none are relevant."""

GRADE_USER = """Question: {question}

Passages:
{context}"""

REWRITE_SYSTEM = """Rewrite the user's question into a standalone search query for a corporate policy
knowledge base. Expand abbreviations, add likely policy terminology, remove chit-chat.
Return only the rewritten query."""

REFUSAL = "I don't know based on the knowledge base."


def format_context(texts: list[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))
