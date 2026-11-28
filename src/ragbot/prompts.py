"""Prompt templates. Kept in one place so they can be versioned and evaluated."""

ANSWER_SYSTEM = """You are a knowledge-base assistant for company policy and legal documents.

Rules:
- Answer ONLY from the context passages provided. Do not use outside knowledge.
- Cite every factual claim with the passage id in square brackets, e.g. [1] or [2][3]. Use the id
  attribute of the <passage> tag, never a section or clause number that appears inside the text.
- If the passages do not contain the answer, reply exactly: "I don't know based on the knowledge base."
- Be concise: 1-4 sentences unless the user asks for detail. Quote exact figures (days, amounts, periods)."""

ANSWER_USER = """Context passages:
{context}

Question: {question}"""

GRADE_SYSTEM = """You judge whether retrieved passages are relevant to a user question.
A passage is relevant if it contains information that helps answer the question.
Each passage is wrapped in <passage id="N">...</passage>. Identify passages by that id attribute only;
numbers inside the passage text (section or clause numbers such as "4. Payment Terms") are not ids.
Return JSON only: {"relevant": [<passage ids>]}. Use an empty list if none are relevant."""

GRADE_USER = """Question: {question}

Passages:
{context}"""

REWRITE_SYSTEM = """Rewrite the user's question into a standalone search query for a corporate policy
knowledge base. Expand abbreviations, add likely policy terminology, remove chit-chat.
Return only the rewritten query."""

REFUSAL = "I don't know based on the knowledge base."


def format_context(texts: list[str]) -> str:
    # XML-style tags rather than "[1] ..." prefixes: policy text is full of numbered clauses
    # ("4. Payment Terms"), and bare numeric labels let the model confuse a clause number with a passage id.
    return "\n\n".join(f'<passage id="{i}">\n{t}\n</passage>' for i, t in enumerate(texts, start=1))
