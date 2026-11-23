"""Chunking strategies.

Three interchangeable strategies, so retrieval quality can be compared empirically
(see eval/evaluate_retrieval.py):

* fixed     – sliding token window with overlap. Simple baseline; ignores structure.
* recursive – split on the coarsest separator that fits (paragraph → line → sentence → word),
              then merge pieces up to the size budget with overlap.
* markdown  – split on headings first so chunks never straddle sections, keep the heading
              path as metadata and prepend it to the chunk text (cheap contextual retrieval),
              then apply `recursive` inside oversized sections.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

import tiktoken

from .loaders import Document

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        key = f"{self.metadata.get('source')}|{self.metadata.get('page')}|{self.text}"
        return hashlib.sha1(key.encode()).hexdigest()[:16]


class Chunker(Protocol):
    name: str

    def split(self, doc: Document) -> list[Chunk]: ...


def _make_chunks(pieces: list[str], doc: Document, extra: dict | None = None) -> list[Chunk]:
    out = []
    for i, p in enumerate(pieces):
        p = p.strip()
        if p:
            out.append(Chunk(p, {**doc.metadata, **(extra or {}), "chunk_index": i}))
    return out


class FixedTokenChunker:
    name = "fixed"

    def __init__(self, size: int = 350, overlap: int = 50):
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        self.size, self.overlap = size, overlap

    def split_text(self, text: str) -> list[str]:
        tokens = _ENC.encode(text)
        step = self.size - self.overlap
        pieces = []
        for start in range(0, len(tokens), step):
            pieces.append(_ENC.decode(tokens[start : start + self.size]))
            if start + self.size >= len(tokens):
                break
        return pieces

    def split(self, doc: Document) -> list[Chunk]:
        return _make_chunks(self.split_text(doc.text), doc)


class RecursiveChunker:
    name = "recursive"
    # (regex, joiner used when re-merging pieces produced by that split)
    SEPARATORS = [("\n\n", "\n\n"), ("\n", "\n"), (r"(?<=[.!?])\s+", " "), (" ", " ")]

    def __init__(self, size: int = 350, overlap: int = 50, length_fn: Callable[[str], int] = count_tokens):
        self.size, self.overlap, self.len = size, overlap, length_fn

    def _split(self, text: str, seps, joiner: str = "\n\n") -> list[tuple[str, str]]:
        if self.len(text) <= self.size or not seps:
            return [(text, joiner)]
        (sep, join), rest = seps[0], seps[1:]
        parts = [p for p in re.split(sep, text) if p.strip()]
        if len(parts) == 1:
            return self._split(text, rest, joiner)
        out: list[tuple[str, str]] = []
        for p in parts:
            out.extend(self._split(p, rest, join) if self.len(p) > self.size else [(p, join)])
        return out

    @staticmethod
    def _join(pieces: list[tuple[str, str]]) -> str:
        text = ""
        for i, (p, j) in enumerate(pieces):
            text += (j if i else "") + p
        return text

    def _merge(self, parts: list[tuple[str, str]]) -> list[str]:
        chunks: list[str] = []
        current: list[tuple[str, str]] = []
        for part in parts:
            if current and self.len(self._join(current + [part])) > self.size:
                chunks.append(self._join(current))
                # carry trailing pieces forward as overlap
                carry: list[tuple[str, str]] = []
                for prev in reversed(current):
                    if self.len(self._join([prev] + carry)) > self.overlap:
                        break
                    carry.insert(0, prev)
                current = carry
            current.append(part)
        if current:
            chunks.append(self._join(current))
        return chunks

    def split_text(self, text: str) -> list[str]:
        return self._merge(self._split(text, self.SEPARATORS))

    def split(self, doc: Document) -> list[Chunk]:
        return _make_chunks(self.split_text(doc.text), doc)


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


class MarkdownChunker:
    name = "markdown"

    def __init__(self, size: int = 350, overlap: int = 50):
        self.inner = RecursiveChunker(size, overlap)

    def sections(self, text: str) -> list[tuple[str, str]]:
        """Return (heading_path, body) pairs. Text before the first heading gets an empty path."""
        matches = list(_HEADING.finditer(text))
        if not matches:
            return [("", text)]
        out = []
        if matches[0].start() > 0:
            out.append(("", text[: matches[0].start()]))
        stack: list[tuple[int, str]] = []
        for i, m in enumerate(matches):
            level, title = len(m.group(1)), m.group(2)
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, title)]
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end() : end].strip()
            if body:
                out.append((" > ".join(t for _, t in stack), body))
        return out

    def split(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for path, body in self.sections(doc.text):
            for piece in self.inner.split_text(body):
                text = f"{path}\n{piece}" if path else piece
                chunks.append(Chunk(text.strip(), {**doc.metadata, "section": path or None}))
        for i, c in enumerate(chunks):
            c.metadata["chunk_index"] = i
        return chunks


def get_chunker(strategy: str, size: int = 350, overlap: int = 50) -> Chunker:
    return {
        "fixed": FixedTokenChunker,
        "recursive": RecursiveChunker,
        "markdown": MarkdownChunker,
    }[strategy](size, overlap)


def chunk_documents(docs: list[Document], chunker: Chunker) -> list[Chunk]:
    seen: set[str] = set()
    out = []
    for d in docs:
        for c in chunker.split(d):
            if c.id not in seen:  # exact-duplicate removal
                seen.add(c.id)
                out.append(c)
    return out
