"""Load raw files from disk into `Document` objects with provenance metadata."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_text(text: str) -> str:
    """Normalise whitespace while preserving paragraph and heading structure."""
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate PDF line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path, root: Path | None = None) -> list[Document]:
    source = str(path.relative_to(root)) if root else path.name
    base = {"source": source, "file_hash": file_sha256(path)}
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                docs.append(Document(text, {**base, "page": i}))
        return docs

    if suffix in SUPPORTED_SUFFIXES:
        text = clean_text(path.read_text(encoding="utf-8"))
        return [Document(text, {**base, "page": None})] if text else []

    raise ValueError(f"Unsupported file type: {path}")


def iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def load_path(path: str | Path) -> list[Document]:
    path = Path(path)
    root = path if path.is_dir() else path.parent
    docs: list[Document] = []
    for f in iter_files(path):
        docs.extend(load_file(f, root))
    return docs
