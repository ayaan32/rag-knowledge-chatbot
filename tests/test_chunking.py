import pytest

from ragbot.ingestion.chunking import (
    FixedTokenChunker,
    MarkdownChunker,
    RecursiveChunker,
    chunk_documents,
    count_tokens,
)
from ragbot.ingestion.loaders import Document, clean_text, load_path

LONG = " ".join(f"Sentence number {i} talks about policy item {i}." for i in range(300))


def test_fixed_respects_size_and_overlap():
    pieces = FixedTokenChunker(size=100, overlap=20).split_text(LONG)
    assert len(pieces) > 1
    assert all(count_tokens(p) <= 100 for p in pieces)
    # consecutive windows overlap
    assert pieces[0][-30:].split()[-1] in pieces[1]


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        FixedTokenChunker(size=50, overlap=50)


def test_recursive_keeps_sentences_whole():
    pieces = RecursiveChunker(size=80, overlap=10).split_text(LONG)
    assert all(count_tokens(p) <= 80 for p in pieces)
    assert all(p.rstrip().endswith(".") for p in pieces)


def test_recursive_prefers_paragraph_boundaries():
    text = "Para one is short.\n\nPara two is also short."
    assert RecursiveChunker(size=200, overlap=0).split_text(text) == [text]


def test_markdown_tracks_heading_path():
    md = "# Policy\nIntro.\n## Leave\n### Sick\nCall your manager.\n## Travel\nBook early."
    chunks = MarkdownChunker(size=200, overlap=0).split(Document(md, {"source": "x.md"}))
    sections = [c.metadata["section"] for c in chunks]
    assert sections == ["Policy", "Policy > Leave > Sick", "Policy > Travel"]
    assert chunks[1].text.startswith("Policy > Leave > Sick\n")
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 2]


def test_dedupe_removes_exact_duplicates():
    d = Document("same text", {"source": "a"})
    chunks = chunk_documents([d, d], RecursiveChunker())
    assert len(chunks) == 1


def test_clean_text_normalises_whitespace():
    assert clean_text("a  b\r\n\n\n\nc d") == "a b\n\nc d"


def test_loader_reads_md_txt_and_pdf_pages(tmp_path):
    from tests.conftest import KB

    docs = load_path(KB)
    sources = {d.metadata["source"] for d in docs}
    assert {"nda_policy.md", "remote_work.txt", "vendor_onboarding.pdf"} <= sources
    pdf_pages = [d.metadata["page"] for d in docs if d.metadata["source"] == "vendor_onboarding.pdf"]
    assert pdf_pages == [1, 2]
