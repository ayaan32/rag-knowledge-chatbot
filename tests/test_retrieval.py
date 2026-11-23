import numpy as np

from ragbot.embeddings import FakeEmbedder
from ragbot.ingestion.chunking import Chunk
from ragbot.retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from ragbot.vectorstore import FaissStore

TEXTS = [
    "Annual leave entitlement is twenty-five days per year.",
    "Hotel cap in London is 180 pounds per night.",
    "Passwords must be at least fourteen characters long.",
]


def _store():
    emb = FakeEmbedder()
    chunks = [Chunk(t, {"source": f"doc{i}.md", "file_hash": str(i)}) for i, t in enumerate(TEXTS)]
    store = FaissStore(embedder_name=emb.name)
    store.add(chunks, emb.embed(TEXTS))
    return store, emb


def test_embeddings_are_normalised():
    v = FakeEmbedder().embed(["hello world policy", "another one here"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_vector_search_ranks_relevant_first():
    store, emb = _store()
    hits = VectorRetriever(store, emb).search("minimum password characters", 3)
    assert hits[0].chunk.metadata["source"] == "doc2.md"


def test_bm25_search():
    store, _ = _store()
    hits = BM25Retriever(store).search("hotel London", 3)
    assert hits[0].chunk.metadata["source"] == "doc1.md"


def test_hybrid_rrf_fuses_both():
    store, emb = _store()
    hybrid = HybridRetriever(VectorRetriever(store, emb), BM25Retriever(store))
    hits = hybrid.search("annual leave days", 2)
    assert hits[0].chunk.metadata["source"] == "doc0.md"
    assert hits[0].vector_score is not None and hits[0].bm25_score is not None
    assert hits[0].score > hits[1].score


def test_store_roundtrip_and_remove(tmp_path):
    store, emb = _store()
    store.save(tmp_path)
    loaded = FaissStore.load(tmp_path)
    assert len(loaded) == 3 and loaded.embedder_name == emb.name
    q = emb.embed(["hotel London"])[0]
    assert loaded.search(q, 1)[0][0] == store.search(q, 1)[0][0]
    assert loaded.remove_sources({"doc1.md"}) == 1
    assert {c.metadata["source"] for c in loaded.chunks} == {"doc0.md", "doc2.md"}
    assert loaded.index.ntotal == 2


def test_dimension_mismatch_raises():
    store, _ = _store()
    try:
        store.add([Chunk("x", {"source": "y"})], np.zeros((1, 3), dtype=np.float32))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
