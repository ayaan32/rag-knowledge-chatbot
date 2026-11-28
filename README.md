# RAG Knowledge Chatbot

A production-style **Retrieval-Augmented Generation** chatbot that answers questions over a corporate
policy and legal knowledge base, with **grounded, cited answers**, and refuses when the answer isn't in the documents.

**Stack:** Python · OpenAI (or Azure OpenAI) · FAISS · BM25 · LangGraph · FastAPI · pytest · Docker · GitHub Actions

```mermaid
flowchart LR
  subgraph Ingestion
    A[".md / .txt / .pdf"] --> B[Load + clean] --> C["Chunk<br/>fixed · recursive · markdown"] --> D[Dedupe] --> E["Embed (batched, retry)"] --> F[(FAISS + metadata)]
  end
  subgraph "Query (LangGraph)"
    Q[Question] --> R["Retrieve<br/>hybrid: vector + BM25 → RRF"] --> G{Grade relevance}
    G -- relevant --> GEN["Generate<br/>answer only from context, cite [n]"]
    G -- none, retry left --> RW[Rewrite query] --> R
    G -- none --> REF["Refuse"]
  end
  F -.-> R
  GEN --> API["FastAPI /chat<br/>answer + citations + latency"]
```

## Features
| Area | What's implemented | Where |
|---|---|---|
| Ingestion | Markdown, text and PDF (per-page provenance), whitespace and hyphenation cleanup, **incremental re-ingest by file hash** (unchanged files skipped, changed files' chunks replaced) | `ingestion/loaders.py`, `ingestion/pipeline.py` |
| Chunking | Three swappable strategies: fixed token window, recursive separator-aware, **markdown heading-aware** (keeps section path as metadata and prepends it to the chunk) | `ingestion/chunking.py` |
| Embeddings | OpenAI / Azure OpenAI, batched with exponential-backoff retry, L2-normalised (cosine via inner product); deterministic offline embedder for tests | `embeddings.py` |
| Vector store | FAISS `IndexFlatIP` + JSON metadata sidecar; raw vectors persisted so deletes don't need re-embedding | `vectorstore.py` |
| Retrieval | Dense, BM25 and **hybrid Reciprocal Rank Fusion** | `retrieval.py` |
| Grounding | LangGraph state machine: retrieve → LLM relevance grading → generate with mandatory `[n]` citations, **query rewrite fallback**, refusal when nothing is relevant | `graph.py`, `prompts.py` |
| API | `POST /chat`, `POST /search`, `POST /ingest`, `GET /health`, with per-stage latency in every response | `api.py` |
| Evaluation | Chunking × retriever grid (hit@1, hit@k, MRR, p50/p95 latency); end-to-end answer accuracy, citation accuracy, LLM-judge faithfulness, refusal rate | `eval/` |

## Quickstart
```bash
uv sync
cp .env.example .env              # add OPENAI_API_KEY
uv run ragbot ingest data/kb      # load → chunk → embed → index
uv run ragbot ask "Who must sign a contract worth £600,000?"
uv run ragbot chat                # interactive
uv run uvicorn ragbot.api:app --reload   # http://localhost:8000/docs
```

```bash
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question":"How long are customer records retained?"}'
```
```json
{
  "answer": "Customer account records are retained for six (6) years after the end of the customer relationship [1].",
  "citations": [{"ref": 1, "source": "data_retention.md", "section": "Data Retention and Deletion Policy > 2. Retention Schedule > 2.1 Customer Records", "...": "..."}],
  "grounded": true,
  "trace": ["retrieve", "grade", "generate"],
  "latency_ms": {"retrieve_ms": 210.4, "grade_ms": 480.2, "generate_ms": 690.7, "total_ms": 1384.0}
}
```
*(The response above is illustrative; your latencies will differ.)*

To use **Azure OpenAI**, set `RAGBOT_PROVIDER=azure`, the `AZURE_OPENAI_*` variables, and set the model names to your deployment names.

**Offline mode:** `RAGBOT_PROVIDER=fake` swaps in a deterministic hashing embedder and an extractive "LLM", so the whole pipeline, tests and CI run with no API key and no cost.

## Evaluation
```bash
make eval            # real models (needs OPENAI_API_KEY)
make eval-offline    # fake provider; checks the plumbing only
```
`eval/evaluate_retrieval.py` builds an index per chunking strategy and scores each retriever on
`data/eval/qa.jsonl` (28 labelled questions over 9 documents). `eval/evaluate_answers.py` runs the full graph and
reports answer accuracy, citation accuracy, LLM-as-judge faithfulness, and the refusal rate on unanswerable questions.

### Results
`gpt-4o-mini` + `text-embedding-3-small`, hybrid retrieval, markdown chunking, top-k 5.

**End to end** (`evaluate_answers.py`, 28 questions + 4 unanswerable):

| Metric | Result |
|---|---:|
| Answer accuracy (expected fact present) | **28/28 (1.00)** |
| Citation accuracy (cites the right document) | **28/28 (1.00)** |
| Faithfulness (LLM judge) | 26/28 (0.93)\* |
| Refusal on unanswerable questions | **4/4** |
| Latency p50 / p95 | 1.57 s / 1.98 s |

\* On manual review, both flagged answers are correct and supported by the cited passage. The judge didn't count
"£600,000 → CFO" as supported by "£250,000 to £1,000,000 require the CFO", or "up to £50 without approval" as supported by
"up to £50; above £50 only with manager approval". So the judge is strict about inference, which is the safer error.

**Retrieval** (`evaluate_retrieval.py`, chunk size 120 / overlap 20):

| Chunking | #chunks | Retriever | hit@1 | hit@5 | MRR |
|---|---:|---|---:|---:|---:|
| fixed | 32 | vector | 1.00 | 1.00 | 1.000 |
| fixed | 32 | bm25 | 1.00 | 1.00 | 1.000 |
| fixed | 32 | hybrid | 1.00 | 1.00 | 1.000 |
| recursive | 33 | vector | 0.96 | 1.00 | 0.982 |
| recursive | 33 | bm25 | 1.00 | 1.00 | 1.000 |
| recursive | 33 | hybrid | 1.00 | 1.00 | 1.000 |
| markdown | 61 | vector | 1.00 | 1.00 | 1.000 |
| markdown | 61 | bm25 | 1.00 | 1.00 | 1.000 |
| markdown | 61 | hybrid | 1.00 | 1.00 | 1.000 |

Retrieval is saturated: with 9 short documents and document-level hits, almost every configuration scores perfectly,
so this set can't separate the strategies. Telling them apart needs a larger corpus, harder paraphrased questions, and
chunk-level labels. Dense retrieval latency is ~160 ms p50 (one embedding call); BM25 is ~0.1 ms.

**Bugs the real-model eval caught** (both now covered by regression tests):
1. Passages were labelled `[1]`, `[2]`… and the grader confused those labels with clause numbers inside the text
   (it returned `4` for a chunk headed "4. Payment Terms"). Passages are now wrapped in `<passage id="N">` tags.
2. The grader sometimes returns ids as strings (`["1"]`), which the graph silently dropped, so every question
   was refused. The graph now accepts numeric strings.

> Offline numbers (fake lexical embedder) are not meaningful for comparing strategies, because a lexical embedder favours BM25 by construction.

## Tests
```bash
make test   # 27 tests: chunking, store round-trip, RRF, incremental ingest, graph routing, refusal, PDF page citations, API
```

## Project layout
```
src/ragbot/   config · ingestion/{loaders,chunking,pipeline} · embeddings · vectorstore · retrieval · llm · prompts · graph · service · api · cli
eval/         evaluate_retrieval.py · evaluate_answers.py
data/kb/      sample knowledge base (fictional company "Meridian Hollow Ltd")
tests/        offline test suite
```

## Notes and next steps
- `/ingest` reads server-side paths and is intended for local use. Add auth and an upload endpoint before exposing it.
- Possible extensions: a cross-encoder re-ranker, Azure AI Search as an alternative store, streaming responses, conversation memory, role-based document filtering.
