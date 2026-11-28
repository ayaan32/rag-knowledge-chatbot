from tests.conftest import KB


def test_ingest_is_incremental(service):
    first = len(service.store)
    assert first > 0
    report = service.ingest(KB)
    assert report.files_indexed == 0 and report.files_skipped == report.files_seen
    assert len(service.store) == first


def test_ingest_reindexes_changed_file(service, tmp_path, settings):
    from ragbot.service import RAGService

    kb = tmp_path / "kb"
    kb.mkdir()
    f = kb / "a.md"
    f.write_text("# A\nThe office opens at nine.")
    svc = RAGService(settings.model_copy(update={"index_dir": tmp_path / "idx2"}))
    svc.ingest(kb)
    f.write_text("# A\nThe office opens at eight. The canteen opens at noon.")
    r = svc.ingest(kb)
    assert r.files_indexed == 1 and r.chunks_removed >= 1
    assert all("nine" not in c.text for c in svc.store.chunks)


def test_index_persists_across_instances(service, settings):
    from ragbot.service import RAGService

    again = RAGService(settings)
    assert len(again.store) == len(service.store)


def test_grounded_answer_with_citation(service):
    r = service.ask("How many characters must passwords have at minimum?")
    assert "fourteen" in r["answer"].lower()
    assert r["grounded"]
    assert r["citations"][0]["source"] == "information_security.md"
    assert r["trace"] == ["retrieve", "grade", "generate"]
    assert "retrieve_ms" in r["latency_ms"] and "total_ms" in r["latency_ms"]


def test_off_topic_question_is_refused_after_one_rewrite(service):
    r = service.ask("What is the capital of France?")
    assert r["answer"] == "I don't know based on the knowledge base."
    assert not r["grounded"] and r["citations"] == []
    assert r["trace"] == ["retrieve", "grade", "rewrite", "retrieve", "grade", "refuse"]


def test_pdf_answers_cite_page(service):
    r = service.ask("What are the standard vendor payment terms?")
    assert "forty-five" in r["answer"].lower()
    assert r["citations"][0]["source"] == "vendor_onboarding.pdf"
    assert r["citations"][0]["page"] == 2


def test_grader_string_ids_are_accepted(service):
    """Real models sometimes return {"relevant": ["1"]}; that must not turn into a refusal."""
    from ragbot import prompts
    from ragbot.graph import build_graph
    from ragbot.llm import FakeLLM

    class StringIdGrader(FakeLLM):
        def complete(self, system, user, json_mode=False):
            if system == prompts.GRADE_SYSTEM:
                return '{"relevant": ["1", "1", "x", "99"]}'  # string, duplicate, junk, out of range
            return super().complete(system, user, json_mode)

    graph = build_graph(service.retriever, StringIdGrader(), top_k=5)
    state = graph.invoke({"question": "What is the minimum password length?", "rewrites": 0, "trace": [], "timings": {}})
    assert state["trace"] == ["retrieve", "grade", "generate"]
    assert len(state["relevant"]) == 1


def test_passage_ids_are_not_confusable_with_clause_numbers():
    from ragbot import prompts

    ctx = prompts.format_context(["4. Payment Terms\nForty-five days.", "Other text."])
    assert '<passage id="1">\n4. Payment Terms' in ctx
    assert not ctx.startswith("[1]")
