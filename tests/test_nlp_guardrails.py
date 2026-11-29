"""Unit tests for FAISS vector retrieval, model error formatting, and QA guardrails."""

from src.nlp.model_errors import format_model_load_error
from src.nlp.qa_engine import _find_ungrounded_entities, answer_question_from_context
from src.nlp.vector_store import build_document_index, delete_document_index, semantic_search


def test_format_model_load_error_is_descriptive():
    err = format_model_load_error("org/bad-model", "summarization", OSError("404 Not Found"))
    assert isinstance(err, RuntimeError)
    assert "org/bad-model" in str(err)
    assert "summarization" in str(err)
    assert "404 Not Found" in str(err)


def test_qa_handles_empty_document_scope():
    res = answer_question_from_context(
        question="What is the conclusion?",
        document_ids=[],
        chunks_fallback=[],
    )
    assert res["is_grounded"] is False
    assert "no processed documents" in res["answer"].lower()


def test_find_ungrounded_entities_flags_absent_qualifiers_and_years():
    ctx = "On WMT 2014 English-to-German, the Transformer achieved 28.4 BLEU using Adam."
    assert _find_ungrounded_entities(
        "What BLEU score did the Transformer achieve on WMT 2014 English-to-German?", ctx
    ) == []
    missing = _find_ungrounded_entities(
        "What BLEU score did the Transformer achieve on Chinese-to-Japanese in 2024?", ctx
    )
    assert "2024" in missing
    assert "Chinese-to-Japanese" in missing


def test_faiss_retrieval_and_answerable_vs_unanswerable_qa():
    doc_id = 777001
    chunks = [
        {
            "chunk_index": 0,
            "page_number": 2,
            "content": (
                "Methodology uses Sentence-BERT all-MiniLM-L6-v2 embeddings and FAISS IndexFlatIP. "
                "Experiments on WMT 2014 English-to-German achieved 28.4 BLEU."
            ),
        }
    ]
    try:
        count = build_document_index(doc_id, "unit_test_paper.pdf", chunks)
        assert count == 1

        hits = semantic_search("Sentence-BERT and FAISS", [doc_id], top_k=1)
        assert len(hits) == 1
        assert hits[0]["page_number"] == 2
        assert hits[0]["filename"] == "unit_test_paper.pdf"

        answerable = answer_question_from_context(
            question="What BLEU score was achieved on WMT 2014 English-to-German?",
            document_ids=[doc_id],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert answerable["is_grounded"] is True
        assert "28.4" in answerable["answer"]
        assert answerable["sources"][0]["page_number"] == 2

        in_domain_unanswerable = answer_question_from_context(
            question="What BLEU score was achieved on Chinese-to-Japanese?",
            document_ids=[doc_id],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert in_domain_unanswerable["is_grounded"] is False
        assert "insufficient evidence" in in_domain_unanswerable["answer"].lower()

        out_of_scope = answer_question_from_context(
            question="What was the weather in Tokyo in 1850?",
            document_ids=[doc_id],
            chunks_fallback=[],
            similarity_threshold=0.50,
        )
        assert out_of_scope["is_grounded"] is False
        assert "insufficient evidence" in out_of_scope["answer"].lower()
    finally:
        delete_document_index(doc_id)


def test_rag_handles_mixed_topic_chunks_paraphrases_and_debug_info():
    doc_id = 777002
    chunks = [
        {
            "chunk_index": 0,
            "page_number": 10,
            "content": (
                "Risk scores for all urban bridges are aggregated citywide. "
                "The framework prioritizes maintenance work orders taking budget and crew-availability constraints"
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 11,
            "content": (
                "into account as a constrained optimization problem. "
                "Estimated failure risk, remaining useful life (RUL), and repair cost are balanced against available resources. "
                + ("Additional communication protocol telemetry and MQTT packet encryption details for edge nodes. " * 18)
            ),
        },
    ]
    try:
        build_document_index(doc_id, "smart_infra.pdf", chunks)

        # Conceptual query with paraphrased vocabulary ("funds and workers limited")
        res = answer_question_from_context(
            question="How does the system decide which repairs come first when funds and workers are limited?",
            document_ids=[doc_id],
            chunks_fallback=chunks,
            top_k=2,
            similarity_threshold=0.30,
        )
        assert res["is_grounded"] is True
        assert any(s["page_number"] in (10, 11) for s in res["sources"])

        # Localized fact inside a longer mixed-topic chunk
        rul_res = answer_question_from_context(
            question="How are failure risk, RUL, and repair cost balanced against available resources?",
            document_ids=[doc_id],
            chunks_fallback=chunks,
            top_k=2,
            similarity_threshold=0.30,
        )
        assert rul_res["is_grounded"] is True
        assert any(s["page_number"] == 11 for s in rul_res["sources"])

        # Debug payload includes question, retrieved chunks, scores, filename, and page numbers
        dbg = rul_res.get("debug", {})
        assert dbg.get("question")
        assert len(dbg.get("retrieved_chunks", [])) >= 1
        first_dbg = dbg["retrieved_chunks"][0]
        assert first_dbg["filename"] == "smart_infra.pdf"
        assert first_dbg["page_number"] in (10, 11)
        assert "score" in first_dbg and "faiss_score" in first_dbg and "sentence_score" in first_dbg

        # Simulated embedding-model metadata mismatch triggers clean index rebuild and still retrieves
        import json
        from src.nlp.vector_store import _index_paths

        _, meta_path = _index_paths(doc_id)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta[0]["embedding_model"] = "legacy/different-embedding-model"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        rebuilt_hits = semantic_search("constrained optimization", [doc_id], top_k=1)
        assert len(rebuilt_hits) == 1
        assert rebuilt_hits[0]["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    finally:
        delete_document_index(doc_id)


def test_multifact_crosspage_crossdoc_architecture_and_page_fidelity():
    doc_a = 777003
    doc_b = 777004
    chunks_a = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": (
                "Adaptive Security Framework Overview: Our four-layer architecture spans the "
                "device layer, edge layer, fog layer, and cloud layer for industrial monitoring."
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 2,
            "content": (
                "Lightweight Cryptography Module: The node uses the SIMON-64/128 block cipher "
                "with a simulator footprint of 1956 GE and 10 KiB RAM alongside Ascon-128 authenticated encryption."
            ),
        },
        {
            "chunk_index": 2,
            "page_number": 3,
            "content": (
                "Experimental Results on TON_IoT: Evaluation on TON_IoT telemetry achieves "
                "98.4% F1 score and 99.1% accuracy over edge gateways."
            ),
        },
    ]
    chunks_b = [
        {
            "chunk_index": 0,
            "page_number": 5,
            "content": (
                "Smart City Utility Security uses heavy AES-256 encryption at rest and "
                "TLS 1.3 at the data layer for bridge monitoring with 87.0% accuracy."
            ),
        }
    ]
    try:
        build_document_index(doc_a, "lasa_iot_paper.pdf", chunks_a)
        build_document_index(doc_b, "smart_city_paper.pdf", chunks_b)

        # 1. Single-fact question + page check (RAM on Page 2, NOT Page 5 of doc_b)
        single = answer_question_from_context(
            question="How much RAM does the SIMON-64/128 node require?",
            document_ids=[doc_a, doc_b],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert single["is_grounded"] is True
        assert "10" in single["answer"]
        assert single["sources"][0]["filename"] == "lasa_iot_paper.pdf"
        assert single["sources"][0]["page_number"] == 2

        # 2. Multi-fact question (both block cipher and 1956 GE footprint + structured points)
        multifact = answer_question_from_context(
            question="What are the block cipher and gate equivalent footprint?",
            document_ids=[doc_a],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert multifact["is_grounded"] is True
        assert "simon" in multifact["answer"].lower()
        assert "1956" in multifact["answer"]
        assert "56 GE." not in multifact["answer"] or "1956 GE" in multifact["answer"]
        assert all(s["page_number"] in (1, 2, 3) for s in multifact["sources"])

        # 3. Cross-page + Cross-document interference prevention on TON_IoT query
        cross = answer_question_from_context(
            question="What authenticated encryption and F1 score are reported on TON_IoT telemetry?",
            document_ids=[doc_a, doc_b],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert cross["is_grounded"] is True
        assert "ascon-128" in cross["answer"].lower()
        assert "98.4" in cross["answer"]
        assert "aes-256" not in cross["answer"].lower()
        assert all(s["filename"] == "lasa_iot_paper.pdf" for s in cross["sources"])

        # 4. Partial missing information identification
        partial = answer_question_from_context(
            question="What are the accuracy and BLEU score?",
            document_ids=[doc_a],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert partial["is_grounded"] is True
        assert "99.1" in partial["answer"]
        assert "not mentioned" in partial["answer"].lower() or "insufficient" in partial["answer"].lower()

        # 5. Architecture multi-layer enumeration
        arch = answer_question_from_context(
            question="What are all four layers of the architecture?",
            document_ids=[doc_a],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert arch["is_grounded"] is True
        arch_low = arch["answer"].lower()
        assert all(layer in arch_low for layer in ("device", "edge", "fog", "cloud"))
        assert arch["sources"][0]["page_number"] == 1

        # 6. No supporting evidence -> strict refusal
        no_ev = answer_question_from_context(
            question="What quantum key distribution hardware did CERN deploy in 1995?",
            document_ids=[doc_a, doc_b],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert no_ev["is_grounded"] is False
        assert "insufficient evidence" in no_ev["answer"].lower()
    finally:
        delete_document_index(doc_a)
        delete_document_index(doc_b)
