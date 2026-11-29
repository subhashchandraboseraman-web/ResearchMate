"""Tests for Semantic Search relevance ranking, document scoping, and similarity thresholds."""

from pathlib import Path

from config.settings import DEFAULT_SETTINGS
from src.database.db_manager import init_db
from src.database.repositories import get_all_settings, update_settings
from src.nlp.vector_store import build_document_index, delete_document_index, semantic_search


def test_document_specific_and_cross_document_semantic_search():
    doc_iot = 778001
    doc_lasa = 778002
    doc_travel = 778003

    chunks_iot = [
        {
            "chunk_index": 0,
            "page_number": 10,
            "content": (
                "Urban bridge predictive maintenance prioritizes repairs by taking budget "
                "and crew-availability constraints into account as constrained optimization. "
                "Edge IoT gateway nodes protect sensor streams with AES-256 encryption."
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 23,
            "content": (
                "[1] A. Smith, Bridge IoT Survey, 2023. "
                "[2] B. Doe, Edge IoT Security Overview, 2024. "
                "[3] C. Lee, Structural Health Telemetry, 2025."
            ),
        },
    ]
    chunks_lasa = [
        {
            "chunk_index": 0,
            "page_number": 3,
            "content": (
                "The LASA-IIoT Lightweight Encryption Module (LEM) protects industrial edge IoT "
                "hardware using the SIMON-64/128 block cipher with a 1956 GE footprint."
            ),
        }
    ]
    chunks_travel = [
        {
            "chunk_index": 0,
            "page_number": 2,
            "content": (
                "Cochin and Munnar holiday itinerary includes hill station resort stays, "
                "campfire dinners, tea plantation sightseeing, and airport transfers."
            ),
        }
    ]

    try:
        build_document_index(doc_iot, "smart_bridge_iot.pdf", chunks_iot)
        build_document_index(doc_lasa, "lasa_security.pdf", chunks_lasa)
        build_document_index(doc_travel, "travel_brochure.pdf", chunks_travel)

        # 1. Document-specific search must return ONLY chunks from the selected PDF
        scoped = semantic_search(
            query="edge IoT encryption security",
            document_ids=[doc_lasa],
            top_k=5,
            min_similarity=0.25,
        )
        assert len(scoped) == 1
        assert all(item["filename"] == "lasa_security.pdf" for item in scoped)
        assert all(int(item["document_id"]) == doc_lasa for item in scoped)

        # 2. All Processed Papers scope searches across multiple relevant documents
        cross_doc = semantic_search(
            query="edge IoT encryption protection",
            document_ids=[doc_iot, doc_lasa, doc_travel],
            top_k=5,
            min_similarity=0.30,
            filter_unrelated_docs=True,
        )
        returned_files = {item["filename"] for item in cross_doc}
        assert "smart_bridge_iot.pdf" in returned_files
        assert "lasa_security.pdf" in returned_files
        assert "travel_brochure.pdf" not in returned_files

        # 3. Highly specific query suppresses unrelated papers in All-Papers mode
        specific = semantic_search(
            query="LASA-IIoT SIMON-64/128 block cipher footprint",
            document_ids=[doc_iot, doc_lasa, doc_travel],
            top_k=5,
            min_similarity=0.30,
            filter_unrelated_docs=True,
        )
        assert len(specific) == 1
        assert specific[0]["filename"] == "lasa_security.pdf"
        assert specific[0]["page_number"] == 3
        assert "SIMON-64/128" in specific[0]["matched_text"]

        # 4. Conceptual/paraphrased query ranks relevant body passage above references
        paraphrase = semantic_search(
            query="How are repair tasks prioritized under limited funding and staff?",
            document_ids=[doc_iot],
            top_k=2,
            min_similarity=0.30,
        )
        assert len(paraphrase) >= 1
        assert paraphrase[0]["page_number"] == 10
        assert "budget" in paraphrase[0]["matched_text"].lower()
        assert paraphrase[0]["score"] >= 0.30

        # 5. Minimum similarity threshold filters unrelated queries cleanly
        unrelated = semantic_search(
            query="What was the stock price of Tesla in 2024?",
            document_ids=[doc_iot, doc_lasa, doc_travel],
            top_k=5,
            min_similarity=0.30,
            filter_unrelated_docs=True,
        )
        assert unrelated == []
    finally:
        for did in (doc_iot, doc_lasa, doc_travel):
            delete_document_index(did)


def test_search_similarity_threshold_setting_persistence(tmp_path: Path):
    db_file = tmp_path / "search_settings.db"
    init_db(db_file)

    defaults = get_all_settings(db_path=db_file)
    assert float(defaults["search_similarity_threshold"]) == DEFAULT_SETTINGS["search_similarity_threshold"]

    update_settings({"search_similarity_threshold": 0.45}, db_path=db_file)
    updated = get_all_settings(db_path=db_file)
    assert updated["search_similarity_threshold"] == "0.45"
