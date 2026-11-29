"""Unit tests for SQLite database initialization and repository operations."""

from pathlib import Path

from src.database.db_manager import init_db
from src.database.repositories import (
    create_document,
    get_all_settings,
    get_dashboard_stats,
    get_summary_for_document,
    list_documents,
    list_qa_history,
    mark_document_processed,
    save_qa_entry,
    save_summary_and_keywords,
    update_settings,
)


def test_database_lifecycle(tmp_path: Path):
    db_file = tmp_path / "test_researchmate.db"
    init_db(db_file)

    stats = get_dashboard_stats(db_file)
    assert stats["total_documents"] == 0
    assert stats["total_summaries"] == 0
    assert stats["total_questions"] == 0

    doc_id = create_document(
        filename="attention.pdf",
        file_hash="abc123",
        file_path="data/uploads/attention.pdf",
        file_size_bytes=2048,
        db_path=db_file,
    )
    mark_document_processed(
        document_id=doc_id,
        page_count=5,
        word_count=1200,
        chunks=[
            {"chunk_index": 0, "page_number": 1, "word_count": 300, "content": "Transformer architecture"},
            {"chunk_index": 1, "page_number": 2, "word_count": 250, "content": "Self-attention weights"},
        ],
        db_path=db_file,
    )

    save_summary_and_keywords(
        document_id=doc_id,
        short_summary="Introduces the Transformer architecture.",
        detailed_summary="Detailed discussion of self-attention.",
        model_name="sshleifer/distilbart-cnn-12-6",
        keywords=[{"keyword": "self attention", "score": 0.85}],
        db_path=db_file,
    )
    save_qa_entry(
        document_id=doc_id,
        scope_label="attention.pdf",
        question="What architecture is introduced?",
        answer="The Transformer architecture.",
        is_grounded=True,
        sources=[{"filename": "attention.pdf", "page_number": 1, "score": 0.88, "excerpt": "..."}],
        db_path=db_file,
    )

    updated_stats = get_dashboard_stats(db_file)
    assert updated_stats["total_documents"] == 1
    assert updated_stats["processed_documents"] == 1
    assert updated_stats["total_summaries"] == 1
    assert updated_stats["total_questions"] == 1
    assert updated_stats["total_pages"] == 5
    assert updated_stats["total_chunks"] == 2

    docs = list_documents(db_path=db_file)
    assert len(docs) == 1
    assert docs[0]["status"] == "Processed"

    summary = get_summary_for_document(doc_id, db_path=db_file)
    assert summary is not None
    assert summary["keywords"][0]["keyword"] == "self attention"

    qas = list_qa_history(doc_id, db_path=db_file)
    assert len(qas) == 1
    assert qas[0]["sources"][0]["page_number"] == 1

    update_settings({"top_k_results": 6}, db_path=db_file)
    assert get_all_settings(db_path=db_file)["top_k_results"] == "6"
