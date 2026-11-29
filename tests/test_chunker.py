"""Unit tests for overlapping text chunking and page metadata preservation."""

import pytest

from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.text_extractor import ExtractedPage, clean_extracted_text


def test_clean_extracted_text_joins_hyphenated_breaks():
    raw = "neural net-\nwork   models\n\n\nare   effective."
    cleaned = clean_extracted_text(raw)
    assert "neural network" in cleaned
    assert "\n\n\n" not in cleaned


def test_chunk_extracted_pages_preserves_page_numbers():
    pages = [
        ExtractedPage(page_number=1, text=" ".join([f"w{i}" for i in range(120)]), word_count=120),
        ExtractedPage(page_number=2, text=" ".join([f"p{i}" for i in range(50)]), word_count=50),
    ]
    chunks = chunk_extracted_pages(pages, chunk_size_words=60, overlap_words=15)
    assert len(chunks) == 4
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 1
    assert chunks[-1]["page_number"] == 2


def test_chunk_extracted_pages_rejects_invalid_overlap():
    pages = [ExtractedPage(page_number=1, text="hello world", word_count=2)]
    with pytest.raises(ValueError):
        chunk_extracted_pages(pages, chunk_size_words=50, overlap_words=50)
