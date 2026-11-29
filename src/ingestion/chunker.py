"""Overlapping text chunking while preserving source page numbers."""

from typing import Any, Dict, List

from src.ingestion.text_extractor import ExtractedPage


def chunk_extracted_pages(
    pages: List[ExtractedPage],
    chunk_size_words: int = 350,
    overlap_words: int = 60,
) -> List[Dict[str, Any]]:
    """Split each page's text into overlapping word chunks with page metadata."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and smaller than chunk_size_words.")

    chunks: List[Dict[str, Any]] = []
    step = chunk_size_words - overlap_words
    chunk_idx = 0

    for page in pages:
        if not page.text:
            continue
        words = page.text.split()
        if len(words) <= chunk_size_words:
            chunks.append(
                {
                    "chunk_index": chunk_idx,
                    "page_number": page.page_number,
                    "word_count": len(words),
                    "content": " ".join(words),
                }
            )
            chunk_idx += 1
            continue

        start = 0
        while start < len(words):
            window = words[start : start + chunk_size_words]
            if not window:
                break
            chunks.append(
                {
                    "chunk_index": chunk_idx,
                    "page_number": page.page_number,
                    "word_count": len(window),
                    "content": " ".join(window),
                }
            )
            chunk_idx += 1
            if start + chunk_size_words >= len(words):
                break
            start += step

    return chunks
