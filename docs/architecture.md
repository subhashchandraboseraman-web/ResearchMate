# ResearchMate System Architecture

## Overview
ResearchMate is a local-first, modular NLP and retrieval-augmented academic research assistant built with **Python**, **Streamlit**, **PyMuPDF / pypdf**, **Hugging Face Transformers**, **Sentence-BERT**, **FAISS**, **SQLite**, and **ReportLab**. All inference runs locally on CPU without external LLM API keys.

## Architecture Diagram

```mermaid
flowchart TB
    User["User (Browser / Streamlit UI)"] --> UI["Streamlit Frontend (Navy, White & Light Blue Theme)"]

    subgraph Core["Modular Python Backend (src/)"]
        UI --> Loader["src/ingestion/pdf_loader.py\n(Validation, SHA-256 Deduplication, Disk Save)"]
        Loader --> Extractor["src/ingestion/text_extractor.py\n(PyMuPDF + pypdf Fallback, Header/Ligature Cleanup, Scanned PDF Warnings)"]
        Extractor --> Chunker["src/ingestion/chunker.py\n(Overlapping Word Chunks with Page Numbers)"]

        Chunker --> Summarizer["src/nlp/summarizer.py\n(Section-Aware DistilBART Map-Reduce + Sentence Deduplication)"]
        Chunker --> Keywords["src/nlp/keyword_extractor.py\n(Sentence-BERT + MMR Keyphrase Scoring)"]
        Chunker --> VectorStore["src/nlp/vector_store.py\n(all-MiniLM-L6-v2 Embeddings + FAISS IndexFlatIP)"]

        UI --> Search["Semantic Search"]
        Search --> VectorStore

        UI --> QA["src/nlp/qa_engine.py\n(FAISS Top-K + SBERT Sentence Reranking + Entity Grounding + FLAN-T5-base)"]
        VectorStore --> QA
        QA --> Citations["Source Document & Exact Page Number Citations"]
    end

    subgraph Storage["Persistence & Reporting"]
        SQLite[("SQLite (data/researchmate.db)\ndocuments, chunks, summaries, keywords, qa_history, app_settings")]
        FAISSFiles[("FAISS Indexes (data/faiss_indexes/)\ndoc_<id>.faiss & doc_<id>_meta.json")]
        Reports["src/reports/pdf_report.py\n(ReportLab Academic PDF Export)"]
    end

    Extractor --> SQLite
    Summarizer --> SQLite
    Keywords --> SQLite
    VectorStore --> FAISSFiles
    QA --> SQLite
    SQLite --> Reports
    Reports --> UI
```

## Anti-Hallucination & Grounding Pipeline
1. **Cosine Similarity Gate**: Retrieved FAISS chunks below `similarity_threshold` (default `0.30`) trigger an explicit *"Insufficient evidence"* response without invoking text generation.
2. **Bibliography Exclusion & Sentence Reranking**: Pure reference-list chunks are filtered when content chunks exist; candidate sentences across top hits (including same-page adjacent chunk continuations) are reranked with `all-MiniLM-L6-v2` and metric/compound cues.
3. **Entity / Qualifier Verification**: Unmatched proper nouns, capitalized hyphenated qualifiers (e.g., `Chinese-to-Japanese`), acronyms, and 4-digit years absent from retrieved passages trigger abstention instead of guessing.
4. **Source Page Traceability**: Every chunk and Q&A citation preserves exact `(filename, page_number, score, excerpt)` metadata.
