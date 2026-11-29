# ResearchMate Module Descriptions

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `app.py` | Streamlit application entry point, SQLite/directory initialization, CSS injection, and 7-page router. |
| `.streamlit/config.toml` | Light academic Streamlit base theme (`#1D4ED8` accent, `#F4F8FD` canvas, `#0F172A` text). |
| `assets/styles.css` | Custom CSS for deep-navy sidebar, white KPI/content cards, keyword pills, chat bubbles, passage cards, and responsive breakpoints. |
| `config/settings.py` | Central paths (`data/`, `assets/`), `NAV_PAGES`, `HF_HUB_DISABLE_XET=1`, and default chunking/retrieval/model configuration. |

## Core Backend (`src/`)

### 1. Ingestion (`src/ingestion/`)
- **`pdf_loader.py`**: Sanitizes filenames, validates `%PDF` headers, computes SHA-256 hashes for deduplication, formats file sizes, and saves uploaded PDFs to `data/uploads/`.
- **`text_extractor.py`**: Extracts page-by-page text using **PyMuPDF (`fitz`)** with an automatic pure-Python **`pypdf`** fallback when native binaries are blocked; normalizes ligatures, joins wrapped lines, removes repeated headers/footers and boilerplate lines, and provides `assess_extraction_quality()` warnings for scanned or low-text PDFs.
- **`chunker.py`**: Splits extracted `ExtractedPage` objects into overlapping word windows (`chunk_size_words=350`, `overlap_words=60`) while preserving exact `page_number` metadata.

### 2. NLP & Vector Retrieval (`src/nlp/`)
- **`engine_status.py`**: Safely checks importability of `pymupdf`, `pypdf`, `transformers`, `sentence_transformers`, `faiss`, `torch`, `sentencepiece`, `reportlab`, and `plotly`.
- **`model_errors.py`**: Formats clear, actionable `RuntimeError` messages when Hugging Face models fail to download or load.
- **`summarizer.py`**: Section-aware summarization using `sshleifer/distilbart-cnn-6-6` (`AutoTokenizer` + `AutoModelForSeq2SeqLM`). Filters author/legal noise and `References`/`Appendix` sections, samples up to 6 balanced body blocks across long papers, trims broken trailing fragments, deduplicates near-identical sentences via Jaccard similarity, and generates both `detailed_summary` and concise `short_summary`.
- **`keyword_extractor.py`**: Extracts 1-gram/2-gram candidate phrases (excluding domain/venue boilerplate) and ranks top diverse keyphrases using `sentence-transformers/all-MiniLM-L6-v2` Maximal Marginal Relevance (MMR).
- **`vector_store.py`**: Encodes chunks with `all-MiniLM-L6-v2` into normalized float32 vectors, builds and persists per-document `faiss.IndexFlatIP` indexes + JSON metadata, performs single- or multi-document `semantic_search()`, and provides `get_adjacent_chunk()` and `encode_texts_for_rerank()`.
- **`qa_engine.py`**: Executes context-restricted QA with `google/flan-t5-base`, combining FAISS retrieval, bibliography filtering, same-page chunk continuation, Sentence-BERT sentence reranking, entity/year grounding checks, and deduplicated source page citations.

### 3. Database (`src/database/`)
- **`db_manager.py`**: Initializes `data/researchmate.db` SQLite tables (`documents`, `chunks`, `summaries`, `keywords`, `qa_history`, `app_settings`) with foreign keys and legacy default migrations.
- **`repositories.py`**: Provides CRUD and analytics queries (`get_dashboard_stats`, `list_documents`, `save_summary_and_keywords`, `save_qa_entry`, `list_qa_history_for_report`, `update_settings`, etc.).

### 4. Reports (`src/reports/`)
- **`pdf_report.py`**: Compiles document metadata, short/detailed summaries, keywords, and cited Q&A transcripts into a downloadable styled academic PDF via **ReportLab**.

### 5. Frontend (`src/ui/`)
- **`theme.py`** & **`components.py`**: Sidebar navigation (`navigate_to`), CSS injection, KPI cards, status badges, keyword pills, empty states, and dependency notices.
- **`src/ui/pages/`**: Seven dedicated pages:
  1. `dashboard.py` — Welcome banner, real SQLite KPIs, quick actions, recent papers, Plotly chunk/page distribution.
  2. `upload.py` — Drag-and-drop PDF uploader, file metadata, `Process Document`, quality warnings, and chunk preview.
  3. `summarization.py` — Short summary, detailed summary, keyword pills, and Plotly keyword relevance chart.
  4. `chat.py` — Scope selector, user/AI chat bubbles, grounding badges, expandable source page references, and SQLite chat persistence.
  5. `semantic_search.py` — Semantic query form, scope/Top-K controls, ranked passage cards with page badges and similarity scores.
  6. `history.py` — Document history table, status badges, ReportLab PDF report download, and document deletion.
  7. `settings_page.py` — Persistent chunking/retrieval/model settings and live dependency diagnostics table.
