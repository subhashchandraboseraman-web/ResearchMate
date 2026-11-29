# ResearchMate — AI-Powered Research Paper Summarization, Search, Q&A & Comparison

**ResearchMate** is a local-first, modular **Python** and **Streamlit** application designed for reading, summarizing, searching, auditing, and comparing academic PDF research papers. Built with **Sentence-BERT**, **FAISS**, **Hugging Face Transformers**, **PyMuPDF / pypdf**, **SQLite**, and **Plotly**, it runs completely on CPU without external LLM API keys and keeps every summary, answer, and comparison strictly grounded in extracted source page citations.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Key Features](#4-key-features)
5. [Technology Stack](#5-technology-stack)
6. [System Architecture](#6-system-architecture)
7. [Project Folder Structure](#7-project-folder-structure)
8. [Installation & Setup (Windows)](#8-installation--setup-windows)
9. [How to Run the Application](#9-how-to-run-the-application)
10. [Configuration & Environment Variables](#10-configuration--environment-variables)
11. [Screenshots](#11-screenshots)
12. [Testing & Verification](#12-testing--verification)
13. [Limitations & Future Enhancements](#13-limitations--future-enhancements)
14. [Author & Academic Project Details](#14-author--academic-project-details)

---

## 1. Project Overview

**ResearchMate** provides an end-to-end 8-page academic workspace (**Dashboard**, **Upload Research Paper**, **AI Summarization**, **Paper Comparison**, **Ask ResearchMate**, **Semantic Search**, **Research History**, and **Settings**) to help students, researchers, and engineers process multi-page technical manuscripts efficiently.

All uploaded PDFs are validated, extracted page by page with automatic broken-word and header cleanup, segmented into overlapping word chunks with exact `page_number` preservation, indexed into per-document **FAISS** vector stores, and persisted in a local **SQLite** database (`data/researchmate.db`). Every downstream summary, semantic search result, RAG answer, and multi-paper comparison matrix traces its evidence directly back to source PDF filenames and page numbers.

---

## 2. Problem Statement

Academic literature grows rapidly, yet reading and synthesizing multi-page research papers remains time-consuming and error-prone:
- **Keyword search limitations:** Traditional Ctrl+F search misses conceptual synonyms and paraphrases across technical sections.
- **Unconstrained LLM hallucinations:** Generic chatbots frequently invent citations, blend facts from different papers, or fabricate numerical results and missing sections.
- **Manual multi-paper synthesis:** Comparing objectives, methodologies, models, datasets, metrics, and limitations across multiple PDFs requires repetitive manual cross-referencing.

---

## 3. Objectives

- Build an intuitive multi-page **Streamlit** dashboard for managing and analyzing academic research PDFs.
- Extract clean, page-numbered text with **PyMuPDF** (and pure-Python **pypdf** fallback) while handling ligatures, broken PDF spacing, headers/footers, and scanned/encrypted PDF warnings.
- Generate **11-section structured summaries** (`Short`, `Medium`, `Detailed`) and semantic keywords with exact page citations and explicit missing-section detection.
- Implement **FAISS + Sentence-BERT Semantic Search** and **Context-Grounded RAG Question Answering** with anti-hallucination thresholds and multi-part decomposition.
- Enable **Multi-Paper Comparison** for **2 to 5 papers**, including cross-paper similarities, differences, research gaps, interactive **Plotly** analytics, and **PDF / DOCX** report exports.

---

## 4. Key Features

### 🔍 Semantic Search
- Searches per-document `faiss.IndexFlatIP` cosine-similarity indexes built using normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Supports **Single-Document** filtering and **All Processed Papers** cross-document search with configurable minimum similarity thresholds (`default: 0.30`).
- Ranks matching passages with exact PDF filenames, `Page X` badges, similarity scores, and sentence-level matched snippets.

### 💬 AI Question Answering (RAG)
- Powered by `google/flan-t5-base` paired with document-aware FAISS retrieval, same-page neighbor continuation, and Sentence-BERT sentence reranking.
- Decomposes multi-part security queries and N-dimensional questions (e.g., *"affect physical safety, production operations, and maintenance scheduling"*) into dedicated per-dimension sections.
- Enforces strict anti-hallucination guardrails:
  - Similarity threshold gating (`Insufficient evidence` abstention below threshold).
  - Bibliography chunk filtering (`[1] Author...` exclusion).
  - Unmatched proper-noun, acronym, and 4-digit year abstention (`_find_ungrounded_entities`).
  - Three-tier epistemic separation (*Direct statement*, *Reasonable inference*, *Information not available*).
- Displays expandable **Source Page References & Supporting Passages** plus **RAG Retrieval Debug Info** and saves Q&A history in SQLite.

### 📝 Structured AI Summarization
- Separates detected Page 1 paper titles from the abstract (`paper_title`) and synthesizes **11 structured sections**:
  1. *Abstract Summary*
  2. *Research Problem*
  3. *Research Objectives*
  4. *Proposed Methodology*
  5. *Dataset Description*
  6. *Technologies and Algorithms Used*
  7. *Experimental Results*
  8. *Key Findings*
  9. *Research Limitations*
  10. *Conclusion*
  11. *Future Research Directions*
- Supports **Short**, **Medium**, and **Detailed** summary modes using `sshleifer/distilbart-cnn-6-6` chunk-based synthesis and acronym hallucination checks.
- Explicitly flags absent factual sections instead of inventing content, preserves source page badges & verbatim excerpts, extracts semantic keywords via Maximal Marginal Relevance (MMR), persists **Summary History** in SQLite, and exports styled **PDF** and **DOCX** reports.

### ⚖️ Multi-Paper Comparison
- Compares **2 to 5 processed research papers** across **9 dimensions** (*Research objectives, Problem statements, Methodologies, Algorithms and models, Datasets, Experimental results, Strengths, Limitations, Future research directions*).
- Generates a structured **Comparison Matrix** with exact `(filename Page X)` citations and marks absent evidence explicitly as `"Not reported in the uploaded paper"`.
- Identifies cross-paper **Similarities**, **Differences**, and evidence-backed **Research Gaps** with source citations.
- Renders interactive **Plotly** visualizations (*Cross-Paper Semantic Similarity Heatmap*, *Reported Dimensions vs. Page Scope*, and *Dimension Evidence Coverage Heatmap*), persists **Comparison History** in SQLite, and exports **PDF** and **DOCX** comparison reports.

### Workspace Management & Export
- **📊 Dashboard:** Real-time SQLite KPI cards, quick navigation actions, recent paper status cards, and Plotly page/chunk distribution chart.
- **📄 Upload Research Paper:** Drag-and-drop PDF upload with `50 MB` safety cap, `%PDF` header check, SHA-256 deduplication, encrypted/scanned PDF detection, and automatic failed-upload cleanup.
- **🗂️ Research History & ⚙️ Settings:** Document status table, combined **ReportLab PDF** export, safe deletion (`data/uploads/` + FAISS + SQLite), and configurable chunking/retrieval/model settings with live dependency diagnostics.

---

## 5. Technology Stack

| Layer | Technologies Used (`requirements.txt` & `src/`) |
| :--- | :--- |
| **Language & Runtime** | Python (`3.11`–`3.13`, tested on `3.13.12`) |
| **Web Frontend & Styling** | `streamlit>=1.39.0`, custom CSS (`assets/styles.css`), `.streamlit/config.toml` |
| **PDF Ingestion & Text Cleanup** | `pymupdf>=1.24.0` (primary), `pypdf>=4.0.0` (automatic fallback), vocabulary-backed `repair_pdf_spacing` |
| **Embeddings & Vector Store** | `sentence-transformers>=3.1.0` (`all-MiniLM-L6-v2`), `faiss-cpu>=1.8.0` (`IndexFlatIP`) |
| **Generative NLP Models (Local CPU)** | `transformers>=4.45.0`, `torch>=2.3.0`, `sentencepiece>=0.2.0` (`sshleifer/distilbart-cnn-6-6`, `google/flan-t5-base`) |
| **Data Processing & Visualization** | `pandas>=2.2.0`, `numpy>=1.26.4,<3.0.0`, `scikit-learn>=1.5.0`, `plotly>=5.24.0` |
| **Database & Persistence** | Python built-in `sqlite3` (`data/researchmate.db`) + local FAISS index files |
| **Document Export** | `reportlab>=4.2.0` (PDF reports), `python-docx>=1.1.0` (Word `.docx` reports) |
| **Automated Testing** | `pytest>=8.3.0`, `streamlit.testing.v1.AppTest` |

---

## 6. System Architecture

```mermaid
flowchart TB
    User["User (Web Browser)"] --> UI["Streamlit Multi-Page App (app.py & src/ui/)"]

    subgraph Ingestion["1. Document Ingestion Pipeline"]
        UI --> Loader["src/ingestion/pdf_loader.py\n(50 MB Guard, %PDF Check, SHA-256)"]
        Loader --> Extractor["src/ingestion/text_extractor.py\n(PyMuPDF / pypdf, Broken-Word Repair, Scanned & Encryption Checks)"]
        Extractor --> Chunker["src/ingestion/chunker.py\n(350-Word Windows, 60-Word Overlap, Exact Page Numbers)"]
    end

    subgraph AI["2. Local NLP & RAG Engines (CPU)"]
        Chunker --> Embedder["src/nlp/vector_store.py\n(all-MiniLM-L6-v2 + FAISS IndexFlatIP)"]
        Chunker --> StructSum["src/nlp/structured_summarizer.py\n(11 Sections, DistilBART + Page Citations)"]
        Chunker --> Keywords["src/nlp/keyword_extractor.py\n(Sentence-BERT + MMR Ranking)"]
        Embedder --> Search["Semantic Search\n(Document-Scoped & Cross-Paper)"]
        Embedder --> QA["src/nlp/qa_engine.py\n(RAG Reranking, Multi-Dimension Decomposition & FLAN-T5-base)"]
        StructSum --> Comparator["src/nlp/paper_comparator.py\n(2-5 Paper Matrix, Similarities, Differences & Research Gaps)"]
        Embedder --> Comparator
    end

    subgraph Storage["3. Persistence & Exports"]
        DB[("SQLite (data/researchmate.db)\ndocuments, chunks, summaries, summary_history,\nkeywords, qa_history, comparison_history, app_settings")]
        FAISS[("FAISS Store (data/faiss_indexes/)\ndoc_<id>.faiss & doc_<id>_meta.json")]
        Exports["src/reports/\npdf_report.py (ReportLab) & docx_report.py (python-docx)"]
    end

    Chunker --> DB
    Embedder --> FAISS
    StructSum --> DB
    Keywords --> DB
    QA --> DB
    Comparator --> DB
    DB --> Exports
    Exports --> UI
```

---

## 7. Project Folder Structure

```text
ResearchMate/
├── app.py                              # Main Streamlit entry point & 8-page router
├── requirements.txt                    # Python package dependencies
├── .gitignore                          # Excludes .venv, data/*.db*, uploads, FAISS indexes & secrets
├── .streamlit/
│   └── config.toml                     # Light theme, 50 MB upload cap, XSRF protection & headless mode
├── assets/
│   └── styles.css                      # Navy, white, and electric-blue academic CSS styling
├── config/
│   ├── __init__.py
│   └── settings.py                     # Workspace directories, NAV_PAGES & default NLP/chunk settings
├── data/                               # Local runtime storage (gitignored except .gitkeep)
│   ├── uploads/.gitkeep                # Stored uploaded PDFs
│   ├── faiss_indexes/.gitkeep          # Per-document FAISS indexes & metadata JSONs
│   └── reports/.gitkeep                # Report placeholder directory
├── docs/                               # Project & viva documentation
│   ├── architecture.md
│   ├── demo_guide.md
│   ├── deployment_guide.md
│   ├── evaluation_report.md
│   ├── manual_testing_checklist.md
│   ├── modules.md
│   └── screenshots/README.md
├── src/
│   ├── database/
│   │   ├── db_manager.py               # SQLite schema initialization & safe column migrations
│   │   └── repositories.py             # CRUD & history persistence functions
│   ├── ingestion/
│   │   ├── pdf_loader.py               # File validation, sanitization, hashing & safe deletion
│   │   ├── text_extractor.py           # PyMuPDF / pypdf extraction, spacing repair & quality checks
│   │   └── chunker.py                  # Page-preserving overlapping text chunker
│   ├── nlp/
│   │   ├── engine_status.py            # Dependency & OCR availability checks
│   │   ├── keyword_extractor.py        # MMR semantic keyphrase extractor
│   │   ├── model_errors.py             # Actionable Hugging Face loading error formatter
│   │   ├── paper_comparator.py         # Multi-paper (2–5) comparison & gap analysis
│   │   ├── qa_engine.py                # Context-grounded RAG Q&A engine
│   │   ├── structured_summarizer.py    # Structured 11-section academic summarizer
│   │   ├── summarizer.py               # Legacy DistilBART map-reduce summarizer & text cleaner
│   │   └── vector_store.py             # Sentence-BERT embeddings & FAISS retrieval
│   ├── reports/
│   │   ├── pdf_report.py               # ReportLab PDF research & comparison report builder
│   │   └── docx_report.py              # python-docx Word research & comparison report builder
│   └── ui/
│       ├── components.py               # Reusable headers, KPI cards, badges, pills & empty states
│       ├── theme.py                    # Sidebar navigation (8 pages) & workspace status panel
│       └── pages/
│           ├── dashboard.py            # KPIs, quick actions, recent papers & Plotly bar chart
│           ├── upload.py               # PDF upload, validation, processing & chunk preview
│           ├── summarization.py        # 11-section summary UI, length modes, history & exports
│           ├── comparison.py           # 2–5 paper comparison matrix, charts, history & exports
│           ├── chat.py                 # Ask ResearchMate RAG chat interface & debug inspector
│           ├── semantic_search.py      # Semantic passage retrieval & similarity filtering
│           ├── history.py              # Uploaded paper management & full PDF report export
│           └── settings_page.py        # Configurable pipeline parameters & system diagnostics
└── tests/                              # Automated pytest suite (14 test modules, 40 tests)
```

---

## 8. Installation & Setup (Windows)

**Prerequisites:** Python `3.11`–`3.13` (recommended) and ~`4 GB+` RAM for local Hugging Face inference.

1. **Open PowerShell in the project root folder:**
   ```powershell
   cd "<path-to-ResearchMate>"
   ```

2. **Create and activate a Python virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke `.venv\Scripts\python.exe` directly.)*

3. **Upgrade `pip` and install required dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

> **First-Run Model Download Note:** The first time Summarization, Semantic Search, Question Answering, or Paper Comparison runs, Hugging Face downloads `sentence-transformers/all-MiniLM-L6-v2`, `sshleifer/distilbart-cnn-6-6`, and `google/flan-t5-base` (~1.5 GB total) into the user's local Hugging Face cache. Subsequent runs execute offline on CPU.

---

## 9. How to Run the Application

Launch the Streamlit server from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Once started, open your web browser at:
- **`http://localhost:8501`**

*(See [Deployment Guide](docs/deployment_guide.md) for instructions on deploying to Streamlit Community Cloud or Docker / Hugging Face Spaces.)*

---

## 10. Configuration & Environment Variables

- **No External API Keys Required:** ResearchMate does **not** use OpenAI, Anthropic, Gemini, or cloud vector API keys, so no `.env` or `.streamlit/secrets.toml` secrets are needed.
- **Runtime Configuration (`config/settings.py` & Settings Page):**
  - Default settings stored persistently in SQLite (`app_settings` table):
    - `chunk_size_words`: `350`
    - `chunk_overlap_words`: `60`
    - `top_k_results`: `4`
    - `similarity_threshold`: `0.30`
    - `search_similarity_threshold`: `0.30`
    - `summarization_model`: `sshleifer/distilbart-cnn-6-6`
    - `embedding_model`: `sentence-transformers/all-MiniLM-L6-v2`
    - `qa_model`: `google/flan-t5-base`
- **Optional Environment Variable:**
  - `HF_HUB_DISABLE_XET=1` is set by default in `config/settings.py` for reliable Hugging Face model weight downloads on Windows.
- **Streamlit Server Config (`.streamlit/config.toml`):**
  - Enforces a `50 MB` per-file upload limit (`maxUploadSize = 50`), XSRF protection (`enableXsrfProtection = true`), disabled telemetry (`gatherUsageStats = false`), and `headless = true`.

---

## 11. Screenshots

Presentation screenshots are not yet committed to `docs/screenshots/`. Following [docs/screenshots/README.md](docs/screenshots/README.md), capture and save them from your running local app (`http://localhost:8501`) using the filenames below:

| Module | Target File Path | Description |
| :--- | :--- | :--- |
| **Dashboard** | `docs/screenshots/01_dashboard.png` | Real SQLite KPIs, Quick Actions, Recent Papers, and Plotly Chunk Distribution |
| **Upload Research Paper** | `docs/screenshots/02_upload_extracted.png` | PDF file validation, processing progress, and extracted chunk preview |
| **AI Summarization** | `docs/screenshots/03_summarization_keywords.png` | 11-section structured breakdown, Short/Medium/Detailed selector, and keyword chart |
| **Semantic Search** | `docs/screenshots/04_semantic_search.png` | Ranked passages with cosine similarity scores and `Page X` badges |
| **Ask ResearchMate** | `docs/screenshots/05_chat_qa_citations.png` | Grounded RAG answer, epistemic badges, and source page citations |
| **Research History** | `docs/screenshots/06_history_report.png` | Uploaded papers table, delete controls, and ReportLab PDF export |
| **Paper Comparison** | `docs/screenshots/07_paper_comparison.png` | 9-dimension Comparison Matrix, Research Gaps, and Plotly heatmaps |

---

## 12. Testing & Verification

ResearchMate includes **14 automated test modules (`40` tests)** covering PDF ingestion, security/path guards, text cleanup, chunking, SQLite persistence, Semantic Search, RAG Q&A, 11-section Structured Summarization, Multi-Paper Comparison, PDF/DOCX exports, and Streamlit `AppTest` navigation across all 8 pages.

Run the complete test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified run summary:
- **`40 passed, 0 failed`** (`7` library deprecation warnings from `faiss`/`importlib.metadata`, runtime `120.20s` on CPU).
- Additional qualitative evaluation records on genuine academic papers (*Attention Is All You Need* and *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*) are documented in [Evaluation Report](docs/evaluation_report.md), and manual verification steps are listed in [Manual Testing Checklist](docs/manual_testing_checklist.md).

---

## 13. Limitations & Future Enhancements

### Current Limitations
- **CPU Inference Latency & RAM:** Loading `all-MiniLM-L6-v2`, `distilbart-cnn-6-6`, and `flan-t5-base` locally on CPU requires ~4 GB+ RAM; fresh multi-section summarization and multi-paper comparison take ~30–90 seconds on CPU-only machines.
- **PDF Layout & Fallback Extraction:** On Windows environments where native `PyMuPDF` binaries are restricted, the pure-Python `pypdf` fallback runs; complex multi-column tables and fragmented PDF font spacing (rare broken tokens or hyphenation across lines) can reduce raw extraction clarity.
- **Scanned / Encrypted PDFs:** Password-protected PDFs are rejected cleanly with a prompt to unlock first, and image-only scanned PDFs trigger a warning unless optional host OCR (`tesseract` + `pytesseract`) is installed.
- **Local Filesystem Persistence on Free Cloud Hosts:** On stateless platforms (such as Streamlit Community Cloud), SQLite (`data/researchmate.db`), uploaded PDFs, and FAISS indexes reset when containers restart unless backed by a persistent disk or external database/object storage.

### Future Enhancements
- Add external cloud storage adapters (PostgreSQL / pgvector + S3-compatible bucket storage) for multi-user cloud deployments.
- Integrate layout-aware PDF table parsing (`pdfplumber` / table extraction models) for dense multi-column experimental results tables.
- Add GPU/ONNX runtime acceleration and optional quantized local LLMs for faster summarization and complex cross-paper synthesis.
- Support BibTeX / RIS citation export alongside PDF and DOCX reports.

---

## 14. Author & Academic Project Details

- **Project Title:** ResearchMate — AI-Powered Research Paper Summarization, Search, Question Answering & Comparison
- **Author:** Subhash Chandra Bose R *(GitHub: [@subhashchandraboseraman-web](https://github.com/subhashchandraboseraman-web/ResearchMate))*
- **Department:** Artificial Intelligence & Machine Learning
- **Institution:** Mahendra Engineering College
- **Academic Year:** 2026–2027
- **Project Category:** Third-Year AI&ML Engineering Project
