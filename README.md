# ResearchMate — AI-Powered Research Paper Summarization, Search, Q&A & Comparison

**ResearchMate** is a modular Python and Streamlit academic research workspace for uploading PDF research papers, extracting page-numbered text, generating 11-section structured summaries and semantic keywords, searching conceptually via FAISS, asking context-grounded questions with source page citations, and comparing 2–5 papers side by side with interactive visualizations and PDF/DOCX export.

---

## Key Features

1. **📊 Academic Dashboard**
   - Live SQLite KPIs (*Documents Uploaded*, *Summaries Generated*, *Questions Answered*, *Pages Indexed*), quick-action navigation buttons, recent paper cards, and Plotly page/chunk distribution charts.
2. **📄 Upload Research Paper & Extraction Quality Diagnostics**
   - Multi-PDF drag-and-drop upload with `50 MB` size guard, `%PDF` header validation, SHA-256 deduplication, and collision-safe storage inside `data/uploads/`.
   - Page-by-page extraction (PyMuPDF primary with automatic `pypdf` fallback), ligature normalization, broken-word/hyphen repair (`repair_pdf_spacing`), running header/footer cleanup, encrypted/scanned PDF detection, and `350`-word overlapping chunking (`60`-word overlap) preserving exact PDF `page_number`.
3. **📝 Structured AI Summarization (11 Academic Sections)**
   - Separates detected paper titles from abstracts and synthesizes 11 canonical sections:
     *Abstract Summary, Research Problem, Research Objectives, Proposed Methodology, Dataset Description, Technologies and Algorithms Used, Experimental Results, Key Findings, Research Limitations, Conclusion, Future Research Directions*.
   - **Short**, **Medium**, and **Detailed** summary length modes with source page badges (`Pages X, Y`), expandable verbatim PDF excerpts, explicit unavailable-section detection (zero hallucination), **Summary History** persistence, **Keyword Extraction** (Sentence-BERT MMR + Plotly chart), and styled **PDF / DOCX downloads**.
4. **⚖️ Multi-Paper Research Comparison (2–5 Papers)**
   - Compares **2 to 5** processed PDFs across 9 dimensions (*Research objectives, Problem statements, Methodologies, Algorithms and models, Datasets, Experimental results, Strengths, Limitations, Future research directions*).
   - Builds a **Comparison Matrix** with exact `(filename Page X)` citations, marks missing dimensions explicitly as `"Not reported in the uploaded paper"`, identifies cross-paper similarities, differences, and evidence-backed **Research Gaps**, renders 3 interactive Plotly charts (similarity heatmap, dimension vs. page scope bar chart, evidence coverage heatmap), saves persistent **Comparison History** in SQLite, and exports **PDF & DOCX** reports.
5. **💬 Ask ResearchMate (Grounded RAG Q&A)**
   - Document-specific and **All Processed Papers** scopes with document-aware FAISS retrieval, Sentence-BERT sentence reranking, multi-part dimension/security decomposition, three-tier epistemic grounding, similarity threshold gating (`0.30`), ungrounded entity/year abstention, verbatim supporting passages, and SQLite Q&A history.
6. **🔍 Semantic Search**
   - Conceptual vector search over per-document `faiss.IndexFlatIP` indexes (`sentence-transformers/all-MiniLM-L6-v2`) with configurable minimum similarity filtering and ranked `Page X` cards.
7. **🗂️ Research History & Full Report Export**
   - Document management table, quick **Summarize** / **Ask Q&A** actions, safe file/index deletion, and comprehensive academic **PDF Report** export combining document metadata, structured summaries, keywords, and Q&A records.
8. **⚙️ Settings & Diagnostics**
   - Persistent SQLite configuration for chunk size/overlap, Top-K passages, Q&A & Search similarity thresholds, local Hugging Face model IDs (no API keys required), and runtime dependency status table.

---

## Architecture & Project Structure

Detailed architecture diagrams, module descriptions, evaluation results, and deployment steps are located in `docs/`:
- [System Architecture](docs/architecture.md)
- [Module Descriptions](docs/modules.md)
- [Deployment Guide](docs/deployment_guide.md)
- [Evaluation Report](docs/evaluation_report.md)
- [Manual Testing Checklist](docs/manual_testing_checklist.md)
- [Final Demonstration Guide](docs/demo_guide.md)
- [Screenshots Guide](docs/screenshots/README.md)

```text
ResearchMate/
├── app.py                         # Streamlit entry point & 8-page router
├── .streamlit/config.toml         # Light academic theme, 50 MB upload cap & server security flags
├── assets/styles.css              # Deep Navy, White & Electric Blue custom CSS
├── config/settings.py             # Paths, NAV_PAGES, defaults & HF hub config
├── src/
│   ├── ingestion/
│   │   ├── pdf_loader.py          # PDF validation (size, %PDF header), SHA-256 & safe file cleanup
│   │   ├── text_extractor.py      # Page-level extraction, broken-word repair & encrypted/scanned checks
│   │   └── chunker.py             # Overlapping word chunks preserving exact page numbers
│   ├── nlp/
│   │   ├── summarizer.py          # Legacy section-aware DistilBART map-reduce summarizer & text cleaner
│   │   ├── structured_summarizer.py # 11-section structured summarizer + title separation & page citations
│   │   ├── paper_comparator.py    # 2–5 paper comparison matrix, similarity, differences & gap analysis
│   │   ├── keyword_extractor.py   # Sentence-BERT MMR semantic keyword extraction
│   │   ├── vector_store.py        # Sentence-BERT embeddings & FAISS IndexFlatIP retrieval
│   │   ├── qa_engine.py           # Grounded RAG Q&A with decomposition & anti-hallucination guardrails
│   │   └── engine_status.py       # Runtime dependency verification
│   ├── database/
│   │   ├── db_manager.py          # SQLite schema & migrations (documents, chunks, summaries, history)
│   │   └── repositories.py        # CRUD operations for documents, summaries, comparisons, Q&A & settings
│   ├── reports/
│   │   ├── pdf_report.py          # ReportLab academic analysis & multi-paper comparison PDF exports
│   │   └── docx_report.py         # python-docx academic summary & multi-paper comparison DOCX exports
│   └── ui/
│       ├── theme.py               # Sidebar navigation (8 pages), CSS injection & live workspace status
│       ├── components.py          # Shared KPI cards, headers, badges, empty states & keyword pills
│       └── pages/                 # dashboard, upload, summarization, comparison, chat, semantic_search, history, settings_page
└── tests/                         # Automated pytest suite (unit, RAG, summarization, comparison & AppTest)
```

---

## Core Dependencies

| Package | Purpose |
| :--- | :--- |
| `streamlit`, `plotly`, `pandas`, `numpy` | Interactive multi-page UI, heatmaps/charts, and structured tables |
| `pymupdf`, `pypdf` | Page-level PDF text extraction & pure-Python fallback |
| `transformers`, `torch`, `sentencepiece` | Local Hugging Face summarization (`sshleifer/distilbart-cnn-6-6`) & QA (`google/flan-t5-base`) |
| `sentence-transformers`, `faiss-cpu` | Semantic embeddings (`sentence-transformers/all-MiniLM-L6-v2`) & FAISS cosine retrieval |
| `reportlab`, `python-docx` | Styled PDF and Word (`.docx`) summary & comparison report generation |
| `pytest` | Automated backend, export, and Streamlit `AppTest` UI verification |

---

## Installation & Execution

1. **Create and activate a virtual environment** (Python `3.11`–`3.13` recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On Linux/macOS: `source .venv/bin/activate`)*

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application**:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Open **`http://localhost:8501`** in your browser.

   > **First-Run Cache Note:** On first inference, Hugging Face downloads `all-MiniLM-L6-v2`, `sshleifer/distilbart-cnn-6-6`, and `google/flan-t5-base` (~1.5 GB total) into your local cache; subsequent runs work completely offline without API keys.

---

## Running Automated Tests

Execute the complete automated test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Screenshots & Deployment Guide

- To capture demonstration screenshots across all UI modules, follow [Screenshots Guide](docs/screenshots/README.md).
- For production deployment steps on Streamlit Community Cloud, Docker, or Hugging Face Spaces (including RAM sizing, secrets hygiene, and persistent storage notes), see [Deployment Guide](docs/deployment_guide.md).
