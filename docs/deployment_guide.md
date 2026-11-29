# ResearchMate Deployment Guide

This guide documents production deployment considerations, platform setups, persistent storage behavior, and security checks for **ResearchMate**.

---

## 1. Runtime & Resource Requirements

ResearchMate runs **100% locally** using open-source Hugging Face models on CPU—no external LLM API keys (`OPENAI_API_KEY`, etc.) or paid vector cloud services are required.

| Component | Requirement / Notes |
| :--- | :--- |
| **Python Version** | Python `3.11` – `3.13` |
| **Memory (RAM)** | **4 GB minimum** (8 GB recommended) to hold `all-MiniLM-L6-v2` (~90 MB), `distilbart-cnn-6-6` (~900 MB), and `flan-t5-base` (~990 MB) in memory concurrently |
| **Disk Space** | ~2.5 GB for Python packages + cached Hugging Face weights + uploaded PDFs/FAISS indexes |
| **Ports** | `8501` (Streamlit HTTP server) |
| **Optional OCR** | `tesseract-ocr` OS binary + `pytesseract` only needed if scanning image-only PDFs |

---

## 2. Option A: Deploy to Streamlit Community Cloud

1. Push your cleaned project repository to GitHub (verify `.gitignore` excludes `data/*.db`, `data/uploads/*`, `data/faiss_indexes/*`, `.env`, and `.streamlit/secrets.toml`).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Configure:
   - **Repository**: `<your-github-username>/researchmate`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **Python version**: `3.11` or `3.12`
4. Keep `.streamlit/config.toml` committed (`maxUploadSize = 50`, `enableXsrfProtection = true`, `gatherUsageStats = false`, `headless = true`).
5. Deploy! First launch downloads Hugging Face model weights (~1.5 GB) once into the container cache.

> **Important Cloud Persistence Note (Streamlit Community Cloud):**
> Free-tier Streamlit Cloud containers use **ephemeral local disk** (`data/researchmate.db`, `data/uploads/`, `data/faiss_indexes/`). When a container sleeps or redeploys, uploaded PDFs, FAISS indexes, summary history, and comparison history reset. See Section 5 below for persistent storage options.

---

## 3. Option B: Deploy with Docker / Hugging Face Spaces

Use the following `Dockerfile` layout when deploying to Hugging Face Spaces (Streamlit SDK or Docker SDK), Railway, Render, or an institutional VM:

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p data/uploads data/faiss_indexes data/reports

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
```

- On **Hugging Face Spaces**, set Space hardware to **CPU Basic (16 GB RAM)** or **CPU Upgrade**, which provides ample memory for all three local models and persistent storage when enabled.

---

## 4. Security & Secrets Hygiene Checklist

- **Zero API Keys Needed**: ResearchMate uses open local Hugging Face weights (`sentence-transformers/all-MiniLM-L6-v2`, `sshleifer/distilbart-cnn-6-6`, `google/flan-t5-base`), so no credentials are stored in source files or settings.
- **Upload Validation & Path Traversal Protection**:
  - `validate_pdf_bytes()` enforces non-empty files, `%PDF` header verification, and a `50 MB` upload size limit matching `.streamlit/config.toml`.
  - `sanitize_filename()`, `save_uploaded_pdf()`, and `remove_uploaded_pdf_safe()` constrain file writes and deletions strictly inside `data/uploads/`.
  - Encrypted / password-protected PDFs raise descriptive user-friendly messages and failed temporary uploads are automatically cleaned from disk.
- **Git Hygiene**: `.gitignore` blocks `.env`, `.streamlit/secrets.toml`, `.venv/`, `data/*.db`, `data/uploads/*`, and `data/faiss_indexes/*`.

---

## 5. Persistent Storage Architecture & Production Scaling

Currently, ResearchMate stores runtime state under `data/`:
- `data/researchmate.db`: SQLite database holding `documents`, `chunks`, `summaries`, `summary_history`, `keywords`, `qa_history`, `comparison_history`, and `app_settings`.
- `data/uploads/`: Sanitized SHA-256 prefixed uploaded PDFs.
- `data/faiss_indexes/`: Per-document `doc_<id>.faiss` + `doc_<id>_meta.json` vector indexes.

For multi-user or cloud deployments that require durability across restarts:
1. Mount a persistent disk volume onto `/app/data` (Docker/VM/Kubernetes PVC), **or**
2. Back `documents`, `summary_history`, `comparison_history`, and `qa_history` with managed PostgreSQL and store PDFs/FAISS artifacts in S3/GCS object storage (`faiss` indexes can also be rebuilt on demand directly from stored text `chunks`).
