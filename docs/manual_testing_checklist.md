# ResearchMate — Complete Manual Testing Checklist (All 7 Navigation Sections)

Use this checklist before your final college demonstration or viva to verify every module works end-to-end.

---

## Pre-Flight Check
- [ ] Start the app from project root:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  ```
- [ ] Open `http://localhost:8501` in Chrome or Edge.
- [ ] Confirm sidebar **Workspace Status** shows `AI / FAISS Stack: Ready` and `PDF Extractor: PyMuPDF` (or `pypdf Fallback` on Windows Smart App Control systems).

---

## 1. Dashboard (`📊 Dashboard`)
- [ ] **Welcome Hero**: Navy-to-blue gradient banner renders *"Welcome to ResearchMate"* cleanly with readable white text.
- [ ] **KPI Cards**: Four metric cards (*Documents Uploaded*, *Summaries Generated*, *Questions Answered*, *Pages Indexed*) match real SQLite counts (zero fake numbers).
- [ ] **Quick Action Buttons**: Clicking each of the 4 quick-action buttons (*Upload Research Paper*, *AI Summarization*, *Ask ResearchMate*, *Semantic Search*) navigates directly to that section.
- [ ] **Recent Research Papers & Chart**: Uploaded papers show filename, upload timestamp, size, page count, chunk count, and `Processed` green badge; Plotly **Document Chunk Distribution** bar chart renders with legible dark-navy axis labels.

---

## 2. Upload Research Paper (`📄 Upload Research Paper`)
- [ ] **Drag-and-Drop**: Dragging a multi-page `.pdf` file into the dropzone displays **Selected PDF File Details** (filename, size, detected page count, `application/pdf`).
- [ ] **Process Document**: Clicking `⚙️ Process Document` shows progress updates, completes with a green confirmation banner, and immediately updates sidebar `Papers Indexed` and `Stored Chunks`.
- [ ] **Quality Warnings**: Uploading a scanned/image-only or very low-text PDF triggers a clear warning message instead of silently failing.
- [ ] **Chunk Preview & Shortcuts**: Expanding `Preview Extracted Chunks` shows accurate page-tagged text (`Page 1 • Chunk 1`, etc.), and shortcut buttons navigate to **AI Summarization** and **Ask ResearchMate**.

---

## 3. AI Summarization (`📝 AI Summarization`)
- [ ] **Paper Selector**: Dropdown lists all `Processed` documents from SQLite with page counts.
- [ ] **Generate Summary & Keywords**: Clicking `✨ Generate Summary & Keywords` generates and saves real Hugging Face outputs (`sshleifer/distilbart-cnn-6-6`) to SQLite.
- [ ] **Short Summary vs. Detailed Summary**: Short Summary displays a concise overview (`2–4` sentences), while Detailed Summary presents multiple readable, non-repetitive section paragraphs without legal/reference/appendix noise.
- [ ] **Important Keywords**: Keyword pill badges display relevance scores alongside the horizontal Plotly relevance bar chart.

---

## 4. Ask ResearchMate (`💬 Ask ResearchMate`)
- [ ] **Document Scope**: Selecting `All Processed Papers` or an individual paper filters chat scope cleanly.
- [ ] **Grounded Answers**: Submitting an answerable research question via the chat input displays a navy user bubble, a white/light-blue AI bubble with a green `Grounded in Document` badge, and accurate facts/metrics.
- [ ] **Source Page References**: Expanding `📌 Source Page References` displays exact document filename(s), `Page X`, similarity score, and retrieved passage snippet.
- [ ] **Insufficient-Evidence Refusal**: Asking an unrelated question (e.g., stock prices) or an out-of-scope domain question (e.g., an untested language pair or dataset) displays an amber `Insufficient / Unverified` badge and explicitly refuses to guess.
- [ ] **Clear Chat**: Clicking `🗑️ Clear Chat` clears chat history cleanly from SQLite.

---

## 5. Semantic Search (`🔍 Semantic Search`)
- [ ] **Search Form**: Entering a conceptual query, choosing scope and `Max Results`, and clicking `🔍 Search` returns ranked `.rm-passage-card` results.
- [ ] **Page Badges & Scores**: Every passage card displays rank (`#1`, `#2`, ...), source PDF filename, `Page X` pill, and cosine similarity `Score: 0.xxx`.
- [ ] **Conceptual Matching**: Queries using concepts/synonyms (not just exact keywords) retrieve the right section pages.

---

## 6. Research History (`🗂️ Research History`)
- [ ] **History Table**: Displays all uploaded papers with ID, Document Name, Upload Date, Status (`Processed` / `Failed`), Pages, Words, Chunks, and Size.
- [ ] **Quick Actions**: `Summarize` and `Ask Q&A` buttons open the selected paper directly in those views.
- [ ] **PDF Report Download**: Clicking `⬇️ Download Report PDF` downloads `ResearchMate_Report_<name>.pdf` containing metadata, Short & Detailed Summaries, Keywords, and cited Q&A entries.
- [ ] **Delete Document**: Clicking `🗑️ Delete` removes the PDF, SQLite rows, and FAISS index cleanly.

---

## 7. Settings (`⚙️ Settings`)
- [ ] **Parameters Persistence**: Updating Chunk Size, Overlap, Top-K, Similarity Threshold, or Model IDs and clicking `💾 Save Settings` persists values across page reloads (`Reset Defaults` restores defaults).
- [ ] **Validation**: Setting `Chunk Overlap >= Chunk Size` displays a clear validation error without crashing.
- [ ] **System Diagnostics**: Diagnostics table accurately reports `Ready` / `Fallback (pypdf)` / `Installed` / `Connected` status for all components and `researchmate.db`.
