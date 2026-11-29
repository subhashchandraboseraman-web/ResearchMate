# ResearchMate Evaluation Report

This document records actual measured results and limitations observed when evaluating **ResearchMate** on two genuine open-access AI/ML/NLP research papers, plus automated test results.

---

## 1. Automated Test Suite Results
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
- **Total Tests:** `23` (`tests/test_ai_end_to_end.py`, `tests/test_chunker.py`, `tests/test_database.py`, `tests/test_ingestion_loader.py`, `tests/test_nlp_guardrails.py`, `tests/test_nlp_quality_and_warnings.py`, `tests/test_pdf_report.py`, `tests/test_pymupdf_extraction.py`, `tests/test_streamlit_app_smoke.py`, `tests/test_ui_imports.py`)
- **UI Coverage:** All 7 sidebar navigation sections, 4 dashboard quick-action buttons, populated multi-page PDF processing, SQLite persistence, and ReportLab PDF export verified via `streamlit.testing.v1.AppTest`.

---

## 2. Paper 1: *Attention Is All You Need* (`arXiv:1706.03762`, 15 Pages)

### Extraction & Summarization
- **Extraction (`pypdf` fallback):** `15` pages, `6,044` words, `26` chunks across Pages `1–15` (`2.04s`).
- **Summarization (`sshleifer/distilbart-cnn-6-6`):** `52.83s` on CPU.
  - **Short Summary:** *"The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs. The model is based on the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]."*
  - **Detailed Summary:** `6` complete-sentence, non-repetitive paragraphs spanning parallelization, Scaled Dot-Product Attention (`√dk`), shared weight matrix, self-attention path lengths, WMT 2014 BLEU evaluation (`Table 3`, `3.5 days` on `8 P100 GPUs`), and positional encoding ablations. Legal boilerplate, author footnotes, References, and Attention Visualizations (Pages `11–15`) were excluded.
- **Keywords (`all-MiniLM-L6-v2` + MMR):** `machine translation`, `attention`, `neural`, `encoder`, `recurrent`, `representations`, `sequence`, `transformer`, `tokens`, `bleu`.

### Semantic Search (5/5 Relevant Pages Retrieved)
1. *"How is Scaled Dot-Product Attention computed and scaled by sqrt(dk)?"* → **Page 4** (`0.633`)
2. *"What BLEU score did the Transformer achieve on WMT 2014 English-to-German?"* → **Page 8** (`0.672`), **Page 9** (`0.524`)
3. *"What optimizer, beta parameters, and warmup steps were used in training?"* → **Page 7** (`0.404`)
4. *"What positional encoding functions are added to input embeddings?"* → **Page 5** (`0.490`), **Page 6** (`0.463`)
5. *"How do self-attention path lengths compare with recurrent and convolutional layers?"* → **Page 6** (`0.692`)

### Question Answering (`google/flan-t5-base`) — Before & After Improvements
| Question | Before Fix | After Fix | Source Citations |
| :--- | :--- | :--- | :--- |
| *"How many encoder and decoder layers are in the base Transformer model?"* | `Insufficient evidence.` | **`Six.`** (`Grounded=True`) | **Page 3** |
| *"What BLEU score did the big Transformer achieve on WMT 2014 English-to-German?"* | `Insufficient evidence in the provided document.` | **`28.4`** (`Grounded=True`) | **Pages 8, 9** |
| *"What BLEU score did the big Transformer achieve on WMT 2014 English-to-French?"* | `Insufficient evidence...` (context overflow) | **`41.0`** (`Grounded=True`) | **Pages 8, 9, 7** |
| *"What dropout rate Pdrop was used for the base model?"* | `Insufficient evidence...` (Table 3 overflow) | **`0.1`** (`Grounded=True`) | **Pages 9, 8** |
| *"What is the Transformer architecture and why does it avoid recurrence?"* | Partial fragment | **`based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.`** (`Grounded=True`) | **Pages 3, 1, 2, 8** |
| *"What BLEU score did the Transformer achieve on Chinese-to-Japanese translation?"* | Guessed `41.0` | **Abstained (`Insufficient evidence...`)** (`Grounded=False`) | **Pages 8, 9** |
| *"What ImageNet top-1 classification accuracy did the Transformer achieve?"* | — | **Abstained (`Insufficient evidence...`)** (`Grounded=False`) | **Pages 3, 8** |
| *"What was the stock price of Tesla in 2024?"* | Abstained | **Abstained (`Insufficient evidence...`)** (`Grounded=False`) | Below threshold (`0.0802`) |

### PDF Report Export
- Exported `ResearchMate_Report_Attention_Is_All_You_Need_1706.03762.pdf` (`5,301` bytes, `2` pages) containing metadata, summaries, keywords, and Q&A citations.

---

## 3. Paper 2: *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (`arXiv:2005.11401`, 19 Pages)

### Extraction, Summary & Keywords
- **Extraction:** `19` pages, `9,771` words, `41` chunks, `0` quality warnings.
- **Short Summary:** *"Pre-trained neural language models have been shown to store factual knowledge in their parameters. But their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks."*
- **Detailed Summary:** `6` paragraphs covering neural LM limitations, MIPS retrieval, DPR (`BERTBASE`), `21M` 100-word Wikipedia chunks, MSMARCO/Jeopardy generation, and DPR supervision on NQ/TriviaQA. *(Note: Paragraph 2 included an illustrative caption example from Page 2 Figure 1: `"The Divine Comedy..."`.)*
- **Keywords:** `retrieval`, `computational linguistics`, `pre-trained`, `non-parametric`, `generation`, `memory`, `url anthology`, `models`, `tasks`, `bart`.

### Semantic Search (5/5 Relevant Pages Retrieved)
1. *"What parametric and non-parametric memory components does RAG combine?"* → **Page 6** (`0.6212`)
2. *"How do RAG-Sequence and RAG-Token differ in marginalizing over retrieved documents?"* → **Page 6** (`0.6219`)
3. *"What Natural Questions exact match score does RAG achieve?"* → **Page 6** (`0.5469`)
4. *"How is the Dense Passage Retriever DPR initialized and trained?"* → **Page 3** (`0.3314`)
5. *"What Wikipedia index and number of passages are used for retrieval?"* → **Page 4** (`0.5053`)

### Question Answering & Report Export
- *"What pre-trained seq2seq model and dense retriever does RAG use?"* → **`DPR's`** (`Grounded=True`, Pages `18, 5, 8, 4`; partial—did not also name `BART`)
- *"How many Wikipedia passages or documents are in the non-parametric memory index?"* → **`Insufficient evidence`** (`Grounded=False`, Pages `6, 2, 7, 4`; false abstention even though Page 4 `0.4995` contained `"21M documents"`)
- *"What are the two RAG models compared in the paper?"* → **`equivalent.`** (`Grounded=True`, Pages `8, 6, 7`; weak phrasing from Page 8 prose rather than `RAG-Sequence` / `RAG-Token` on Page 2)
- *"What accuracy did RAG achieve on ImageNet object detection?"* → **Abstained** (`Grounded=False`, `"do not mention ImageNet"`)
- *"What was the closing stock price of Apple in 2025?"* → **Abstained** (`Grounded=False`, max score `0.1084`)
- **PDF Report Export:** `ResearchMate_Report_RAG_2005.11401.pdf` (`4,978` bytes, `2` pages).

---

## 4. Remaining Limitations
1. **Small Local QA Model Capacity (`flan-t5-base`, 250M params):** On complex 19-page papers (`RAG`) or multi-part queries, `flan-t5-base` occasionally gives overly terse/partial spans (`"DPR's"`, `"equivalent."`) or conservatively abstains (`"21M documents"`).
2. **PDF Kerning & Figure Captions (`pypdf` fallback):** Windows Smart App Control blocks `pymupdf`'s native `_mupdf.pyd` binary in `.venv`, so the `pypdf` fallback runs instead; PDFs with tight kerning (`"6identical"` / `"componentpη"`) or inline figure example text (`"The Divine Comedy..."`) can leak into extracted text.
3. **CPU Inference Latency:** Map-reduce summarization across 6 section blocks takes ~`50–60s` on CPU-only hardware.
4. **No OCR for Scanned PDFs:** Image-only scanned PDFs trigger a low-text/scanned warning rather than OCR extraction.
