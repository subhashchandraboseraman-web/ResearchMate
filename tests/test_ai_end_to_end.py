"""End-to-end AI verification test suite using locally cached models and real PDF text."""

from io import BytesIO
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.text_extractor import extract_pages_with_pymupdf
from src.nlp.keyword_extractor import extract_important_keywords
from src.nlp.qa_engine import answer_question_from_context
from src.nlp.summarizer import generate_paper_summaries
from src.nlp.vector_store import build_document_index, delete_document_index, semantic_search


def _build_3page_research_pdf(target_path: Path) -> None:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)

    page_lines = [
        [
            "ResearchMate Study: Grounded Retrieval-Augmented Generation for Academic PDFs",
            "Page 1 - Abstract and Introduction:",
            "Modern scientific research produces thousands of lengthy technical papers each week.",
            "Researchers often struggle to locate specific methodologies, datasets, and quantitative",
            "results inside twenty-page PDF manuscripts. Traditional keyword search misses semantic",
            "synonyms, while unconstrained language models frequently hallucinate unsupported citations.",
            "To solve this problem, we introduce a lightweight CPU-friendly NLP pipeline built on",
            "page-level PDF extraction, overlapping text chunking, and dense vector indexing.",
            "Every extracted chunk preserves its original PDF page number so downstream answers",
            "remain fully auditable by students and faculty reviewers.",
        ],
        [
            "Page 2 - Methodology and Semantic Vector Architecture:",
            "Each uploaded document is segmented into overlapping windows of 350 words with a",
            "60-word stride so sentences spanning chunk boundaries retain context. Next, each chunk",
            "is encoded into a 384-dimensional normalized vector using the Sentence-BERT model",
            "all-MiniLM-L6-v2. These embeddings are stored inside a FAISS IndexFlatIP vector store",
            "for exact cosine similarity retrieval. For document summarization, chunks are grouped",
            "into balanced sections and processed with DistilBART using map-reduce generation.",
            "Key technical terms are scored via Maximal Marginal Relevance over candidate n-grams.",
        ],
        [
            "Page 3 - Experimental Evaluation and Conclusions:",
            "We evaluated our pipeline on a curated benchmark of 120 peer-reviewed machine learning",
            "and biomedical research papers collected from arXiv between 2022 and 2025.",
            "Using FLAN-T5-base restricted exclusively to top-k retrieved context passages with a",
            "cosine similarity threshold of 0.30, the system achieved an F1 score of 84.6 percent",
            "and an exact page-citation recall of 92.0 percent. Crucially, out-of-scope questions",
            "were rejected with an insufficient-evidence response, reducing fabricated claims by",
            "68 percent compared with ungrounded prompting on the same CPU hardware.",
        ],
    ]

    for lines in page_lines:
        y = 740
        for line in lines:
            c.drawString(54, y, line)
            y -= 20
        c.showPage()

    c.save()
    target_path.write_bytes(buf.getvalue())


def test_full_ai_pipeline_on_extracted_pdf(tmp_path: Path):
    pdf_path = tmp_path / "grounded_rag_study.pdf"
    _build_3page_research_pdf(pdf_path)

    pages = extract_pages_with_pymupdf(pdf_path)
    assert len(pages) == 3

    chunks = chunk_extracted_pages(pages, chunk_size_words=350, overlap_words=60)
    assert [c["page_number"] for c in chunks] == [1, 2, 3]

    doc_id = 666001
    try:
        indexed = build_document_index(doc_id, pdf_path.name, chunks)
        assert indexed == 3

        # 1. Three distinct semantic search queries
        search_cases = [
            ("Why do unconstrained language models fail on twenty-page PDFs?", 1),
            ("Which Sentence-BERT model and FAISS index type are used?", 2),
            ("What F1 score and citation recall were achieved on arXiv papers?", 3),
        ]
        for query, expected_page in search_cases:
            hits = semantic_search(query, [doc_id], top_k=3)
            assert hits
            print(
                f"\n[SEARCH] '{query}' -> Top: {hits[0]['filename']} Page {hits[0]['page_number']} "
                f"(score={hits[0]['score']:.4f})"
            )
            assert hits[0]["page_number"] == expected_page

        # 2. Grounded Question Answering with source page verification
        qa_cases = [
            (
                "Which Sentence-BERT model and FAISS index store are used in the methodology?",
                2,
                ("minilm", "faiss"),
            ),
            (
                "What F1 score and exact page-citation recall did the system achieve?",
                3,
                ("84.6", "92.0"),
            ),
        ]
        for question, expected_page, expected_terms in qa_cases:
            res = answer_question_from_context(
                question=question,
                document_ids=[doc_id],
                chunks_fallback=[],
                top_k=2,
                similarity_threshold=0.30,
            )
            print(
                f"\n[QA] Q: {question}\n     A: {res['answer']}\n     "
                f"Grounded={res['is_grounded']} Sources={[(s['filename'], s['page_number'], s['score']) for s in res['sources']]}"
            )
            assert res["is_grounded"] is True
            assert res["sources"][0]["page_number"] == expected_page
            ans_lower = res["answer"].lower()
            assert any(term in ans_lower for term in expected_terms)

        # 3. Unrelated question abstention check
        unrelated = answer_question_from_context(
            question="Who won the 2022 FIFA World Cup final in Qatar?",
            document_ids=[doc_id],
            chunks_fallback=[],
            top_k=2,
            similarity_threshold=0.30,
        )
        print(
            f"\n[ABSTAIN] Q: Who won the 2022 FIFA World Cup final in Qatar?\n"
            f"          A: {unrelated['answer']}\n          Grounded={unrelated['is_grounded']}"
        )
        assert unrelated["is_grounded"] is False
        assert "insufficient evidence" in unrelated["answer"].lower()

        # 4. Summarization & Keyword Extraction (repetition, relevance, factual consistency)
        summaries = generate_paper_summaries(chunks, model_name="sshleifer/distilbart-cnn-6-6")
        print(f"\n[SUMMARY-SHORT] {summaries['short_summary']}")
        print(f"[SUMMARY-DETAIL] {summaries['detailed_summary']}")
        assert summaries["short_summary"]
        assert summaries["detailed_summary"]
        assert summaries["short_summary"] != summaries["detailed_summary"]

        # Check no duplicate sentences and relevant factual grounding
        detail_sents = [
            s.strip().lower()
            for s in summaries["detailed_summary"].replace("\n", " ").split(".")
            if s.strip()
        ]
        assert len(detail_sents) == len(set(detail_sents))
        combined_sum = (summaries["short_summary"] + " " + summaries["detailed_summary"]).lower()
        assert any(term in combined_sum for term in ("retrieval", "sentence-bert", "flan-t5", "84.6", "chunks"))

        keywords = extract_important_keywords("\n".join(p.text for p in pages), top_n=6)
        print(f"[KEYWORDS] {keywords}")
        assert len(keywords) == 6
    finally:
        delete_document_index(doc_id)
