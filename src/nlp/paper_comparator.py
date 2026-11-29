"""Multi-paper research comparison engine with grounded citations and gap analysis."""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.nlp.keyword_extractor import extract_important_keywords
from src.nlp.structured_summarizer import (
    STRUCTURED_SECTION_SPECS,
    _extract_page_tagged_sentences,
    _extract_preserved_terms,
    _format_paragraphs,
    _score_and_select_section_evidence,
    _synthesize_section_text,
    LENGTH_MODES,
)
from src.nlp.summarizer import _clean_summary_text, _deduplicate_sentences, _load_summarizer_model
from src.nlp.vector_store import encode_texts_for_rerank


NOT_REPORTED_TEXT = "Not reported in the uploaded paper"


@dataclass(frozen=True)
class ComparisonDimension:
    """Mapping between a Stage 4 comparison dimension and its evidence extraction rule."""

    key: str
    title: str
    section_key: Optional[str]


COMPARISON_DIMENSIONS: Tuple[ComparisonDimension, ...] = (
    ComparisonDimension("research_objectives", "Research objectives", "research_objectives"),
    ComparisonDimension("problem_statements", "Problem statements", "research_problem"),
    ComparisonDimension("methodologies", "Methodologies", "proposed_methodology"),
    ComparisonDimension("algorithms_and_models", "Algorithms and models", "technologies_and_algorithms_used"),
    ComparisonDimension("datasets", "Datasets", "dataset_description"),
    ComparisonDimension("experimental_results", "Experimental results", "experimental_results"),
    ComparisonDimension("strengths", "Strengths", None),
    ComparisonDimension("limitations", "Limitations", "research_limitations"),
    ComparisonDimension("future_research_directions", "Future research directions", "future_research_directions"),
)

_STRENGTH_CUE_RE = re.compile(
    r"\b(?:outperform(?:s|ed)?|advantage(?:s)?|strength(?:s)?|superior|improv(?:e|es|ed|ing)|"
    r"reduc(?:e|es|ed|tion)|gain(?:s)?|compounding\s+benefits?|lightweight|scalable|"
    r"resilient|efficient|real-time|deterministic|accuracy|f1[\s-]?score|low\s+latency|"
    r"confidentiality|privacy-preserving|over\s+\d+%)\b",
    re.I,
)


def _format_page_citation(filename: str, pages: Sequence[int]) -> str:
    """Format exact PDF filename + sorted page numbers cleanly."""
    if not pages:
        return NOT_REPORTED_TEXT
    unique_pages = sorted({int(p) for p in pages if int(p) > 0})
    if not unique_pages:
        return NOT_REPORTED_TEXT
    page_str = ", ".join(f"Page {p}" for p in unique_pages)
    return f"{filename} ({page_str})"


def _extract_strengths_entry(
    filename: str,
    sent_records: Sequence[Dict[str, Any]],
    section_map: Dict[str, Dict[str, Any]],
    embedding_model: str,
    tokenizer,
    model,
    mode_cfg: Dict[str, int],
) -> Dict[str, Any]:
    """Derive reported strengths strictly from findings/results/explicit advantage statements."""
    candidate_evidence: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    for key in ("key_findings", "experimental_results", "abstract_summary"):
        sec = section_map.get(key)
        if not sec or not sec.get("available"):
            continue
        for ev in sec.get("evidence") or []:
            txt = ev["text"].strip()
            if txt not in seen_texts and _STRENGTH_CUE_RE.search(txt):
                seen_texts.add(txt)
                candidate_evidence.append({"page_number": int(ev["page_number"]), "text": txt})

    if not candidate_evidence:
        # Probe direct strength sentences from body records (requires explicit strength cue)
        cued = [r for r in sent_records if _STRENGTH_CUE_RE.search(r["text"])]
        if cued:
            probe = "reported system advantages strengths performance improvements efficiency scalability accuracy"
            embs = encode_texts_for_rerank([probe] + [r["text"] for r in cued], embedding_model=embedding_model)
            sims = (embs[1:] @ embs[0]).tolist()
            scored = sorted(zip(sims, cued), key=lambda x: x[0], reverse=True)
            for sc, rec in scored[:4]:
                if sc >= 0.24:
                    candidate_evidence.append({"page_number": int(rec["page_number"]), "text": rec["text"]})

    if not candidate_evidence:
        return {
            "available": False,
            "summary": NOT_REPORTED_TEXT,
            "filename": filename,
            "source_pages": [],
            "citation": NOT_REPORTED_TEXT,
            "evidence": [],
        }

    candidate_evidence.sort(key=lambda r: r["page_number"])
    candidate_evidence = candidate_evidence[: mode_cfg["max_sentences"]]
    raw_words = sum(len(e["text"].split()) for e in candidate_evidence)
    if raw_words <= 70:
        kept = _deduplicate_sentences([e["text"] for e in candidate_evidence], jaccard_threshold=0.58)
        synthesized = _clean_summary_text(" ".join(kept))
    else:
        synthesized = _synthesize_section_text(
            evidence=candidate_evidence,
            mode_cfg=mode_cfg,
            summary_length="Medium",
            tokenizer=tokenizer,
            model=model,
        )
    if not synthesized:
        synthesized = _clean_summary_text(" ".join(e["text"] for e in candidate_evidence[:2]))

    pages = sorted({int(e["page_number"]) for e in candidate_evidence})
    return {
        "available": True,
        "summary": _format_paragraphs(synthesized, "Medium"),
        "filename": filename,
        "source_pages": pages,
        "citation": _format_page_citation(filename, pages),
        "evidence": candidate_evidence,
    }


def _extract_single_paper_profile(
    document: Dict[str, Any],
    chunks: Sequence[Dict[str, Any]],
    model_name: str,
    embedding_model: str,
    summary_length: str = "Medium",
    cached_structured: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build all 9 grounded comparison dimensions and preserved keywords for one paper."""
    filename = str(document.get("filename", "Unknown.pdf"))
    doc_id = int(document.get("id", 0))
    mode_cfg = LENGTH_MODES.get(summary_length, LENGTH_MODES["Medium"])

    sent_records, paper_title = _extract_page_tagged_sentences(chunks)
    if not sent_records:
        # Every dimension unavailable cleanly (e.g., scanned paper without extractable text)
        empty_dims = {
            dim.key: {
                "available": False,
                "summary": NOT_REPORTED_TEXT,
                "filename": filename,
                "source_pages": [],
                "citation": NOT_REPORTED_TEXT,
                "evidence": [],
            }
            for dim in COMPARISON_DIMENSIONS
        }
        return {
            "document_id": doc_id,
            "filename": filename,
            "paper_title": paper_title or filename,
            "page_count": int(document.get("page_count", 0)),
            "chunk_count": int(document.get("chunk_count", len(chunks))),
            "dimensions": empty_dims,
            "keywords": [],
            "overview_text": filename,
        }

    tokenizer, model = _load_summarizer_model(model_name)

    # Reuse cached structured sections when valid & complete; otherwise compute cleanly from chunks
    section_map: Dict[str, Dict[str, Any]] = {}
    if cached_structured and cached_structured.get("structured_sections"):
        for sec in cached_structured["structured_sections"]:
            section_map[sec["key"]] = sec
        if not paper_title and cached_structured.get("paper_title"):
            paper_title = str(cached_structured["paper_title"])
    else:
        probe_texts = [spec.probe for spec in STRUCTURED_SECTION_SPECS]
        sent_texts = [rec["text"] for rec in sent_records]
        embeddings = encode_texts_for_rerank(probe_texts + sent_texts, embedding_model=embedding_model)
        sim_matrix = embeddings[: len(probe_texts)] @ embeddings[len(probe_texts) :].T

        for idx, spec in enumerate(STRUCTURED_SECTION_SPECS):
            evidence = _score_and_select_section_evidence(
                spec=spec,
                spec_idx=idx,
                sent_records=sent_records,
                sim_matrix=sim_matrix,
                mode_cfg=mode_cfg,
            )
            if not evidence:
                section_map[spec.key] = {
                    "key": spec.key,
                    "title": spec.title,
                    "available": False,
                    "summary": NOT_REPORTED_TEXT,
                    "source_pages": [],
                    "evidence": [],
                }
                continue
            sec_text = _synthesize_section_text(
                evidence=evidence,
                mode_cfg=mode_cfg,
                summary_length=summary_length,
                tokenizer=tokenizer,
                model=model,
            )
            if not sec_text:
                section_map[spec.key] = {
                    "key": spec.key,
                    "title": spec.title,
                    "available": False,
                    "summary": NOT_REPORTED_TEXT,
                    "source_pages": [],
                    "evidence": [],
                }
                continue
            pages = sorted({int(rec["page_number"]) for rec in evidence})
            section_map[spec.key] = {
                "key": spec.key,
                "title": spec.title,
                "available": True,
                "summary": sec_text,
                "source_pages": pages,
                "evidence": [
                    {"page_number": int(rec["page_number"]), "text": rec["text"]}
                    for rec in evidence
                ],
            }

    dimensions: Dict[str, Dict[str, Any]] = {}
    for dim in COMPARISON_DIMENSIONS:
        if dim.section_key is None:
            dimensions[dim.key] = _extract_strengths_entry(
                filename=filename,
                sent_records=sent_records,
                section_map=section_map,
                embedding_model=embedding_model,
                tokenizer=tokenizer,
                model=model,
                mode_cfg=mode_cfg,
            )
            continue

        sec = section_map.get(dim.section_key)
        if not sec or not sec.get("available"):
            dimensions[dim.key] = {
                "available": False,
                "summary": NOT_REPORTED_TEXT,
                "filename": filename,
                "source_pages": [],
                "citation": NOT_REPORTED_TEXT,
                "evidence": [],
            }
        else:
            pages = sorted({int(p) for p in (sec.get("source_pages") or [])})
            dimensions[dim.key] = {
                "available": True,
                "summary": str(sec.get("summary", "")).strip(),
                "filename": filename,
                "source_pages": pages,
                "citation": _format_page_citation(filename, pages),
                "evidence": list(sec.get("evidence") or []),
            }

    # Keywords for shared technology / concept comparison
    full_body = "\n".join(r["text"] for r in sent_records[:40])
    try:
        keywords = extract_important_keywords(full_body, embedding_model=embedding_model, top_n=8)
    except Exception:
        keywords = []

    grounded_snippets = [
        dimensions[d.key]["summary"]
        for d in COMPARISON_DIMENSIONS
        if dimensions[d.key]["available"]
    ]
    overview_text = " ".join(grounded_snippets[:5]) if grounded_snippets else full_body[:1000]

    return {
        "document_id": doc_id,
        "filename": filename,
        "paper_title": paper_title or filename,
        "page_count": int(document.get("page_count", 0)),
        "chunk_count": int(document.get("chunk_count", len(chunks))),
        "dimensions": dimensions,
        "keywords": keywords,
        "overview_text": overview_text,
    }


def _compute_similarities_and_differences(
    profiles: Sequence[Dict[str, Any]],
    pair_sim_matrix: List[List[float]],
    embedding_model: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Identify grounded similarities and differences across the compared papers with exact citations."""
    similarities: List[Dict[str, Any]] = []
    differences: List[Dict[str, Any]] = []

    # 1. Shared technical terms/keywords reported directly across >= 2 papers
    term_to_citations: Dict[str, List[Tuple[str, str]]] = {}
    for prof in profiles:
        fn = prof["filename"]
        # Collect preserved terms and top keywords anchored to their reporting dimension citations
        for dim in COMPARISON_DIMENSIONS:
            cell = prof["dimensions"][dim.key]
            if not cell["available"]:
                continue
            terms = set(_extract_preserved_terms([cell["summary"]], max_terms=6))
            for kw in prof.get("keywords") or []:
                kw_txt = str(kw.get("keyword", "")).strip()
                if kw_txt and kw_txt.lower() in cell["summary"].lower():
                    terms.add(kw_txt)
            for tok in terms:
                norm_tok = tok.lower().strip()
                if len(norm_tok) < 2 or norm_tok.endswith("%"):
                    continue
                entries = term_to_citations.setdefault(norm_tok, [])
                if all(existing_fn != fn for existing_fn, _ in entries):
                    entries.append((fn, cell["citation"]))

    shared_terms = [
        (tok, cites)
        for tok, cites in sorted(term_to_citations.items(), key=lambda x: len(x[1]), reverse=True)
        if len(cites) >= 2
    ][:4]
    if shared_terms:
        labels = ", ".join(tok.upper() if len(tok) <= 5 else tok for tok, _ in shared_terms)
        cite_str = "; ".join(
            dict.fromkeys(c for _, cites in shared_terms for _, c in cites)
        )
        similarities.append(
            {
                "aspect": "Shared Technical Concepts & Mechanisms",
                "finding": (
                    f"Selected papers share core concepts including {labels}, grounded directly in their reported sections."
                ),
                "citations": cite_str,
            }
        )

    # 2. Dimension-by-dimension semantic alignment vs divergence
    check_dims = (
        ("research_objectives", "Research objectives"),
        ("problem_statements", "Problem statements"),
        ("methodologies", "Methodologies"),
        ("algorithms_and_models", "Algorithms and models"),
        ("datasets", "Datasets"),
        ("experimental_results", "Experimental results"),
    )
    for dim_key, dim_title in check_dims:
        avail_entries = [
            (p["filename"], p["dimensions"][dim_key])
            for p in profiles
            if p["dimensions"][dim_key]["available"]
        ]
        if len(avail_entries) < 2:
            continue

        texts = [c["summary"] for _, c in avail_entries]
        vecs = encode_texts_for_rerank(texts, embedding_model=embedding_model)
        cos_mat = (vecs @ vecs.T).tolist()
        pair_scores = [
            cos_mat[i][j]
            for i in range(len(avail_entries))
            for j in range(i + 1, len(avail_entries))
        ]
        avg_sim = sum(pair_scores) / max(1, len(pair_scores))
        cites_joined = "; ".join(c["citation"] for _, c in avail_entries)

        if avg_sim >= 0.44:
            similarities.append(
                {
                    "aspect": f"Aligned {dim_title}",
                    "finding": (
                        f"Papers show strong semantic alignment in {dim_title.lower()} "
                        f"(mean similarity {avg_sim:.2f}), addressing related architectural or research themes."
                    ),
                    "citations": cites_joined,
                }
            )
        else:
            contrast_parts = [
                f"{fn}: {c['summary'].splitlines()[0][:160]}"
                for fn, c in avail_entries
            ]
            differences.append(
                {
                    "aspect": f"Distinct {dim_title}",
                    "finding": (
                        f"Papers diverge in {dim_title.lower()} (mean similarity {avg_sim:.2f}): "
                        + " | ".join(contrast_parts)
                    ),
                    "citations": cites_joined,
                }
            )

    # Note overall corpus thematic divergence when papers span distinct domains
    n_docs = len(profiles)
    off_diag = [pair_sim_matrix[i][j] for i in range(n_docs) for j in range(i + 1, n_docs)]
    if off_diag and min(off_diag) < 0.25 and not differences:
        min_pair = min(
            ((profiles[i]["filename"], profiles[j]["filename"], pair_sim_matrix[i][j])
             for i in range(n_docs) for j in range(i + 1, n_docs)),
            key=lambda x: x[2],
        )
        differences.append(
            {
                "aspect": "Cross-Domain Scope Difference",
                "finding": (
                    f"{min_pair[0]} and {min_pair[1]} cover largely distinct research scopes "
                    f"(cross-paper similarity {min_pair[2]:.2f})."
                ),
                "citations": f"{min_pair[0]}; {min_pair[1]}",
            }
        )

    if not similarities:
        similarities.append(
            {
                "aspect": "Limited Direct Overlap",
                "finding": (
                    "The selected papers exhibit low cross-paper conceptual overlap across their reported sections."
                ),
                "citations": ", ".join(p["filename"] for p in profiles),
            }
        )

    return similarities, differences


def _identify_research_gaps(profiles: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract evidence-backed research gaps strictly from reported limitations, future work, and missing coverage."""
    gaps: List[Dict[str, Any]] = []

    # 1. Explicit gaps reported directly as Limitations or Future Research Directions
    for prof in profiles:
        fn = prof["filename"]
        lim = prof["dimensions"]["limitations"]
        fut = prof["dimensions"]["future_research_directions"]
        if lim["available"]:
            first_para = lim["summary"].split("\n\n")[0].strip()
            gaps.append(
                {
                    "gap_type": "Reported Limitation Gap",
                    "description": f"{fn} explicitly reports: {first_para}",
                    "citations": lim["citation"],
                }
            )
        if fut["available"]:
            first_para = fut["summary"].split("\n\n")[0].strip()
            gaps.append(
                {
                    "gap_type": "Open Future Direction",
                    "description": f"{fn} identifies future investigation needed: {first_para}",
                    "citations": fut["citation"],
                }
            )

    # 2. Evidence-backed coverage asymmetries (paper omits dataset, evaluation, limitations, or future directions)
    critical_check = (
        ("datasets", "Dataset Transparency Gap", "does not report an explicit dataset or benchmark description"),
        ("experimental_results", "Empirical Evaluation Gap", "does not report quantitative experimental results"),
        ("limitations", "Missing Limitation Disclosure", "does not report explicit study limitations"),
        ("future_research_directions", "Unspecified Future Scope", "does not specify future research directions"),
    )
    for dim_key, gap_label, msg_suffix in critical_check:
        reported = [p for p in profiles if p["dimensions"][dim_key]["available"]]
        missing = [p for p in profiles if not p["dimensions"][dim_key]["available"]]
        if reported and missing:
            missing_names = ", ".join(p["filename"] for p in missing)
            reported_cites = "; ".join(p["dimensions"][dim_key]["citation"] for p in reported)
            gaps.append(
                {
                    "gap_type": gap_label,
                    "description": (
                        f"While {', '.join(p['filename'] for p in reported)} reports {dim_key.replace('_', ' ')}, "
                        f"{missing_names} {msg_suffix} ({NOT_REPORTED_TEXT})."
                    ),
                    "citations": f"{reported_cites} vs. {missing_names} ({NOT_REPORTED_TEXT})",
                }
            )

    if not gaps:
        gaps.append(
            {
                "gap_type": "No Explicit Gaps Extracted",
                "description": (
                    "None of the selected papers explicitly state limitations, future directions, or asymmetric missing sections."
                ),
                "citations": ", ".join(p["filename"] for p in profiles),
            }
        )

    return gaps


def compare_research_papers(
    papers: Sequence[Dict[str, Any]],
    model_name: str = "sshleifer/distilbart-cnn-6-6",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    summary_length: str = "Medium",
) -> Dict[str, Any]:
    """Compare 2-5 processed research papers across 9 structured dimensions with citations & gap analysis."""
    if not (2 <= len(papers) <= 5):
        raise ValueError(
            f"Paper comparison requires 2 to 5 selected papers (received {len(papers)})."
        )

    profiles: List[Dict[str, Any]] = []
    for item in papers:
        document = item.get("document") or {}
        chunks = item.get("chunks") or []
        cached_structured = item.get("cached_structured")
        if not chunks:
            raise ValueError(
                f"Document '{document.get('filename', 'Unknown')}' has no extracted text chunks."
            )
        profile = _extract_single_paper_profile(
            document=document,
            chunks=chunks,
            model_name=model_name,
            embedding_model=embedding_model,
            summary_length=summary_length,
            cached_structured=cached_structured,
        )
        profiles.append(profile)

    # Pairwise cross-paper semantic similarity matrix
    overview_vecs = encode_texts_for_rerank(
        [p["overview_text"] for p in profiles],
        embedding_model=embedding_model,
    )
    raw_sim = (overview_vecs @ overview_vecs.T).tolist()
    pair_sim_matrix = [
        [round(max(0.0, min(1.0, float(v))), 3) for v in row]
        for row in raw_sim
    ]

    # Build structured 9-dimension comparison matrix rows
    matrix_rows: List[Dict[str, Any]] = []
    grounded_cells = 0
    unavailable_cells = 0
    for dim in COMPARISON_DIMENSIONS:
        cells: List[Dict[str, Any]] = []
        for prof in profiles:
            entry = dict(prof["dimensions"][dim.key])
            cells.append(entry)
            if entry["available"]:
                grounded_cells += 1
            else:
                unavailable_cells += 1
        matrix_rows.append(
            {
                "key": dim.key,
                "dimension": dim.title,
                "cells": cells,
            }
        )

    similarities, differences = _compute_similarities_and_differences(
        profiles=profiles,
        pair_sim_matrix=pair_sim_matrix,
        embedding_model=embedding_model,
    )
    research_gaps = _identify_research_gaps(profiles)

    return {
        "paper_count": len(profiles),
        "papers": profiles,
        "dimensions": [d.title for d in COMPARISON_DIMENSIONS],
        "comparison_matrix": matrix_rows,
        "pairwise_similarity": pair_sim_matrix,
        "similarities": similarities,
        "differences": differences,
        "research_gaps": research_gaps,
        "grounded_cells": grounded_cells,
        "unavailable_cells": unavailable_cells,
        "total_cells": grounded_cells + unavailable_cells,
        "model_name": model_name,
        "embedding_model": embedding_model,
    }
