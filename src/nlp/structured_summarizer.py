"""Structured 11-section academic research paper summarization with page citations."""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.ingestion.text_extractor import repair_pdf_spacing
from src.nlp.summarizer import (
    _clean_summary_text,
    _deduplicate_sentences,
    _is_low_signal_paragraph,
    _load_summarizer_model,
    _summarize_text_block,
)
from src.nlp.vector_store import encode_texts_for_rerank


@dataclass(frozen=True)
class SectionSpec:
    """Configuration guiding heading detection, semantic matching, and availability gating."""

    number: int
    key: str
    title: str
    probe: str
    heading_re: re.Pattern
    cue_re: re.Pattern
    strict_cue: bool = False
    pos_range: Tuple[float, float] = (0.0, 1.0)


STRUCTURED_SECTION_SPECS: Tuple[SectionSpec, ...] = (
    SectionSpec(
        number=1,
        key="abstract_summary",
        title="Abstract Summary",
        probe="abstract concise summary of paper objective proposed system architecture datasets and key evaluation results",
        heading_re=re.compile(r"^(?:abstract|summary|overview)\b", re.I),
        cue_re=re.compile(r"\b(?:abstract|this\s+(?:paper|study|work|article)\s+(?:presents|proposes|introduces|investigates|addresses)|in\s+this\s+(?:paper|study))\b", re.I),
        strict_cue=False,
        pos_range=(0.0, 0.22),
    ),
    SectionSpec(
        number=2,
        key="research_problem",
        title="Research Problem",
        probe="research problem gap challenge bottleneck failure limitation in existing work that motivates this study",
        heading_re=re.compile(r"\b(?:problem\s+statement|motivation|challenges?|introduction|background)\b", re.I),
        cue_re=re.compile(
            r"\b(?:problem|challenge|bottleneck|struggle|lack\s+of|fail(?:s|ed)?|vulnerab|"
            r"attack\s+surface|limitations?\s+of\s+(?:existing|conventional|traditional|prior)|"
            r"unconstrained|inefficient|drawback|gap)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.0, 0.45),
    ),
    SectionSpec(
        number=3,
        key="research_objectives",
        title="Research Objectives",
        probe="central research objectives goals aims contributions to minimize latency improve security enable predictive maintenance",
        heading_re=re.compile(r"\b(?:objectives?|goals?|contributions?|aims?)\b", re.I),
        cue_re=re.compile(
            r"\b(?:central\s+research\s+objectives?|research\s+objectives?|objectives?|aim(?:s|ed)?|"
            r"goal(?:s)?|contributions?|we\s+(?:aim|seek|propose|introduce|design)|"
            r"designed\s+to|intended\s+to|in\s+order\s+to|to\s+solve\s+this)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.0, 0.45),
    ),
    SectionSpec(
        number=4,
        key="proposed_methodology",
        title="Proposed Methodology",
        probe="proposed methodology multi-layer system architecture workflow pipeline design modules training synchronization",
        heading_re=re.compile(r"\b(?:methodology|method|proposed\s+(?:framework|system|model|approach)|architecture|design|workflow)\b", re.I),
        cue_re=re.compile(
            r"\b(?:method(?:ology)?|architecture|framework|pipeline|workflow|layered|"
            r"component|module|stage|step|segmented|indexed|trained|synchronized|optimizer)\b",
            re.I,
        ),
        strict_cue=False,
        pos_range=(0.12, 0.72),
    ),
    SectionSpec(
        number=5,
        key="dataset_description",
        title="Dataset Description",
        probe="dataset description benchmark corpus data collection sample count train test split simulation testbed",
        heading_re=re.compile(r"\b(?:dataset|data\s+collection|corpus|benchmark|testbed|data\s+description)\b", re.I),
        cue_re=re.compile(
            r"\b(?:dataset(?:s)?|corpus|benchmark|collected\s+from|samples?|records?|"
            r"train(?:ing)?[\s/-]+test|held-out\s+test|c-mapss|phm|cicids|unsw|"
            r"bot-iot|nsl-kdd|ton_iot|kdd|simulated\s+testbed|telemetry\s+data)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.15, 0.90),
    ),
    SectionSpec(
        number=6,
        key="technologies_and_algorithms_used",
        title="Technologies and Algorithms Used",
        probe="algorithms machine learning models neural networks cryptography protocols software frameworks tools libraries hardware",
        heading_re=re.compile(r"\b(?:technolog|algorithms?|models?|implementation|tools?|cryptograph)\b", re.I),
        cue_re=re.compile(
            r"\b(?:algorithm|model|cnn|lstm|transformer|bert|sentence-bert|minilm|distilbart|"
            r"flan-t5|faiss|isolation\s+forest|mahalanobis|random\s+forest|svm|autoencoder|"
            r"tinyml|mqtt|lorawan|5g|pytorch|tensorflow|rbac|aes|sha-1|int8|quantiz)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.10, 0.90),
    ),
    SectionSpec(
        number=7,
        key="experimental_results",
        title="Experimental Results",
        probe="experimental results quantitative metrics accuracy f1 score precision recall latency bandwidth energy cost reduction comparison",
        heading_re=re.compile(r"\b(?:results?|evaluation|experiments?|performance|comparative\s+analysis)\b", re.I),
        cue_re=re.compile(
            r"(?:\b(?:accuracy|f1[\s-]?score|precision|recall|roc|auc|latency|throughput|"
            r"bandwidth|energy\s+consumption|false\s+positive|outperform|achiev|reduc(?:e|ed|es|tion)|"
            r"baseline|benchmark)\b|\d+(?:\.\d+)?\s*(?:%|percent|ms|kb|mb|fps))",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.35, 1.0),
    ),
    SectionSpec(
        number=8,
        key="key_findings",
        title="Key Findings",
        probe="key findings major takeaways insights demonstrated advantages compounding benefits observed behavior",
        heading_re=re.compile(r"\b(?:findings?|discussion|synthesis\s+of\s+results|insights?|takeaways?)\b", re.I),
        cue_re=re.compile(
            r"\b(?:finding|demonstrat|reveal(?:s|ed)?|show(?:s|n|ed)?\s+that|indicat(?:es?|ed)|"
            r"highlight(?:s|ed)?|crucially|compounding\s+benefits?|consistent\s+with|outperforms?)\b",
            re.I,
        ),
        strict_cue=False,
        pos_range=(0.30, 1.0),
    ),
    SectionSpec(
        number=9,
        key="research_limitations",
        title="Research Limitations",
        probe="research limitations constraints weaknesses threats to validity assumptions simulation gaps real deployment challenges",
        heading_re=re.compile(r"\b(?:limitations?|threats\s+to\s+validity|constraints?|weaknesses?|scope)\b", re.I),
        cue_re=re.compile(
            r"\b(?:limitation(?:s)?|constraint(?:s)?|drawback(?:s)?|shortcoming(?:s)?|"
            r"weakness(?:es)?|not\s+(?:a\s+)?multi-year|simulated\s+testbed|rather\s+than|"
            r"real\s+deployments?\s+will\s+present|sensor[\s-]drift|cannot\s+|does\s+not\s+support|"
            r"labeled\s+samples?|approximated\s+from|requires?\s+labeled|scope\s+of\s+this)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.40, 1.0),
    ),
    SectionSpec(
        number=10,
        key="conclusion",
        title="Conclusion",
        probe="conclusion summary of contributions final remarks closing summary overall impact",
        heading_re=re.compile(r"\b(?:conclusions?|concluding\s+remarks|summary\s+and\s+conclusion)\b", re.I),
        cue_re=re.compile(
            r"\b(?:in\s+conclusion|conclusion|we\s+conclude|concluding|in\s+summary|"
            r"altogether|this\s+(?:paper|study|work)\s+(?:proposed|presented|demonstrated)|"
            r"can\s+reduce\s+the\s+total)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.65, 1.0),
    ),
    SectionSpec(
        number=11,
        key="future_research_directions",
        title="Future Research Directions",
        probe="future work future research directions planned extensions open problems next steps",
        heading_re=re.compile(r"\b(?:future\s+(?:work|research|directions?|scope)|open\s+challenges?)\b", re.I),
        cue_re=re.compile(
            r"\b(?:in\s+future\s+work|future\s+(?:work|research|directions?|studies|enhancements?|scope)|"
            r"we\s+will\s+consider|plan\s+to\s+extend|promising\s+direction|"
            r"remain\s+to\s+be\s+explored|further\s+investigation|next\s+phase)\b",
            re.I,
        ),
        strict_cue=True,
        pos_range=(0.55, 1.0),
    ),
)

LENGTH_MODES: Dict[str, Dict[str, int]] = {
    "Short": {"max_sentences": 2, "max_words_block": 160, "max_new_tokens": 55, "min_length": 16, "max_blocks": 1},
    "Medium": {"max_sentences": 4, "max_words_block": 240, "max_new_tokens": 95, "min_length": 26, "max_blocks": 2},
    "Detailed": {"max_sentences": 7, "max_words_block": 320, "max_new_tokens": 145, "min_length": 40, "max_blocks": 3},
}

_HEADING_DETECT_RE = re.compile(
    r"^(?:ABSTRACT|INTRODUCTION|RELATED\s+WORK|BACKGROUND|METHODOLOGY|METHOD|"
    r"SYSTEM\s+ARCHITECTURE|PROPOSED\s+METHODOLOGY|PROPOSED\s+FRAMEWORK|"
    r"DATASET(?:\s+DESCRIPTION)?|EXPERIMENTAL\s+(?:SETUP|RESULTS?)|EVALUATION|"
    r"RESULTS?(?:\s+AND\s+DISCUSSION)?|DISCUSSION|KEY\s+FINDINGS|"
    r"LIMITATIONS?(?:\s+AND\s+FUTURE\s+WORK)?|RESEARCH\s+LIMITATIONS?|"
    r"CONCLUSION(?:S)?|FUTURE\s+(?:WORK|RESEARCH|DIRECTIONS?)|REFERENCES|BIBLIOGRAPHY|"
    r"\d{1,2}(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9 ,:/&-]{2,55})$",
    re.I,
)
_REF_STOP_RE = re.compile(r"^(?:references|bibliography|acknowledg(?:e)?ments?)\b", re.I)
_TECH_TERM_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:-[A-Z0-9]{2,})*|\d+(?:\.\d+)?\s*(?:%|percent|ms|kb|mb|gb))\b"
)


def _normalize_text(text: str) -> str:
    """Repair PDF extraction spacing/broken-word/hyphen artifacts while keeping meaning intact."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = repair_pdf_spacing(cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned


def _merge_page_chunks(chunks: Sequence[Dict[str, Any]]) -> List[Tuple[int, str]]:
    """Re-stitch overlapping word chunks within each PDF page to avoid mid-sentence splits."""
    ordered = sorted(
        chunks,
        key=lambda c: (int(c.get("page_number", 1)), int(c.get("chunk_index", 0))),
    )
    by_page: Dict[int, List[str]] = {}
    for ch in ordered:
        txt = (ch.get("content") or "").strip()
        if txt:
            pno = int(ch.get("page_number", 1))
            by_page.setdefault(pno, []).append(txt)

    merged_pages: List[Tuple[int, str]] = []
    for pno in sorted(by_page):
        parts = by_page[pno]
        if len(parts) == 1:
            merged_pages.append((pno, parts[0]))
            continue
        # Only stitch overlapping chunks when chunk content has no multi-newline formatting (or single-space chunk windows)
        stitched_words = parts[0].split()
        for nxt in parts[1:]:
            nxt_words = nxt.split()
            overlap_len = 0
            max_probe = min(len(stitched_words), len(nxt_words), 100)
            for k in range(max_probe, 4, -1):
                if stitched_words[-k:] == nxt_words[:k]:
                    overlap_len = k
                    break
            if overlap_len > 0:
                stitched_words.extend(nxt_words[overlap_len:])
            else:
                # Preserve separation across non-overlapping text blocks
                stitched_words.append("\n" + nxt)
        merged_text = " ".join(stitched_words).replace(" \n ", "\n")
        merged_pages.append((pno, merged_text))
    return merged_pages


def _extract_page_tagged_sentences(
    chunks: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Convert ordered chunks into clean, deduplicated, page-tagged sentences + separated paper title."""
    page_texts = _merge_page_chunks(chunks)
    if not page_texts:
        return [], ""

    records: List[Dict[str, Any]] = []
    seen_fingerprints: Set[str] = set()
    current_heading = "Overview"
    paper_title = ""
    inline_split = re.compile(
        r"\s+(?=(?:Abstract|ABSTRACT|Introduction|INTRODUCTION|Problem\s+Statement|"
        r"PROBLEM\s+STATEMENT|Research\s+Objectives?|RESEARCH\s+OBJECTIVES?|"
        r"Proposed\s+Methodology|PROPOSED\s+METHODOLOGY|Methodology|METHODOLOGY|"
        r"Dataset\s+Description|DATASET\s+DESCRIPTION|"
        r"Technologies\s+and\s+Algorithms\s+Used|TECHNOLOGIES\s+AND\s+ALGORITHMS\s+USED|"
        r"Experimental\s+Results?|EXPERIMENTAL\s+RESULTS?|"
        r"Key\s+Findings|KEY\s+FINDINGS|Research\s+Limitations?|RESEARCH\s+LIMITATIONS?|"
        r"Limitations?|LIMITATIONS?|Conclusion(?:s)?|CONCLUSION(?:S)?|"
        r"Future\s+(?:Work|Research(?:\s+Directions?)?)|"
        r"FUTURE\s+(?:WORK|RESEARCH(?:\s+DIRECTIONS?)?)|"
        r"References|REFERENCES|Bibliography|BIBLIOGRAPHY|"
        r"(?<!Section\s)(?<!Sections\s)(?<!Sec\.\s)(?<!Year\s)(?<!Fig\.\s)(?<!Table\s)"
        r"[1-9]\d?(?:\.[1-9]\d?)*\s+[A-Z][a-z]{2,}))"
    )
    abbrev_protect = re.compile(
        r"\b(Fig|Figs|Table|Sec|Eq|No|Vol|pp|Dr|Prof|Mr|Ms|vs|al|i\.e|e\.g)\."
    )

    stop_extraction = False
    for page_num, raw_content in page_texts:
        if stop_extraction:
            break
        if not raw_content or not raw_content.strip():
            continue

        # Truncate cleanly at References/Bibliography lists instead of dropping earlier text on that page
        if len(re.findall(r"\[\d+\]\s+[A-Z]", raw_content)) >= 3:
            ref_cut = re.search(
                r"(?:\b(?:References|Bibliography|Acknowledgments?|Acknowledgements?)\b|\s\[1\]\s+[A-Z])",
                raw_content,
                re.I,
            )
            if ref_cut and ref_cut.start() > 40:
                raw_content = raw_content[: ref_cut.start()]
                stop_extraction = True
            else:
                break

        text = raw_content.replace("\r\n", "\n")

        # Separate inline research paper title from Page 1 Abstract ("<Title> Abstract <Body>")
        if page_num == 1 and not paper_title:
            flat_p1 = _normalize_text(text)
            m_title_abs = re.match(
                r"^(.{12,240}?)\s+\bAbstract\b[\s:]+([A-Z].+)$",
                flat_p1,
                re.I,
            )
            if m_title_abs:
                cand_title = m_title_abs.group(1).strip(" :-")
                cand_words = cand_title.split()
                if 3 <= len(cand_words) <= 28 and not re.search(r"[!?]\s", cand_title):
                    paper_title = cand_title
                    text = "Abstract\n" + m_title_abs.group(2).strip()
            else:
                lines_p1 = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if (
                    len(lines_p1) >= 2
                    and 3 <= len(lines_p1[0].split()) <= 26
                    and not lines_p1[0].endswith((".", "!", "?"))
                    and re.match(r"^abstract\b", lines_p1[1], re.I)
                ):
                    paper_title = _normalize_text(lines_p1[0])
                    text = "\n".join(lines_p1[1:])

        for block in re.split(r"\n+", text):
            norm_block = _normalize_text(block)
            if not norm_block:
                continue
            # Strip inline Keywords metadata blocks while keeping any subsequent section intact
            norm_block = re.sub(
                r"\bKeywords:\s*[^.!?]+?(?=\s+(?:[1-9]\d?(?:\.\d+)?\.?\s+[A-Z]|Introduction\b|Methodology\b|$))",
                " ",
                norm_block,
                flags=re.I,
            ).strip()
            if not norm_block:
                continue

            for sub in inline_split.split(norm_block):
                sub = sub.strip()
                if not sub:
                    continue

                # Split leading heading label from body text when fused by chunk word-joining
                hm = re.match(
                    r"^(ABSTRACT|INTRODUCTION(?:\s+AND\s+PROBLEM\s+STATEMENT)?|PROBLEM\s+STATEMENT|"
                    r"RESEARCH\s+OBJECTIVES?(?:\s+AND\s+CONTRIBUTIONS?)?|PROPOSED\s+METHODOLOGY|METHODOLOGY|"
                    r"DATASET\s+DESCRIPTION|TECHNOLOGIES\s+AND\s+ALGORITHMS\s+USED|"
                    r"EXPERIMENTAL\s+RESULTS?|KEY\s+FINDINGS|RESEARCH\s+LIMITATIONS?|LIMITATIONS?|"
                    r"CONCLUSION(?:S)?|\d{1,2}\.?\s+Future\s+(?:Work|Research(?:\s+Directions?)?)|"
                    r"FUTURE\s+(?:WORK|RESEARCH(?:\s+DIRECTIONS?)?)|REFERENCES|BIBLIOGRAPHY|"
                    r"(?-i:[1-9]\d?(?:\.[1-9]\d?)*\.?\s+(?!(?:The|This|These|Those|We|Our|It|An|In|On|By|For)\b)[A-Z][a-zA-Z0-9&-]{2,}(?:\s+(?:of|and|for|in|to|vs\.?|(?!(?:The|This|These|Those|We|Our|It)\b)[A-Z][a-zA-Z0-9&-]{2,})){0,4}))"
                    r"(?:\s+|:)(.+)$",
                    sub,
                    re.I,
                )
                if hm and len(hm.group(1).split()) <= 8:
                    heading_candidate = hm.group(1).strip()
                    if _REF_STOP_RE.match(heading_candidate):
                        stop_extraction = True
                        break
                    current_heading = heading_candidate
                    sub = hm.group(2).strip()
                elif len(sub.split()) <= 9 and _HEADING_DETECT_RE.match(sub):
                    if _REF_STOP_RE.match(sub):
                        stop_extraction = True
                        break
                    current_heading = sub
                    continue

                if re.match(r"^(?:keywords:|copyright|received:|accepted:)", sub, re.I):
                    continue
                if paper_title and _normalize_text(sub).lower() == paper_title.lower():
                    continue
                if _is_low_signal_paragraph(sub):
                    continue

                protected = abbrev_protect.sub(r"\1<DOT>", sub)
                protected = re.sub(r"(\d)\.(\d)", r"\1<DECDOT>\2", protected)
                for raw_sent in re.split(r"(?<=[.!?])\s+", protected):
                    sent = raw_sent.replace("<DOT>", ".").replace("<DECDOT>", ".").strip()
                    words = sent.split()
                    if len(words) < 6:
                        continue
                    if paper_title and sent.lower().startswith(paper_title.lower()) and len(words) <= len(paper_title.split()) + 3:
                        continue
                    if re.match(r"^(?:Fig|Figure|Table)\s+\d+\b", sent, re.I) and len(words) < 16:
                        continue
                    fp = re.sub(r"[^a-z0-9]", "", sent.lower())[:90]
                    if fp in seen_fingerprints:
                        continue
                    seen_fingerprints.add(fp)
                    records.append(
                        {
                            "text": _clean_summary_text(sent) or sent,
                            "page_number": page_num,
                            "section_heading": current_heading,
                        }
                    )

    total = max(1, len(records) - 1)
    for idx, rec in enumerate(records):
        rec["rel_pos"] = idx / total
    return records, paper_title


def _extract_preserved_terms(sentences: Sequence[str], max_terms: int = 8) -> List[str]:
    """Collect distinct technical acronyms, capitalized model names, and numeric metrics."""
    found: List[str] = []
    seen: Set[str] = set()
    for s in sentences:
        for m in _TECH_TERM_RE.findall(s):
            tok = m.strip()
            if len(tok) < 2 or tok.lower() in seen:
                continue
            seen.add(tok.lower())
            found.append(tok)
            if len(found) >= max_terms:
                return found
    return found


def _score_and_select_section_evidence(
    spec: SectionSpec,
    spec_idx: int,
    sent_records: Sequence[Dict[str, Any]],
    sim_matrix,
    mode_cfg: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Select verified evidence sentences for one structured section or return [] if absent."""
    candidates: List[Tuple[float, int, Dict[str, Any]]] = []
    lo_pos, hi_pos = spec.pos_range

    for s_idx, rec in enumerate(sent_records):
        txt = rec["text"]
        heading = rec["section_heading"]
        sem = float(sim_matrix[spec_idx, s_idx])
        has_heading = bool(spec.heading_re.search(heading))
        has_cue = bool(spec.cue_re.search(txt))
        in_pos = lo_pos <= rec["rel_pos"] <= hi_pos

        # Enforce zero-hallucination gating for factual/absent sections
        if spec.strict_cue and not (has_heading or has_cue):
            continue
        if not has_heading and not has_cue and sem < 0.34:
            continue
        if sem < 0.16 and not (has_heading or has_cue):
            continue

        score = sem
        if has_heading:
            score += 0.24
        elif any(
            other.key != spec.key and other.strict_cue and other.heading_re.search(heading)
            for other in STRUCTURED_SECTION_SPECS
        ):
            score -= 0.24
        if has_cue:
            score += 0.20
        if in_pos:
            score += 0.08
        else:
            score -= 0.10

        if spec.key == "abstract_summary":
            if rec["page_number"] == 1:
                score += 0.12
            if re.search(r"\b(?:university|department|email|correspondence|supervising agency|think of a)\b", txt, re.I):
                score -= 0.20
        elif spec.key == "research_objectives" and re.search(r"\b(?:central\s+research\s+objectives?|primary\s+objectives?)\b", txt, re.I):
            score += 0.25
        elif spec.key == "technologies_and_algorithms_used":
            tech_hits = len(
                re.findall(
                    r"\b(?:cnn|lstm|transformer|bert|minilm|distilbart|flan-t5|faiss|"
                    r"isolation\s+forest|mahalanobis|tinyml|mqtt|lorawan|5g|rbac|"
                    r"aes|sha-1|int8|quantiz|digital\s+twin|pytorch|tensorflow|mobilenetv3)\b",
                    txt,
                    re.I,
                )
            )
            score += min(0.24, 0.10 * tech_hits)
            # Downrank pure benchmark AUC/F1 metric comparisons so Section 6 stays focused on tech stack
            if re.search(r"\b(?:auc|precision|recall|f1-score)\b", txt, re.I) and tech_hits <= 1:
                score -= 0.18
        elif spec.key == "conclusion" and rec["rel_pos"] >= 0.65:
            score += 0.12

        min_combined = 0.30 if spec.strict_cue else 0.28
        if score >= min_combined:
            candidates.append((score, s_idx, rec))

    if not candidates:
        return []

    # Sort by relevance score, apply relative margin filter so off-section noise stays out, then restore order
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score = candidates[0][0]
    filtered = [item for item in candidates if item[0] >= max(0.30, best_score - 0.24)]
    max_sents = mode_cfg["max_sentences"]
    picked = (filtered or candidates)[:max_sents]
    picked.sort(key=lambda item: item[1])
    return [item[2] for item in picked]


def _has_hallucinated_entities(generated: str, source_sentences: Sequence[str]) -> bool:
    """Detect uppercase acronyms/slash tokens fabricated by Seq2Seq that never appear in source text."""
    source_blob = " ".join(source_sentences).lower()
    allowed_generic = {"II", "III", "IV", "US", "UK", "EU", "AI", "IT", "IO"}
    for tok in re.findall(r"\b[A-Z]{2,}(?:[/-][A-Z0-9]{2,})*\b", generated):
        if tok in allowed_generic:
            continue
        if tok.lower() not in source_blob:
            return True
    return False


def _format_paragraphs(text: str, summary_length: str) -> str:
    """Format multi-sentence Medium/Detailed summaries into readable 2-sentence paragraphs."""
    cleaned = _clean_summary_text(text)
    if not cleaned or summary_length == "Short":
        return cleaned
    protected = re.sub(
        r"\b(Fig|Figs|Table|Sec|Eq|No|Vol|pp|Dr|Prof|Mr|Ms|vs|al|i\.e|e\.g)\.",
        r"\1<DOT>",
        cleaned,
    )
    sents = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]
    if len(sents) <= 2:
        return " ".join(sents)
    paras = [" ".join(sents[i : i + 2]) for i in range(0, len(sents), 2)]
    return "\n\n".join(paras)


def _synthesize_section_text(
    evidence: Sequence[Dict[str, Any]],
    mode_cfg: Dict[str, int],
    summary_length: str,
    tokenizer,
    model,
) -> str:
    """Summarize section evidence using chunk-aware blocks while preserving technical facts."""
    raw_sents = [rec["text"].strip() for rec in evidence if rec["text"].strip()]
    if not raw_sents:
        return ""

    # Preserve technical terms and exact numbers by checking extraction before/after Seq2Seq
    key_terms = _extract_preserved_terms(raw_sents, max_terms=6)
    combined_words = sum(len(s.split()) for s in raw_sents)

    # Short mode or already-compact passages stay sharper and 100% factual without over-compression
    if summary_length == "Short" or combined_words <= 65:
        kept = _deduplicate_sentences(raw_sents, jaccard_threshold=0.58)
        text_out = " ".join(kept[: mode_cfg["max_sentences"]])
        return _format_paragraphs(text_out, summary_length)

    # Group evidence into word-bounded blocks for chunk-based long-paper synthesis
    blocks: List[str] = []
    cur_words: List[str] = []
    block_cap = mode_cfg["max_words_block"]
    for sent in raw_sents:
        w = sent.split()
        if cur_words and len(cur_words) + len(w) > block_cap:
            blocks.append(" ".join(cur_words))
            cur_words = []
        cur_words.extend(w)
    if cur_words:
        blocks.append(" ".join(cur_words))
    blocks = blocks[: mode_cfg["max_blocks"]]

    outputs: List[str] = []
    for blk in blocks:
        wlen = len(blk.split())
        if wlen < 32:
            outputs.append(_clean_summary_text(blk))
            continue
        out = _summarize_text_block(
            blk,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=mode_cfg["max_new_tokens"],
            min_length=min(mode_cfg["min_length"], max(14, wlen // 2)),
        )
        if out and not _has_hallucinated_entities(out, raw_sents):
            outputs.append(out)
        else:
            outputs.append(_clean_summary_text(blk))

    deduped = _deduplicate_sentences(outputs, jaccard_threshold=0.60)
    synthesized = _clean_summary_text(" ".join(deduped)) if deduped else ""

    # If Seq2Seq collapsed too aggressively or introduced unsupported entities, prefer clean evidence
    if (
        not synthesized
        or len(synthesized.split()) < 10
        or _has_hallucinated_entities(synthesized, raw_sents)
    ):
        fallback = " ".join(_deduplicate_sentences(raw_sents, jaccard_threshold=0.60))
        return _format_paragraphs(fallback, summary_length)

    if key_terms:
        syn_low = synthesized.lower()
        retained = sum(1 for t in key_terms if t.lower() in syn_low)
        if retained == 0 and len(key_terms) >= 2:
            # Append/blend clean top factual sentence carrying quantitative terms
            for cand in raw_sents:
                if any(t.lower() in cand.lower() for t in key_terms):
                    blended = _deduplicate_sentences([synthesized, cand], jaccard_threshold=0.55)
                    synthesized = _clean_summary_text(" ".join(blended))
                    break

    return _format_paragraphs(synthesized, summary_length)


def generate_structured_paper_summary(
    chunks: Sequence[Dict[str, Any]],
    summary_length: str = "Medium",
    model_name: str = "sshleifer/distilbart-cnn-6-6",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Dict[str, Any]:
    """Generate a structured 11-section academic summary with page references and missing-section checks."""
    if not chunks:
        raise ValueError("No extracted chunks available to summarize.")
    if summary_length not in LENGTH_MODES:
        raise ValueError(f"Unsupported summary_length '{summary_length}'. Choose Short, Medium, or Detailed.")

    mode_cfg = LENGTH_MODES[summary_length]
    sent_records, paper_title = _extract_page_tagged_sentences(chunks)
    if not sent_records:
        raise ValueError(
            "Insufficient meaningful body text to summarize (the PDF may only contain "
            "tables, references, or scanned images)."
        )

    probe_texts = [spec.probe for spec in STRUCTURED_SECTION_SPECS]
    sent_texts = [rec["text"] for rec in sent_records]
    embeddings = encode_texts_for_rerank(probe_texts + sent_texts, embedding_model=embedding_model)
    probe_vecs = embeddings[: len(probe_texts)]
    sent_vecs = embeddings[len(probe_texts) :]
    sim_matrix = probe_vecs @ sent_vecs.T

    tokenizer, model = _load_summarizer_model(model_name)

    sections_out: List[Dict[str, Any]] = []
    populated_count = 0
    all_cited_pages: Set[int] = set()

    for idx, spec in enumerate(STRUCTURED_SECTION_SPECS):
        evidence = _score_and_select_section_evidence(
            spec=spec,
            spec_idx=idx,
            sent_records=sent_records,
            sim_matrix=sim_matrix,
            mode_cfg=mode_cfg,
        )
        if not evidence:
            sections_out.append(
                {
                    "number": spec.number,
                    "key": spec.key,
                    "title": spec.title,
                    "available": False,
                    "summary": "Information not available / not explicitly discussed in the uploaded document.",
                    "source_pages": [],
                    "evidence": [],
                }
            )
            continue

        section_summary = _synthesize_section_text(
            evidence=evidence,
            mode_cfg=mode_cfg,
            summary_length=summary_length,
            tokenizer=tokenizer,
            model=model,
        )
        if not section_summary:
            sections_out.append(
                {
                    "number": spec.number,
                    "key": spec.key,
                    "title": spec.title,
                    "available": False,
                    "summary": "Information not available / not explicitly discussed in the uploaded document.",
                    "source_pages": [],
                    "evidence": [],
                }
            )
            continue

        pages = sorted({int(rec["page_number"]) for rec in evidence})
        populated_count += 1
        all_cited_pages.update(pages)
        sections_out.append(
            {
                "number": spec.number,
                "key": spec.key,
                "title": spec.title,
                "available": True,
                "summary": section_summary,
                "source_pages": pages,
                "evidence": [
                    {"page_number": int(rec["page_number"]), "text": rec["text"]}
                    for rec in evidence
                ],
            }
        )

    # Compose executive overview (short & detailed strings) from synthesized sections for compatibility
    available_blocks = [
        f"{sec['title']} (Pages {', '.join(str(p) for p in sec['source_pages'])}): {sec['summary']}"
        for sec in sections_out
        if sec["available"]
    ]
    detailed_summary = "\n\n".join(available_blocks) if available_blocks else (
        "Insufficient structured section text could be confirmed from the uploaded document."
    )

    short_candidates = [
        sec["summary"]
        for sec in sections_out
        if sec["available"] and sec["key"] in ("abstract_summary", "proposed_methodology", "experimental_results", "conclusion")
    ] or [sec["summary"] for sec in sections_out if sec["available"]]
    combined_short_src = " ".join(short_candidates)
    if len(combined_short_src.split()) > 40:
        short_summary = _summarize_text_block(
            combined_short_src,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=90,
            min_length=28,
        )
        if not short_summary or _has_hallucinated_entities(short_summary, short_candidates):
            short_summary = _clean_summary_text(" ".join(short_candidates[:2]))
    else:
        short_summary = _clean_summary_text(combined_short_src)

    return {
        "paper_title": paper_title,
        "summary_length": summary_length,
        "model_name": model_name,
        "embedding_model": embedding_model,
        "sections": sections_out,
        "sections_available": populated_count,
        "sections_total": len(STRUCTURED_SECTION_SPECS),
        "cited_pages": sorted(all_cited_pages),
        "short_summary": short_summary,
        "detailed_summary": detailed_summary,
    }
