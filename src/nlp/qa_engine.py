"""Context-restricted Question Answering engine with document-aware retrieval, multi-fact synthesis & guardrails."""

import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

from src.nlp.model_errors import format_model_load_error
from src.nlp.vector_store import (
    encode_texts_for_rerank,
    get_adjacent_chunk,
    get_neighbor_chunk,
    retrieve_document_aware,
    semantic_search,
)

_QUESTION_STARTERS = {
    "what", "which", "where", "when", "who", "whom", "whose", "how", "why",
    "do", "does", "did", "is", "are", "was", "were", "can", "could", "would",
    "should", "will", "in", "on", "at", "for", "of", "by", "with", "from",
    "the", "a", "an", "explain", "describe", "list", "state", "give", "name",
}
_QA_STOPWORDS = _QUESTION_STARTERS | {
    "this", "that", "these", "those", "it", "its", "many", "much", "they", "their",
    "there", "here", "and", "or", "be", "been", "being", "have", "has", "had",
}
_GENERIC_CAP_WORDS = {
    "ai", "ml", "dl", "iot", "iiot", "edge", "smart", "industrial", "deep",
    "learning", "neural", "network", "networks", "machine", "proposed", "system",
    "framework", "architecture", "model", "models", "method", "methods", "approach",
    "paper", "study", "section", "table", "figure", "fig", "main", "key", "challenges",
}
_NUMERIC_OR_FACT_QUERY_RE = re.compile(
    r"\b(how many|how much|score|bleu|f1|accuracy|precision|recall|perplexity|"
    r"rate|steps?|days?|hours?|years?|date|when|parameters?|size|layers?|"
    r"dimension|gpus?|hardware|optimizer|dropout|warmup|footprint|ge|latency|ram|memory)\b",
    re.I,
)
_ENUMERATION_QUERY_RE = re.compile(
    r"\b(all\s+(?:four|three|five|\d+)|what\s+are\s+the\s+(?:main|key|primary|major|four|five|three)?\s*"
    r"(?:layers|challenges|components|steps|modules|benefits|risks|limitations))\b",
    re.I,
)
_GENERIC_BACKGROUND_RE = re.compile(
    r"(?:\bkeywords:\b|\babstract\b|\boriginally coined\b|\brefers to\s+(?:t\s*he|the|a)\s+use of\b|"
    r"\bprovides the connectivity fabric\b|\bhas recently begun to garner\b|"
    r"\bvarious smart devices will\b|\bvarious research papers have\b|"
    r"\bas per idc estimates\b|\bwhen i refer to\b|\bin contrast,\s*(?:iot|iiot)\s+enables\b|"
    r"\brelated work\b)",
    re.I,
)
_FRAMING_TERMS = {
    "iot", "iiot", "edge", "smart", "industrial", "system", "systems",
    "framework", "architecture", "network", "networks", "security",
    "cybersecurity", "paper", "study", "model", "approach", "affect", "impact",
}
_SECURITY_PROTOCOL_TOKENS = {
    "ipsec", "tls", "dtls", "ssl", "https", "aes", "aes256", "aes-256",
    "simon", "ascon", "chacha20", "present", "sha-1", "xor", "rbac", "puf",
    "mqtt", "spins", "cryptography",
}
_THREAT_CUES_RE = re.compile(
    r"\b(threat(?:s|ening)?|attack(?:s|ers?)?|cyberattack(?:s)?|compromis(?:ed|e)|"
    r"spoofing|denial[- ]of[- ]service|\bdos\b|\bddos\b|botnet(?:s)?|man-in-the-middle|"
    r"data manipulation|tamper(?:ing)?|replay|unauthorized access|illegitimate use|"
    r"illegal access|alteration of meaning|ransomware|malware|model poisoning)\b",
    re.I,
)
_VULN_CUES_RE = re.compile(
    r"\b(vulnerabilit(?:y|ies)|weakness(?:es)?|attack surface|restrictions?|constrained|"
    r"legacy devices?|prioriti[sz]e availability|do not provide|lack(?:s|ing)?|"
    r"drawbacks?|impossible|highly challenging|physically accessible|point of entry|"
    r"enough computing power|cannot be cloned|costly asymmetric)\b",
    re.I,
)
_IMPACT_CUES_RE = re.compile(
    r"\b(impact(?:s|ing)?|consequence(?:s)?|physical safety|unauthorized access to actuation|"
    r"industrial process(?:es)?|important industr(?:y|ies)|real-world risk|"
    r"data integrity|data-integrity|data privacy risk(?:s)?|downtime|disruption|"
    r"operational technology|critical infrastructure|threaten(?:s|ing)?)\b",
    re.I,
)
_PROTOCOL_LIMITATION_RE = re.compile(
    r"\b(drawback(?:s)?|unable|impossible|challenging|lack(?:s|ing)?|without|"
    r"insufficient|cannot|heavy|costly|constrained|restrictions?|unavailable)\b",
    re.I,
)
_ROLE_QUALIFIER_RE = re.compile(
    r"\b(drawback|unable|impossible|challenging|lack|without|insufficient|cannot|"
    r"man-in-the-middle|compromis|attack|threat|vulnerab|risk|spoofing|dos|botnet|"
    r"tamper|replay|manipulation|unauthorized|alteration|legacy|constrained|fail)\b",
    re.I,
)


@lru_cache(maxsize=2)
def _load_qa_model(model_name: str) -> Tuple[object, object]:
    """Load and cache Seq2Seq tokenizer and model for context-grounded QA."""
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `transformers` or `torch` is not installed/loadable."
        ) from exc

    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model.eval()
        if getattr(model.generation_config, "max_length", None) is not None:
            model.generation_config.max_length = None
        return tokenizer, model
    except Exception as exc:
        raise format_model_load_error(model_name, "Question Answering", exc) from exc


def _is_bibliography_chunk(text: str) -> bool:
    """Detect chunks dominated by reference list entries ([1] Author... [2] Author...)."""
    bracket_refs = len(re.findall(r"\[\d+\]\s+[A-Z]", text))
    return bracket_refs >= 3


def _tokenize_terms(text: str) -> Set[str]:
    """Extract lowercase alphanumeric tokens plus split underscore/hyphen parts."""
    raw_tokens = re.findall(r"[a-zA-Z0-9_.-]{2,}", text.lower())
    terms: Set[str] = set()
    for tok in raw_tokens:
        clean_tok = tok.strip("._-")
        if len(clean_tok) >= 2:
            terms.add(clean_tok)
        for part in re.split(r"[_-]+", clean_tok):
            if len(part) >= 2:
                terms.add(part)
    return terms


def _find_ungrounded_entities(question: str, context_text: str) -> List[str]:
    """Detect named entities, hyphenated qualifiers, or 4-digit years absent from context."""
    context_lower = context_text.lower()
    context_terms = _tokenize_terms(context_text)

    missing: List[str] = []
    for year in re.findall(r"\b(?:19|20)\d{2}\b", question):
        if year not in context_lower:
            missing.append(year)

    for compound in re.findall(
        r"\b[A-Z][A-Za-z]+(?:-(?:to|and|or|in|of|[A-Z][A-Za-z]+))+\b", question
    ):
        parts = [
            p.lower()
            for p in compound.split("-")
            if p.lower() not in {"to", "and", "or", "in", "of"}
        ]
        if any(p not in context_terms for p in parts):
            missing.append(compound)

    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9-]*\b", question)
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if idx == 0 and low in _QUESTION_STARTERS:
            continue
        if low in _QA_STOPWORDS:
            continue
        is_acronym = tok.isupper() and len(tok) >= 2
        is_proper = tok[0].isupper() and any(c.islower() for c in tok[1:])
        if is_acronym or is_proper:
            stem = low[:-1] if low.endswith("s") and len(low) > 3 else low
            if (
                low not in context_terms
                and stem not in context_terms
                and stem not in context_lower
            ):
                missing.append(tok)

    return list(dict.fromkeys(missing))


def _filter_strict_missing_entities(
    missing_entities: List[str],
    context_text: str,
    peak_sentence_score: float,
) -> List[str]:
    """Allow close technical abbreviations (e.g. IIoT/IoT) when strong semantic evidence exists."""
    ctx_low = context_text.lower()
    strict_missing: List[str] = []
    for ent in missing_entities:
        low = ent.lower()
        if re.fullmatch(r"(?:19|20)\d{2}", ent) or "-" in ent:
            strict_missing.append(ent)
            continue
        if low == "iiot" and ("iot" in ctx_low or "internet of things" in ctx_low):
            continue
        if low in _GENERIC_CAP_WORDS and peak_sentence_score >= 0.42:
            continue
        strict_missing.append(ent)
    return strict_missing


def _title_from_subquery(subq: str) -> str:
    """Create a clean human-readable aspect label from a decomposed sub-question."""
    cleaned = subq.strip().rstrip("?")
    cleaned = re.sub(
        r"^(?:what\s+(?:are|is|were|was)\s+(?:the\s+)?|how\s+(?:does|do|is|are|can)\s+(?:the\s+)?)",
        "",
        cleaned,
        flags=re.I,
    )
    words = cleaned.split()[:10]
    trailing_stop = {"of", "in", "for", "to", "the", "a", "an", "and", "with", "on", "by"}
    while len(words) > 2 and words[-1].lower() in trailing_stop:
        words.pop()
    return " ".join(words).strip().capitalize()


def _strip_citation_markers(text: str) -> str:
    """Remove bracket reference markers (e.g. [7], [2],[6]) before LLM prompting."""
    cleaned = re.sub(r"\[\d+(?:-\d+)?\](?:\s*[-,]\s*\[\d+(?:-\d+)?\])*", "", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _is_misclassified_security_answer(answer: str, role: str) -> bool:
    """Reject junk fragments, prompt echoes, or security mechanisms mislabeled as threats/vulnerabilities."""
    stripped = answer.strip()
    if not stripped or "insufficient evidence" in stripped.lower():
        return True

    # Reject bare Roman numerals / citation tokens / short framework acronyms
    alpha_tokens = re.findall(r"[A-Za-z]{2,}", stripped)
    if len(alpha_tokens) < 3 or re.fullmatch(r"[\[(]?[ivxIVX0-9]{1,4}[\])]?\.?", stripped):
        return True

    ans_terms = _tokenize_terms(stripped)
    mentions_protocol = bool(ans_terms & _SECURITY_PROTOCOL_TOKENS)
    has_failure_qualifier = bool(_ROLE_QUALIFIER_RE.search(stripped))

    if role == "threats":
        if mentions_protocol and not _PROTOCOL_LIMITATION_RE.search(stripped):
            return True
        if not _THREAT_CUES_RE.search(stripped):
            return True
    elif role == "vulnerabilities":
        if mentions_protocol and not _PROTOCOL_LIMITATION_RE.search(stripped):
            return True
        if not (_VULN_CUES_RE.search(stripped) or has_failure_qualifier):
            return True
    elif role == "impact":
        # Reject prompt-echo adjective fragments or numbered architecture summary items
        if re.search(r"\b(\w+),\s*\1\b", stripped.lower()) or re.match(r"^(?:\(?[ivx]+\)|i+\))", stripped, re.I):
            return True
        if not _IMPACT_CUES_RE.search(stripped):
            return True
    return False


def _is_security_threat_analysis_query(question: str) -> bool:
    """Detect multi-part questions asking about security threats and vulnerabilities."""
    q_low = question.lower()
    has_threat = bool(re.search(r"\b(threats?|attacks?|adversar)\b", q_low))
    has_vuln = bool(re.search(r"\b(vulnerabilit(?:y|ies)|weakness(?:es)?)\b", q_low))
    return has_threat and has_vuln


def _extract_enumeration_dimensions(question: str) -> List[Tuple[str, str, str]]:
    """Decompose multi-dimensional queries ending in 'A, B, and C' into per-dimension subqueries."""
    q = question.strip().rstrip("?.!")
    # Match predicate + trailing comma/and-separated dimensions (e.g. "can affect A, B, and C")
    m = re.match(
        r"^(?P<prefix>.+?\b(?:affect|impact|influence|improve|reduce|increase|enhance|"
        r"limit|protect|address|evaluate|support|provide|on|for|across|regarding|"
        r"including|in terms of)\s+)(?P<dims>[^?]+)$",
        q,
        flags=re.I,
    )
    if not m:
        return []

    dims_raw = m.group("dims").strip()
    # Must contain a list separator (at least one comma before "and" or 2+ items) to avoid splitting ordinary phrases
    if "," not in dims_raw:
        return []

    raw_parts = [p.strip(" ,;") for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", dims_raw, flags=re.I)]
    dims = [p for p in raw_parts if p]
    if not (2 <= len(dims) <= 5):
        return []

    verb_guard = re.compile(r"\b(is|are|was|were|did|does|do|balanced|compared|between|which|that)\b", re.I)
    for d in dims:
        if len(d.split()) > 5 or verb_guard.search(d):
            return []

    prefix = m.group("prefix").strip()
    # Avoid splitting "What are the challenges in A, B, and C?" if items are tiny single letters
    if any(len(d) < 3 for d in dims):
        return []

    return [
        ("dimension", d.title(), f"{prefix} {d}?")
        for d in dims
    ]


def _decompose_question_aspects(question: str) -> List[Tuple[str, str, str]]:
    """Decompose complex/multi-fact questions into typed sub-queries: (mode, label, query).

    Modes:
      - 'security_analysis': 3-part analysis (threats, vulnerabilities, operational impact)
      - 'dimension': N-dimension question ("affect A, B, and C")
      - 'clause': multi-clause question ("What are X, and how does Y address them?")
      - 'aspect': conjunctive multi-fact metric/entity query ("What are the X and Y?")
      - 'list': enumeration question ("What are all four layers...", "What are the main challenges...")
      - 'single': regular single-focus question
    """
    q = question.strip().rstrip("?")

    if _is_security_threat_analysis_query(question):
        return [
            ("security_analysis", "Security Threats", question),
            ("security_analysis", "Security Vulnerabilities", question),
            ("security_analysis", "Impact on Industrial Operations", question),
        ]

    dim_aspects = _extract_enumeration_dimensions(question)
    if len(dim_aspects) >= 3:
        return dim_aspects

    # 1. Explicit multi-clause questions
    clauses = [
        p.strip(" ,;")
        for p in re.split(
            r"(?:,\s*and\s+(?=how|what|why|which|where|when|describe|explain)|;\s*"
            r"|\band\s+(?=how\s+does|how\s+do|how\s+is|how\s+are|what\s+are|what\s+is|what\s+was|what\s+were))",
            q,
            flags=re.I,
        )
        if len(p.strip().split()) >= 3
    ]
    if len(clauses) > 1:
        anchor_terms = [
            w
            for w in re.findall(r"[A-Za-z0-9-]+", clauses[0])
            if w.lower() not in _QA_STOPWORDS and len(w) >= 3
        ]
        anchor = " ".join(anchor_terms[:4])
        results: List[Tuple[str, str, str]] = []
        for i, c in enumerate(clauses):
            if i > 0 and anchor and re.search(r"\b(them|it|these|those|this)\b", c, re.I):
                c = re.sub(r"\b(them|it|these|those)\b", anchor, c, count=1, flags=re.I)
            sq = c + "?"
            results.append(("clause", _title_from_subquery(sq), sq))
        return results

    # 2. Conjunctive multi-fact noun pairs: "What [are/is/were] [the] <A> and <B> [tail]?"
    m = re.match(
        r"^(what\s+(?:(?:are|is|were|was)\s+)?(?:the\s+)?)(.+?)\s+and\s+(.+?)"
        r"(?:\s+((?:of|for|in|on|used|achieved|reported|did|does|do|are|is|were|was)\b.*))?$",
        q,
        flags=re.I,
    )
    if m:
        part_a = m.group(2).strip(" ,")
        part_b = m.group(3).strip(" ,")
        tail = (m.group(4) or "").strip()
        if (
            len(part_a.split()) <= 5
            and len(part_b.split()) <= 5
            and not re.search(r"\b(between|compare|balanced|versus|vs|difference)\b", q, re.I)
        ):
            # Singularize plural verb tail when asking about one aspect (e.g., "are reported" -> "is reported")
            tail_clean = re.sub(r"^are\b", "is", tail, flags=re.I)
            tail_clean = re.sub(r"^were\b", "was", tail_clean, flags=re.I)
            suffix = f" {tail_clean}" if tail_clean else ""
            sq_a = f"What is the {part_a}{suffix}?".strip()
            sq_b = f"What is the {part_b}{suffix}?".strip()
            return [
                ("aspect", part_a.strip().title(), sq_a),
                ("aspect", part_b.strip().title(), sq_b),
            ]

    # 3. Enumeration / list questions (architecture layers, challenges, components)
    if _ENUMERATION_QUERY_RE.search(q):
        return [("list", _title_from_subquery(question), question)]

    return [("single", "", question)]


def _lookup_neighbor(
    doc_id: int,
    chunk_idx: int,
    offset: int,
    chunks_fallback: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    neighbor = get_neighbor_chunk(doc_id, chunk_idx, offset=offset)
    if not neighbor and chunks_fallback:
        target = chunk_idx + offset
        for ch in chunks_fallback:
            if (
                int(ch.get("document_id", -1)) == doc_id
                and int(ch.get("chunk_index", -1)) == target
            ):
                return ch
    return neighbor


def _expand_with_same_page_neighbor(
    hit: Dict[str, Any], chunks_fallback: List[Dict[str, Any]]
) -> str:
    """Append immediate next chunk on the same page so split sections/formulas stay intact."""
    doc_id = hit.get("document_id")
    chunk_idx = hit.get("chunk_index")
    content = hit["content"]
    if doc_id is None or chunk_idx is None:
        return content

    next_chunk = get_adjacent_chunk(int(doc_id), int(chunk_idx))
    if not next_chunk and chunks_fallback:
        for ch in chunks_fallback:
            if (
                int(ch.get("document_id", -1)) == int(doc_id)
                and int(ch.get("chunk_index", -1)) == int(chunk_idx) + 1
            ):
                next_chunk = ch
                break

    if next_chunk and int(next_chunk.get("page_number", -1)) == int(hit.get("page_number", -2)):
        overlap_probe = next_chunk["content"][:80]
        pos = content.find(overlap_probe)
        if pos != -1:
            return content[:pos] + next_chunk["content"]
        return content + " " + next_chunk["content"]
    return content


def _expand_hit_with_boundaries(
    hit: Dict[str, Any], chunks_fallback: List[Dict[str, Any]]
) -> Tuple[str, List[int]]:
    """Stitch split boundary sentences from previous/next chunks while tracking exact pages."""
    doc_id = hit.get("document_id")
    chunk_idx = hit.get("chunk_index")
    page_num = int(hit.get("page_number", 0))
    pages_used = [page_num] if page_num > 0 else []
    content = hit["content"].strip()

    if doc_id is None or chunk_idx is None:
        return content, pages_used

    doc_id_i = int(doc_id)
    chunk_idx_i = int(chunk_idx)

    if content and content[0].islower():
        prev_chunk = _lookup_neighbor(doc_id_i, chunk_idx_i, -1, chunks_fallback)
        if prev_chunk:
            prev_sents = _split_clean_sentences(prev_chunk["content"])
            if prev_sents:
                content = " ".join(prev_sents[-2:]) + " " + content
                prev_page = int(prev_chunk.get("page_number", 0))
                if prev_page > 0 and prev_page not in pages_used:
                    pages_used.append(prev_page)

    next_chunk = _lookup_neighbor(doc_id_i, chunk_idx_i, 1, chunks_fallback)
    if next_chunk:
        next_page = int(next_chunk.get("page_number", 0))
        if next_page == page_num:
            probe = next_chunk["content"][:80]
            pos = content.find(probe)
            if pos != -1:
                content = content[:pos] + next_chunk["content"]
            else:
                content = content + " " + next_chunk["content"]
        elif content and content[-1] not in ".!?" and not _is_bibliography_chunk(next_chunk["content"]):
            next_sents = _split_clean_sentences(next_chunk["content"])
            if next_sents:
                content = content + " " + " ".join(next_sents[:2])
                if next_page > 0 and next_page not in pages_used:
                    pages_used.append(next_page)

    return content, sorted(pages_used)


def _split_clean_sentences(text: str) -> List[str]:
    """Split text into clean sentences while protecting academic abbreviations."""
    protected = re.sub(
        r"\b(Fig|Figs|Table|Sec|Eq|No|Vol|pp|Dr|Prof|Mr|Ms|vs|al|i\.e|e\.g)\.",
        r"\1<DOT>",
        text,
    )
    # Break glued banner/section/caption tokens so prose sentences are isolated cleanly
    protected = re.sub(r"\s+\b(ABSTRACT|INTRODUCTION|CONCLUSION|REFERENCES)\b\s+", "\n", protected)
    protected = re.sub(r"\s+(?=(?:Fig|Figure|Table)\s+\d+\b)", "\n", protected)
    protected = re.sub(
        r"(?:^|\s)(\d{1,2}\.\d+(?:\.\d+)*)\s+([A-Z][A-Za-z0-9 -]{2,35})(?=\s+[A-Z])",
        r" \2: ",
        protected,
    )
    dangling_re = re.compile(r"\b(?:that|which|and|or|the|a|an|of|for|to|in|with)$", re.I)
    cleaned: List[str] = []
    for raw in re.split(r"(?<=[.!?])\s+|\n+", protected):
        sent = raw.replace("<DOT>", ".").strip()
        if not sent or len(sent.split()) < 3:
            continue
        if re.match(r"^(?:keywords:|abstract\b|introduction\b)", sent, re.I):
            continue
        if not sent.endswith((".", "!", "?")) and dangling_re.search(sent):
            continue
        cleaned.append(sent)
    return cleaned


def _rerank_evidence_sentences(
    question: str,
    hits: List[Dict[str, Any]],
    chunks_fallback: List[Dict[str, Any]],
    embedding_model: str,
    max_sentences: int = 8,
) -> Tuple[List[Dict[str, Any]], str]:
    """Rerank sentences across top retrieved hits using Sentence-BERT + lexical/structural cues."""
    q_terms = {t for t in _tokenize_terms(question) if t not in _QA_STOPWORDS}
    wants_fact = bool(_NUMERIC_OR_FACT_QUERY_RE.search(question))
    wants_list = bool(_ENUMERATION_QUERY_RE.search(question))

    sentence_records: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()
    full_expanded_texts: List[str] = []

    for hit_rank, hit in enumerate(hits):
        if hit_rank < 3:
            expanded, _ = _expand_hit_with_boundaries(hit, chunks_fallback)
        else:
            expanded = hit["content"]
        full_expanded_texts.append(expanded)
        sents = _split_clean_sentences(expanded)
        for s_idx, sent in enumerate(sents):
            if sent in seen_texts:
                continue
            seen_texts.add(sent)
            sentence_records.append(
                {
                    "filename": hit["filename"],
                    "page_number": int(hit["page_number"]),
                    "chunk_score": float(hit["score"]),
                    "hit_rank": hit_rank,
                    "sent_idx": s_idx,
                    "chunk_sents": sents,
                    "text": sent,
                }
            )

    if not sentence_records:
        return [], " ".join(full_expanded_texts)

    texts_to_encode = [question] + [rec["text"] for rec in sentence_records]
    embeddings = encode_texts_for_rerank(texts_to_encode, embedding_model=embedding_model)
    q_vec = embeddings[0]
    sent_vecs = embeddings[1:]
    sem_scores = (sent_vecs @ q_vec).tolist()

    compounds = [c.lower() for c in re.findall(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,})+\b", question)]
    enum_cue_re = re.compile(
        r"\b(consists of|spans the|comprises|includes|four-layer|five-layer|layer|"
        r"challenges|restrictions|prioritise|prioritize|compromised|limitation)\b",
        re.I,
    )

    specific_q_terms = {t for t in q_terms if t not in _FRAMING_TERMS}

    for rec, sem_score in zip(sentence_records, sem_scores):
        sent_terms = _tokenize_terms(rec["text"])
        sent_low = rec["text"].lower()
        lexical_hits = len(q_terms & sent_terms)
        specific_hits = len(specific_q_terms & sent_terms)
        compound_bonus = 0.14 * sum(1 for c in compounds if c in sent_low)
        numeric_bonus = 0.08 if (wants_fact and re.search(r"\d", rec["text"])) else 0.0
        list_bonus = 0.09 if (wants_list and enum_cue_re.search(rec["text"])) else 0.0
        specificity_bonus = min(0.16, 0.08 * specific_hits)
        intro_penalty = (
            -0.18
            if (_GENERIC_BACKGROUND_RE.search(rec["text"]) and specific_hits == 0)
            else 0.0
        )
        caption_penalty = (
            -0.18
            if re.match(r"^(?:Fig|Figure|Table)\s+\d+\b", rec["text"], re.I)
            else 0.0
        )
        digits = sum(1 for ch in rec["text"] if ch.isdigit())
        table_penalty = (
            -0.05 if (len(rec["text"]) > 260 and digits / len(rec["text"]) > 0.25) else 0.0
        )
        rec["sem_score"] = float(sem_score)
        rec["specific_hits"] = int(specific_hits)
        rec["rank_score"] = (
            float(sem_score)
            + 0.20 * rec["chunk_score"]
            + min(0.24, 0.06 * lexical_hits)
            + specificity_bonus
            + compound_bonus
            + numeric_bonus
            + list_bonus
            + intro_penalty
            + caption_penalty
            + table_penalty
        )

    sentence_records.sort(key=lambda r: r["rank_score"], reverse=True)

    selected: List[Dict[str, Any]] = []
    seen_pages: Set[Tuple[str, int]] = set()
    for rec in sentence_records:
        key = (rec["filename"], rec["page_number"])
        if key not in seen_pages and len(selected) < min(5, max_sentences):
            selected.append(rec)
            seen_pages.add(key)
    for rec in sentence_records:
        if len(selected) >= max_sentences:
            break
        if rec not in selected:
            selected.append(rec)
    selected.sort(key=lambda r: r["rank_score"], reverse=True)
    return selected, " ".join(full_expanded_texts)


def _build_coherent_windows(
    top_sentences: List[Dict[str, Any]], max_chars: int = 2700, max_windows: int = 5
) -> Tuple[str, List[Tuple[str, int]]]:
    """Build coherent multi-sentence context blocks across distinct source pages."""
    windows: List[str] = []
    used_pages: List[Tuple[str, int]] = []
    seen_pages: Set[Tuple[str, int]] = set()
    seen_ranges: Set[Tuple[int, int]] = set()
    used_chars = 0

    ordered_candidates: List[Dict[str, Any]] = []
    remaining_candidates: List[Dict[str, Any]] = []
    for rec in top_sentences:
        page_key = (rec["filename"], int(rec["page_number"]))
        if page_key not in seen_pages:
            ordered_candidates.append(rec)
            seen_pages.add(page_key)
        else:
            remaining_candidates.append(rec)
    ordered_candidates.extend(remaining_candidates)

    for w_idx, rec in enumerate(ordered_candidates, start=1):
        sents = rec.get("chunk_sents") or [rec["text"]]
        idx = int(rec.get("sent_idx", 0))
        hit_rank = int(rec.get("hit_rank", 0))

        w_start = max(0, idx - 1)
        w_end = min(len(sents), idx + 4)

        sig = (hit_rank, w_start // 2)
        if sig in seen_ranges:
            continue
        seen_ranges.add(sig)

        snippet = " ".join(sents[w_start:w_end])
        entry = f"Excerpt {w_idx} ({rec['filename']}, Page {rec['page_number']}): {snippet[:750]}"
        if used_chars + len(entry) > max_chars and windows:
            continue
        windows.append(entry)
        used_chars += len(entry)
        pg_pair = (rec["filename"], int(rec["page_number"]))
        if pg_pair not in used_pages:
            used_pages.append(pg_pair)
        if len(windows) >= max_windows:
            break

    return "\n\n".join(windows), used_pages


INSUFFICIENT_INFO_MESSAGE = (
    "The uploaded research papers do not contain sufficient information to answer this question."
)


def _insufficient_response(detail: str = "") -> str:
    """Format refusal with the required message plus explicit insufficient-evidence context."""
    clean_detail = detail.strip().rstrip(".")
    if clean_detail:
        return f"{INSUFFICIENT_INFO_MESSAGE} Insufficient evidence: {clean_detail}."
    return f"{INSUFFICIENT_INFO_MESSAGE} Insufficient evidence was found in the retrieved passages."


def _format_sources(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate sources by (filename, page_number), preserving highest relevance and supporting passage."""
    best_by_page: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for item in items:
        key = (item["filename"], int(item["page_number"]))
        score = round(float(item["score"]), 4)
        if key not in best_by_page or score > best_by_page[key]["score"]:
            supporting = (item.get("matched_text") or item.get("content") or "").strip()
            content = item["content"].strip()
            snippet = supporting if supporting else content
            entry: Dict[str, Any] = {
                "filename": item["filename"],
                "page_number": int(item["page_number"]),
                "score": score,
                "excerpt": snippet[:360] + ("..." if len(snippet) > 360 else ""),
            }
            if "faiss_score" in item:
                entry["faiss_score"] = round(float(item["faiss_score"]), 4)
            if "sentence_score" in item:
                entry["sentence_score"] = round(float(item["sentence_score"]), 4)
            best_by_page[key] = entry
    return sorted(best_by_page.values(), key=lambda x: x["score"], reverse=True)


def _generate_flan_answer(
    question: str,
    context_text: str,
    qa_model: str,
    allow_escape: bool,
    list_mode: bool = False,
    security_guard: bool = False,
) -> str:
    """Run deterministic FLAN-T5 generation strictly bounded to retrieved evidence."""
    import torch

    clean_ctx = _strip_citation_markers(context_text)
    role_rule = (
        " Do NOT classify defensive security mechanisms or protocols (such as IPsec, TLS, AES, RBAC, or ciphers) "
        "as threats unless the excerpt explicitly calls them a threat."
        if security_guard
        else ""
    )

    if list_mode:
        prompt = (
            "Read the research paper excerpts below and list ALL relevant items, layers, mechanisms, or challenges "
            "stated in the text using ONLY facts from the excerpts. Include every specific item mentioned."
            f"{role_rule}\n\n"
            f"Excerpts:\n{clean_ctx[:2800]}\n\n"
            f"Question: {question}\n"
            "Complete Answer:"
        )
    elif allow_escape:
        prompt = (
            "Using ONLY the evidence passages below, answer the question concisely and accurately, "
            "including exact numbers, metrics, model names, mechanisms, or dates."
            f"{role_rule} "
            "Reply 'Insufficient evidence in the provided document.' only if the passages do not address the question.\n\n"
            f"Evidence:\n{clean_ctx[:2600]}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
    else:
        prompt = (
            "Read the research paper excerpts below and answer the question directly using ONLY facts, "
            "mechanisms, metrics, and terms stated in these excerpts."
            f"{role_rule}\n\n"
            f"Excerpts:\n{clean_ctx[:2600]}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

    tokenizer, model = _load_qa_model(qa_model)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=None,
            max_new_tokens=180 if list_mode else 160,
            num_beams=2,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def _diversify_candidates(hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    """Select top hits ensuring multi-page diversity while favoring dominant matching papers."""
    if not hits:
        return []
    top_score = float(hits[0].get("score", 0.0))
    top_doc = hits[0].get("document_id")

    prioritized: List[Dict[str, Any]] = []
    secondary: List[Dict[str, Any]] = []
    for hit in hits:
        if hit.get("document_id") == top_doc or (top_score - float(hit.get("score", 0.0))) <= 0.14:
            prioritized.append(hit)
        else:
            secondary.append(hit)
    ordered = prioritized + secondary

    selected: List[Dict[str, Any]] = []
    seen_pages: Set[Tuple[int, int]] = set()
    for hit in ordered:
        key = (int(hit.get("document_id", 0)), int(hit.get("page_number", 0)))
        if key not in seen_pages:
            selected.append(hit)
            seen_pages.add(key)
            if len(selected) >= top_k:
                break
    for hit in ordered:
        if len(selected) >= top_k:
            break
        if hit not in selected:
            selected.append(hit)
    return selected


def _expand_retrieval_hints(query: str, extra_hint: str = "") -> str:
    """Add benign technical abbreviation synonyms for retrieval without altering prompt question."""
    hints: List[str] = [query]
    if extra_hint:
        hints.append(extra_hint)
    q_low = query.lower()
    if "gate equivalent" in q_low:
        hints.append("GE gate")
    if "remaining useful life" in q_low:
        hints.append("RUL")
    if "industrial iot" in q_low or "industrial internet of things" in q_low:
        hints.append("IIoT IoT")
    return " ".join(h for h in hints if h).strip()


def _verify_aspect_evidence(
    aspect_q: str,
    scoped_doc_ids: List[int],
    chunks_fallback: List[Dict[str, Any]],
    top_k: int,
    similarity_threshold: float,
    embedding_model: str,
    qa_model: str,
    list_mode: bool = False,
    retrieval_hint: str = "",
) -> Dict[str, Any]:
    """Retrieve, verify, and answer a single query or sub-aspect inside scoped_doc_ids."""
    fetch_k = max(top_k + 3, 7) if list_mode else max(top_k * 2, 8)
    retrieval_query = _expand_retrieval_hints(aspect_q, retrieval_hint)
    hits = semantic_search(
        query=retrieval_query,
        document_ids=scoped_doc_ids,
        top_k=fetch_k,
        embedding_model=embedding_model,
        chunks_fallback=chunks_fallback,
    )
    non_bib = [r for r in hits if not _is_bibliography_chunk(r["content"])]
    pool = non_bib if non_bib else hits

    sentence_gate = max(similarity_threshold + 0.12, 0.44)
    relevant_pool = [
        r
        for r in pool
        if (r["score"] >= similarity_threshold or r.get("sentence_score", 0.0) >= sentence_gate)
    ]
    if not relevant_pool:
        return {
            "grounded": False,
            "answer": "Insufficient evidence in retrieved passages for this point.",
            "sources": [],
            "context": "",
            "top_sentences": [],
            "relevant": [],
        }

    relevant = _diversify_candidates(
        relevant_pool, top_k=max(top_k + 2, 6) if list_mode else max(top_k, 4)
    )
    top_sentences, full_expanded = _rerank_evidence_sentences(
        question=retrieval_query,
        hits=relevant,
        chunks_fallback=chunks_fallback,
        embedding_model=embedding_model,
        max_sentences=10 if list_mode else 8,
    )
    peak_sent = max(
        [float(r.get("sem_score", r["chunk_score"])) for r in top_sentences],
        default=float(relevant[0].get("sentence_score", relevant[0]["score"])),
    )

    raw_missing = _find_ungrounded_entities(aspect_q, full_expanded)
    strict_missing = _filter_strict_missing_entities(raw_missing, full_expanded, peak_sent)
    if strict_missing:
        return {
            "grounded": False,
            "answer": f"Not mentioned in retrieved passages ({', '.join(strict_missing)}).",
            "sources": relevant[:2],
            "context": "",
            "top_sentences": top_sentences,
            "relevant": relevant,
        }

    q_terms = {t for t in _tokenize_terms(retrieval_query) if t not in _QA_STOPWORDS}
    ctx_terms = _tokenize_terms(full_expanded)
    lex_overlap = len(q_terms & ctx_terms)
    strong_evidence = peak_sent >= 0.45 and (lex_overlap >= 2 or not q_terms)

    ctx_text, used_pages = _build_coherent_windows(
        top_sentences,
        max_chars=2900 if list_mode else 2500,
        max_windows=5 if list_mode else 4,
    )
    if not ctx_text:
        ctx_text = "\n\n".join(
            f"Excerpt {i + 1} ({h['filename']}, Page {h['page_number']}): {h['content'][:600]}"
            for i, h in enumerate(relevant[:3])
        )
        used_pages = [(h["filename"], int(h["page_number"])) for h in relevant[:3]]

    ans = _generate_flan_answer(
        question=aspect_q,
        context_text=ctx_text,
        qa_model=qa_model,
        allow_escape=not strong_evidence,
        list_mode=list_mode,
    )

    if _NUMERIC_OR_FACT_QUERY_RE.search(aspect_q) and "insufficient evidence" in ans.lower():
        return {
            "grounded": False,
            "answer": "Insufficient evidence in retrieved passages for this point.",
            "sources": relevant[:2],
            "context": ctx_text,
            "top_sentences": top_sentences,
            "relevant": relevant,
        }

    # Verify every number emitted by FLAN-T5 exists verbatim at word boundaries in context;
    # if a leading digit was dropped (e.g. '56 GE' from '1956 GE'), fix from exact token
    if ctx_text:
        for num in re.findall(r"\b\d+(?:\.\d+)?\b", ans):
            if not re.search(rf"(?<![\d.]){re.escape(num)}(?![\d.])", ctx_text):
                superset = re.search(rf"\b(\d+{re.escape(num)}(?:\.\d+)?)\b", ctx_text)
                if superset:
                    ans = re.sub(rf"\b{re.escape(num)}\b", superset.group(1), ans, count=1)
                elif top_sentences:
                    # Fall back to exact highest-scoring grounded sentence containing numbers
                    num_sents = [
                        r["text"]
                        for r in top_sentences
                        if re.search(r"\d", r["text"]) and r.get("sem_score", 0.0) >= 0.35
                    ]
                    if num_sents:
                        ans = num_sents[0]
                    break

    # For challenge/risk/mechanism enumerations, expand single terse fragment using verified points
    is_challenge_enum = bool(
        re.search(r"\b(challenges|risks|limitations|benefits|advantages|mechanisms)\b", aspect_q, re.I)
    )
    if list_mode and is_challenge_enum and "," not in ans and len(ans.split()) <= 14 and len(top_sentences) >= 2:
        pts: List[str] = []
        seen_sigs: Set[str] = set()
        for rec in top_sentences:
            txt = rec["text"].strip()
            if len(txt.split()) < 6 or rec.get("sem_score", 0.0) < 0.25:
                continue
            sig = " ".join(sorted(_tokenize_terms(txt))[:5])
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            pts.append(f"{len(pts) + 1}. {txt} ({rec['filename']}, Page {rec['page_number']})")
            if len(pts) >= 4:
                break
        if len(pts) >= 2:
            ans = "\n".join(pts)

    insufficient_flag = "insufficient evidence" in ans.lower() or not ans
    return {
        "grounded": not insufficient_flag,
        "answer": ans or "Insufficient evidence in retrieved passages.",
        "sources": relevant,
        "used_pages": used_pages,
        "context": ctx_text,
        "top_sentences": top_sentences,
        "relevant": relevant,
    }


def _collect_boundary_hits(
    relevant: List[Dict[str, Any]],
    top_sentences: List[Dict[str, Any]],
    chunks_fallback: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Add boundary page citation ONLY when the winning evidence sits near a split edge."""
    extra: List[Dict[str, Any]] = []
    for hit in relevant[:2]:
        _, spanned_pages = _expand_hit_with_boundaries(hit, chunks_fallback)
        hit_page = int(hit["page_number"])
        if len(spanned_pages) <= 1:
            continue
        matching_recs = [
            rec
            for rec in top_sentences[:3]
            if rec["filename"] == hit["filename"] and int(rec["page_number"]) == hit_page
        ]
        if not matching_recs:
            continue
        best_rec = matching_recs[0]
        total_s = len(best_rec.get("chunk_sents") or [])
        s_idx = int(best_rec.get("sent_idx", 0))
        for pno in spanned_pages:
            if pno < hit_page and s_idx <= 2:
                neighbor = _lookup_neighbor(
                    int(hit["document_id"]), int(hit["chunk_index"]), -1, chunks_fallback
                )
            elif pno > hit_page and total_s > 0 and s_idx >= max(0, total_s - 3):
                neighbor = _lookup_neighbor(
                    int(hit["document_id"]), int(hit["chunk_index"]), 1, chunks_fallback
                )
            else:
                neighbor = None
            if neighbor:
                n_copy = dict(neighbor)
                n_copy["score"] = round(max(float(hit["score"]) - 0.02, 0.0), 4)
                n_copy["faiss_score"] = hit.get("faiss_score", n_copy["score"])
                n_copy["sentence_score"] = hit.get("sentence_score", n_copy["score"])
                extra.append(n_copy)
    return extra


def _retrieve_and_synthesize_security_section(
    role: str,
    topic_query: str,
    scoped_doc_ids: List[int],
    chunks_fallback: List[Dict[str, Any]],
    top_k: int,
    similarity_threshold: float,
    embedding_model: str,
    qa_model: str,
) -> Dict[str, Any]:
    """Retrieve and verify role-specific evidence for threats, vulnerabilities, or operational impact."""
    role_specs = {
        "threats": {
            "search": f"{topic_query} cyberattacks threats spoofing denial of service botnet unauthorized access tampering data alteration compromises",
            "prompt_q": f"What specific security threats or cyberattacks are identified in the document regarding {topic_query}?",
            "cue_re": _THREAT_CUES_RE,
        },
        "vulnerabilities": {
            "search": f"{topic_query} security vulnerabilities attack surface hardware constraints legacy controllers lack authentication protocol limitations",
            "prompt_q": f"What security vulnerabilities, system limitations, or device weaknesses are identified regarding {topic_query}?",
            "cue_re": _VULN_CUES_RE,
        },
        "impact": {
            "search": f"{topic_query} impact consequences physical safety actuation maintenance scheduling industrial processes operational disruption data privacy",
            "prompt_q": f"What operational, physical, or industrial impacts of security threats are described regarding {topic_query}?",
            "cue_re": _IMPACT_CUES_RE,
        },
    }
    spec = role_specs[role]
    hits = semantic_search(
        query=spec["search"],
        document_ids=scoped_doc_ids,
        top_k=max(top_k + 4, 8),
        embedding_model=embedding_model,
        chunks_fallback=chunks_fallback,
    )
    non_bib = [r for r in hits if not _is_bibliography_chunk(r["content"])]
    pool = non_bib if non_bib else hits

    sentence_gate = max(similarity_threshold + 0.08, 0.36)
    relevant = [
        r
        for r in pool
        if (r["score"] >= max(0.24, similarity_threshold - 0.04) or r.get("sentence_score", 0.0) >= sentence_gate)
    ]
    if not relevant:
        return {"grounded": False, "summary": "", "sources": [], "supporting": "", "context": ""}

    # Gather sentences across up to 6 diverse pages/chunks across scoped_doc_ids
    candidates = _diversify_candidates(relevant, top_k=max(top_k + 2, 6))
    top_sents, _ = _rerank_evidence_sentences(
        question=spec["search"],
        hits=candidates,
        chunks_fallback=chunks_fallback,
        embedding_model=embedding_model,
        max_sentences=14,
    )

    cue_re = spec["cue_re"]
    role_records: List[Dict[str, Any]] = []
    for rec in top_sents:
        txt = rec["text"].strip()
        if len(txt.split()) < 6:
            continue
        cue_matches = len(cue_re.findall(txt))
        if cue_matches == 0:
            continue
        # Exclude pure defense descriptions when looking for threats unless they cite attacks/compromises
        if role == "threats" and (set(_tokenize_terms(txt)) & _SECURITY_PROTOCOL_TOKENS) and not _THREAT_CUES_RE.search(txt):
            continue
        role_score = float(rec.get("sem_score", 0.0)) + 0.12 * min(3, cue_matches)
        if role == "threats" and re.match(r"^(?:Fig|Table|We utilize|Within the|Proposed)\b", txt, re.I):
            role_score -= 0.16
        if role == "vulnerabilities" and re.search(r"\b(restrictions?|legacy devices?|prioriti[sz]e availability|do not provide|attack surface)\b", txt, re.I):
            role_score += 0.12
        rec_copy = dict(rec)
        rec_copy["role_score"] = role_score
        role_records.append(rec_copy)

    role_records.sort(key=lambda r: r["role_score"], reverse=True)
    if not role_records:
        return {"grounded": False, "summary": "", "sources": [], "supporting": "", "context": ""}

    # Pick diverse top sentences across documents/pages for supporting passages & synthesis
    selected_role_recs: List[Dict[str, Any]] = []
    seen_sigs: Set[str] = set()
    for rec in role_records:
        sig = " ".join(sorted(_tokenize_terms(rec["text"]))[:6])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        selected_role_recs.append(rec)
        if len(selected_role_recs) >= 3:
            break

    ctx_lines = [
        f"Excerpt {i} ({rec['filename']}, Page {rec['page_number']}): {_strip_citation_markers(rec['text'])}"
        for i, rec in enumerate(selected_role_recs, start=1)
    ]
    ctx_text = "\n\n".join(ctx_lines)
    ans = _generate_flan_answer(
        question=spec["prompt_q"],
        context_text=ctx_text,
        qa_model=qa_model,
        allow_escape=False,
        list_mode=True,
        security_guard=True,
    )

    if _is_misclassified_security_answer(ans, role):
        # Fall back directly to verified verbatim role sentences (zero fabrication)
        ans = " ".join(
            _strip_citation_markers(r["text"]).rstrip(".") + "."
            for r in selected_role_recs[:2]
        )

    best_rec = selected_role_recs[0]
    supporting = _strip_citation_markers(best_rec["text"])
    if len(supporting) > 300:
        supporting = supporting[:297].rstrip() + "..."

    used_keys = {(r["filename"], int(r["page_number"])) for r in selected_role_recs}
    matched_sources = [
        {
            "filename": r["filename"],
            "page_number": int(r["page_number"]),
            "score": round(max(float(r.get("chunk_score", 0.5)), float(r.get("sem_score", 0.5))), 4),
            "content": r["text"],
            "matched_text": r["text"],
        }
        for r in selected_role_recs
        if (r["filename"], int(r["page_number"])) in used_keys
    ]
    return {
        "grounded": True,
        "summary": ans.strip(),
        "sources": matched_sources,
        "supporting": supporting,
        "context": ctx_text,
    }


def _is_prompt_echo_without_evidence(answer: str, question: str, context_text: str) -> bool:
    """Detect when FLAN-T5 merely parroted question wording rather than facts from context."""
    ans_terms = {t for t in _tokenize_terms(answer) if t not in _QA_STOPWORDS}
    if not ans_terms:
        return True
    ctx_terms = _tokenize_terms(context_text)
    q_terms = {t for t in _tokenize_terms(question) if t not in _QA_STOPWORDS}

    # If majority of answer content words come from question instead of context, reject echo
    in_ctx = len(ans_terms & ctx_terms)
    ctx_coverage = in_ctx / len(ans_terms)
    only_from_q = len((ans_terms & q_terms) - ctx_terms)
    if ctx_coverage < 0.45 or (only_from_q >= 2 and in_ctx < len(ans_terms)):
        return True
    return False


def _stem_match_count(target_terms: Set[str], text_terms: Set[str]) -> int:
    """Count how many target terms appear directly or via 5-char stem prefix in text."""
    hits = 0
    for tgt in target_terms:
        if tgt in text_terms:
            hits += 1
            continue
        stem = tgt[:5] if len(tgt) >= 6 else tgt
        if len(stem) >= 4 and any(tt.startswith(stem) for tt in text_terms):
            hits += 1
    return hits


def _evaluate_dimension_evidence(
    dimension_label: str,
    dimension_query: str,
    scoped_doc_ids: List[int],
    chunks_fallback: List[Dict[str, Any]],
    top_k: int,
    similarity_threshold: float,
    embedding_model: str,
    qa_model: str,
) -> Dict[str, Any]:
    """Retrieve and verify direct statement, reasonable inference, or unavailability for one dimension."""
    dim_terms = {t for t in _tokenize_terms(dimension_label) if t not in _QA_STOPWORDS}

    # Isolate the causal/action predicate part of the query cleanly (e.g. "cybersecurity attacks in IIoT")
    pred_clean = re.sub(re.escape(dimension_label), "", dimension_query.rstrip("?.!"), flags=re.I)
    pred_clean = re.sub(
        r"^\s*(?:explain\s+how|describe\s+how|how\s+(?:does|do|can|could|will|would)|"
        r"what\s+(?:are|is)|in\s+what\s+ways?)\s+",
        "",
        pred_clean,
        flags=re.I,
    ).strip(" ,;:-?")
    pred_terms = {
        t
        for t in _tokenize_terms(pred_clean)
        if t not in _QA_STOPWORDS and t not in _FRAMING_TERMS and t not in dim_terms
    }

    # Primary retrieval for full dimension query (isolates relevant papers within scope)
    prim_hits, all_dim_hits, _ = retrieve_document_aware(
        query=dimension_query,
        document_ids=scoped_doc_ids,
        top_k=max(top_k + 3, 7),
        embedding_model=embedding_model,
        chunks_fallback=chunks_fallback,
        doc_margin=0.10,
    )

    # Secondary focused retrieval strictly for the dimension concept within primary docs only
    dim_scope_docs = (
        sorted({int(r["document_id"]) for r in prim_hits if r.get("document_id") is not None})
        or list(scoped_doc_ids)
    )
    dim_only_hits, _, _ = retrieve_document_aware(
        query=dimension_label,
        document_ids=dim_scope_docs,
        top_k=5,
        embedding_model=embedding_model,
        chunks_fallback=chunks_fallback,
        doc_margin=0.12,
    )

    # Merge unique chunks prioritizing primary full-query order then dimension-focused hits
    merged_hits: List[Dict[str, Any]] = []
    seen_chunk_keys: Set[Tuple[Any, int, Any]] = set()
    for r in prim_hits + dim_only_hits:
        ckey = (r.get("document_id"), int(r.get("page_number", 0)), r.get("chunk_index"))
        if ckey not in seen_chunk_keys:
            seen_chunk_keys.add(ckey)
            merged_hits.append(r)

    non_bib = [r for r in merged_hits if not _is_bibliography_chunk(r["content"])]
    pool = non_bib if non_bib else merged_hits

    sentence_gate = max(similarity_threshold + 0.06, 0.36)
    relevant = [
        r
        for r in pool
        if (r["score"] >= similarity_threshold or r.get("sentence_score", 0.0) >= sentence_gate)
    ]
    if not relevant:
        return {
            "status": "unavailable",
            "grounded": False,
            "summary": f"Information not available in the uploaded document(s) regarding {dimension_label.lower()}.",
            "sources": [],
            "supporting": "",
            "context": "",
            "retrieved_chunks": all_dim_hits[:4],
        }

    candidates = _diversify_candidates(relevant, top_k=max(top_k + 4, 8))
    top_sents, _ = _rerank_evidence_sentences(
        question=dimension_query,
        hits=candidates,
        chunks_fallback=chunks_fallback,
        embedding_model=embedding_model,
        max_sentences=18,
    )
    if not top_sents:
        return {
            "status": "unavailable",
            "grounded": False,
            "summary": f"Information not available in the uploaded document(s) regarding {dimension_label.lower()}.",
            "sources": [],
            "supporting": "",
            "context": "",
            "retrieved_chunks": all_dim_hits[:4],
        }

    # Dual semantic scoring: separately measure relevance to dimension AND predicate/mechanism
    pred_probe = pred_clean if pred_clean else dimension_query
    sent_texts = [rec["text"] for rec in top_sents]
    dual_embs = encode_texts_for_rerank(
        [dimension_label, pred_probe] + sent_texts,
        embedding_model=embedding_model,
    )
    dim_vec, pred_vec, cand_vecs = dual_embs[0], dual_embs[1], dual_embs[2:]
    dim_sems = (cand_vecs @ dim_vec).tolist()
    pred_sems = (cand_vecs @ pred_vec).tolist()

    direct_recs: List[Dict[str, Any]] = []
    inference_recs: List[Dict[str, Any]] = []
    dim_direct_req = len(dim_terms) if len(dim_terms) <= 2 else max(2, len(dim_terms) - 1)
    clause_verb_re = re.compile(
        r"\b(?:is|are|was|were|can|may|could|will|leads?|causes?|enables?|reduces?|"
        r"improves?|threatens?|restricts?|drives?|protects?|supports?|allows?|"
        r"increases?|decreases?|minimizes?|incurs?|results?|become|affect|impact|"
        r"prevent|disrupt|compromise|mitigate|requires?|uses?|operates?)\b",
        re.I,
    )

    for rec, s_dim, s_pred in zip(top_sents, dim_sems, pred_sems):
        txt = rec["text"].strip()
        words = txt.split()
        if len(words) < 6:
            continue
        # Skip caption lines ("Fig 7 ...", "Table 2 ...") and generic textbook/abstract boilerplate
        if re.match(r"^(?:Fig|Figure|Table)\s+\d+\b", txt, re.I):
            continue

        s_terms = _tokenize_terms(txt)
        dim_hits = _stem_match_count(dim_terms, s_terms)
        pred_hits = _stem_match_count(pred_terms, s_terms) if pred_terms else 0
        sem_q = float(rec.get("sem_score", 0.0))
        sem_dim = float(s_dim)
        sem_pred = float(s_pred)

        is_generic = bool(_GENERIC_BACKGROUND_RE.search(txt)) and dim_hits == 0
        if is_generic:
            continue

        # Penalize unresolved short pronoun openings ("This in-turn...", "These include...")
        pronoun_penalty = (
            0.14
            if (len(words) <= 10 and re.match(r"^(?:this|these|it|they)\b", txt, re.I))
            else 0.0
        )

        # Predicate gate ensures dimension evidence actually relates to the question's cause/mechanism
        req_pred_ok = (not pred_clean) or (sem_pred >= 0.16) or (pred_hits >= 1)

        # Tier 1: Direct statement covers requested dimension terms AND links to the predicate
        if (
            dim_hits >= dim_direct_req
            and dim_hits >= 1
            and sem_q >= 0.28
            and (sem_dim >= 0.12 or sem_q >= 0.35)
            and req_pred_ok
        ):
            rec_copy = dict(rec)
            rec_copy["sem_dim"] = sem_dim
            rec_copy["sem_pred"] = sem_pred
            rec_copy["tier_score"] = (
                0.35 * sem_q
                + 0.30 * sem_dim
                + 0.60 * sem_pred
                + 0.12 * min(dim_hits, 3)
                + 0.08 * min(pred_hits, 2)
                - pronoun_penalty
            )
            direct_recs.append(rec_copy)
        # Tier 2: Strict reasonable inference — partial dimension overlap or high sem_dim + predicate link
        elif (
            req_pred_ok
            and sem_q >= 0.34
            and clause_verb_re.search(txt)
            and ((dim_hits >= 1 and sem_pred >= 0.22) or (sem_dim >= 0.30 and sem_pred >= 0.25))
        ):
            rec_copy = dict(rec)
            rec_copy["sem_dim"] = sem_dim
            rec_copy["sem_pred"] = sem_pred
            rec_copy["tier_score"] = (
                0.30 * sem_q + 0.40 * sem_dim + 0.45 * sem_pred + 0.10 * dim_hits - pronoun_penalty
            )
            inference_recs.append(rec_copy)

    direct_recs.sort(key=lambda r: r["tier_score"], reverse=True)
    inference_recs.sort(key=lambda r: r["tier_score"], reverse=True)

    if direct_recs:
        status = "direct"
        chosen = direct_recs[:2]
    elif inference_recs:
        status = "inference"
        chosen = inference_recs[:2]
    else:
        return {
            "status": "unavailable",
            "grounded": False,
            "summary": (
                f"The uploaded document(s) do not contain sufficient evidence linking "
                f"the queried topic to {dimension_label.lower()}."
            ),
            "sources": [],
            "supporting": "",
            "context": "",
            "retrieved_chunks": all_dim_hits[:4],
        }

    ctx_lines = [
        f"Excerpt {i} ({r['filename']}, Page {r['page_number']}): {_strip_citation_markers(r['text'])}"
        for i, r in enumerate(chosen, start=1)
    ]
    ctx_text = "\n\n".join(ctx_lines)

    if status == "direct":
        prompt_q = (
            f"Explain clearly using complete sentences what the excerpts directly state about "
            f"{dimension_label.lower()} in {dimension_query.rstrip('?')}?"
        )
        ans = _generate_flan_answer(
            question=prompt_q,
            context_text=ctx_text,
            qa_model=qa_model,
            allow_escape=False,
            list_mode=False,
            security_guard=True,
        )
        is_fragment = len(ans.split()) < 8 or not clause_verb_re.search(ans)
        if _is_prompt_echo_without_evidence(ans, dimension_query, ctx_text) or is_fragment:
            ans = " ".join(
                _strip_citation_markers(r["text"]).rstrip(".") + "."
                for r in chosen[:2]
            )
    else:
        # Strict grounded reasonable inference: cite exact paper facts first, then cautious inference
        core_fact = _strip_citation_markers(chosen[0]["text"]).rstrip(".")
        ans = (
            f"The paper does not explicitly use the exact phrase \"{dimension_label.lower()}\", but states that "
            f"\"{core_fact}\". By reasonable inference from this evidence, this mechanism can influence "
            f"{dimension_label.lower()}."
        )

    supporting = _strip_citation_markers(chosen[0]["text"])
    if len(supporting) > 300:
        supporting = supporting[:297].rstrip() + "..."

    matched_sources = [
        {
            "filename": r["filename"],
            "page_number": int(r["page_number"]),
            "score": round(max(float(r.get("chunk_score", 0.5)), float(r.get("sem_score", 0.5))), 4),
            "content": r["text"],
            "matched_text": r["text"],
        }
        for r in chosen
    ]
    return {
        "status": status,
        "grounded": True,
        "summary": ans.strip(),
        "sources": matched_sources,
        "supporting": supporting,
        "context": ctx_text,
        "retrieved_chunks": all_dim_hits[:4],
    }


def answer_question_from_context(
    question: str,
    document_ids: List[int],
    chunks_fallback: List[Dict[str, Any]],
    top_k: int = 4,
    similarity_threshold: float = 0.30,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    qa_model: str = "google/flan-t5-base",
) -> Dict[str, Any]:
    """Document-aware hybrid FAISS retrieval, multi-fact synthesis, and grounded citation QA."""
    base_debug: Dict[str, Any] = {
        "question": question,
        "embedding_model": embedding_model,
        "qa_model": qa_model,
        "similarity_threshold": float(similarity_threshold),
        "top_k": int(top_k),
        "primary_documents": [],
        "rejection_reason": "",
        "retrieved_chunks": [],
        "context_preview": "",
    }

    if not document_ids:
        base_debug["rejection_reason"] = "No processed documents in selected scope."
        return {
            "answer": "No processed documents are available in the selected scope.",
            "is_grounded": False,
            "sources": [],
            "debug": base_debug,
        }

    # Step 1: Document-aware initial retrieval across scope to isolate primary relevant paper(s)
    primary_hits, all_hits, doc_rankings = retrieve_document_aware(
        query=question,
        document_ids=document_ids,
        top_k=max(top_k, 5),
        embedding_model=embedding_model,
        chunks_fallback=chunks_fallback,
    )
    primary_doc_ids = [d["document_id"] for d in doc_rankings if d.get("kept")] or list(document_ids)
    base_debug["primary_documents"] = [
        d["filename"] for d in doc_rankings if d.get("kept")
    ]

    non_bib_all = [r for r in primary_hits if not _is_bibliography_chunk(r["content"])]
    pool_all = non_bib_all if non_bib_all else primary_hits
    sentence_gate = max(similarity_threshold + 0.12, 0.44)
    relevant_initial = [
        r
        for r in pool_all
        if (r["score"] >= similarity_threshold or r.get("sentence_score", 0.0) >= sentence_gate)
    ]

    debug_pool = [r for r in all_hits if not _is_bibliography_chunk(r["content"])] or all_hits
    base_debug["retrieved_chunks"] = [
        {
            "rank": idx + 1,
            "document_id": int(r.get("document_id", 0)),
            "filename": r["filename"],
            "chunk_index": int(r.get("chunk_index", 0)),
            "page_number": int(r["page_number"]),
            "score": round(float(r["score"]), 4),
            "faiss_score": round(float(r.get("faiss_score", r["score"])), 4),
            "sentence_score": round(float(r.get("sentence_score", r["score"])), 4),
            "lexical_hits": int(r.get("lexical_hits", 0)),
            "kept": r in relevant_initial[: max(top_k, 5)],
            "content": r["content"],
        }
        for idx, r in enumerate(debug_pool[: max(top_k * 2, 8)])
    ]

    if not relevant_initial:
        reason = (
            f"No passages met the minimum similarity threshold of {similarity_threshold:.2f}."
        )
        base_debug["rejection_reason"] = reason
        return {
            "answer": _insufficient_response(
                f"no passages met the similarity threshold of {similarity_threshold:.2f}"
            ),
            "is_grounded": False,
            "sources": _format_sources(pool_all[:2]),
            "debug": base_debug,
        }

    aspects = _decompose_question_aspects(question)
    mode = aspects[0][0]

    # Route N-dimensional queries ("affect A, B, and C") through separate per-dimension RAG
    if mode == "dimension":
        section_blocks: List[str] = []
        all_dim_sources: List[Dict[str, Any]] = []
        ctx_previews: List[str] = []
        grounded_dims = 0

        for idx, (_, dim_label, subq) in enumerate(aspects, start=1):
            dim_res = _evaluate_dimension_evidence(
                dimension_label=dim_label,
                dimension_query=subq,
                scoped_doc_ids=list(document_ids),
                chunks_fallback=chunks_fallback,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                embedding_model=embedding_model,
                qa_model=qa_model,
            )
            if dim_res["context"]:
                ctx_previews.append(f"--- {dim_label} ---\n{dim_res['context']}")

            status = dim_res["status"]
            if status in ("direct", "inference"):
                grounded_dims += 1
                all_dim_sources.extend(dim_res["sources"])
                by_doc_pages: Dict[str, List[int]] = {}
                for s in dim_res["sources"]:
                    by_doc_pages.setdefault(s["filename"], [])
                    pno = int(s["page_number"])
                    if pno not in by_doc_pages[s["filename"]]:
                        by_doc_pages[s["filename"]].append(pno)
                cite_str = "; ".join(
                    f"{fn} ({', '.join(f'Page {p}' for p in sorted(ps))})"
                    for fn, ps in by_doc_pages.items()
                )
                epistemic_label = (
                    "Direct statement from research paper(s)"
                    if status == "direct"
                    else "Reasonable inference from paper evidence"
                )
                section_blocks.append(
                    f"Section {idx}. {dim_label}\n"
                    f"   - Evidence type: {epistemic_label}\n"
                    f"   - {dim_res['summary']}\n"
                    f"   - Source: {cite_str}\n"
                    f"   - Supporting passage: \"{dim_res['supporting']}\""
                )
            else:
                section_blocks.append(
                    f"Section {idx}. {dim_label}\n"
                    f"   - Evidence type: Information not available in uploaded documents\n"
                    f"   - {dim_res['summary']}"
                )

        base_debug["context_preview"] = "\n\n".join(ctx_previews)[:2500]
        if grounded_dims == 0:
            base_debug["rejection_reason"] = "None of the requested question dimensions had sufficient evidence."
            return {
                "answer": _insufficient_response("none of the requested dimensions were supported in the uploaded documents"),
                "is_grounded": False,
                "sources": _format_sources(pool_all[:2]),
                "debug": base_debug,
            }

        return {
            "answer": "\n\n".join(section_blocks),
            "is_grounded": True,
            "sources": _format_sources(all_dim_sources),
            "debug": base_debug,
        }

    # Global entity check applies upfront for single/list queries; multi-fact/security aspects validate individually

    # Route multi-part IIoT/IoT security threats & vulnerabilities questions into 3 structured sections
    if mode == "security_analysis":
        topic = re.sub(
            r"^(what\s+are\s+(?:the\s+)?(?:major|main|key)?\s*)",
            "",
            question.strip().rstrip("?"),
            flags=re.I,
        )
        section_specs = [
            ("threats", "Security Threats"),
            ("vulnerabilities", "Security Vulnerabilities"),
            ("impact", "Impact on Industrial Operations"),
        ]
        section_blocks: List[str] = []
        all_sec_sources: List[Dict[str, Any]] = []
        ctx_previews: List[str] = []
        grounded_sections = 0

        for idx, (role_key, sec_title) in enumerate(section_specs, start=1):
            sec_res = _retrieve_and_synthesize_security_section(
                role=role_key,
                topic_query=topic,
                scoped_doc_ids=primary_doc_ids,
                chunks_fallback=chunks_fallback,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                embedding_model=embedding_model,
                qa_model=qa_model,
            )
            if sec_res["context"]:
                ctx_previews.append(f"--- {sec_title} ---\n{sec_res['context']}")
            if sec_res["grounded"]:
                grounded_sections += 1
                all_sec_sources.extend(sec_res["sources"])
                # Format per-section sources grouped cleanly by document & page
                by_doc_pages: Dict[str, List[int]] = {}
                for s in sec_res["sources"]:
                    by_doc_pages.setdefault(s["filename"], [])
                    pno = int(s["page_number"])
                    if pno not in by_doc_pages[s["filename"]]:
                        by_doc_pages[s["filename"]].append(pno)
                cite_str = "; ".join(
                    f"{fn} ({', '.join(f'Page {p}' for p in sorted(ps))})"
                    for fn, ps in by_doc_pages.items()
                )
                section_blocks.append(
                    f"{idx}. {sec_title}\n"
                    f"   - {sec_res['summary']}\n"
                    f"   - Source: {cite_str}\n"
                    f"   - Supporting passage: \"{sec_res['supporting']}\""
                )
            else:
                section_blocks.append(
                    f"{idx}. {sec_title}\n"
                    "   - Insufficient evidence in the uploaded research paper(s) for this section."
                )

        base_debug["context_preview"] = "\n\n".join(ctx_previews)[:2500]
        if grounded_sections == 0:
            base_debug["rejection_reason"] = "No grounded evidence for threats, vulnerabilities, or operational impacts."
            return {
                "answer": _insufficient_response(),
                "is_grounded": False,
                "sources": _format_sources(pool_all[:2]),
                "debug": base_debug,
            }

        return {
            "answer": "\n\n".join(section_blocks),
            "is_grounded": True,
            "sources": _format_sources(all_sec_sources),
            "debug": base_debug,
        }

    # Handle focused operational-impact questions using the same role-verified impact extractor
    if mode == "single" and re.search(
        r"\b(impact|consequence|effect)s?\b.*\b(security|threats?|attacks?|industrial operations)\b",
        question,
        re.I,
    ):
        impact_res = _retrieve_and_synthesize_security_section(
            role="impact",
            topic_query=question,
            scoped_doc_ids=primary_doc_ids,
            chunks_fallback=chunks_fallback,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            embedding_model=embedding_model,
            qa_model=qa_model,
        )
        base_debug["context_preview"] = impact_res["context"][:2500]
        if not impact_res["grounded"]:
            base_debug["rejection_reason"] = "No verified operational impact evidence found."
            return {
                "answer": _insufficient_response("no passages describe the operational impact"),
                "is_grounded": False,
                "sources": _format_sources(pool_all[:2]),
                "debug": base_debug,
            }
        formatted_sources = _format_sources(impact_res["sources"])
        top_src = formatted_sources[0]
        cite_pages = sorted(
            {int(s["page_number"]) for s in formatted_sources if s["filename"] == top_src["filename"]}
        )[:4]
        page_str = ", ".join(f"Page {p}" for p in cite_pages)
        return {
            "answer": f"{impact_res['summary'].rstrip('.')} ({top_src['filename']}, {page_str}).",
            "is_grounded": True,
            "sources": formatted_sources,
            "debug": base_debug,
        }

    init_relevant = _diversify_candidates(relevant_initial, top_k=max(top_k + 2, 6))
    if mode in ("single", "list"):
        top_sentences_init, full_expanded_init = _rerank_evidence_sentences(
            question=question,
            hits=init_relevant,
            chunks_fallback=chunks_fallback,
            embedding_model=embedding_model,
            max_sentences=8,
        )
        peak_sent_init = max(
            [float(r.get("sem_score", r["chunk_score"])) for r in top_sentences_init],
            default=float(init_relevant[0].get("sentence_score", init_relevant[0]["score"])),
        )
        raw_missing_init = _find_ungrounded_entities(question, full_expanded_init)
        missing_init = _filter_strict_missing_entities(
            raw_missing_init, full_expanded_init, peak_sent_init
        )
        if missing_init:
            base_debug["rejection_reason"] = f"Missing grounded entities: {', '.join(missing_init)}"
            return {
                "answer": _insufficient_response(
                    f"the retrieved passages do not mention {', '.join(missing_init)}"
                ),
                "is_grounded": False,
                "sources": _format_sources(init_relevant[:2]),
                "debug": base_debug,
            }

    if mode in ("aspect", "clause"):
        # For conjunctive metrics in multi-doc scope, keep aspects consistent within the best primary doc
        eval_doc_ids = list(primary_doc_ids)
        if mode == "aspect" and len(primary_doc_ids) > 1:
            best_did = primary_doc_ids[0]
            best_metric_score = -1.0
            for cand_did in primary_doc_ids:
                cand_hits = semantic_search(
                    query=question,
                    document_ids=[cand_did],
                    top_k=max(top_k, 4),
                    embedding_model=embedding_model,
                    chunks_fallback=chunks_fallback,
                )
                cand_non_bib = [r for r in cand_hits if not _is_bibliography_chunk(r["content"])]
                if not cand_non_bib:
                    continue
                cand_text = " ".join(r["content"] for r in cand_non_bib[:3]).lower()
                covered_aspects = sum(
                    1
                    for _, lbl, _ in aspects
                    if any(t in cand_text for t in _tokenize_terms(lbl))
                )
                # Favor papers with concrete empirical percentages alongside all requested aspect names
                empirical_hits = sum(
                    1
                    for r in cand_non_bib[:3]
                    if re.search(r"\d+(?:\.\d+)?%", r["content"])
                    and not re.search(
                        r"TP\s*\+\s*TN|Evaluation Metri",
                        unicodedata.normalize("NFKC", r["content"]),
                        re.I,
                    )
                )
                m_score = covered_aspects * 2.0 + float(cand_non_bib[0]["score"]) + 0.35 * empirical_hits
                if m_score > best_metric_score:
                    best_metric_score = m_score
                    best_did = cand_did
            eval_doc_ids = [best_did]

        formatted_points: List[str] = []
        all_sources: List[Dict[str, Any]] = []
        ctx_previews: List[str] = []
        grounded_count = 0

        sibling_terms = " ".join(
            t for t in _tokenize_terms(question) if t not in _QA_STOPWORDS
        )
        for idx, (_, label, sq) in enumerate(aspects, start=1):
            hint = sibling_terms if mode == "aspect" and len(sq.split()) <= 7 else ""
            aspect_res = _verify_aspect_evidence(
                aspect_q=sq,
                scoped_doc_ids=eval_doc_ids,
                chunks_fallback=chunks_fallback,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                embedding_model=embedding_model,
                qa_model=qa_model,
                list_mode=False,
                retrieval_hint=hint,
            )
            if aspect_res["context"]:
                ctx_previews.append(f"--- {label} ({sq}) ---\n{aspect_res['context']}")

            if aspect_res["grounded"]:
                grounded_count += 1
                ans_clean = aspect_res["answer"].rstrip(".") + "."
                cite_pages = sorted({int(s["page_number"]) for s in aspect_res["sources"][:2]})
                cite_doc = aspect_res["sources"][0]["filename"] if aspect_res["sources"] else "Document"
                page_str = ", ".join(f"Page {p}" for p in cite_pages)
                formatted_points.append(f"{idx}. {label}: {ans_clean} ({cite_doc}, {page_str})")
                all_sources.extend(aspect_res["sources"])
                all_sources.extend(
                    _collect_boundary_hits(
                        aspect_res["relevant"], aspect_res["top_sentences"], chunks_fallback
                    )
                )
            else:
                formatted_points.append(
                    f"{idx}. {label}: {aspect_res['answer']}"
                )

        if grounded_count == 0:
            base_debug["rejection_reason"] = "None of the requested aspects had sufficient evidence."
            base_debug["context_preview"] = "\n\n".join(ctx_previews)[:2500]
            return {
                "answer": _insufficient_response(),
                "is_grounded": False,
                "sources": _format_sources(init_relevant[:2]),
                "debug": base_debug,
            }

        final_answer = "\n".join(formatted_points)
        base_debug["context_preview"] = "\n\n".join(ctx_previews)[:2500]
        return {
            "answer": final_answer,
            "is_grounded": True,
            "sources": _format_sources(all_sources or init_relevant),
            "debug": base_debug,
        }

    # Single or Enumeration/List mode within primary_doc_ids
    list_mode = mode == "list"
    single_res = _verify_aspect_evidence(
        aspect_q=question,
        scoped_doc_ids=primary_doc_ids,
        chunks_fallback=chunks_fallback,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        embedding_model=embedding_model,
        qa_model=qa_model,
        list_mode=list_mode,
    )
    base_debug["context_preview"] = single_res["context"][:2500]
    if not single_res["grounded"]:
        base_debug["rejection_reason"] = "Model judged retrieved passages insufficient to answer."
        return {
            "answer": _insufficient_response(),
            "is_grounded": False,
            "sources": _format_sources(single_res["sources"] or init_relevant[:2]),
            "debug": base_debug,
        }

    combined_sources = list(single_res["sources"]) + _collect_boundary_hits(
        single_res["relevant"], single_res["top_sentences"], chunks_fallback
    )
    formatted_sources = _format_sources(combined_sources)

    ans_out = single_res["answer"]
    if formatted_sources and "\n" not in ans_out:
        top_src = formatted_sources[0]
        cite_doc = top_src["filename"]
        cite_pages = sorted(
            {
                int(s["page_number"])
                for s in formatted_sources
                if s["filename"] == cite_doc
            }
        )[:4]
        page_str = ", ".join(f"Page {p}" for p in cite_pages)
        ans_out = f"{ans_out.rstrip('.')} ({cite_doc}, {page_str})."

    return {
        "answer": ans_out,
        "is_grounded": True,
        "sources": formatted_sources,
        "debug": base_debug,
    }
