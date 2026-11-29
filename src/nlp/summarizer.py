"""Section-aware, non-repetitive Hugging Face summarization for research papers."""

import re
from functools import lru_cache
from typing import Dict, List, Set, Tuple

from src.nlp.model_errors import format_model_load_error

_SKIP_SECTION_RE = re.compile(
    r"^(references|bibliography|acknowledg(e)?ments?|appendix(\s+[a-z0-9]+)?|"
    r"supplementary|attention visualizations?)\b",
    re.I,
)
_MAIN_SECTION_RE = re.compile(
    r"^(abstract|(\d{1,2}(\.\d+)*)\s+[A-Z][A-Za-z0-9 ,:-]{2,60}|"
    r"introduction|background|related work|methodology|method|architecture|"
    r"experiments?|training|results?|evaluation|discussion|conclusions?)$",
    re.I,
)
_NOISY_LINE_RE = re.compile(
    r"(@|https?://|www\.|equal contribution|work performed while|"
    r"granted permission|reproduce the tables and figures|^\[\d+\]\s+[A-Z]|"
    r"input-input|layer\s*\d+)",
    re.I,
)


@lru_cache(maxsize=2)
def _load_summarizer_model(model_name: str) -> Tuple[object, object]:
    """Load and cache Seq2Seq tokenizer and model for summarization."""
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `transformers` or `torch` is not installed/loadable. "
            "Verify your environment before generating AI summaries."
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
        raise format_model_load_error(model_name, "summarization", exc) from exc


def _is_low_signal_paragraph(paragraph: str) -> bool:
    """Detect citation lists, author blocks, or mostly numeric table dumps."""
    words = paragraph.split()
    if len(words) < 6:
        return True
    if _NOISY_LINE_RE.search(paragraph):
        return True
    digits = sum(1 for ch in paragraph if ch.isdigit())
    if digits / max(1, len(paragraph)) > 0.22:
        return True
    citation_brackets = len(re.findall(r"\[\d+(?:,\s*\d+)*\]", paragraph))
    if citation_brackets >= 4 and len(words) < 45:
        return True
    return False


def _extract_section_blocks(chunks: List[Dict], target_words: int = 360) -> List[Tuple[str, str]]:
    """Reconstruct clean body text into labeled section blocks, skipping References/Appendices."""
    seen_chunks: Set[str] = set()
    paragraphs: List[str] = []

    inline_heading_split = re.compile(
        r"\s+(?=(?:Abstract|References|Bibliography|Acknowledgments?|Acknowledgements?|"
        r"Appendix\s+[A-Z0-9]+|Attention Visualizations?)\b)",
        re.I,
    )

    for chunk in chunks:
        content = chunk.get("content", "").strip()
        if not content or content in seen_chunks:
            continue
        seen_chunks.add(content)
        for para in re.split(r"\n{2,}", content):
            cleaned = re.sub(r"\s+", " ", para).strip()
            if not cleaned:
                continue
            for sub in inline_heading_split.split(cleaned):
                # Separate heading keyword from trailing body text when chunker joined newlines
                m = re.match(
                    r"^(Abstract|References|Bibliography|Acknowledgments?|Acknowledgements?|"
                    r"Appendix\s+[A-Z0-9]+|Attention Visualizations?)\s+(.+)$",
                    sub.strip(),
                    re.I,
                )
                if m:
                    paragraphs.append(m.group(1).strip())
                    paragraphs.append(m.group(2).strip())
                else:
                    paragraphs.append(sub.strip())

    sections: List[Tuple[str, List[str]]] = []
    current_title = "Overview"
    current_paras: List[str] = []
    skip_mode = False

    for para in paragraphs:
        if len(para.split()) <= 10 and _SKIP_SECTION_RE.match(para):
            if current_paras and not skip_mode:
                sections.append((current_title, current_paras))
            current_paras = []
            skip_mode = True
            # Once References/Bibliography begins, ignore trailing citation/appendix pages
            if re.match(r"^(references|bibliography)\b", para, re.I):
                break
            continue

        # Also stop if a paragraph starts directly with numbered bibliography entries
        if len(re.findall(r"\[\d+\]\s+[A-Z]", para)) >= 2:
            if current_paras and not skip_mode:
                sections.append((current_title, current_paras))
            current_paras = []
            break

        if len(para.split()) <= 10 and _MAIN_SECTION_RE.match(para):
            if current_paras and not skip_mode:
                sections.append((current_title, current_paras))
            current_title = para
            current_paras = []
            skip_mode = False
            continue

        if skip_mode or _is_low_signal_paragraph(para):
            continue
        current_paras.append(para)

    if current_paras and not skip_mode:
        sections.append((current_title, current_paras))

    # Fallback: if section heuristics filtered too aggressively, keep clean chunks
    if not sections:
        fallback_text = [
            re.sub(r"\s+", " ", c["content"]).strip()
            for c in chunks
            if len(c.get("content", "").split()) >= 15
        ]
        if not fallback_text:
            return []
        sections = [("Document Body", fallback_text)]

    # Pack each section into ~target_words blocks
    blocks: List[Tuple[str, str]] = []
    for title, paras in sections:
        buf_words: List[str] = []
        for para in paras:
            words = para.split()
            if buf_words and len(buf_words) + len(words) > target_words:
                blocks.append((title, " ".join(buf_words)))
                buf_words = []
            buf_words.extend(words)
        if buf_words:
            blocks.append((title, " ".join(buf_words)))

    # If paper is very long, sample up to 6 blocks evenly from Abstract through Conclusion
    if len(blocks) > 6:
        indices = sorted({round(i * (len(blocks) - 1) / 5) for i in range(6)})
        blocks = [blocks[i] for i in indices]

    return blocks


def _clean_summary_text(text: str) -> str:
    """Fix spacing artifacts, strip trailing broken citations, and end on a complete sentence."""
    if not text:
        return ""
    from src.ingestion.text_extractor import repair_pdf_spacing

    cleaned = repair_pdf_spacing(text)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s+", "(", cleaned)
    cleaned = re.sub(r"\s+\)", ")", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    # Remove dangling incomplete bracket citations like "[16." or "[16"
    cleaned = re.sub(r"\s*\[\d*\.?$", ".", cleaned)

    if cleaned and cleaned[-1] not in ".!?":
        # Protect numeric decimals (e.g. "8.3-8.4") so truncation never clips mid-number
        masked = re.sub(r"(\d)\.(\d)", r"\1_\2", cleaned)
        last_end = max(masked.rfind("."), masked.rfind("!"), masked.rfind("?"))
        if last_end > len(cleaned) // 3:
            cleaned = cleaned[: last_end + 1].strip()
    return cleaned


def _deduplicate_sentences(paragraphs: List[str], jaccard_threshold: float = 0.60) -> List[str]:
    """Remove duplicate or near-duplicate sentences across summary sections."""
    seen_word_sets: List[Set[str]] = []
    deduped_paragraphs: List[str] = []

    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        kept_sentences: List[str] = []
        for sent in sentences:
            tokens = {t for t in re.findall(r"[a-z0-9]{3,}", sent.lower())}
            if len(tokens) < 3:
                continue
            is_dup = False
            for prev in seen_word_sets:
                union = len(tokens | prev)
                if union > 0 and (len(tokens & prev) / union) >= jaccard_threshold:
                    is_dup = True
                    break
            if not is_dup:
                seen_word_sets.append(tokens)
                kept_sentences.append(sent)
        if kept_sentences:
            deduped_paragraphs.append(" ".join(kept_sentences))

    return deduped_paragraphs


def _summarize_text_block(
    text: str,
    tokenizer,
    model,
    max_new_tokens: int,
    min_length: int,
) -> str:
    """Run deterministic Seq2Seq inference with repetition control."""
    import torch

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=None,
            max_new_tokens=max_new_tokens,
            min_length=min_length,
            num_beams=2,
            no_repeat_ngram_size=3,
            repetition_penalty=1.25,
            early_stopping=True,
        )
    raw = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
    return _clean_summary_text(raw)


def generate_paper_summaries(
    chunks: List[Dict],
    model_name: str = "sshleifer/distilbart-cnn-6-6",
) -> Dict[str, str]:
    """Generate section-aware detailed and concise short summaries from extracted chunks."""
    if not chunks:
        raise ValueError("No extracted chunks available to summarize.")

    blocks = _extract_section_blocks(chunks, target_words=360)
    if not blocks:
        raise ValueError(
            "Insufficient meaningful body text to summarize (the PDF may only contain "
            "tables, references, or scanned images)."
        )

    tokenizer, model = _load_summarizer_model(model_name)

    section_outputs: List[str] = []
    for _, block_text in blocks:
        word_len = len(block_text.split())
        if word_len < 30:
            section_outputs.append(_clean_summary_text(block_text))
            continue
        max_new = min(145, max(85, int(word_len * 0.45)))
        min_len = min(35, max(20, max_new // 4))
        summary = _summarize_text_block(
            block_text, tokenizer, model, max_new_tokens=max_new, min_length=min_len
        )
        if summary:
            section_outputs.append(summary)

    deduped = _deduplicate_sentences(section_outputs, jaccard_threshold=0.58)
    if not deduped:
        deduped = section_outputs

    detailed_summary = "\n\n".join(deduped)
    combined_words = len(detailed_summary.split())
    if combined_words > 35:
        short_summary = _summarize_text_block(
            detailed_summary,
            tokenizer,
            model,
            max_new_tokens=min(115, max(70, int(combined_words * 0.60))),
            min_length=35,
        )
        short_deduped = _deduplicate_sentences([short_summary], jaccard_threshold=0.65)
        if short_deduped:
            short_summary = short_deduped[0]
    else:
        short_summary = detailed_summary

    return {
        "short_summary": short_summary,
        "detailed_summary": detailed_summary,
        "model_name": model_name,
    }
