"""Page-by-page PDF text extraction, noise cleanup, scanned-page detection, and optional OCR."""

import re
import shutil
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List


@dataclass
class ExtractedPage:
    """Represents cleaned text extracted from a single PDF page."""

    page_number: int
    text: str
    word_count: int
    is_scanned: bool = False
    used_ocr: bool = False


_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00a0": " ",
}

_BOILERPLATE_LINE_PATTERNS = [
    re.compile(r"^provided proper attribution is provided,\s*google hereby grants permission", re.I),
    re.compile(r"^reproduce the tables and figures in this paper solely", re.I),
    re.compile(r"^scholarly works\.?$", re.I),
    re.compile(r"^arxiv:\d{4}\.\d{4,5}(v\d+)?", re.I),
    re.compile(r"^(preprint|published as a conference paper|under review)\b", re.I),
    re.compile(r"^\d{1,4}$"),  # standalone page number
    re.compile(r"^page\s+\d+(\s+of\s+\d+)?$", re.I),
]


@lru_cache(maxsize=1)
def is_ocr_available() -> bool:
    """Return True only if optional OCR dependencies (pytesseract + tesseract binary) exist."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401

        return True
    except ImportError:
        return False


def _ocr_page_with_fitz(pdf_path: Path, page_index_0based: int) -> str:
    """Attempt optional OCR on a single image-only page; returns '' if unavailable or failed."""
    if not is_ocr_available():
        return ""
    try:
        from io import BytesIO
        import fitz  # PyMuPDF
        from PIL import Image
        import pytesseract

        with fitz.open(str(pdf_path)) as doc:
            page = doc[page_index_0based]
            pix = page.get_pixmap(dpi=200)
            img = Image.open(BytesIO(pix.tobytes("png")))
            return pytesseract.image_to_string(img) or ""
    except Exception:
        return ""


_COMMON_TECHNICAL_TOKENS = {
    "iot", "iiot", "ai", "ml", "dl", "nlp", "rag", "cnn", "lstm", "svm", "rf",
    "rbac", "mqtt", "lorawan", "tinyml", "faiss", "bert", "flan", "distilbart",
    "minilm", "url", "api", "cpu", "ram", "sram", "gpu", "qos", "rul", "ics",
    "plc", "scada", "uav", "fig", "eq", "vs", "et", "al", "eg", "ie", "re",
    "shm", "bim", "gis", "auc", "roc", "fpr", "fnr", "int8", "aes", "sha", "tls",
}


@lru_cache(maxsize=1)
def _get_english_lexicon() -> frozenset:
    """Load lowercase alphabetic vocabulary from cached tokenizer for broken-word repair."""
    words = set(_COMMON_TECHNICAL_TOKENS)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=True,
        )
        for token in tok.vocab:
            if token.isalpha() and token.islower() and (len(token) > 1 or token in ("a", "i")):
                words.add(token)
    except Exception:
        words.update(
            {
                "a", "i", "in", "on", "at", "to", "of", "by", "or", "an", "as", "is",
                "be", "it", "we", "he", "the", "and", "for", "with", "that", "this",
                "from", "consumption", "authentication", "standalone", "ensure", "health",
                "network", "system", "data", "security", "research", "paper", "model",
            }
        )
    return frozenset(words)


def repair_pdf_spacing(text: str) -> str:
    """Repair PDF broken words (e.g., 'c onsumption', 't he', 'authenti cation') and hyphen splits."""
    if not text:
        return ""

    # Normalize broken intra-word hyphen spacing ("data -integrity" -> "data-integrity", "real- time" -> "real-time")
    fixed = re.sub(r"([A-Za-z0-9])\s+-([A-Za-z0-9])", r"\1-\2", text)
    fixed = re.sub(r"([A-Za-z0-9])-\s+([A-Za-z]{2,})", r"\1-\2", fixed)

    lexicon = _get_english_lexicon()
    tokens = fixed.split(" ")
    if len(tokens) < 2:
        return fixed

    t_split_tails = {"he", "hat", "his", "hen", "here", "hey"}
    merged: List[str] = []
    idx = 0
    while idx < len(tokens):
        cur = tokens[idx]
        if idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            # Keep trailing punctuation on nxt intact when checking lexical core
            nxt_match = re.match(r"^([A-Za-z]+)([^A-Za-z]*)$", nxt)
            if cur.isalpha() and nxt_match and nxt_match.group(1).islower():
                w1 = cur.lower()
                w2 = nxt_match.group(1)
                tail_punct = nxt_match.group(2)
                combined = w1 + w2
                should_merge = False
                if combined in lexicon:
                    if w1 == "t" and w2 in t_split_tails:
                        should_merge = True
                    elif len(w1) == 1 and w1 not in ("a", "i") and w2 not in lexicon and cur.islower():
                        should_merge = True
                    elif len(w1) >= 2 and w1 not in lexicon:
                        should_merge = True
                    elif len(w2) == 1 and cur.islower() and w1 not in lexicon:
                        should_merge = True
                    elif len(w2) >= 2 and cur.islower() and w2 not in lexicon and len(w1) >= 3:
                        should_merge = True

                if should_merge:
                    repaired = (cur[0] + combined[1:]) if cur[0].isupper() else combined
                    merged.append(repaired + tail_punct)
                    idx += 2
                    continue
        merged.append(cur)
        idx += 1

    return " ".join(merged)


def clean_extracted_text(raw_text: str) -> str:
    """Normalize ligatures, join broken words/wrapped lines, and remove layout artifacts."""
    if not raw_text:
        return ""

    text = raw_text.replace("\u00ad", "")
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)

    # Remove Unicode replacement characters and non-printable control chars
    text = text.replace("\ufffd", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # Separate digits accidentally glued to lowercase words (e.g. "6identical" -> "6 identical")
    text = re.sub(r"(?<![A-Za-z])(\d+)(?=(?:st|nd|rd|th)\b)", r"\1", text)
    text = re.sub(r"(?<![A-Za-z])(\d+)(?=[a-z]{4,}\b)", r"\1 ", text)

    # Rejoin hyphenated words split across PDF line breaks & normalize intra-word hyphen spacing
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"\r\n?", "\n", text)

    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        stripped = repair_pdf_spacing(re.sub(r"[ \t]+", " ", line).strip())
        if not stripped:
            cleaned_lines.append("")
            continue
        if any(pat.match(stripped) for pat in _BOILERPLATE_LINE_PATTERNS):
            continue
        cleaned_lines.append(stripped)

    # Reflow soft line wraps inside paragraphs while preserving section headings & blank breaks
    paragraphs: List[str] = []
    buffer: List[str] = []

    def _flush_buffer() -> None:
        if buffer:
            paragraphs.append(" ".join(buffer))
            buffer.clear()

    heading_pat = re.compile(
        r"^(abstract|introduction|related work|background|methodology|method|methods|"
        r"architecture|experiments?|results?|evaluation|discussion|conclusions?|"
        r"references|bibliography|acknowledg(e)?ments?|appendix|\d+(\.\d+)*\s+[A-Z]).{0,70}$",
        re.I,
    )

    for ln in cleaned_lines:
        if not ln:
            _flush_buffer()
        elif heading_pat.match(ln) and len(ln.split()) <= 10:
            _flush_buffer()
            paragraphs.append(ln)
        else:
            buffer.append(ln)
    _flush_buffer()

    result = "\n\n".join(p for p in paragraphs if p)
    return re.sub(r"\n{3,}", "\n\n", result).strip()


def _remove_repeated_headers_footers(pages: List[ExtractedPage]) -> List[ExtractedPage]:
    """Strip short lines that repeat identically across >=40% of pages while keeping page numbers."""
    if len(pages) < 3:
        return pages

    line_page_counts: Counter[str] = Counter()
    for page in pages:
        unique_short_lines = {
            ln.strip()
            for ln in page.text.splitlines()
            if 3 <= len(ln.strip()) <= 90
        }
        for ln in unique_short_lines:
            line_page_counts[ln] += 1

    threshold = max(3, int(len(pages) * 0.4))
    repeated = {ln for ln, cnt in line_page_counts.items() if cnt >= threshold}
    if not repeated:
        return pages

    cleaned_pages: List[ExtractedPage] = []
    for page in pages:
        kept = [ln for ln in page.text.splitlines() if ln.strip() not in repeated]
        new_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        words = len(new_text.split()) if new_text else 0
        cleaned_pages.append(
            ExtractedPage(
                page_number=page.page_number,
                text=new_text,
                word_count=words,
                is_scanned=page.is_scanned or (words < 10),
                used_ocr=page.used_ocr,
            )
        )
    return cleaned_pages


def assess_extraction_quality(pages: List[ExtractedPage]) -> List[str]:
    """Return user-facing warnings if a PDF has scanned/image-only pages or low text."""
    if not pages:
        return ["No pages could be read from this PDF."]

    warnings: List[str] = []
    total_pages = len(pages)
    scanned_pages = [p.page_number for p in pages if p.is_scanned or p.word_count < 10]
    total_words = sum(p.word_count for p in pages)
    avg_words = total_words / total_pages

    if scanned_pages and (len(scanned_pages) / total_pages) >= 0.4:
        page_preview = ", ".join(str(p) for p in scanned_pages[:6])
        ocr_note = (
            "Optional OCR (Tesseract) was applied where supported."
            if is_ocr_available()
            else "Optional OCR (`tesseract` + `pytesseract`) is not installed in this environment."
        )
        warnings.append(
            f"{len(scanned_pages)} of {total_pages} pages (e.g., page(s) {page_preview}) contain little or no selectable text. "
            f"This PDF may contain scanned images or figures without an embedded text layer. {ocr_note}"
        )

    if total_words < 120 or avg_words < 45:
        warnings.append(
            f"Low extractable text density detected ({total_words} words across {total_pages} pages). "
            "Summaries and question answering may be incomplete."
        )

    combined = " ".join(p.text for p in pages if p.text)
    if combined:
        non_ascii_ratio = sum(1 for ch in combined if ord(ch) > 127) / len(combined)
        if non_ascii_ratio > 0.20:
            warnings.append(
                "Extracted text contains a high proportion of non-ASCII or symbol characters, "
                "which can reduce summarization and search quality."
            )

    return warnings


def inspect_pdf_page_count(file_bytes: bytes) -> int:
    """Return page count of in-memory PDF bytes, or 0 if unreadable."""
    try:
        import fitz  # PyMuPDF

        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            return len(doc)
    except (ImportError, OSError):
        try:
            from io import BytesIO
            from pypdf import PdfReader

            return len(PdfReader(BytesIO(file_bytes)).pages)
        except Exception:
            return 0
    except Exception:
        return 0


def extract_pages_with_pymupdf(pdf_path: Path) -> List[ExtractedPage]:
    """Extract cleaned text from every PDF page (PyMuPDF + optional OCR, or pypdf fallback)."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: List[ExtractedPage] = []
    used_pymupdf = False

    try:
        import fitz  # PyMuPDF

        with fitz.open(str(pdf_path)) as doc:
            if getattr(doc, "is_encrypted", False) or getattr(doc, "needs_pass", False):
                raise ValueError(
                    "This PDF is password-protected or encrypted. Remove password protection before uploading."
                )
            for idx, page in enumerate(doc, start=1):
                cleaned = clean_extracted_text(page.get_text("text"))
                words = len(cleaned.split()) if cleaned else 0
                scanned = words < 10
                used_ocr = False
                if scanned and is_ocr_available():
                    ocr_raw = _ocr_page_with_fitz(pdf_path, idx - 1)
                    ocr_clean = clean_extracted_text(ocr_raw)
                    if len(ocr_clean.split()) > words:
                        cleaned = ocr_clean
                        words = len(cleaned.split())
                        used_ocr = True
                        scanned = words < 10
                pages.append(
                    ExtractedPage(
                        page_number=idx,
                        text=cleaned,
                        word_count=words,
                        is_scanned=scanned,
                        used_ocr=used_ocr,
                    )
                )
        used_pymupdf = True
    except (ImportError, OSError):
        used_pymupdf = False

    if not used_pymupdf:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PyMuPDF (fitz) could not be loaded and `pypdf` is not installed. "
                "Install PyMuPDF (`pip install pymupdf`) or pypdf (`pip install pypdf`)."
            ) from exc

        reader = PdfReader(str(pdf_path))
        if getattr(reader, "is_encrypted", False):
            raise ValueError(
                "This PDF is password-protected or encrypted. Remove password protection before uploading."
            )
        for idx, page in enumerate(reader.pages, start=1):
            cleaned = clean_extracted_text(page.extract_text() or "")
            words = len(cleaned.split()) if cleaned else 0
            pages.append(
                ExtractedPage(
                    page_number=idx,
                    text=cleaned,
                    word_count=words,
                    is_scanned=words < 10,
                    used_ocr=False,
                )
            )

    pages = _remove_repeated_headers_footers(pages)

    if not any(p.text for p in pages):
        raise ValueError(
            "No selectable text was found in this PDF. It appears to be a scanned image PDF without OCR."
        )
    return pages
