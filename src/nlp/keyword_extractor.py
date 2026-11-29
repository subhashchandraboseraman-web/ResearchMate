"""Important keyword extraction using Sentence-BERT embeddings and MMR."""

import re
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List

import numpy as np

from src.nlp.model_errors import format_model_load_error

_ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "you",
    "your", "yours", "yourself", "yourselves", "using", "used", "paper", "study", "results",
    "arxiv", "preprint", "figure", "table", "section", "page", "http", "https", "www",
    "com", "edu", "org", "email", "google", "university", "copyright", "permission",
    "aclweb", "github", "proceedings", "conference", "emnlp", "neurips", "icml", "iclr", "naacl",
}


@lru_cache(maxsize=2)
def _load_sbert(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Sentence-BERT (`sentence-transformers`) is not installed/loadable."
        ) from exc

    try:
        try:
            return SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        raise format_model_load_error(model_name, "Sentence-BERT embedding", exc) from exc


def _extract_candidate_phrases(text: str, max_candidates: int = 45) -> List[str]:
    """Extract frequent 1-gram and 2-gram non-stopword candidate keyphrases."""
    tokens = [
        tok for tok in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
        if tok not in _ENGLISH_STOPWORDS
    ]
    if not tokens:
        return []

    counts: Counter[str] = Counter(tokens)
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]} {tokens[i + 1]}"
        counts[bigram] += 1

    return [phrase for phrase, _ in counts.most_common(max_candidates)]


def extract_important_keywords(
    full_text: str,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_n: int = 10,
    diversity: float = 0.45,
) -> List[Dict[str, Any]]:
    """Extract diverse, semantically relevant keywords/keyphrases from paper text."""
    if not full_text or len(full_text.split()) < 15:
        return []

    top_candidates = _extract_candidate_phrases(full_text, max_candidates=45)
    if not top_candidates:
        return []

    model = _load_sbert(embedding_model)
    doc_embedding = np.asarray(
        model.encode([full_text[:6000]], normalize_embeddings=True), dtype=np.float32
    )
    cand_embeddings = np.asarray(
        model.encode(top_candidates, normalize_embeddings=True), dtype=np.float32
    )

    doc_sim = (cand_embeddings @ doc_embedding.T).flatten()
    cand_sim = cand_embeddings @ cand_embeddings.T

    selected_idx: List[int] = [int(np.argmax(doc_sim))]
    remaining_idx = [i for i in range(len(top_candidates)) if i != selected_idx[0]]

    while len(selected_idx) < min(top_n, len(top_candidates)) and remaining_idx:
        mmr_scores = []
        for idx in remaining_idx:
            redundancy = max(float(cand_sim[idx, sel]) for sel in selected_idx)
            score = (1.0 - diversity) * float(doc_sim[idx]) - diversity * redundancy
            mmr_scores.append((score, idx))
        mmr_scores.sort(reverse=True)
        best_idx = mmr_scores[0][1]
        selected_idx.append(best_idx)
        remaining_idx.remove(best_idx)

    return [
        {"keyword": top_candidates[idx], "score": round(float(doc_sim[idx]), 4)}
        for idx in selected_idx
    ]
