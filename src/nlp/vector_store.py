"""Sentence-BERT embedding and FAISS semantic vector retrieval."""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from config.settings import FAISS_DIR, ensure_directories
from src.nlp.model_errors import format_model_load_error

_QUERY_STOPWORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "how", "why",
    "do", "does", "did", "is", "are", "was", "were", "can", "could", "would",
    "should", "will", "in", "on", "at", "for", "of", "by", "with", "from",
    "the", "a", "an", "and", "or", "to", "as", "into", "this", "that",
    "these", "those", "it", "its", "their", "there", "they", "them", "been",
    "being", "have", "has", "had", "explain", "describe", "list", "state",
}


@lru_cache(maxsize=2)
def _load_embedder(model_name: str):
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


def _import_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS (`faiss-cpu`) could not be loaded in the active Python environment."
        ) from exc
    return faiss


def _index_paths(document_id: int) -> tuple[Path, Path]:
    ensure_directories()
    return (
        FAISS_DIR / f"doc_{document_id}.faiss",
        FAISS_DIR / f"doc_{document_id}_meta.json",
    )


def _extract_query_terms(text: str) -> Set[str]:
    terms: Set[str] = set()
    for tok in re.findall(r"[a-zA-Z0-9_-]{2,}", text.lower()):
        clean = tok.strip("_-")
        if len(clean) >= 2 and clean not in _QUERY_STOPWORDS:
            terms.add(clean)
        for part in re.split(r"[_-]+", clean):
            if len(part) >= 2 and part not in _QUERY_STOPWORDS:
                terms.add(part)
    return terms


def _split_chunk_sentences(text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    protected = re.sub(
        r"\b(Fig|Figs|Table|Sec|Eq|No|Vol|pp|Dr|Prof|Mr|Ms|vs|al|i\.e|e\.g)\.",
        r"\1<DOT>",
        normalized,
    )
    sents = [
        s.replace("<DOT>", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+", protected)
        if len(s.split()) >= 3
    ]
    return sents or [normalized]


def _is_ref_chunk(text: str) -> bool:
    return len(re.findall(r"\[\d+\]\s+[A-Z]", text)) >= 3


_GENERIC_INTRO_RE = re.compile(
    r"(?:^\s*keywords:|originally coined back|refers to the use of|provides the connectivity fabric|"
    r"has recently begun to garner|various smart devices will cut down|various research papers have|"
    r"as per idc estimates)",
    re.I,
)


def build_document_index(
    document_id: int,
    filename: str,
    chunks: List[Dict[str, Any]],
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> int:
    """Encode chunks with Sentence-BERT and persist a FAISS cosine-similarity index."""
    if not chunks:
        return 0

    faiss = _import_faiss()
    model = _load_embedder(embedding_model)

    texts = [" ".join(c["content"].split()) for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    vectors = np.asarray(vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_path, meta_path = _index_paths(document_id)
    faiss.write_index(index, str(index_path))

    metadata = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": int(c["chunk_index"]),
            "page_number": int(c["page_number"]),
            "embedding_model": embedding_model,
            "content": c["content"],
        }
        for c in chunks
    ]
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return len(chunks)


def delete_document_index(document_id: int) -> None:
    """Remove persisted FAISS index and metadata files for a deleted paper."""
    index_path, meta_path = _index_paths(document_id)
    for path in (index_path, meta_path):
        if path.exists():
            path.unlink()


def get_neighbor_chunk(
    document_id: int, chunk_index: int, offset: int = 1
) -> Optional[Dict[str, Any]]:
    """Fetch a neighboring chunk (offset -1 or +1) from persisted index metadata."""
    _, meta_path = _index_paths(document_id)
    if not meta_path.exists():
        return None
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    target_idx = chunk_index + offset
    for item in metadata:
        if int(item.get("chunk_index", -1)) == target_idx:
            return dict(item)
    return None


def get_adjacent_chunk(document_id: int, chunk_index: int) -> Optional[Dict[str, Any]]:
    """Fetch the immediate next chunk for a document from persisted index metadata."""
    return get_neighbor_chunk(document_id, chunk_index, offset=1)


def encode_texts_for_rerank(
    texts: List[str],
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> np.ndarray:
    """Encode short query/sentence strings into L2-normalized float32 embeddings."""
    model = _load_embedder(embedding_model)
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vectors, dtype=np.float32)


def semantic_search(
    query: str,
    document_ids: List[int],
    top_k: int = 5,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunks_fallback: Optional[List[Dict[str, Any]]] = None,
    min_similarity: float = 0.0,
    filter_unrelated_docs: bool = False,
) -> List[Dict[str, Any]]:
    """Search across selected document FAISS indexes with same-model verification and hybrid reranking."""
    if not query.strip() or not document_ids:
        return []

    allowed_doc_ids = {int(doc_id) for doc_id in document_ids}
    ordered_doc_ids = list(dict.fromkeys(int(doc_id) for doc_id in document_ids))

    faiss = _import_faiss()
    model = _load_embedder(embedding_model)
    clean_query = " ".join(query.split())
    query_vec = model.encode([clean_query], normalize_embeddings=True, convert_to_numpy=True)
    query_vec = np.asarray(query_vec, dtype=np.float32)
    q_dim = int(query_vec.shape[1])
    q_terms = _extract_query_terms(clean_query)
    distinctive = _extract_distinctive_terms(clean_query)

    candidates: List[Dict[str, Any]] = []
    missing_docs: List[int] = []

    for doc_id in ordered_doc_ids:
        index_path, meta_path = _index_paths(doc_id)
        if not index_path.exists() or not meta_path.exists():
            missing_docs.append(doc_id)
            continue

        index = faiss.read_index(str(index_path))
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if not metadata:
            continue

        # Guarantee the same embedding model is used for indexing and querying
        stored_model = metadata[0].get("embedding_model")
        if index.d != q_dim or (stored_model and stored_model != embedding_model):
            rebuild_source = (
                [c for c in chunks_fallback if int(c.get("document_id", -1)) == doc_id]
                if chunks_fallback
                else []
            )
            chunks_to_index = rebuild_source if rebuild_source else metadata
            doc_filename = chunks_to_index[0].get("filename", f"document_{doc_id}.pdf")
            build_document_index(
                document_id=doc_id,
                filename=doc_filename,
                chunks=chunks_to_index,
                embedding_model=embedding_model,
            )
            index = faiss.read_index(str(index_path))
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        # Retrieve a wide dense candidate pool from FAISS so topic-mixed chunks still enter reranking
        pool_k = min(len(metadata), max(top_k * 6, 30))
        scores, indices = index.search(query_vec, pool_k)
        seen_indices: Set[int] = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(metadata):
                continue
            i = int(idx)
            seen_indices.add(i)
            item = dict(metadata[i])
            if int(item.get("document_id", doc_id)) != doc_id:
                continue
            item["faiss_score"] = float(score)
            candidates.append(item)

        # Recover any remaining non-bibliography chunks with exact query-term overlap
        if q_terms:
            for i, raw in enumerate(metadata):
                if i in seen_indices or _is_ref_chunk(raw.get("content", "")):
                    continue
                c_terms = _extract_query_terms(raw.get("content", ""))
                if len(q_terms & c_terms) >= 2:
                    vec = index.reconstruct(i)
                    item = dict(raw)
                    item["faiss_score"] = float(np.dot(vec, query_vec[0]))
                    candidates.append(item)

    if missing_docs and chunks_fallback:
        by_doc: Dict[int, List[Dict[str, Any]]] = {}
        for ch in chunks_fallback:
            ch_doc_id = int(ch["document_id"])
            if ch_doc_id in missing_docs and ch_doc_id in allowed_doc_ids:
                by_doc.setdefault(ch_doc_id, []).append(ch)
        for doc_id, doc_chunks in by_doc.items():
            build_document_index(
                doc_id,
                doc_chunks[0]["filename"],
                doc_chunks,
                embedding_model=embedding_model,
            )
        if by_doc:
            return semantic_search(
                query=query,
                document_ids=ordered_doc_ids,
                top_k=top_k,
                embedding_model=embedding_model,
                chunks_fallback=None,
                min_similarity=min_similarity,
                filter_unrelated_docs=filter_unrelated_docs,
            )

    if not candidates:
        return []

    # Score constituent sentences using the exact same Sentence-BERT embedder
    # so localized facts inside multi-topic chunks and conceptual paraphrases rank accurately
    all_sents: List[str] = []
    sent_ranges: List[tuple[int, int, List[str]]] = []
    for item in candidates:
        sents = _split_chunk_sentences(item["content"])
        s0 = len(all_sents)
        all_sents.extend(sents)
        sent_ranges.append((s0, len(all_sents), sents))

    if all_sents:
        sent_vecs = model.encode(all_sents, normalize_embeddings=True, convert_to_numpy=True)
        sent_vecs = np.asarray(sent_vecs, dtype=np.float32)
        sent_scores = (sent_vecs @ query_vec[0]).tolist()
    else:
        sent_scores = []

    for item, (s0, s1, sents) in zip(candidates, sent_ranges):
        faiss_score = max(0.0, float(item.get("faiss_score", 0.0)))
        if s1 > s0:
            local_scores = [max(0.0, float(sc)) for sc in sent_scores[s0:s1]]
            sorted_local = sorted(local_scores, reverse=True)
            best_sent = sorted_local[0]
            top2_avg = sum(sorted_local[:2]) / min(2, len(sorted_local))
            best_idx = int(np.argmax(local_scores))
            matched_text = " ".join(
                sents[max(0, best_idx - 1) : min(len(sents), best_idx + 2)]
            )
        else:
            best_sent = faiss_score
            top2_avg = faiss_score
            matched_text = item["content"][:320]

        c_terms = _extract_query_terms(item["content"])
        lex_hits = len(q_terms & c_terms) if q_terms else 0
        lex_ratio = lex_hits / max(1, len(q_terms)) if q_terms else 0.0
        dist_hits = len(distinctive & c_terms) if distinctive else 0

        hybrid_score = 0.35 * faiss_score + 0.45 * best_sent + 0.10 * top2_avg + 0.10 * lex_ratio
        if distinctive and dist_hits > 0:
            hybrid_score = min(0.9999, hybrid_score + min(0.08, 0.04 * dist_hits))
        if _GENERIC_INTRO_RE.search(item["content"]) and lex_hits <= 2:
            hybrid_score = max(0.0, hybrid_score - 0.08)
        if _is_ref_chunk(item["content"]):
            hybrid_score *= 0.65

        item["faiss_score"] = round(faiss_score, 4)
        item["sentence_score"] = round(best_sent, 4)
        item["lexical_hits"] = int(lex_hits)
        item["distinctive_hits"] = int(dist_hits)
        item["matched_text"] = matched_text
        item["embedding_model"] = embedding_model
        item["score"] = round(min(0.9999, max(0.0, hybrid_score)), 4)

    # Enforce strict document scope
    candidates = [
        item for item in candidates if int(item.get("document_id", -1)) in allowed_doc_ids
    ]

    if min_similarity > 0.0:
        candidates = [item for item in candidates if item["score"] >= min_similarity]

    if not candidates:
        return []

    # Optionally suppress unrelated secondary documents in multi-paper Search mode
    if filter_unrelated_docs and len(ordered_doc_ids) > 1:
        by_doc: Dict[int, List[Dict[str, Any]]] = {}
        for item in candidates:
            by_doc.setdefault(int(item["document_id"]), []).append(item)

        doc_summary: List[tuple[int, float, int, int]] = []
        for did, d_hits in by_doc.items():
            d_hits.sort(key=lambda x: x["score"], reverse=True)
            peak = float(d_hits[0]["score"])
            max_dist = max(int(h.get("distinctive_hits", 0)) for h in d_hits)
            # Combine top chunks to measure whole-document distinctive entity coverage
            comb_terms = _extract_query_terms(" ".join(h["content"] for h in d_hits[:4]))
            comb_dist = len(distinctive & comb_terms) if distinctive else 0
            doc_summary.append((comb_dist, peak, max_dist, did))

        doc_summary.sort(reverse=True)
        top_comb_dist, top_peak, _, _ = doc_summary[0]
        allowed_multi_docs: Set[int] = set()
        for comb_dist, peak, _, did in doc_summary:
            # If the query specifies distinctive identifiers matched by top paper(s), drop papers lacking them
            if top_comb_dist > 0 and comb_dist == 0:
                continue
            # Drop secondary papers trailing significantly behind the top match
            if (top_peak - peak) > 0.14 and top_peak >= 0.45:
                continue
            allowed_multi_docs.add(did)

        candidates = [
            item for item in candidates if int(item["document_id"]) in allowed_multi_docs
        ]

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


def _extract_distinctive_terms(question: str) -> Set[str]:
    """Extract distinctive technical identifiers/acronyms/proper nouns from a question."""
    terms: Set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9_-]{2,}", question):
        low = tok.lower().strip("_-")
        if low in _QUERY_STOPWORDS or len(low) < 2:
            continue
        has_upper_internal = any(c.isupper() for c in tok[1:])
        has_underscore_or_digit = ("_" in tok) or any(c.isdigit() for c in tok)
        is_acronym = tok.isupper() and len(tok) >= 2
        if is_acronym or has_upper_internal or has_underscore_or_digit:
            terms.add(low)
    return terms


def retrieve_document_aware(
    query: str,
    document_ids: List[int],
    top_k: int = 5,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunks_fallback: Optional[List[Dict[str, Any]]] = None,
    doc_margin: float = 0.08,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Retrieve chunks with document-aware ranking to prevent weaker papers polluting primary hits.

    Returns:
        (primary_hits, all_hits, doc_rankings)
    """
    if not document_ids:
        return [], [], []

    per_doc_k = max(top_k + 2, 6)
    all_hits = semantic_search(
        query=query,
        document_ids=document_ids,
        top_k=max(len(document_ids) * per_doc_k, top_k * 3, 18),
        embedding_model=embedding_model,
        chunks_fallback=chunks_fallback,
    )
    if not all_hits or len(document_ids) == 1:
        doc_rankings = []
        if all_hits:
            non_bib = [h for h in all_hits if not _is_ref_chunk(h["content"])] or all_hits
            doc_rankings.append(
                {
                    "document_id": int(non_bib[0]["document_id"]),
                    "filename": non_bib[0]["filename"],
                    "doc_score": float(non_bib[0]["score"]),
                    "distinctive_matches": 0,
                    "kept": True,
                }
            )
        return all_hits, all_hits, doc_rankings

    q_terms = _extract_query_terms(query)
    distinctive = _extract_distinctive_terms(query)

    by_doc: Dict[int, List[Dict[str, Any]]] = {}
    for h in all_hits:
        by_doc.setdefault(int(h["document_id"]), []).append(h)

    doc_entries: List[Dict[str, Any]] = []
    for doc_id, dhits in by_doc.items():
        non_bib = [h for h in dhits if not _is_ref_chunk(h["content"])]
        usable = non_bib if non_bib else dhits
        usable.sort(key=lambda x: x["score"], reverse=True)
        peak = float(usable[0]["score"])
        top3_avg = sum(float(h["score"]) for h in usable[:3]) / min(3, len(usable))
        combined = " ".join(h["content"] for h in usable[:5])
        comb_terms = _extract_query_terms(combined)
        cov = len(q_terms & comb_terms) / max(1, len(q_terms))
        dist_hits = len(distinctive & comb_terms) if distinctive else 0
        dist_ratio = dist_hits / max(1, len(distinctive)) if distinctive else 0.0
        doc_score = round(0.55 * peak + 0.25 * top3_avg + 0.12 * cov + 0.08 * dist_ratio, 4)
        doc_entries.append(
            {
                "document_id": doc_id,
                "filename": usable[0]["filename"],
                "doc_score": doc_score,
                "peak_score": peak,
                "distinctive_matches": dist_hits,
                "hits": dhits,
                "kept": False,
            }
        )

    doc_entries.sort(key=lambda d: (d["distinctive_matches"], d["doc_score"]), reverse=True)
    top_entry = doc_entries[0]

    kept_ids: Set[int] = {top_entry["document_id"]}
    top_entry["kept"] = True
    for entry in doc_entries[1:]:
        # Reject secondary papers lacking distinctive query entities matched by top paper,
        # or trailing significantly in document-level score
        if top_entry["distinctive_matches"] > entry["distinctive_matches"]:
            continue
        if (top_entry["doc_score"] - entry["doc_score"]) <= doc_margin:
            kept_ids.add(entry["document_id"])
            entry["kept"] = True

    primary_hits = [h for h in all_hits if int(h["document_id"]) in kept_ids]
    primary_hits.sort(key=lambda x: x["score"], reverse=True)
    doc_rankings = [
        {k: v for k, v in e.items() if k != "hits"}
        for e in doc_entries
    ]
    return primary_hits, all_hits, doc_rankings
