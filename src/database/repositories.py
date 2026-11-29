"""Repository functions for ResearchMate SQLite persistence."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DB_PATH, DEFAULT_SETTINGS
from src.database.db_manager import db_session


def _utc_now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_dashboard_stats(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Return real counts from SQLite for the dashboard KPI cards."""
    with db_session(db_path) as conn:
        docs_total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        processed_total = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE status = 'Processed'"
        ).fetchone()[0]
        summaries_total = conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]
        qa_total = conn.execute("SELECT COUNT(*) FROM qa_history").fetchone()[0]
        pages_total = conn.execute(
            "SELECT COALESCE(SUM(page_count), 0) FROM documents WHERE status = 'Processed'"
        ).fetchone()[0]
        chunks_total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    return {
        "total_documents": int(docs_total),
        "processed_documents": int(processed_total),
        "total_summaries": int(summaries_total),
        "total_questions": int(qa_total),
        "total_pages": int(pages_total),
        "total_chunks": int(chunks_total),
    }


def get_document_by_hash(file_hash: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a document record by its SHA-256 hash."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
        ).fetchone()
    return dict(row) if row else None


def get_document_by_id(document_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a document record by primary key."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
    return dict(row) if row else None


def create_document(
    filename: str,
    file_hash: str,
    file_path: str,
    file_size_bytes: int,
    status: str = "Pending",
    db_path: Path = DB_PATH,
) -> int:
    """Insert a new uploaded PDF record and return its document ID."""
    now = _utc_now_str()
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO documents (
                filename, file_hash, file_path, file_size_bytes, status, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (filename, file_hash, file_path, file_size_bytes, status, now),
        )
        return int(cursor.lastrowid)


def mark_document_processed(
    document_id: int,
    page_count: int,
    word_count: int,
    chunks: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    """Store extracted chunks and mark a document as Processed."""
    now = _utc_now_str()
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.executemany(
            """
            INSERT INTO chunks (document_id, chunk_index, page_number, word_count, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    document_id,
                    int(ch["chunk_index"]),
                    int(ch["page_number"]),
                    int(ch["word_count"]),
                    ch["content"],
                )
                for ch in chunks
            ],
        )
        conn.execute(
            """
            UPDATE documents
            SET page_count = ?, word_count = ?, chunk_count = ?,
                status = 'Processed', error_message = '', processed_at = ?
            WHERE id = ?
            """,
            (page_count, word_count, len(chunks), now, document_id),
        )


def mark_document_failed(
    document_id: int, error_message: str, db_path: Path = DB_PATH
) -> None:
    """Mark a document as Failed with an informative error message."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE documents
            SET status = 'Failed', error_message = ?
            WHERE id = ?
            """,
            (error_message[:500], document_id),
        )


def list_documents(
    limit: Optional[int] = None,
    status_filter: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Return documents ordered from newest to oldest."""
    query = "SELECT * FROM documents"
    params: List[Any] = []
    if status_filter:
        query += " WHERE status = ?"
        params.append(status_filter)
    query += " ORDER BY id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    with db_session(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_chunks_for_document(
    document_id: Optional[int] = None, db_path: Path = DB_PATH
) -> List[Dict[str, Any]]:
    """Retrieve stored text chunks joined with document filenames."""
    with db_session(db_path) as conn:
        if document_id is not None:
            rows = conn.execute(
                """
                SELECT c.*, d.filename
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.document_id = ?
                ORDER BY c.chunk_index ASC
                """,
                (document_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.*, d.filename
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE d.status = 'Processed'
                ORDER BY c.document_id ASC, c.chunk_index ASC
                """
            ).fetchall()
    return [dict(r) for r in rows]


def delete_document(document_id: int, db_path: Path = DB_PATH) -> Optional[str]:
    """Delete a document and return its stored file path for disk cleanup."""
    doc = get_document_by_id(document_id, db_path=db_path)
    if not doc:
        return None
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    return doc["file_path"]


def save_summary_and_keywords(
    document_id: int,
    short_summary: str,
    detailed_summary: str,
    model_name: str,
    keywords: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    """Insert or update a document's short/detailed summaries and extracted keywords."""
    now = _utc_now_str()
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO summaries (document_id, short_summary, detailed_summary, model_name, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                short_summary = excluded.short_summary,
                detailed_summary = excluded.detailed_summary,
                model_name = excluded.model_name,
                created_at = excluded.created_at
            """,
            (document_id, short_summary, detailed_summary, model_name, now),
        )
        conn.execute("DELETE FROM keywords WHERE document_id = ?", (document_id,))
        if keywords:
            conn.executemany(
                "INSERT INTO keywords (document_id, keyword, score) VALUES (?, ?, ?)",
                [(document_id, kw["keyword"], float(kw["score"])) for kw in keywords],
            )


def get_summary_for_document(
    document_id: int, db_path: Path = DB_PATH
) -> Optional[Dict[str, Any]]:
    """Fetch saved summary and keywords for a document."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM summaries WHERE document_id = ?", (document_id,)
        ).fetchone()
        kw_rows = conn.execute(
            "SELECT keyword, score FROM keywords WHERE document_id = ? ORDER BY score DESC",
            (document_id,),
        ).fetchall()

    if not row:
        return None
    result = dict(row)
    result["keywords"] = [dict(k) for k in kw_rows]
    return result


def save_qa_entry(
    document_id: Optional[int],
    scope_label: str,
    question: str,
    answer: str,
    is_grounded: bool,
    sources: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
    debug_info: Optional[Dict[str, Any]] = None,
) -> int:
    """Persist a Q&A interaction with serialized source page citations and debug info."""
    now = _utc_now_str()
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO qa_history (
                document_id, scope_label, question, answer, is_grounded, sources_json, debug_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                scope_label,
                question,
                answer,
                1 if is_grounded else 0,
                json.dumps(sources),
                json.dumps(debug_info or {}, ensure_ascii=False),
                now,
            ),
        )
        return int(cursor.lastrowid)


def list_qa_history(
    document_id: Optional[int] = None,
    limit: int = 50,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Return recent Q&A interactions with parsed source lists and debug payloads."""
    with db_session(db_path) as conn:
        if document_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM qa_history
                WHERE document_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (document_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM qa_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["sources"] = json.loads(item.get("sources_json") or "[]")
        except json.JSONDecodeError:
            item["sources"] = []
        try:
            item["debug"] = json.loads(item.get("debug_json") or "{}")
        except json.JSONDecodeError:
            item["debug"] = {}
        results.append(item)
    return results


def list_qa_history_for_report(
    document_id: int,
    filename: str,
    limit: int = 30,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Return Q&A records scoped to a document OR referencing it in All-Papers mode."""
    all_rows = list_qa_history(document_id=None, limit=max(limit * 3, 100), db_path=db_path)
    matched: List[Dict[str, Any]] = []
    for item in all_rows:
        if item.get("document_id") == document_id:
            matched.append(item)
        elif item.get("document_id") is None:
            sources = item.get("sources") or []
            if any(src.get("filename") == filename for src in sources):
                matched.append(item)
        if len(matched) >= limit:
            break
    return matched


def clear_qa_history(db_path: Path = DB_PATH) -> None:
    """Delete all saved Q&A messages."""
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM qa_history")


def get_all_settings(db_path: Path = DB_PATH) -> Dict[str, str]:
    """Return all saved configuration settings merged with defaults."""
    settings = {k: str(v) for k, v in DEFAULT_SETTINGS.items()}
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    for row in rows:
        settings[row["key"]] = row["value"]
    return settings


def update_settings(updates: Dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Persist updated configuration values in SQLite."""
    now = _utc_now_str()
    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            [(str(k), str(v), now) for k, v in updates.items()],
        )


def save_summary_history(
    document_id: int,
    summary_length: str,
    short_summary: str,
    detailed_summary: str,
    structured_sections: List[Dict[str, Any]],
    keywords: List[Dict[str, Any]],
    model_name: str,
    db_path: Path = DB_PATH,
    paper_title: str = "",
) -> int:
    """Record a structured summary run in summary_history and keep latest summary/keywords synced."""
    save_summary_and_keywords(
        document_id=document_id,
        short_summary=short_summary,
        detailed_summary=detailed_summary,
        model_name=model_name,
        keywords=keywords,
        db_path=db_path,
    )
    now = _utc_now_str()
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO summary_history (
                document_id, summary_length, paper_title, short_summary, detailed_summary,
                structured_json, keywords_json, model_name, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                summary_length,
                paper_title,
                short_summary,
                detailed_summary,
                json.dumps(structured_sections, ensure_ascii=False),
                json.dumps(keywords, ensure_ascii=False),
                model_name,
                now,
            ),
        )
        return int(cursor.lastrowid)


def list_summary_history(
    document_id: Optional[int] = None,
    limit: int = 50,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """List saved structured summary runs joined with document filenames (newest first)."""
    with db_session(db_path) as conn:
        if document_id is not None:
            rows = conn.execute(
                """
                SELECT sh.*, d.filename
                FROM summary_history sh
                JOIN documents d ON sh.document_id = d.id
                WHERE sh.document_id = ?
                ORDER BY sh.id DESC LIMIT ?
                """,
                (document_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT sh.*, d.filename
                FROM summary_history sh
                JOIN documents d ON sh.document_id = d.id
                ORDER BY sh.id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["structured_sections"] = json.loads(item.get("structured_json") or "[]")
        except json.JSONDecodeError:
            item["structured_sections"] = []
        try:
            item["keywords"] = json.loads(item.get("keywords_json") or "[]")
        except json.JSONDecodeError:
            item["keywords"] = []
        results.append(item)
    return results


def get_latest_structured_summary(
    document_id: int,
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Return the most recent structured summary entry for a document, if any."""
    rows = list_summary_history(document_id=document_id, limit=1, db_path=db_path)
    return rows[0] if rows else None


def delete_summary_history_entry(history_id: int, db_path: Path = DB_PATH) -> None:
    """Remove a single saved summary history entry."""
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM summary_history WHERE id = ?", (history_id,))


def save_comparison_history(
    comparison_result: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> int:
    """Persist a multi-paper comparison result in SQLite so comparisons survive page reloads."""
    now = _utc_now_str()
    papers = comparison_result.get("papers") or []
    filenames = [str(p.get("filename", "")) for p in papers]
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO comparison_history (paper_count, filenames_json, result_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                int(comparison_result.get("paper_count", len(papers))),
                json.dumps(filenames, ensure_ascii=False),
                json.dumps(comparison_result, ensure_ascii=False),
                now,
            ),
        )
        return int(cursor.lastrowid)


def list_comparison_history(
    limit: int = 25,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Return saved multi-paper comparison entries from newest to oldest."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM comparison_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["filenames"] = json.loads(item.get("filenames_json") or "[]")
        except json.JSONDecodeError:
            item["filenames"] = []
        try:
            item["result"] = json.loads(item.get("result_json") or "{}")
        except json.JSONDecodeError:
            item["result"] = {}
        results.append(item)
    return results


def delete_comparison_history_entry(comparison_id: int, db_path: Path = DB_PATH) -> None:
    """Remove a saved comparison history record."""
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM comparison_history WHERE id = ?", (comparison_id,))
