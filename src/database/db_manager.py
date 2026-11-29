"""SQLite database initialization and connection management."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config.settings import DB_PATH, DEFAULT_SETTINGS, ensure_directories


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection with foreign keys and row factory enabled."""
    ensure_directories()
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on error."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables and seed default application settings if absent."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                file_path TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                page_count INTEGER DEFAULT 0,
                word_count INTEGER DEFAULT 0,
                chunk_count INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Pending',
                error_message TEXT DEFAULT '',
                uploaded_at TEXT NOT NULL,
                processed_at TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL UNIQUE,
                short_summary TEXT NOT NULL,
                detailed_summary TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS summary_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                summary_length TEXT NOT NULL DEFAULT 'Medium',
                paper_title TEXT NOT NULL DEFAULT '',
                short_summary TEXT NOT NULL,
                detailed_summary TEXT NOT NULL,
                structured_json TEXT NOT NULL DEFAULT '[]',
                keywords_json TEXT NOT NULL DEFAULT '[]',
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                keyword TEXT NOT NULL,
                score REAL NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS qa_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER,
                scope_label TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                is_grounded INTEGER NOT NULL DEFAULT 0,
                sources_json TEXT NOT NULL DEFAULT '[]',
                debug_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS comparison_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_count INTEGER NOT NULL,
                filenames_json TEXT NOT NULL DEFAULT '[]',
                result_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            """
        )

        for key, value in DEFAULT_SETTINGS.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO app_settings (key, value, updated_at)
                VALUES (?, ?, datetime('now'))
                """,
                (key, str(value)),
            )

        # Ensure existing qa_history tables have debug_json column
        qa_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(qa_history)").fetchall()
        }
        if "debug_json" not in qa_cols:
            conn.execute(
                "ALTER TABLE qa_history ADD COLUMN debug_json TEXT NOT NULL DEFAULT '{}'"
            )

        # Ensure existing summary_history tables have paper_title column
        sh_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(summary_history)").fetchall()
        }
        if "paper_title" not in sh_cols:
            conn.execute(
                "ALTER TABLE summary_history ADD COLUMN paper_title TEXT NOT NULL DEFAULT ''"
            )

        # Migrate legacy default summarization model to CPU-friendly distilbart-cnn-6-6
        conn.execute(
            """
            UPDATE app_settings
            SET value = ?, updated_at = datetime('now')
            WHERE key = 'summarization_model' AND value = 'sshleifer/distilbart-cnn-12-6'
            """,
            (DEFAULT_SETTINGS["summarization_model"],),
        )
