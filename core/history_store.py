"""SQLite persistence for ClipMind analysis history, segments, and chat sources."""

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from core.logging_config import get_logger

logger = get_logger("history")

DEFAULT_DB_PATH = os.path.join("data", "clipmind.db")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    source_type TEXT NOT NULL,
    language TEXT NOT NULL,
    collection_name TEXT NOT NULL UNIQUE,
    transcript TEXT NOT NULL,
    segments_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL,
    action_items TEXT NOT NULL,
    key_decisions TEXT NOT NULL,
    open_questions TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
);
"""


def get_db_path(db_path: str | None = None) -> str:
    return db_path or os.getenv("DB_PATH", DEFAULT_DB_PATH)


def generate_analysis_id() -> tuple[str, str]:
    """Return a unique analysis ID and a valid Chroma collection name."""
    analysis_id = uuid.uuid4().hex[:12]
    collection_name = f"clipmind_{analysis_id}"
    return analysis_id, collection_name


@contextmanager
def _connect(db_path: str | None = None) -> Iterator[sqlite3.Connection]:
    path = get_db_path(db_path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    """Safely add a column to an existing Phase 3 SQLite table if missing."""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        logger.info("Migrated SQLite table '%s' with column '%s'", table, column)


def init_db(db_path: str | None = None) -> None:
    """Create or migrate SQLite tables if needed."""
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        _ensure_column(conn, "analyses", "segments_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "chat_messages", "sources_json", "TEXT NOT NULL DEFAULT '[]'")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_json_list(raw: str | None) -> list[dict]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
        return value if isinstance(value, list) else []
    except ValueError:
        return []


def save_analysis(
    *,
    analysis_id: str,
    title: str,
    source: str,
    source_type: str,
    language: str,
    collection_name: str,
    transcript: str,
    summary: str,
    action_items: str,
    key_decisions: str,
    open_questions: str,
    segments: list[dict] | None = None,
    db_path: str | None = None,
) -> dict:
    """Insert a completed analysis record and return it as a dictionary."""
    init_db(db_path)
    created_at = _utc_now_iso()
    segments_list = segments or []

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                id, title, source, source_type, language, collection_name,
                transcript, segments_json, summary, action_items,
                key_decisions, open_questions, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                title,
                source,
                source_type,
                language,
                collection_name,
                transcript,
                json.dumps(segments_list),
                summary,
                action_items,
                key_decisions,
                open_questions,
                created_at,
            ),
        )

    logger.info("Saved analysis '%s' (id=%s)", title, analysis_id)
    return {
        "id": analysis_id,
        "title": title,
        "source": source,
        "source_type": source_type,
        "language": language,
        "collection_name": collection_name,
        "transcript": transcript,
        "segments": segments_list,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": key_decisions,
        "open_questions": open_questions,
        "created_at": created_at,
    }


def list_analyses(db_path: str | None = None) -> list[dict]:
    """List saved analyses (metadata only), newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, title, source, source_type, language, collection_name, created_at
            FROM analyses
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_analysis(analysis_id: str, db_path: str | None = None) -> dict | None:
    """Fetch a single full analysis record by ID, or None if missing."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    if not row:
        return None
    record = dict(row)
    record["segments"] = _parse_json_list(record.pop("segments_json", "[]"))
    return record


def delete_analysis_record(analysis_id: str, db_path: str | None = None) -> dict | None:
    """Delete an analysis (and its cascaded chat history); return the deleted metadata."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, title, collection_name FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))

    logger.info("Deleted SQLite record for analysis id=%s", analysis_id)
    return dict(row)


def save_chat_message(
    analysis_id: str,
    role: str,
    content: str,
    sources: list[dict] | None = None,
    db_path: str | None = None,
) -> None:
    """Persist one chat message (and optional timestamp sources) attached to an analysis."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (analysis_id, role, content, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (analysis_id, role, content, json.dumps(sources or []), _utc_now_iso()),
        )


def get_chat_messages(analysis_id: str, db_path: str | None = None) -> list[dict]:
    """Load persisted chat messages for an analysis in chronological order."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT role, content, sources_json, created_at
            FROM chat_messages
            WHERE analysis_id = ?
            ORDER BY id ASC
            """,
            (analysis_id,),
        ).fetchall()
    return [
        {
            "role": row["role"],
            "content": row["content"],
            "sources": _parse_json_list(row["sources_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def clear_chat_messages(analysis_id: str, db_path: str | None = None) -> None:
    """Remove saved chat messages for one analysis without deleting the analysis."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM chat_messages WHERE analysis_id = ?", (analysis_id,))
