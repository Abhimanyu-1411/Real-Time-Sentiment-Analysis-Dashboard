"""Lightweight SQLite persistence for saving and reloading sentiment dashboard sessions."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import BASE_DIR

DEFAULT_DB_PATH = BASE_DIR / "data" / "sentiment_history.db"
MAX_SESSION_NAME_LENGTH = 100

STORED_POST_COLUMNS = (
    "post_id",
    "text",
    "created_at",
    "pos",
    "neu",
    "neg",
    "compound",
    "sentiment",
)


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create session and post tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                mode TEXT NOT NULL,
                query TEXT,
                post_count INTEGER NOT NULL,
                avg_compound REAL NOT NULL,
                saved_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS posts (
                session_id INTEGER NOT NULL,
                post_id TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT,
                pos REAL,
                neu REAL,
                neg REAL,
                compound REAL,
                sentiment TEXT,
                PRIMARY KEY (session_id, post_id),
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
            )
            """
        )


def save_session(
    name: str,
    mode: str,
    query: str,
    posts_df: pd.DataFrame,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist only id, text, created_at, sentiment, and scores for a session."""
    if posts_df.empty:
        raise ValueError("Cannot save an empty session.")

    init_db(db_path)
    clean_name = (name.strip() or f"{mode} run")[:MAX_SESSION_NAME_LENGTH]
    saved_at = datetime.now(timezone.utc).isoformat()
    avg_compound = float(posts_df["compound"].mean())

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO sessions (name, mode, query, post_count, avg_compound, saved_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_name, mode, query, len(posts_df), avg_compound, saved_at),
        )
        session_id = int(cursor.lastrowid)

        records = []
        for _, row in posts_df.iterrows():
            created_val = row.get("created_at")
            created_str = (
                created_val.isoformat()
                if hasattr(created_val, "isoformat") and pd.notna(created_val)
                else (str(created_val) if pd.notna(created_val) else None)
            )
            records.append(
                (
                    session_id,
                    str(row.get("id", "")),
                    str(row.get("text", "")),
                    created_str,
                    float(row.get("pos", 0.0)),
                    float(row.get("neu", 0.0)),
                    float(row.get("neg", 0.0)),
                    float(row.get("compound", 0.0)),
                    str(row.get("sentiment", "Neutral")),
                )
            )

        conn.executemany(
            """
            INSERT OR REPLACE INTO posts (
                session_id, post_id, text, created_at,
                pos, neu, neg, compound, sentiment
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
    return session_id


def list_sessions(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return metadata for all saved sessions, newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT session_id, name, mode, query, post_count, avg_compound, saved_at
            FROM sessions
            ORDER BY session_id DESC
            """,
            conn,
        )


def load_session_posts(session_id: int, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load saved posts for ``session_id`` with dashboard-compatible columns."""
    init_db(db_path)
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT post_id AS id, text, created_at,
                   pos, neu, neg, compound, sentiment
            FROM posts
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            conn,
            params=(int(session_id),),
        )
    if df.empty:
        return pd.DataFrame(
            columns=["id", "text", "created_at", "source", "pos", "neu", "neg", "compound", "sentiment"]
        )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["source"] = "saved"
    return df


def delete_session(session_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete a saved session and its associated posts."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (int(session_id),))
