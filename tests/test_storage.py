"""Unit tests for storage.py (SQLite session persistence)."""

import pandas as pd
import pytest

from storage import delete_session, list_sessions, load_session_posts, save_session


def _sample_scored_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["101", "102"],
            "text": ["Great camera!", "Bad battery drain."],
            "created_at": pd.to_datetime(["2026-12-20T09:00:00Z", "2026-12-20T09:05:00Z"], utc=True),
            "source": ["demo", "demo"],
            "cleaned_text": ["Great camera!", "Bad battery drain."],
            "pos": [0.8, 0.0],
            "neu": [0.2, 0.3],
            "neg": [0.0, 0.7],
            "compound": [0.65, -0.58],
            "sentiment": ["Positive", "Negative"],
        }
    )


def test_save_list_load_and_delete_session(tmp_path):
    db_path = tmp_path / "test_history.db"
    df = _sample_scored_df()

    sid = save_session("Demo Run 1", "Demo", "sample_csv", df, db_path=db_path)
    assert sid >= 1

    sessions = list_sessions(db_path=db_path)
    assert len(sessions) == 1
    assert sessions.iloc[0]["name"] == "Demo Run 1"
    assert int(sessions.iloc[0]["post_count"]) == 2

    loaded = load_session_posts(sid, db_path=db_path)
    assert len(loaded) == 2
    assert set(loaded["id"]) == {"101", "102"}
    assert pd.api.types.is_datetime64_any_dtype(loaded["created_at"])

    delete_session(sid, db_path=db_path)
    assert list_sessions(db_path=db_path).empty
    assert load_session_posts(sid, db_path=db_path).empty


def test_save_empty_session_raises(tmp_path):
    db_path = tmp_path / "test_history.db"
    with pytest.raises(ValueError):
        save_session("Empty", "Demo", "", pd.DataFrame(), db_path=db_path)


def test_posts_table_stores_only_id_text_created_at_sentiment_and_scores(tmp_path):
    import sqlite3

    db_path = tmp_path / "schema_check.db"
    df = _sample_scored_df()
    df["true_label"] = ["Positive", "Negative"]  # must NOT be persisted
    save_session("Schema Check", "Demo", "sample_csv", df, db_path=db_path)

    with sqlite3.connect(str(db_path)) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(posts)").fetchall()]

    assert cols == [
        "session_id",
        "post_id",
        "text",
        "created_at",
        "pos",
        "neu",
        "neg",
        "compound",
        "sentiment",
    ]

