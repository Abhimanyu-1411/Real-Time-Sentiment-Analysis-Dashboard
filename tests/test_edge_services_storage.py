"""Edge-case tests for services.py and storage.py."""

from __future__ import annotations

import sqlite3
import threading
import time

import pandas as pd
import pytest

from fetcher import FetchState
from services import (
    MAX_UPLOAD_FILE_BYTES,
    MAX_UPLOAD_ROWS,
    neutralize_csv_formula,
    run_fetch_step,
    sanitize_dataframe_for_csv,
    should_fetch,
    validate_custom_csv,
)
from storage import (
    MAX_SESSION_NAME_LENGTH,
    delete_session,
    init_db,
    list_sessions,
    load_session_posts,
    save_session,
)


def test_should_fetch_timing_edge_cases():
    assert should_fetch(None, 30) is True
    assert should_fetch(100.0, 15, now=114.0) is True   # exact 15 - 1.0 tolerance
    assert should_fetch(100.0, 15, now=113.9) is False  # just before tolerance
    assert should_fetch(100.0, 15, now=95.0) is False   # clock moved backwards
    assert should_fetch(100.0, 5, now=113.0) is False   # min 15s enforced even if interval < 15


def test_run_fetch_step_handles_empty_budget_and_error(monkeypatch):
    state = FetchState(fetched_count=95)
    log = []
    out = run_fetch_step("Demo", "", 100, "vader", state, pd.DataFrame(), log)
    assert out["pause_polling"] is True
    assert out["status_kind"] == "warning"
    assert len(log) == 1

    # Live empty query -> error and pause
    state2 = FetchState()
    out2 = run_fetch_step("Live", "   ", 100, "vader", state2, pd.DataFrame(), log)
    assert out2["pause_polling"] is True
    assert out2["status_kind"] == "error"


def test_validate_custom_csv_edge_matrix():
    # Exactly at size limit (allowed) vs 1 byte over (rejected)
    one_row = pd.DataFrame(
        {"id": ["1"], "text": ["Hello world"], "created_at": ["2026-12-20T09:00:00Z"]}
    )
    clean, err = validate_custom_csv(one_row, file_size_bytes=MAX_UPLOAD_FILE_BYTES)
    assert err is None and clean is not None and len(clean) == 1

    _, err = validate_custom_csv(one_row, file_size_bytes=MAX_UPLOAD_FILE_BYTES + 1)
    assert err is not None

    # Exactly at row limit (allowed) vs 1 over (rejected)
    exact_max = pd.DataFrame(
        {
            "id": [str(i) for i in range(MAX_UPLOAD_ROWS)],
            "text": ["ok"] * MAX_UPLOAD_ROWS,
            "created_at": ["2026-12-20T09:00:00Z"] * MAX_UPLOAD_ROWS,
        }
    )
    clean, err = validate_custom_csv(exact_max)
    assert err is None and clean is not None and len(clean) == MAX_UPLOAD_ROWS

    # Zero rows
    _, err = validate_custom_csv(pd.DataFrame(columns=["id", "text", "created_at"]))
    assert err is not None and "no rows" in err.lower()

    # Case differences in column names are rejected cleanly as missing
    _, err = validate_custom_csv(pd.DataFrame({"ID": ["1"], "Text": ["hi"], "Created_At": ["2026-12-20"]}))
    assert err is not None and "missing required column" in err.lower()

    # Extra columns, duplicate IDs, unicode, long text, naive date, formula text
    rich = pd.DataFrame(
        {
            "id": ["1", "1"],
            "text": ["=SUM(A1) 日本語 " + "x" * 20000, "مرحبا"],
            "created_at": ["2026-12-20 09:00:00", "2026-12-20T10:00:00Z"],
            "extra": ["a", "b"],
        }
    )
    clean, err = validate_custom_csv(rich)
    assert err is None and clean is not None
    assert list(clean.columns) == ["id", "text", "created_at", "source"]


def test_neutralize_csv_formula_tab_and_cr():
    assert neutralize_csv_formula("\t=1+1") == "'\t=1+1"
    assert neutralize_csv_formula("\r=1+1") == "'\r=1+1"
    assert neutralize_csv_formula(42) == 42
    assert sanitize_dataframe_for_csv(pd.DataFrame()).empty


def test_storage_edge_cases_sql_chars_cascade_and_corruption(tmp_path):
    db_path = tmp_path / "edge.db"
    init_db(db_path)

    # Empty DB
    assert list_sessions(db_path).empty
    assert load_session_posts(999, db_path).empty
    delete_session(999, db_path)  # deleting missing session should not crash

    # Very long name, quotes, SQL metacharacters, unicode, duplicate post IDs
    long_name = "O'Brien'; DROP TABLE posts;-- 日本語 " + ("X" * 200)
    df = pd.DataFrame(
        {
            "id": ["1", "1"],
            "text": ["First 'quoted' post", "Updated 'quoted' post"],
            "created_at": pd.to_datetime(["2026-12-20T09:00:00Z", "2026-12-20T09:05:00Z"], utc=True),
            "pos": [0.5, 0.7],
            "neu": [0.5, 0.3],
            "neg": [0.0, 0.0],
            "compound": [0.5, 0.7],
            "sentiment": ["Positive", "Positive"],
        }
    )
    sid1 = save_session(long_name, "Demo", "q", df, db_path=db_path)
    sid2 = save_session(long_name, "Demo", "q", df, db_path=db_path)  # duplicate name allowed
    assert sid1 != sid2

    sessions = list_sessions(db_path)
    assert len(sessions) == 2
    assert len(sessions.iloc[0]["name"]) == MAX_SESSION_NAME_LENGTH

    # Cascade delete removes child rows in posts
    delete_session(sid1, db_path=db_path)
    with sqlite3.connect(str(db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM posts WHERE session_id = ?", (sid1,)).fetchone()[0]
    assert count == 0

    # Concurrent saves
    errors = []

    def worker(i: int):
        try:
            save_session(f"Thread {i}", "Demo", "q", df, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(list_sessions(db_path)) == 5

    # Corrupted DB file raises sqlite3.DatabaseError
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file")
    with pytest.raises(sqlite3.DatabaseError):
        list_sessions(corrupt_db)
