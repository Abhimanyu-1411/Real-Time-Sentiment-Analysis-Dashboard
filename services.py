"""Non-UI polling, CSV validation, and session-state service helpers."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from analyzer import analyze_dataframe, resolve_engine
from config import DEFAULT_BATCH_SIZE, remaining_budget
import fetcher
from fetcher import FetchState

SCORED_COLUMNS = (
    "id",
    "text",
    "created_at",
    "source",
    "cleaned_text",
    "pos",
    "neu",
    "neg",
    "compound",
    "sentiment",
    "engine",
)

MIN_POLL_INTERVAL_SECONDS = 15
POLL_TIMING_TOLERANCE_SECONDS = 1.0
MAX_UPLOAD_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_UPLOAD_ROWS = 5000


def empty_scored_df() -> pd.DataFrame:
    """Return an empty scored posts DataFrame with UTC datetime ``created_at``."""
    df = pd.DataFrame(columns=list(SCORED_COLUMNS))
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


def should_fetch(
    last_fetch_time: float | None,
    interval_seconds: int,
    now: float | None = None,
) -> bool:
    """Allow fetching when elapsed >= max(15, interval_seconds) minus ~1s timing tolerance."""
    if last_fetch_time is None:
        return True
    current = time.monotonic() if now is None else now
    required_wait = max(MIN_POLL_INTERVAL_SECONDS, int(interval_seconds)) - POLL_TIMING_TOLERANCE_SECONDS
    return (current - last_fetch_time) >= required_wait


def build_fetch_log_entry(
    mode: str,
    status: str,
    batch_count: int,
    fetched_count: int,
    session_limit: int,
    message: str,
) -> dict[str, Any]:
    """Create a single fetch-history record for the Session Fetch Log."""
    return {
        "time_utc": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        "mode": mode,
        "status": status,
        "batch": batch_count,
        "usage": f"{fetched_count}/{session_limit}",
        "remaining": remaining_budget(fetched_count, session_limit),
        "message": message,
    }


def merge_scored_posts(existing_df: pd.DataFrame, scored_df: pd.DataFrame) -> pd.DataFrame:
    """Concatenate, deduplicate by ``id``, and sort chronologically."""
    scored = scored_df.copy()
    scored["id"] = scored["id"].astype(str)
    scored["created_at"] = pd.to_datetime(scored["created_at"], utc=True, errors="coerce")
    combined = scored if existing_df.empty else pd.concat([existing_df, scored], ignore_index=True)
    return (
        combined.drop_duplicates(subset=["id"], keep="last")
        .sort_values("created_at", ascending=True, na_position="last")
        .reset_index(drop=True)
    )


def run_fetch_step(
    mode: str,
    query: str,
    session_limit: int,
    engine: str,
    state: FetchState,
    posts_df: pd.DataFrame,
    fetch_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fetch one batch, score with the selected engine, and return updated state fields."""
    last_fetch_time = time.monotonic()

    if mode == "Demo":
        result = fetcher.fetch_demo_batch(
            session_limit=session_limit,
            state=state,
            requested_batch_size=DEFAULT_BATCH_SIZE,
        )
    else:
        result = fetcher.fetch_live_batch(
            query=query,
            session_limit=session_limit,
            state=state,
            requested_batch_size=DEFAULT_BATCH_SIZE,
        )

    fetch_log.insert(
        0,
        build_fetch_log_entry(
            mode=mode,
            status=result.status,
            batch_count=result.batch_count,
            fetched_count=result.fetched_count,
            session_limit=session_limit,
            message=result.message,
        ),
    )

    if result.status == "ok" and not result.df.empty:
        active_engine, fallback_msg = resolve_engine(engine)
        scored = analyze_dataframe(result.df, text_col="text", engine=active_engine)
        updated_df = merge_scored_posts(posts_df, scored)
        if fallback_msg:
            status_kind = "warning"
            status_message = f"{result.message} ({fallback_msg})"
        else:
            status_kind = "success"
            status_message = f"{result.message} Scored with {active_engine.upper()}."
        return {
            "posts_df": updated_df,
            "last_fetch_time": last_fetch_time,
            "pause_polling": False,
            "status_kind": status_kind,
            "status_message": status_message,
        }

    if result.status == "empty":
        return {
            "posts_df": posts_df,
            "last_fetch_time": last_fetch_time,
            "pause_polling": False,
            "status_kind": "info",
            "status_message": result.message,
        }

    return {
        "posts_df": posts_df,
        "last_fetch_time": last_fetch_time,
        "pause_polling": True,
        "status_kind": "error" if result.status == "error" else "warning",
        "status_message": result.message,
    }


def validate_custom_csv(
    raw_df: pd.DataFrame,
    file_size_bytes: int = 0,
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate an uploaded CSV before scoring. Returns ``(clean_df, error_message)``."""
    if file_size_bytes > MAX_UPLOAD_FILE_BYTES:
        mb = MAX_UPLOAD_FILE_BYTES / (1024 * 1024)
        return None, f"CSV file is too large (limit: {mb:.0f} MB)."

    required = {"id", "text", "created_at"}
    missing = required - set(raw_df.columns)
    if missing:
        return None, f"CSV is missing required column(s): {sorted(missing)}."

    if raw_df.empty:
        return None, "CSV contains no rows."

    if len(raw_df) > MAX_UPLOAD_ROWS:
        return None, f"CSV has {len(raw_df):,} rows (limit: {MAX_UPLOAD_ROWS:,} rows)."

    parsed_dates = pd.to_datetime(raw_df["created_at"], utc=True, format="mixed", errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    if bad_dates > 0:
        return None, f"CSV contains {bad_dates} row(s) with invalid or missing 'created_at' timestamps."

    text_series = raw_df["text"].fillna("").astype(str).str.strip()
    empty_texts = int((text_series == "").sum())
    if empty_texts > 0:
        return None, f"CSV contains {empty_texts} row(s) with empty 'text'."

    clean_df = pd.DataFrame(
        {
            "id": raw_df["id"].astype(str).reset_index(drop=True),
            "text": text_series.reset_index(drop=True),
            "created_at": parsed_dates.reset_index(drop=True),
            "source": "upload",
        }
    )
    return clean_df, None


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def neutralize_csv_formula(value: Any) -> Any:
    """Prefix text cells that start with spreadsheet formula characters with an apostrophe."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` safe to export as CSV without formula injection."""
    sanitized = df.copy()
    for col in sanitized.columns:
        if pd.api.types.is_string_dtype(sanitized[col]) or sanitized[col].dtype == object:
            sanitized[col] = sanitized[col].map(neutralize_csv_formula)
    return sanitized
