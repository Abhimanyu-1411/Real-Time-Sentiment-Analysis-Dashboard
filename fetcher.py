"""Data ingestion for X API v2 live polling and sample CSV demo replay.

Both modes return the exact same schema: ``id``, ``text``, ``created_at``, ``source``.
Ground-truth columns such as ``true_label`` are never passed through.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import tweepy

from config import (
    DEFAULT_BATCH_SIZE,
    MAX_QUERY_LENGTH,
    MIN_API_BATCH_SIZE,
    REQUEST_TIMEOUT_SECONDS,
    SAMPLE_CSV_PATH,
    compute_next_batch_size,
    get_bearer_token,
    is_live_mode,
)

POST_COLUMNS = ("id", "text", "created_at", "source")


@dataclass
class FetchState:
    """Tracks session quota, live ``since_id`` cursor, and demo CSV position."""

    fetched_count: int = 0
    since_id: str | None = None
    cursor: int = 0
    last_query: str | None = None
    demo_done: bool = False


@dataclass
class FetchResult:
    """Standardized result returned by both live and demo fetchers."""

    df: pd.DataFrame
    fetched_count: int
    batch_count: int
    since_id: str | None
    cursor: int
    query: str | None
    source: str
    status: str  # "ok" | "empty" | "budget_reached" | "end_of_demo" | "error"
    message: str
    error: str | None = None


def _empty_posts_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(POST_COLUMNS))


def _sanitize_text(text: str, token: str = "") -> str:
    if token and token in text:
        return text.replace(token, "[REDACTED]")
    return text


def _extract_status_code(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None)


def _format_api_error(exc: Exception, token: str = "") -> str:
    """Translate Tweepy and network exceptions into clear, secret-free messages."""
    status_code = _extract_status_code(exc)

    if isinstance(exc, tweepy.Unauthorized) or status_code == 401:
        return "Invalid X API bearer token (HTTP 401). Check X_BEARER_TOKEN in your .env file."

    if isinstance(exc, tweepy.TooManyRequests) or status_code == 429:
        return "X API rate limit reached (HTTP 429). Please wait before polling again."

    if isinstance(exc, tweepy.BadRequest) or status_code == 400:
        return "Invalid search query (HTTP 400). Check your query syntax and X API operators."

    if status_code == 402:
        return "X API credits exhausted (HTTP 402). Check your developer account credits or switch to Demo Mode."

    if isinstance(exc, tweepy.Forbidden) or status_code == 403:
        raw = str(exc).lower()
        if "credit" in raw or "billing" in raw or "usage" in raw:
            return "X API credits exhausted or quota blocked (HTTP 403). Check your developer account."
        return "X API access denied (HTTP 403). Your token may lack credits or Recent Search permissions."

    if isinstance(exc, tweepy.HTTPException):
        code_text = f" (HTTP {status_code})" if status_code else ""
        return _sanitize_text(f"X API request failed{code_text}. Please try again.", token)

    if isinstance(exc, (requests.RequestException, ConnectionError, TimeoutError, OSError)):
        return "Network failure while connecting to the X API. Check your internet connection and try again."

    return _sanitize_text("Unexpected error while fetching posts from the X API.", token)


def _compute_newest_id(data: list[Any], response_meta: dict[str, Any] | None) -> str | None:
    if isinstance(response_meta, dict) and response_meta.get("newest_id"):
        return str(response_meta["newest_id"])

    ids = [str(tweet.id) for tweet in data if getattr(tweet, "id", None) is not None]
    if not ids:
        return None

    if all(item.isdigit() for item in ids):
        return str(max(int(item) for item in ids))
    return ids[0]


def create_tweepy_client(bearer_token: str) -> tweepy.Client:
    """Create a Tweepy v2 client that never sleeps on rate limits and applies a request timeout."""
    client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=False)
    session = getattr(client, "session", None)
    if session is not None and hasattr(session, "request"):
        original_request = session.request

        def _request_with_timeout(method, url, **kwargs):
            kwargs.setdefault("timeout", REQUEST_TIMEOUT_SECONDS)
            return original_request(method, url, **kwargs)

        session.request = _request_with_timeout
    return client


def fetch_live_batch(
    query: str,
    session_limit: int,
    state: FetchState,
    client: Any | None = None,
    bearer_token: str | None = None,
    requested_batch_size: int = DEFAULT_BATCH_SIZE,
) -> FetchResult:
    """Fetch a single batch of recent posts from X API v2 without pagination."""
    clean_query = (query or "").strip()
    token = get_bearer_token() if bearer_token is None else bearer_token.strip()

    if client is None and not token:
        msg = "Missing X API bearer token. Set X_BEARER_TOKEN in your .env file or use Demo Mode."
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=clean_query,
            source="live",
            status="error",
            message=msg,
            error=msg,
        )

    if not clean_query:
        msg = "Search query cannot be empty."
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=clean_query,
            source="live",
            status="error",
            message=msg,
            error=msg,
        )

    if len(clean_query) > MAX_QUERY_LENGTH:
        msg = f"Search query is too long ({len(clean_query)} chars; max {MAX_QUERY_LENGTH})."
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=clean_query[:MAX_QUERY_LENGTH],
            source="live",
            status="error",
            message=msg,
            error=msg,
        )

    batch_size = compute_next_batch_size(state.fetched_count, session_limit, requested_batch_size)
    if batch_size == 0:
        msg = (
            f"Session limit reached ({state.fetched_count}/{session_limit} posts). "
            f"Fetching stops when fewer than {MIN_API_BATCH_SIZE} posts remain in budget."
        )
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=clean_query,
            source="live",
            status="budget_reached",
            message=msg,
        )

    # Reset since_id when the query changes, without resetting fetched_count.
    if state.last_query is not None and state.last_query != clean_query:
        state.since_id = None
    state.last_query = clean_query

    request_kwargs: dict[str, Any] = {
        "query": clean_query,
        "max_results": batch_size,
        "tweet_fields": ["created_at"],
    }
    if state.since_id:
        request_kwargs["since_id"] = state.since_id

    active_client = client if client is not None else create_tweepy_client(token)

    try:
        response = active_client.search_recent_tweets(**request_kwargs)
    except Exception as exc:  # noqa: BLE001 - mapped to clear user-facing messages
        error_msg = _format_api_error(exc, token)
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=clean_query,
            source="live",
            status="error",
            message=error_msg,
            error=error_msg,
        )

    data = getattr(response, "data", None) or []
    if not data:
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=clean_query,
            source="live",
            status="empty",
            message="No new posts found for this query.",
        )

    rows = [
        {
            "id": str(tweet.id),
            "text": tweet.text,
            "created_at": getattr(tweet, "created_at", None),
            "source": "live",
        }
        for tweet in data
    ]
    df = pd.DataFrame(rows, columns=list(POST_COLUMNS))

    newest_id = _compute_newest_id(data, getattr(response, "meta", None))
    if newest_id:
        state.since_id = newest_id
    state.fetched_count += len(df)

    return FetchResult(
        df=df,
        fetched_count=state.fetched_count,
        batch_count=len(df),
        since_id=state.since_id,
        cursor=state.cursor,
        query=clean_query,
        source="live",
        status="ok",
        message=f"Fetched {len(df)} new post(s) from X API v2.",
    )


def fetch_demo_batch(
    session_limit: int,
    state: FetchState,
    csv_path: Path = SAMPLE_CSV_PATH,
    requested_batch_size: int = DEFAULT_BATCH_SIZE,
) -> FetchResult:
    """Replay the sample CSV in batches using ``state.cursor``, stopping cleanly at the end."""
    batch_size = compute_next_batch_size(state.fetched_count, session_limit, requested_batch_size)
    if batch_size == 0:
        msg = (
            f"Session limit reached ({state.fetched_count}/{session_limit} posts). "
            f"Fetching stops when fewer than {MIN_API_BATCH_SIZE} posts remain in budget."
        )
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=state.last_query,
            source="demo",
            status="budget_reached",
            message=msg,
        )

    try:
        raw_df = pd.read_csv(csv_path)
    except FileNotFoundError:
        msg = f"Sample CSV file not found at '{csv_path}'."
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=state.last_query,
            source="demo",
            status="error",
            message=msg,
            error=msg,
        )

    required = {"id", "text", "created_at"}
    missing = required - set(raw_df.columns)
    if missing:
        msg = f"Sample CSV is missing required column(s): {sorted(missing)}."
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=state.last_query,
            source="demo",
            status="error",
            message=msg,
            error=msg,
        )

    if state.cursor >= len(raw_df):
        state.demo_done = True
        return FetchResult(
            df=_empty_posts_df(),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=state.last_query,
            source="demo",
            status="end_of_demo",
            message="Reached the end of the sample CSV dataset.",
        )

    chunk = raw_df.iloc[state.cursor : state.cursor + batch_size].copy()
    # Explicitly select only the shared schema columns (never pass true_label through).
    df = pd.DataFrame(
        {
            "id": chunk["id"].astype(str).values,
            "text": chunk["text"].values,
            "created_at": chunk["created_at"].values,
            "source": "demo",
        },
        columns=list(POST_COLUMNS),
    )

    state.cursor += len(df)
    state.fetched_count += len(df)
    if state.cursor >= len(raw_df):
        state.demo_done = True

    return FetchResult(
        df=df,
        fetched_count=state.fetched_count,
        batch_count=len(df),
        since_id=state.since_id,
        cursor=state.cursor,
        query=state.last_query,
        source="demo",
        status="ok",
        message=f"Replayed {len(df)} sample post(s) from CSV ({state.cursor}/{len(raw_df)}).",
    )


def fetch_next_batch(
    query: str,
    session_limit: int,
    state: FetchState,
    bearer_token: str | None = None,
    client: Any | None = None,
    csv_path: Path = SAMPLE_CSV_PATH,
    requested_batch_size: int = DEFAULT_BATCH_SIZE,
) -> FetchResult:
    """Fetch the next batch using live X API mode if configured, else demo CSV mode."""
    if client is not None or is_live_mode(bearer_token):
        return fetch_live_batch(
            query=query,
            session_limit=session_limit,
            state=state,
            client=client,
            bearer_token=bearer_token,
            requested_batch_size=requested_batch_size,
        )
    return fetch_demo_batch(
        session_limit=session_limit,
        state=state,
        csv_path=csv_path,
        requested_batch_size=requested_batch_size,
    )
