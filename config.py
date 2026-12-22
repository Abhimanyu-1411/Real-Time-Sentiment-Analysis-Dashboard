"""Configuration and session-budget helpers for the sentiment dashboard."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from .env if present (does not override already-set env vars).
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = BASE_DIR / "data" / "sample_posts.csv"

# Search and polling defaults
DEFAULT_QUERY = "(AI OR ChatGPT) -is:retweet lang:en"
MAX_QUERY_LENGTH = 512
DEFAULT_POLL_INTERVAL_SECONDS = 30
REQUEST_TIMEOUT_SECONDS = 15

# X API v2 recent search requires max_results in [10, 100]
MIN_API_BATCH_SIZE = 10
MAX_API_BATCH_SIZE = 100
DEFAULT_BATCH_SIZE = 10

# Default cap on total posts fetched per session to control API cost
DEFAULT_SESSION_LIMIT = 100

# Standard VADER compound score thresholds
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


def get_bearer_token() -> str:
    """Return the X API bearer token from the environment, or an empty string."""
    return os.getenv("X_BEARER_TOKEN", "").strip()


def is_live_mode(token: str | None = None) -> bool:
    """Return True when a non-empty bearer token is available for live API calls."""
    resolved = get_bearer_token() if token is None else token.strip()
    return bool(resolved)


def remaining_budget(fetched_count: int, session_limit: int) -> int:
    """Return remaining posts allowed in the current session (never negative)."""
    return max(0, int(session_limit) - int(fetched_count))


def can_fetch_more(fetched_count: int, session_limit: int) -> bool:
    """Return True only if at least MIN_API_BATCH_SIZE (10) posts remain in budget."""
    return remaining_budget(fetched_count, session_limit) >= MIN_API_BATCH_SIZE


def compute_next_batch_size(
    fetched_count: int,
    session_limit: int,
    requested_batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Compute the next safe batch size respecting API bounds and the session cap.

    Returns 0 when the remaining session budget is below MIN_API_BATCH_SIZE (10),
    so fetching stops cleanly without issuing invalid requests or exceeding the cap.
    """
    remaining = remaining_budget(fetched_count, session_limit)
    if remaining < MIN_API_BATCH_SIZE:
        return 0

    clamped_request = max(MIN_API_BATCH_SIZE, min(int(requested_batch_size), MAX_API_BATCH_SIZE))
    return min(clamped_request, remaining)
