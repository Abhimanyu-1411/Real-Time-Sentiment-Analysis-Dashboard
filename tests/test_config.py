"""Unit tests for config.py and session-budget enforcement."""

import config


def test_default_poll_interval_is_30_seconds():
    assert config.DEFAULT_POLL_INTERVAL_SECONDS == 30


def test_get_bearer_token_strips_whitespace(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "  secret-token-123  ")
    assert config.get_bearer_token() == "secret-token-123"


def test_get_bearer_token_empty_when_unset(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert config.get_bearer_token() == ""


def test_is_live_mode_respects_token(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert config.is_live_mode() is False
    assert config.is_live_mode("") is False
    assert config.is_live_mode("   ") is False
    assert config.is_live_mode("abc123") is True


def test_remaining_budget_never_negative():
    assert config.remaining_budget(0, 100) == 100
    assert config.remaining_budget(40, 100) == 60
    assert config.remaining_budget(100, 100) == 0
    assert config.remaining_budget(120, 100) == 0


def test_can_fetch_more_stops_below_api_minimum():
    assert config.can_fetch_more(89, 100) is True   # remaining 11
    assert config.can_fetch_more(90, 100) is True   # remaining 10
    assert config.can_fetch_more(91, 100) is False  # remaining 9 < 10
    assert config.can_fetch_more(95, 100) is False  # remaining 5 < 10
    assert config.can_fetch_more(100, 100) is False # remaining 0


def test_compute_next_batch_size_boundaries():
    assert config.compute_next_batch_size(0, 100, 20) == 20
    assert config.compute_next_batch_size(85, 100, 20) == 15  # trimmed to remaining
    assert config.compute_next_batch_size(90, 100, 20) == 10  # exact minimum remaining
    assert config.compute_next_batch_size(91, 100, 20) == 0   # stop: remaining < 10
    assert config.compute_next_batch_size(100, 100, 10) == 0
    assert config.compute_next_batch_size(0, 200, 5) == 10    # clamped up to API min
    assert config.compute_next_batch_size(0, 200, 150) == 100 # clamped down to API max


def test_compute_next_batch_size_never_exceeds_cap():
    session_limit = 37
    fetched = 0
    batches = []
    while True:
        batch = config.compute_next_batch_size(fetched, session_limit, requested_batch_size=12)
        if batch == 0:
            break
        assert config.MIN_API_BATCH_SIZE <= batch <= config.MAX_API_BATCH_SIZE
        batches.append(batch)
        fetched += batch

    assert fetched <= session_limit
    assert config.remaining_budget(fetched, session_limit) < config.MIN_API_BATCH_SIZE
    assert batches == [12, 12, 12]
    assert fetched == 36
