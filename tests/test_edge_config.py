"""Edge-case and boundary tests for config.py."""

from __future__ import annotations

import pytest

import config


@pytest.mark.parametrize(
    ("fetched", "limit", "expected_rem", "expected_can"),
    [
        (0, 0, 0, False),
        (0, -10, 0, False),
        (0, 9, 9, False),
        (0, 10, 10, True),
        (0, 11, 11, True),
        (0, 100, 100, True),
        (0, 500, 500, True),
        (120, 100, 0, False),
        (91, 100, 9, False),
        (90, 100, 10, True),
        (500, 500, 0, False),
    ],
)
def test_budget_boundaries(fetched, limit, expected_rem, expected_can):
    assert config.remaining_budget(fetched, limit) == expected_rem
    assert config.can_fetch_more(fetched, limit) is expected_can


@pytest.mark.parametrize(
    ("fetched", "limit", "req", "expected"),
    [
        (0, 100, 0, 10),
        (0, 100, 1, 10),
        (0, 100, 9, 10),
        (0, 100, 10, 10),
        (0, 100, 100, 100),
        (0, 100, 101, 100),
        (0, 200, 150, 100),
        (91, 100, 10, 0),
        (0, 9, 10, 0),
        (0, -5, 10, 0),
        (150, 100, 10, 0),
        (85, 100, 20, 15),
    ],
)
def test_compute_next_batch_size_matrix(fetched, limit, req, expected):
    assert config.compute_next_batch_size(fetched, limit, req) == expected


def test_budget_functions_reject_none_and_non_numeric():
    with pytest.raises((TypeError, ValueError)):
        config.remaining_budget(None, 100)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        config.compute_next_batch_size(0, "abc", 10)  # type: ignore[arg-type]


def test_token_handling_edge_cases(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert config.get_bearer_token() == ""
    assert config.is_live_mode() is False

    for blank in ("", "   ", "\t\n"):
        monkeypatch.setenv("X_BEARER_TOKEN", blank)
        assert config.get_bearer_token() == ""
        assert config.is_live_mode() is False

    long_token = "T" * 10000
    monkeypatch.setenv("X_BEARER_TOKEN", f"  {long_token}  ")
    assert config.get_bearer_token() == long_token
    result = config.is_live_mode()
    assert type(result) is bool
    assert result is True
