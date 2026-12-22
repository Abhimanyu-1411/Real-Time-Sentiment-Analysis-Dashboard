"""Unit tests for fetcher.py using mocked Tweepy clients and demo CSV replay."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
import tweepy

from fetcher import (
    POST_COLUMNS,
    FetchState,
    create_tweepy_client,
    fetch_demo_batch,
    fetch_live_batch,
    fetch_next_batch,
)


def _make_tweet(tweet_id: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=tweet_id,
        text=text,
        created_at=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
    )


def _make_response(tweets: list[SimpleNamespace] | None, newest_id: str | None = None) -> SimpleNamespace:
    meta = {"newest_id": newest_id} if newest_id is not None else {}
    return SimpleNamespace(data=tweets, meta=meta)


def _make_http_exception(status_code: int, message: str = "error", cls=tweepy.HTTPException):
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = message.encode("utf-8")
    resp.reason = message
    return cls(resp)


def test_create_tweepy_client_disables_wait_on_rate_limit(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(tweepy, "Client", fake_client)
    create_tweepy_client("my-token")
    assert captured["bearer_token"] == "my-token"
    assert captured["wait_on_rate_limit"] is False


def test_live_fetch_schema_and_since_id_tracking():
    client = MagicMock()
    client.search_recent_tweets.side_effect = [
        _make_response(
            [_make_tweet("200", "Great camera!"), _make_tweet("199", "Solid screen.")],
            newest_id="200",
        ),
        _make_response(
            [_make_tweet("205", "Fast charging!")],
            newest_id="205",
        ),
    ]
    state = FetchState()

    r1 = fetch_live_batch("smartphone", session_limit=50, state=state, client=client, bearer_token="tok")
    assert r1.status == "ok"
    assert tuple(r1.df.columns) == POST_COLUMNS
    assert "true_label" not in r1.df.columns
    assert r1.df["source"].unique().tolist() == ["live"]
    assert r1.fetched_count == 2
    assert r1.since_id == "200"

    first_call = client.search_recent_tweets.call_args_list[0].kwargs
    assert first_call["query"] == "smartphone"
    assert first_call["max_results"] == 10
    assert first_call["tweet_fields"] == ["created_at"]
    assert "since_id" not in first_call

    r2 = fetch_live_batch("smartphone", session_limit=50, state=state, client=client, bearer_token="tok")
    assert r2.status == "ok"
    assert r2.fetched_count == 3
    assert r2.since_id == "205"

    second_call = client.search_recent_tweets.call_args_list[1].kwargs
    assert second_call["since_id"] == "200"
    assert client.search_recent_tweets.call_count == 2  # one request per poll, no pagination


def test_live_fetch_resets_since_id_on_query_change_but_keeps_count():
    client = MagicMock()
    client.search_recent_tweets.side_effect = [
        _make_response([_make_tweet("300", "First query post")], newest_id="300"),
        _make_response([_make_tweet("150", "Second query post")], newest_id="150"),
    ]
    state = FetchState()

    r1 = fetch_live_batch("phone A", session_limit=50, state=state, client=client, bearer_token="tok")
    assert r1.since_id == "300"
    assert r1.fetched_count == 1

    r2 = fetch_live_batch("phone B", session_limit=50, state=state, client=client, bearer_token="tok")
    second_call = client.search_recent_tweets.call_args_list[1].kwargs
    assert "since_id" not in second_call  # reset because query changed
    assert r2.since_id == "150"
    assert r2.fetched_count == 2  # session count preserved!


def test_live_fetch_stops_when_remaining_budget_below_10():
    client = MagicMock()
    state = FetchState(fetched_count=91)

    res = fetch_live_batch("smartphone", session_limit=100, state=state, client=client, bearer_token="tok")
    assert res.status == "budget_reached"
    assert res.df.empty
    assert tuple(res.df.columns) == POST_COLUMNS
    assert client.search_recent_tweets.call_count == 0


def test_live_fetch_empty_results():
    client = MagicMock()
    client.search_recent_tweets.return_value = _make_response(None)
    state = FetchState(since_id="100", last_query="smartphone")

    res = fetch_live_batch("smartphone", session_limit=50, state=state, client=client, bearer_token="tok")
    assert res.status == "empty"
    assert res.df.empty
    assert res.error is None
    assert state.since_id == "100"
    assert state.fetched_count == 0


@pytest.mark.parametrize(
    ("exc", "expected_snippet"),
    [
        (_make_http_exception(401, "Unauthorized", tweepy.Unauthorized), "401"),
        (_make_http_exception(429, "Too Many Requests", tweepy.TooManyRequests), "rate limit"),
        (_make_http_exception(400, "Bad Request", tweepy.BadRequest), "query"),
        (_make_http_exception(402, "Credits depleted", tweepy.HTTPException), "credits"),
        (_make_http_exception(403, "Credits usage limit", tweepy.Forbidden), "credits"),
        (requests.ConnectionError("dns failure"), "Network failure"),
    ],
)
def test_live_fetch_error_messages_never_leak_token(exc, expected_snippet):
    secret = "SUPER_SECRET_BEARER_TOKEN_XYZ"
    client = MagicMock()
    client.search_recent_tweets.side_effect = exc
    state = FetchState()

    res = fetch_live_batch("smartphone", session_limit=50, state=state, client=client, bearer_token=secret)
    assert res.status == "error"
    assert res.error is not None
    assert expected_snippet.lower() in res.error.lower()
    assert secret not in res.error
    assert secret not in res.message
    assert tuple(res.df.columns) == POST_COLUMNS


def test_demo_fetch_replays_csv_without_true_label_and_stops_cleanly(tmp_path):
    csv_file = tmp_path / "mini.csv"
    pd.DataFrame(
        {
            "id": list(range(1, 16)),
            "text": [f"Post {i}" for i in range(1, 16)],
            "created_at": [f"2026-12-20T09:{i:02d}:00Z" for i in range(1, 16)],
            "true_label": ["Positive"] * 15,
        }
    ).to_csv(csv_file, index=False)

    state = FetchState()

    r1 = fetch_demo_batch(session_limit=50, state=state, csv_path=csv_file, requested_batch_size=10)
    assert r1.status == "ok"
    assert len(r1.df) == 10
    assert tuple(r1.df.columns) == POST_COLUMNS
    assert "true_label" not in r1.df.columns
    assert r1.df["source"].unique().tolist() == ["demo"]
    assert state.cursor == 10
    assert state.demo_done is False

    r2 = fetch_demo_batch(session_limit=50, state=state, csv_path=csv_file, requested_batch_size=10)
    assert r2.status == "ok"
    assert len(r2.df) == 5
    assert state.cursor == 15
    assert state.demo_done is True

    r3 = fetch_demo_batch(session_limit=50, state=state, csv_path=csv_file, requested_batch_size=10)
    assert r3.status == "end_of_demo"
    assert r3.df.empty
    assert tuple(r3.df.columns) == POST_COLUMNS


def test_demo_fetch_respects_session_budget_cap():
    state = FetchState(fetched_count=92)
    res = fetch_demo_batch(session_limit=100, state=state)
    assert res.status == "budget_reached"
    assert res.df.empty
    assert state.cursor == 0


def test_fetch_next_batch_falls_back_to_demo_when_no_token(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    state = FetchState()
    res = fetch_next_batch(query="smartphone", session_limit=50, state=state, bearer_token="")
    assert res.status == "ok"
    assert res.source == "demo"
    assert tuple(res.df.columns) == POST_COLUMNS
    assert "true_label" not in res.df.columns
