"""Edge-case tests for fetcher.py (HTTP errors, malformed responses, demo CSV quirks)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
import tweepy

from fetcher import (
    POST_COLUMNS,
    FetchState,
    _compute_newest_id,
    _format_api_error,
    create_tweepy_client,
    fetch_demo_batch,
    fetch_live_batch,
)


def _http_exc(status_code: int, body: str = "err", cls=tweepy.HTTPException):
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = body.encode("utf-8")
    resp.reason = body
    return cls(resp)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_http_exc(400, "bad query", tweepy.BadRequest), "400"),
        (_http_exc(401, "unauth", tweepy.Unauthorized), "401"),
        (_http_exc(402, "no credits", tweepy.HTTPException), "402"),
        (_http_exc(403, "forbidden", tweepy.Forbidden), "403"),
        (_http_exc(403, "billing credit exhausted", tweepy.Forbidden), "credits"),
        (_http_exc(429, "rate", tweepy.TooManyRequests), "429"),
        (_http_exc(500, "server error", tweepy.HTTPException), "500"),
        (requests.Timeout("timed out"), "network"),
        (ConnectionResetError("reset by peer"), "network"),
        (requests.ConnectionError("dns failure"), "network"),
        (RuntimeError("boom FAKE_TOK"), "unexpected"),
    ],
)
def test_format_api_error_all_paths_and_redaction(exc, expected):
    msg = _format_api_error(exc, token="FAKE_TOK")
    assert expected in msg.lower()
    assert "FAKE_TOK" not in msg


def test_create_tweepy_client_sets_default_timeout(monkeypatch):
    captured = {}

    class FakeSession:
        def request(self, method, url, **kwargs):
            captured.update(kwargs)
            return "ok"

    fake_client = SimpleNamespace(session=FakeSession())
    monkeypatch.setattr(tweepy, "Client", lambda **kwargs: fake_client)

    client = create_tweepy_client("tok")
    assert client.session.request("GET", "https://api.x.com/2/tweets/search/recent") == "ok"
    assert captured["timeout"] == 15


def test_live_fetch_malformed_responses_and_missing_fields():
    state = FetchState()
    client = MagicMock()

    # None response
    client.search_recent_tweets.return_value = None
    assert fetch_live_batch("ai", 50, state, client=client, bearer_token="tok").status == "empty"

    # Missing data attribute
    client.search_recent_tweets.return_value = SimpleNamespace(meta={})
    assert fetch_live_batch("ai", 50, state, client=client, bearer_token="tok").status == "empty"

    # Tweets missing created_at, duplicate IDs, None/empty text
    t1 = SimpleNamespace(id="abc", text=None)
    t2 = SimpleNamespace(id="abc", text="")
    client.search_recent_tweets.return_value = SimpleNamespace(data=[t1, t2], meta={})
    res = fetch_live_batch("ai", 50, state, client=client, bearer_token="tok")
    assert res.status == "ok"
    assert tuple(res.df.columns) == POST_COLUMNS
    assert "true_label" not in res.df.columns
    assert res.since_id == "abc"


def test_compute_newest_id_numeric_and_non_numeric():
    assert _compute_newest_id([], None) is None
    assert _compute_newest_id([SimpleNamespace(id=None)], {}) is None
    assert _compute_newest_id([SimpleNamespace(id="10"), SimpleNamespace(id="25")], {}) == "25"
    assert _compute_newest_id([SimpleNamespace(id="x1"), SimpleNamespace(id="x2")], {}) == "x1"


def test_demo_fetch_missing_empty_missing_cols_bom_and_cursor_beyond_end(tmp_path):
    state = FetchState()

    # Missing CSV
    res = fetch_demo_batch(50, state, csv_path=tmp_path / "missing.csv")
    assert res.status == "error" and "not found" in res.error.lower()

    # Missing required columns
    bad_cols = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1]}).to_csv(bad_cols, index=False)
    res = fetch_demo_batch(50, state, csv_path=bad_cols)
    assert res.status == "error" and "missing required column" in res.error.lower()

    # Empty CSV with valid header
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["id", "text", "created_at", "true_label"]).to_csv(empty_csv, index=False)
    res = fetch_demo_batch(50, state, csv_path=empty_csv)
    assert res.status == "end_of_demo"

    # BOM, extra columns, true_label, duplicate IDs, bad date
    bom_csv = tmp_path / "bom.csv"
    pd.DataFrame(
        {
            "id": ["1", "1", "2"],
            "text": ["Hi", "Dup", "Bye"],
            "created_at": ["2026-12-20T09:00:00Z", "bad-date", "2026-12-20T09:05:00Z"],
            "true_label": ["Positive", "Neutral", "Negative"],
            "extra_col": ["x", "y", "z"],
        }
    ).to_csv(bom_csv, index=False, encoding="utf-8-sig")

    state2 = FetchState()
    r1 = fetch_demo_batch(50, state2, csv_path=bom_csv, requested_batch_size=10)
    assert r1.status == "ok"
    assert len(r1.df) == 3
    assert tuple(r1.df.columns) == POST_COLUMNS
    assert "true_label" not in r1.df.columns
    assert "extra_col" not in r1.df.columns
    assert state2.demo_done is True

    # Cursor beyond end
    state2.cursor = 999
    r2 = fetch_demo_batch(50, state2, csv_path=bom_csv)
    assert r2.status == "end_of_demo"
