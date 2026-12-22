"""Streamlit AppTest suite for polling throttling, button states, and auto-stop."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from fetcher import POST_COLUMNS, FetchResult

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _make_result(
    ids: list[str],
    state,
    status: str = "ok",
    message: str = "Fetched batch",
    source: str = "demo",
) -> FetchResult:
    if status != "ok":
        return FetchResult(
            df=pd.DataFrame(columns=list(POST_COLUMNS)),
            fetched_count=state.fetched_count,
            batch_count=0,
            since_id=state.since_id,
            cursor=state.cursor,
            query=state.last_query,
            source=source,
            status=status,
            message=message,
            error=message if status == "error" else None,
        )

    rows = [
        {
            "id": item_id,
            "text": f"Great smartphone review #{item_id}!",
            "created_at": f"2026-12-20T10:{i:02d}:00Z",
            "source": source,
        }
        for i, item_id in enumerate(ids)
    ]
    state.fetched_count += len(rows)
    state.cursor += len(rows)
    return FetchResult(
        df=pd.DataFrame(rows, columns=list(POST_COLUMNS)),
        fetched_count=state.fetched_count,
        batch_count=len(rows),
        since_id=state.since_id,
        cursor=state.cursor,
        query=state.last_query,
        source=source,
        status="ok",
        message=message,
    )


def _get_button(at: AppTest, label: str):
    return next(btn for btn in at.button if btn.label == label)


def test_initial_state_polling_off_and_fetch_once_enabled():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=10)

    assert not at.exception
    assert at.session_state["polling"] is False
    assert at.session_state["last_fetch_time"] is None
    assert _get_button(at, "Start").disabled is False
    assert _get_button(at, "Pause").disabled is True
    assert _get_button(at, "Fetch once").disabled is False


def test_start_fetches_immediately_disables_fetch_once_and_throttles_reruns():
    calls = []

    def fake_demo_batch(session_limit, state, requested_batch_size=10):
        calls.append(1)
        return _make_result([f"{len(calls)}-{i}" for i in range(10)], state)

    with patch("fetcher.fetch_demo_batch", side_effect=fake_demo_batch):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)

        # Click Start -> fetches immediately
        _get_button(at, "Start").click().run(timeout=10)
        assert at.session_state["polling"] is True
        assert _get_button(at, "Fetch once").disabled is True
        assert len(calls) == 1
        assert len(at.session_state["posts_df"]) == 10

        # Reruns / widget changes within the interval must NOT trigger extra fetches
        interval_input = next(ni for ni in at.number_input if ni.label == "Poll Interval (seconds)")
        interval_input.set_value(20).run(timeout=10)
        assert len(calls) == 1

        # Once interval elapses, next run fetches again
        at.session_state["last_fetch_time"] = time.monotonic() - 25
        at.run(timeout=10)
        assert len(calls) == 2
        assert len(at.session_state["posts_df"]) == 20


def test_pause_then_start_does_not_bypass_15s_minimum():
    calls = []

    def fake_demo_batch(session_limit, state, requested_batch_size=10):
        calls.append(1)
        return _make_result([f"{len(calls)}-{i}" for i in range(10)], state)

    with patch("fetcher.fetch_demo_batch", side_effect=fake_demo_batch):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)

        _get_button(at, "Start").click().run(timeout=10)
        assert len(calls) == 1

        # Pause immediately
        _get_button(at, "Pause").click().run(timeout=10)
        assert at.session_state["polling"] is False
        assert _get_button(at, "Fetch once").disabled is False

        # Start again immediately (well under 15s) -> must NOT fetch a second time
        _get_button(at, "Start").click().run(timeout=10)
        assert at.session_state["polling"] is True
        assert len(calls) == 1


def test_auto_stop_on_end_of_demo_keeps_message_visible():
    def fake_demo_batch(session_limit, state, requested_batch_size=10):
        return _make_result(
            [],
            state,
            status="end_of_demo",
            message="Reached the end of the sample CSV dataset.",
        )

    with patch("fetcher.fetch_demo_batch", side_effect=fake_demo_batch):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)

        _get_button(at, "Start").click().run(timeout=10)
        assert at.session_state["polling"] is False
        assert _get_button(at, "Fetch once").disabled is False
        assert "end of the sample csv" in at.session_state["status_message"].lower()
        assert any("end of the sample csv" in w.value.lower() for w in at.warning)


def test_reset_clears_last_fetch_time_so_next_start_fetches_immediately():
    calls = []

    def fake_demo_batch(session_limit, state, requested_batch_size=10):
        calls.append(1)
        return _make_result([f"{len(calls)}-{i}" for i in range(10)], state)

    with patch("fetcher.fetch_demo_batch", side_effect=fake_demo_batch):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)

        _get_button(at, "Fetch once").click().run(timeout=10)
        assert len(calls) == 1
        assert at.session_state["last_fetch_time"] is not None

        _get_button(at, "Reset").click().run(timeout=10)
        assert at.session_state["last_fetch_time"] is None
        assert at.session_state["posts_df"].empty

        _get_button(at, "Start").click().run(timeout=10)
        assert len(calls) == 2


def test_should_fetch_allows_early_poll_tolerance_and_blocks_early_rerun():
    calls = []

    def fake_demo_batch(session_limit, state, requested_batch_size=10):
        calls.append(1)
        return _make_result([f"{len(calls)}-{i}" for i in range(10)], state)

    with patch("fetcher.fetch_demo_batch", side_effect=fake_demo_batch):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)

        interval_input = next(ni for ni in at.number_input if ni.label == "Poll Interval (seconds)")
        interval_input.set_value(20).run(timeout=10)

        # Click Start -> fetches immediately (call 1)
        _get_button(at, "Start").click().run(timeout=10)
        assert len(calls) == 1

        # Rerun at 2s elapsed -> must NOT fetch
        at.session_state["last_fetch_time"] = time.monotonic() - 2.0
        at.run(timeout=10)
        assert len(calls) == 1

        # Poll firing at interval - 0.5s (19.5s) -> MUST still fetch (call 2)
        at.session_state["last_fetch_time"] = time.monotonic() - (20.0 - 0.5)
        at.run(timeout=10)
        assert len(calls) == 2


def test_evaluation_tab_shows_friendly_message_when_transformers_missing():
    with patch("analyzer.is_roberta_available", return_value=False):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)
        assert not at.exception
        assert any("requirements-roberta.txt" in info.value for info in at.info)


def test_sentiment_engine_selector_affects_only_new_posts():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=10)
    assert not at.exception

    # Fetch first batch with default VADER
    _get_button(at, "Fetch once").click().run(timeout=10)
    assert set(at.session_state["posts_df"]["engine"].unique()) == {"vader"}

    # Switch to mocked RoBERTa; existing rows must remain tagged "vader"
    engine_select = next(sb for sb in at.selectbox if sb.label == "Sentiment Engine")
    with (
        patch("analyzer.is_roberta_available", return_value=True),
        patch(
            "analyzer.get_roberta_pipeline",
            return_value=lambda texts, truncation=True: [{"label": "positive", "score": 0.91} for _ in texts],
        ),
    ):
        engine_select.set_value("roberta").run(timeout=10)
        assert set(at.session_state["posts_df"]["engine"].unique()) == {"vader"}

        _get_button(at, "Fetch once").click().run(timeout=10)
        engines = at.session_state["posts_df"]["engine"].value_counts().to_dict()
        assert engines == {"vader": 10, "roberta": 10}


def test_validate_custom_csv_limits_and_error_messages():
    from services import MAX_UPLOAD_FILE_BYTES, MAX_UPLOAD_ROWS, validate_custom_csv

    # Oversized file
    df_ok = pd.DataFrame(
        {"id": ["1"], "text": ["Great phone!"], "created_at": ["2026-12-20T09:00:00Z"]}
    )
    _, err = validate_custom_csv(df_ok, file_size_bytes=MAX_UPLOAD_FILE_BYTES + 1)
    assert err is not None and "too large" in err.lower()

    # Missing column
    _, err = validate_custom_csv(pd.DataFrame({"id": ["1"], "text": ["Hi"]}))
    assert err is not None and "missing required column" in err.lower()

    # Too many rows
    df_big = pd.DataFrame(
        {
            "id": [str(i) for i in range(MAX_UPLOAD_ROWS + 1)],
            "text": ["ok"] * (MAX_UPLOAD_ROWS + 1),
            "created_at": ["2026-12-20T09:00:00Z"] * (MAX_UPLOAD_ROWS + 1),
        }
    )
    _, err = validate_custom_csv(df_big)
    assert err is not None and "limit" in err.lower()

    # Bad dates
    df_bad_date = pd.DataFrame(
        {"id": ["1"], "text": ["Nice"], "created_at": ["not-a-date"]}
    )
    _, err = validate_custom_csv(df_bad_date)
    assert err is not None and "invalid or missing 'created_at'" in err.lower()

    # Empty text
    df_empty_text = pd.DataFrame(
        {"id": ["1"], "text": ["   "], "created_at": ["2026-12-20T09:00:00Z"]}
    )
    _, err = validate_custom_csv(df_empty_text)
    assert err is not None and "empty 'text'" in err.lower()

    # Valid CSV ignores true_label
    df_valid = pd.DataFrame(
        {
            "id": ["1"],
            "text": ["Awesome screen!"],
            "created_at": ["2026-12-20T09:00:00Z"],
            "true_label": ["Positive"],
        }
    )
    clean_df, err = validate_custom_csv(df_valid, file_size_bytes=120)
    assert err is None
    assert clean_df is not None
    assert list(clean_df.columns) == ["id", "text", "created_at", "source"]
    assert "true_label" not in clean_df.columns


def test_reloading_saved_run_does_not_change_fetched_count_or_budget():
    saved_df = pd.DataFrame(
        {
            "id": ["901", "902"],
            "text": ["Saved positive!", "Saved negative!"],
            "created_at": pd.to_datetime(["2026-12-20T09:00:00Z", "2026-12-20T09:05:00Z"], utc=True),
            "source": ["saved", "saved"],
            "pos": [0.8, 0.0],
            "neu": [0.2, 0.2],
            "neg": [0.0, 0.8],
            "compound": [0.7, -0.7],
            "sentiment": ["Positive", "Negative"],
        }
    )
    sessions_meta = pd.DataFrame(
        {
            "session_id": [7],
            "name": ["Old Run"],
            "mode": ["Demo"],
            "query": ["sample_csv"],
            "post_count": [2],
            "avg_compound": [0.0],
            "saved_at": ["2026-12-20T10:00:00+00:00"],
        }
    )

    with (
        patch("storage.list_sessions", return_value=sessions_meta),
        patch("storage.load_session_posts", return_value=saved_df),
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)
        at.session_state["fetch_state"].fetched_count = 20
        at.run(timeout=10)

        _get_button(at, "Load into Dashboard").click().run(timeout=10)
        assert not at.exception
        assert len(at.session_state["posts_df"]) == 2
        assert at.session_state["fetch_state"].fetched_count == 20


def test_highlights_rail_escapes_html_and_script_tags():
    xss_posts = pd.DataFrame(
        {
            "id": ["x1", "x2", "x3"],
            "text": [
                "Amazing camera <script>alert(1)</script>!",
                'Terrible battery <img src=x onerror=alert(1)> " onclick="alert(1)"',
                "Average <b>bold</b> post.",
            ],
            "created_at": pd.to_datetime(
                ["2026-12-20T09:00:00Z", "2026-12-20T09:05:00Z", "2026-12-20T09:10:00Z"],
                utc=True,
            ),
            "source": ["demo", "demo", "demo"],
            "cleaned_text": [
                "Amazing camera <script>alert(1)</script>!",
                'Terrible battery <img src=x onerror=alert(1)> " onclick="alert(1)"',
                "Average <b>bold</b> post.",
            ],
            "pos": [0.6, 0.0, 0.0],
            "neu": [0.4, 0.4, 1.0],
            "neg": [0.0, 0.6, 0.0],
            "compound": [0.62, -0.58, 0.0],
            "sentiment": ["Positive", "Negative", "Neutral"],
        }
    )

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=10)
    at.session_state["posts_df"] = xss_posts
    at.run(timeout=10)

    assert not at.exception
    html_blocks = "\n".join(md.value for md in at.markdown)
    assert "<script>alert(1)</script>" not in html_blocks
    assert "<img src=x onerror=alert(1)>" not in html_blocks
    assert '" onclick="alert(1)"' not in html_blocks
    assert "<b>bold</b>" not in html_blocks
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_blocks
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_blocks
    assert "&quot; onclick=&quot;alert(1)&quot;" in html_blocks
    assert "&lt;b&gt;bold&lt;/b&gt;" in html_blocks


def test_csv_export_neutralizes_formula_injection():
    from services import neutralize_csv_formula, sanitize_dataframe_for_csv

    assert neutralize_csv_formula("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert neutralize_csv_formula("=SUM(A1)") == "'=SUM(A1)"
    assert neutralize_csv_formula("+1+1") == "'+1+1"
    assert neutralize_csv_formula("-2+3") == "'-2+3"
    assert neutralize_csv_formula("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert neutralize_csv_formula("Normal post") == "Normal post"

    df = pd.DataFrame(
        {
            "text": ["=SUM(A1)", "safe post"],
            "compound": [-0.5, 0.5],
            "pos": [0.0, 0.7],
            "neu": [0.5, 0.3],
            "neg": [0.5, 0.0],
        }
    )
    safe_df = sanitize_dataframe_for_csv(df)
    assert safe_df["text"].tolist() == ["'=SUM(A1)", "safe post"]
    for col in ("compound", "pos", "neu", "neg"):
        assert pd.api.types.is_numeric_dtype(safe_df[col])
    assert safe_df["compound"].tolist() == [-0.5, 0.5]
    assert safe_df["neg"].tolist() == [0.5, 0.0]


def test_live_query_length_limit_rejected():
    from config import MAX_QUERY_LENGTH
    from fetcher import FetchState, fetch_live_batch

    state = FetchState()
    res = fetch_live_batch("a" * (MAX_QUERY_LENGTH + 1), session_limit=50, state=state, bearer_token="FAKE_TEST_TOKEN")
    assert res.status == "error"
    assert "too long" in (res.error or "").lower()


def test_topic_neutral_hero_subtitle_shows_demo_note_only_in_demo():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=10)
    assert not at.exception
    html_blocks = "\n".join(md.value for md in at.markdown)
    assert "Real-time VADER sentiment analytics for social media posts (demo data: sample posts)" in html_blocks




