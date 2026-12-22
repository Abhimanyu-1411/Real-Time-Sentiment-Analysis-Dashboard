"""Sidebar controls for mode, query, quota, polling, engine, and alert threshold."""

from __future__ import annotations

from typing import Any

import streamlit as st

from analyzer import ROBERTA_INSTALL_MESSAGE, is_roberta_available
from config import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_SESSION_LIMIT,
    MAX_QUERY_LENGTH,
    MIN_API_BATCH_SIZE,
    is_live_mode,
)
from services import MIN_POLL_INTERVAL_SECONDS


def render_sidebar() -> dict[str, Any]:
    """Render sidebar widgets and return their values and button click flags."""
    token_available = is_live_mode()
    polling = st.session_state.polling

    with st.sidebar:
        st.header("Controls")

        mode = st.radio(
            "Data Mode",
            options=["Demo", "Live"],
            index=0,  # Default to Demo even when a token exists.
            horizontal=True,
            disabled=not token_available,
            help=(
                "Live mode requires X_BEARER_TOKEN in your .env file."
                if not token_available
                else "Choose between sample CSV replay and live X API v2 polling."
            ),
        )
        if not token_available:
            st.caption("Live mode disabled: no `X_BEARER_TOKEN` found in `.env`.")

        query = st.text_input(
            "Search Query",
            value=st.session_state.active_query,
            max_chars=MAX_QUERY_LENGTH,
            disabled=(mode == "Demo"),
            placeholder="e.g. (AI OR ChatGPT) -is:retweet lang:en",
            help=(
                "Disabled in Demo mode because posts are replayed from sample data."
                if mode == "Demo"
                else "Required in Live mode. Enter an X API v2 recent search query."
            ),
        )
        if mode == "Live" and not query.strip():
            st.caption(":red[Search Query is required in Live mode.]")

        session_limit = int(
            st.number_input(
                "Session Post Limit",
                min_value=MIN_API_BATCH_SIZE,
                max_value=500,
                value=DEFAULT_SESSION_LIMIT,
                step=10,
            )
        )

        poll_interval = int(
            st.number_input(
                "Poll Interval (seconds)",
                min_value=MIN_POLL_INTERVAL_SECONDS,
                max_value=300,
                value=DEFAULT_POLL_INTERVAL_SECONDS,
                step=5,
            )
        )

        sentiment_engine = st.selectbox(
            "Sentiment Engine",
            options=["vader", "roberta"],
            index=0,
            format_func=lambda e: "VADER (default)" if e == "vader" else "RoBERTa (optional)",
            help="Changing the engine only affects newly fetched posts.",
        )
        if sentiment_engine == "roberta" and not is_roberta_available():
            st.warning(ROBERTA_INSTALL_MESSAGE)

        alert_threshold = int(
            st.slider(
                "Negative Alert Threshold (%)",
                min_value=10,
                max_value=100,
                value=40,
                step=5,
                help="Shows a warning banner when negative posts reach this percentage.",
            )
        )

        st.divider()

        col_a, col_b = st.columns(2)
        start_clicked = col_a.button("Start", use_container_width=True, disabled=polling)
        pause_clicked = col_b.button("Pause", use_container_width=True, disabled=not polling)

        col_c, col_d = st.columns(2)
        fetch_once_clicked = col_c.button("Fetch once", use_container_width=True, disabled=polling)
        reset_clicked = col_d.button("Reset", use_container_width=True)

    return {
        "mode": mode,
        "query": query,
        "clean_query": query.strip(),
        "session_limit": session_limit,
        "poll_interval": poll_interval,
        "sentiment_engine": sentiment_engine,
        "alert_threshold": alert_threshold,
        "start_clicked": start_clicked,
        "pause_clicked": pause_clicked,
        "fetch_once_clicked": fetch_once_clicked,
        "reset_clicked": reset_clicked,
    }
