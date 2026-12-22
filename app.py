"""Thin Streamlit entry point for the Sentiment Pulse dashboard."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_QUERY
from fetcher import FetchState
from services import empty_scored_df, run_fetch_step, should_fetch
from ui.custom_csv import render_custom_csv_tab
from ui.dashboard import render_dashboard_content
from ui.evaluation import render_evaluation_tab
from ui.saved_runs import render_saved_runs_tab
from ui.sidebar import render_sidebar
from ui.theme import inject_styles


def _init_session_state() -> None:
    defaults = {
        "fetch_state": FetchState(),
        "posts_df": empty_scored_df(),
        "polling": False,
        "last_fetch_time": None,
        "fetch_log": [],
        "active_mode": "Demo",
        "active_query": DEFAULT_QUERY,
        "status_kind": "info",
        "status_message": "Ready. Click **Fetch once** or **Start** to load sample posts.",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_session() -> None:
    st.session_state.fetch_state = FetchState()
    st.session_state.posts_df = empty_scored_df()
    st.session_state.polling = False
    st.session_state.last_fetch_time = None
    st.session_state.fetch_log = []
    st.session_state.status_kind = "info"
    st.session_state.status_message = "Session reset. Budget and displayed posts cleared."


def _execute_fetch(mode: str, clean_query: str, session_limit: int, engine: str) -> None:
    outcome = run_fetch_step(
        mode=mode,
        query=clean_query,
        session_limit=session_limit,
        engine=engine,
        state=st.session_state.fetch_state,
        posts_df=st.session_state.posts_df,
        fetch_log=st.session_state.fetch_log,
    )
    st.session_state.posts_df = outcome["posts_df"]
    st.session_state.last_fetch_time = outcome["last_fetch_time"]
    st.session_state.status_kind = outcome["status_kind"]
    st.session_state.status_message = outcome["status_message"]
    if outcome["pause_polling"]:
        st.session_state.polling = False


def main() -> None:
    st.set_page_config(page_title="Real-Time Sentiment Dashboard", page_icon="📊", layout="wide")
    _init_session_state()
    inject_styles()
    ctrl = render_sidebar()
    mode, clean_query = ctrl["mode"], ctrl["clean_query"]
    session_limit, poll_interval = ctrl["session_limit"], ctrl["poll_interval"]
    sentiment_engine, alert_threshold = ctrl["sentiment_engine"], ctrl["alert_threshold"]

    # Mode change: clear displayed posts without resetting session count.
    if mode != st.session_state.active_mode:
        st.session_state.active_mode = mode
        st.session_state.posts_df = empty_scored_df()
        st.session_state.polling = False
        st.session_state.status_kind = "info"
        st.session_state.status_message = (
            f"Switched to {mode} mode. Displayed posts cleared (session count kept)."
        )

    # Query change in Live mode: clear displayed posts without resetting session count.
    if mode == "Live" and clean_query != st.session_state.active_query:
        st.session_state.active_query = clean_query
        st.session_state.posts_df = empty_scored_df()
        st.session_state.status_kind = "info"
        st.session_state.status_message = (
            "Query updated. Displayed posts cleared (session count kept)."
        )

    if ctrl["reset_clicked"]:
        _reset_session()
        st.rerun()
    elif ctrl["pause_clicked"]:
        st.session_state.polling = False
        st.session_state.status_kind = "info"
        st.session_state.status_message = "Auto-polling paused."
        st.rerun()
    elif ctrl["start_clicked"]:
        if mode == "Live" and not clean_query:
            st.session_state.polling = False
            st.session_state.status_kind = "error"
            st.session_state.status_message = "Search Query is required in Live mode before starting."
        else:
            st.session_state.polling = True
            st.rerun()
    elif ctrl["fetch_once_clicked"]:
        if mode == "Live" and not clean_query:
            st.session_state.status_kind = "error"
            st.session_state.status_message = "Search Query is required in Live mode before fetching."
        else:
            _execute_fetch(mode, clean_query, session_limit, sentiment_engine)

    tab_dash, tab_upload, tab_eval, tab_saved = st.tabs(
        ["Dashboard", "Custom CSV", "Evaluation", "Saved Runs"]
    )

    with tab_dash:
        if st.session_state.polling:
            @st.fragment(run_every=poll_interval)
            def _polling_panel() -> None:
                if should_fetch(st.session_state.last_fetch_time, poll_interval):
                    _execute_fetch(mode, clean_query, session_limit, sentiment_engine)
                render_dashboard_content(mode, session_limit, alert_threshold, engine=sentiment_engine)
                if not st.session_state.polling:
                    st.rerun()

            _polling_panel()
        else:
            render_dashboard_content(mode, session_limit, alert_threshold, engine=sentiment_engine)

    with tab_upload:
        render_custom_csv_tab(engine=sentiment_engine)

    with tab_eval:
        render_evaluation_tab()

    with tab_saved:
        render_saved_runs_tab(mode, clean_query)


if __name__ == "__main__":
    main()
