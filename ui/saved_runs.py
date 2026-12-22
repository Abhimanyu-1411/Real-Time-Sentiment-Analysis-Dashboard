"""Saved Runs tab for SQLite session snapshots."""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

import storage


def render_saved_runs_tab(mode: str, query: str) -> None:
    st.subheader("Saved Sessions (SQLite)")
    st.caption(
        "Persist snapshots locally in `data/sentiment_history.db` so you can reload past runs without API calls."
    )

    save_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
    default_name = f"{mode} · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"
    with save_col:
        session_name = st.text_input(
            "Session name",
            value=default_name,
            max_chars=storage.MAX_SESSION_NAME_LENGTH,
        )
    with btn_col:
        save_disabled = st.session_state.posts_df.empty
        save_clicked = st.button("Save current run", use_container_width=True, disabled=save_disabled)

    if save_clicked:
        sid = storage.save_session(
            session_name,
            mode,
            query if mode == "Live" else "sample_csv",
            st.session_state.posts_df,
        )
        st.success(f"Saved session #{sid}: **{session_name}**.")

    sessions_df = storage.list_sessions()
    if sessions_df.empty:
        st.info("No saved runs yet. Fetch some posts on the Dashboard tab and click **Save current run**.")
        return

    st.dataframe(sessions_df, use_container_width=True, hide_index=True)

    options = {
        int(row["session_id"]): f"#{int(row['session_id'])} · {row['name']} ({int(row['post_count'])} posts)"
        for _, row in sessions_df.iterrows()
    }
    selected_id = st.selectbox(
        "Select a saved session",
        options=list(options.keys()),
        format_func=lambda k: options[k],
    )

    c1, c2 = st.columns(2)
    if c1.button("Load into Dashboard", use_container_width=True):
        loaded = storage.load_session_posts(selected_id)
        st.session_state.polling = False
        st.session_state.posts_df = loaded
        st.session_state.status_kind = "success"
        st.session_state.status_message = f"Loaded {len(loaded)} post(s) from saved session #{selected_id}."
        st.rerun()

    if c2.button("Delete saved run", use_container_width=True):
        storage.delete_session(selected_id)
        st.warning(f"Deleted saved session #{selected_id}.")
        st.rerun()
