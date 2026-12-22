"""Custom CSV upload tab with size, row, column, date, and text validation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analyzer import analyze_dataframe, resolve_engine
from services import MAX_UPLOAD_FILE_BYTES, MAX_UPLOAD_ROWS, validate_custom_csv


def render_custom_csv_tab(engine: str = "vader") -> None:
    st.subheader("Analyze a Custom CSV")
    st.caption(
        f"Upload any CSV containing `id`, `text`, and `created_at` columns "
        f"(max **{MAX_UPLOAD_FILE_BYTES // (1024 * 1024)} MB**, **{MAX_UPLOAD_ROWS:,} rows**). "
        "Any `true_label` column is ignored during prediction. This never uses your X API budget."
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is None:
        return

    file_size = getattr(uploaded, "size", 0) or 0
    if file_size > MAX_UPLOAD_FILE_BYTES:
        mb = MAX_UPLOAD_FILE_BYTES / (1024 * 1024)
        st.error(f"CSV file is too large (limit: {mb:.0f} MB).")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read CSV file: {exc}")
        return

    clean_df, error_msg = validate_custom_csv(raw_df, file_size_bytes=file_size)
    if error_msg is not None or clean_df is None:
        st.error(error_msg or "Invalid CSV file.")
        return

    st.caption(f"Preview: **{len(clean_df)}** valid rows ready to analyze.")
    st.dataframe(clean_df.head(5), use_container_width=True, hide_index=True)

    if st.button("Analyze & load into Dashboard"):
        active_engine, fallback_msg = resolve_engine(engine)
        scored = analyze_dataframe(clean_df, text_col="text", engine=active_engine)
        scored["created_at"] = pd.to_datetime(scored["created_at"], utc=True, errors="coerce")
        st.session_state.polling = False
        st.session_state.posts_df = (
            scored.drop_duplicates(subset=["id"], keep="last")
            .sort_values("created_at", ascending=True, na_position="last")
            .reset_index(drop=True)
        )
        if fallback_msg:
            st.session_state.status_kind = "warning"
            st.session_state.status_message = f"Loaded {len(st.session_state.posts_df)} post(s). {fallback_msg}"
        else:
            st.session_state.status_kind = "success"
            st.session_state.status_message = (
                f"Loaded and scored {len(st.session_state.posts_df)} post(s) with {active_engine.upper()}."
            )
        st.rerun()
