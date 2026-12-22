"""Dashboard tab rendering: pulse strip, trend chart, highlights, terms, aspects, feed, and log."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import NEGATIVE_THRESHOLD, POSITIVE_THRESHOLD
from fetcher import FetchState
from insights import compute_aspect_sentiment, compute_top_terms, wrap_tooltip_text
from services import sanitize_dataframe_for_csv
from ui.components import (
    render_header,
    render_highlights_rail,
    render_post_feed,
    render_pulse_strip,
    render_status_banner,
)
from ui.theme import SENTIMENT_COLORS, SENTIMENT_ORDER


def render_charts(df: pd.DataFrame, alert_threshold: int) -> None:
    left, right = st.columns([1.85, 1], gap="medium")

    with left:
        st.subheader("Score Over Time")
        trend_df = df.dropna(subset=["created_at"]).sort_values("created_at").copy()
        if trend_df.empty:
            st.info("No valid timestamps available to plot the trend chart.")
        else:
            trend_df["preview"] = trend_df["text"].apply(wrap_tooltip_text)
            trend_df["rolling_avg"] = trend_df["compound"].rolling(window=5, min_periods=1).mean()
            marker_colors = trend_df["sentiment"].map(SENTIMENT_COLORS).fillna(SENTIMENT_COLORS["Neutral"])

            trend_fig = go.Figure()
            trend_fig.add_trace(
                go.Scatter(
                    x=trend_df["created_at"],
                    y=trend_df["compound"],
                    name="Post score",
                    mode="lines+markers",
                    line=dict(color="#64748B", width=1.8),
                    fill="tozeroy",
                    fillcolor="rgba(13, 148, 136, 0.08)",
                    marker=dict(size=8, color=marker_colors, line=dict(width=1.4, color="#FFFFFF")),
                    customdata=trend_df[["sentiment", "preview"]].values,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> · %{y:+.3f}<br>"
                        "%{x|%Y-%m-%d %H:%M UTC}<br>"
                        "%{customdata[1]}<extra></extra>"
                    ),
                )
            )
            trend_fig.add_trace(
                go.Scatter(
                    x=trend_df["created_at"],
                    y=trend_df["rolling_avg"],
                    name="5-post avg",
                    mode="lines",
                    line=dict(color="#E05A47", width=2.2),
                    hovertemplate="5-post avg: <b>%{y:+.3f}</b><extra></extra>",
                )
            )
            trend_fig.add_hline(y=POSITIVE_THRESHOLD, line_dash="dash", line_color="#0D9488", line_width=1)
            trend_fig.add_hline(y=0.0, line_dash="dot", line_color="#94A3B8", line_width=1)
            trend_fig.add_hline(y=NEGATIVE_THRESHOLD, line_dash="dash", line_color="#E05A47", line_width=1)

            t_min, t_max = trend_df["created_at"].min(), trend_df["created_at"].max()
            pad = pd.Timedelta(minutes=1) if t_min == t_max else (t_max - t_min) * 0.05
            trend_fig.update_xaxes(range=[t_min - pad, t_max + pad], tickangle=-25, gridcolor="rgba(148,163,184,0.14)")
            trend_fig.update_yaxes(range=[-1.08, 1.08], gridcolor="rgba(148,163,184,0.18)")
            trend_fig.update_layout(
                height=330,
                margin=dict(l=18, r=18, t=30, b=18),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#57534E"),
                hoverlabel=dict(bgcolor="#1C1917", font_color="#FFFFFF", bordercolor="#1C1917"),
                xaxis_title="Post Time (UTC)",
                yaxis_title="Compound",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(trend_fig, use_container_width=True)

    with right:
        render_highlights_rail(df, alert_threshold)


def render_terms_and_aspects(df: pd.DataFrame) -> None:
    st.subheader("Distribution, Top Terms & Aspects")
    dist_col, pos_col, neg_col = st.columns(3, gap="medium")

    with dist_col:
        counts = df["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0).reset_index()
        counts.columns = ["Sentiment", "Count"]
        dist_fig = px.bar(
            counts, x="Sentiment", y="Count", color="Sentiment", title="Sentiment Distribution",
            color_discrete_map=SENTIMENT_COLORS, category_orders={"Sentiment": SENTIMENT_ORDER}, text="Count",
        )
        dist_fig.update_traces(textposition="outside", cliponaxis=False, textfont=dict(color="#1C1917", size=12))
        dist_fig.update_layout(
            showlegend=False, height=265, margin=dict(l=14, r=14, t=38, b=14),
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#57534E"),
            xaxis_title=None, yaxis_title="Count", yaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
        )
        st.plotly_chart(dist_fig, use_container_width=True)

    with pos_col:
        pos_terms = compute_top_terms(df, sentiment="Positive", top_n=7)
        if pos_terms.empty:
            st.info("No positive terms yet.")
        else:
            fig = px.bar(
                pos_terms.iloc[::-1], x="count", y="term", orientation="h",
                title="Top Positive Terms", color_discrete_sequence=[SENTIMENT_COLORS["Positive"]],
            )
            fig.update_layout(
                height=265, margin=dict(l=14, r=14, t=38, b=14),
                paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#57534E"),
                xaxis_title=None, yaxis_title=None, xaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with neg_col:
        neg_terms = compute_top_terms(df, sentiment="Negative", top_n=7)
        if neg_terms.empty:
            st.info("No negative terms yet.")
        else:
            fig = px.bar(
                neg_terms.iloc[::-1], x="count", y="term", orientation="h",
                title="Top Negative Terms", color_discrete_sequence=[SENTIMENT_COLORS["Negative"]],
            )
            fig.update_layout(
                height=265, margin=dict(l=14, r=14, t=38, b=14),
                paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#57534E"),
                xaxis_title=None, yaxis_title=None, xaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
            )
            st.plotly_chart(fig, use_container_width=True)

    aspects_df = compute_aspect_sentiment(df, text_col="text")
    if not aspects_df.empty:
        melted = aspects_df.melt(
            id_vars=["aspect", "mentions"],
            value_vars=["positive", "neutral", "negative"],
            var_name="Sentiment", value_name="Count",
        )
        melted["Sentiment"] = melted["Sentiment"].str.title()
        fig = px.bar(
            melted, x="Count", y="aspect", color="Sentiment", orientation="h",
            title="Sentiment by Aspect", color_discrete_map=SENTIMENT_COLORS,
            category_orders={"Sentiment": SENTIMENT_ORDER},
        )
        fig.update_layout(
            height=290, barmode="stack", margin=dict(l=14, r=14, t=54, b=18),
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#57534E"),
            xaxis_title=None, yaxis_title=None,
            legend=dict(title=None, orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
        )
        st.plotly_chart(fig, use_container_width=True)


def render_latest_posts(df: pd.DataFrame) -> None:
    st.subheader("Latest Posts")
    selected_sentiments = st.multiselect(
        "Filter by sentiment", options=SENTIMENT_ORDER, default=SENTIMENT_ORDER, placeholder="Choose sentiments",
    )
    search_col, toggle_col = st.columns([3.5, 1.5], vertical_alignment="bottom")
    with search_col:
        text_filter = st.text_input("Filter displayed text", value="", placeholder="Search loaded posts...")
    with toggle_col:
        show_table = st.toggle("Show table & CSV export", value=False)

    filtered = df[df["sentiment"].isin(selected_sentiments)] if selected_sentiments else df.iloc[0:0]
    if text_filter.strip():
        filtered = filtered[
            filtered["text"].astype(str).str.contains(text_filter.strip(), case=False, na=False, regex=False)
        ]

    if filtered.empty:
        st.info("No loaded posts match the current filter.")
        return

    ordered = filtered.sort_values("created_at", ascending=False, na_position="last").copy()
    if "engine" not in ordered.columns:
        ordered["engine"] = "vader"

    if show_table:
        export_df = sanitize_dataframe_for_csv(
            ordered[["id", "created_at", "sentiment", "compound", "engine", "text", "source"]]
        )
        st.download_button(
            "Export CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="sentiment_posts.csv",
            mime="text/csv",
        )
        table_df = ordered[["created_at", "sentiment", "compound", "engine", "text", "source", "id"]].copy()
        table_df["compound"] = table_df["compound"].astype(float)
        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "created_at": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm"),
                "sentiment": st.column_config.TextColumn("Sentiment"),
                "compound": st.column_config.NumberColumn("Score", format="%+.3f"),
                "engine": st.column_config.TextColumn("Engine"),
                "text": st.column_config.TextColumn("Post Text", width="large"),
                "source": st.column_config.TextColumn("Source"),
                "id": st.column_config.TextColumn("ID"),
            },
        )
    else:
        render_post_feed(ordered.head(30))


def render_fetch_log(fetch_log: list[dict]) -> None:
    with st.expander("Session Fetch Log", expanded=False):
        if not fetch_log:
            st.caption("No fetches recorded in this session yet.")
            return
        st.dataframe(pd.DataFrame(fetch_log), use_container_width=True, hide_index=True)


def render_dashboard_content(
    mode: str,
    session_limit: int,
    alert_threshold: int,
    engine: str = "vader",
) -> None:
    state: FetchState = st.session_state.fetch_state
    df: pd.DataFrame = st.session_state.posts_df

    render_header(mode, polling=st.session_state.polling, engine=engine)
    if mode == "Demo":
        st.caption("Showing sample social media posts from `data/sample_posts.csv` (not live X posts).")

    render_status_banner(st.session_state.status_kind, st.session_state.status_message)
    render_pulse_strip(df, state.fetched_count, session_limit, alert_threshold)

    if df.empty:
        st.markdown(
            """
            <div class="empty-card">
                <h4>No posts loaded yet</h4>
                <p>Click <strong>Fetch once</strong> in the sidebar to inspect one batch, or <strong>Start</strong> to auto-poll.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_fetch_log(st.session_state.fetch_log)
        return

    st.divider()
    render_charts(df, alert_threshold)
    st.divider()
    render_terms_and_aspects(df)
    st.divider()
    render_latest_posts(df)
    render_fetch_log(st.session_state.fetch_log)
