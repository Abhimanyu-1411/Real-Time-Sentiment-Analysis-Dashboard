"""Shared UI components: HTML escaping, editorial header, pulse strip, highlights, and post feed."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import resolve_engine
from config import MIN_API_BATCH_SIZE, NEGATIVE_THRESHOLD, POSITIVE_THRESHOLD, remaining_budget
from insights import compute_aspect_sentiment, wrap_tooltip_text
from ui.theme import SENTIMENT_COLORS, SENTIMENT_TINTS


def escape_html(value: object) -> str:
    """Escape dynamic text before inserting into HTML markup."""
    return html.escape(str(value), quote=True)


def render_header(mode: str, polling: bool, engine: str = "vader") -> None:
    mode_text = "Demo · Sample CSV" if mode == "Demo" else "Live · X API v2"
    poll_text = "Auto-polling ON" if polling else "Auto-polling OFF"
    poll_cls = "meta-pill meta-pill-live" if polling else "meta-pill"
    active_engine, _ = resolve_engine(engine)
    engine_text = f"Engine · {'RoBERTa' if active_engine == 'roberta' else 'VADER'}"
    subtitle = "Real-time VADER sentiment analytics for social media posts"
    if mode == "Demo":
        subtitle += " (demo data: sample posts)"
    st.markdown(
        f"""
        <div class="editorial-header">
            <div>
                <h1 class="editorial-title">Sentiment Pulse</h1>
                <p class="editorial-sub">{escape_html(subtitle)}</p>
            </div>
            <div class="meta-line">
                <span class="meta-pill">{escape_html(mode_text)}</span>
                <span class="meta-pill">{escape_html(engine_text)}</span>
                <span class="{poll_cls}">{escape_html(poll_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_banner(status_kind: str, message: str) -> None:
    if not message:
        return
    if status_kind == "error":
        st.error(message)
    elif status_kind == "warning":
        st.warning(message)
    elif status_kind == "success":
        st.success(message)
    else:
        st.info(message)


def render_pulse_strip(
    df: pd.DataFrame,
    fetched_count: int,
    session_limit: int,
    alert_threshold: int,
) -> None:
    """Full-width sentiment tick strip with totals and average score beside it."""
    total = len(df)
    if total == 0:
        pos_cnt = neu_cnt = neg_cnt = 0
        pos_pct = neu_pct = neg_pct = avg_compound = 0.0
    else:
        counts = df["sentiment"].value_counts()
        pos_cnt = int(counts.get("Positive", 0))
        neu_cnt = int(counts.get("Neutral", 0))
        neg_cnt = int(counts.get("Negative", 0))
        pos_pct = (pos_cnt / total) * 100
        neu_pct = (neu_cnt / total) * 100
        neg_pct = (neg_cnt / total) * 100
        avg_compound = float(df["compound"].mean())

    if total > 0 and neg_pct >= alert_threshold:
        st.warning(
            f"Negative sentiment alert: **{neg_pct:.1f}%** of displayed posts are negative "
            f"(threshold: **{alert_threshold}%**)."
        )

    strip_col, stats_col = st.columns([3.1, 1.1], gap="medium")

    with strip_col:
        recent = df.dropna(subset=["created_at"]).sort_values("created_at").tail(60).copy()
        fig = go.Figure()
        if recent.empty:
            fig.add_annotation(
                text="Sentiment pulse ticks appear here once posts load",
                xref="paper", yref="paper", x=0.5, y=0.5,
                showarrow=False, font=dict(color="#94A3B8", size=13),
            )
        else:
            # Signed thin vertical ticks: small minimum height so neutral ticks remain visible.
            y_vals = []
            for score in recent["compound"].astype(float):
                if abs(score) < 0.14:
                    y_vals.append(0.14 if score >= 0 else -0.14)
                else:
                    y_vals.append(score)
            colors = recent["sentiment"].map(SENTIMENT_COLORS).fillna(SENTIMENT_COLORS["Neutral"]).tolist()
            previews = recent["text"].apply(wrap_tooltip_text).tolist()
            x_idx = list(range(len(recent)))
            time_labels = recent["created_at"].dt.strftime("%H:%M UTC").tolist()
            fig.add_trace(
                go.Bar(
                    x=x_idx,
                    y=y_vals,
                    width=0.52,
                    marker_color=colors,
                    marker_line_width=0,
                    customdata=list(zip(recent["sentiment"].tolist(), recent["compound"].tolist(), time_labels, previews)),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> · %{customdata[1]:+.3f}<br>"
                        "%{customdata[2]}<br>%{customdata[3]}<extra></extra>"
                    ),
                )
            )
        fig.add_hline(y=0, line_color="#CBC5B9", line_width=1)
        fig.update_layout(
            height=158,
            margin=dict(l=12, r=12, t=22, b=14),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            showlegend=False,
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title=None),
            yaxis=dict(range=[-1.08, 1.08], showticklabels=False, showgrid=False, zeroline=False, title=None),
            hoverlabel=dict(bgcolor="#1C1917", font_color="#FFFFFF", bordercolor="#1C1917"),
            title=dict(text="Pulse Strip (oldest → newest)", x=0.01, font=dict(size=12, color="#57534E")),
        )
        st.plotly_chart(fig, use_container_width=True)

    with stats_col:
        avg_cls = (
            "pulse-teal" if avg_compound >= POSITIVE_THRESHOLD
            else "pulse-coral" if avg_compound <= NEGATIVE_THRESHOLD
            else "pulse-grey"
        )
        st.markdown(
            f"""
            <div class="pulse-summary">
                <div class="pulse-row"><span class="pulse-label">Total</span><span class="pulse-num">{total}</span></div>
                <div class="pulse-row"><span class="pulse-label">Positive</span><span class="pulse-num pulse-teal">{pos_cnt} ({pos_pct:.0f}%)</span></div>
                <div class="pulse-row"><span class="pulse-label">Neutral</span><span class="pulse-num pulse-grey">{neu_cnt} ({neu_pct:.0f}%)</span></div>
                <div class="pulse-row"><span class="pulse-label">Negative</span><span class="pulse-num pulse-coral">{neg_cnt} ({neg_pct:.0f}%)</span></div>
                <div class="pulse-row"><span class="pulse-label">Avg Score</span><span class="pulse-num {avg_cls}">{avg_compound:+.3f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    remaining = remaining_budget(fetched_count, session_limit)
    pct_used = min(100, int((fetched_count / session_limit) * 100)) if session_limit > 0 else 100
    st.markdown(
        f"""
        <div class="budget-wrap">
            <div class="budget-meta">
                <span>Session budget: <strong>{fetched_count} / {session_limit}</strong> posts ({pct_used}%)</span>
                <span><strong>{remaining}</strong> remaining · stops below {MIN_API_BATCH_SIZE}</span>
            </div>
            <div class="budget-track">
                <div class="budget-fill" style="width: {pct_used}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_highlights_rail(df: pd.DataFrame, alert_threshold: int) -> None:
    st.subheader("Highlights")
    total = len(df)
    counts = df["sentiment"].value_counts()
    neg_pct = (counts.get("Negative", 0) / total) * 100 if total else 0.0

    aspects_df = compute_aspect_sentiment(df, text_col="text")
    if not aspects_df.empty:
        top_asp = aspects_df.iloc[0]
        asp_title = f"Top Aspect: {top_asp['aspect']}"
        asp_desc = f"{int(top_asp['mentions'])} mentions · avg {float(top_asp['avg_compound']):+.2f}"
    else:
        asp_title = "Top Aspect"
        asp_desc = "No matching aspects detected yet."

    best_row = df.sort_values("compound", ascending=False).iloc[0]
    worst_row = df.sort_values("compound", ascending=True).iloc[0]
    best_raw = str(best_row["text"])
    worst_raw = str(worst_row["text"])
    best_snip = escape_html(best_raw[:82] + ("…" if len(best_raw) > 82 else ""))
    worst_snip = escape_html(worst_raw[:82] + ("…" if len(worst_raw) > 82 else ""))

    alert_sentiment = "Negative" if neg_pct >= alert_threshold else "Positive"
    alert_title = "Alert Active" if neg_pct >= alert_threshold else "Within Threshold"
    alert_desc = escape_html(f"Negative share is {neg_pct:.1f}% (limit: {alert_threshold}%).")

    st.markdown(
        f"""
        <div class="feed-card">
            <div class="feed-icon" style="background: #F1F5F9; color: #334155;">↗</div>
            <div>
                <p class="feed-title">{escape_html(asp_title)}</p>
                <p class="feed-desc">{escape_html(asp_desc)}</p>
            </div>
        </div>
        <div class="feed-card">
            <div class="feed-icon" style="background: {SENTIMENT_TINTS[alert_sentiment]}; color: {SENTIMENT_COLORS[alert_sentiment]};">!</div>
            <div>
                <p class="feed-title">{escape_html(alert_title)}</p>
                <p class="feed-desc">{alert_desc}</p>
            </div>
        </div>
        <div class="feed-card">
            <div class="feed-icon" style="background: {SENTIMENT_TINTS['Positive']}; color: {SENTIMENT_COLORS['Positive']};">+</div>
            <div>
                <p class="feed-title">Top Positive ({float(best_row['compound']):+.2f})</p>
                <p class="feed-desc">{best_snip}</p>
            </div>
        </div>
        <div class="feed-card">
            <div class="feed-icon" style="background: {SENTIMENT_TINTS['Negative']}; color: {SENTIMENT_COLORS['Negative']};">−</div>
            <div>
                <p class="feed-title">Top Negative ({float(worst_row['compound']):+.2f})</p>
                <p class="feed-desc">{worst_snip}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_post_feed(df: pd.DataFrame) -> None:
    """Render posts as an editorial sentiment feed with coloured left edge and escaped text."""
    cards = []
    for _, row in df.iterrows():
        sentiment = str(row.get("sentiment", "Neutral"))
        edge = SENTIMENT_COLORS.get(sentiment, SENTIMENT_COLORS["Neutral"])
        score = float(row.get("compound", 0.0))
        engine = escape_html(row.get("engine", "vader"))
        ts_val = row.get("created_at")
        ts_str = ts_val.strftime("%Y-%m-%d %H:%M UTC") if hasattr(ts_val, "strftime") and pd.notna(ts_val) else "—"
        safe_text = escape_html(row.get("text", ""))
        cards.append(
            f"""
            <div class="post-feed-item" style="--edge: {edge};">
                <div class="post-feed-meta">
                    <span class="post-feed-label">{escape_html(sentiment)}</span>
                    <span>{score:+.3f}</span>
                    <span>{escape_html(ts_str)}</span>
                    <span>{engine}</span>
                </div>
                <p class="post-feed-text">{safe_text}</p>
            </div>
            """
        )
    st.markdown("\n".join(cards), unsafe_allow_html=True)
