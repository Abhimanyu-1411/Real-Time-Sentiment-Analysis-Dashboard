"""Sentiment-specific editorial theme: teal / stone grey / warm coral palette & typography."""

from __future__ import annotations

import streamlit as st

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]
SENTIMENT_COLORS = {
    "Positive": "#0D9488",  # cool teal
    "Neutral": "#94A3B8",   # soft grey
    "Negative": "#E05A47",  # warm coral
}
SENTIMENT_TINTS = {
    "Positive": "#E6F6F4",
    "Neutral": "#F1F5F9",
    "Negative": "#FDECE9",
}


def inject_styles() -> None:
    """Inject editorial sentiment theme with Google Fonts and responsive layout."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, .stApp {
            background: #FAF9F6;
            color: #1C1917;
            font-family: 'DM Sans', system-ui, -apple-system, sans-serif;
        }
        [data-testid="stSidebar"] {
            background: #F4F2EC;
            border-right: 1px solid #E6E2DB;
        }
        .block-container {
            padding-top: 3.2rem;
            padding-bottom: 2.5rem;
        }
        h1, h2, h3, .editorial-title {
            font-family: 'Fraunces', Georgia, serif !important;
            color: #1C1917;
            letter-spacing: -0.02em;
        }
        .editorial-header {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.75rem;
            padding-bottom: 0.85rem;
            border-bottom: 1px solid #E6E2DB;
            margin-bottom: 0.85rem;
        }
        .editorial-title {
            font-size: 2rem;
            font-weight: 700;
            line-height: 1.1;
            margin: 0;
        }
        .editorial-sub {
            font-size: 0.92rem;
            color: #57534E;
            margin: 0.25rem 0 0 0;
        }
        .meta-line {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
            font-size: 0.76rem;
            font-weight: 600;
            color: #57534E;
        }
        .meta-pill {
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            border: 1px solid #E2DDD4;
            background: #FFFFFF;
            white-space: nowrap;
        }
        .meta-pill-live {
            color: #0F766E;
            border-color: #99DDD5;
            background: #E6F6F4;
        }
        .pulse-summary {
            background: #FFFFFF;
            border: 1px solid #E6E2DB;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
        }
        .pulse-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            font-size: 0.86rem;
            border-bottom: 1px solid #F2EFE9;
            padding-bottom: 0.3rem;
        }
        .pulse-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .pulse-label { color: #57534E; font-weight: 500; }
        .pulse-num {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-weight: 600;
            color: #1C1917;
        }
        .pulse-teal { color: #0D9488; }
        .pulse-grey { color: #64748B; }
        .pulse-coral { color: #E05A47; }
        .budget-wrap {
            margin: 0.4rem 0 0.75rem 0;
        }
        .budget-meta {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            font-size: 0.79rem;
            color: #57534E;
            margin-bottom: 0.3rem;
            font-family: 'DM Sans', system-ui, sans-serif;
        }
        .budget-track {
            width: 100%;
            height: 6px;
            border-radius: 999px;
            background: #E6E2DB;
            overflow: hidden;
        }
        .budget-fill {
            height: 100%;
            border-radius: 999px;
            background: #0D9488;
            transition: width 0.25s ease;
        }
        .feed-card {
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            background: #FFFFFF;
            border: 1px solid #E6E2DB;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
        }
        .feed-icon {
            width: 30px;
            height: 30px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.9rem;
            flex-shrink: 0;
            font-weight: 700;
        }
        .feed-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: #1C1917;
            margin: 0 0 0.14rem 0;
        }
        .feed-desc {
            font-size: 0.79rem;
            color: #57534E;
            line-height: 1.38;
            margin: 0;
        }
        .post-feed-item {
            background: #FFFFFF;
            border: 1px solid #E6E2DB;
            border-left: 4px solid var(--edge, #94A3B8);
            border-radius: 8px;
            padding: 0.72rem 0.95rem;
            margin-bottom: 0.5rem;
        }
        .post-feed-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.55rem;
            font-size: 0.75rem;
            color: #57534E;
            margin-bottom: 0.26rem;
            font-family: 'JetBrains Mono', ui-monospace, monospace;
        }
        .post-feed-label {
            font-weight: 600;
            color: var(--edge, #64748B);
            font-family: 'DM Sans', system-ui, sans-serif;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            font-size: 0.71rem;
        }
        .post-feed-text {
            font-size: 0.9rem;
            color: #1C1917;
            line-height: 1.42;
            margin: 0;
            word-break: break-word;
        }
        .empty-card {
            border: 1px dashed #CBC5B9;
            border-radius: 12px;
            padding: 2rem 1.25rem;
            text-align: center;
            margin-top: 0.6rem;
            background: #FFFFFF;
        }
        .empty-card h4 {
            font-family: 'Fraunces', Georgia, serif;
            margin: 0 0 0.35rem 0;
            font-size: 1.1rem;
            color: #1C1917;
        }
        .empty-card p {
            margin: 0;
            color: #57534E;
            font-size: 0.9rem;
        }
        [data-testid="stTabs"] button[role="tab"] {
            font-family: 'DM Sans', system-ui, sans-serif;
            font-weight: 600;
            font-size: 0.88rem;
            color: #57534E;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #0D9488;
        }
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
            border: 1px solid #D6D1C7;
            background: #FFFFFF;
            color: #1C1917;
        }
        div.stButton > button:hover:not(:disabled) {
            border-color: #0D9488;
            color: #0F766E;
        }
        div.stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
            border: 1px solid #99DDD5;
            background: #E6F6F4;
            color: #0F766E;
        }
        hr { border-color: #E6E2DB; }
        @media (max-width: 768px) {
            .editorial-title { font-size: 1.55rem; }
            .block-container { padding-top: 2.8rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
