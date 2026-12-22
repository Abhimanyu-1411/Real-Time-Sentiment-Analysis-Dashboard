"""Text insights helpers: keyword extraction, configurable aspect tagging, and tooltip wrapping."""

from __future__ import annotations

import html
import re
import textwrap
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

_WORD_PATTERN = re.compile(r"[a-zA-Z]{3,}")

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "was", "were", "are", "but", "not", "you", "your", "all", "can", "will",
    "just", "about", "after", "even", "than", "then", "into", "over", "out",
    "its", "my", "our", "their", "they", "them", "too", "very", "more",
    "most", "some", "one", "two", "three", "when", "what", "which", "who",
    "how", "why", "here", "there", "been", "being", "got", "get", "gets",
    "did", "does", "make", "makes", "made", "still", "like", "really", "actually",
    "honestly", "basically", "feels", "feel", "new", "day", "days", "year",
    "years", "use", "using", "used", "time", "http", "https", "www", "com",
    "example", "today", "night", "morning", "tonight", "every", "first", "last",
}

DEFAULT_ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Price": ("price", "pricing", "cost", "expensive", "cheap", "worth", "value", "budget", "fee", "ticket"),
    "Quality": ("quality", "taste", "flavor", "fresh", "acting", "story", "writing", "craft", "broken", "terrible"),
    "Service": ("service", "support", "staff", "delivery", "shipping", "refund", "wait", "response", "customer"),
    "Design": ("design", "style", "look", "looks", "interface", "layout", "visuals", "cinematography", "packaging"),
    "Performance": ("performance", "fast", "slow", "lag", "speed", "crash", "crashed", "smooth", "reliable", "played"),
}

# Backwards-compatible alias for callers importing ASPECT_KEYWORDS.
ASPECT_KEYWORDS = DEFAULT_ASPECT_KEYWORDS


def wrap_tooltip_text(text: Any, width: int = 44, max_chars: int = 120) -> str:
    """Truncate, wrap with <br>, and HTML-escape text for Plotly hover tooltips."""
    raw = str(text or "").strip()
    if len(raw) > max_chars:
        raw = raw[: max_chars - 1].rstrip() + "…"
    return "<br>".join(html.escape(line, quote=True) for line in textwrap.wrap(raw, width=width))


def compute_top_terms(
    df: pd.DataFrame,
    sentiment: str | None = None,
    text_col: str = "cleaned_text",
    top_n: int = 8,
) -> pd.DataFrame:
    """Return top ``top_n`` non-stopword terms for the given sentiment (or all posts)."""
    if df.empty:
        return pd.DataFrame(columns=["term", "count"])

    subset = df if sentiment is None else df[df["sentiment"] == sentiment]
    if subset.empty:
        return pd.DataFrame(columns=["term", "count"])

    source_col = text_col if text_col in subset.columns else "text"
    counter: Counter[str] = Counter()
    for value in subset[source_col].dropna():
        for word in _WORD_PATTERN.findall(str(value).lower()):
            if word not in STOPWORDS:
                counter[word] += 1

    if not counter:
        return pd.DataFrame(columns=["term", "count"])

    return pd.DataFrame(counter.most_common(top_n), columns=["term", "count"])


def tag_aspects(
    text: Any,
    aspect_keywords: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    """Return aspects mentioned in ``text`` using configurable keyword matching."""
    keywords_map = DEFAULT_ASPECT_KEYWORDS if aspect_keywords is None else aspect_keywords
    lowered = str(text or "").lower()
    return [
        aspect
        for aspect, keywords in keywords_map.items()
        if any(kw.lower() in lowered for kw in keywords)
    ]


def compute_aspect_sentiment(
    df: pd.DataFrame,
    text_col: str = "text",
    aspect_keywords: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Aggregate sentiment counts and average compound score per detected aspect."""
    columns = ["aspect", "mentions", "positive", "neutral", "negative", "avg_compound"]
    if df.empty or text_col not in df.columns:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        for aspect in tag_aspects(row.get(text_col, ""), aspect_keywords=aspect_keywords):
            rows.append(
                {
                    "aspect": aspect,
                    "sentiment": row.get("sentiment", "Neutral"),
                    "compound": float(row.get("compound", 0.0)),
                }
            )

    if not rows:
        return pd.DataFrame(columns=columns)

    expanded = pd.DataFrame(rows)
    grouped = (
        expanded.groupby("aspect", as_index=False)
        .agg(
            mentions=("sentiment", "count"),
            positive=("sentiment", lambda s: int((s == "Positive").sum())),
            neutral=("sentiment", lambda s: int((s == "Neutral").sum())),
            negative=("sentiment", lambda s: int((s == "Negative").sum())),
            avg_compound=("compound", "mean"),
        )
        .sort_values("mentions", ascending=False)
        .reset_index(drop=True)
    )
    return grouped
