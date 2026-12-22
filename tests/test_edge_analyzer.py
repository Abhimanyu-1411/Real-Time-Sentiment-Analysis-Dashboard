"""Edge-case, mocked RoBERTa, and Hypothesis property tests for analyzer.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import analyzer


EDGE_TEXTS = [
    "",
    None,
    float("nan"),
    "   \t\n  ",
    "a" * 100_000,
    "😍😡😂🎉👍",
    "日本語 hello नमस्ते",
    "مرحبا بالعالم",
    "ALL CAPS AMAZING GREAT!!!",
    "!!!!!!??????",
    "https://example.com https://other.test/path",
    "@user1 @user2 @user3",
    "line1\nline2\tline3",
    "hello\x00world",
    "<script>alert(1)</script> <b>bold</b>",
    "'; DROP TABLE posts; --",
]


@pytest.mark.parametrize("text", EDGE_TEXTS)
def test_vader_handles_all_edge_texts(text):
    res = analyzer.analyze_text(text, engine="vader")
    assert set(res.keys()) == {"cleaned_text", "pos", "neu", "neg", "compound", "sentiment", "engine"}
    assert res["engine"] == "vader"
    assert res["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert -1.0 <= res["compound"] <= 1.0
    for key in ("pos", "neu", "neg"):
        assert 0.0 <= res[key] <= 1.0


@pytest.mark.parametrize(
    ("compound", "expected"),
    [
        (0.05, "Positive"),
        (0.0499, "Neutral"),
        (0.0, "Neutral"),
        (-0.0499, "Neutral"),
        (-0.05, "Negative"),
    ],
)
def test_exact_threshold_boundaries(compound, expected):
    assert analyzer.label_from_compound(compound) == expected


def test_roberta_edge_outputs_tie_and_import_fallback():
    analyzer.reset_roberta_cache()

    # Exact probability tie
    tie_clf = MagicMock(
        return_value=[
            [
                {"label": "positive", "score": 0.5},
                {"label": "negative", "score": 0.5},
                {"label": "neutral", "score": 0.0},
            ]
        ]
    )
    with (
        patch("analyzer.is_roberta_available", return_value=True),
        patch("analyzer.get_roberta_pipeline", return_value=tie_clf),
    ):
        tie_res = analyzer.analyze_text("mixed", engine="roberta")
        assert tie_res["compound"] == pytest.approx(0.0)
        assert tie_res["sentiment"] in {"Positive", "Neutral", "Negative"}

    # Single-dict malformed/partial output
    pos, neu, neg, label, comp = analyzer._extract_roberta_scores({"label": "positive", "score": 0.8})
    assert (pos, neu, neg, label) == (0.8, 0.0, 0.0, "Positive")
    assert comp == pytest.approx(0.8)

    pos, neu, neg, label, comp = analyzer._extract_roberta_scores({})
    assert label in {"Positive", "Neutral", "Negative"}
    assert comp == pytest.approx(0.0)

    # ImportError inside get_roberta_pipeline falls back to VADER in analyze_text and analyze_dataframe
    with (
        patch("analyzer.is_roberta_available", return_value=True),
        patch("analyzer.get_roberta_pipeline", side_effect=ImportError("missing torch")),
    ):
        single = analyzer.analyze_text("Great!", engine="roberta")
        assert single["engine"] == "vader"
        df = pd.DataFrame({"text": ["Great!", "Awful!"]})
        scored = analyzer.analyze_dataframe(df, engine="roberta")
        assert scored["engine"].tolist() == ["vader", "vader"]

    analyzer.reset_roberta_cache()


def test_analyze_dataframe_non_default_and_duplicate_index_and_nan():
    df = pd.DataFrame(
        {"text": ["Love this!", float("nan"), "Hate this!"]},
        index=[10, 10, 30],
    )
    scored = analyzer.analyze_dataframe(df)
    assert list(scored.index) == [10, 10, 30]
    assert scored["sentiment"].iloc[0] == "Positive"
    assert scored["sentiment"].iloc[1] == "Neutral"
    assert scored["sentiment"].iloc[2] == "Negative"

    with pytest.raises(KeyError):
        analyzer.analyze_dataframe(pd.DataFrame({"wrong": ["hi"]}), text_col="text")


@given(text=st.text(max_size=250))
@settings(max_examples=80, deadline=None, derandomize=True)
def test_hypothesis_scoring_never_raises_and_labels_match_thresholds(text):
    res = analyzer.analyze_text(text, engine="vader")
    assert -1.0 <= res["compound"] <= 1.0
    assert res["sentiment"] == analyzer.label_from_compound(res["compound"])
