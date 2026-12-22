"""Unit tests for insights.py (top terms, configurable aspect tagging, tooltip wrapping)."""

import pandas as pd

from insights import compute_aspect_sentiment, compute_top_terms, tag_aspects, wrap_tooltip_text


def test_wrap_tooltip_text_wraps_and_truncates():
    long_text = "This is a very long social media post mentioning price, quality, service, and great overall design."
    wrapped = wrap_tooltip_text(long_text, width=30, max_chars=70)
    assert "<br>" in wrapped
    assert wrapped.endswith("…")


def test_compute_top_terms_filters_stopwords_and_sentiment():
    df = pd.DataFrame(
        {
            "cleaned_text": [
                "Amazing movie story movie!",
                "Terrible service delay shipping",
                "Another amazing movie weekend",
            ],
            "sentiment": ["Positive", "Negative", "Positive"],
        }
    )
    pos = compute_top_terms(df, sentiment="Positive", top_n=2)
    assert pos["term"].tolist()[0] == "movie"
    assert int(pos["count"].tolist()[0]) == 3

    neg = compute_top_terms(df, sentiment="Negative", top_n=5)
    assert "service" in neg["term"].tolist()
    assert "movie" not in neg["term"].tolist()


def test_default_general_aspects_and_sentiment_aggregation():
    assert "Price" in tag_aspects("Great value and affordable ticket price!")
    assert "Service" in tag_aspects("Friendly staff and fast delivery service")
    assert "Performance" in tag_aspects("Smooth speed with zero lag")

    df = pd.DataFrame(
        {
            "text": [
                "Amazing design and fresh quality taste",
                "Terrible customer service",
            ],
            "sentiment": ["Positive", "Negative"],
            "compound": [0.8, -0.7],
        }
    )
    result = compute_aspect_sentiment(df)
    assert set(result["aspect"]) >= {"Design", "Quality", "Service"}
    svc_row = result[result["aspect"] == "Service"].iloc[0]
    assert int(svc_row["positive"]) == 0
    assert int(svc_row["negative"]) == 1


def test_custom_aspect_keywords_override_defaults():
    custom = {"Coffee": ("espresso", "latte"), "WiFi": ("wifi", "internet")}
    assert tag_aspects("Best espresso and fast wifi!", aspect_keywords=custom) == ["Coffee", "WiFi"]
    assert tag_aspects("Great price and design!", aspect_keywords=custom) == []

    df = pd.DataFrame(
        {
            "text": ["Love the latte here!", "Nothing matching"],
            "sentiment": ["Positive", "Neutral"],
            "compound": [0.65, 0.0],
        }
    )
    result = compute_aspect_sentiment(df, aspect_keywords=custom)
    assert result["aspect"].tolist() == ["Coffee"]
    assert int(result.iloc[0]["mentions"]) == 1


def test_insights_handle_empty_df():
    empty = pd.DataFrame(columns=["text", "cleaned_text", "sentiment", "compound"])
    assert compute_top_terms(empty).empty
    assert compute_aspect_sentiment(empty).empty
