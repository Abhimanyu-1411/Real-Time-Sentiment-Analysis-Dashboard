"""Unit tests for analyzer.py and data/sample_posts.csv."""

import pandas as pd
import pytest

from analyzer import analyze_dataframe, analyze_text, clean_text, label_from_compound
from config import SAMPLE_CSV_PATH


def test_clean_text_removes_urls_and_keeps_signals():
    raw = "LOVE this phone!! 😍   Check https://example.com/review and www.phone.test  "
    assert clean_text(raw) == "LOVE this phone!! 😍 Check and"


def test_clean_text_handles_empty_and_none():
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


@pytest.mark.parametrize(
    ("compound", "expected"),
    [
        (0.5, "Positive"),
        (0.05, "Positive"),
        (0.049, "Neutral"),
        (0.0, "Neutral"),
        (-0.049, "Neutral"),
        (-0.05, "Negative"),
        (-0.8, "Negative"),
    ],
)
def test_label_from_compound_thresholds(compound, expected):
    assert label_from_compound(compound) == expected


def test_analyze_text_clear_sentiments():
    pos = analyze_text("This phone is absolutely amazing and I love the camera! 😍")
    neg = analyze_text("Terrible battery life, worst phone ever, completely broken.")
    neu = analyze_text("The phone has 256GB of storage and a 6.7-inch display.")

    assert pos["sentiment"] == "Positive"
    assert pos["compound"] >= 0.05

    assert neg["sentiment"] == "Negative"
    assert neg["compound"] <= -0.05

    assert neu["sentiment"] == "Neutral"


def test_analyze_dataframe_does_not_mutate_and_ignores_true_label():
    df_a = pd.DataFrame(
        {
            "id": [1, 2],
            "text": ["Amazing camera!", "Awful battery drain."],
            "true_label": ["Positive", "Negative"],
        }
    )
    df_b = df_a.copy()
    df_b["true_label"] = ["Negative", "Positive"]  # deliberately flipped
    df_no_label = df_a.drop(columns=["true_label"])

    out_a = analyze_dataframe(df_a)
    out_b = analyze_dataframe(df_b)
    out_no_label = analyze_dataframe(df_no_label)

    # Original DataFrame unchanged
    assert "sentiment" not in df_a.columns

    # Predictions are identical regardless of true_label
    assert out_a["sentiment"].tolist() == out_b["sentiment"].tolist()
    assert out_a["sentiment"].tolist() == out_no_label["sentiment"].tolist()
    assert out_a["compound"].tolist() == out_b["compound"].tolist()


def test_analyze_dataframe_handles_empty_df():
    empty = pd.DataFrame(columns=["id", "text"])
    result = analyze_dataframe(empty)
    assert result.empty
    for col in ("cleaned_text", "pos", "neu", "neg", "compound", "sentiment"):
        assert col in result.columns


def test_analyze_dataframe_missing_column_raises():
    df = pd.DataFrame({"id": [1], "body": ["hello"]})
    with pytest.raises(KeyError):
        analyze_dataframe(df, text_col="text")


def test_sample_csv_schema_and_labels():
    df = pd.read_csv(SAMPLE_CSV_PATH)
    assert list(df.columns) == ["id", "text", "created_at", "true_label"]
    assert len(df) == 60
    assert df["id"].is_unique
    assert df["text"].notna().all()
    assert set(df["true_label"].unique()) == {"Positive", "Neutral", "Negative"}
    assert df["true_label"].value_counts().to_dict() == {
        "Positive": 20,
        "Neutral": 20,
        "Negative": 20,
    }
