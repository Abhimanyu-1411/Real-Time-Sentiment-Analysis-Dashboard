"""Tests for analyzer.py RoBERTa engine (mocked — no downloads) and evaluate.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import analyzer
from config import SAMPLE_CSV_PATH
from evaluate import compare_engines, split_dev_test


def test_roberta_full_probs_signed_compound_and_caching():
    analyzer.reset_roberta_cache()
    fake_clf = MagicMock(
        side_effect=[
            [
                [
                    {"label": "positive", "score": 0.90},
                    {"label": "neutral", "score": 0.07},
                    {"label": "negative", "score": 0.03},
                ]
            ],
            [
                [
                    {"label": "positive", "score": 0.02},
                    {"label": "neutral", "score": 0.08},
                    {"label": "negative", "score": 0.90},
                ]
            ],
            [
                [
                    {"label": "LABEL_2", "score": 0.15},
                    {"label": "LABEL_1", "score": 0.70},
                    {"label": "LABEL_0", "score": 0.15},
                ]
            ],
        ]
    )
    mock_pipeline_fn = MagicMock(return_value=fake_clf)

    with (
        patch("analyzer.is_roberta_available", return_value=True),
        patch.dict("sys.modules", {"transformers": MagicMock(pipeline=mock_pipeline_fn)}),
    ):
        r_pos = analyzer.analyze_text("Loved this movie!", engine="roberta")
        r_neg = analyzer.analyze_text("Worst service ever!", engine="roberta")
        r_neu = analyzer.analyze_text("Meeting starts at noon.", engine="roberta")

    # Loaded lazily and cached across calls (called exactly once).
    assert mock_pipeline_fn.call_count == 1

    assert r_pos["sentiment"] == "Positive" and r_pos["engine"] == "roberta"
    assert r_pos["pos"] == pytest.approx(0.90)
    assert r_pos["neu"] == pytest.approx(0.07)
    assert r_pos["neg"] == pytest.approx(0.03)
    assert r_pos["compound"] == pytest.approx(0.87)  # 0.90 - 0.03

    # Confident negative prediction gives a negative compound score in [-1, 1].
    assert r_neg["sentiment"] == "Negative" and r_neg["engine"] == "roberta"
    assert r_neg["compound"] == pytest.approx(-0.88)  # 0.02 - 0.90
    assert r_neg["compound"] < 0
    assert -1.0 <= r_neg["compound"] <= 1.0

    assert r_neu["sentiment"] == "Neutral"
    assert r_neu["compound"] == pytest.approx(0.0)
    analyzer.reset_roberta_cache()


def test_roberta_falls_back_to_vader_when_dependencies_missing():
    analyzer.reset_roberta_cache()
    with patch("analyzer.is_roberta_available", return_value=False):
        active, msg = analyzer.resolve_engine("roberta")
        assert active == "vader"
        assert msg is not None and "requirements-roberta.txt" in msg

        result = analyzer.analyze_text("This is an amazing day!", engine="roberta")
        assert result["engine"] == "vader"
        assert result["sentiment"] == "Positive"


def test_split_dev_test_is_reproducible_stratified_50_50():
    df = pd.read_csv(SAMPLE_CSV_PATH)
    dev1, test1 = split_dev_test(df, seed=42)
    dev2, test2 = split_dev_test(df, seed=42)

    assert len(dev1) == 30 and len(test1) == 30
    assert set(dev1["id"]).isdisjoint(set(test1["id"]))
    assert dev1["true_label"].value_counts().to_dict() == {"Positive": 10, "Neutral": 10, "Negative": 10}
    assert test1["true_label"].value_counts().to_dict() == {"Positive": 10, "Neutral": 10, "Negative": 10}
    assert dev1["id"].tolist() == dev2["id"].tolist()
    assert test1["id"].tolist() == test2["id"].tolist()


def test_compare_engines_returns_test_split_and_full_60_views():
    analyzer.reset_roberta_cache()

    def fake_clf(texts, truncation=True, top_k=None):
        return [
            [
                {"label": "positive", "score": 0.85},
                {"label": "neutral", "score": 0.10},
                {"label": "negative", "score": 0.05},
            ]
            for _ in texts
        ]

    with (
        patch("analyzer.is_roberta_available", return_value=True),
        patch("analyzer.get_roberta_pipeline", return_value=fake_clf),
    ):
        results = compare_engines(SAMPLE_CSV_PATH, seed=42, include_roberta=True)

    assert set(results["engines"].keys()) == {"vader", "roberta"}
    assert set(results["full_engines"].keys()) == {"vader", "roberta"}
    assert list(results["summary_table"]["Engine"]) == ["VADER", "ROBERTA"]
    assert "Std Err" in results["summary_table"].columns
    assert results["dev_size"] == 30 and results["test_size"] == 30 and results["full_size"] == 60
    analyzer.reset_roberta_cache()
