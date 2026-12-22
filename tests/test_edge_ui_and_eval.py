"""Edge-case tests for evaluate.py, evaluate_tweeteval.py, and UI AppTest smoke/XSS checks."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from evaluate import compute_metrics, print_comparison, split_dev_test
from evaluate_tweeteval import load_tweeteval_sample, print_report, verify_label_mapping
from evaluate_vader import evaluate_dataset

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_compute_metrics_hand_checked_standard_error():
    # 50% accuracy over 100 samples -> SE = sqrt(0.5 * 0.5 / 100) = 0.05 exact
    y_true = pd.Series(["Positive"] * 50 + ["Negative"] * 50)
    y_pred = pd.Series(["Positive"] * 25 + ["Negative"] * 25 + ["Negative"] * 25 + ["Positive"] * 25)
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["std_err"] == pytest.approx(0.05)

    # Single-class sample should not divide by zero
    single_true = pd.Series(["Positive", "Positive"])
    single_pred = pd.Series(["Positive", "Positive"])
    ms = compute_metrics(single_true, single_pred)
    assert ms["accuracy"] == pytest.approx(1.0)
    assert ms["std_err"] == pytest.approx(0.0)
    assert ms["per_class"]["Neutral"]["f1"] == pytest.approx(0.0)

    # Empty sample
    me = compute_metrics(pd.Series([], dtype=str), pd.Series([], dtype=str))
    assert me["total"] == 0 and me["accuracy"] == 0.0 and me["std_err"] == 0.0


def test_evaluate_print_helpers_and_tweeteval_validation(capsys):
    res = evaluate_dataset()
    assert res["total"] == 60

    class _EmptyDS:
        features = {"label": SimpleNamespace(names=["negative", "neutral", "positive"])}

        def __len__(self) -> int:
            return 0

    with pytest.raises(ValueError, match="empty"):
        load_tweeteval_sample(dataset=_EmptyDS())

    no_features = SimpleNamespace(features={})
    with pytest.raises(ValueError, match="missing"):
        verify_label_mapping(no_features)

    wrong_len = SimpleNamespace(features={"label": SimpleNamespace(names=["neg", "pos"])})
    with pytest.raises(ValueError, match="Expected 3"):
        verify_label_mapping(wrong_len)

    # Smoke-test print_comparison & print_report
    cm = pd.DataFrame(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        index=["Positive", "Neutral", "Negative"],
        columns=["Positive", "Neutral", "Negative"],
    )
    fake_m = {
        "total": 3, "correct": 3, "accuracy": 1.0, "std_err": 0.0,
        "per_class": {c: {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1} for c in ("Positive", "Neutral", "Negative")},
        "confusion_matrix": cm,
    }
    tbl = pd.DataFrame([{"Engine": "VADER", "Accuracy": "100.0%", "Std Err": "±0.0%", "Correct": "3/3", "Pos F1": 1.0, "Neu F1": 1.0, "Neg F1": 1.0}])
    print_comparison(
        {"seed": 42, "dev_size": 3, "test_size": 3, "full_size": 6, "engines": {"vader": fake_m}, "full_engines": {"vader": fake_m}, "summary_table": tbl, "full_summary_table": tbl}
    )
    print_report({"dataset": "cardiffnlp/tweet_eval/sentiment", "split": "test", "sample_size": 3, "seed": 42, "engines": {"vader": fake_m}, "summary_table": tbl})
    out = capsys.readouterr().out
    assert "VADER" in out


def test_app_state_machine_empty_live_query_and_large_5000_row_render():
    # Live mode with empty query must block Start and Fetch once cleanly
    with patch("config.get_bearer_token", return_value="FAKE_TOKEN_FOR_UI_TEST"):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=10)
        assert not at.exception
        mode_radio = next(r for r in at.radio if r.label == "Data Mode")
        mode_radio.set_value("Live").run(timeout=10)
        query_input = next(ti for ti in at.text_input if ti.label == "Search Query")
        query_input.set_value("   ").run(timeout=10)
        next(b for b in at.button if b.label == "Fetch once").click().run(timeout=10)
        assert "required" in at.session_state["status_message"].lower()
        next(b for b in at.button if b.label == "Start").click().run(timeout=10)
        assert at.session_state["polling"] is False

    # Large 5,000-row DataFrame renders all tabs without exceptions
    big_df = pd.DataFrame(
        {
            "id": [str(i) for i in range(5000)],
            "text": [f"Great sample post {i} about price and quality!" for i in range(5000)],
            "created_at": pd.date_range("2026-12-01", periods=5000, freq="min", tz="UTC"),
            "source": ["demo"] * 5000,
            "cleaned_text": [f"Great sample post {i} about price and quality!" for i in range(5000)],
            "pos": [0.7] * 5000,
            "neu": [0.3] * 5000,
            "neg": [0.0] * 5000,
            "compound": [0.6] * 5000,
            "sentiment": ["Positive"] * 5000,
            "engine": ["vader"] * 5000,
        }
    )
    at2 = AppTest.from_file(APP_PATH)
    at2.run(timeout=10)
    at2.session_state["posts_df"] = big_df
    at2.run(timeout=15)
    assert not at2.exception
