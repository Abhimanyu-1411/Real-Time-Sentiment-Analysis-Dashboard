"""Unit tests for evaluate_tweeteval.py using mocked datasets and models (no downloads)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import analyzer
from evaluate_tweeteval import (
    evaluate_tweeteval,
    load_tweeteval_sample,
    main,
    verify_label_mapping,
)


class _FakeDataset:
    def __init__(self, rows: list[dict], label_names: list[str] | None = None):
        self._rows = rows
        names = ["negative", "neutral", "positive"] if label_names is None else label_names
        self.features = {"label": SimpleNamespace(names=names)}

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        return self._rows[idx]


def test_verify_label_mapping_accepts_expected_and_rejects_mismatch():
    good = _FakeDataset([], label_names=["negative", "neutral", "positive"])
    assert verify_label_mapping(good) == {0: "Negative", 1: "Neutral", 2: "Positive"}

    bad = _FakeDataset([], label_names=["positive", "neutral", "negative"])
    with pytest.raises(ValueError, match="mismatch"):
        verify_label_mapping(bad)


def test_load_tweeteval_sample_is_reproducible_with_seed():
    rows = [{"text": f"Post {i}", "label": i % 3} for i in range(50)]
    fake_ds = _FakeDataset(rows)

    s1 = load_tweeteval_sample(sample_size=12, seed=42, dataset=fake_ds)
    s2 = load_tweeteval_sample(sample_size=12, seed=42, dataset=fake_ds)

    assert len(s1) == 12
    assert s1["id"].tolist() == s2["id"].tolist()
    assert set(s1["true_label"].unique()) <= {"Negative", "Neutral", "Positive"}


def test_evaluate_tweeteval_with_mocked_dataset_and_roberta():
    rows = [
        {"text": "Terrible service!", "label": 0},
        {"text": "Meeting is at 3pm.", "label": 1},
        {"text": "Amazing movie!", "label": 2},
    ] * 4
    fake_ds = _FakeDataset(rows)

    def fake_roberta(texts, truncation=True, top_k=None):
        out = []
        for t in texts:
            if "Terrible" in t:
                out.append(
                    [
                        {"label": "negative", "score": 0.90},
                        {"label": "neutral", "score": 0.08},
                        {"label": "positive", "score": 0.02},
                    ]
                )
            elif "Amazing" in t:
                out.append(
                    [
                        {"label": "negative", "score": 0.02},
                        {"label": "neutral", "score": 0.08},
                        {"label": "positive", "score": 0.90},
                    ]
                )
            else:
                out.append(
                    [
                        {"label": "negative", "score": 0.05},
                        {"label": "neutral", "score": 0.90},
                        {"label": "positive", "score": 0.05},
                    ]
                )
        return out

    analyzer.reset_roberta_cache()
    with (
        patch("analyzer.is_roberta_available", return_value=True),
        patch("analyzer.get_roberta_pipeline", return_value=fake_roberta),
    ):
        results = evaluate_tweeteval(sample_size=12, seed=42, dataset=fake_ds, include_roberta=True)

    assert set(results["engines"].keys()) == {"vader", "roberta"}
    assert list(results["summary_table"]["Engine"]) == ["VADER", "ROBERTA"]
    assert "Std Err" in results["summary_table"].columns
    assert results["engines"]["roberta"]["accuracy"] == pytest.approx(1.0)
    analyzer.reset_roberta_cache()


def test_main_prints_clear_message_on_download_failure(capsys):
    with patch("evaluate_tweeteval.evaluate_tweeteval", side_effect=RuntimeError("network down")):
        code = main()
    assert code == 1
    captured = capsys.readouterr()
    assert "could not download or evaluate tweeteval" in captured.err.lower()
    assert "network down" in captured.err.lower()
