"""Evaluate VADER and RoBERTa on a fixed 500-post sample of TweetEval sentiment (test split)."""

from __future__ import annotations

import os
import random
import sys
from typing import Any

import pandas as pd

from analyzer import ROBERTA_INSTALL_MESSAGE, analyze_dataframe, is_roberta_available
from evaluate import LABELS, _build_summary_table, compute_metrics

DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"
DATASET_SPLIT = "test"
# Pinned to the verified commit SHA on Hugging Face Hub so benchmark downloads
# are reproducible and protected against unexpected upstream dataset changes (Bandit B615).
DATASET_REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
SAMPLE_SIZE = 500
SAMPLE_SEED = 42

EXPECTED_LABEL_MAP: dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}


def verify_label_mapping(dataset: Any) -> dict[int, str]:
    """Verify 0/1/2 -> Negative/Neutral/Positive against the dataset's own label names."""
    features = getattr(dataset, "features", None) or {}
    label_feature = features.get("label")
    names = getattr(label_feature, "names", None)
    if names is None:
        raise ValueError("Dataset is missing 'features[\"label\"].names' metadata.")

    if len(names) != len(EXPECTED_LABEL_MAP):
        raise ValueError(
            f"Expected {len(EXPECTED_LABEL_MAP)} sentiment labels, found {len(names)}: {names}"
        )

    for idx, expected_name in EXPECTED_LABEL_MAP.items():
        actual_name = str(names[idx]).strip()
        if actual_name.lower() != expected_name.lower():
            raise ValueError(
                f"Label mismatch at index {idx}: dataset has '{actual_name}', "
                f"expected '{expected_name}'."
            )

    return dict(EXPECTED_LABEL_MAP)


def load_tweeteval_sample(
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
    dataset: Any | None = None,
) -> pd.DataFrame:
    """Load TweetEval sentiment test split, verify labels, and return a fixed random sample."""
    if dataset is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "TweetEval evaluation requires the 'datasets' library. "
                "Install it with: pip install -r requirements-roberta.txt"
            ) from exc

        dataset = load_dataset(
            DATASET_NAME,
            DATASET_CONFIG,
            split=DATASET_SPLIT,
            revision=DATASET_REVISION,
        )

    label_map = verify_label_mapping(dataset)

    total = len(dataset)
    if total == 0:
        raise ValueError("TweetEval test split is empty.")

    actual_n = min(sample_size, total)
    rng = random.Random(seed)
    indices = rng.sample(range(total), actual_n)

    rows = []
    for i in indices:
        item = dataset[i]
        rows.append(
            {
                "id": str(i),
                "text": str(item["text"]),
                "true_label": label_map[int(item["label"])],
            }
        )
    return pd.DataFrame(rows, columns=["id", "text", "true_label"])


def evaluate_tweeteval(
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
    dataset: Any | None = None,
    include_roberta: bool | None = None,
) -> dict[str, Any]:
    """Run VADER and (when available) RoBERTa on the fixed TweetEval test sample."""
    sample_df = load_tweeteval_sample(sample_size=sample_size, seed=seed, dataset=dataset)
    features_df = sample_df.drop(columns=["true_label"])

    engines: dict[str, dict[str, Any]] = {}

    vader_scored = analyze_dataframe(features_df, text_col="text", engine="vader")
    vader_metrics = compute_metrics(sample_df["true_label"], vader_scored["sentiment"])
    vader_metrics["actual_engine"] = "vader"
    engines["vader"] = vader_metrics

    should_run_roberta = is_roberta_available() if include_roberta is None else include_roberta
    if should_run_roberta:
        rob_scored = analyze_dataframe(features_df, text_col="text", engine="roberta")
        if not rob_scored.empty and str(rob_scored["engine"].iloc[0]) == "roberta":
            rob_metrics = compute_metrics(sample_df["true_label"], rob_scored["sentiment"])
            rob_metrics["actual_engine"] = "roberta"
            engines["roberta"] = rob_metrics

    return {
        "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}",
        "split": DATASET_SPLIT,
        "sample_size": len(sample_df),
        "seed": seed,
        "engines": engines,
        "summary_table": _build_summary_table(engines),
    }


def print_report(results: dict[str, Any]) -> None:
    """Print comparison table, per-class metrics, and confusion matrices."""
    print(
        f"TweetEval Benchmark ({results['dataset']}, split={results['split']}, "
        f"n={results['sample_size']}, seed={results['seed']}, no tuning)"
    )
    print(
        "Note: cardiffnlp/twitter-roberta-base-sentiment-latest was fine-tuned on "
        "TweetEval's training split; VADER was not trained on it."
    )
    print("-" * 74)
    print(results["summary_table"].to_string(index=False))

    if "roberta" not in results["engines"]:
        print(f"\nRoBERTa: skipped ({ROBERTA_INSTALL_MESSAGE})")

    for name, m in results["engines"].items():
        print(f"\n{name.upper()} Per-Class Metrics (n={results['sample_size']}):")
        print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        for label in LABELS:
            p = m["per_class"][label]
            print(
                f"{label:<10} {p['precision']:>10.2f} {p['recall']:>10.2f} "
                f"{p['f1']:>10.2f} {p['support']:>10d}"
            )
        print(f"\n{name.upper()} Confusion Matrix (rows = Actual, cols = Predicted):")
        print(m["confusion_matrix"].to_string())


def main() -> int:
    try:
        results = evaluate_tweeteval()
    except Exception as exc:  # noqa: BLE001
        print(
            f"ERROR: Could not download or evaluate TweetEval ({DATASET_NAME}/{DATASET_CONFIG}): {exc}",
            file=sys.stderr,
        )
        return 1

    print_report(results)
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid lingering Hugging Face / httpx background threads blocking process exit.
    os._exit(code)
