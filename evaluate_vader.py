"""Evaluate VADER sentiment predictions against ground-truth labels in the sample CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analyzer import analyze_dataframe
from config import SAMPLE_CSV_PATH

LABELS = ("Positive", "Neutral", "Negative")


def evaluate_dataset(csv_path: Path = SAMPLE_CSV_PATH) -> dict:
    """Run VADER on ``text`` only and compute accuracy metrics against ``true_label``."""
    raw_df = pd.read_csv(csv_path)
    if "true_label" not in raw_df.columns:
        raise KeyError("CSV must contain a 'true_label' column for evaluation.")

    # Explicitly drop true_label before calling analyzer to guarantee zero leakage.
    features_df = raw_df.drop(columns=["true_label"])
    scored_df = analyze_dataframe(features_df, text_col="text")
    scored_df["true_label"] = raw_df["true_label"].values

    total = len(scored_df)
    correct = int((scored_df["sentiment"] == scored_df["true_label"]).sum())
    accuracy = correct / total if total else 0.0

    confusion = pd.crosstab(
        scored_df["true_label"],
        scored_df["sentiment"],
        rownames=["Actual"],
        colnames=["Predicted"],
    ).reindex(index=LABELS, columns=LABELS, fill_value=0)

    per_class = {}
    for label in LABELS:
        tp = int(confusion.loc[label, label])
        fp = int(confusion[label].sum() - tp)
        fn = int(confusion.loc[label].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion.loc[label].sum()),
        }

    misclassified = scored_df[scored_df["sentiment"] != scored_df["true_label"]].copy()

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "confusion_matrix": confusion,
        "per_class": per_class,
        "misclassified": misclassified,
    }


def print_report(results: dict, max_errors: int = 10) -> None:
    """Print a readable accuracy report suitable for terminal output or viva demos."""
    print(f"VADER Evaluation Report ({results['total']} social media posts)")
    print("-" * 60)
    print(f"Overall Accuracy: {results['correct']}/{results['total']} ({results['accuracy']:.1%})\n")

    print("Per-Class Metrics:")
    print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    for label in LABELS:
        m = results["per_class"][label]
        print(
            f"{label:<10} {m['precision']:>10.2f} {m['recall']:>10.2f} "
            f"{m['f1']:>10.2f} {m['support']:>10d}"
        )

    print("\nConfusion Matrix (rows = Actual, cols = Predicted):")
    print(results["confusion_matrix"].to_string())

    errors = results["misclassified"]
    if not errors.empty:
        print(f"\nSample Misclassified Posts (showing up to {max_errors} of {len(errors)}):")
        for _, row in errors.head(max_errors).iterrows():
            print(
                f"  [id={row['id']}] true={row['true_label']} | pred={row['sentiment']} "
                f"(compound={row['compound']:+.3f}) :: {row['text']}"
            )


if __name__ == "__main__":
    print_report(evaluate_dataset())
