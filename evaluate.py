"""Evaluate VADER and optional RoBERTa on a fixed 50/50 dev/test split and full 60-post view."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from analyzer import ROBERTA_INSTALL_MESSAGE, analyze_dataframe, is_roberta_available
from config import SAMPLE_CSV_PATH

LABELS = ("Positive", "Neutral", "Negative")
SPLIT_SEED = 42


def split_dev_test(
    df: pd.DataFrame,
    seed: int = SPLIT_SEED,
    label_col: str = "true_label",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a reproducible 50/50 stratified (dev_df, test_df) split."""
    dev_parts = []
    test_parts = []
    for _, group in df.groupby(label_col, sort=True):
        shuffled = group.sample(frac=1.0, random_state=seed)
        midpoint = len(shuffled) // 2
        dev_parts.append(shuffled.iloc[:midpoint])
        test_parts.append(shuffled.iloc[midpoint:])

    dev_df = pd.concat(dev_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return dev_df, test_df


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    """Compute accuracy, standard error, per-class P/R/F1, and confusion matrix."""
    total = len(y_true)
    correct = int((y_true.values == y_pred.values).sum())
    accuracy = correct / total if total else 0.0
    std_err = math.sqrt(accuracy * (1.0 - accuracy) / total) if total else 0.0

    confusion = pd.crosstab(
        y_true.values,
        y_pred.values,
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

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "std_err": std_err,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def evaluate_engine_on_df(df: pd.DataFrame, engine: str) -> dict[str, Any]:
    """Score ``df`` using ``text`` only (dropping ``true_label``) and return metrics."""
    features_df = df.drop(columns=["true_label"])
    scored_df = analyze_dataframe(features_df, text_col="text", engine=engine)
    metrics = compute_metrics(df["true_label"], scored_df["sentiment"])
    metrics["engine"] = engine
    metrics["actual_engine"] = str(scored_df["engine"].iloc[0]) if not scored_df.empty else engine
    return metrics


def _build_summary_table(engines_dict: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for name, m in engines_dict.items():
        rows.append(
            {
                "Engine": name.upper(),
                "Accuracy": f"{m['accuracy']:.1%}",
                "Std Err": f"±{m['std_err']:.1%}",
                "Correct": f"{m['correct']}/{m['total']}",
                "Pos F1": round(m["per_class"]["Positive"]["f1"], 2),
                "Neu F1": round(m["per_class"]["Neutral"]["f1"], 2),
                "Neg F1": round(m["per_class"]["Negative"]["f1"], 2),
            }
        )
    return pd.DataFrame(rows)


def compare_engines(
    csv_path: Path = SAMPLE_CSV_PATH,
    seed: int = SPLIT_SEED,
    include_roberta: bool | None = None,
) -> dict[str, Any]:
    """Evaluate VADER and (when available) RoBERTa on both test split and full 60 posts."""
    raw_df = pd.read_csv(csv_path)
    dev_df, test_df = split_dev_test(raw_df, seed=seed)

    should_run_roberta = is_roberta_available() if include_roberta is None else include_roberta

    test_engines: dict[str, dict[str, Any]] = {
        "vader": evaluate_engine_on_df(test_df, engine="vader")
    }
    full_engines: dict[str, dict[str, Any]] = {
        "vader": evaluate_engine_on_df(raw_df, engine="vader")
    }

    if should_run_roberta:
        rob_test = evaluate_engine_on_df(test_df, engine="roberta")
        if rob_test["actual_engine"] == "roberta":
            test_engines["roberta"] = rob_test
            full_engines["roberta"] = evaluate_engine_on_df(raw_df, engine="roberta")

    return {
        "seed": seed,
        "dev_size": len(dev_df),
        "test_size": len(test_df),
        "full_size": len(raw_df),
        "engines": test_engines,
        "full_engines": full_engines,
        "summary_table": _build_summary_table(test_engines),
        "full_summary_table": _build_summary_table(full_engines),
    }


def _print_details(section_label: str, engines_dict: dict[str, dict[str, Any]]) -> None:
    for name, m in engines_dict.items():
        print(f"\n{name.upper()} Per-Class Metrics ({section_label}):")
        print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        for label in LABELS:
            p = m["per_class"][label]
            print(f"{label:<10} {p['precision']:>10.2f} {p['recall']:>10.2f} {p['f1']:>10.2f} {p['support']:>10d}")
        print(f"\n{name.upper()} Confusion Matrix ({section_label}; rows = Actual, cols = Predicted):")
        print(m["confusion_matrix"].to_string())


def print_comparison(results: dict[str, Any]) -> None:
    """Print comparison tables and confusion matrices for both test split and full 60 posts."""
    print(
        f"View 1 — Untouched Test Split (seed={results['seed']}, "
        f"dev={results['dev_size']} unused for tuning, test={results['test_size']})"
    )
    print("Note: 30 posts is a small sample; see Std Err for sampling uncertainty.")
    print("-" * 74)
    print(results["summary_table"].to_string(index=False))

    if "roberta" not in results["engines"]:
        print(f"\nRoBERTa: skipped ({ROBERTA_INSTALL_MESSAGE})")

    _print_details(f"test split, n={results['test_size']}", results["engines"])

    print(f"\n{'=' * 74}")
    print(f"View 2 — Full Dataset, No Tuning (n={results['full_size']})")
    print("-" * 74)
    print(results["full_summary_table"].to_string(index=False))
    _print_details(f"full dataset, n={results['full_size']}", results["full_engines"])


if __name__ == "__main__":
    print_comparison(compare_engines())
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid lingering Hugging Face / httpx background threads blocking process exit.
    os._exit(0)
