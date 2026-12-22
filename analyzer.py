"""Light text cleaning and selectable VADER / RoBERTa sentiment scoring utilities."""

from __future__ import annotations

import importlib.util
import re
from typing import Any, Callable

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import NEGATIVE_THRESHOLD, POSITIVE_THRESHOLD

ROBERTA_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ROBERTA_INSTALL_MESSAGE = (
    "RoBERTa engine requires 'transformers' and 'torch'. "
    "Install them with: pip install -r requirements-roberta.txt. Falling back to VADER."
)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")

_VADER_ANALYZER = SentimentIntensityAnalyzer()
_ROBERTA_PIPELINE: Callable[..., Any] | None = None

_ROBERTA_LABEL_MAP = {
    "positive": "Positive",
    "neutral": "Neutral",
    "negative": "Negative",
    "label_0": "Negative",
    "label_1": "Neutral",
    "label_2": "Positive",
}


def clean_text(text: Any) -> str:
    """Lightly normalize social media text while keeping sentiment signals intact.

    Removes URLs and collapses extra whitespace, while preserving emojis,
    punctuation, capitalization, and slang.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = _URL_PATTERN.sub("", str(text))
    return _WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def label_from_compound(
    compound: float,
    positive_threshold: float = POSITIVE_THRESHOLD,
    negative_threshold: float = NEGATIVE_THRESHOLD,
) -> str:
    """Map a compound score in [-1, 1] to Positive, Negative, or Neutral."""
    if compound >= positive_threshold:
        return "Positive"
    if compound <= negative_threshold:
        return "Negative"
    return "Neutral"


def is_roberta_available() -> bool:
    """Return True only when both ``transformers`` and ``torch`` are importable."""
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


def reset_roberta_cache() -> None:
    """Clear the cached RoBERTa pipeline (useful for unit tests)."""
    global _ROBERTA_PIPELINE
    _ROBERTA_PIPELINE = None


def get_roberta_pipeline() -> Callable[..., Any]:
    """Lazily load and cache the Hugging Face RoBERTa sentiment pipeline."""
    global _ROBERTA_PIPELINE
    if _ROBERTA_PIPELINE is None:
        if not is_roberta_available():
            raise ImportError(ROBERTA_INSTALL_MESSAGE)
        from transformers import pipeline

        _ROBERTA_PIPELINE = pipeline(
            "sentiment-analysis",
            model=ROBERTA_MODEL_NAME,
            tokenizer=ROBERTA_MODEL_NAME,
            top_k=None,
            trust_remote_code=False,
        )
    return _ROBERTA_PIPELINE


def _map_roberta_label(raw_label: str) -> str:
    return _ROBERTA_LABEL_MAP.get(str(raw_label).strip().lower(), "Neutral")


def _extract_roberta_scores(output: Any) -> tuple[float, float, float, str, float]:
    """Convert RoBERTa pipeline output (full distribution or single dict) to signed scores.

    Returns ``(pos, neu, neg, predicted_label, compound)`` where
    ``compound = P(positive) - P(negative)`` is in ``[-1, 1]``.
    """
    probs = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}

    if isinstance(output, list):
        for item in output:
            label = _map_roberta_label(item.get("label", "neutral"))
            probs[label] = float(item.get("score", 0.0))
    elif isinstance(output, dict):
        label = _map_roberta_label(output.get("label", "neutral"))
        probs[label] = float(output.get("score", 0.0))

    predicted_label = max(probs, key=probs.get)
    compound = probs["Positive"] - probs["Negative"]
    return probs["Positive"], probs["Neutral"], probs["Negative"], predicted_label, compound


def _run_roberta_batch(clf: Callable[..., Any], texts: list[str]) -> list[Any]:
    """Invoke pipeline requesting all class probabilities when supported."""
    try:
        return clf(texts, truncation=True, top_k=None)
    except TypeError:
        return clf(texts, truncation=True)


def _analyze_with_vader(cleaned: str) -> dict[str, Any]:
    scores = _VADER_ANALYZER.polarity_scores(cleaned)
    compound = scores["compound"]
    return {
        "cleaned_text": cleaned,
        "pos": scores["pos"],
        "neu": scores["neu"],
        "neg": scores["neg"],
        "compound": compound,
        "sentiment": label_from_compound(compound),
        "engine": "vader",
    }


def resolve_engine(engine: str = "vader") -> tuple[str, str | None]:
    """Validate requested engine and fall back to VADER if RoBERTa is unavailable."""
    normalized = (engine or "vader").strip().lower()
    if normalized != "roberta":
        return "vader", None
    if not is_roberta_available():
        return "vader", ROBERTA_INSTALL_MESSAGE
    return "roberta", None


def analyze_text(text: Any, engine: str = "vader") -> dict[str, Any]:
    """Run sentiment analysis on a single post using ``vader`` (default) or ``roberta``."""
    cleaned = clean_text(text)
    active_engine, _ = resolve_engine(engine)
    if active_engine == "vader":
        return _analyze_with_vader(cleaned)

    try:
        clf = get_roberta_pipeline()
        raw_out = _run_roberta_batch(clf, [cleaned])[0]
    except ImportError:
        return _analyze_with_vader(cleaned)

    pos, neu, neg, label, compound = _extract_roberta_scores(raw_out)
    return {
        "cleaned_text": cleaned,
        "pos": pos,
        "neu": neu,
        "neg": neg,
        "compound": compound,
        "sentiment": label,
        "engine": "roberta",
    }


def analyze_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    engine: str = "vader",
) -> pd.DataFrame:
    """Return a copy of df with sentiment score columns and ``engine`` appended.

    Only reads ``text_col``; ground-truth columns such as ``true_label`` are
    strictly ignored during prediction.
    """
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found in DataFrame.")

    output_cols = ("cleaned_text", "pos", "neu", "neg", "compound", "sentiment", "engine")
    result = df.copy()
    if result.empty:
        for col in output_cols:
            dtype = "object" if col in ("cleaned_text", "sentiment", "engine") else "float64"
            result[col] = pd.Series(dtype=dtype)
        return result

    active_engine, _ = resolve_engine(engine)
    if active_engine == "roberta":
        cleaned_texts = [clean_text(v) for v in result[text_col]]
        try:
            clf = get_roberta_pipeline()
            outputs = _run_roberta_batch(clf, cleaned_texts)
            scored = []
            for cleaned, raw_out in zip(cleaned_texts, outputs):
                pos, neu, neg, label, compound = _extract_roberta_scores(raw_out)
                scored.append(
                    {
                        "cleaned_text": cleaned,
                        "pos": pos,
                        "neu": neu,
                        "neg": neg,
                        "compound": compound,
                        "sentiment": label,
                        "engine": "roberta",
                    }
                )
        except ImportError:
            scored = [_analyze_with_vader(clean_text(v)) for v in result[text_col]]
    else:
        scored = [_analyze_with_vader(clean_text(v)) for v in result[text_col]]

    scored_df = pd.DataFrame(scored, index=result.index)
    for col in output_cols:
        result[col] = scored_df[col]
    return result
