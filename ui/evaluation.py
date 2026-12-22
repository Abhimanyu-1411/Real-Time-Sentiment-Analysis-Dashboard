"""Evaluation tab showing VADER benchmark, confusion matrix, errors, and optional RoBERTa check."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import analyzer
from config import SAMPLE_CSV_PATH
from evaluate_vader import LABELS as EVAL_LABELS, evaluate_dataset


@st.cache_data(show_spinner=False)
def _cached_evaluation():
    return evaluate_dataset(SAMPLE_CSV_PATH)


def render_evaluation_tab() -> None:
    st.subheader("VADER Evaluation Benchmark")
    st.caption(
        "Evaluated strictly on `text` from `data/sample_posts.csv` (60 AI-written social media posts); "
        "`true_label` is dropped before scoring."
    )
    results = _cached_evaluation()

    st.markdown(
        f"""
        <div class="pulse-summary" style="max-width: 420px; margin-bottom: 0.75rem;">
            <div class="pulse-row"><span class="pulse-label">Accuracy</span><span class="pulse-num">{results['accuracy']:.1%}</span></div>
            <div class="pulse-row"><span class="pulse-label">Correct</span><span class="pulse-num pulse-teal">{results['correct']} / {results['total']}</span></div>
            <div class="pulse-row"><span class="pulse-label">Errors</span><span class="pulse-num pulse-coral">{len(results['misclassified'])}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.markdown("**Confusion Matrix**")
        cm = results["confusion_matrix"]
        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale=["#FAF9F6", "#99DDD5", "#0D9488"],
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig.update_layout(
            height=300,
            margin=dict(l=16, r=16, t=20, b=16),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#1E1E2E"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("**Per-Class Metrics**")
        metrics_rows = [
            {
                "Class": label,
                "Precision": round(results["per_class"][label]["precision"], 2),
                "Recall": round(results["per_class"][label]["recall"], 2),
                "F1": round(results["per_class"][label]["f1"], 2),
                "Support": results["per_class"][label]["support"],
            }
            for label in EVAL_LABELS
        ]
        st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

    st.markdown("**Sample Misclassified Posts (Sarcasm & Mixed Opinions)**")
    errors = results["misclassified"][["id", "true_label", "sentiment", "compound", "text"]].copy()
    errors["compound"] = errors["compound"].map(lambda v: round(float(v), 3))
    st.dataframe(errors.head(12), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Optional Model Comparison: VADER vs. Transformer (RoBERTa)**")
    if not analyzer.is_roberta_available():
        st.info(
            "Optional heavy dependency not installed. To compare VADER against "
            "`cardiffnlp/twitter-roberta-base-sentiment-latest`, run:\n\n"
            "`pip install -r requirements-roberta.txt`"
        )
    else:
        st.caption("`transformers` is installed. Run a side-by-side accuracy check on the 60 sample posts.")
        if st.button("Run RoBERTa comparison"):
            with st.spinner(f"Running {analyzer.ROBERTA_MODEL_NAME}..."):
                clf = analyzer.get_roberta_pipeline()
                sample_df = pd.read_csv(SAMPLE_CSV_PATH)
                outputs = analyzer._run_roberta_batch(clf, [analyzer.clean_text(t) for t in sample_df["text"]])
                preds = [analyzer._extract_roberta_scores(out)[3] for out in outputs]
                rob_acc = sum(p == t for p, t in zip(preds, sample_df["true_label"])) / len(sample_df)
                st.success(f"RoBERTa accuracy: **{rob_acc:.1%}** vs. VADER: **{results['accuracy']:.1%}**")
