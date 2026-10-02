"""
Evaluate fraud-detection models with imbalance-aware metrics.

Aligned with proposal Section 6.5:
precision, recall, F1-score, ROC-AUC, PR-AUC, confusion matrix.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def predict_labels(model: Any, x) -> Any:
    """Return hard class predictions."""
    return model.predict(x)


def predict_proba_positive(model: Any, x) -> Any:
    """Return probability of the positive (fraud) class when available."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        # Fallback: scale decision scores roughly to [0, 1] via rank order
        scores = model.decision_function(x)
        ranked = pd.Series(scores).rank(method="average").to_numpy()
        return ranked / ranked.max()
    raise AttributeError("Model does not support probability or decision scores.")


def compute_classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, float]:
    """Compute core metrics for fraud detection reporting."""
    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        metrics["average_precision"] = float(average_precision_score(y_true, y_proba))
    return metrics


def evaluate_model(model: Any, x, y_true) -> dict[str, Any]:
    """Full evaluation bundle for notebooks and reports."""
    y_pred = predict_labels(model, x)
    y_proba = None
    try:
        y_proba = predict_proba_positive(model, x)
    except AttributeError:
        pass

    metrics = compute_classification_metrics(y_true, y_pred, y_proba)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def plot_confusion_matrix(
    cm,
    *,
    labels: tuple[str, str] = ("Legitimate", "Fraud"),
    title: str = "Confusion Matrix",
    save_path: str | None = None,
):
    """Plot and optionally save a confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def compare_models(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """
    Build a comparison table from {model_name: metrics_dict}.

    Example:
        compare_models({
            "random_forest": {"precision": 0.9, "recall": 0.8, "f1": 0.85},
            "xgboost": {"precision": 0.92, "recall": 0.78, "f1": 0.84},
        })
    """
    frame = pd.DataFrame(results).T
    return frame.sort_values(by="f1", ascending=False)
