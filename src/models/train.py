"""
Train candidate fraud-detection classifiers.

Candidate algorithms are configurable in config/config.yaml and selected
based on experimental results (proposal Section 6.4).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_model(
    name: str,
    *,
    random_state: int = 42,
    n_jobs: int = -1,
    use_class_weight: bool = False,
) -> Any:
    """Instantiate a model by short name."""
    key = name.lower().strip()
    class_weight = "balanced" if use_class_weight else None

    if key in {"logistic_regression", "logreg", "lr"}:
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    if key in {"random_forest", "rf"}:
        return RandomForestClassifier(
            n_estimators=200,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    if key in {"xgboost", "xgb"}:
        # scale_pos_weight can be set by caller after inspecting class ratio
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=n_jobs,
        )

    raise ValueError(
        f"Unsupported model '{name}'. "
        "Supported: logistic_regression | random_forest | xgboost"
    )


def train_model(model: Any, x_train, y_train) -> Any:
    """Fit model on training features/labels."""
    model.fit(x_train, y_train)
    return model


def save_model(model: Any, filename: str = "fraud_model.joblib") -> Path:
    """Persist a trained model under models/."""
    out_dir = PROJECT_ROOT / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    joblib.dump(model, path)
    return path


def load_model(filename: str = "fraud_model.joblib") -> Any:
    """Load a previously saved model from models/."""
    path = PROJECT_ROOT / "models" / filename
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)
