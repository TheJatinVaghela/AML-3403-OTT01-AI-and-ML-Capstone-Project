"""
Feature preparation helpers for fraud detection.

Starter note:
Many public fraud datasets (e.g. Kaggle creditcard.csv) already include
PCA-transformed features (V1–V28) plus Amount / Time. This module provides
light wrappers so feature steps stay consistent as the team experiments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_model_features(
    df: pd.DataFrame,
    *,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """Return modelling frame excluding optional columns (e.g. IDs)."""
    exclude = exclude or []
    keep = [c for c in df.columns if c not in exclude]
    return df[keep].copy()


def add_amount_log_feature(df: pd.DataFrame, amount_col: str = "Amount") -> pd.DataFrame:
    """
    Optional derived feature: log1p(Amount).

    Useful when Amount is heavily skewed; no-op if column is missing.
    """
    out = df.copy()
    if amount_col in out.columns:
        out[f"{amount_col}_log1p"] = np.log1p(out[amount_col].clip(lower=0))
    return out
