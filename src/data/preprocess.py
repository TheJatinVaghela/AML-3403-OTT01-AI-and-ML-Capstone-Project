"""
Preprocess credit card transaction data for fraud classification.

Pipeline stages (aligned with proposal Section 6.2):
- Inspect / clean quality issues
- Handle missing values
- Optional duplicate removal
- Feature/target split
- Train / validation / test split
- Feature scaling
- Optional class-imbalance handling (SMOTE / undersample)
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


def clean_dataframe(
    df: pd.DataFrame,
    *,
    handle_missing: bool = True,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Basic cleaning before modelling."""
    cleaned = df.copy()
    if drop_duplicates:
        cleaned = cleaned.drop_duplicates()
    if handle_missing:
        # Numeric columns: median imputation keeps simple baseline reproducible
        numeric_cols = cleaned.select_dtypes(include="number").columns
        for col in numeric_cols:
            if cleaned[col].isna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
        # Non-numeric: drop remaining rows with nulls for starter simplicity
        cleaned = cleaned.dropna()
    return cleaned.reset_index(drop=True)


def split_features_target(
    df: pd.DataFrame,
    target_column: str = "Class",
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors (X) from fraud label (y)."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")
    x = df.drop(columns=[target_column])
    y = df[target_column].astype(int)
    return x, y


def train_test_val_split(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = 0.2,
    validation_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Stratified train / validation / test split.

    validation_size is taken from the remaining training portion after the
    initial test split so class proportions stay closer to the original set.
    """
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Convert absolute validation fraction of full data into fraction of train_full
    relative_val = validation_size / max(1.0 - test_size, 1e-8)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=relative_val,
        random_state=random_state,
        stratify=y_train_full,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def get_scaler(name: str = "standard"):
    """Instantiate a scaler by config name."""
    key = name.lower()
    if key not in SCALERS:
        raise ValueError(f"Unknown scaler '{name}'. Choose from: {list(SCALERS)}")
    return SCALERS[key]()


def scale_features(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    scaler_name: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Any]:
    """Fit scaler on train only; transform train/val/test."""
    scaler = get_scaler(scaler_name)
    x_train_s = pd.DataFrame(
        scaler.fit_transform(x_train),
        columns=x_train.columns,
        index=x_train.index,
    )
    x_val_s = pd.DataFrame(
        scaler.transform(x_val),
        columns=x_val.columns,
        index=x_val.index,
    )
    x_test_s = pd.DataFrame(
        scaler.transform(x_test),
        columns=x_test.columns,
        index=x_test.index,
    )
    return x_train_s, x_val_s, x_test_s, scaler


def balance_training_data(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    method: str = "smote",
    sampling_strategy: str | float = "auto",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Address class imbalance on the training set only.

    method options:
    - none: return unchanged
    - smote: Synthetic Minority Over-sampling
    - undersample: Random under-sampling of majority class
    - class_weight: no resampling (handled later in the model)
    """
    method = method.lower()
    if method in {"none", "class_weight"}:
        return x_train, y_train

    if method == "smote":
        sampler = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
    elif method == "undersample":
        sampler = RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
    else:
        raise ValueError(
            f"Unknown imbalance method '{method}'. "
            "Use: none | smote | undersample | class_weight"
        )

    x_res, y_res = sampler.fit_resample(x_train, y_train)
    x_res = pd.DataFrame(x_res, columns=x_train.columns)
    y_res = pd.Series(y_res, name=y_train.name)
    return x_res, y_res


def preprocess_pipeline(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    End-to-end preprocessing helper used by notebooks / training scripts.

    Returns a dictionary with train/val/test splits, scaler, and metadata.
    """
    pre_cfg = config.get("preprocessing", {})
    data_cfg = config.get("data", {})
    imb_cfg = config.get("imbalance", {})

    cleaned = clean_dataframe(
        df,
        handle_missing=pre_cfg.get("handle_missing", True),
        drop_duplicates=pre_cfg.get("drop_duplicates", True),
    )
    x, y = split_features_target(cleaned, data_cfg.get("target_column", "Class"))
    x_train, x_val, x_test, y_train, y_val, y_test = train_test_val_split(
        x,
        y,
        test_size=data_cfg.get("test_size", 0.2),
        validation_size=data_cfg.get("validation_size", 0.1),
        random_state=data_cfg.get("random_state", 42),
    )

    scaler = None
    if pre_cfg.get("scale_features", True):
        x_train, x_val, x_test, scaler = scale_features(
            x_train,
            x_val,
            x_test,
            scaler_name=pre_cfg.get("scaler", "standard"),
        )

    x_train_bal, y_train_bal = balance_training_data(
        x_train,
        y_train,
        method=imb_cfg.get("method", "smote"),
        sampling_strategy=imb_cfg.get("sampling_strategy", "auto"),
        random_state=data_cfg.get("random_state", 42),
    )

    return {
        "x_train": x_train_bal,
        "x_val": x_val,
        "x_test": x_test,
        "y_train": y_train_bal,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler,
        "n_original_rows": len(df),
        "n_cleaned_rows": len(cleaned),
        "train_class_counts": y_train_bal.value_counts().to_dict(),
    }
