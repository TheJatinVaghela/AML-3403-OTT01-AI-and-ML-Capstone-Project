"""
Load project configuration and raw fraud-detection datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML project configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def get_raw_data_path(config: dict[str, Any] | None = None) -> Path:
    """Return expected path to the raw transaction CSV."""
    cfg = config or load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_data"]
    return raw_dir / cfg["data"]["filename"]


def load_raw_dataset(
    config: dict[str, Any] | None = None,
    filepath: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load the raw credit card transaction dataset.

    Place the selected dataset CSV under data/raw/ and update
    config/config.yaml (data.filename / data.target_column) if needed.
    """
    cfg = config or load_config()
    path = Path(filepath) if filepath else get_raw_data_path(cfg)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "1. Download a suitable credit card fraud dataset.\n"
            "2. Place the CSV under data/raw/.\n"
            "3. Update config/config.yaml if the filename differs."
        )

    df = pd.read_csv(path)
    target = cfg["data"]["target_column"]
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found in dataset. "
            f"Available columns: {list(df.columns)}"
        )
    return df


def summarize_dataset(df: pd.DataFrame, target_column: str = "Class") -> dict[str, Any]:
    """Return a compact summary useful for EDA and reports."""
    summary: dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    if target_column in df.columns:
        class_counts = df[target_column].value_counts(dropna=False).to_dict()
        total = max(len(df), 1)
        summary["class_distribution"] = class_counts
        summary["fraud_rate"] = float(class_counts.get(1, 0) / total)
    return summary
