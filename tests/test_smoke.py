"""Smoke tests for project scaffolding (no dataset required)."""

from pathlib import Path

from src.data.load_data import load_config
from src.models.train import build_model
from src.utils.helpers import ensure_project_root_on_path


def test_config_loads():
    config = load_config()
    assert config["project"]["course_code"] == "AML-3403"
    assert "data" in config
    assert "models" in config


def test_build_supported_models():
    for name in ("logistic_regression", "random_forest", "xgboost"):
        model = build_model(name, n_jobs=1)
        assert model is not None


def test_project_layout_exists():
    root = ensure_project_root_on_path()
    expected = [
        root / "config" / "config.yaml",
        root / "src" / "data" / "load_data.py",
        root / "src" / "data" / "preprocess.py",
        root / "src" / "models" / "train.py",
        root / "src" / "models" / "evaluate.py",
        root / "notebooks",
        root / "weekly_report",
        root / "MOM",
    ]
    for path in expected:
        assert path.exists(), f"Missing expected path: {path}"


def test_gitignore_ignores_raw_csv_pattern():
    gitignore = Path(__file__).resolve().parents[1] / ".gitignore"
    text = gitignore.read_text(encoding="utf-8")
    assert "data/raw/*" in text
