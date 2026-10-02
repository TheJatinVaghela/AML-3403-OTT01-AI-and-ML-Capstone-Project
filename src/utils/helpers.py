"""
Shared helpers for notebooks and scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_root_on_path() -> Path:
    """
    Make `src` imports work from notebooks by adding project root to sys.path.
    """
    root = Path(__file__).resolve().parents[2]
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def project_path(*parts: str) -> Path:
    """Join path parts onto the repository root."""
    root = Path(__file__).resolve().parents[2]
    return root.joinpath(*parts)
