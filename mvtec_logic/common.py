"""Shared helpers for MVTec logic-anomaly modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the project root when needed."""

    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def ensure_parent_dir(path_like: str | Path) -> Path:
    path = resolve_repo_path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def dump_json(data: Dict[str, Any], path_like: str | Path) -> Path:
    path = ensure_parent_dir(path_like)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def load_json(path_like: str | Path) -> Dict[str, Any]:
    path = resolve_repo_path(path_like)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def to_serializable(value: Any) -> Any:
    """Recursively convert numpy-style objects into JSON-serializable values."""

    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is required by this project
        np = None

    if np is not None:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()

    return value
