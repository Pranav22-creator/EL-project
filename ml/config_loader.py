"""Configuration loader and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML configuration and ensure required directories exist."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_project_dirs(config: Dict[str, Any]) -> Dict[str, Path]:
    """Create standard output directories without altering raw data."""
    dirs = {
        "raw_dir": resolve_path(config["dataset"]["raw_dir"]),
        "processed_dir": resolve_path(config["dataset"]["processed_dir"]),
        "xgboost_model_dir": resolve_path(config["paths"]["xgboost_model_dir"]),
        "preprocessing_dir": resolve_path(config["paths"]["preprocessing_dir"]),
        "metadata_dir": resolve_path(config["paths"]["metadata_dir"]),
        "metrics_dir": resolve_path(config["paths"]["metrics_dir"]),
        "figures_dir": resolve_path(config["paths"]["figures_dir"]),
        "validation_report_dir": resolve_path(config["paths"]["validation_report_dir"]),
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs

