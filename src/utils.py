"""Shared helpers: configuration loading, seeding, paths and logging."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Repository root = parent of the src/ folder. All relative paths in the
# config are resolved against it, so scripts work from any working directory.
ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        path: Path to a config file. Defaults to ``config.yaml`` at the repo root.

    Returns:
        The configuration as a nested dictionary.
    """
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(cfg: dict[str, Any], key: str, filename: str | None = None) -> Path:
    """Return an absolute path for a ``paths`` entry in the config.

    Args:
        cfg: Loaded configuration.
        key: Key under ``cfg["paths"]`` that names a directory (e.g. ``"raw_dir"``).
        filename: Optional file name (or key under ``cfg["paths"]``) to join.

    Returns:
        Absolute path. Parent directories are created for output folders.
    """
    base = ROOT / cfg["paths"][key]
    base.mkdir(parents=True, exist_ok=True)
    if filename is None:
        return base
    filename = cfg["paths"].get(filename, filename)
    return base / filename


def set_seed(seed: int) -> None:
    """Fix every random number generator we use, for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_logger(name: str = "dengue") -> logging.Logger:
    """Return a module logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
