"""Core harness, driver interface and metrics for fhe-dnn-bench."""

from pathlib import Path

__version__ = "0.1.0"

#: Repository root (utils/ lives directly under it).
REPO_ROOT = Path(__file__).resolve().parent.parent

__all__ = ["REPO_ROOT", "__version__"]
