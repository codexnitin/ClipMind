"""Logging setup for ClipSage. Never log API keys or secret headers."""

import logging

from core.config import get_log_level

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging() -> None:
    """Configure root ClipSage logging once (safe across Streamlit reruns)."""
    root = logging.getLogger("clipsage")
    level_name = get_log_level()
    level = getattr(logging, level_name, logging.INFO)
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        root.addHandler(handler)
        root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `clipsage` namespace."""
    configure_logging()
    return logging.getLogger(f"clipsage.{name}")
