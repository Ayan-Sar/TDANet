"""
Logging utilities for TDANet experiments.

Provides structured logging to console and file with colour support.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "tdanet", level: int = logging.INFO) -> logging.Logger:
    """Return a named logger (creates it only once).

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging level (default INFO).

    Returns:
        Configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


def setup_logging(
    log_dir: Optional[Path] = None,
    log_name: str = "train.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """Set up root logger with both console and optional file handlers.

    Args:
        log_dir: Directory to write log file; if None, file logging is skipped.
        log_name: Log filename within ``log_dir``.
        level: Logging level.

    Returns:
        Root :class:`logging.Logger`.
    """
    logger = logging.getLogger("tdanet")
    logger.setLevel(level)
    formatter = logging.Formatter(_FMT, datefmt=_DATE_FMT)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / log_name, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
