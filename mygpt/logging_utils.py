"""Logging system for MYGPT (Engineering Rule: no silent failures).

Design:
  * A single package-level logger `get_logger(name)` configured once;
  * Console handler (human-readable, colour-free, process-safe) +
    optional rotating file handler under logs/ — one file per run;
  * Metrics (loss, lr, throughput, ...) are *not* logged through Python
    logging: they go to structured CSV/JSON experiment files (Phase 14)
    so they can be plotted and compared. `log` here is for humans.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from mygpt.config import Config

# The root logger for this package. `get_logger()` returns children of it so
# `mygpt`, `model`, `training`, ... each get namespaced, filterable loggers.
_PACKAGE_LOGGER = "mygpt"

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_CONFIGURED = False


def _basic_handlers() -> list:
    return [logging.StreamHandler(stream=sys.stdout)]


def configure_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    config: Optional[Config] = None,
) -> None:
    """Configure the package logging once.

    Parameters
    ----------
    level:
        'DEBUG' | 'INFO' | 'WARNING' | 'ERROR' for the console.
    log_file:
        Optional path; a RotatingFileHandler is attached (5 MB x 3 backups).
    config:
        If given, its training.out_dir/run_name seed a default log path
        under logs/. Explicit `log_file` wins over this.
    """
    numeric = getattr(logging, str(level).upper(), None)
    if not isinstance(numeric, int):
        raise ValueError(f"Unknown log level: {level!r}")

    root = logging.getLogger(_PACKAGE_LOGGER)
    root.setLevel(numeric)
    root.handlers.clear()  # idempotent: reconfiguring replaces handlers

    fmt = logging.Formatter(_FORMAT, datefmt=_DATE_FMT)

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    if log_file is None and config is not None:
        log_file = suggested_log_path(config)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_h = RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_h.setFormatter(fmt)
        root.addHandler(file_h)

    root.propagate = False  # avoid double logging via the root logger


def get_logger(name: str = "") -> logging.Logger:
    """A namespaced logger under the mygpt package.

    Example: get_logger("training.loop") -> 'mygpt.training.loop'
    """
    if not isinstance(name, str):
        raise TypeError(f"logger name must be a string, got {type(name).__name__}")
    leaf = f".{name}" if name else ""
    return logging.getLogger(_PACKAGE_LOGGER + leaf)


def suggested_log_path(config: Config) -> str:
    """logs/<run_name>.log — the default place for a run's human log."""
    run = config.training.run_name or f"run-seed{config.training.seed}"
    return str(Path("logs") / f"{run}.log")


__all__ = ["configure_logging", "get_logger", "suggested_log_path"]