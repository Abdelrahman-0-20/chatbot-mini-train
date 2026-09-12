"""Tests for the logging system (mygpt/logging_utils.py)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mygpt.config import default_config
from mygpt.logging_utils import (
    configure_logging,
    get_logger,
    suggested_log_path,
)


def test_get_logger_namespacing():
    log = get_logger("training.loop")
    assert log.name == "mygpt.training.loop"
    assert isinstance(log, logging.Logger)


def test_get_logger_rejects_non_string():
    with pytest.raises(TypeError, match="string"):
        get_logger(123)  # type: ignore[arg-type]


def test_configure_logging_rejects_bad_level():
    with pytest.raises(ValueError, match="log level"):
        configure_logging(level="LOUD")


def test_configure_logging_idempotent(tmp_path):
    configure_logging(level="INFO")
    root = logging.getLogger("mygpt")
    handlers_before = list(root.handlers)
    configure_logging(level="DEBUG")  # must replace, not duplicate
    assert root.level == logging.DEBUG
    assert len(root.handlers) == len(handlers_before)


def test_configure_logging_writes_to_file(tmp_path):
    log_file = tmp_path / "run.log"
    configure_logging(level="INFO", log_file=str(log_file))
    get_logger("test").info("hello world %d", 42)
    for h in logging.getLogger("mygpt").handlers:
        h.flush()
    assert log_file.is_file()
    assert "hello world 42" in log_file.read_text(encoding="utf-8")


def test_suggested_log_path_uses_run_name():
    cfg = default_config()
    cfg.training.run_name = "exp-01"
    path = suggested_log_path(cfg)
    assert Path(path) == Path("logs") / "exp-01.log"