"""Logging helpers for MatchVision AI."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
)


def configure_logging(level: str = "INFO", log_dir: str | Path = "outputs/logs") -> None:
    """Configure root logging once for console + file handlers."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    level_value = getattr(logging, level.upper(), logging.INFO)
    root_logger.setLevel(level_value)

    formatter = logging.Formatter(_LOG_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_path / "matchvision.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging initialized at level=%s, log_dir=%s", level.upper(), log_path
    )
