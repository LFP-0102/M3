"""colorlog-based logging setup (pattern from XJTU-ODPlatform, adapted to M3).

Console handler uses a compact colored format; an optional file handler is
added when ``base_path`` is given.  Handlers are attached to the logger once
per process.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from colorlog import ColoredFormatter

ROOT_LOGGER_NAME: str = "m3_platform"

_LOG_FMT = "%(asctime)s - %(name)s - %(levelname)-8s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s"
_CONSOLE_FMT = (
    "%(log_color)s%(asctime)s%(reset)s "
    "%(log_color)s[%(levelname)-8s]%(reset)s "
    "%(cyan)s%(filename)-25s%(reset)s:%(blue)s%(lineno)-4d%(reset)s "
    "%(log_color)s| %(message)s%(reset)s"
)


def get_logger(
    base_path: Path | None = None,
    log_type: str = "general",
    logger_name: str = ROOT_LOGGER_NAME,
    log_level: int = logging.INFO,
    run_id: str | None = None,
) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    logger.propagate = False

    console_formatter = ColoredFormatter(
        _CONSOLE_FMT,
        datefmt="%Y-%m-%d %H:%M:%S",
        log_colors={
            "DEBUG": "white",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red,bg_white",
        },
        style="%",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    if base_path is not None:
        log_dir = Path(base_path) / log_type
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:21]
        prefix = log_type.replace("_", "-")
        file_name = f"{prefix}-{run_id or timestamp}.log"
        file_handler = logging.FileHandler(log_dir / file_name, encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(_LOG_FMT, datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(file_handler)
        logger.info("日志文件: %s", log_dir / file_name)

    return logger
