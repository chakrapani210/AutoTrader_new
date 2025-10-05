from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

DEFAULT_LOG_LEVEL = os.environ.get("AUTOTRADER_LOG_LEVEL", "INFO").upper()
DEFAULT_LOG_FILE = os.environ.get("AUTOTRADER_LOG_FILE", "runlog.txt")

_LEVEL_MAP = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}

def setup_logging(level: str | int = DEFAULT_LOG_LEVEL, log_file: str = DEFAULT_LOG_FILE) -> logging.Logger:
    """Configure app-wide logging with console + rotating file handler.

    - Level can be string or numeric.
    - File handler rotates at ~5MB, keep 3 backups.
    """
    logger = logging.getLogger("autotrader")
    if logger.handlers:
        # Already configured
        return logger

    if isinstance(level, str):
        level = _LEVEL_MAP.get(level.upper(), logging.INFO)

    logger.setLevel(level)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch_fmt = logging.Formatter("[%(levelname)s] %(asctime)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    ch.setFormatter(ch_fmt)

    # File handler
    fh = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3)
    fh.setLevel(level)
    fh_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fh_fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)

    logger.debug("Logging initialized")
    return logger
