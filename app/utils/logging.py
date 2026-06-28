from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from datetime import datetime

from app.config.settings import settings


def _default_log_dir() -> Path:
    # Logs folder at repo root
    return Path(__file__).resolve().parents[2] / "logs"


def setup_logging() -> None:
    """Configure app-wide logging.

    - Always logs to console.
    - Optionally logs to daily rotating file: logs/YYYY-MM-DD.log
    """
    log_dir = Path(getattr(settings, "log_dir", str(_default_log_dir())))
    log_dir.mkdir(parents=True, exist_ok=True)

    level_name = getattr(settings, "log_level", "INFO")
    level = getattr(logging, str(level_name).upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid duplicate handlers when running with reloaders
    if any(isinstance(h, TimedRotatingFileHandler) for h in root_logger.handlers):
        return

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    root_logger.addHandler(console)

    # Daily log files: logs/28june2026.log
    # Filename format requested by user: DDMonYYYY (e.g., 28june2026)
    when = "midnight"
    interval = 1
    backup_count = 14

    def _suffix(_time: float | None = None) -> str:
        # Use local time
        d = datetime.fromtimestamp(_time) if _time is not None else datetime.now()
        return d.strftime("%d%b%Y").lower()

    file_path_template = str(log_dir / "{date}.log")

    file_handler = TimedRotatingFileHandler(
        filename=file_path_template.format(date=_suffix()),
        when=when,
        interval=interval,
        backupCount=backup_count,
        encoding="utf-8",
        utc=False,
    )

    # Ensure we overwrite the naming pattern at rollover time
    # (TimedRotatingFileHandler uses suffix like .YYYY-MM-DD by default;
    # we accept default rollover naming but keep template as daily files).
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

