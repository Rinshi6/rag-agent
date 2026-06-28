from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from app.config.settings import settings


def _default_log_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "logs"


def setup_logging() -> None:
    """Configure app-wide logging.

    - Always logs to console.
    - Logs to daily rotating file using custom naming: logs/DDmonYYYY.log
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

    # Console Handler
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    root_logger.addHandler(console)

    # Base configuration for rotating file handler
    # Use a fixed base name so the handler can track state across days
    base_log_file = log_dir / "active.log"

    file_handler = TimedRotatingFileHandler(
        filename=str(base_log_file),
        when="midnight",
        interval=1,
        backupCount=14,
        encoding="utf-8",
        utc=False,
    )

    # Custom namer function to format rotated files as DDmonYYYY.log
    def custom_namer(default_name: str) -> str:
        # default_name looks like: /path/to/logs/active.log.YYYY-MM-DD
        path = Path(default_name)
        
        # Extract the date suffix appended by the handler (last 10 chars)
        date_part = path.suffix[1:]  # removes the dot, leaves "YYYY-MM-DD"
        
        try:
            # Parse the standard handler suffix and format to DDmonYYYY
            from datetime import datetime
            dt = datetime.strptime(date_part, "%Y-%m-%d")
            new_filename = f"{dt.strftime('%d%b%Y').lower()}.log"
            return str(path.parent / new_filename)
        except ValueError:
            # Fallback if the suffix doesn't match expected rotation format
            return default_name

    # Apply the custom namer logic
    file_handler.namer = custom_namer
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
