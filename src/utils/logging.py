"""Logging setup and utilities."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

_console = Console()


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    rich_output: bool = True,
) -> None:
    """Configure the root logger for the pipeline.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional path to write logs to a file.
        rich_output: Whether to use Rich for formatted console output.
    """
    handlers: list[logging.Handler] = []

    if rich_output:
        handlers.append(
            RichHandler(
                console=_console,
                show_time=True,
                show_path=False,
                markup=True,
            )
        )
    else:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        handlers.append(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=handlers,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Get a named logger instance.

    Args:
        name: Logger name, typically ``__name__``.

    Returns:
        Configured logger.
    """
    return logging.getLogger(name)
