"""
Logging configuration for the trading research platform
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger
from core.config import config


def setup_logging(
    level: Optional[str] = None,
    log_file: Optional[Path] = None,
    rotation: Optional[str] = None,
    retention: Optional[str] = None
) -> None:
    """
    Configure logging for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file
        rotation: Log rotation (e.g., "100 MB", "1 week")
        retention: Log retention period (e.g., "30 days", "3 months")
    """
    # Remove default logger
    logger.remove()

    # Use config values if not provided
    level = level or config.logging.level
    log_file = log_file or config.logging.file_path
    rotation = rotation or config.logging.rotation
    retention = retention or config.logging.retention

    # Console handler
    if config.logging.console:
        logger.add(
            sys.stdout,
            format=config.logging.format,
            level=level,
            colorize=True,
            backtrace=True,
            diagnose=True
        )

    # File handler
    if config.logging.file:
        # Ensure log directory exists
        log_file.parent.mkdir(parents=True, exist_ok=True)

        logger.add(
            str(log_file),
            format=config.logging.format,
            level=level,
            rotation=rotation,
            retention=retention,
            compression="zip",
            backtrace=True,
            diagnose=True
        )


def get_logger(name: str) -> logger:
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Configured logger instance
    """
    return logger.bind(name=name)


# Pre-configure logging on module import
setup_logging()


# Convenience loggers for different modules
data_logger = get_logger("data")
backtest_logger = get_logger("backtest")
strategy_logger = get_logger("strategy")
ml_logger = get_logger("ml")
rl_logger = get_logger("rl")
api_logger = get_logger("api")


__all__ = [
    "setup_logging", "get_logger",
    "data_logger", "backtest_logger", "strategy_logger",
    "ml_logger", "rl_logger", "api_logger"
]
