"""
Global logger configuration utilities for the application.

This module provides a centralized logging configuration that can be used
throughout the application. It sets up a consistent logging format and
can be easily imported and used in any module.
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from typing import Optional


# Global logger configuration
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_LEVEL = logging.INFO
GLOBAL_LOGGER_NAME = "intellirag"
LOG_DIR = os.path.join("db", "log")
LOG_FILE = os.path.join(LOG_DIR, "app.log")
LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
LOG_BACKUP_COUNT = 3


def setup_logger(
    name: Optional[str] = None,
    level: int = DEFAULT_LOG_LEVEL,
    format_string: str = LOG_FORMAT,
    date_format: str = LOG_DATE_FORMAT
) -> logging.Logger:
    """
    Set up and configure a logger with the specified settings.
    
    Args:
        name: Logger name (typically __name__ of the calling module).
              If None, uses the root logger.
        level: Logging level (default: INFO).
        format_string: Format string for log messages.
        date_format: Format string for timestamps.
    
    Returns:
        Configured logger instance.
    """
    # Always configure and return the *same* named logger so the whole app
    # shares a single logger instance.
    logger_name = name or GLOBAL_LOGGER_NAME
    logger = logging.getLogger(logger_name)

    # Only configure if not already configured (prevents duplicate handlers)
    if not logger.handlers:
        logger.setLevel(level)

        # Create formatter
        formatter = logging.Formatter(format_string, date_format)

        # Create console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # Create rotating file handler
        os.makedirs(LOG_DIR, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Prevent propagation to root logger to avoid duplicate logs
        logger.propagate = False
        

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance. If the logger hasn't been configured yet,
    it will be configured with default settings.
    
    This is the recommended way to get a logger in the application.
    
    Args:
        name: Logger name (typically __name__ of the calling module).
              If None, uses the root logger.
    
    Returns:
        The single, shared logger instance for the whole app.
    
    Example:
        ```python
        from app.utils.logger_utils import get_logger
        
        logger = get_logger(__name__)
        logger.info("This is a log message")
        ```
    """
    # We ignore the `name` parameter for the actual logger identity so that
    # every call site gets the *same* logger instance. This keeps your existing
    # call pattern `get_logger(__name__)` working while still enforcing a
    # global logger.
    return logger


# Configure global logger on module import so it can be imported and reused
logger = setup_logger(GLOBAL_LOGGER_NAME)

