"""Dönen dosya + konsol loglaması."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from backend.config import Config

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_HANDLER_MARK = "_yerel_pdf_rag_handler"


def setup_logging(config: Config) -> None:
    """Kök logger'a dosya ve konsol çıktısı ekler; tekrar çağrılırsa çoğaltmaz."""
    config.paths.log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(config.logging.level)

    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = RotatingFileHandler(
        config.paths.log_dir / config.logging.file_name,
        maxBytes=config.logging.max_bytes,
        backupCount=config.logging.backup_count,
        encoding="utf-8",
    )
    console_handler = logging.StreamHandler()

    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_MARK, True)
        root.addHandler(handler)
