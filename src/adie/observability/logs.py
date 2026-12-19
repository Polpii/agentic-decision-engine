"""Structured JSON logs."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import Any

_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload |= {k: v for k, v in vars(record).items() if k not in _STANDARD}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("adie")
    logger.handlers = [handler]
    logger.setLevel(os.environ.get("ADIE_LOG_LEVEL", "INFO").upper())
    logger.propagate = False


def langsmith_enabled() -> bool:
    """LangChain and LangGraph send traces to LangSmith by themselves when this is true."""
    flag = os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
    return flag and bool(os.environ.get("LANGSMITH_API_KEY"))
