"""Small in-process operational counters with no query-text retention."""

from __future__ import annotations

import json
import logging
from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock

import numpy as np

LOGGER = logging.getLogger("mathrank.serving")


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    LOGGER.handlers.clear()
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", {})
        return json.dumps(
            {
                "timestamp_utc": datetime.fromtimestamp(
                    record.created, timezone.utc
                ).isoformat(),
                "level": record.levelname,
                "event": record.getMessage(),
                **fields,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def log_event(event: str, **fields: object) -> None:
    LOGGER.info(event, extra={"fields": fields})


class ServiceMetrics:
    def __init__(self) -> None:
        self.lock = Lock()
        self.requests = 0
        self.errors = 0
        self.by_method: dict[str, int] = defaultdict(int)
        self.latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=2000)
        )

    def record(self, method: str, status: int, latency_ms: float) -> None:
        with self.lock:
            self.requests += 1
            self.errors += int(status >= 400)
            self.by_method[method] += 1
            self.latencies[method].append(float(latency_ms))

    def snapshot(self) -> dict:
        with self.lock:
            samples = {
                method: list(values) for method, values in self.latencies.items()
            }
            return {
                "search_requests": self.requests,
                "search_errors": self.errors,
                "by_method": dict(self.by_method),
                "latency_ms": {
                    method: {
                        "p50": float(np.percentile(values, 50)),
                        "p95": float(np.percentile(values, 95)),
                        "sample_size": len(values),
                    }
                    for method, values in samples.items()
                    if values
                },
            }
