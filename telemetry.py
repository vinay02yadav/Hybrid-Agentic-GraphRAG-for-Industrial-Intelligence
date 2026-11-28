"""Thread-safe JSONL timing telemetry with consistent millisecond units."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any

logger = logging.getLogger("performance")
_write_lock = threading.Lock()
_DEFAULT_PATH = Path(__file__).with_name("latency_metrics.jsonl")
_COLAB_DRIVE_PATH = Path("/content/drive/MyDrive/CorrectiveRAG/latency_metrics.jsonl")
_ALLOWED_FIELDS = {
    "item_count", "items_per_second", "model", "device", "status", "result_count",
    "candidate_count", "active_chunk_count", "entity_count", "llm_calls", "llm_failures",
    "llm_retries", "evaluation_status", "vector_result_count", "graph_result_count",
    "operation", "input_tokens", "output_items", "metric", "error_type", "http_status",
    "retry_after_seconds", "failure_count", "attempt", "persistent", "output_token_limit",
}


def telemetry_file_path() -> Path:
    """Return the configured append-only log path, preferring persistent Colab Drive."""
    configured = os.getenv("LATENCY_METRICS_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    if _COLAB_DRIVE_PATH.parent.is_dir():
        return _COLAB_DRIVE_PATH
    return _DEFAULT_PATH


def record_timing(stage: str, duration_seconds: float, **metadata: Any) -> None:
    """Append one sanitized timing event; never include content or credentials."""
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": str(stage),
        "duration_ms": round(max(0.0, float(duration_seconds)) * 1000.0, 3),
    }
    for key, value in metadata.items():
        if key not in _ALLOWED_FIELDS or value is None or not isinstance(value, (str, int, float, bool)):
            continue
        event[key] = value[:128] if isinstance(value, str) else value
    path = telemetry_file_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _write_lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
    except OSError:
        logger.exception("Unable to append timing event for stage %s", stage)


def log_latency(func):
    """Measure a function in milliseconds, recording success and failure."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            record_timing(func.__name__, time.perf_counter() - started)
    return wrapper
