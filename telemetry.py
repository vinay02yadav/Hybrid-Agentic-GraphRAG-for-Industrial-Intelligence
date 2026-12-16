"""Thread-safe JSONL timing telemetry with consistent millisecond units."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import contextvars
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
    "query_id", "evaluation_job_id", "plan_id", "parent_stage", "phase", "context_tokens",
    "output_tokens", "total_tokens", "finish_reason", "claim_count", "expected_claim_count",
    "returned_claim_count", "missing_claim_indexes", "review_batch_count", "review_retries",
    "coverage_gap_count", "coverage_recovery_status", "grounding_failure_stage",
    "candidate_pool_count", "selected_chunk_count", "provider", "model_role",
}
_trace_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "plantops_trace_context", default={}
)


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
    try:
        scoped_metadata = dict(_trace_context.get())
        scoped_metadata.update(metadata)
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": str(stage)[:128],
            "duration_ms": round(max(0.0, float(duration_seconds)) * 1000.0, 3),
        }
        for key, value in scoped_metadata.items():
            if key not in _ALLOWED_FIELDS or value is None or not isinstance(value, (str, int, float, bool)):
                continue
            event[key] = value[:128] if isinstance(value, str) else value
        path = telemetry_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _write_lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
    except Exception:
        # Metrics are observational. A bad path, serialization issue, or
        # filesystem error must never fail the RAG request that recorded it.
        logger.exception("Unable to append timing event for stage %s", stage)


def log_latency(func):
    """Measure a function in milliseconds, recording success and failure."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        trace = dict(_trace_context.get())
        values = [*args, *kwargs.values()]
        for value in values:
            if not isinstance(value, dict):
                continue
            for field in ("query_id", "evaluation_job_id", "plan_id", "attempt", "phase"):
                item = value.get(field)
                if isinstance(item, (str, int, float, bool)) and item != "":
                    trace[field] = item
        token = _trace_context.set(trace)
        try:
            return func(*args, **kwargs)
        finally:
            try:
                record_timing(func.__name__, time.perf_counter() - started)
            finally:
                _trace_context.reset(token)
    return wrapper


class trace_context:
    """Temporarily attach safe request identifiers to nested timing events."""

    def __init__(self, **metadata: Any):
        self.metadata = metadata
        self.token = None

    def __enter__(self):
        merged = dict(_trace_context.get())
        merged.update({
            key: value for key, value in self.metadata.items()
            if key in _ALLOWED_FIELDS and value not in (None, "")
        })
        self.token = _trace_context.set(merged)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.token is not None:
            _trace_context.reset(self.token)
