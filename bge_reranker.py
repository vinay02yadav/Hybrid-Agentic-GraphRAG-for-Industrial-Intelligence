"""Reusable local BGE Reranker v2 M3 cross-encoder service."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from telemetry import record_timing

logger = logging.getLogger(__name__)
REQUIRED_RERANKER = "BAAI/bge-reranker-v2-m3"


def _device(policy: str) -> str:
    policy = (policy or "auto").lower()
    if policy == "cpu":
        return "cpu"
    if policy not in {"auto", "cuda", "mps"}:
        raise ValueError("reranker device must be one of: auto, cpu, cuda, mps")
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        cuda = mps = False
    if policy == "cuda":
        if not cuda:
            raise RuntimeError("CUDA was requested for the reranker but is unavailable")
        return "cuda"
    if policy == "mps":
        if not mps:
            raise RuntimeError("MPS was requested for the reranker but is unavailable")
        return "mps"
    return "cuda" if cuda else "mps" if mps else "cpu"


class LocalBGEReranker:
    """Scores query/passage pairs with a local SentenceTransformers CrossEncoder."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_length: int = 1024,
        batch_size: int = 16,
        model: Any | None = None,
    ):
        if model_name != REQUIRED_RERANKER:
            raise ValueError(f"This service only supports {REQUIRED_RERANKER!r}")
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be positive")
        self.model_name = model_name
        self.device = _device(device)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self._model = model
        self._lock = threading.RLock()
        self._load_error: str | None = None
        if self.device == "cuda":
            # Load eagerly so a missing CUDA runtime/model cannot silently fall
            # back to unreranked results later in a query.
            self._get_model()

    @property
    def status(self) -> str:
        if self._load_error:
            return f"unavailable: {self._load_error}"
        if self._model is None:
            return "not_loaded"
        return "ready"

    def _get_model(self):
        if self._model is not None:
            return self._model
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            from sentence_transformers import CrossEncoder
            model_kwargs = None
            if self.device == "cuda":
                import torch
                model_kwargs = {"torch_dtype": torch.float16}
            load_started = time.perf_counter()
            try:
                from embeddings import _load_model_with_cache_repair

                self._model = _load_model_with_cache_repair(
                    self.model_name,
                    lambda source: CrossEncoder(
                        source, device=self.device, max_length=self.max_length,
                        model_kwargs=model_kwargs,
                    ),
                )
            except Exception as exc:
                record_timing(
                    "local_model_load", time.perf_counter() - load_started,
                    operation="reranking", model=self.model_name, device=self.device,
                    status="error", error_type=type(exc).__name__,
                )
                raise
            record_timing(
                "local_model_load", time.perf_counter() - load_started,
                operation="reranking", model=self.model_name, device=self.device,
                status="ok",
            )
            return self._model
        except Exception as exc:
            self._load_error = f"could not load {self.model_name}: {exc}"
            raise RuntimeError(self._load_error) from exc

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return self.score_pairs([(str(query), str(passage)) for passage in passages])

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score heterogeneous query/passage pairs in one local model call."""
        if not pairs:
            return []
        started = time.perf_counter()
        pairs = [(str(query), str(passage)) for query, passage in pairs]
        try:
            model = self._get_model()  # Keep first-use model download/load out of inference timing.
            inference_started = time.perf_counter()
            with self._lock:
                values = model.predict(
                    pairs, batch_size=self.batch_size, show_progress_bar=False,
                    convert_to_numpy=True,
                )
            inference_seconds = time.perf_counter() - inference_started
            scores = np.asarray(values, dtype=np.float64).reshape(-1)
            if len(scores) != len(pairs) or not np.isfinite(scores).all():
                raise ValueError("Cross-encoder returned invalid pair scores")
            record_timing(
                "local_model_inference", inference_seconds, operation="reranking",
                candidate_count=len(pairs), model=self.model_name, device=self.device,
            )
            record_timing(
                "reranking", time.perf_counter() - started,
                candidate_count=len(pairs), model=self.model_name, device=self.device,
            )
            return [float(score) for score in scores]
        except Exception as exc:
            self._load_error = str(exc)
            raise
