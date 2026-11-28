"""Shared local BGE-M3 dense embedding service.

SentenceTransformers loads the model's published pooling configuration. This
adapter does not create a custom pooling layer or substitute another model.
"""
from __future__ import annotations

import logging
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings

from telemetry import record_timing

logger = logging.getLogger(__name__)
REQUIRED_MODEL = "BAAI/bge-m3"
EXPECTED_DIMENSION = 1024


def _is_corrupt_model_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in (
        "pop from empty list",
        "error while deserializing header",
        "header too large",
        "safetensors_rust",
        "invalid load key",
        "unexpected eof",
        "pickle data was truncated",
    ))


def _model_repair_directory(model_name: str) -> Path:
    hf_home = os.getenv("HF_HOME", "").strip()
    root = Path(hf_home).expanduser() if hf_home else Path.home() / ".cache" / "huggingface"
    return root / "repairs" / model_name.replace("/", "--")


def _load_model_with_cache_repair(model_name: str, loader):
    """Load a Hub model and recover recognized corrupt weights in clean local storage.

    Successful repairs are marked and reused on later app initializations. The
    original cache is never deleted; a failed repair reports its underlying
    download/load error instead of hiding it.
    """
    repair_dir = _model_repair_directory(model_name)
    marker = repair_dir / ".model_load_verified"

    if marker.is_file():
        try:
            return loader(str(repair_dir))
        except Exception as cached_repair_error:
            if not _is_corrupt_model_error(cached_repair_error):
                raise
            shutil.rmtree(repair_dir, ignore_errors=True)

    try:
        return loader(model_name)
    except IndexError as exc:
        if not _is_corrupt_model_error(exc):
            raise
        logger.warning(
            "Detected corrupt checkpoint for %s; downloading a clean local snapshot",
            model_name,
        )
    except Exception as exc:
        if not _is_corrupt_model_error(exc):
            raise
        logger.warning(
            "Detected corrupt checkpoint for %s (%s); downloading a clean local snapshot",
            model_name, type(exc).__name__,
        )

    # Only a recognized corrupt-weight error reaches this point. Download to
    # a clean local directory, separate from a Drive-backed or stale Hub cache.
    shutil.rmtree(repair_dir, ignore_errors=True)
    repair_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download

        fresh_snapshot = snapshot_download(
            repo_id=model_name,
            local_dir=str(repair_dir),
            force_download=True,
        )
        model = loader(str(fresh_snapshot))
        marker.touch()
        return model
    except Exception as retry_exc:
        detail = re.sub(r"https?://\S+", "[URL]", str(retry_exc)).strip()
        raise RuntimeError(
            f"{model_name} has a corrupt cached checkpoint and clean download/reload "
            f"failed ({type(retry_exc).__name__}: {detail[:500]})."
        ) from retry_exc


def _load_sentence_transformer(model_name: str, device: str, model_kwargs):
    """Load BGE-M3 through the shared corruption-aware Hub loader."""
    return _load_model_with_cache_repair(
        model_name,
        lambda source: SentenceTransformer(
            source, device=device, model_kwargs=model_kwargs,
        ),
    )


def _select_device(policy: str) -> str:
    policy = (policy or "auto").lower()
    if policy in {"cpu", "cuda", "mps"}:
        try:
            import torch
        except ImportError as exc:
            if policy != "cpu":
                raise RuntimeError(f"Device {policy!r} requested but torch is unavailable") from exc
            return "cpu"
        available = {
            "cpu": True,
            "cuda": bool(torch.cuda.is_available()),
            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        }
        if not available[policy]:
            raise RuntimeError(f"Device {policy!r} was requested but is unavailable")
        return policy
    if policy != "auto":
        raise ValueError("embedding device must be one of: auto, cpu, cuda, mps")
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class LocalSentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible dense document/query embeddings for BGE-M3."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_seq_length: int = 8192,
        batch_size: int = 32,
        model: SentenceTransformer | None = None,
    ):
        if model_name != REQUIRED_MODEL:
            raise ValueError(f"This service only supports the required model {REQUIRED_MODEL!r}")
        if max_seq_length < 1 or batch_size < 1:
            raise ValueError("max_seq_length and batch_size must be positive")
        self.model_name = model_name
        self.embedding_version = model_name
        self.device = _select_device(device)
        self.max_seq_length = int(max_seq_length)
        self.batch_size = int(batch_size)
        self._lock = threading.RLock()
        logger.info("Loading local embedding model %s on %s", model_name, self.device)
        load_started = time.perf_counter()
        model_kwargs = None
        if self.device == "cuda":
            import torch
            model_kwargs = {"torch_dtype": torch.float16}
        try:
            self.model = model or _load_sentence_transformer(
                model_name, self.device, model_kwargs,
            )
        except Exception as exc:
            record_timing(
                "local_model_load", time.perf_counter() - load_started,
                operation="embedding", model=self.model_name, device=self.device,
                status="error", error_type=type(exc).__name__,
            )
            raise
        record_timing(
            "local_model_load", time.perf_counter() - load_started,
            operation="embedding", model=self.model_name, device=self.device,
            status="ok",
        )
        if self.device == "cuda" and not str(getattr(self.model, "device", "")).startswith("cuda"):
            raise RuntimeError("CUDA is required, but the embedding model did not load on the CUDA device")
        self.model.max_seq_length = self.max_seq_length
        declared_dimension = self.model.get_sentence_embedding_dimension()
        if declared_dimension is not None and int(declared_dimension) != EXPECTED_DIMENSION:
            raise ValueError(
                f"{model_name} declares {declared_dimension} dimensions; expected {EXPECTED_DIMENSION}"
            )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        started = time.perf_counter()
        inference_started = time.perf_counter()
        with self._lock:
            # SentenceTransformers uses inference mode internally and applies the
            # model's saved pooling configuration. Normalize dense vectors here.
            vectors = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        inference_seconds = time.perf_counter() - inference_started
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.shape != (len(texts), EXPECTED_DIMENSION):
            raise ValueError(
                f"{self.model_name} inference returned shape {matrix.shape}; "
                f"expected ({len(texts)}, {EXPECTED_DIMENSION})"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("Embedding model returned a non-finite vector")
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError("Embedding model returned a zero vector after normalization")
        matrix = matrix / norms[:, None]
        duration = time.perf_counter() - started
        record_timing(
            "local_model_inference", inference_seconds, operation="embedding",
            item_count=len(texts), model=self.model_name, device=self.device,
        )
        record_timing(
            "embedding_batch", duration, item_count=len(texts),
            items_per_second=(len(texts) / duration if duration else None),
            model=self.model_name, device=self.device,
        )
        return matrix.tolist()

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return self._encode([str(text or "") for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([str(text or "")])[0]
