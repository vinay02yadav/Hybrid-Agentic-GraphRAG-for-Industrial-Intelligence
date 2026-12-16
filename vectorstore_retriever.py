"""Active-version dense + BM25 retrieval, chunk-level RRF, and local reranking."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from bge_reranker import LocalBGEReranker
from telemetry import log_latency, record_timing

logger = logging.getLogger(__name__)


def candidate_identity(document: Document) -> str:
    metadata = document.metadata or {}
    value = metadata.get("chunk_version_id") or metadata.get("chunk_id")
    if value:
        return str(value)
    stable_parts = (
        metadata.get("document_id") or metadata.get("source") or "legacy",
        metadata.get("page_number") or "",
        metadata.get("start_char") or "",
        document.page_content,
    )
    return "legacy:" + hashlib.sha256("|".join(map(str, stable_parts)).encode("utf-8")).hexdigest()


class ActiveDocumentRetriever:
    """Keep inactive revision records out of all dense retrieval results."""
    def __init__(self, retriever):
        self.retriever = retriever

    def invoke(self, query: str):
        return [
            document for document in self.retriever.invoke(query)
            if (document.metadata or {}).get("is_active", True) is not False
        ]


class HybridRerankingRetriever:
    def __init__(
        self, dense_retriever, sparse_retriever, reranker: LocalBGEReranker | None,
        top_k: int, rrf_k: int = 60, candidate_k: int = 50,
        dense_fetch_multiplier: int = 2,
    ):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        self.top_k = max(1, int(top_k))
        self.rrf_k = max(1, int(rrf_k))
        self.candidate_k = max(1, int(candidate_k))
        self.dense_fetch_multiplier = max(1, int(dense_fetch_multiplier))

    def _rrf(
        self,
        dense_docs: list[Document],
        sparse_docs: list[Document],
        candidate_k: int | None = None,
    ) -> list[Document]:
        fused: dict[str, dict[str, Any]] = {}
        for channel, documents in (("dense", dense_docs), ("bm25", sparse_docs)):
            for rank, document in enumerate(documents, start=1):
                key = candidate_identity(document)
                entry = fused.get(key)
                if entry is None:
                    entry = {"document": Document(
                        page_content=document.page_content,
                        metadata=dict(document.metadata or {}),
                    ), "score": 0.0, "sources": set()}
                    fused[key] = entry
                entry["score"] += 1.0 / (self.rrf_k + rank)
                entry["sources"].add(channel)
                # Prefer non-empty provenance fields from whichever channel has them.
                metadata = entry["document"].metadata
                for field, value in (document.metadata or {}).items():
                    if metadata.get(field) in (None, "") and value not in (None, ""):
                        metadata[field] = value
        ranked = sorted(fused.items(), key=lambda item: (-item[1]["score"], item[0]))
        output = []
        limit = max(1, int(candidate_k or self.candidate_k))
        for key, entry in ranked[:limit]:
            document = entry["document"]
            document.metadata.update({
                "candidate_id": key,
                "rrf_score": float(entry["score"]),
                "retrieval_sources": sorted(entry["sources"]),
            })
            output.append(document)
        return output

    def _retrieve_dense(self, query: str, candidate_k: int) -> list[Document]:
        """Use a per-call expanded Chroma retriever without mutating shared settings."""
        if self.dense_retriever is None:
            return []
        if candidate_k <= self.candidate_k:
            return self.dense_retriever.invoke(query)

        base_retriever = getattr(self.dense_retriever, "retriever", None)
        if base_retriever is None or not hasattr(base_retriever, "vectorstore"):
            logger.warning("Could not create expanded Chroma retriever; using configured dense depth")
            return self.dense_retriever.invoke(query)

        search_kwargs = dict(getattr(base_retriever, "search_kwargs", {}) or {})
        search_kwargs["k"] = candidate_k
        search_kwargs["fetch_k"] = max(
            candidate_k * self.dense_fetch_multiplier,
            int(search_kwargs.get("fetch_k", 0) or 0),
        )
        expanded_retriever = base_retriever.vectorstore.as_retriever(
            search_type=getattr(base_retriever, "search_type", "mmr"),
            search_kwargs=search_kwargs,
        )
        return ActiveDocumentRetriever(expanded_retriever).invoke(query)

    def _retrieve_sparse(self, query: str, candidate_k: int) -> list[Document]:
        """Clone the BM25 retriever for deeper per-call retrieval; avoid shared mutation."""
        if self.sparse_retriever is None:
            return []
        sparse_retriever = self.sparse_retriever
        if candidate_k > self.bm25_k:
            if hasattr(sparse_retriever, "model_copy"):
                sparse_retriever = sparse_retriever.model_copy(update={"k": candidate_k})
            elif hasattr(sparse_retriever, "copy"):
                sparse_retriever = sparse_retriever.copy(update={"k": candidate_k})
        return sparse_retriever.invoke(query)

    @log_latency
    def retrieve(
        self,
        query: str,
        query_analysis: dict | None = None,
        candidate_k: int | None = None,
        defer_reranking: bool = False,
    ) -> dict[str, Any]:
        errors: list[dict[str, str]] = []
        candidate_limit = max(self.candidate_k, int(candidate_k or self.candidate_k))
        sparse_limit = (
            self.bm25_k
            if candidate_k is None
            else max(self.bm25_k, int(candidate_k))
        )
        dense_started = time.perf_counter()
        try:
            dense_docs = self._retrieve_dense(query, candidate_limit)
        except Exception as exc:
            logger.exception("Dense retrieval failed")
            dense_docs = []
            errors.append({"stage": "chroma_dense", "error": str(exc)})
        record_timing("dense_retrieval", time.perf_counter() - dense_started, result_count=len(dense_docs))

        sparse_started = time.perf_counter()
        try:
            sparse_docs = self._retrieve_sparse(query, sparse_limit)
        except Exception as exc:
            logger.exception("BM25 retrieval failed")
            sparse_docs = []
            errors.append({"stage": "bm25_sparse", "error": str(exc)})
        record_timing("sparse_retrieval", time.perf_counter() - sparse_started, result_count=len(sparse_docs))

        rrf_started = time.perf_counter()
        candidates = self._rrf(dense_docs, sparse_docs, candidate_k=candidate_limit)
        record_timing("rrf_fusion", time.perf_counter() - rrf_started, candidate_count=len(candidates))
        if not candidates:
            return {
                "dense_docs": dense_docs, "sparse_docs": sparse_docs,
                "base_docs": [], "reranked_docs": [], "reranked_candidates": [],
                "reranker_status": self._status(),
                "candidate_k": candidate_limit,
                "errors": errors,
            }

        if defer_reranking:
            # WorkflowManager merges every plan's RRF candidates, then performs
            # one global original-question and independent-facet rerank.
            reranked_candidates = candidates
            reranked = candidates[:self.top_k]
            status = "deferred_to_global_reranker"
        else:
            try:
                scores = self.reranker.score(query, [doc.page_content for doc in candidates]) if self.reranker else None
                if scores is None:
                    raise RuntimeError("local reranker is not configured")
                ranked = sorted(zip(scores, candidates), key=lambda pair: (-pair[0], candidate_identity(pair[1])))
                reranked_candidates = []
                for rank, (score, original) in enumerate(ranked, start=1):
                    document = Document(page_content=original.page_content, metadata=dict(original.metadata or {}))
                    document.metadata.update({
                        "rerank_score": float(score), "rerank_rank": rank,
                        "retrieval_stage": "local_bge_cross_encoder",
                    })
                    reranked_candidates.append(document)
                reranked = reranked_candidates[:self.top_k]
                status = "ready"
            except Exception as exc:
                if self.reranker and self.reranker.device == "cuda":
                    # GPU is mandatory: preserve raw-stage diagnostics but do not
                    # silently return unreranked or CPU-ranked results.
                    status = f"failed: required CUDA reranking failed: {exc}"
                    logger.exception("Required CUDA reranking failed")
                    errors.append({"stage": "bge_reranker_cuda", "error": str(exc)})
                    reranked = []
                    reranked_candidates = []
                else:
                    status = f"unavailable: {exc}"
                    logger.warning("Local reranking unavailable; returning RRF order: %s", exc)
                    reranked = []
                    for rank, original in enumerate(candidates[:self.top_k], start=1):
                        document = Document(page_content=original.page_content, metadata=dict(original.metadata or {}))
                        document.metadata.update({
                            "rerank_rank": rank,
                            "reranking_status": status,
                            "retrieval_stage": "rrf_fallback_unreranked",
                        })
                        reranked.append(document)
                    reranked_candidates = list(reranked)

        return {
            "dense_docs": dense_docs,
            "sparse_docs": sparse_docs,
            "base_docs": candidates,
            "reranked_docs": reranked,
            # Retain the bounded, GPU-ranked candidate pool so the workflow can
            # choose a global 4-chunk context and use alternate evidence on retry.
            "reranked_candidates": reranked_candidates,
            "candidate_k": candidate_limit,
            "reranker_status": status,
            "errors": errors,
        }

    def _status(self) -> str:
        return self.reranker.status if self.reranker else "unavailable: local reranker is not configured"

    def invoke(self, query: str, query_analysis: dict | None = None) -> list[Document]:
        return self.retrieve(query, query_analysis)["reranked_docs"]

    def get_relevant_documents(self, query: str) -> list[Document]:
        return self.invoke(query)


RerankingRetriever = HybridRerankingRetriever


class VectorStoreRetriever:
    def __init__(
        self,
        documents: list[Document] | None,
        collection_name: str,
        embedding_model,
        reranker_model: str,
        fetch_k: int = 50,
        rerank_top_k: int = 8,
        persist_directory: str = "./chroma_db",
        candidate_k: int | None = None,
        rrf_k: int = 60,
        bm25_k: int = 50,
        reranker_device: str = "auto",
        reranker_max_length: int = 1024,
        reranker_batch_size: int = 16,
        candidate_fetch_multiplier: int = 2,
    ):
        if getattr(embedding_model, "model_name", None) != "BAAI/bge-m3":
            raise ValueError("Vector retrieval requires the shared BAAI/bge-m3 embedding service")
        self.documents = documents or []
        self.collection_name = collection_name
        self.rerank_top_k = max(1, int(rerank_top_k))
        self.candidate_k = max(self.rerank_top_k, int(candidate_k or fetch_k))
        self.rrf_k = int(rrf_k)
        self.bm25_k = max(1, int(bm25_k))
        self.fetch_k = int(fetch_k)
        self.candidate_fetch_multiplier = int(candidate_fetch_multiplier)
        if self.fetch_k < self.candidate_k:
            raise ValueError("fetch_k must be at least candidate_k")
        if self.candidate_fetch_multiplier < 1:
            raise ValueError("candidate_fetch_multiplier must be positive")
        self.embedding = embedding_model
        self.persist_directory = self._resolve_persist_directory(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=str(self.persist_directory),
            collection_metadata={"embedding_model": "BAAI/bge-m3", "embedding_dimension": 1024},
        )
        if self.documents:
            self.vectorstore.add_documents(self.documents)
        self.bm25_retriever = None
        self.hybrid_retriever = None
        # Set during refresh_sparse_index(); health checks must not fetch every
        # Chroma ID from the Google Drive-backed collection just to count rows.
        self.active_document_count = 0
        self.reranker_model = reranker_model
        self.reranker = LocalBGEReranker(
            model_name=reranker_model,
            device=reranker_device,
            max_length=reranker_max_length,
            batch_size=reranker_batch_size,
        )
        self._validate_collection_model()
        self.refresh_sparse_index()

    @staticmethod
    def _resolve_persist_directory(value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        return path.resolve()

    def _validate_collection_model(self) -> None:
        collection_metadata = getattr(self.vectorstore._collection, "metadata", None) or {}
        collection_model = collection_metadata.get("embedding_model")
        if collection_model and collection_model != "BAAI/bge-m3":
            raise ValueError(f"Collection {self.collection_name!r} is tagged for {collection_model!r}, expected BAAI/bge-m3")
        collection_dimension = collection_metadata.get("embedding_dimension")
        if collection_dimension is not None and int(collection_dimension) != 1024:
            raise ValueError(f"Collection {self.collection_name!r} is tagged for {collection_dimension} dimensions, expected 1024")
        collection = self.vectorstore._collection
        if int(collection.count()) == 0:
            return
        # Chroma fixes a collection's vector dimension at its first write, and
        # this application tags the collection at creation. Read one record as
        # a compatibility sentinel; scanning every stored embedding at startup
        # makes startup proportional to the entire corpus size.
        sample = collection.get(limit=1, include=["metadatas", "embeddings"])
        embeddings = sample.get("embeddings")
        metadatas = sample.get("metadatas") or []
        if embeddings is None or len(embeddings) == 0 or len(embeddings[0]) != 1024:
            raise ValueError(f"Collection {self.collection_name!r} contains an invalid BGE-M3 vector dimension")
        metadata = (metadatas[0] if metadatas else None) or {}
        model = metadata.get("embedding_model") or metadata.get("embedding_model_version")
        dimension = metadata.get("embedding_dimension")
        if model != "BAAI/bge-m3" or dimension != 1024:
            raise ValueError(f"Collection {self.collection_name!r} contains incomplete or incompatible model metadata")

    def _read_active_documents(self) -> list[Document]:
        values = self.vectorstore.get(include=["documents", "metadatas"])
        return [
            Document(page_content=text, metadata=metadata or {})
            for text, metadata in zip(values.get("documents") or [], values.get("metadatas") or [])
            if (metadata or {}).get("is_active", True) is not False
            and ((metadata or {}).get("embedding_model") in (None, "BAAI/bge-m3"))
        ]

    def vector_index_description(self) -> str:
        """Describe Chroma's ANN index configuration without implying a full scan."""
        collection = self.vectorstore._collection
        metadata = getattr(collection, "metadata", None) or {}
        configuration = getattr(collection, "configuration", None) or {}
        hnsw = configuration.get("hnsw", {}) if isinstance(configuration, dict) else {}
        space = metadata.get("hnsw:space") or hnsw.get("space") or "l2 (Chroma default)"
        return f"Chroma HNSW ANN · {space}"

    def get_retriever(self) -> HybridRerankingRetriever:
        if self.hybrid_retriever is None:
            dense = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": self.candidate_k,
                    "fetch_k": self.fetch_k,
                    "lambda_mult": 0.5,
                    "filter": {"is_active": True},
                },
            )
            self.hybrid_retriever = HybridRerankingRetriever(
                dense_retriever=ActiveDocumentRetriever(dense),
                sparse_retriever=self.bm25_retriever,
                reranker=self.reranker,
                top_k=self.rerank_top_k,
                rrf_k=self.rrf_k,
                candidate_k=self.candidate_k,
                dense_fetch_multiplier=self.candidate_fetch_multiplier,
            )
        return self.hybrid_retriever

    def add_documents(self, documents: list[Document]) -> None:
        if documents:
            self.vectorstore.add_documents(documents)
            self.refresh_sparse_index(force=True)

    def refresh_sparse_index(self, *, force: bool = False) -> None:
        """Load/build BM25 from active Chroma records.

        The persistent cache is a startup optimization, not a reliable change
        detector: replacing one chunk with one chunk can leave Chroma's record
        count unchanged while the chunk text and active revision have changed.
        Every application mutation therefore calls this method with
        ``force=True`` so the sparse corpus is reread from Chroma and the
        persistent snapshot is overwritten. The cache format was also bumped
        to invalidate snapshots written by the old count-only scheme.
        """
        started = time.perf_counter()
        try:
            collection = self.vectorstore._collection
            collection_id = str(getattr(collection, "id", ""))
            collection_count = int(collection.count())
            cache_path = self.persist_directory / f".{self.collection_name}.bm25_documents.json"
            docs = None
            if force:
                cache_status = "forced_rebuild"
            else:
                docs = self._load_bm25_documents_cache(
                    cache_path, collection_id, collection_count
                )
                cache_status = "hit" if docs is not None else "miss"
            if docs is None:
                docs = self._read_active_documents()
                self._save_bm25_documents_cache(
                    cache_path, collection_id, collection_count, docs
                )
            # Reuse this already-known value in health_status(). Do not issue
            # another collection.get(where=...) over the entire Drive database.
            self.active_document_count = len(docs)
            self.bm25_retriever = BM25Retriever.from_documents(docs) if docs else None
            if self.bm25_retriever:
                self.bm25_retriever.k = self.bm25_k
            if self.hybrid_retriever is not None:
                self.hybrid_retriever.sparse_retriever = self.bm25_retriever
            record_timing(
                "bm25_refresh", time.perf_counter() - started,
                active_chunk_count=len(docs), status=cache_status,
            )
        except Exception:
            logger.exception("Could not refresh the in-memory BM25 index")
            raise

    @staticmethod
    def _load_bm25_documents_cache(
        cache_path: Path, collection_id: str, collection_count: int
    ) -> list[Document] | None:
        if not cache_path.is_file():
            return None
        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if (
                payload.get("format_version") != 2
                or payload.get("collection_id") != collection_id
                or int(payload.get("collection_count", -1)) != collection_count
                or not isinstance(payload.get("documents"), list)
            ):
                return None
            return [
                Document(
                    page_content=str(item["page_content"]),
                    metadata=dict(item.get("metadata") or {}),
                )
                for item in payload["documents"]
                if isinstance(item, dict) and isinstance(item.get("page_content"), str)
            ]
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            logger.warning("Ignoring invalid BM25 document cache at %s", cache_path)
            return None

    @staticmethod
    def _save_bm25_documents_cache(
        cache_path: Path, collection_id: str, collection_count: int,
        documents: list[Document],
    ) -> None:
        payload = {
            "format_version": 2,
            "collection_id": collection_id,
            "collection_count": collection_count,
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata or {}}
                for doc in documents
            ],
        }
        temporary_path = cache_path.with_name(cache_path.name + ".tmp")
        try:
            with temporary_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, cache_path)
        except OSError:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            # Cache persistence is an optimization. The in-memory BM25 index
            # remains usable if Drive temporarily refuses the cache write.
            logger.exception("Could not persist BM25 documents cache at %s", cache_path)
