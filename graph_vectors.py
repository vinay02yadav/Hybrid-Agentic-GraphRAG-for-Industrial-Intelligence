"""Chroma adapter for versioned graph ingestion; never clears a collection."""
from __future__ import annotations

from typing import Any
from telemetry import log_latency


class ChromaChunkAdapter:
    def __init__(self, vectorstore: Any, embedding_engine: Any):
        if getattr(embedding_engine, "model_name", None) != "BAAI/bge-m3":
            raise ValueError("Chunk vectors must be produced by BAAI/bge-m3")
        self.vectorstore = vectorstore
        self.embedding_engine = embedding_engine
        self.collection = getattr(vectorstore, "_collection", None)
        if self.collection is None:
            raise ValueError("A connected LangChain Chroma vectorstore is required")
        self.model_name = "BAAI/bge-m3"
        self.dimension = 1024
        collection_name = getattr(self.collection, "name", "")
        if collection_name and collection_name == "rag-chroma":
            raise ValueError("Refusing to write BGE-M3 vectors into the legacy rag-chroma collection")

    def get_chunk_vectors(self, ids: list[str]) -> dict[str, list[float]]:
        if not ids:
            return {}
        result = self.collection.get(ids=ids, include=["embeddings"])
        vectors = {}
        for key, vector in zip(result.get("ids", []), result.get("embeddings", [])):
            if vector is None:
                continue
            if len(vector) != self.dimension:
                raise ValueError(f"Stored chunk {key} has {len(vector)} dimensions; expected {self.dimension}")
            vectors[key] = vector
        return vectors

    @log_latency
    def upsert_chunks(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        vectors = self.embedding_engine.embed_documents([r["text"] for r in records])
        dims = {len(v) for v in vectors}
        if dims != {self.dimension}:
            raise ValueError(f"BGE-M3 must return {self.dimension}-dimension vectors, got {sorted(dims)}")
        dimension = self.dimension
        model_name=str(getattr(self.embedding_engine,"model_name","unknown"))
        metadatas=[]
        for record in records:
            metadata=self._metadata(record["metadata"])
            metadata["chunk_version_id"] = str(record["chunk_version_id"])
            metadata["embedding_model"]=model_name
            metadata["embedding_model_version"]=str(metadata.get("embedding_model_version") or model_name)
            metadata["embedding_dimension"]=dimension
            metadatas.append(metadata)
        self.collection.upsert(
            ids=[r["chunk_version_id"] for r in records], embeddings=vectors,
            documents=[r["text"] for r in records], metadatas=metadatas,
        )

    @staticmethod
    def _metadata(value: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for key, item in value.items():
            if key == "text" or item is None:
                continue
            if isinstance(item, (str, int, float, bool)):
                result[key] = item
            else:
                result[key] = str(item)
        return result

    def activate_chunks(self, ids: list[str]) -> None:
        self._set_active(ids, True)

    def deactivate_chunks(self, ids: list[str]) -> None:
        self._set_active(ids, False)

    def _set_active(self, ids: list[str], active: bool) -> None:
        if not ids:
            return
        current = self.collection.get(ids=ids, include=["metadatas"])
        metadata = []
        for item in current.get("metadatas", []):
            updated = dict(item or {})
            updated["is_active"] = active
            metadata.append(updated)
        if metadata:
            self.collection.update(ids=current.get("ids", []), metadatas=metadata)

    def delete_chunks(self, ids: list[str]) -> None:
        if ids:
            self.collection.delete(ids=list(dict.fromkeys(ids)))

    def chunk_ids_for_document(self, document_id: str) -> list[str]:
        """Return all Chroma records tagged with a document, active or stale."""
        if not document_id:
            return []
        result = self.collection.get(
            where={"document_id": str(document_id)}, include=["metadatas"]
        )
        return list(dict.fromkeys(str(value) for value in result.get("ids", []) if value))

    def chunk_ids_for_filename(self, filename: str) -> list[str]:
        """Return vectors with an exact stored filename for explicit file replacement."""
        if not filename:
            return []
        result = self.collection.get(
            where={"filename": str(filename)}, include=["metadatas"]
        )
        return list(dict.fromkeys(str(value) for value in result.get("ids", []) if value))

    @log_latency
    def search_chunks(self, query: str, k: int = 10, where: dict | None = None) -> list[dict[str, Any]]:
        vector = self.embedding_engine.embed_query(query)
        active_filter = {"is_active": True}
        if where:
            active_filter = {"$and": [active_filter, where]}
        result = self.collection.query(query_embeddings=[vector], n_results=k, where=active_filter,
                                       include=["documents", "metadatas", "distances"])
        rows = []
        for i, chunk_id in enumerate((result.get("ids") or [[]])[0]):
            rows.append({"chunk_version_id": chunk_id,
                         "text": (result.get("documents") or [[]])[0][i],
                         "metadata": (result.get("metadatas") or [[]])[0][i],
                         "distance": (result.get("distances") or [[]])[0][i]})
        return rows

    def validate_chunk_versions(self, ids: list[str]) -> bool:
        if not ids:
            return True
        records = self.collection.get(ids=ids, include=["metadatas", "embeddings"])
        found = records.get("ids") or []
        metadata = records.get("metadatas") or []
        # Chroma may return embeddings as a NumPy array. Do not use boolean
        # fallback (`array or []`), which raises an ambiguous-truth ValueError.
        embeddings = records.get("embeddings")
        if embeddings is None:
            embeddings = []
        if set(ids) - set(found):
            return False
        for vector_id, meta, vector in zip(found, metadata, embeddings):
            if not meta or meta.get("chunk_version_id") != vector_id:
                return False
            if meta.get("embedding_model") != self.model_name or meta.get("embedding_dimension") != self.dimension:
                return False
            if vector is None or len(vector) != 1024:
                return False
        return True
