"""Incremental, provenance-first Neo4j/Chroma ingestion for Industrial GraphRAG."""
from __future__ import annotations

import difflib
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from telemetry import log_latency, record_timing

try:
    from graph_schema import (CHUNKER_VERSION, ENTITY_TYPES, EXTRACTION_VERSION,
        INFERENCE_RULES, INFERENCE_RULES_VERSION, PARSER_VERSION, PROMPT_VERSION, RELATION_SCHEMA, RELATION_TYPES,
        SCHEMA_VERSION)
except ImportError:
    from .graph_schema import (CHUNKER_VERSION, ENTITY_TYPES, EXTRACTION_VERSION,
        INFERENCE_RULES, INFERENCE_RULES_VERSION, PARSER_VERSION, PROMPT_VERSION, RELATION_SCHEMA, RELATION_TYPES,
        SCHEMA_VERSION)

logger = logging.getLogger(__name__)

INDUSTRIAL_PATTERNS = {
    "ASSET": r"\b([A-Z]{1,4}-\d{3,6})\b", "WORK_ORDER": r"\b(WO-\d{3,8})\b",
    "PURCHASE_ORDER": r"\b(PO-\d{3,8})\b", "EVENT": r"\b(EV-\d{3,8}|INC-\d{3,8})\b",
    "INSPECTION": r"\b(IR-\d{3,8}|INSP-\d{3,8})\b", "DOCUMENT": r"\b(OEM-\d{3,8}|SOP-\d{3,8})\b",
}


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def load_gliner_model(embedding_engine, model_id: str):
    """Download/load GLiNER and its transformer backbone before ingestion.

    The Hugging Face cache location is configured by rag_app before this module
    is imported. In Colab it points to the persistent Drive cache with symlinks
    disabled, so clearing the chat releases RAM but does not remove weights.
    """
    if embedding_engine is None:
        raise ValueError("GLiNER preload requires the shared embedding engine")

    gpu_required = getattr(embedding_engine, "device", None) == "cuda"
    gliner_model = None
    try:
        from gliner import GLiNER

        if gpu_required:
            # Load the weights directly onto CUDA. Loading on CPU and moving
            # afterward increases peak host memory and hides placement errors.
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch reports that CUDA is unavailable")
            gliner_model = GLiNER.from_pretrained(model_id, map_location="cuda")
        else:
            gliner_model = GLiNER.from_pretrained(model_id)

        parameters = getattr(gliner_model, "parameters", None)
        first_parameter = next(parameters(), None) if callable(parameters) else None
        model_device = getattr(gliner_model, "device", None)
        if gpu_required and (
            first_parameter is None
            or first_parameter.device.type != "cuda"
            or (model_device is not None and str(model_device).split(":")[0] != "cuda")
        ):
            gliner_model = None
            raise RuntimeError("GLiNER loaded, but its model parameters are not on CUDA")
    except Exception as cached_load_error:
        gliner_model = None
        if gpu_required:
            # Retry once after a potentially interrupted/corrupt cached download.
            # The Hub cache is Drive-backed in Colab and configured for ordinary
            # files rather than symlinks by rag_app.py.
            try:
                import gc
                import torch
                from huggingface_hub import snapshot_download
                from gliner import GLiNER

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cache_dir = os.getenv("HF_HUB_CACHE") or None
                local_snapshot = snapshot_download(
                    repo_id=model_id,
                    cache_dir=cache_dir,
                    force_download=True,
                )
                gliner_model = GLiNER.from_pretrained(local_snapshot, map_location="cuda")
                parameters = getattr(gliner_model, "parameters", None)
                first_parameter = next(parameters(), None) if callable(parameters) else None
                model_device = getattr(gliner_model, "device", None)
                if (
                    first_parameter is None
                    or first_parameter.device.type != "cuda"
                    or (model_device is not None and str(model_device).split(":")[0] != "cuda")
                ):
                    gliner_model = None
                    raise RuntimeError("fresh GLiNER checkpoint did not load onto CUDA")
            except Exception as fresh_load_error:
                gliner_model = None
                logger.exception("GLiNER CUDA loading failed for %s", model_id)
                raise RuntimeError(
                    f"CUDA is mandatory for local entity extraction. Could not load {model_id} "
                    f"on the GPU. Cached-load error: {type(cached_load_error).__name__}: "
                    f"{cached_load_error}. Forced-download retry error: "
                    f"{type(fresh_load_error).__name__}: {fresh_load_error}"
                ) from fresh_load_error
        else:
            logger.warning(
                "GLiNER unavailable; structured identifiers remain enabled: %s",
                cached_load_error,
            )
    return gliner_model


class GraphBuilder:
    """Synchronize document revisions without rebuilding unrelated documents.

    ``build_graph`` remains compatible with the original application. Pass a
    ``ChromaChunkAdapter`` to synchronize vectors as part of the recoverable
    graph/vector activation protocol.
    """

    def __init__(self, embedding_engine=None, temperature: float = 0.0,
                 vector_adapter=None, driver=None, database: str | None = None,
                 gliner_model=None, relation_chain=None, extractor=None,
                 initialize_models: bool = True, write_batch_size: int = 250,
                 relationship_workers: int = 3, relation_model: str | None = None,
                 prompts_file: str = "prompts.yaml", relation_max_output_tokens: int = 1024,
                 relation_max_retries: int = 2, relation_timeout_seconds: int = 30,
                 relation_retry_attempts: int = 1,
                 relation_retry_delay_seconds: float = 0.25,
                 entity_extraction_model_id: str | None = None):
        self.embedding_engine = embedding_engine
        self.vector_adapter = vector_adapter
        if embedding_engine is not None and getattr(embedding_engine, "model_name", None) != "BAAI/bge-m3":
            raise ValueError("Graph entity embeddings must use the shared BAAI/bge-m3 service")
        self.embedding_dimension = 0
        if embedding_engine is None:
            raise ValueError("GraphBuilder requires the shared BAAI/bge-m3 embedding service")
        self.write_batch_size = max(1, int(write_batch_size))
        self.relationship_workers = max(1, int(relationship_workers))
        self.relation_model = relation_model
        self.relation_max_output_tokens = max(256, int(relation_max_output_tokens))
        self.relation_max_retries = max(0, int(relation_max_retries))
        self.relation_timeout_seconds = max(1, int(relation_timeout_seconds))
        self.relation_retry_attempts = max(0, int(relation_retry_attempts))
        self.relation_retry_delay_seconds = max(0.0, float(relation_retry_delay_seconds))
        self.entity_extraction_model_id = str(entity_extraction_model_id or "").strip()
        if initialize_models and not self.entity_extraction_model_id:
            raise ValueError("entity_extraction_model_id must come from application.yaml")
        self.prompts_file = prompts_file
        self._entity_cache = {}
        self._entity_lock = threading.RLock()
        self._relation_auth_failed = False
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver = driver
        self.gliner_model = gliner_model
        self.relation_chain = relation_chain
        self.extractor = extractor
        if self.driver is None:
            from dotenv import load_dotenv
            from neo4j import GraphDatabase
            load_dotenv()
            uri, username, password = (os.getenv("NEO4J_URI"), os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
            if not all((uri, username, password)):
                raise RuntimeError("Missing Neo4j configuration (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD).")
            self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self._ensure_schema()
        if initialize_models:
            self._initialize_extractors(temperature)

    def _initialize_extractors(self, temperature: float):
        if self.gliner_model is None:
            self.gliner_model = load_gliner_model(
                self.embedding_engine, model_id=self.entity_extraction_model_id
            )
        if self.relation_chain is None and os.getenv("GROQ_API_KEY"):
            try:
                from langchain_core.output_parsers import JsonOutputParser
                from langchain_core.prompts import PromptTemplate
                from langchain_groq import ChatGroq
                try:
                    from yaml_reader import PromptConfigReader
                except ImportError:
                    from .yaml_reader import PromptConfigReader
                prompt_text = PromptConfigReader(self.prompts_file).get_prompt_template("relationship_extraction")
                self.relation_chain = (PromptTemplate(template=prompt_text,
                    input_variables=["chunk_text", "entities_list", "allowed_relations"])
                    | ChatGroq(model_name=self.relation_model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                               temperature=temperature, api_key=os.getenv("GROQ_API_KEY"),
                               max_tokens=self.relation_max_output_tokens,
                               max_retries=self.relation_max_retries,
                               timeout=self.relation_timeout_seconds)
                    | JsonOutputParser())
            except Exception as exc:
                logger.warning("LLM relation extraction unavailable: %s", exc)

    def _ensure_schema(self):
        queries = [
            "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_version_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_version_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_logical_unique IF NOT EXISTS FOR (c:ChunkIdentity) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_key IS UNIQUE",
            "CREATE CONSTRAINT claim_id_unique IF NOT EXISTS FOR (c:Claim) REQUIRE c.claim_id IS UNIQUE",
            "CREATE CONSTRAINT evidence_id_unique IF NOT EXISTS FOR (e:Evidence) REQUIRE e.evidence_id IS UNIQUE",
            "CREATE CONSTRAINT sync_job_id_unique IF NOT EXISTS FOR (j:IngestionJob) REQUIRE j.job_id IS UNIQUE",
            "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.normalized_name)",
            "CREATE INDEX chunk_active_idx IF NOT EXISTS FOR (c:Chunk) ON (c.is_active)",
            "CREATE INDEX claim_status_idx IF NOT EXISTS FOR (c:Claim) ON (c.status)",
        ]
        with self.driver.session(database=self.database) as session:
            # Retire the former logical-ID uniqueness constraint; versioned Chunk
            # nodes share chunk_id while chunk_version_id remains unique.
            session.run("DROP CONSTRAINT chunk_id_unique IF EXISTS")
            for query in queries:
                session.run(query)
            if self.embedding_engine:
                try:
                    dimensions=len(self.embedding_engine.embed_query("industrial entity index dimension"))
                    if dimensions != 1024:
                        raise ValueError(f"BGE-M3 returned {dimensions} dimensions, expected 1024")
                    self.embedding_dimension=dimensions
                    session.run(f"CREATE VECTOR INDEX entity_embedding_m3_idx IF NOT EXISTS FOR (e:Entity) ON (e.embedding_m3) OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, `vector.similarity_function`: 'cosine'}}}}")
                    session.run(f"CREATE VECTOR INDEX entity_description_embedding_m3_idx IF NOT EXISTS FOR (e:Entity) ON (e.description_embedding_m3) OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, `vector.similarity_function`: 'cosine'}}}}")
                except Exception as exc:
                    logger.info("Neo4j vector index unavailable; restricted type-aware fallback remains enabled: %s", exc)

    def build_graph(self, documents, *, replace_by_filename: bool = False) -> dict[str, int]:
        docs_by_id: dict[str, list] = defaultdict(list)
        for doc in documents or []:
            meta = dict(getattr(doc, "metadata", {}) or {})
            source = str(meta.get("source_uri") or meta.get("source") or meta.get("source_file") or "unknown")
            doc_id = str(meta.get("document_id") or "doc_" + _hash(source)[:24])
            meta.update(document_id=doc_id, source_uri=source)
            docs_by_id[doc_id].append((getattr(doc, "page_content", ""), meta))
        total = {"documents_processed": 0, "documents_replaced": 0,
                 "chunk_versions_removed_for_replacement": 0, "chunks_processed": 0, "chunks_unchanged": 0,
                 "chunks_added": 0, "chunks_modified": 0, "chunks_removed": 0,
                 "entities_created": 0, "entities_touched": 0, "claims_written": 0,
                 "evidence_created": 0, "projection_edges_created": 0, "llm_calls": 0,
                 "embedding_calls": 0, "llm_failures": 0, "llm_retries": 0, "sync_failures": 0,
                 "documents_failed": 0, "documents_unchanged": 0, "revisions_activated": 0,
                 "sync_errors": [], "incremental_update_latency_ms": 0.0}
        for doc_id, chunks in docs_by_id.items():
            document_started = time.perf_counter()
            try:
                filename = str(chunks[0][1].get("filename") or os.path.basename(chunks[0][1]["source_uri"]))
                incoming_doc_id = doc_id
                source_uri = str(chunks[0][1]["source_uri"])
                replacement_id = None
                duplicate_replacement_ids = []
                replacement_file_changed = False
                prior_name_chunk_ids = set()

                # An explicit single-file upload can arrive under a temporary
                # path and therefore a different ID than the document already
                # in the stores. Reuse that document's ID and let the normal
                # staged revision protocol retire its old chunks only after the
                # replacement revision is active. This keeps old data intact if
                # parsing, embeddings, or graph staging fail.
                if replace_by_filename:
                    if self.vector_adapter is None:
                        raise RuntimeError(
                            "Exact-name replacement requires the connected Chroma adapter; "
                            "no stores were changed."
                        )
                    prior_name_graph_ids = set(self._chunk_ids_named(filename))
                    if self.vector_adapter and hasattr(self.vector_adapter, "chunk_ids_for_filename"):
                        prior_name_chunk_ids.update(
                            self.vector_adapter.chunk_ids_for_filename(filename)
                        )
                    prior_name_chunk_ids.update(prior_name_graph_ids)
                    same_name_ids = sorted({
                        old_id for old_id in self._document_ids_named(filename)
                    })
                    if same_name_ids:
                        # Prefer the exact same stable identity if it exists;
                        # otherwise use a deterministic existing identity for
                        # the new revision and retire any duplicate basename
                        # records only after that revision has activated.
                        replacement_id = (
                            incoming_doc_id if incoming_doc_id in same_name_ids
                            else same_name_ids[0]
                        )
                        duplicate_replacement_ids = [
                            old_id for old_id in same_name_ids if old_id != replacement_id
                        ]
                        old_document = self._get_document(replacement_id) or {}
                        replacement_file_changed = (
                            str(old_document.get("file_hash") or "")
                            != str(chunks[0][1].get("file_hash") or "")
                        )
                        doc_id = replacement_id
                        # Preserve the existing source identity; the uploaded
                        # bytes become a new revision of this document.
                        source_uri = str(
                            old_document.get("source_uri") or f"uploaded://{filename}"
                        )
                        for _, metadata in chunks:
                            metadata["document_id"] = doc_id
                            metadata["source_uri"] = source_uri
                            metadata["source"] = source_uri
                            metadata["filename"] = filename

                outcome = self.synchronize_document(doc_id, source_uri, chunks,
                                                    recompute_inference=False)
                retired_duplicate_documents = 0
                for duplicate_id in duplicate_replacement_ids:
                    self.delete_document(duplicate_id)
                    retired_duplicate_documents += 1

                removed_name_versions = 0
                if replace_by_filename:
                    active_version_ids = {
                        str(chunk["chunk_version_id"])
                        for chunk in self._get_active_chunks(doc_id)
                        if chunk.get("chunk_version_id")
                    }
                    stale_name_ids = sorted(prior_name_chunk_ids - active_version_ids)
                    if self.vector_adapter and stale_name_ids:
                        self.vector_adapter.delete_chunks(stale_name_ids)
                        vector_leftovers = self.vector_adapter.collection.get(
                            ids=stale_name_ids, include=[]
                        ).get("ids") or []
                        if vector_leftovers:
                            raise RuntimeError(
                                f"Exact-name replacement for {filename} left "
                                f"{len(vector_leftovers)} stale Chroma chunk(s)"
                            )
                    self._cleanup_graph(stale_name_ids, doc_id)
                    graph_leftovers = self._graph_version_count(stale_name_ids)
                    if graph_leftovers:
                        raise RuntimeError(
                            f"Exact-name replacement for {filename} left "
                            f"{graph_leftovers} stale Neo4j chunk(s)"
                        )
                    removed_name_versions = len(stale_name_ids)

                if removed_name_versions or (
                    replacement_id and (replacement_file_changed or retired_duplicate_documents)
                ):
                    if replacement_id:
                        total["documents_replaced"] += 1
                    total["chunk_versions_removed_for_replacement"] += removed_name_versions
                    total.setdefault("replacement_receipts", []).append({
                        "filename": filename,
                        "document_id": doc_id,
                        "old_document_id": replacement_id or "orphaned same-name records",
                        "incoming_document_id": incoming_doc_id,
                        "duplicate_documents_removed": retired_duplicate_documents,
                        "old_chunk_versions_removed": removed_name_versions,
                    })
                total["documents_processed"] += 1
                for key in ("chunks_processed", "chunks_unchanged", "chunks_added", "chunks_modified", "chunks_removed", "entities_created", "entities_touched", "claims_written", "evidence_created", "projection_edges_created", "llm_calls", "embedding_calls", "llm_failures", "llm_retries", "incremental_update_latency_ms"):
                    total[key] += outcome.get(key, 0)
                if outcome.get("chunks_processed", 0) == 0:
                    total["documents_unchanged"] += 1
                else:
                    total["revisions_activated"] += 1
                record_timing("document_synchronization", time.perf_counter() - document_started,
                              document_id=doc_id, chunk_count=len(chunks), status="ok",
                              chunks_changed=outcome.get("chunks_processed", 0))
            except Exception as exc:
                total["sync_failures"] += 1
                total["documents_failed"] += 1
                total["sync_errors"].append({"document_id": doc_id, "error": str(exc)})
                record_timing("document_synchronization", time.perf_counter() - document_started,
                              document_id=doc_id, chunk_count=len(chunks), status="failed")
                logger.exception("Incremental graph synchronization failed for document %s", doc_id)
        if total["revisions_activated"]:
            self.recompute_inferences()
        return total

    @log_latency
    def synchronize_document(self, document_id: str, source_uri: str, chunks: list[tuple[str, dict]],
                             vector_adapter=None, recompute_inference: bool = True) -> dict[str, int]:
        adapter = vector_adapter or self.vector_adapter
        sync_started=time.perf_counter()
        now = _now()
        first_meta = chunks[0][1] if chunks else {}
        file_hash = str(first_meta.get("file_hash") or _hash("\n\x00\n".join(text for text, _ in chunks)))
        config = {"parser_version": first_meta.get("parser_version", PARSER_VERSION),
                  "chunker_version": first_meta.get("chunker_version", CHUNKER_VERSION),
                  "embedding_model_version": first_meta.get("embedding_model_version", self._embedding_version()),
                  "extraction_version": EXTRACTION_VERSION, "schema_version": SCHEMA_VERSION,
                  "inference_rules_version": INFERENCE_RULES_VERSION}
        old_doc = self._get_document(document_id)
        if old_doc and old_doc.get("file_hash") == file_hash and all(old_doc.get(k) == v for k, v in config.items()) and old_doc.get("sync_status") == "active":
            return {"chunks_processed": 0, "chunks_unchanged": len(chunks), "chunks_added": 0, "chunks_modified": 0, "chunks_removed": 0, "entities_created": 0, "entities_touched": 0, "claims_written": 0, "evidence_created": 0, "projection_edges_created": 0, "llm_calls": 0, "embedding_calls": 0,"llm_failures":0,"llm_retries":0,"incremental_update_latency_ms":(time.perf_counter()-sync_started)*1000}
        old_chunks = self._get_active_chunks(document_id)
        old_vector_ids = set()
        if adapter and hasattr(adapter, "chunk_ids_for_document"):
            old_vector_ids = set(adapter.chunk_ids_for_document(document_id))
        assigned, change_counts = self._match_chunks(document_id, chunks, old_chunks)
        revision = int((old_doc or {}).get("current_revision", 0)) + 1
        job_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{revision}:{file_hash}:{json.dumps(config, sort_keys=True)}"))
        self._create_job(job_id, document_id, revision, file_hash, "preparing", now)
        activated = False
        staged = []
        for idx, (text, meta) in enumerate(chunks):
            content_hash = _hash(text)
            logical_id = assigned[idx]
            reusable = next((c for c in old_chunks if c["chunk_id"] == logical_id and c.get("content_hash") == content_hash and c.get("embedding_model_version") == config["embedding_model_version"] and c.get("extraction_version") == config["extraction_version"]), None)
            version_id = reusable["chunk_version_id"] if reusable else _hash(f"{logical_id}:{content_hash}:{config['embedding_model_version']}:{config['extraction_version']}")[:40]
            enriched = dict(meta)
            enriched.update({"document_id": document_id, "chunk_id": logical_id, "chunk_version_id": version_id,
                "content_hash": content_hash, "chunk_index": idx, "text": text,
                "source": str(meta.get("source") or source_uri), "filename": str(meta.get("filename") or os.path.basename(source_uri)),
                "page_number": meta.get("page_number"), "section_path": str(meta.get("section_path") or "Main"),
                "start_char": int(meta.get("start_char") or 0), "end_char": int(meta.get("end_char") or len(text)),
                "token_count": int(meta.get("token_count") or max(1, len(text.split()))), "revision": revision,
                "is_active": False, "embedding_model_version": config["embedding_model_version"], "extraction_version": config["extraction_version"],
                "embedding_model": config["embedding_model_version"], "embedding_dimension": self.embedding_dimension,
                "created_at": (reusable or {}).get("created_at") or now, "updated_at": now})
            staged.append({"text": text, "metadata": enriched, "reused": reusable is not None,
                           "old_version_id": next((c["chunk_version_id"] for c in old_chunks if c["chunk_id"] == logical_id), None)})

        changed = [item for item in staged if not item["reused"]]
        try:
            pending_ids = [item["metadata"]["chunk_version_id"] for item in changed]
            with self.driver.session(database=self.database) as session:
                session.run("MATCH (j:IngestionJob {job_id:$job}) SET j.pending_ids=$pending,j.updated_at=$now",
                            job=job_id, pending=pending_ids, now=_now())
            self._update_job(job_id, "vectors_pending")
            if adapter and changed:
                adapter.upsert_chunks([{"chunk_version_id": x["metadata"]["chunk_version_id"], "text": x["text"], "metadata": x["metadata"]} for x in changed])
            self._update_job(job_id, "graph_pending")
            graph_payloads = []
            for item in changed:
                extraction = self._extract_graph_data(item["text"], item["metadata"], include_relationships=False)
                graph_payloads.append((item, extraction))
            self._ensure_entity_description_vectors(graph_payloads)
            self._extract_relationships_concurrently(graph_payloads)
            graph_write_counts = self._stage_graph(document_id, source_uri, revision, file_hash, config, staged, graph_payloads, job_id, now)
            versions = [x["metadata"]["chunk_version_id"] for x in staged]
            if adapter and not adapter.validate_chunk_versions(versions):
                raise RuntimeError("Chroma validation failed for pending chunk versions")
            if not self._validate_graph_versions(versions):
                raise RuntimeError("Neo4j validation failed for pending chunk versions")
            obsolete = sorted(
                {c["chunk_version_id"] for c in old_chunks if c["chunk_version_id"] not in versions}
                | (old_vector_ids - set(versions))
            )
            if adapter and obsolete:
                # Hide obsolete vectors before graph activation; if activation fails,
                # the exception path restores the previous active revision's vectors.
                adapter.deactivate_chunks(obsolete)
            self._activate_revision(
                document_id, source_uri, revision, file_hash, config, staged,
                old_chunks, job_id, now, obsolete_ids=obsolete,
            )
            activated = True
            if recompute_inference:
                self.recompute_inferences()
            if adapter and changed:
                adapter.activate_chunks([x["metadata"]["chunk_version_id"] for x in changed])
            # Cleanup is idempotent and occurs after the new revision is active.
            if adapter and obsolete:
                adapter.delete_chunks(obsolete)
                vector_leftovers = adapter.collection.get(ids=obsolete, include=[]).get("ids") or []
                if vector_leftovers:
                    raise RuntimeError(
                        f"Chroma replacement cleanup left {len(vector_leftovers)} obsolete chunk version(s)"
                    )
            self._cleanup_graph(obsolete, document_id)
            if obsolete and self._graph_version_count(obsolete):
                raise RuntimeError(
                    f"Neo4j replacement cleanup left {self._graph_version_count(obsolete)} obsolete chunk version(s)"
                )
            self._update_job(job_id, "succeeded")
        except Exception as exc:
            # Before activation the previous revision remains active. Orphan pending
            # versions and job state are retained for safe retry/diagnosis.
            if adapter and not activated:
                try:
                    adapter.activate_chunks([c["chunk_version_id"] for c in old_chunks])
                except Exception:
                    logger.exception("Could not restore previous active vectors after failed activation")
                with self.driver.session(database=self.database) as session:
                    session.run("MATCH (j:IngestionJob {job_id:$job}) SET j.pending_ids=$pending,j.active_ids=[],j.obsolete_ids=[]",job=job_id,pending=[x["metadata"]["chunk_version_id"] for x in staged if not x["reused"]])
            self._update_job(job_id, "failed", str(exc))
            raise
        return {"chunks_processed": len(changed), "chunks_unchanged": len(staged)-len(changed),
                "chunk_versions_retired": len(obsolete),
                **change_counts, **graph_write_counts,
                "entities_touched": len({entity["entity_key"] for _, extraction in graph_payloads for entity in extraction["entities"]}),
                "llm_calls": sum(int(x[1].get("llm_calls", 0)) for x in graph_payloads),
                "llm_failures": sum(int(x[1].get("llm_failures", 0)) for x in graph_payloads),
                "llm_retries": sum(int(x[1].get("llm_retries", 0)) for x in graph_payloads),
                "embedding_calls": len(changed) if adapter else 0,
                "incremental_update_latency_ms":(time.perf_counter()-sync_started)*1000}

    def update_chunk(self, document_id: str, chunk_id: str, new_text: str, metadata: dict | None = None) -> dict[str, int]:
        """Replace a logical chunk and reprocess only its overlapping neighbors."""
        active = self._get_active_chunks(document_id)
        target = next((c for c in active if c["chunk_id"] == chunk_id), None)
        if not target:
            raise KeyError(f"Active chunk not found: {chunk_id}")
        old_text=str(target.get("text", ""))
        matcher=difflib.SequenceMatcher(a=old_text,b=new_text,autojunk=False)
        edits=[(a1,a2,b1,b2) for tag,a1,a2,b1,b2 in matcher.get_opcodes() if tag!="equal"]
        rows = []
        for c in active:
            text = new_text if c["chunk_id"] == chunk_id else str(c.get("text", ""))
            meta = dict(c)
            # Direct edits do not have the original file bytes; derive a deterministic
            # parsed-content hash until the source file is uploaded again.
            meta.pop("file_hash",None)
            if c["chunk_id"] == chunk_id:
                if metadata: meta.update(metadata)
                meta["end_char"]=int(meta.get("start_char",0))+len(new_text)
            elif (c.get("section_path")==target.get("section_path") and c.get("page_number")==target.get("page_number")
                  and int(c.get("end_char",0))>int(c.get("start_char",0))):
                # Propagate only edits wholly represented in a neighboring overlap window.
                for a1,a2,b1,b2 in edits:
                    old_fragment=old_text[a1:a2]
                    source_start=int(target.get("start_char",0))+a1
                    local=source_start-int(c.get("start_char",0))
                    if old_fragment and local>=0 and text[local:local+len(old_fragment)]==old_fragment:
                        text=text[:local]+new_text[b1:b2]+text[local+len(old_fragment):]
                        delta=(b2-b1)-(a2-a1)
                        meta["end_char"]=int(meta.get("end_char",0))+delta
            rows.append((text, meta))
        return self.synchronize_document(document_id, active[0].get("source_uri", active[0].get("source", "unknown")), rows)

    def delete_document(self, document_id: str, vector_adapter=None) -> dict[str, int]:
        adapter = vector_adapter or self.vector_adapter
        if adapter is None:
            raise RuntimeError(
                "Refusing cross-store document deletion without the connected Chroma adapter"
            )
        document=self._get_document(document_id) or {}
        chunks = self._get_document_chunks(document_id)
        ids = {str(c["chunk_version_id"]) for c in chunks if c.get("chunk_version_id")}
        if hasattr(adapter, "chunk_ids_for_document"):
            ids.update(adapter.chunk_ids_for_document(document_id))
        ids = sorted(ids)
        job_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"delete:{document_id}:{document.get('current_revision',0)}"))
        self._create_job(job_id,document_id,0,"delete","delete_pending",_now())
        with self.driver.session(database=self.database) as session:
            def deactivate(tx):
                tx.run("MATCH (d:Document {document_id:$doc}) SET d.sync_status='deleting',d.updated_at=$now",doc=document_id,now=_now())
                tx.run("MATCH (d:Document {document_id:$doc})-[:HAS_CHUNK]->(c:Chunk) SET c.is_active=false",doc=document_id)
                tx.run("MATCH (d:Document {document_id:$doc})-[:HAS_CHUNK]->(:Chunk)-[:HAS_EVIDENCE]->(ev:Evidence) SET ev.is_active=false",doc=document_id)
                tx.run("MATCH (cl:Claim) WHERE NOT EXISTS { MATCH (:Evidence {is_active:true})-[:SUPPORTS_CLAIM]->(cl) } AND coalesce(cl.is_inferred,false)=false SET cl.status='inactive'")
                tx.run("MATCH ()-[p]->() WHERE p.claim_id IS NOT NULL AND EXISTS { MATCH (cl:Claim {claim_id:p.claim_id,status:'inactive'}) } SET p.is_active=false")
            session.execute_write(deactivate)
        try:
            self.recompute_inferences()
            self._update_job(job_id,"active_cleanup_pending")
            with self.driver.session(database=self.database) as session:
                session.run("MATCH (j:IngestionJob {job_id:$job}) SET j.obsolete_ids=$ids,j.delete_document=true",job=job_id,ids=ids)
            if adapter:
                adapter.deactivate_chunks(ids)
                adapter.delete_chunks(ids)
            self._cleanup_graph(ids, document_id, delete_document=True)
            if self._get_document(document_id) is not None:
                raise RuntimeError(f"Neo4j still contains document {document_id} after deletion")
            graph_leftovers = self._graph_version_count(ids)
            if graph_leftovers:
                raise RuntimeError(
                    f"Neo4j still contains {graph_leftovers} chunk version(s) for document {document_id}"
                )
            if ids:
                vector_leftovers = adapter.collection.get(ids=ids, include=[]).get("ids") or []
                if vector_leftovers:
                    raise RuntimeError(f"Chroma still contains {len(vector_leftovers)} chunks for document {document_id}")
            self._update_job(job_id,"succeeded")
        except Exception as exc:
            self._update_job(job_id,"failed",str(exc))
            raise
        return {"chunks_deleted": len(ids), "document_id": document_id}

    def _document_ids_named(self, filename: str) -> list[str]:
        """Return active IDs by exact basename, including legacy source-only nodes."""
        with self.driver.session(database=self.database) as session:
            rows = session.run(
                "MATCH (d:Document) "
                "WITH d, CASE WHEN d.filename IS NULL OR trim(d.filename) = '' "
                "THEN coalesce(d.source_uri, '') ELSE d.filename END AS stored_name "
                "WITH d, toLower(last(split(replace(stored_name, '\\\\', '/'), '/'))) AS basename "
                "WHERE basename = $filename "
                "AND coalesce(d.sync_status, 'active') IN ['active', 'active_cleanup_pending'] "
                "RETURN d.document_id AS document_id",
                filename=filename.casefold(),
            )
            return [str(row["document_id"]) for row in rows if row.get("document_id")]

    def _chunk_ids_named(self, filename: str) -> list[str]:
        """Find graph chunk versions with this basename, including legacy paths/orphans."""
        with self.driver.session(database=self.database) as session:
            rows = session.run(
                "MATCH (c:Chunk) "
                "WITH c, toLower(last(split(replace(coalesce(c.filename, ''), '\\\\', '/'), '/'))) AS basename "
                "WHERE basename = $filename "
                "RETURN c.chunk_version_id AS chunk_version_id",
                filename=filename.casefold(),
            )
            return [
                str(row["chunk_version_id"])
                for row in rows
                if row.get("chunk_version_id")
            ]

    def retry_cleanup(self, job_id: str, vector_adapter=None) -> bool:
        adapter = vector_adapter or self.vector_adapter
        with self.driver.session(database=self.database) as s:
            # Older jobs predate delete_document; map lookup avoids a Neo4j
            # missing-property notification for every legacy recovery record.
            record = s.run("MATCH (j:IngestionJob {job_id:$id}) RETURN j.document_id AS document_id, j.revision AS revision, j.obsolete_ids AS obsolete_ids, j.active_ids AS active_ids, j.pending_ids AS pending_ids, properties(j).delete_document AS delete_document, j.status AS status", id=job_id).single()
        if not record or record["status"] in {"succeeded", "recovered_rollback"}:
            return False
        ids = record.get("obsolete_ids") or []
        pending = record.get("pending_ids") or []
        document = self._get_document(record["document_id"]) or {}
        graph_is_active = int(document.get("current_revision", -1)) == int(record.get("revision", -2))
        if not graph_is_active and not record.get("delete_document"):
            active_ids = [row["chunk_version_id"] for row in self._get_active_chunks(record["document_id"])]
            if adapter:
                adapter.activate_chunks(active_ids)
                adapter.delete_chunks(pending)
                adapter.delete_chunks(record.get("active_ids") or [])
            if pending:
                self._cleanup_graph(pending, record["document_id"])
            self._update_job(job_id, "recovered_rollback")
            return True
        if adapter:
            adapter.activate_chunks(record.get("active_ids") or [])
            adapter.deactivate_chunks(ids)
            adapter.delete_chunks(ids)
            adapter.delete_chunks(pending)
        self._cleanup_graph(ids, record["document_id"], delete_document=bool(record.get("delete_document")))
        if pending:
            self._cleanup_graph(pending, record["document_id"])
        self.recompute_inferences()
        self._update_job(job_id, "succeeded")
        return True

    def recover_pending_jobs(self, vector_adapter=None) -> dict[str, Any]:
        """Reconcile interrupted graph/vector revisions before startup is healthy."""
        adapter = vector_adapter or self.vector_adapter
        with self.driver.session(database=self.database) as session:
            jobs = session.run("""MATCH (j:IngestionJob)
                WHERE j.status IN ['preparing','vectors_pending','graph_pending','active_cleanup_pending','failed','delete_pending']
                RETURN j.job_id AS job_id ORDER BY j.created_at""").data()
        recovered, failed = [], []
        for row in jobs:
            job_id = row["job_id"]
            try:
                if self.retry_cleanup(job_id, adapter):
                    recovered.append(job_id)
            except Exception as exc:
                failed.append({"job_id": job_id, "error": str(exc)})
                logger.exception("Startup recovery failed for ingestion job %s", job_id)
        return {"recovered": recovered, "failed": failed}

    @log_latency
    def _extract_graph_data(self, text: str, metadata: dict, include_relationships: bool = True) -> dict:
        if self.extractor:
            raw = self.extractor(text, metadata)
            return self._validate_extraction(text, raw)
        entities: dict[str, dict] = {}
        for typ, pattern in INDUSTRIAL_PATTERNS.items():
            for match in re.finditer(pattern, text):
                description = self._mention_description(text, match.start(), match.end())
                data = self._resolve_entity(match.group(1), typ, namespace=metadata.get("namespace"), description=description)
                entities[data["entity_key"]] = data
        if self.gliner_model:
            try:
                for item in self.gliner_model.predict_entities(text, sorted(ENTITY_TYPES), threshold=0.5):
                    name, typ = str(item.get("text", "")).strip(), str(item.get("label", "")).upper()
                    if name and typ in ENTITY_TYPES:
                        start = int(item.get("start", text.find(name)))
                        end = int(item.get("end", start + len(name)))
                        description = self._mention_description(text, start, end)
                        data = self._resolve_entity(name, typ, namespace=metadata.get("namespace"), description=description)
                        entities[data["entity_key"]] = data
            except Exception:
                logger.exception("GLiNER extraction failed")
        result = {"entities": list(entities.values()), "relationships": [], "llm_calls": 0,
                  "llm_failures": 0, "llm_retries": 0}
        if include_relationships and self.relation_chain and len(entities) > 1:
            self._extract_relationships(text, result)
        return result

    @staticmethod
    def _mention_description(text: str, start: int, end: int, max_chars: int = 500) -> str:
        start = max(0, min(int(start), len(text)))
        end = max(start, min(int(end), len(text)))
        left = max(0, start - max_chars // 2)
        right = min(len(text), max(end, start + max_chars // 2))
        description = re.sub(r"\s+", " ", text[left:right]).strip()
        return description[:max_chars]

    def _ensure_entity_description_vectors(self, graph_payloads) -> None:
        entities = {}
        for _, extraction in graph_payloads:
            for entity in extraction.get("entities", []):
                key = entity["entity_key"]
                if entity.get("description_embedding_m3") is not None:
                    continue
                if not entity.get("description"):
                    entity["description"] = f"{entity.get('base_type', 'ENTITY')}: {entity.get('name', key)}"
                entities.setdefault(key, entity)
        if not entities:
            return
        started = time.perf_counter()
        vectors = self.embedding_engine.embed_documents([entity["description"] for entity in entities.values()])
        if len(vectors) != len(entities) or any(len(vector) != 1024 for vector in vectors):
            raise ValueError("BGE-M3 entity-description inference did not return 1024-dimensional vectors")
        for entity, vector in zip(entities.values(), vectors):
            entity["description_embedding_m3"] = vector
        record_timing("entity_description_embedding", time.perf_counter() - started,
                      entity_count=len(entities), model=self._embedding_version())

    def _extract_relationships_concurrently(self, graph_payloads):
        if not self.relation_chain:
            return
        eligible = [(item, extraction) for item, extraction in graph_payloads
                    if len(extraction.get("entities", [])) > 1 and not extraction.get("relationships")]
        if not eligible:
            return
        with ThreadPoolExecutor(max_workers=self.relationship_workers, thread_name_prefix="relation-extraction") as pool:
            futures = {
                pool.submit(self._extract_relationships, item["text"], extraction): (item, extraction)
                for item, extraction in eligible
            }
            for future in as_completed(futures):
                item, extraction = futures[future]
                try:
                    future.result()
                except Exception:
                    logger.exception("Bounded relationship extraction task failed for %s", item["metadata"].get("chunk_version_id"))

    def _extract_relationships(self, text: str, extraction: dict) -> dict:
        entities = extraction.get("entities", [])
        if not self.relation_chain or self._relation_auth_failed or len(entities) <= 1:
            return extraction
        started = time.perf_counter()
        result = None
        retry_limit = max(0, int(self.relation_retry_attempts))
        for attempt in range(retry_limit + 1):
            extraction["llm_calls"] = int(extraction.get("llm_calls", 0)) + 1
            try:
                result = self.relation_chain.invoke({
                    "chunk_text": text,
                    "entities_list": json.dumps([entity["name"] for entity in entities]),
                    "allowed_relations": ", ".join(sorted(RELATION_TYPES)),
                })
                break
            except Exception as exc:
                extraction["llm_failures"] = int(extraction.get("llm_failures", 0)) + 1
                if getattr(exc, "status_code", None) == 401:
                    # Invalid credentials cannot be repaired by a retry. Stop
                    # dispatching one guaranteed-to-fail API call per chunk.
                    self._relation_auth_failed = True
                    logger.error("Groq returned HTTP 401; disabling relationship extraction for this ingestion run")
                    break
                if attempt < retry_limit:
                    extraction["llm_retries"] = int(extraction.get("llm_retries", 0)) + 1
                    if self.relation_retry_delay_seconds:
                        time.sleep(self.relation_retry_delay_seconds)
                logger.exception("Relationship extraction attempt %d failed", attempt + 1)
        if result is None:
            extraction["relationship_error"] = (
                "Groq authentication failed; relationship extraction was disabled for this ingestion run"
                if self._relation_auth_failed else (
                    f"Groq relationship extraction failed after {retry_limit + 1} attempt(s)"
                )
            )
            record_timing("relationship_extraction", time.perf_counter() - started, status="failed")
            return extraction
        by_name = {entity["name"]: entity for entity in entities}
        relationships = []
        for relation in result.get("relationships", []):
            source = by_name.get(relation.get("source"))
            target = by_name.get(relation.get("target"))
            kind = str(relation.get("relation", "")).upper()
            sentence = str(relation.get("exact_sentence", ""))
            if not source or not target or not self._is_relation_valid(source["base_type"], target["base_type"], kind):
                continue
            if not sentence.strip() or sentence not in text:
                continue
            offset = text.index(sentence)
            relationships.append({
                "source_key": source["entity_key"], "target_key": target["entity_key"],
                "relation": kind, "exact_sentence": sentence,
                "start_char": offset, "end_char": offset + len(sentence),
                # Relationship extraction has no calibrated probability model.
                # Keep confidence unknown instead of manufacturing a constant.
                "confidence": None,
                "extraction_method": "llm", "extractor_version": EXTRACTION_VERSION,
                "prompt_version": PROMPT_VERSION,
            })
        extraction["relationships"] = relationships
        record_timing("relationship_extraction", time.perf_counter() - started,
                       status="ok", relationship_count=len(relationships))
        return extraction

    def _validate_extraction(self, text: str, raw: dict) -> dict:
        entities = [e for e in raw.get("entities", []) if e.get("base_type") in ENTITY_TYPES]
        by_key = {e["entity_key"]: e for e in entities}
        rels = []
        for r in raw.get("relationships", []):
            s, t = by_key.get(r.get("source_key")), by_key.get(r.get("target_key"))
            sentence = str(r.get("exact_sentence", ""))
            relation = str(r.get("relation", "")).upper()
            if not s or not t or not self._is_relation_valid(s["base_type"], t["base_type"], relation) or not sentence or sentence not in text:
                continue
            offset = text.index(sentence)
            rels.append({**r, "relation": relation, "start_char": offset,
                "end_char": offset+len(sentence), "confidence": None,
                "extraction_method": r.get("extraction_method", "test_or_plugin"),
                "extractor_version": EXTRACTION_VERSION,"prompt_version":r.get("prompt_version",PROMPT_VERSION)})
        return {"entities": entities, "relationships": rels, "llm_calls": int(raw.get("llm_calls", 0)),
                "llm_failures":int(raw.get("llm_failures",0)),"llm_retries":int(raw.get("llm_retries",0))}

    @log_latency
    def _resolve_entity(self, raw_name: str, base_type: str, namespace: str | None = None,
                        description: str | None = None) -> dict:
        # Entity cache lookup and MERGE are serialized per builder instance. The
        # deterministic key plus Neo4j constraint also protects across instances.
        with self._entity_lock:
            cache_key = (str(namespace or "global"), base_type, _norm(raw_name))
            cached = self._entity_cache.get(cache_key)
            if cached:
                if description and not cached.get("description_embedding_m3"):
                    cached["description"] = cached.get("description") or description
                return dict(cached)
            return self._resolve_entity_uncached(raw_name, base_type, namespace, description)

    def _resolve_entity_uncached(self, raw_name: str, base_type: str, namespace: str | None = None,
                                 description: str | None = None) -> dict:
        name = re.sub(r"\s+", " ", raw_name).strip()[:200]
        normalized, ns = _norm(name), str(namespace or "global")
        explicit_id = bool(re.search(r"\d", name))
        cache_key = (ns, base_type, normalized)
        with self._entity_lock:
            cached = self._entity_cache.get(cache_key)
            if cached:
                return dict(cached)
        with self.driver.session(database=self.database) as session:
            record = session.run("""MATCH (e:Entity) WHERE e.namespace=$ns AND e.base_type=$type
                AND (e.normalized_name=$name OR $name IN coalesce(e.aliases, []))
                RETURN e.entity_key AS key,e.name AS name,e.base_type AS type,e.specific_type AS stype,
                    e.description AS description,e.description_embedding_m3 AS description_embedding LIMIT 1""",
                ns=ns, type=base_type, name=normalized).single()
            if record:
                entity = {"entity_key": record["key"], "name": record["name"],
                          "base_type": record["type"], "specific_type": record["stype"] or record["type"],
                          "namespace": ns,
                          "description": record.get("description") or description or f"{base_type}: {record['name']}",
                          "description_embedding_m3": record.get("description_embedding")}
                with self._entity_lock:
                    self._entity_cache[cache_key] = entity
                return entity
        # Industrial IDs are exact-only. Non-numeric names use a typed, namespaced
        # BGE-M3 ANN lookup; no graph-wide embedding scan is performed in Python.
        if not explicit_id and base_type not in {"ASSET", "COMPONENT"}:
            if self.embedding_engine:
                vector = self.embedding_engine.embed_query(name)
                ann_candidate = None
                try:
                    with self.driver.session(database=self.database) as session:
                        ann_candidate=session.run("""CALL db.index.vector.queryNodes('entity_embedding_m3_idx',20,$embedding)
                            YIELD node,score WHERE node.namespace=$ns AND node.base_type=$type
                            RETURN node.entity_key AS key,node.name AS name,node.description AS description,
                                node.description_embedding_m3 AS description_embedding,score
                            ORDER BY score DESC LIMIT 1""",
                            embedding=vector,ns=ns,type=base_type).single()
                except Exception:
                    ann_candidate=None
                if ann_candidate and float(ann_candidate.get("score",0))>=.97:
                    entity = {"entity_key":ann_candidate["key"],"name":ann_candidate["name"],
                              "base_type":base_type,"specific_type":base_type,
                              "namespace":ns,"alias":normalized,
                              "description":ann_candidate.get("description") or description or f"{base_type}: {ann_candidate['name']}",
                              "description_embedding_m3":ann_candidate.get("description_embedding")}
                    with self._entity_lock:
                        self._entity_cache[cache_key] = entity
                    return entity
        else:
            vector = None
        if vector is None:
            vector = self.embedding_engine.embed_query(name)
        key = _hash(f"{ns}:{base_type}:{normalized}")[:32]
        entity = {"entity_key": key, "name": name, "base_type": base_type,
                  "specific_type": base_type, "namespace": ns, "normalized_name": normalized,
                  "description": description or f"{base_type}: {name}",
                  "description_embedding_m3": None, "embedding_m3": vector,
                  "embedding_model_version": self._embedding_version()}
        with self._entity_lock:
            self._entity_cache[cache_key] = entity
        return entity

    @staticmethod
    def _is_relation_valid(source_type: str, target_type: str, relation: str) -> bool:
        return (source_type, relation, target_type) in RELATION_SCHEMA

    @log_latency
    def _stage_graph(self, document_id, source_uri, revision, file_hash, config, staged, payloads, job_id, now):
        with self.driver.session(database=self.database) as session:
            def write(tx):
                tx.run("""MERGE (j:IngestionJob {job_id:$job}) SET j.document_id=$doc,j.revision=$revision,j.file_hash=$hash,j.status='graph_pending',j.updated_at=$now
                    MERGE (d:Document {document_id:$doc}) ON CREATE SET d.created_at=$now
                    SET d.source_uri=$source,d.filename=$filename""", job=job_id, doc=document_id, revision=revision, hash=file_hash, now=now, source=source_uri, filename=os.path.basename(source_uri))
                def run_batches(query, rows, **parameters):
                    for offset in range(0, len(rows), self.write_batch_size):
                        tx.run(query, rows=rows[offset:offset + self.write_batch_size], **parameters)

                new_items = [item for item in staged if not item["reused"]]
                chunk_rows = [{"version": item["metadata"]["chunk_version_id"],
                               "logical": item["metadata"]["chunk_id"],
                               "props": item["metadata"]} for item in new_items]
                if chunk_rows:
                    run_batches("""UNWIND $rows AS row
                        MERGE (c:Chunk {chunk_version_id:row.version}) ON CREATE SET c=row.props
                        SET c.is_active=false,c.sync_job_id=$job
                        MERGE (ci:ChunkIdentity {chunk_id:row.logical}) SET ci.document_id=$doc
                        MERGE (c)-[:VERSION_OF]->(ci)""", chunk_rows, job=job_id, doc=document_id)
                link_rows = [{"version": item["metadata"]["chunk_version_id"]} for item in staged]
                if link_rows:
                    run_batches("""UNWIND $rows AS row
                        MATCH (d:Document {document_id:$doc})
                        WITH d,row
                        MATCH (c:Chunk {chunk_version_id:row.version})
                        MERGE (d)-[:HAS_CHUNK]->(c)""", link_rows, doc=document_id)

                entities = {}
                mentions = []
                claims = []
                projections: dict[str, list[dict]] = defaultdict(list)
                for item, extraction in payloads:
                    version = item["metadata"]["chunk_version_id"]
                    for entity in extraction["entities"]:
                        key = entity["entity_key"]
                        row = entities.setdefault(key, {
                            "key": key, "name": entity["name"],
                            "type": entity["base_type"], "specific": entity.get("specific_type", entity["base_type"]),
                            "namespace": entity.get("namespace", "global"),
                            "normalized": entity.get("normalized_name", _norm(entity["name"])),
                            "embedding": entity.get("embedding_m3"),
                            "description": entity.get("description"),
                            "description_embedding": entity.get("description_embedding_m3"),
                            "model_version": entity.get("embedding_model_version", "BAAI/bge-m3"),
                            "aliases": [],
                        })
                        alias = entity.get("alias")
                        if alias and alias != row["normalized"] and alias not in row["aliases"]:
                            row["aliases"].append(alias)
                        mentions.append({"key": key, "version": version})
                    for relation in extraction["relationships"]:
                        claim_id = _hash(f"{relation['source_key']}|{relation['relation']}|{relation['target_key']}")[:40]
                        evidence_id = _hash(f"{claim_id}|{version}|{relation['start_char']}|{relation['end_char']}")[:40]
                        confidence = None
                        claims.append({
                            "source": relation["source_key"], "target": relation["target_key"],
                            "version": version,
                            "claim": {"claim_id": claim_id, "relation_type": relation["relation"],
                                "confidence": confidence, "extraction_method": relation.get("extraction_method", "llm"),
                                "extractor_version": relation.get("extractor_version", EXTRACTION_VERSION),
                                "prompt_version": relation.get("prompt_version", PROMPT_VERSION),
                                "is_inferred": False, "rule_name": "", "rule_version": "",
                                "status": "pending", "created_at": now},
                            "evidence": {"evidence_id": evidence_id, "chunk_version_id": version,
                                "exact_sentence": relation["exact_sentence"],
                                "start_char": relation["start_char"], "end_char": relation["end_char"],
                                "extraction_method": relation.get("extraction_method", "llm"),
                                "confidence": confidence,
                                "extractor_version": relation.get("extractor_version", EXTRACTION_VERSION),
                                "prompt_version": relation.get("prompt_version", PROMPT_VERSION),
                                "is_active": False, "created_at": now},
                        })
                        if relation["relation"] in RELATION_TYPES:
                            projections[relation["relation"]].append({
                                "source": relation["source_key"], "target": relation["target_key"],
                                "claim": claim_id, "confidence": confidence,
                            })

                if entities:
                    run_batches("""UNWIND $rows AS row
                        MERGE (n:Entity {entity_key:row.key}) ON CREATE SET n.name=row.name,
                            n.base_type=row.type,n.specific_type=row.specific,n.namespace=row.namespace,
                            n.normalized_name=row.normalized,n.aliases=[],n.embedding_m3=row.embedding,
                            n.description=row.description,n.description_embedding_m3=row.description_embedding,
                            n.embedding_model_version=row.model_version,n.embedding_dimension=1024,
                            n.created_sync_job=$job,n.created_at=$now
                        SET n.updated_at=$now,
                            n.description=coalesce(n.description,row.description),
                            n.description_embedding_m3=coalesce(n.description_embedding_m3,row.description_embedding),
                            n.aliases=reduce(acc=coalesce(n.aliases,[]),alias IN row.aliases |
                                CASE WHEN alias IN acc THEN acc ELSE acc+alias END)""", list(entities.values()), now=now, job=job_id)
                if mentions:
                    run_batches("""UNWIND $rows AS row
                        MATCH (n:Entity {entity_key:row.key})
                        WITH n,row
                        MATCH (c:Chunk {chunk_version_id:row.version})
                        MERGE (n)-[:MENTIONED_IN]->(c)""", mentions)
                if claims:
                    run_batches("""UNWIND $rows AS row
                        MATCH (s:Entity {entity_key:row.source})
                        WITH s,row
                        MATCH (o:Entity {entity_key:row.target})
                        WITH s,o,row
                        MATCH (ch:Chunk {chunk_version_id:row.version})
                        MERGE (cl:Claim {claim_id:row.claim.claim_id}) ON CREATE SET cl=row.claim,cl.created_sync_job=$job
                        MERGE (s)-[:SUBJECT_OF]->(cl) MERGE (cl)-[:OBJECT]->(o)
                        MERGE (ev:Evidence {evidence_id:row.evidence.evidence_id}) ON CREATE SET ev=row.evidence,ev.created_sync_job=$job
                        MERGE (ch)-[:HAS_EVIDENCE]->(ev) MERGE (ev)-[:SUPPORTS_CLAIM]->(cl)""", claims, job=job_id)
                for relation_type, rows in projections.items():
                    # Relation names are selected only from the authoritative schema.
                    if relation_type not in RELATION_TYPES:
                        continue
                    run_batches(f"""UNWIND $rows AS row
                        MATCH (s:Entity {{entity_key:row.source}})
                        WITH s,row
                        MATCH (o:Entity {{entity_key:row.target}})
                        WITH s,o,row
                        MATCH (cl:Claim {{claim_id:row.claim}})
                        MERGE (s)-[p:{relation_type} {{claim_id:row.claim}}]->(o)
                        ON CREATE SET p.inferred=false,p.confidence=row.confidence,p.is_active=false,p.created_sync_job=$job""", rows, job=job_id)
                created_entities = tx.run("MATCH (n:Entity {created_sync_job:$job}) RETURN count(n) AS count", job=job_id).single()["count"]
                created_claims = tx.run("MATCH (n:Claim {created_sync_job:$job}) RETURN count(n) AS count", job=job_id).single()["count"]
                created_evidence = tx.run("MATCH (n:Evidence {created_sync_job:$job}) RETURN count(n) AS count", job=job_id).single()["count"]
                created_projections = tx.run("MATCH ()-[r]->() WHERE r.created_sync_job=$job RETURN count(r) AS count", job=job_id).single()["count"]
                return {"entities_created": int(created_entities), "claims_written": int(created_claims),
                        "evidence_created": int(created_evidence), "projection_edges_created": int(created_projections)}
            return session.execute_write(write)

    @log_latency
    def _activate_revision(self, doc, source, revision, file_hash, config, staged,
                           old_chunks, job, now, obsolete_ids=None):
        versions=[x["metadata"]["chunk_version_id"] for x in staged]
        old_ids = (
            list(obsolete_ids) if obsolete_ids is not None else
            [c["chunk_version_id"] for c in old_chunks if c["chunk_version_id"] not in versions]
        )
        with self.driver.session(database=self.database) as session:
            def activate(tx):
                tx.run("""MATCH (d:Document {document_id:$doc}) SET d.source_uri=$source,d.filename=$filename,d.file_hash=$hash,d.current_revision=$revision,
                    d.parser_version=$parser,d.chunker_version=$chunker,d.embedding_model_version=$embedding,d.extraction_version=$extraction,d.schema_version=$schema,d.inference_rules_version=$rules,d.sync_status='active',d.updated_at=$now
                    """, doc=doc,source=source,filename=os.path.basename(source),hash=file_hash,revision=revision,parser=config["parser_version"],chunker=config["chunker_version"],embedding=config["embedding_model_version"],extraction=config["extraction_version"],schema=config["schema_version"],rules=config["inference_rules_version"],now=now)
                tx.run("MATCH (c:Chunk) WHERE c.chunk_version_id IN $versions SET c.is_active=true,c.is_pending=false",versions=versions)
                tx.run("MATCH (c:Chunk)-[:HAS_EVIDENCE]->(ev:Evidence) WHERE c.chunk_version_id IN $versions SET ev.is_active=true",versions=versions)
                tx.run("MATCH (c:Chunk) WHERE c.chunk_version_id IN $obsolete SET c.is_active=false",obsolete=old_ids)
                tx.run("MATCH (c:Chunk)-[:HAS_EVIDENCE]->(ev:Evidence) WHERE c.chunk_version_id IN $obsolete SET ev.is_active=false",obsolete=old_ids)
                tx.run("MATCH (cl:Claim) WHERE EXISTS { MATCH (:Evidence {is_active:true})-[:SUPPORTS_CLAIM]->(cl) } SET cl.status='active'")
                tx.run("MATCH (cl:Claim) WHERE NOT EXISTS { MATCH (:Evidence {is_active:true})-[:SUPPORTS_CLAIM]->(cl) } AND coalesce(cl.is_inferred,false)=false SET cl.status='inactive'")
                tx.run("MATCH ()-[p]->() WHERE p.claim_id IS NOT NULL AND EXISTS { MATCH (cl:Claim {status:'active'}) WHERE cl.claim_id=p.claim_id } SET p.is_active=true")
                tx.run("MATCH ()-[p]->() WHERE p.claim_id IS NOT NULL AND EXISTS { MATCH (cl:Claim {status:'inactive'}) WHERE cl.claim_id=p.claim_id } SET p.is_active=false")
                tx.run("MATCH (j:IngestionJob {job_id:$job}) SET j.status='active_cleanup_pending',j.obsolete_ids=$obsolete,j.active_ids=$versions,j.updated_at=$now",
                       job=job,obsolete=old_ids,versions=versions,now=now)
            session.execute_write(activate)

    @log_latency
    def _cleanup_graph(self, obsolete_ids: list[str], document_id: str, delete_document: bool=False):
        with self.driver.session(database=self.database) as session:
            entity_keys=[]
            logical_chunk_ids=[]
            if obsolete_ids:
                record=session.run("""MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk) WHERE c.chunk_version_id IN $ids
                    RETURN collect(DISTINCT e.entity_key) AS keys""",ids=obsolete_ids).single()
                entity_keys=(record.get("keys") or []) if record else []
                identity_record = session.run("""MATCH (c:Chunk)-[:VERSION_OF]->(ci:ChunkIdentity)
                    WHERE c.chunk_version_id IN $ids
                    RETURN collect(DISTINCT ci.chunk_id) AS ids""", ids=obsolete_ids).single()
                logical_chunk_ids = (identity_record.get("ids") or []) if identity_record else []
                session.run("""MATCH (c:Chunk) WHERE c.chunk_version_id IN $ids
                    OPTIONAL MATCH (c)-[:HAS_EVIDENCE]->(ev:Evidence)-[:SUPPORTS_CLAIM]->(cl:Claim)
                    DETACH DELETE ev,c
                    WITH collect(DISTINCT cl) AS claims UNWIND claims AS claim
                    OPTIONAL MATCH (ev:Evidence)-[:SUPPORTS_CLAIM]->(claim)
                    WITH claim, count(CASE WHEN ev.is_active=true THEN 1 END) AS active_count
                    WHERE active_count=0 SET claim.status='inactive'
                    WITH claim MATCH ()-[p]->() WHERE p.claim_id=claim.claim_id DELETE p""", ids=obsolete_ids)
                if logical_chunk_ids:
                    session.run("""MATCH (ci:ChunkIdentity) WHERE ci.chunk_id IN $ids
                        AND NOT EXISTS { MATCH (:Chunk)-[:VERSION_OF]->(ci) }
                        DETACH DELETE ci""", ids=logical_chunk_ids)
            if delete_document:
                session.run("""MATCH (d:Document {document_id:$doc}) OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
                    DETACH DELETE c WITH d DETACH DELETE d""", doc=document_id)
                # Catch legacy/orphan Chunk nodes whose document_id property
                # survived even when their HAS_CHUNK relationship did not.
                session.run("MATCH (c:Chunk {document_id:$doc}) DETACH DELETE c", doc=document_id)
                session.run("MATCH (ci:ChunkIdentity {document_id:$doc}) DETACH DELETE ci",doc=document_id)
            elif obsolete_ids:
                session.run("""MATCH (ci:ChunkIdentity {document_id:$doc}) WHERE NOT EXISTS { MATCH (:Chunk)-[:VERSION_OF]->(ci) }
                    DETACH DELETE ci""",doc=document_id)
            # Consider only entities touched by the deleted versions; unrelated
            # orphan entities must not be collected as incidental cleanup.
            if entity_keys:
                session.run("""MATCH (e:Entity) WHERE e.entity_key IN $keys
                    AND NOT (e)-[:MENTIONED_IN]->(:Chunk {is_active:true})
                    AND NOT (e)-[:SUBJECT_OF]->(:Claim {status:'active'})
                    AND NOT (:Claim {status:'active'})-[:OBJECT]->(e)
                    DETACH DELETE e""",keys=entity_keys)

    def _validate_graph_versions(self, versions):
        with self.driver.session(database=self.database) as session:
            record=session.run("MATCH (c:Chunk) WHERE c.chunk_version_id IN $ids RETURN count(DISTINCT c) AS n",ids=versions).single()
            return bool(record and record["n"]==len(set(versions)))

    def _graph_version_count(self, versions: list[str]) -> int:
        if not versions:
            return 0
        with self.driver.session(database=self.database) as session:
            record = session.run(
                "MATCH (c:Chunk) WHERE c.chunk_version_id IN $ids RETURN count(c) AS n",
                ids=versions,
            ).single()
            return int(record["n"] if record else 0)

    def _get_document(self, document_id):
        with self.driver.session(database=self.database) as s:
            r=s.run("MATCH (d:Document {document_id:$id}) RETURN properties(d) AS props",id=document_id).single()
            return r["props"] if r else None

    def _get_active_chunks(self, document_id):
        with self.driver.session(database=self.database) as s:
            return [r["props"] for r in s.run("""MATCH (c:Chunk {is_active:true})
                WHERE c.document_id=$id OR EXISTS { MATCH (:Document {document_id:$id})-[:HAS_CHUNK]->(c) }
                RETURN properties(c) AS props""", id=document_id).data()]

    def _get_document_chunks(self, document_id):
        with self.driver.session(database=self.database) as s:
            return [r["props"] for r in s.run("""MATCH (c:Chunk)
                WHERE c.document_id=$id OR EXISTS { MATCH (:Document {document_id:$id})-[:HAS_CHUNK]->(c) }
                RETURN properties(c) AS props""", id=document_id).data()]

    @staticmethod
    def _match_chunks(document_id, chunks, old_chunks):
        old_hashes=[c.get("content_hash") or _hash(c.get("text", "")) for c in old_chunks]
        new_hashes=[_hash(t) for t,_ in chunks]
        old_to_new={}
        matcher=difflib.SequenceMatcher(a=old_hashes,b=new_hashes,autojunk=False)
        for block in matcher.get_matching_blocks():
            for offset in range(block.size): old_to_new[block.b+offset]=old_chunks[block.a+offset]["chunk_id"]
        used_old=set()
        for idx, logical in old_to_new.items():
            try: used_old.add(next(i for i,c in enumerate(old_chunks) if c["chunk_id"]==logical and old_hashes[i]==new_hashes[idx] and i not in used_old))
            except StopIteration: pass
        # Pair remaining chunks by section and nearby sequence position as modified chunks.
        assignments={}
        for new_i, logical in old_to_new.items(): assignments[new_i]=logical
        old_remaining=[i for i in range(len(old_chunks)) if i not in used_old]
        new_remaining=[i for i in range(len(chunks)) if i not in assignments]
        for ni, oi in zip(new_remaining, old_remaining):
            old_section=str(old_chunks[oi].get("section_path", "")); new_section=str(chunks[ni][1].get("section_path", ""))
            if old_section == new_section or abs(oi-ni) <= 1:
                assignments[ni]=old_chunks[oi]["chunk_id"]; used_old.add(oi)
        for idx,(text,meta) in enumerate(chunks):
            if idx not in assignments:
                anchor=str(meta.get("section_path") or "Main")
                base=f"{document_id}_chunk_{_hash(anchor+'|'+_hash(text))[:20]}"
                candidate=base; suffix=1
                used_ids=set(assignments.values())
                while candidate in used_ids:
                    candidate=f"{base}_{suffix}"; suffix+=1
                assignments[idx]=candidate
        added=sum(1 for i in assignments if assignments[i] not in {c["chunk_id"] for c in old_chunks})
        modified=sum(1 for i in assignments if assignments[i] in {c["chunk_id"] for c in old_chunks} and _hash(chunks[i][0]) != next((c.get("content_hash") or _hash(c.get("text","")) for c in old_chunks if c["chunk_id"]==assignments[i]), ""))
        removed=max(0,len(old_chunks)-sum(1 for x in assignments.values() if x in {c["chunk_id"] for c in old_chunks}))
        return [assignments[i] for i in range(len(chunks))], {"chunks_added":added,"chunks_modified":modified,"chunks_removed":removed}

    def _create_job(self, job, doc, revision, file_hash, status, now):
        with self.driver.session(database=self.database) as s:
            s.run("MERGE (j:IngestionJob {job_id:$job}) ON CREATE SET j.document_id=$doc,j.revision=$revision,j.file_hash=$hash,j.created_at=$now SET j.status=$status,j.updated_at=$now",job=job,doc=doc,revision=revision,hash=file_hash,status=status,now=now)

    def _update_job(self, job, status, error=None):
        with self.driver.session(database=self.database) as s:
            s.run("MATCH (j:IngestionJob {job_id:$job}) SET j.status=$status,j.error=$error,j.updated_at=$now",job=job,status=status,error=error,now=_now())

    def _embedding_version(self):
        model_name = getattr(self.embedding_engine, "model_name", None)
        if model_name != "BAAI/bge-m3":
            raise RuntimeError("Graph synchronization requires the configured BAAI/bge-m3 embedding service")
        return model_name

    @log_latency
    def recompute_inferences(self) -> int:
        """Rebuild the supported vendor-delay/failure projection from active claims."""
        rule=INFERENCE_RULES["supply_chain_bottleneck"]
        query = """MATCH (wo:Entity)-[d:DELAYED_BY {is_active:true}]->(vendor:Entity)
            MATCH (wo)-[t:TARGETS {is_active:true}]->(asset:Entity)
            MATCH (event:Entity)-[f:FAILED_ON {is_active:true}]->(asset)
            MATCH (cd:Claim {status:'active'}),(ct:Claim {status:'active'}),(cf:Claim {status:'active'})
            WHERE cd.claim_id=d.claim_id AND ct.claim_id=t.claim_id AND cf.claim_id=f.claim_id
            RETURN DISTINCT vendor.entity_key AS vendor,event.entity_key AS event,
                vendor.name AS vendor_name,event.name AS event_name,
                [d.claim_id,t.claim_id,f.claim_id] AS premises"""
        with self.driver.session(database=self.database) as session:
            candidates=session.run(query).data()
        expected=set()
        inferred_rows=[]
        for row in candidates:
            premises=sorted(row["premises"])
            claim_id=_hash(rule["name"]+"|"+"|".join(premises))[:40]
            expected.add(claim_id)
            inferred_rows.append({"vendor": row["vendor"], "event": row["event"], "id": claim_id,
                                  "confidence": None, "premises": premises})
        write_query = """UNWIND $rows AS row
            MATCH (s:Entity {entity_key:row.vendor}),(o:Entity {entity_key:row.event})
            MERGE (cl:Claim {claim_id:row.id}) ON CREATE SET cl.relation_type=$relation,cl.is_inferred=true,
                cl.rule_name=$rule,cl.rule_version=$version,cl.extraction_method='deterministic_rule',cl.created_at=datetime()
            SET cl.confidence=row.confidence,cl.status='active',cl.is_inferred=true,
                cl.rule_name=$rule,cl.rule_version=$version
            MERGE (s)-[:SUBJECT_OF]->(cl) MERGE (cl)-[:OBJECT]->(o)
            WITH cl,s,o,row UNWIND row.premises AS premise_id
            MATCH (premise:Claim {claim_id:premise_id,status:'active'}) MERGE (premise)-[:DERIVED_FROM]->(cl)
            WITH cl,s,o,row MERGE (s)-[p:CONTRIBUTED_TO_FAILURE {claim_id:row.id}]->(o)
            SET p.inferred=true,p.is_active=true,p.confidence=cl.confidence,p.rule_name=$rule"""
        for start in range(0, len(inferred_rows), self.write_batch_size):
            with self.driver.session(database=self.database) as session:
                session.run(write_query, rows=inferred_rows[start:start+self.write_batch_size],
                            relation=rule["conclusion"], rule=rule["name"], version=rule["version"])
        with self.driver.session(database=self.database) as session:
            old=session.run("MATCH (c:Claim {is_inferred:true,status:'active'}) RETURN c.claim_id AS id").data()
            stale=[r["id"] for r in old if r["id"] not in expected]
            if stale:
                session.run("""MATCH (c:Claim) WHERE c.claim_id IN $ids SET c.status='inactive'
                    WITH collect(c.claim_id) AS ids MATCH ()-[p:CONTRIBUTED_TO_FAILURE]->() WHERE p.claim_id IN ids SET p.is_active=false""",ids=stale)
        return len(expected)

    def close(self):
        if self.driver is not None:
            self.driver.close()
