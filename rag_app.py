"""Application lifecycle and integration for versioned industrial GraphRAG."""
from __future__ import annotations

import logging
import argparse
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent

# Keep Hugging Face weights across Colab disconnects/runtime resets.
# Google Drive's FUSE mount can mishandle the Hub's normal snapshot symlinks,
# so use its no-symlink cache mode and store the real files on Drive.
# If Drive is not mounted, fall back to /content and report that the cache is
# temporary; users must mount Drive before starting PlantOps for persistence.
HF_CACHE_PERSISTENT = False
_drive_my_drive = Path(os.getenv("PLANTOPS_DRIVE_MYDRIVE", "/content/drive/MyDrive")).expanduser()
if Path("/content").is_dir() and _drive_my_drive.is_dir():
    _runtime_hf_cache = Path(os.getenv(
        "PLANTOPS_HF_CACHE_DIR", str(_drive_my_drive / "PlantOps_Model_Cache")
    )).expanduser()
    HF_CACHE_PERSISTENT = True
elif Path("/content").is_dir():
    _runtime_hf_cache = Path("/content/huggingface_cache")
else:
    _runtime_hf_cache = None

if _runtime_hf_cache is not None:
    _runtime_hf_cache.mkdir(parents=True, exist_ok=True)
    _hub_cache = _runtime_hf_cache / "hub"
    _hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(_runtime_hf_cache)
    os.environ["HF_HUB_CACHE"] = str(_hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(_hub_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(_hub_cache)
    # On a Drive/FUSE filesystem, materialize files instead of relying on
    # symlinks from snapshots into the blobs directory.
    if HF_CACHE_PERSISTENT:
        os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

HF_CACHE_DIRECTORY = os.getenv(
    "HF_HOME", str(Path.home() / ".cache" / "huggingface")
)

import document_loader
import vectorstore_retriever
import workflow
import yaml_reader
from embeddings import LocalSentenceTransformerEmbeddings
from graph_builder import GraphBuilder, load_gliner_model
from graph_vectors import ChromaChunkAdapter
from telemetry import log_latency, record_timing

YAML_FILE_PATH = APP_DIR / "application.yaml"
SUPPORTED_SOURCE_SUFFIXES = {".pdf", ".txt", ".json", ".md", ".docx", ".csv"}
IGNORED_DIRECTORY_NAMES = {".git", ".cache", "__pycache__", "venv", ".venv", "chroma_db"}
logger = logging.getLogger(__name__)


def _timed_initialization(stage: str, operation, progress_callback=None):
    """Run one startup operation and persist its elapsed time, including errors."""
    started = time.perf_counter()
    try:
        if progress_callback:
            progress_callback(f"Starting: {stage.replace('_', ' ')}")
        result = operation()
    except Exception as exc:
        record_timing(
            "backend_init_stage", time.perf_counter() - started,
            operation=stage, status="error", error_type=type(exc).__name__,
        )
        raise
    record_timing(
        "backend_init_stage", time.perf_counter() - started,
        operation=stage, status="ok",
    )
    if progress_callback:
        progress_callback(f"Ready: {stage.replace('_', ' ')}")
    return result


def _load_runtime_environment() -> None:
    """Load local .env values or Colab Secrets without overriding exported values."""
    for env_file in (APP_DIR / ".env", APP_DIR.parent / ".env"):
        if env_file.is_file():
            load_dotenv(env_file, override=False)
    try:
        from google.colab import userdata
    except ImportError:
        return
    for name in (
        "GROQ_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL",
        "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE",
    ):
        if os.getenv(name):
            continue
        try:
            value = userdata.get(name)
        except Exception:
            value = None
        if value:
            os.environ[name] = str(value)


def collect_source_files(directory: str | Path) -> list[str]:
    """Collect supported documents from a runtime-visible folder, without UI upload caps."""
    source_root = Path(directory).expanduser().resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(f"Dataset folder does not exist or is not a directory: {source_root}")
    files: list[str] = []
    for current, directories, names in os.walk(source_root):
        directories[:] = sorted(name for name in directories if name not in IGNORED_DIRECTORY_NAMES)
        for name in names:
            path = Path(current) / name
            if path.suffix.lower() not in SUPPORTED_SOURCE_SUFFIXES:
                continue
            if name.casefold() in {"nodes.csv", "edges.csv"}:
                logger.warning("Skipping pre-defined graph structure file: %s", path)
                continue
            files.append(str(path))
    return sorted(files, key=str.casefold)


def _local_small_talk_reply(query: str) -> str | None:
    """Answer only exact, obvious social turns locally; let mixed queries reach RAG."""
    if not isinstance(query, str) or len(query) > 120:
        return None
    normalized = re.sub(r"[^a-z0-9]+", " ", query.casefold()).strip()
    replies = {
        "hi": "Hi! Ask me about the industrial records when you’re ready.",
        "hello": "Hello! Ask me about the industrial records when you’re ready.",
        "hey": "Hey! Ask me about the industrial records when you’re ready.",
        "hi there": "Hi! Ask me about the industrial records when you’re ready.",
        "hello there": "Hello! Ask me about the industrial records when you’re ready.",
        "hey there": "Hey! Ask me about the industrial records when you’re ready.",
        "good morning": "Good morning! What would you like to know about the industrial records?",
        "good afternoon": "Good afternoon! What would you like to know about the industrial records?",
        "good evening": "Good evening! What would you like to know about the industrial records?",
        "how are you": "I’m ready to help with questions about the industrial records.",
        "how is it going": "I’m ready to help with questions about the industrial records.",
        "whats up": "I’m here and ready to help with the industrial records.",
        "thanks": "You’re welcome!",
        "thank you": "You’re welcome!",
        "thanks a lot": "You’re welcome!",
        "thank you so much": "You’re welcome!",
        "bye": "Goodbye!",
        "goodbye": "Goodbye!",
        "see you": "See you!",
        "who are you": "I’m an assistant for questions grounded in the ingested industrial records.",
        "what can you do": "I can answer questions using the ingested industrial records and show their source documents.",
    }
    return replies.get(normalized)


def check_runtime_environment() -> dict[str, str | bool]:
    """Preflight mandatory GPU/model services and report Neo4j independently.

    Chroma + vector retrieval can serve existing data while Aura is temporarily
    unreachable. Neo4j is therefore reported as a separate graph capability,
    rather than making this entire preflight fail.
    """
    config = yaml_reader.validate_application_config(
        yaml_reader.YamlConfigReader(YAML_FILE_PATH).config
    )
    models = config["models"]
    evaluation = config["evaluation"]
    if models["embedding_device"] != "cuda" or models["reranker_device"] != "cuda":
        raise RuntimeError("GPU-only mode requires embedding_device and reranker_device to both be 'cuda'")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is unavailable (PyTorch {torch.__version__}, CUDA build {torch.version.cuda}); "
            "select a Colab GPU runtime and reconnect."
        )
    required_secrets = ["GROQ_API_KEY"]
    if evaluation["enabled"]:
        required_secrets.append("GEMINI_API_KEY")
    missing = [name for name in required_secrets if not os.getenv(name)]
    if missing:
        raise RuntimeError("Missing required runtime secrets: " + ", ".join(missing))

    neo4j_status = "not configured"
    neo4j_error = ""
    neo4j_values = [os.getenv("NEO4J_URI"), os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")]
    if all(neo4j_values):
        driver = None
        try:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(
                os.environ["NEO4J_URI"],
                auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
            )
            driver.verify_connectivity()
            neo4j_status = "connected"
        except Exception as exc:
            neo4j_status = "unavailable"
            neo4j_error = f"{type(exc).__name__}: {exc}"
        finally:
            if driver is not None:
                driver.close()
    elif any(neo4j_values):
        neo4j_status = "incomplete configuration"
        neo4j_error = "Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD together."

    return {
        "ready": True,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "neo4j": neo4j_status,
        "neo4j_error": neo4j_error,
        "groq_api_key": "present (not validated by an API request)",
        "ragas_judge_provider": "Gemini OpenAI-compatible API",
        "gemini_api_key": (
            "present (not validated by an API request)"
            if os.getenv("GEMINI_API_KEY") else "missing (evaluation disabled)"
        ),
        "ragas_judge_model": os.getenv("GEMINI_MODEL", str(evaluation["model"])),
        "answer_model": str(models["answer"]),
        "evidence_review_model": str(models["evidence_review"]),
        "embedding_model": str(models["embedding"]),
        "reranker_model": str(models["reranker"]),
    }


class App:
    def __init__(
        self, doc_loader=document_loader.DocumentLoaderSplitter,
        embedding_model=None, progress_callback=None,
    ):
        _load_runtime_environment()
        startup_started = time.perf_counter()
        self.progress_callback = progress_callback
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            force=True,
        )
        self.doc_loader = doc_loader
        self.config_reader = yaml_reader.YamlConfigReader(YAML_FILE_PATH)
        self.config = yaml_reader.validate_application_config(self.config_reader.config)
        self.models = self.config["models"]
        self.retrieval_config = self.config["retrieval"]
        self.ingestion_config = self.config["ingestion"]
        self.evaluation_config = self.config["evaluation"]
        self.collection_name = str(self.config["collection_name"])
        persist_path = Path(os.getenv(
            "CHROMA_PERSIST_DIRECTORY", str(self.config["persist_directory"])
        )).expanduser()
        if not persist_path.is_absolute():
            persist_path = APP_DIR / persist_path
        self.persist_directory = str(persist_path.resolve())
        embedding_name = str(self.models["embedding"])
        self.embedding_model = embedding_model
        self.reranker_model = str(self.models["reranker"])
        self.model_name = str(self.models["answer"])
        self.evidence_review_model_name = str(self.models["evidence_review"])
        self.agent_helper = None
        self.agent_bundle = None
        self.gliner_model = None
        self.ingestion_model_error = None
        self.vector_store_retriever = None
        self.app = None
        self.workflow_manager = None
        self.startup_error = None
        self.neo4j_schema_ready = False
        self.neo4j_error = None
        self.neo4j_recovery_report = None
        try:
            if self.models["embedding_device"] != "cuda" or self.models["reranker_device"] != "cuda":
                raise RuntimeError("GPU-only mode requires embedding_device and reranker_device to both be 'cuda'")
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("GPU-only mode requires a CUDA-enabled PyTorch installation") from exc
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"GPU-only mode cannot start: CUDA is unavailable (PyTorch {torch.__version__}, "
                    f"CUDA build {torch.version.cuda}). Select a Colab GPU runtime and reconnect."
                )
            # Neo4j is an independently reported graph capability. A DNS/Aura
            # outage must not prevent the local GPU + Chroma vector path from
            # coming online. Document ingestion still requires Neo4j below.
            required_secrets = ["GROQ_API_KEY"]
            if self.evaluation_config["enabled"]:
                required_secrets.append("GEMINI_API_KEY")
            missing_secrets = [name for name in required_secrets if not os.getenv(name)]
            if missing_secrets:
                raise RuntimeError(
                    "Missing required runtime secrets: " + ", ".join(missing_secrets)
                    + ". Set these values in the .env beside rag_app.py or in Colab Secrets; "
                    "no model weights were loaded."
                )
            if embedding_name != "BAAI/bge-m3":
                raise ValueError("application.yaml must configure BAAI/bge-m3")
            if self.reranker_model != "BAAI/bge-reranker-v2-m3":
                raise ValueError("application.yaml must configure BAAI/bge-reranker-v2-m3")
            if not self.model_name:
                raise ValueError("application.yaml is missing models.answer")
            if self.embedding_model is None:
                self.embedding_model = _timed_initialization(
                    "embedding_model_load",
                    lambda: LocalSentenceTransformerEmbeddings(
                        model_name=embedding_name,
                        device=self.models["embedding_device"],
                        max_seq_length=int(self.models["embedding_max_seq_length"]),
                        batch_size=int(self.models["embedding_batch_size"]),
                    ),
                    progress_callback=self.progress_callback,
                )
            from agent import AgentHelper
            generation_config = self.config["generation"]
            extraction_config = self.config["relationship_extraction"]
            self.agent_helper = _timed_initialization(
                "agent_configuration",
                lambda: AgentHelper(
                    self.model_name,
                    self.config["prompts_file"],
                    answer_max_tokens=int(generation_config["max_output_tokens"]),
                    extraction_max_tokens=int(extraction_config["max_output_tokens"]),
                    evidence_review_model=self.evidence_review_model_name,
                    evidence_review_max_output_tokens=int(
                        generation_config["evidence_review_max_output_tokens"]
                    ),
                    model_max_retries=int(generation_config["model_max_retries"]),
                    relationship_max_retries=int(extraction_config["max_retries"]),
                    relationship_request_timeout_seconds=int(
                        extraction_config["request_timeout_seconds"]
                    ),
                ),
                progress_callback=self.progress_callback,
            )
            self._initialize_pipeline()
            # Preload the ingestion-only local entity extractor now, while the
            # user is explicitly starting the backend. Ingestion no longer pays
            # the first GLiNER/DeBERTa download and initialization penalty.
            self._preload_ingestion_model()
            record_timing(
                "backend_initialization", time.perf_counter() - startup_started,
                status="ok",
            )
        except Exception as exc:
            record_timing(
                "backend_initialization", time.perf_counter() - startup_started,
                status="error", error_type=type(exc).__name__,
            )
            logger.exception("Application startup failed")
            self.startup_error = str(exc)
            raise

    def _initialize_neo4j_recovery(self):
        """Initialize Neo4j schema and recover interrupted sync jobs safely.

        The driver is created here (rather than inside GraphBuilder) so it can
        always be closed when DNS, TLS, authentication, schema, or recovery
        initialization fails. GraphBuilder owns the driver after construction.
        """
        names = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
        missing = [name for name in names if not os.getenv(name)]
        if missing:
            raise RuntimeError(
                "Neo4j is not configured. Missing: " + ", ".join(missing)
            )

        from neo4j import GraphDatabase

        driver = None
        builder = None
        try:
            driver = GraphDatabase.driver(
                os.environ["NEO4J_URI"].strip(),
                auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
            )
            _timed_initialization(
                "neo4j_connectivity_check",
                driver.verify_connectivity,
                progress_callback=self.progress_callback,
            )
            builder = _timed_initialization(
                "neo4j_schema_and_driver_init",
                lambda: GraphBuilder(
                    embedding_engine=self.embedding_model,
                    vector_adapter=ChromaChunkAdapter(
                        self.vector_store_retriever.vectorstore, self.embedding_model
                    ),
                    driver=driver,
                    database=os.getenv("NEO4J_DATABASE", "neo4j"),
                    initialize_models=False,
                    entity_extraction_model_id=self.models["entity_extraction"],
                    write_batch_size=int(
                        self.ingestion_config["neo4j_write_batch_size"]
                    ),
                    relation_max_output_tokens=int(
                        self.config["relationship_extraction"]["max_output_tokens"]
                    ),
                    relation_max_retries=int(
                        self.config["relationship_extraction"]["max_retries"]
                    ),
                    relation_timeout_seconds=int(
                        self.config["relationship_extraction"]["request_timeout_seconds"]
                    ),
                    relation_retry_attempts=int(
                        self.config["relationship_extraction"]["retry_attempts"]
                    ),
                    relation_retry_delay_seconds=float(
                        self.config["relationship_extraction"]["retry_delay_seconds"]
                    ),
                ),
                progress_callback=self.progress_callback,
            )
            # Ownership has transferred to GraphBuilder; its close() now owns
            # the driver even when pending-job recovery raises.
            driver = None
            recovery = _timed_initialization(
                "neo4j_pending_job_recovery",
                builder.recover_pending_jobs,
                progress_callback=self.progress_callback,
            )
            if recovery.get("failed"):
                raise RuntimeError(
                    f"Pending ingestion recovery failed: {recovery['failed']}"
                )
            self.neo4j_recovery_report = recovery
            self.neo4j_schema_ready = True
            self.neo4j_error = None
            return recovery
        finally:
            if builder is not None:
                builder.close()
            elif driver is not None:
                driver.close()

    def _ensure_neo4j_for_ingestion(self) -> None:
        """Reconnect/recover before any write that requires graph consistency."""
        graph_connection_ready = bool(
            self.workflow_manager
            and self.workflow_manager.graph_retriever is not None
        )
        if self.neo4j_schema_ready and graph_connection_ready:
            return
        try:
            self._initialize_neo4j_recovery()
        except Exception as exc:
            self.neo4j_schema_ready = False
            self.neo4j_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(
                "Document ingestion requires the Neo4j graph database, but it is "
                f"currently unavailable: {self.neo4j_error}. No document or vector "
                "records were changed. Verify NEO4J_URI and Aura DNS/connectivity, "
                "then reconnect and retry."
            ) from exc

    def _preload_ingestion_model(self) -> bool:
        """Load GLiNER during backend startup and retain its weights on disk.

        A failed preload does not disable read-only RAG. It is surfaced in
        health_status(), and ingest() refuses to start until the model loads.
        """
        if self.gliner_model is not None:
            self.ingestion_model_error = None
            return True
        try:
            self.gliner_model = _timed_initialization(
                "gliner_ingestion_model_load",
                lambda: load_gliner_model(
                    self.embedding_model, model_id=self.models["entity_extraction"]
                ),
                progress_callback=self.progress_callback,
            )
            if self.gliner_model is None:
                raise RuntimeError("GLiNER loader returned no model")
            self.ingestion_model_error = None
            return True
        except Exception as exc:
            self.gliner_model = None
            self.ingestion_model_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Could not preload the GLiNER ingestion model")
            return False

    def _initialize_pipeline(self):
        if self.embedding_model is None:
            raise RuntimeError("BGE-M3 model is not initialized")
        if self.agent_helper is None:
            from agent import AgentHelper
            generation_config = self.config["generation"]
            extraction_config = self.config["relationship_extraction"]
            self.agent_helper = AgentHelper(
                self.model_name,
                self.config["prompts_file"],
                answer_max_tokens=int(generation_config["max_output_tokens"]),
                extraction_max_tokens=int(extraction_config["max_output_tokens"]),
                evidence_review_model=self.evidence_review_model_name,
                evidence_review_max_output_tokens=int(
                    generation_config["evidence_review_max_output_tokens"]
                ),
                model_max_retries=int(generation_config["model_max_retries"]),
                relationship_max_retries=int(extraction_config["max_retries"]),
                relationship_request_timeout_seconds=int(
                    extraction_config["request_timeout_seconds"]
                ),
            )
        self.vector_store_retriever = _timed_initialization(
            "chroma_bm25_reranker_init",
            lambda: vectorstore_retriever.VectorStoreRetriever(
                documents=None,
                collection_name=self.collection_name,
                embedding_model=self.embedding_model,
                reranker_model=self.reranker_model,
                fetch_k=int(self.retrieval_config["fetch_k"]),
                candidate_fetch_multiplier=int(
                    self.retrieval_config["candidate_fetch_multiplier"]
                ),
                candidate_k=int(self.retrieval_config["candidate_k"]),
                rerank_top_k=int(self.retrieval_config["top_k"]),
                rrf_k=int(self.retrieval_config["rrf_k"]),
                bm25_k=int(self.retrieval_config["bm25_k"]),
                persist_directory=self.persist_directory,
                reranker_device=self.models["reranker_device"],
                reranker_max_length=int(self.models["reranker_max_length"]),
                reranker_batch_size=int(self.models["reranker_batch_size"]),
            ),
            progress_callback=self.progress_callback,
        )
        # Neo4j is optional for read-only vector retrieval. Keep the GPU +
        # Chroma pipeline online during Aura/DNS outages, but record the graph
        # failure and block graph/vector ingestion until schema recovery works.
        neo4j_started = time.perf_counter()
        try:
            self._initialize_neo4j_recovery()
            record_timing(
                "neo4j_optional_initialization",
                time.perf_counter() - neo4j_started,
                status="ok",
            )
        except Exception as exc:
            self.neo4j_schema_ready = False
            self.neo4j_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Neo4j graph initialization unavailable; continuing in vector-only mode: %s",
                self.neo4j_error,
            )
            record_timing(
                "neo4j_optional_initialization",
                time.perf_counter() - neo4j_started,
                status="error", error_type=type(exc).__name__,
            )
        agents = self.agent_bundle or self.agent_helper.get_agents()
        self.agent_bundle = agents
        self.workflow_manager = _timed_initialization(
            "workflow_ragas_init",
            lambda: workflow.WorkflowManager(
                retriever=self.vector_store_retriever.get_retriever(),
                agents=agents,
                max_retries=int(self.evaluation_config["max_supervisor_retries"]),
                embedding_engine=self.embedding_model,
                evaluation_enabled=bool(self.evaluation_config["enabled"]),
                faithfulness_retry_threshold=float(self.evaluation_config["faithfulness_retry_threshold"]),
                generation_config=self.config["generation"],
                retrieval_config=self.retrieval_config,
                query_understanding_config=self.config["query_understanding"],
                answer_coverage_retry_threshold=float(self.evaluation_config["answer_coverage_retry_threshold"]),
                context_relevance_retry_threshold=float(self.evaluation_config["context_relevance_retry_threshold"]),
                evaluation_max_output_tokens=int(self.evaluation_config["max_output_tokens"]),
                evaluation_model=(
                    os.getenv("GEMINI_MODEL")
                    or str(self.evaluation_config["model"])
                ),
                evaluation_base_url=(
                    os.getenv("GEMINI_OPENAI_BASE_URL")
                    or str(self.evaluation_config["base_url"])
                ),
                evaluation_request_timeout_seconds=float(
                    self.evaluation_config["request_timeout_seconds"]
                ),
                evaluation_metric_timeout_seconds=float(
                    self.evaluation_config["metric_timeout_seconds"]
                ),
                evaluation_total_timeout_seconds=float(
                    self.evaluation_config["total_timeout_seconds"]
                ),
                evaluation_worker_count=int(self.evaluation_config["worker_count"]),
                evaluation_provider_retry_attempts=int(
                    self.evaluation_config["provider_retry_attempts"]
                ),
                evaluation_provider_retry_delay_seconds=float(
                    self.evaluation_config["provider_retry_delay_seconds"]
                ),
            ),
            progress_callback=self.progress_callback,
        )
        self.app = self.workflow_manager.build_workflow()
        self.startup_error = None
        logger.info("BGE-M3 retrieval pipeline initialized on collection %s", self.collection_name)

    @log_latency
    def ingest(self, pdf_file_paths=None, urls=None, *, replace_by_filename: bool = False):
        """Load sources concurrently, synchronize safely, then refresh BM25 once."""
        file_paths = list(pdf_file_paths or [])
        url_list = list(urls or [])
        if not file_paths and not url_list:
            return {"documents_processed": 0, "documents_failed": 0, "message": "No sources provided"}
        if self.vector_store_retriever is None:
            self._initialize_pipeline()
        if self.gliner_model is None and not self._preload_ingestion_model():
            raise RuntimeError(
                "Ingestion is blocked because GLiNER could not be loaded during startup: "
                f"{self.ingestion_model_error or 'unknown model-loading error'}. "
                "Check the persistent Hugging Face cache and GPU memory, then reconnect."
            )

        # The synchronization protocol stages Chroma revisions together with
        # Neo4j provenance. Do not silently downgrade ingestion to vector-only.
        self._ensure_neo4j_for_ingestion()

        loader = self.doc_loader(
            file_paths=file_paths,
            urls=url_list,
            chunk_size=int(self.ingestion_config["chunk_size"]),
            chunk_overlap=int(self.ingestion_config["chunk_overlap"]),
            max_file_workers=int(self.ingestion_config["file_workers"]),
            max_url_workers=int(self.ingestion_config["url_workers"]),
            timeout_seconds=int(self.ingestion_config["url_timeout_seconds"]),
        )
        documents = loader.load_and_split()
        load_errors = list(getattr(loader, "load_errors", []))
        if not documents:
            raise RuntimeError("No documents could be loaded: " + "; ".join(error["error"] for error in load_errors))
        if self.vector_store_retriever is None:
            self._initialize_pipeline()

        adapter = ChromaChunkAdapter(self.vector_store_retriever.vectorstore, self.embedding_model)
        builder = None
        synchronization_started = False
        try:
            builder = GraphBuilder(
                embedding_engine=self.embedding_model,
                vector_adapter=adapter,
                write_batch_size=int(self.ingestion_config["neo4j_write_batch_size"]),
                relationship_workers=int(self.ingestion_config["relationship_workers"]),
                relation_max_output_tokens=int(
                    self.config["relationship_extraction"]["max_output_tokens"]
                ),
                relation_max_retries=int(
                    self.config["relationship_extraction"]["max_retries"]
                ),
                relation_timeout_seconds=int(
                    self.config["relationship_extraction"]["request_timeout_seconds"]
                ),
                relation_retry_attempts=int(
                    self.config["relationship_extraction"]["retry_attempts"]
                ),
                relation_retry_delay_seconds=float(
                    self.config["relationship_extraction"]["retry_delay_seconds"]
                ),
                entity_extraction_model_id=self.models["entity_extraction"],
                relation_model=self.model_name,
                relation_chain=(self.agent_bundle or self.agent_helper.get_agents()).get("relation_chain"),
                gliner_model=self.gliner_model,
                prompts_file=self.config["prompts_file"],
            )
            self.gliner_model = builder.gliner_model
            synchronization_started = True
            report = builder.build_graph(documents, replace_by_filename=replace_by_filename)
            report["load_errors"] = load_errors
            # Rebuild from Chroma after every completed synchronization attempt.
            # A same-size replacement can keep collection.count() unchanged, so
            # the old persistent BM25 snapshot is not a safe cache hit.
            if report.get("documents_processed", 0) or report.get("documents_failed", 0):
                self.vector_store_retriever.refresh_sparse_index(force=True)
            return report
        except Exception:
            logger.exception("Document synchronization could not complete")
            # GraphBuilder can fail after changing the active vector revision
            # (for example, during post-activation cleanup). Refresh the sparse
            # corpus from Chroma before allowing subsequent queries.
            if synchronization_started and self.vector_store_retriever is not None:
                try:
                    self.vector_store_retriever.refresh_sparse_index(force=True)
                except Exception:
                    logger.exception("Could not reconcile BM25 after failed document synchronization")
            raise
        finally:
            if builder:
                builder.close()

    def ingest_directory(self, directory: str | Path) -> dict:
        """Ingest every supported source file under a local or mounted runtime directory."""
        files = collect_source_files(directory)
        if not files:
            raise RuntimeError(f"No supported documents found under {Path(directory).expanduser().resolve()}")
        logger.info("Starting folder ingestion: %d supported files", len(files))
        report = self.ingest(pdf_file_paths=files)
        report["source_directory"] = str(Path(directory).expanduser().resolve())
        report["source_files_discovered"] = len(files)
        return report

    def update_chunk(self, document_id, chunk_id, new_text, metadata=None):
        if self.vector_store_retriever is None:
            self._initialize_pipeline()
        self._ensure_neo4j_for_ingestion()
        adapter = ChromaChunkAdapter(self.vector_store_retriever.vectorstore, self.embedding_model)
        builder = GraphBuilder(embedding_engine=self.embedding_model, vector_adapter=adapter, initialize_models=False)
        try:
            result = builder.update_chunk(document_id, chunk_id, new_text, metadata)
        except Exception:
            try:
                self.vector_store_retriever.refresh_sparse_index(force=True)
            except Exception:
                logger.exception("Could not reconcile BM25 after failed chunk update")
            raise
        else:
            self.vector_store_retriever.refresh_sparse_index(force=True)
            return result
        finally:
            builder.close()

    def delete_document(self, document_id):
        if self.vector_store_retriever is None:
            self._initialize_pipeline()
        self._ensure_neo4j_for_ingestion()
        adapter = ChromaChunkAdapter(self.vector_store_retriever.vectorstore, self.embedding_model)
        builder = GraphBuilder(embedding_engine=self.embedding_model, vector_adapter=adapter, initialize_models=False)
        try:
            result = builder.delete_document(document_id)
        except Exception:
            try:
                self.vector_store_retriever.refresh_sparse_index(force=True)
            except Exception:
                logger.exception("Could not reconcile BM25 after failed document deletion")
            raise
        else:
            self.vector_store_retriever.refresh_sparse_index(force=True)
            return result
        finally:
            builder.close()

    def invoke(
        self,
        query,
        retries=None,
        answer_mode=None,
        grounding_validation_enabled=None,
        query_understanding_enabled=None,
    ):
        local_reply = _local_small_talk_reply(query)
        if local_reply is not None:
            record_timing(
                "request_prequalification", 0,
                status="handled_locally", operation="small_talk",
                llm_calls=0, result_count=0,
            )
            return [{"prequalification": {
                "question": str(query),
                "generation": local_reply,
                "generation_status": "ok",
                "evaluation_status": "skipped",
                "evaluation_reason": "This exact small-talk message was handled locally; no retrieval or LLM call was made.",
                "selected_evidence": [],
                "documents": [],
                "vector_status": "not run (local small-talk reply)",
                "graph_status": "not run (local small-talk reply)",
                "system_confidence": "Local response; retrieval and generation models were bypassed",
                "prequalification": "social_only",
            }}]
        if self.startup_error:
            return [{"system": {"generation": f"Database/model initialization failed: {self.startup_error}"}}]
        if not self.app:
            return [{"system": {"generation": "Load the BGE-M3 collection or ingest a source first."}}]
        state = {"question": query}
        if grounding_validation_enabled is not None:
            if not isinstance(grounding_validation_enabled, bool):
                raise TypeError("grounding_validation_enabled must be a boolean")
            state["grounding_validation_enabled"] = grounding_validation_enabled
        if query_understanding_enabled is not None:
            if not isinstance(query_understanding_enabled, bool):
                raise TypeError("query_understanding_enabled must be a boolean")
            state["query_understanding_enabled"] = query_understanding_enabled
        if answer_mode is not None:
            normalized_mode = str(answer_mode).strip().casefold()
            if normalized_mode not in {"normal", "extractive_fast"}:
                raise ValueError("answer_mode must be 'normal' or 'extractive_fast'")
            state["answer_mode"] = normalized_mode
        if retries is not None:
            state["retries"] = int(retries)
        return self.app.stream(state, stream_mode="updates")

    def clear(self):
        """Release in-memory/GPU objects; persistent model and database files remain."""
        if self.workflow_manager:
            self.workflow_manager.close()
        self.vector_store_retriever = None
        self.workflow_manager = None
        self.app = None
        self.gliner_model = None
        self.embedding_model = None
        self.agent_bundle = None
        self.agent_helper = None
        self.ingestion_model_error = None
        self.startup_error = None
        self.neo4j_schema_ready = False
        self.neo4j_error = None
        self.neo4j_recovery_report = None
        # This deliberately does NOT delete HF_HOME. The model weights remain
        # cached on Drive and are reused when the next chat reconnects.
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.debug("GPU cache cleanup was unavailable", exc_info=True)

    @log_latency
    def health_status(self) -> dict:
        """Report readiness from in-memory state without scanning the full Chroma collection."""
        vector_error = None
        vector_count = (
            int(getattr(self.vector_store_retriever, "active_document_count", 0))
            if self.vector_store_retriever else 0
        )

        workflow_ready = self.app is not None and self.workflow_manager is not None
        graph = self.workflow_manager.graph_retriever if self.workflow_manager else None
        graph_ready = graph is not None
        graph_error = None
        if not graph_ready:
            graph_error = (
                getattr(self.workflow_manager, "graph_error", "")
                if self.workflow_manager else "workflow unavailable"
            ) or self.neo4j_error or "Neo4j graph retrieval is unavailable"
        elif self.neo4j_error:
            # Connectivity may be available while schema initialization or
            # pending-job recovery failed. Surface that distinction explicitly.
            graph_error = self.neo4j_error

        evaluation = "unavailable"
        if self.workflow_manager and self.workflow_manager.ragas_evaluator:
            evaluation = (
                "ready"
                if self.workflow_manager.ragas_evaluator.available
                else "unavailable"
            )

        gpu_available = False
        try:
            import torch
            gpu_available = bool(torch.cuda.is_available())
            gpu_runtime = torch.cuda.get_device_name(0) if gpu_available else "unavailable"
        except Exception as exc:
            gpu_runtime = f"unavailable: {exc}"

        return {
            "gpu_available": gpu_available,
            "gpu_runtime": gpu_runtime,
            "active_vector_chunks": vector_count,
            "vector_store": (
                "ready" if self.vector_store_retriever and vector_error is None
                else "unavailable"
            ),
            "vector_error": vector_error,
            "vector_index": (
                self.vector_store_retriever.vector_index_description()
                if self.vector_store_retriever else "unavailable"
            ),
            "embedding_service": (
                "ready"
                if getattr(self.embedding_model, "model_name", None) == "BAAI/bge-m3"
                else "unavailable"
            ),
            "ingestion_model": "ready" if self.gliner_model is not None else "unavailable",
            "ingestion_model_error": self.ingestion_model_error,
            "model_cache_directory": HF_CACHE_DIRECTORY,
            "model_cache_persistent": HF_CACHE_PERSISTENT,
            "reranker": (
                self.vector_store_retriever.reranker.status
                if self.vector_store_retriever else "unavailable"
            ),
            "neo4j": "ready" if graph_ready else "unavailable",
            "neo4j_schema": "ready" if self.neo4j_schema_ready else "unavailable",
            "neo4j_error": graph_error or self.neo4j_error,
            "graph_vector_index": (
                graph.vector_index_status if graph else "unavailable"
            ),
            "workflow": "ready" if workflow_ready else "unavailable",
            "evaluation": evaluation,
        }

    def load_existing_databases(self):
        try:
            self._initialize_pipeline()
            return bool(self.app and self.vector_store_retriever)
        except Exception as exc:
            logger.exception("Failed to initialize the GPU/vector pipeline")
            self.startup_error = str(exc)
            return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Colab GPU industrial GraphRAG pipeline.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-runtime", action="store_true", help="Read-only check for CUDA, required secrets, and Aura connectivity.")
    mode.add_argument("--ingest-dir", type=Path, help="Recursively ingest supported documents from this runtime folder.")
    args = parser.parse_args()
    _load_runtime_environment()
    if args.check_runtime:
        try:
            print(json.dumps(check_runtime_environment(), indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"ready": False, "error": str(exc)}, indent=2))
            return 1
    app = App()
    try:
        report = app.ingest_directory(args.ingest_dir)
        print(json.dumps({"ingestion": report, "health": app.health_status()}, indent=2, default=str))
        return 1 if report.get("documents_failed", 0) or report.get("sync_errors") else 0
    finally:
        app.clear()


if __name__ == "__main__":
    raise SystemExit(main())
