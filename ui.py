import os
import shutil
import tempfile
import json
import logging
import threading
from urllib.parse import urlparse

import streamlit as st
from telemetry import record_timing, telemetry_file_path

logger = logging.getLogger(__name__)


def _display_source_name(metadata: dict) -> str:
    """Prefer a real filename and omit opaque document/chunk IDs."""
    for key in ("filename", "source_file", "source_uri", "source"):
        value = metadata.get(key)
        if not value:
            continue
        name = os.path.basename(urlparse(str(value)).path or str(value))
        if name and not any(token in name.lower() for token in ("doc_", "doc-", "document_", "document-", "chunk_", "chunk-")):
            return name
    return "Source document"

st.set_page_config(
    page_title="PlantOps | Industrial RAG",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Confirm telemetry is alive as soon as the app is opened. Streamlit reruns the
# script on interaction, so write one marker per browser session only.
if not st.session_state.get("_telemetry_session_started", False):
    st.session_state["_telemetry_session_started"] = True
    # Do not block Streamlit's first page render on a synchronous append to
    # Google Drive's FUSE mount. This marker is diagnostic only; all pipeline
    # telemetry remains recorded by the normal telemetry calls.
    threading.Thread(
        target=record_timing,
        args=("ui_session_started", 0.0),
        kwargs={
            "status": "ok",
            "persistent": str(telemetry_file_path()).startswith("/content/drive/"),
        },
        name="ui-session-telemetry",
        daemon=True,
    ).start()

st.markdown(
    """
    <style>
    .stApp { background-color: #090B10; }
    h1, h2, h3 { color: #F8FAFC; font-weight: 600; }
    .telemetry-card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255,255,255,0.08);
        padding: 20px;
        border-radius: 12px;
        color: #CBD5E1;
    }
    .telemetry-value {
        font-size: 32px;
        font-weight: 700;
        color: #4ADE80;
        margin-top: 8px;
    }
    .telemetry-value.warning { color: #FACC15; }
    .telemetry-value.danger { color: #F87171; }
    .telemetry-label {
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94A3B8;
        font-weight: 600;
    }
    .terminal-status {
        font-family: monospace;
        color: #38BDF8;
        background: #0F172A;
        padding: 12px;
        border-radius: 6px;
        border-left: 3px solid #38BDF8;
    }
    .constraint-box {
        background: rgba(51, 65, 85, 0.5);
        padding: 12px;
        border-radius: 6px;
        border-left: 3px solid #60A5FA;
        margin-bottom: 15px;
        color: #E2E8F0;
    }
    .error-box { color: #FCA5A5; padding: 5px 0; }
    .anti-cheat-box {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #EF4444;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 10px 0;
        color: #FCA5A5;
    }
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.4) !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Defaults only: do not import rag_app or load models during page startup.
if "app" not in st.session_state:
    st.session_state.app = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "ingestion_in_progress" not in st.session_state:
    st.session_state.ingestion_in_progress = False
if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = {}


@st.cache_resource(show_spinner=False)
def _shared_backend_holder():
    """Reuse one GPU/database backend across tabs and reconnected sessions."""
    return {"app": None, "lock": threading.RLock()}


_backend_holder = _shared_backend_holder()
if st.session_state.app is None and _backend_holder["app"] is not None:
    st.session_state.app = _backend_holder["app"]


def metric_class(value):
    if value is None or value >= 0.8:
        return ""
    if value >= 0.5:
        return "warning"
    return "danger"


def render_metric(label, value):
    shown = "N/A" if value is None else f"{value * 100:.1f}%"
    st.markdown(
        f"""
        <div class="telemetry-card">
            <div class="telemetry-label">{label}</div>
            <div class="telemetry-value {metric_class(value)}">{shown}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ordinal_metric(label, value):
    """Display the RAGAS rubric score on its native 1–5 ordinal scale."""
    if value is None:
        shown, score_class = "N/A", ""
    else:
        shown = f"{int(value)} / 5"
        score_class = "" if value >= 4 else "warning" if value >= 3 else "danger"
    st.markdown(
        f"""
        <div class="telemetry-card">
            <div class="telemetry-label">{label}</div>
            <div class="telemetry-value {score_class}">{shown}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Render the page before any model initialization.
st.title("⚙️ PlantOps")
st.caption("Industrial records, connected and searchable.")

app = st.session_state.app

with st.sidebar:
    st.title("PlantOps")
    st.caption("Industrial knowledge search")
    st.divider()
    st.subheader("🔌 Connection")

    if app is None:
        st.info(
            "The first connection loads BGE-M3, the BGE reranker, and GLiNER "
            "(including its DeBERTa backbone) for both retrieval and ingestion. "
            "When Google Drive is mounted, downloaded weights are cached there "
            "and reused after disconnects and new chats."
        )
        if st.button(
            "⚡ Load Models + Existing Database",
            type="primary",
            use_container_width=True,
        ):
            initialization_status = None
            try:
                with st.status(
                    "Initializing the GPU models and database pipeline...",
                    expanded=True,
                ) as initialization_status:
                    # Lazy, process-wide initialization: a second browser tab or
                    # a reconnected Streamlit session reuses the already-loaded
                    # GPU models, Chroma client and BM25 index.
                    with _backend_holder["lock"]:
                        if _backend_holder["app"] is None:
                            from rag_app import App

                            def _show_initialization_stage(message):
                                st.write(message)

                            _backend_holder["app"] = App(
                                progress_callback=_show_initialization_stage
                            )
                        st.session_state.app = _backend_holder["app"]
                    # App construction initializes retrieval models AND the
                    # GLiNER ingestion extractor before returning to the UI.
                    health = st.session_state.app.health_status()
                    st.session_state.ingested = (
                        health.get("active_vector_chunks", 0) > 0
                    )
                    if (
                        health.get("neo4j") == "ready"
                        and health.get("neo4j_schema") == "ready"
                        and health.get("ingestion_model") == "ready"
                    ):
                        initialization_label = "Retrieval and ingestion models, Chroma, and Neo4j are ready."
                    elif health.get("ingestion_model") != "ready":
                        initialization_label = "Retrieval is initialized; GLiNER ingestion model needs attention."
                    else:
                        initialization_label = (
                            "GPU retrieval and ingestion models are ready; Neo4j is unavailable."
                        )
                    initialization_status.update(
                        label=initialization_label, state="complete"
                    )
                if health.get("ingestion_model") == "ready":
                    st.success("BGE-M3, BGE reranker, and GLiNER are loaded for retrieval and ingestion.")
                else:
                    st.error("GLiNER did not load. Document ingestion is not ready.")
                    if health.get("ingestion_model_error"):
                        st.caption(f"GLiNER diagnostic: {health['ingestion_model_error']}")

                if health.get("model_cache_persistent"):
                    st.caption(f"Persistent Hugging Face model cache: {health.get('model_cache_directory')}")
                else:
                    st.warning(
                        "Google Drive was not detected. Model downloads are currently cached "
                        "on the temporary Colab runtime and may need downloading again after a runtime reset."
                    )

                if health.get("neo4j") == "ready" and health.get("neo4j_schema") == "ready":
                    st.success("Chroma and Neo4j are ready.")
                elif health.get("neo4j") == "ready":
                    st.warning(
                        "Neo4j is connected, but schema/recovery initialization is incomplete. "
                        "Existing vector-backed questions can still run; ingestion is disabled."
                    )
                else:
                    st.warning(
                        "Neo4j is unavailable. Existing vector-backed questions can still run; "
                        "new ingestion and graph retrieval require Neo4j connectivity."
                    )
                if health.get("neo4j_error"):
                    st.caption(f"Neo4j diagnostic: {health['neo4j_error']}")
                st.rerun()
            except Exception as exc:
                with _backend_holder["lock"]:
                    cached_app = _backend_holder.get("app")
                    if cached_app is not None:
                        try:
                            cached_app.clear()
                        except Exception:
                            logger.exception("Could not clean up partially initialized backend")
                    _backend_holder["app"] = None
                st.session_state.app = None
                logger.exception("Backend initialization failed")
                if initialization_status is not None:
                    initialization_status.update(
                        label="Backend initialization failed.", state="error"
                    )
                st.error(f"Backend initialization failed: {exc}")
                with st.expander("Startup traceback (for diagnosis)"):
                    st.exception(exc)
    st.divider()
    st.subheader("📥 Ingest New Data")
    st.markdown(
        '<div class="constraint-box"><b>Dataset:</b> mount Google Drive and '
        "enter its runtime folder path below.<br><b>Supported:</b> PDF, TXT, "
        "JSON, MD, DOCX, CSV, URL</div>",
        unsafe_allow_html=True,
    )

    backend_ready = st.session_state.app is not None
    backend_health = {}
    if backend_ready:
        try:
            backend_health = st.session_state.app.health_status()
        except Exception as exc:
            st.warning(f"Could not verify backend health: {exc}")
    neo4j_ingestion_ready = (
        backend_health.get("neo4j") == "ready"
        and backend_health.get("neo4j_schema") == "ready"
    )
    ingestion_disabled = (
        not backend_ready
        or not neo4j_ingestion_ready
        or st.session_state.ingestion_in_progress
    )
    if backend_ready and not neo4j_ingestion_ready:
        if backend_health.get("neo4j") == "ready":
            st.warning(
                "Neo4j is reachable, but its schema or pending-ingestion recovery "
                "check did not complete. Ingestion is disabled until that check succeeds."
            )
        else:
            st.warning(
                "Ingestion is disabled until Neo4j is connected and its schema/recovery "
                "check succeeds. Vector-only search remains available for existing chunks."
            )

    source_mode = st.radio(
        "Choose one ingestion source",
        ("Upload files", "Dataset folder", "Web URL"),
        horizontal=True,
        disabled=ingestion_disabled,
    )
    folder_path = ""
    uploaded_files = []
    web_url = ""
    if source_mode == "Dataset folder":
        folder_path = st.text_input(
            "Dataset folder path",
            value=os.getenv("DATASET_DIR", ""),
            placeholder="/content/drive/MyDrive/industrial_intelligence_platform",
            disabled=ingestion_disabled,
        )
    elif source_mode == "Upload files":
        uploaded_files = st.file_uploader(
            "Choose documents",
            type=["pdf", "txt", "json", "md", "docx", "csv"],
            accept_multiple_files=True,
            disabled=ingestion_disabled,
        ) or []
    else:
        web_url = st.text_input(
            "Web URL",
            placeholder="https://en.wikipedia.org/wiki/...",
            disabled=ingestion_disabled,
        )

    if st.button(
        "🚀 Run Hybrid Ingestion",
        type="primary",
        use_container_width=True,
        disabled=ingestion_disabled,
    ):
        st.session_state.ingestion_in_progress = True
        # Keep the upload source path deterministic across reruns. The document
        # ID is derived from this path, so a later upload with the same filename
        # becomes a new revision instead of a second active document. The folder
        # is still removed after ingestion; recreating it preserves the same path.
        temp_dir = os.path.join(tempfile.gettempdir(), "correctiverag_uploads")
        os.makedirs(temp_dir, exist_ok=True)
        file_paths = []
        urls = []
        errors = []
        seen_upload_names = set()
        blocked_graph_files = False
        blocked_names = {
            "nodes.csv",
            "edges.csv",
            "plant_topology.graphml",
        }
        extensions = (".pdf", ".txt", ".md", ".json", ".docx", ".csv")

        try:
            if web_url.strip():
                parsed = urlparse(web_url.strip())
                if parsed.scheme in {"http", "https"} and parsed.netloc:
                    urls.append(web_url.strip())
                else:
                    errors.append(
                        "URL must be a complete address starting with "
                        "http:// or https://."
                    )

            for uploaded in uploaded_files or []:
                if uploaded.name.lower() in blocked_names:
                    blocked_graph_files = True
                    st.markdown(
                        f'<div class="anti-cheat-box">Blocked '
                        f"<b>{uploaded.name}</b>: provide source documents "
                        f"so relationships can be inferred from their contents."
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    continue

                safe_name = uploaded.name.replace("\\", "/").rsplit("/", 1)[-1]
                if not safe_name or safe_name in {".", ".."}:
                    errors.append("An uploaded file has an invalid filename.")
                    continue
                normalized_name = safe_name.casefold()
                if normalized_name in seen_upload_names:
                    errors.append(
                        f"Two uploaded files share the filename {safe_name}; "
                        "upload them separately so replacement is unambiguous."
                    )
                    continue
                seen_upload_names.add(normalized_name)
                destination = os.path.join(temp_dir, safe_name)
                with open(destination, "wb") as output:
                    output.write(uploaded.getbuffer())
                file_paths.append(destination)

            if folder_path.strip():
                if not os.path.isdir(folder_path):
                    errors.append(f"Dataset folder does not exist: {folder_path}")
                else:
                    for root, dirs, files in os.walk(folder_path):
                        dirs[:] = [
                            name
                            for name in dirs
                            if name
                            not in {
                                ".git",
                                ".cache",
                                "__pycache__",
                                "venv",
                                ".venv",
                                "chroma_db",
                            }
                        ]
                        for filename in files:
                            lower_name = filename.lower()
                            if lower_name in blocked_names:
                                blocked_graph_files = True
                                continue
                            if lower_name.endswith(extensions):
                                file_paths.append(os.path.join(root, filename))

            if blocked_graph_files:
                st.info(
                    "Predefined graph structure files were skipped. "
                    "Relationships are inferred from source documents."
                )

            if errors:
                for error in errors:
                    st.markdown(
                        f'<div class="error-box">{error}</div>',
                        unsafe_allow_html=True,
                    )
            elif file_paths or urls:
                with st.spinner(
                    "Loading sources, replacing matching filenames, and synchronizing stores..."
                ):
                    report = st.session_state.app.ingest(
                        pdf_file_paths=file_paths,
                        urls=urls,
                        # Filename replacement is explicit only for uploads.
                        # Folder ingestion preserves same-named files in
                        # different directories as separate documents.
                        replace_by_filename=(source_mode == "Upload files"),
                    )
                    health = st.session_state.app.health_status()
                    st.session_state.ingested = (
                        health.get("active_vector_chunks", 0) > 0
                    )

                st.success(
                    f"Ingestion finished: "
                    f"{report.get('documents_processed', 0)} documents processed, "
                    f"{report.get('documents_replaced', 0)} existing same-name records reconciled, "
                    f"{report.get('chunk_versions_removed_for_replacement', 0)} old chunk versions removed, "
                    f"{report.get('documents_unchanged', 0)} unchanged, "
                    f"{report.get('documents_failed', 0)} failed; "
                    f"{report.get('chunks_processed', 0)} chunks synchronized."
                )
                if report.get("load_errors") or report.get("sync_errors"):
                    st.warning(
                        f"Some sources failed: "
                        f"{len(report.get('load_errors', []))} load errors; "
                        f"{len(report.get('sync_errors', []))} synchronization "
                        f"errors. See Colab output for details."
                    )
                    for sync_error in report.get("sync_errors", []):
                        st.error(
                            f"Document synchronization failed for "
                            f"{sync_error.get('document_id', 'unknown document')}: "
                            f"{sync_error.get('error', 'unknown error')}"
                        )
                if report.get("replacement_receipts"):
                    with st.expander("Verified replacement details"):
                        for receipt in report["replacement_receipts"]:
                            st.write(
                                f"{receipt['filename']}: updated existing document "
                                f"{receipt['document_id']}; removed "
                                f"{receipt['old_chunk_versions_removed']} obsolete chunk version(s), "
                                f"and {receipt['duplicate_documents_removed']} duplicate document record(s)."
                            )
            else:
                st.warning("No valid files or URLs were provided.")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
            st.session_state.ingestion_in_progress = False

    st.divider()
    st.subheader("⚙️ System Status")
    st.caption(f"Telemetry JSONL: `{telemetry_file_path()}`")

    if st.session_state.app is None:
        st.markdown("**NOT CONNECTED**")
        st.caption("Click “Load Existing Database” to initialize the GPU and database pipeline.")
    else:
        try:
            health = st.session_state.app.health_status()
            st.session_state.ingested = health.get("active_vector_chunks", 0) > 0
            workflow_ready = health.get("workflow") == "ready"
            all_ready = (
                workflow_ready
                and health.get("vector_store") == "ready"
                and health.get("embedding_service") == "ready"
                and health.get("reranker") == "ready"
                and health.get("neo4j") == "ready"
                and health.get("neo4j_schema") == "ready"
                and str(health.get("graph_vector_index", "")).startswith("ONLINE")
            )
            status = (
                "READY"
                if all_ready and st.session_state.ingested
                else "PARTIAL" if workflow_ready else "OFFLINE"
            )
            st.markdown(
                f"**{status}** · "
                f"{health.get('active_vector_chunks', 0)} active chunks"
            )
            st.caption(
                f"Embedding {health.get('embedding_service', 'unknown')} · "
                f"Reranker {health.get('reranker', 'unknown')} · "
                f"Neo4j {health.get('neo4j', 'unknown')} · "
                f"Neo4j schema {health.get('neo4j_schema', 'unknown')} · "
                f"RAGAS {health.get('evaluation', 'unknown')}"
            )
            st.caption(
                f"Vector index: {health.get('vector_index', 'unknown')} · "
                f"Graph entity index: {health.get('graph_vector_index', 'unknown')}"
            )
            if health.get("neo4j_error"):
                with st.expander("Neo4j connection diagnostic", expanded=False):
                    st.code(str(health["neo4j_error"]), language="text")
        except Exception as exc:
            st.error(f"Could not read system status: {exc}")

        if st.button("Disconnect and Clear Chat", use_container_width=True):
            with _backend_holder["lock"]:
                shared_app = _backend_holder.get("app")
                try:
                    if shared_app is not None:
                        shared_app.clear()
                    elif st.session_state.app is not None:
                        st.session_state.app.clear()
                except Exception:
                    logger.exception("Error while clearing the shared backend")
                _backend_holder["app"] = None
            st.session_state.app = None
            st.session_state.ingested = False
            st.session_state.messages = []
            st.rerun()

        st.caption(
            "Disconnecting releases in-memory/GPU model objects and clears chat history. "
            "Downloaded Hugging Face weights in the persistent Drive cache are NOT deleted; "
            "the next connection reuses those files. Chroma and Neo4j records remain stored."
        )


def _assistant_message_with_sources(answer: str, documents) -> str:
    text = str(answer or "").strip()
    names = []
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        name = _display_source_name(metadata)
        if name != "Source document" and name not in names:
            names.append(name)
    if names:
        citation_text = ", ".join(names[:4])
        if len(names) > 4:
            citation_text += f", and {len(names) - 4} more"
        text += f"\n\n---\n**Sources:** {citation_text}"
    return text


def _render_ragas_result(result: dict):
    st.markdown("### 📊 RAGAS Evaluation")
    status = result.get("evaluation_status", result.get("status", "unavailable"))
    st.caption(
        f"Status: {status}. Faithfulness and Context Relevance are percentages; "
        "Answer Coverage is a RAGAS rubric score from 1 to 5. N/A means the judge did not return a valid score."
    )
    history = result.get("evaluation_history", [])
    if result.get("retry_reason"):
        st.info(f"Corrective pass: {result['retry_reason']}")
    if result.get("correction_action"):
        st.caption(f"Supervisor action: {result['correction_action']}")
    if len(history) > 1:
        rows = []
        for item in history:
            rows.append({
                "Answer attempt": item.get("attempt"),
                "Status": item.get("status"),
                "Context relevance": "N/A" if item.get("context_relevance") is None else f"{float(item['context_relevance']) * 100:.1f}%",
                "Faithfulness": "N/A" if item.get("faithfulness") is None else f"{float(item['faithfulness']) * 100:.1f}%",
                "Answer coverage": "N/A" if item.get("answer_coverage") is None else f"{int(item['answer_coverage'])} / 5",
            })
        st.markdown("**RAGAS score comparison**")
        st.dataframe(rows, hide_index=True, use_container_width=True)
    if result.get("evaluation_reason"):
        st.warning(result["evaluation_reason"])
    errors = result.get("metric_errors", []) or []
    details = result.get("metric_error_details", {}) or {}
    diagnostics = result.get("metric_diagnostics", {}) or {}
    if errors:
        st.caption("Metrics without a score: " + ", ".join(errors))
        with st.expander("Why a RAGAS metric did not score", expanded=False):
            for name in errors:
                st.markdown(f"**{name}**")
                diag = diagnostics.get(name, {}) or {}
                if diag:
                    recovered = diag.get("recovered_http_statuses", []) or []
                    st.caption(
                        f"Judge calls: {diag.get('judge_calls', 0)} · "
                        f"Failed calls: {diag.get('failed_calls', 0)} · "
                        f"Retries: {diag.get('transient_retries', 0)} · "
                        f"Duration: {float(diag.get('duration_seconds', 0.0)):.2f}s"
                    )
                    if recovered:
                        st.caption("Recovered transient HTTP statuses: " + ", ".join(map(str, recovered)))
                if details.get(name):
                    st.code(details[name], language="text")
                elif diag.get("error"):
                    st.code(diag["error"], language="text")
                elif not diag:
                    st.caption("No per-judge diagnostics were returned by the backend. Check the ragas_metric telemetry entries.")
    for name, warning in (result.get("metric_warnings", {}) or {}).items():
        st.warning(f"{name}: {warning}")
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric("🎯 Context Relevance", result.get("context_relevance"))
    with c2:
        render_metric("Faithfulness", result.get("faithfulness"))
    with c3:
        render_ordinal_metric("Answer Coverage (1–5)", result.get("answer_coverage"))
    if result.get("duration_seconds") is not None:
        st.caption(f"Background evaluation duration: {result['duration_seconds']:.1f}s (did not block answer delivery).")


@st.fragment(run_every=2)
def _poll_ragas_job(app_instance, job_id: str, message_index: int):
    """Poll a background evaluator and update the assistant message when it finishes."""
    manager = getattr(app_instance, "workflow_manager", None)
    job = manager.get_evaluation_job(job_id) if manager is not None else None
    cached = st.session_state.evaluation_results.get(job_id)
    if cached is not None:
        _render_ragas_result(cached)
        return
    if not job:
        st.caption("RAGAS job is no longer available in this app session.")
        return
    if job.get("status") == "running":
        st.info(f"RAGAS running in the background: {job.get('stage', 'evaluating')}. Your answer is already available.")
        return

    st.session_state.evaluation_results[job_id] = job
    if job.get("generation") and 0 <= message_index < len(st.session_state.messages):
        message = st.session_state.messages[message_index]
        message["content"] = _assistant_message_with_sources(
            job["generation"], job.get("selected_evidence", [])
        )
    # Re-render the chat using the final corrected answer and completed scores.
    st.rerun()


# Show prior conversation and any completed background evaluation.
for message_index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        job_id = message.get("evaluation_job_id")
        if message["role"] == "assistant" and job_id and st.session_state.app is not None:
            cached = st.session_state.evaluation_results.get(job_id)
            if cached:
                _render_ragas_result(cached)
            else:
                _poll_ragas_job(st.session_state.app, job_id, message_index)

chat_disabled = st.session_state.app is None or not st.session_state.ingested
prompt = st.chat_input(
    "E.g., Explain the sequence of events that led to the failure of PMP-108...",
    disabled=chat_disabled,
)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        answer_placeholder = st.empty()
        status_placeholder.markdown(
            "<div class='terminal-status'>[SYSTEM] Retrieving vector and graph evidence...</div>",
            unsafe_allow_html=True,
        )
        final_state: dict = {}
        generation = ""
        try:
            for step in st.session_state.app.invoke(prompt):
                for node_name, state in step.items():
                    final_state.update(state)
                    status_placeholder.markdown(
                        f"<div class='terminal-status'>[WORKFLOW] {node_name.upper()}</div>",
                        unsafe_allow_html=True,
                    )
                    if state.get("generation"):
                        generation = state["generation"]
                        answer_placeholder.markdown(generation)
                    if node_name == "schedule_evaluation":
                        status_placeholder.success(
                            "Answer ready. RAGAS is running separately and will not delay this response."
                        )

            status_placeholder.empty()
            generation = str(final_state.get("generation", generation) or "")
            generation_status = final_state.get("generation_status", "unknown")
            selected_docs = final_state.get("selected_evidence", [])
            evaluation_job_id = final_state.get("evaluation_job_id") or ""

            with st.expander("🔍 View Retrieved Evidence & Diagnostics", expanded=False):
                st.markdown(f"**System confidence:** {final_state.get('system_confidence', 'unknown')}")
                st.caption(
                    f"Vector retrieval: {final_state.get('vector_status', 'unknown')} · "
                    f"Graph retrieval: {final_state.get('graph_status', 'unknown')}"
                )
                if final_state.get("generation_finish_reason"):
                    st.caption(
                        f"Answer model finish reason: {final_state.get('generation_finish_reason')} · "
                        f"Token usage: {final_state.get('generation_token_usage') or 'unavailable'}"
                    )
                for title, key in (("📄 Vector Evidence", "vector_findings"), ("🕸️ Graph Evidence", "graph_findings")):
                    findings = final_state.get(key, [])
                    if findings:
                        st.markdown(f"#### {title}")
                        for index, finding in enumerate(findings, start=1):
                            st.markdown(
                                f"**{index}. {finding.get('source')}** · Method: `{finding.get('method')}` · "
                                f"Score: `{finding.get('score', 'N/A')}`"
                            )
                            st.code(finding.get("content", ""), language="text")
                st.markdown("#### ✅ Evidence selected for the answer")
                if selected_docs:
                    st.caption(f"The supervisor received {len(selected_docs)} source passages.")
                    for document in selected_docs:
                        st.markdown(f"**{_display_source_name(getattr(document, 'metadata', {}) or {})}**")
                else:
                    st.info("No source chunks were selected for answer generation.")
                if final_state.get("vector_errors") or final_state.get("graph_errors"):
                    st.markdown("#### ⚠️ Retrieval errors")
                    if final_state.get("vector_errors"):
                        st.caption("Vector / Chroma / BM25 / reranker")
                        st.code(json.dumps(final_state["vector_errors"], ensure_ascii=False, indent=2, default=str), language="json")
                    if final_state.get("graph_errors"):
                        st.caption("Neo4j graph branch")
                        st.code(json.dumps(final_state["graph_errors"], ensure_ascii=False, indent=2, default=str), language="json")
                with st.expander("Chroma / vector branch raw results", expanded=False):
                    st.code(json.dumps(final_state.get("vector_debug", []), ensure_ascii=False, indent=2, default=str), language="json")
                with st.expander("Neo4j graph branch raw results", expanded=False):
                    st.code(json.dumps(final_state.get("graph_debug", []), ensure_ascii=False, indent=2, default=str), language="json")

            if generation_status == "no_evidence" and generation:
                answer_placeholder.warning(generation)
            elif generation_status == "error":
                answer_placeholder.error(
                    "Answer generation failed. " + str(final_state.get("generation_error", ""))
                )
            elif generation:
                answer_placeholder.success(_assistant_message_with_sources(generation, selected_docs))
            else:
                answer_placeholder.warning("No valid answer was generated.")

            message_content = _assistant_message_with_sources(generation, selected_docs) if generation else (
                str(final_state.get("generation_error", "No answer was generated."))
            )
            message_record = {"role": "assistant", "content": message_content}
            if evaluation_job_id:
                message_record["evaluation_job_id"] = evaluation_job_id
            st.session_state.messages.append(message_record)
            message_index = len(st.session_state.messages) - 1

            if evaluation_job_id:
                _poll_ragas_job(st.session_state.app, evaluation_job_id, message_index)
            elif final_state.get("evaluation_status") in {"error", "unavailable"}:
                st.warning(final_state.get("evaluation_reason", "RAGAS is unavailable."))
        except Exception as exc:
            logger.exception("Interactive query failed")
            st.error(f"Pipeline failed: {exc}")
