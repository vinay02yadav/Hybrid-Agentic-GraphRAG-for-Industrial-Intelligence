"""LangGraph orchestration for independent vector and graph retrieval branches."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

from typing_extensions import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from telemetry import log_latency, record_timing
from vectorstore_retriever import candidate_identity
import graph_retriever

logger = logging.getLogger(__name__)


def _display_source_label(metadata: dict[str, Any]) -> str:
    """Return a user-facing file label, never an internal graph/chunk identifier."""
    for key in ("filename", "source_file", "source_uri", "source"):
        value = metadata.get(key)
        if not value:
            continue
        label = os.path.basename(urlparse(str(value)).path or str(value))
        if label and not re.search(r"(?:doc(?:ument)?[_-]|chunk[_-])", label, flags=re.IGNORECASE):
            return label
    return "source document"


class GraphState(TypedDict, total=False):
    question: str
    generation: str
    query_analysis: dict
    documents: list[Document]
    vector_docs: list[Document]
    vector_candidate_docs: list[Document]
    graph_docs: list[Document]
    selected_evidence: list[Document]
    evidence_selection_status: str
    selected_chunk_count: int
    vector_findings: list[dict[str, Any]]
    graph_findings: list[dict[str, Any]]
    vector_status: str
    graph_status: str
    vector_errors: list[dict[str, str]]
    graph_errors: list[dict[str, str]]
    vector_debug: list[dict[str, Any]]
    graph_debug: list[dict[str, Any]]
    count: int
    retries: int
    query_started_at: float
    retry_reason: str
    system_confidence: str
    evaluation_status: str
    evaluation_history: list[dict[str, Any]]
    context_relevance_score: float | None
    faithfulness_score: float | None
    answer_coverage_score: float | None
    evaluation_reason: str
    evaluation_metric_errors: list[str]
    evaluation_metric_error_details: dict[str, str]
    evaluation_metric_warnings: dict[str, str]
    generation_status: str
    generation_error: str
    generation_finish_reason: str
    generation_token_usage: dict[str, Any]
    previous_generation: str
    corrective_retrieval_status: str
    correction_action: str
    generation_history: list[dict[str, Any]]
    evaluation_job_id: str


class WorkflowManager:
    def __init__(
        self,
        retriever,
        agents: dict[str, Any],
        max_retries: int = 1,
        embedding_engine=None,
        vector_adapter=None,
        evaluation_enabled: bool = True,
        faithfulness_retry_threshold: float = 0.75,
        generation_config: dict[str, Any] | None = None,
        retrieval_config: dict[str, Any] | None = None,
        answer_coverage_retry_threshold: float = 4.5,
        context_relevance_retry_threshold: float = 0.60,
        evaluation_max_output_tokens: int = 2048,
        evaluation_model: str | None = None,
        evaluation_base_url: str | None = None,
        evaluation_request_timeout_seconds: float | None = None,
        evaluation_metric_timeout_seconds: float | None = None,
        evaluation_total_timeout_seconds: float | None = None,
    ):
        self.retriever = retriever
        self.llm = agents.get("llm")
        self.supervisor_prompt = agents.get("supervisor_prompt")
        self.max_retries = max(0, int(max_retries))
        self.generation_config = generation_config or {}
        self.retrieval_config = retrieval_config or {}
        self.max_context_chunks = max(1, min(int(self.generation_config.get("max_context_chunks", 7)), 8))
        self.prompt_max_chars = max(200, int(self.generation_config.get("prompt_max_chars_per_chunk", 1400)))
        self.debug_documents_per_stage = max(1, int(self.generation_config.get("debug_documents_per_stage", 8)))
        # The planner combines event+investigation into one plan, plus separate
        # procurement and follow-up plans. Three plans cover all requested facets.
        # Three grouped plans are the intended ceiling: event+investigation,
        # procurement, and follow-up. The planner never slices requested facets away.
        self.supplemental_candidate_k = max(
            int(self.retrieval_config.get("candidate_k", 24)) + 1,
            int(self.retrieval_config.get("supplemental_candidate_k", 48)),
        )
        self.supplemental_per_facet_limit = max(
            1, int(self.retrieval_config.get("supplemental_per_facet_limit", 12))
        )
        self.supplemental_graph_chunks = max(
            int(self.retrieval_config.get("graph_supporting_chunks", 4)) + 1,
            int(self.retrieval_config.get("supplemental_graph_chunks", 12)),
        )
        self.context_relevance_keep_fraction = float(
            self.retrieval_config.get("context_relevance_keep_fraction", 0.5)
        )
        self.faithfulness_keep_fraction = float(
            self.retrieval_config.get("faithfulness_keep_fraction", 0.75)
        )
        if not 0.0 < self.context_relevance_keep_fraction <= 1.0:
            raise ValueError("context_relevance_keep_fraction must be in (0, 1]")
        if not 0.0 < self.faithfulness_keep_fraction <= 1.0:
            raise ValueError("faithfulness_keep_fraction must be in (0, 1]")
        self.faithfulness_retry_threshold = float(faithfulness_retry_threshold)
        self.answer_coverage_retry_threshold = float(answer_coverage_retry_threshold)
        self.context_relevance_retry_threshold = float(context_relevance_retry_threshold)
        if any(not 0.0 <= threshold <= 1.0 for threshold in (
            self.faithfulness_retry_threshold,
            self.context_relevance_retry_threshold,
        )):
            raise ValueError("Faithfulness and context relevance thresholds must be between 0 and 1")
        if not 1.0 <= self.answer_coverage_retry_threshold <= 5.0:
            raise ValueError("RAGAS answer coverage threshold must be between 1 and 5")

        self.graph_retriever = None
        self.graph_error = ""
        try:
            # Vector retrieval already runs in its own parallel branch. Do not inject
            # the Chroma adapter here, which would repeat dense search.
            self.graph_retriever = graph_retriever.GraphRetriever(
                embedding_engine=embedding_engine,
                max_seed_entities=int(self.retrieval_config.get("graph_seed_entities", 2)),
                max_paths=int(self.retrieval_config.get("graph_paths", 5)),
                max_supporting_chunks=int(self.retrieval_config.get("graph_supporting_chunks", 3)),
                max_hops=int(self.retrieval_config.get("graph_max_hops", 2)),
                path_fetch_multiplier=int(self.retrieval_config.get("graph_path_fetch_multiplier", 2)),
                supporting_chunk_fetch_multiplier=int(
                    self.retrieval_config.get("graph_supporting_fetch_multiplier", 2)
                ),
                max_seed_terms=int(self.retrieval_config.get("graph_max_seed_terms", 10)),
                max_semantic_seed_attempts=int(
                    self.retrieval_config.get("graph_max_semantic_seed_attempts", 2)
                ),
            )
        except Exception as exc:
            self.graph_error = str(exc)
            logger.warning("Neo4j graph retrieval unavailable: %s", exc)

        self.ragas_evaluator = None
        self.evaluator_error = "evaluation disabled"
        if evaluation_enabled:
            try:
                from ragas_evaluator import RagasEvaluator
                self.ragas_evaluator = RagasEvaluator(
                    embeddings=embedding_engine,
                    max_output_tokens=evaluation_max_output_tokens,
                    model_name=evaluation_model,
                    base_url=evaluation_base_url,
                    request_timeout_seconds=evaluation_request_timeout_seconds,
                    metric_timeout_seconds=evaluation_metric_timeout_seconds,
                    total_timeout_seconds=evaluation_total_timeout_seconds,
                )
                self.evaluator_error = self.ragas_evaluator.unavailable_reason
            except Exception as exc:
                self.evaluator_error = str(exc)
                logger.warning("RAGAS evaluator unavailable: %s", exc)

        # RAGAS must never hold the interactive answer path open. A single worker
        # avoids concurrent Gemini bursts; the job result is polled by Streamlit.
        self._evaluation_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="plantops-ragas"
        )
        self._evaluation_jobs: dict[str, dict[str, Any]] = {}
        self._evaluation_jobs_lock = threading.RLock()
        self._close_graph_after_evaluations = False
        self._evaluation_workers_active = 0
        self._evaluation_workers_lock = threading.RLock()

    def init_rag(self, state: GraphState) -> dict[str, Any]:
        return {
            "question": state.get("question", ""),
            "retries": min(self.max_retries, max(0, int(state.get("retries", self.max_retries)))),
            "query_started_at": time.perf_counter(),
            "count": 0,
            "generation": "",
            "documents": [],
            "vector_docs": [],
            "vector_candidate_docs": [],
            "graph_docs": [],
            "selected_evidence": [],
            "vector_findings": [],
            "graph_findings": [],
            "vector_status": "pending",
            "graph_status": "pending",
            "vector_errors": [],
            "graph_errors": [],
            "vector_debug": [],
            "graph_debug": [],
            "system_confidence": "Evidence not retrieved",
            "evaluation_status": "pending",
            "evaluation_job_id": "",
            "evaluation_history": [],
            "context_relevance_score": None,
            "faithfulness_score": None,
            "answer_coverage_score": None,
            "retry_reason": "",
            "generation_status": "pending",
            "generation_error": "",
            "evaluation_reason": "",
            "evaluation_metric_errors": [],
            "evaluation_metric_error_details": {},
            "evaluation_metric_warnings": {},
            "corrective_retrieval_status": "not_needed",
            "correction_action": "",
            "generation_history": [],
        }

    @log_latency
    def analyze_query(self, state: GraphState) -> dict[str, Any]:
        """Build bounded plans without dropping a facet explicitly requested by the user."""
        question = str(state.get("question", "") or "").strip()
        lowered = question.casefold()
        industrial_pattern = r"\b([A-Za-z]{1,4}-\d{3,10}|ISO\s?\d{4,5}|Clause\s\d(?:\.\d)?|SAP-\d{4,10})\b"
        entities = list(dict.fromkeys(
            item.upper() for item in re.findall(industrial_pattern, question, re.IGNORECASE)
        ))
        date_match = re.search(
            r"\b(20\d{2}-\d{2}-\d{2}|March\s+\d{1,2}|April\s+\d{1,2})\b",
            question, re.IGNORECASE,
        )
        date_hint = date_match.group(0) if date_match else ""
        anchor = " ".join(part for part in (" ".join(entities), date_hint) if part).strip()

        def has_any(terms: tuple[str, ...]) -> bool:
            # Whole-word/phrase matching matters: "unconfirmed" must not match
            # the standalone trigger "confirm".
            for term in terms:
                pattern = r"(?<![a-z0-9])" + re.escape(term).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
                if re.search(pattern, lowered):
                    return True
            return False

        event_requested = has_any((
            "event", "incident", "vibration", "reading", "measurement", "recorded",
            "operator", "trace", "march", "occurred",
        ))
        investigation_requested = has_any((
            "investigation", "inspection", "finding", "findings", "cause", "root cause",
            "contributing", "what happened",
        ))
        procurement_requested = has_any((
            "part", "parts", "purchase", "procurement", "purchase order", "po",
            "supplier", "vendor", "delivery", "due", "due date", "requested",
            "compatibility",
        ))
        followup_requested = has_any((
            "follow-up", "follow up", "followup", "unconfirmed", "remaining", "remains",
            "remain", "pending", "verify", "verification", "unresolved", "closeout",
            "closure", "next seven days",
        ))

        requested_facets: list[str] = []
        if event_requested:
            requested_facets.append("event_response")
        if investigation_requested:
            requested_facets.append("inspection_investigation")
        if procurement_requested:
            requested_facets.append("maintenance_procurement")
        if followup_requested:
            requested_facets.append("followup_closeout")

        plans: list[dict[str, Any]] = []
        # Event and investigation share one vector pass, but retain both facet tags.
        if event_requested or investigation_requested:
            facets = []
            if event_requested:
                facets.append("event_response")
            if investigation_requested:
                facets.append("inspection_investigation")
            terms = (
                "event notice operator log SCADA vibration measured reading symptom response "
                "inspection investigation findings lubrication bearing return line cause "
                "what was established what remains unknown"
            )
            plans.append({
                "sub_query": " ".join(part for part in (anchor, terms) if part),
                "intent": "RootCause" if investigation_requested else "Operations",
                "entities": entities,
                "facet": facets[0] if len(facets) == 1 else "event_investigation",
                "facets": facets,
            })

        if procurement_requested:
            plans.append({
                "sub_query": " ".join(part for part in (
                    anchor,
                    "purchase order procurement requested part spare item supplier quoted "
                    "requested delivery due date compatibility stock confirmation",
                ) if part),
                "intent": "SupplyChain",
                "entities": entities,
                "facet": "maintenance_procurement",
                "facets": ["maintenance_procurement"],
            })

        if followup_requested:
            plans.append({
                "sub_query": " ".join(part for part in (
                    anchor,
                    "reliability follow-up outstanding actions pending confirmation "
                    "verify post-maintenance measurement telemetry review unresolved status",
                ) if part),
                "intent": "Maintenance",
                "entities": entities,
                "facet": "followup_closeout",
                "facets": ["followup_closeout"],
            })

        if not plans:
            if has_any(("delay", "vendor", "purchase", "supply", "procurement", "supplier", "po")):
                intent, facet = "SupplyChain", "maintenance_procurement"
            elif has_any(("failure", "cause", "incident", "why", "abnormal", "root", "break")):
                intent, facet = "RootCause", "inspection_investigation"
            elif has_any(("maintenance", "work order", "inspection", "recommendation", "fix", "repair", "calibration")):
                intent, facet = "Maintenance", "followup_closeout"
            else:
                intent, facet = "Operations", "event_response"
            plans = [{
                "sub_query": question,
                "intent": intent,
                "entities": entities,
                "facet": facet,
                "facets": [facet],
            }]
            requested_facets = [facet]

        # The plans are grouped into at most three distinct searches. Unlike the
        # previous slice/sort logic, required procurement/follow-up plans cannot
        # be removed by a loose substring trigger or a plan-count tie.
        plan_limit = max(3, min(int(getattr(self, "max_query_plans", 3)), 3))
        if len(plans) > plan_limit:
            # Current planner has three groups maximum. This guard is defensive:
            # merge optional facets into the first plan rather than dropping them.
            overflow = plans[plan_limit - 1:]
            plans = plans[:plan_limit - 1]
            for item in overflow:
                plans[-1]["facets"] = list(dict.fromkeys(
                    plans[-1].get("facets", []) + item.get("facets", [])
                ))
                plans[-1]["sub_query"] += " " + item["sub_query"]

        return {"query_analysis": {
            "decomposition": plans,
            "requested_facets": requested_facets,
            "entities": entities,
            "date_hint": date_hint,
        }}

    @log_latency
    def vector_expert(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        decomposition = state.get("query_analysis", {}).get("decomposition") or [
            {"sub_query": state.get("question", ""), "intent": "General", "entities": []}
        ]
        if self.retriever is None:
            return {"vector_findings": [], "vector_docs": [], "vector_candidate_docs": [],
                    "vector_status": "unavailable: retriever not initialized"}
        docs: dict[str, Document] = {}
        candidate_docs: dict[str, Document] = {}
        findings = []
        failures: list[dict[str, str]] = []
        debug: list[dict[str, Any]] = []
        searched_queries = set()
        context_chunk_budget = max(1, int(getattr(self, "max_context_chunks", 4)))
        explicit_entities = list(state.get("query_analysis", {}).get("entities", []))
        retrieval_config = getattr(self, "retrieval_config", {}) or {}
        per_plan_limit = max(
            context_chunk_budget,
            min(int(retrieval_config.get("per_plan_candidate_k", 8)), 12),
        )
        for plan in decomposition:
            sub_query = plan.get("sub_query") or state.get("question", "")
            if sub_query in searched_queries:
                continue
            searched_queries.add(sub_query)
            try:
                if hasattr(self.retriever, "retrieve"):
                    retrieval = self.retriever.retrieve(sub_query, plan)
                    results = retrieval.get("reranked_docs", [])
                    ranked_pool = retrieval.get("reranked_candidates", results)
                    for candidate in ranked_pool[:per_plan_limit]:
                        key = candidate_identity(candidate)
                        current = candidate_docs.get(key)
                        if current is None:
                            current = Document(
                                page_content=candidate.page_content,
                                metadata=dict(candidate.metadata or {}),
                            )
                            candidate_docs[key] = current
                        metadata = current.metadata
                        if explicit_entities:
                            searchable = " ".join((
                                current.page_content,
                                str(metadata.get("filename", "")),
                                str(metadata.get("source", "")),
                                str(metadata.get("document_id", "")),
                            ))
                            metadata["query_entity_match"] = any(
                                re.search(
                                    r"(?<![A-Za-z0-9])" + re.escape(str(entity)) + r"(?![A-Za-z0-9])",
                                    searchable,
                                    re.IGNORECASE,
                                )
                                for entity in explicit_entities
                            )
                        else:
                            metadata["query_entity_match"] = True
                        plan_facets = plan.get("facets") or [plan.get("facet", plan.get("intent", "primary"))]
                        facets = list(metadata.get("retrieval_facets", []))
                        for facet in plan_facets:
                            facet = str(facet)
                            if facet not in facets:
                                facets.append(facet)
                        metadata["retrieval_facets"] = facets
                        facet_scores = dict(metadata.get("facet_rerank_scores", {}))
                        if candidate.metadata.get("rerank_score") is not None:
                            for facet in plan_facets:
                                facet_scores[str(facet)] = float(candidate.metadata["rerank_score"])
                        metadata["facet_rerank_scores"] = facet_scores
                    stages = (
                        ("chroma_dense", retrieval.get("dense_docs", [])),
                        ("bm25_sparse", retrieval.get("sparse_docs", [])),
                        ("rrf_candidates", retrieval.get("base_docs", [])),
                        ("bge_reranked_candidate_pool", retrieval.get("reranked_candidates", results)),
                        ("bge_reranked", retrieval.get("reranked_docs", [])),
                    )
                    for stage, stage_docs in stages:
                        debug.append({
                            "query": sub_query,
                            "intent": str(plan.get("intent", "General")),
                            "stage": stage,
                            "reranker_status": retrieval.get("reranker_status"),
                            "errors": retrieval.get("errors", []),
                            "documents": self._serialize_documents(
                                stage_docs, getattr(self, "debug_documents_per_stage", 8)
                            ),
                        })
                    for retrieval_error in retrieval.get("errors", []):
                        failures.append({
                            "intent": str(plan.get("intent", "General")),
                            "query": sub_query,
                            "stage": str(retrieval_error.get("stage", "retrieval")),
                            "error": str(retrieval_error.get("error", retrieval_error)),
                        })
                else:
                    results = self.retriever.invoke(sub_query, plan)
                    debug.append({
                        "query": sub_query,
                        "intent": str(plan.get("intent", "General")),
                        "stage": "retriever_output",
                        "documents": self._serialize_documents(
                            results, getattr(self, "debug_documents_per_stage", 8)
                        ),
                    })
                for document in results:
                    key = candidate_identity(document)
                    docs.setdefault(key, document)
                    metadata = document.metadata or {}
                    findings.append({
                        "evidence_id": key,
                        "source": metadata.get("filename") or metadata.get("source") or "Unknown source",
                        "document_id": metadata.get("document_id"),
                        "chunk_version_id": metadata.get("chunk_version_id"),
                        "page_number": metadata.get("page_number"),
                        "section_path": metadata.get("section_path"),
                        "method": "Dense/BM25 RRF with local reranking when available",
                        "score": metadata.get("rerank_score", metadata.get("rrf_score")),
                        "retrieval_stage": metadata.get("retrieval_stage", "unknown"),
                        "content": document.page_content[:getattr(self, "prompt_max_chars", 900)],
                        "target_plan": plan.get("intent", "General"),
                    })
            except Exception as exc:
                failures.append({"intent": str(plan.get("intent", "General")), "query": sub_query,
                                 "stage": "vector_branch", "error": str(exc)})
                logger.exception("Vector retrieval failed for intent %s", plan.get("intent"))
        # Keep the strongest single appearance of each candidate across subqueries.
        by_key: dict[str, dict] = {}
        for item in findings:
            existing = by_key.get(item["evidence_id"])
            if existing is None or (item.get("score") or 0.0) > (existing.get("score") or 0.0):
                by_key[item["evidence_id"]] = item
        findings = list(by_key.values())[:getattr(self, "max_context_chunks", 4)]
        record_timing("vector_branch", time.perf_counter() - started, result_count=len(docs))
        status = "ok" if not failures else f"partial: {len(failures)} query plan(s) failed"
        return {"vector_findings": findings, "vector_docs": list(docs.values()),
                "vector_candidate_docs": list(candidate_docs.values()),
                "vector_status": status, "vector_errors": failures, "vector_debug": debug}

    @staticmethod
    def _serialize_documents(documents, limit: int) -> list[dict[str, Any]]:
        output = []
        for rank, document in enumerate(list(documents or [])[:limit], start=1):
            metadata = dict(getattr(document, "metadata", {}) or {})
            output.append({
                "rank": rank,
                "source": metadata.get("filename") or metadata.get("source") or "unknown",
                "document_id": metadata.get("document_id"),
                "chunk_id": metadata.get("chunk_id"),
                "chunk_version_id": metadata.get("chunk_version_id"),
                "score": metadata.get("rerank_score", metadata.get("rrf_score")),
                "metadata": metadata,
                "content": str(getattr(document, "page_content", "")),
            })
        return output

    @log_latency
    def graph_expert(self, state: GraphState) -> dict[str, Any]:
        """Run one bounded graph traversal per question; vector plans handle facets."""
        started = time.perf_counter()
        if not self.graph_retriever:
            reason = self.graph_error or "Neo4j is not connected"
            return {
                "graph_findings": [], "graph_docs": [],
                "graph_status": f"unavailable: {reason}",
                "graph_errors": [{"stage": "graph_initialization", "error": reason}],
                "graph_debug": [{"status": "unavailable", "error": reason}],
            }

        analysis = state.get("query_analysis", {}) or {}
        query_analysis = {
            "intent": "General",
            "entities": analysis.get("entities", []),
        }
        try:
            graph_data = self.graph_retriever.retrieve(
                str(state.get("question", "")), query_analysis
            )
            docs: dict[str, Document] = {}
            findings: list[dict[str, Any]] = []
            for path in graph_data.get("paths", []):
                findings.append({
                    "evidence_id": "claim-path:" + ",".join(path.get("claim_ids", [])),
                    "source": "Neo4j graph path",
                    "method": "Graph-derived path",
                    "inferred_edges": path.get("inferred_flags", []),
                    "claim_ids": path.get("claim_ids", []),
                    "score": path.get("score"),
                    "content": " -> ".join(
                        f"{name} — {kind}"
                        for name, kind in zip(path.get("node_names", []), path.get("node_types", []))
                    ),
                    "target_plan": "graph_general",
                })
            for chunk in graph_data.get("supporting_chunks", []):
                metadata = {key: chunk.get(key) for key in (
                    "chunk_id", "chunk_version_id", "document_id", "source", "filename",
                    "page_number", "section_path", "active_revision",
                ) if chunk.get(key) is not None}
                metadata["retrieval_facets"] = ["graph_general"]
                metadata["retrieval_sources"] = ["graph"]
                document = Document(page_content=chunk.get("text", ""), metadata=metadata)
                key = candidate_identity(document)
                docs.setdefault(key, document)
                findings.append({
                    "evidence_id": key,
                    "source": metadata.get("filename") or metadata.get("source") or "Graph-supported chunk",
                    "chunk_version_id": metadata.get("chunk_version_id"),
                    "page_number": metadata.get("page_number"),
                    "section_path": metadata.get("section_path"),
                    "method": "Graph-supported source chunk",
                    "score": chunk.get("graph_score"),
                    "content": document.page_content[:1200],
                    "target_plan": "graph_general",
                })
            unique_findings = {}
            for item in findings:
                unique_findings.setdefault(item.get("evidence_id") or json.dumps(item, sort_keys=True), item)
            diagnostics = graph_data.get("diagnostics", {})
            debug = [{
                "query": state.get("question", ""),
                "intent": "General",
                "seed_entities": graph_data.get("seed_entities", []),
                "diagnostics": diagnostics,
                "paths": graph_data.get("paths", []),
                "supporting_chunks": graph_data.get("supporting_chunks", []),
            }]
            record_timing("graph_branch", time.perf_counter() - started, result_count=len(docs))
            return {
                "graph_findings": list(unique_findings.values())[:20],
                "graph_docs": list(docs.values()),
                "graph_status": "ok" if docs or graph_data.get("paths") else "ok: no graph evidence matched",
                "graph_errors": [],
                "graph_debug": debug,
            }
        except Exception as exc:
            logger.exception("Graph retrieval failed")
            record_timing("graph_branch", time.perf_counter() - started, status="error", error_type=type(exc).__name__)
            return {
                "graph_findings": [], "graph_docs": [],
                "graph_status": f"unavailable: {type(exc).__name__}: {exc}",
                "graph_errors": [{"stage": "neo4j_graph_branch", "error": str(exc)}],
                "graph_debug": [{"query": state.get("question", ""), "error": str(exc)}],
            }

    def _select_evidence(
        self,
        state: GraphState,
        exclude: set[str] | None = None,
        preserve_docs: list[Document] | None = None,
    ) -> tuple[list[Document], str]:
        """Rank candidates, retaining explicitly preserved evidence and excluding weak chunks."""
        started = time.perf_counter()
        exclude = exclude or set()
        preserve_docs = preserve_docs or []
        candidates: dict[str, Document] = {}
        source_documents = (
            state.get("vector_candidate_docs", [])
            + state.get("vector_docs", [])
            + state.get("graph_docs", [])
            + preserve_docs
        )
        for document in source_documents:
            key = candidate_identity(document)
            if key in exclude:
                continue
            existing = candidates.get(key)
            if existing is None:
                candidates[key] = Document(
                    page_content=document.page_content,
                    metadata=dict(document.metadata or {}),
                )
            else:
                metadata = existing.metadata
                incoming = document.metadata or {}
                sources = set(metadata.get("retrieval_sources", []))
                sources.update(incoming.get("retrieval_sources", []))
                if sources:
                    metadata["retrieval_sources"] = sorted(sources)
                facets = list(metadata.get("retrieval_facets", []))
                for facet in incoming.get("retrieval_facets", []):
                    if facet not in facets:
                        facets.append(facet)
                if facets:
                    metadata["retrieval_facets"] = facets
                facet_scores = dict(metadata.get("facet_rerank_scores", {}))
                facet_scores.update(incoming.get("facet_rerank_scores", {}))
                if facet_scores:
                    metadata["facet_rerank_scores"] = facet_scores
                if metadata.get("rerank_score") is None and incoming.get("rerank_score") is not None:
                    metadata["rerank_score"] = incoming["rerank_score"]
                if (
                    metadata.get("correction_relevance_score") is None
                    and incoming.get("correction_relevance_score") is not None
                ):
                    metadata["correction_relevance_score"] = incoming["correction_relevance_score"]

        # Purchase-order questions are exact-record lookups, not broad semantic
        # searches. Exclude similarly named records (for example PO-250406 when
        # the user asked for PO-2504406) from the answer context entirely.
        requested_po_ids = list(dict.fromkeys(re.findall(
            r"\bPO-\d{3,10}\b", str(state.get("question", "")), re.IGNORECASE
        )))
        if requested_po_ids:
            exact_po_candidates: dict[str, Document] = {}
            for key, document in candidates.items():
                metadata = document.metadata or {}
                searchable = " ".join((
                    document.page_content,
                    str(metadata.get("filename", "")),
                    str(metadata.get("source", "")),
                    str(metadata.get("document_id", "")),
                ))
                if any(re.search(
                    r"(?<![A-Za-z0-9])" + re.escape(po_id) + r"(?![A-Za-z0-9])",
                    searchable,
                    re.IGNORECASE,
                ) for po_id in requested_po_ids):
                    exact_po_candidates[key] = document
            if not exact_po_candidates:
                record_timing(
                    "global_evidence_selection", time.perf_counter() - started,
                    candidate_count=len(candidates), result_count=0,
                    status="no_exact_purchase_order_evidence",
                )
                return [], (
                    "No retrieved source passage explicitly matched the requested "
                    f"purchase order identifier(s): {', '.join(requested_po_ids)}"
                )
            candidates = exact_po_candidates

        unscored = [
            doc for doc in candidates.values()
            if (doc.metadata or {}).get("rerank_score") is None
            and (doc.metadata or {}).get("correction_relevance_score") is None
        ]
        reranker = getattr(getattr(self, "retriever", None), "reranker", None)
        status = "GPU BGE reranker scores"
        if unscored and reranker is not None:
            try:
                scores = reranker.score(state.get("question", ""), [doc.page_content for doc in unscored])
                for document, score in zip(unscored, scores):
                    document.metadata["rerank_score"] = float(score)
                    document.metadata["retrieval_stage"] = "global_gpu_rerank"
            except Exception as exc:
                status = f"partial: graph evidence GPU rerank failed: {exc}"
                logger.exception("Global GPU reranking of graph evidence failed")
        elif unscored:
            status = "partial: GPU reranker unavailable for graph-only evidence"

        def candidate_sort_key(pair):
            metadata = pair[1].metadata or {}
            score = metadata.get("correction_relevance_score")
            if score is None:
                score = metadata.get("rerank_score")
            if score is None:
                score = metadata.get("rrf_score")
            # Exact named asset/work-order identifiers outrank semantically
            # similar documents from another incident (e.g. April seal failure).
            return (not bool(metadata.get("query_entity_match", True)), score is None, -float(score or 0.0), pair[0])

        ordered = sorted(candidates.items(), key=candidate_sort_key)
        selected: list[Document] = []
        selected_ids: set[str] = set()
        max_chunks = getattr(self, "max_context_chunks", 4)
        plans = state.get("query_analysis", {}).get("decomposition", [])

        # Facet coverage comes first. In a corrective pass, preserving old
        # chunks before searching required facets could consume the entire context
        # budget and leave no slot for the missing procurement/follow-up evidence.
        def add_best_for_facet(facet: str) -> None:
            if len(selected) >= max_chunks:
                return
            already_selected = sum(
                facet in (document.metadata or {}).get("retrieval_facets", [])
                for document in selected
            )
            if already_selected >= 2:
                return
            facet_candidates = []
            for key, document in ordered:
                if key in selected_ids:
                    continue
                metadata = document.metadata or {}
                if facet not in metadata.get("retrieval_facets", []):
                    continue
                score = metadata.get("facet_rerank_scores", {}).get(
                    facet, metadata.get("rerank_score", metadata.get("rrf_score", 0.0))
                )
                facet_candidates.append((
                    bool(metadata.get("query_entity_match", True)),
                    float(score or 0.0), key, document,
                ))
            if facet_candidates:
                _, _, key, document = max(facet_candidates, key=lambda item: (item[0], item[1], item[2]))
                selected_ids.add(key)
                selected.append(Document(page_content=document.page_content, metadata=dict(document.metadata or {})))

        facets = list(dict.fromkeys(
            str(facet)
            for plan in plans
            for facet in (plan.get("facets") or [plan.get("facet", plan.get("intent", "primary"))])
        ))
        # Ensure at least one best available chunk for every requested facet
        # before allocating remaining capacity to preserved or generic evidence.
        for facet in facets:
            add_best_for_facet(facet)

        # Keep strong original chunks after facet coverage has been secured.
        for document in preserve_docs:
            key = candidate_identity(document)
            candidate = candidates.get(key)
            if candidate is None or key in selected_ids:
                continue
            if len(selected) >= max_chunks:
                break
            selected_ids.add(key)
            selected.append(Document(
                page_content=candidate.page_content,
                metadata=dict(candidate.metadata or {}),
            ))

        # A second round allows a facet to contribute a second passage if slots remain.
        for facet in facets:
            add_best_for_facet(facet)
        for key, document in ordered:
            if len(selected) >= max_chunks:
                break
            if key in selected_ids:
                continue
            selected_ids.add(key)
            selected.append(Document(page_content=document.page_content, metadata=dict(document.metadata or {})))

        record_timing(
            "global_evidence_selection", time.perf_counter() - started,
            candidate_count=len(candidates), result_count=len(selected), status=status,
        )
        return selected, status

    @log_latency
    def supervisor(self, state: GraphState) -> dict[str, Any]:
        """Synthesize only from selected evidence; evaluation is a later workflow node."""
        if self.llm is None or self.supervisor_prompt is None:
            raise RuntimeError("Supervisor model or configured prompt is unavailable")
        question = state.get("question", "")
        current_count = int(state.get("count", 0)) + 1
        vector_findings = state.get("vector_findings", [])
        graph_findings = state.get("graph_findings", [])
        if state.get("correction_action"):
            selected = list(state.get("selected_evidence", []))
            selection_status = state.get("evidence_selection_status", "corrected evidence selection")
        else:
            selected, selection_status = self._select_evidence(state)
        if vector_findings and graph_findings:
            evidence_status = "Both vector/BM25 and graph retrieval returned evidence"
        elif vector_findings:
            evidence_status = "Vector/BM25 evidence returned; graph evidence unavailable or empty"
        elif graph_findings:
            evidence_status = "Graph evidence returned; vector evidence unavailable or empty"
        else:
            evidence_status = "No source evidence was retrieved"
        retry_guidance = ""
        if current_count > 1:
            retry_guidance = str(state.get("retry_reason") or (
                "CORRECTION: The previous attempt did not meet a configured quality threshold. "
                "Answer the exact question directly using only this evidence. Do not repeat unsupported claims; "
                "state explicitly when the evidence cannot establish a fact."
            ))
            previous = str(state.get("generation") or state.get("previous_generation") or "").strip()
            if previous:
                retry_guidance += (
                    " The previous answer was: " + previous[:500]
                    + " Replace it with a complete, direct answer; do not merely repeat it."
                )

        def compact_docs(documents):
            rows = []
            for document in documents[:getattr(self, "max_context_chunks", 4)]:
                meta = dict(document.metadata or {})
                label = _display_source_label(meta)
                rows.append({
                    "source": label,
                    "content": str(document.page_content)[:getattr(self, "prompt_max_chars", 700)],
                })
            return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

        graph_paths = [item for item in graph_findings if item.get("method") == "Graph-derived path"][:3]
        requested_po_ids = list(dict.fromkeys(re.findall(
            r"\bPO-\d{3,10}\b", str(question), re.IGNORECASE
        )))
        if requested_po_ids:
            # Exact PO lookups must constrain graph-derived paths as well as
            # vector chunks. Otherwise an unrelated active path (for example
            # PO-250406) can bypass the exact-document filter above and still
            # enter the supervisor prompt.
            def _matches_requested_po(finding):
                searchable = " ".join(str(finding.get(field, "")) for field in (
                    "content", "source", "evidence_id", "claim_ids"
                ))
                return any(re.search(
                    r"(?<![A-Za-z0-9])" + re.escape(po_id) + r"(?![A-Za-z0-9])",
                    searchable,
                    re.IGNORECASE,
                ) for po_id in requested_po_ids)

            graph_findings = [finding for finding in graph_findings if _matches_requested_po(finding)]
            graph_paths = [finding for finding in graph_paths if _matches_requested_po(finding)]

        if not selected and not graph_paths:
            # Do not spend an answer-model call inventing a reply when both
            # retrieval branches supplied no usable source passage or graph path.
            no_evidence_answer = (
                "I could not retrieve any supporting source passages, so I did not ask the answer model to generate an answer. "
                "Check the vector and graph retrieval diagnostics below."
                if state.get("vector_errors") or state.get("graph_errors")
                else "I could not find a supporting passage in the loaded dataset, so I did not generate an answer."
            )
            record_timing("answer_generation", 0, status="skipped_no_evidence")
            return {
                "generation": no_evidence_answer,
                "count": current_count,
                "documents": [],
                "selected_evidence": [],
                "evidence_selection_status": selection_status,
                "selected_chunk_count": 0,
                "vector_findings": vector_findings,
                "graph_findings": graph_findings,
                "vector_status": state.get("vector_status", "unknown"),
                "graph_status": state.get("graph_status", "unknown"),
                "vector_errors": state.get("vector_errors", []),
                "graph_errors": state.get("graph_errors", []),
                "vector_debug": state.get("vector_debug", []),
                "graph_debug": state.get("graph_debug", []),
                "generation_status": "no_evidence",
                "generation_error": "Answer generation was bypassed because retrieval returned no evidence.",
                "generation_finish_reason": "not_called_no_evidence",
                "generation_token_usage": {},
                "generation_history": list(state.get("generation_history", [])),
                "system_confidence": "No source passage or graph path was available",
                "evaluation_status": "skipped",
                "evaluation_reason": "RAGAS was skipped because no answer was generated without evidence.",
                "evaluation_metric_errors": [],
                "evaluation_metric_error_details": {},
                "context_relevance_score": None,
                "faithfulness_score": None,
                "answer_coverage_score": None,
            }
        graph_path_view = json.dumps([
            {"relationship_path": item.get("content")}
            for item in graph_paths
        ], ensure_ascii=False, separators=(",", ":"))
        prompt_text = self.supervisor_prompt.format(
            question=question,
            vector_evidence=compact_docs(selected),
            graph_evidence=graph_path_view,
            retry_guidance=retry_guidance,
            max_context_chunks=self.max_context_chunks,
        )

        generation_started = time.perf_counter()
        generation_error = ""
        finish_reason = "unavailable"
        token_usage = {}
        try:
            model = self.llm
            prior_error = str(state.get("generation_error", "")).casefold()
            if current_count > 1 and any(term in prior_error for term in ("empty response", "output-token ceiling", "incomplete response")):
                retry_cap = max(int(getattr(self.llm, "max_tokens", 384) or 384), 768)
                model = self.llm.bind(max_tokens=retry_cap)
            response = model.invoke([
                SystemMessage(content="You are an evidence-grounded industrial assistant. Do not invent facts or citations."),
                HumanMessage(content=prompt_text),
            ])
            response_metadata = getattr(response, "response_metadata", {}) or {}
            finish_reason = str(
                response_metadata.get("finish_reason")
                or response_metadata.get("stop_reason")
                or "unavailable"
            )
            usage_metadata = getattr(response, "usage_metadata", {}) or {}
            if isinstance(usage_metadata, dict):
                token_usage = {
                    key: usage_metadata[key]
                    for key in ("input_tokens", "output_tokens", "total_tokens")
                    if isinstance(usage_metadata.get(key), (int, float))
                }
            logger.info(
                "Answer model response metadata: finish_reason=%s token_usage=%s",
                finish_reason, token_usage or "unavailable",
            )
        except Exception as exc:
            generation_error = str(exc)
            finish_reason = "provider_error"
            logger.exception("Supervisor answer generation failed")
            response = ""
        generation = getattr(response, "content", response)
        if isinstance(generation, list):
            generation = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in generation)
        generation = str(generation or "").strip()
        # Chunk/document UUIDs are internal trace IDs. Users see document names
        # in the single Sources line added by the UI, never these inline tokens.
        generation = re.sub(
            r"\s*\[[^\]]*(?:doc(?:ument)?[_-]|chunk[_-]|document\s+id|chunk\s+id)[^\]]*\]",
            "",
            generation,
            flags=re.IGNORECASE,
        ).strip()
        # Strip remaining square-bracket wrappers while retaining their readable
        # contents (for example, [PMP-101] becomes PMP-101).
        generation = re.sub(r"\[([^\]\n]+)\]", r"\1", generation).strip()
        generation = re.sub(
            r"(?is)\n\s*(?:---\s*)?(?:\*\*)?sources(?:\*\*)?\s*:\s*.*$",
            "",
            generation,
        ).strip()
        previous_generation = str(state.get("previous_generation", ""))
        if not generation and not generation_error:
            generation_error = "The answer model returned an empty response."
        if finish_reason.casefold() in {"length", "max_tokens", "max_output_tokens"} and generation:
            generation_error = "The answer model reached its output-token ceiling; the response may be incomplete."
            previous_generation = generation
            generation = ""
            logger.warning("Answer reached output token ceiling (%s); scheduling a bounded retry if available", finish_reason)
        if generation and self._has_unfinished_formatting(generation):
            previous_generation = generation
            generation_error = "The answer model returned an incomplete response with unfinished Markdown formatting."
            generation = ""
        record_timing("answer_generation", time.perf_counter() - generation_started,
                      status="error" if generation_error else "ok")
        generation_history = list(state.get("generation_history", []))
        if generation:
            generation_history.append({
                "attempt": current_count,
                "answer": generation,
                "finish_reason": finish_reason,
                "token_usage": token_usage,
            })

        return {
            "generation": generation,
            "count": current_count,
            "documents": selected,
            "selected_evidence": selected,
            "evidence_selection_status": selection_status,
            "selected_chunk_count": len(selected),
            "vector_findings": vector_findings,
            "graph_findings": graph_findings,
            "vector_status": state.get("vector_status", "unknown"),
            "graph_status": state.get("graph_status", "unknown"),
            "vector_errors": state.get("vector_errors", []),
            "graph_errors": state.get("graph_errors", []),
            "vector_debug": state.get("vector_debug", []),
            "graph_debug": state.get("graph_debug", []),
            "generation_status": "error" if generation_error else "ok",
            "generation_error": generation_error,
            "generation_finish_reason": finish_reason,
            "generation_token_usage": token_usage,
            "previous_generation": previous_generation,
            "generation_history": generation_history,
            "system_confidence": evidence_status,
            "evaluation_status": (
                "skipped" if generation_error else
                "pending"
            ),
            "evaluation_reason": (
                "RAGAS skipped because answer generation failed." if generation_error else
                ""
            ),
            "evaluation_metric_errors": [],
            "context_relevance_score": None,
            "faithfulness_score": None,
            "answer_coverage_score": None,
        }

    @staticmethod
    def _has_unfinished_formatting(text: str) -> bool:
        """Reject dangling Markdown delimiters instead of presenting a broken answer."""
        value = (text or "").rstrip()
        return (
            value.endswith("**") and value.count("**") % 2 == 1
            or value.endswith("__") and value.count("__") % 2 == 1
            or value.endswith("```") and value.count("```") % 2 == 1
        )

    @log_latency
    def evaluate_answer(self, state: GraphState) -> dict[str, Any]:
        """Score each generated answer, including the supervisor's corrected answer."""
        generation = str(state.get("generation", ""))
        if state.get("generation_status") == "no_evidence":
            evaluation = {"status": "skipped", "reason": "RAGAS skipped because no answer was generated without evidence."}
        elif state.get("generation_status") != "ok" or not generation:
            evaluation = {"status": "skipped", "reason": "RAGAS skipped because answer generation failed or returned empty text."}
        elif self.ragas_evaluator:
            started = time.perf_counter()
            try:
                evaluation = self.ragas_evaluator.evaluate(
                    state.get("question", ""), generation, list(state.get("selected_evidence", []))
                )
            except Exception as exc:
                evaluation = {"status": "error", "reason": str(exc)}
                logger.exception("RAGAS answer evaluation failed")
            record_timing("ragas_evaluation", time.perf_counter() - started, status=evaluation.get("status"))
        else:
            evaluation = {"status": "unavailable", "reason": self.evaluator_error or "RAGAS unavailable"}

        status = str(evaluation.get("status", "unavailable"))
        usable = status in {"ok", "partial"}
        faithfulness = evaluation.get("faithfulness") if usable else None
        answer_coverage = evaluation.get("answer_coverage") if usable else None
        context_relevance = evaluation.get("context_relevance") if usable else None
        metric_error_details = evaluation.get("metric_error_details", {})
        metric_warnings = evaluation.get("metric_warnings", {})
        history = list(state.get("evaluation_history", []))
        history.append({
            "attempt": int(state.get("count", 0)),
            "status": status,
            "context_relevance": context_relevance,
            "faithfulness": faithfulness,
            "answer_coverage": answer_coverage,
            "metric_errors": evaluation.get("metric_errors", []),
        })
        return {
            "evaluation_status": status,
            "evaluation_history": history,
            "evaluation_reason": evaluation.get("reason", ""),
            "evaluation_metric_errors": evaluation.get("metric_errors", []),
            "evaluation_metric_error_details": metric_error_details,
            "evaluation_metric_warnings": metric_warnings,
            "context_relevance_score": context_relevance,
            "faithfulness_score": faithfulness,
            "answer_coverage_score": answer_coverage,
        }

    def _retrieve_supplemental_candidates(
        self,
        state: GraphState,
        target_facets: set[str],
        known_documents: dict[str, Document],
    ) -> tuple[list[Document], list[Document], list[dict[str, Any]], list[str]]:
        """Search all explicitly requested missing facets, without repeated graph walks."""
        plans = state.get("query_analysis", {}).get("decomposition", []) or [{
            "sub_query": state.get("question", ""), "intent": "General",
            "entities": [], "facet": "primary", "facets": ["primary"],
        }]
        target_plans = []
        for plan in plans:
            plan_facets = set(plan.get("facets") or [plan.get("facet", plan.get("intent", "primary"))])
            if not target_facets or plan_facets.intersection(target_facets):
                target_plans.append(plan)
        if not target_plans:
            target_plans = plans

        supplemental_vector: dict[str, Document] = {}
        supplemental_graph: dict[str, Document] = {}
        supplemental_graph_findings: list[dict[str, Any]] = []
        errors: list[str] = []

        for plan in target_plans:
            query = str(plan.get("sub_query") or state.get("question", ""))
            plan_facets = [str(x) for x in (plan.get("facets") or [plan.get("facet", "primary")])]
            if self.retriever is None or not hasattr(self.retriever, "retrieve"):
                continue
            try:
                retrieval = self.retriever.retrieve(
                    query, plan, candidate_k=self.supplemental_candidate_k
                )
                ranked = retrieval.get("reranked_candidates") or retrieval.get("reranked_docs", [])
                new_for_plan = 0
                for candidate in ranked:
                    key = candidate_identity(candidate)
                    metadata = dict(candidate.metadata or {})
                    explicit_entities = state.get("query_analysis", {}).get("entities", [])
                    if explicit_entities:
                        searchable = " ".join((
                            candidate.page_content,
                            str(metadata.get("filename", "")),
                            str(metadata.get("source", "")),
                            str(metadata.get("document_id", "")),
                        ))
                        metadata["query_entity_match"] = any(
                            re.search(
                                r"(?<![A-Za-z0-9])" + re.escape(str(entity)) + r"(?![A-Za-z0-9])",
                                searchable,
                                re.IGNORECASE,
                            )
                            for entity in explicit_entities
                        )
                    else:
                        metadata["query_entity_match"] = True
                    facets = list(metadata.get("retrieval_facets", []))
                    for facet in plan_facets:
                        if facet not in facets:
                            facets.append(facet)
                    facet_scores = dict(metadata.get("facet_rerank_scores", {}))
                    if metadata.get("rerank_score") is not None:
                        for facet in plan_facets:
                            facet_scores[facet] = float(metadata["rerank_score"])
                    metadata["retrieval_facets"] = facets
                    metadata["facet_rerank_scores"] = facet_scores

                    existing = known_documents.get(key) or supplemental_vector.get(key) or supplemental_graph.get(key)
                    if existing is not None:
                        existing_metadata = existing.metadata
                        existing_facets = existing_metadata.setdefault("retrieval_facets", [])
                        for facet in plan_facets:
                            if facet not in existing_facets:
                                existing_facets.append(facet)
                        merged_scores = dict(existing_metadata.get("facet_rerank_scores", {}))
                        merged_scores.update(facet_scores)
                        existing_metadata["facet_rerank_scores"] = merged_scores
                        continue

                    supplemental_vector[key] = Document(
                        page_content=candidate.page_content, metadata=metadata
                    )
                    known_documents[key] = supplemental_vector[key]
                    new_for_plan += 1
                    if new_for_plan >= self.supplemental_per_facet_limit:
                        break

                for item in retrieval.get("errors", []):
                    errors.append(
                        f"{plan_facets}: {item.get('stage', 'retrieval')}: {item.get('error', item)}"
                    )
            except Exception as exc:
                errors.append(f"{plan_facets} vector: {type(exc).__name__}: {exc}")
                logger.exception("Supplemental vector retrieval failed for facets %s", plan_facets)

        # Neo4j is queried once for the original question. The previous code
        # re-ran the same graph traversal once for every targeted vector facet.
        if self.graph_retriever is not None:
            try:
                analysis = state.get("query_analysis", {}) or {}
                graph_data = self.graph_retriever.retrieve(
                    str(state.get("question", "")),
                    {"intent": "General", "entities": analysis.get("entities", [])},
                    supporting_chunk_limit=self.supplemental_graph_chunks,
                )
                for path in graph_data.get("paths", []):
                    supplemental_graph_findings.append({
                        "evidence_id": "claim-path:" + ",".join(path.get("claim_ids", [])),
                        "source": "Neo4j graph path", "method": "Graph-derived path",
                        "claim_ids": path.get("claim_ids", []), "score": path.get("score"),
                        "content": " -> ".join(
                            f"{name} — {kind}"
                            for name, kind in zip(path.get("node_names", []), path.get("node_types", []))
                        ),
                        "target_plan": "graph_general",
                    })
                for chunk in graph_data.get("supporting_chunks", []):
                    metadata = {key: chunk.get(key) for key in (
                        "chunk_id", "chunk_version_id", "document_id", "source", "filename",
                        "page_number", "section_path", "active_revision", "graph_score",
                    ) if chunk.get(key) is not None}
                    metadata["retrieval_facets"] = ["graph_general"]
                    metadata["retrieval_sources"] = ["graph"]
                    document = Document(page_content=chunk.get("text", ""), metadata=metadata)
                    key = candidate_identity(document)
                    existing = known_documents.get(key) or supplemental_vector.get(key)
                    if existing is not None:
                        sources = set(existing.metadata.get("retrieval_sources", []))
                        sources.add("graph")
                        existing.metadata["retrieval_sources"] = sorted(sources)
                        continue
                    supplemental_graph[key] = document
                    known_documents[key] = document
                    supplemental_graph_findings.append({
                        "evidence_id": key,
                        "source": metadata.get("filename") or metadata.get("source") or "Graph-supported chunk",
                        "chunk_version_id": metadata.get("chunk_version_id"),
                        "method": "Graph-supported source chunk",
                        "score": chunk.get("graph_score"),
                        "content": document.page_content[:1200],
                        "target_plan": "graph_general",
                    })
            except Exception as exc:
                errors.append(f"graph: {type(exc).__name__}: {exc}")
                logger.exception("Supplemental graph retrieval failed")

        return (
            list(supplemental_vector.values()),
            list(supplemental_graph.values()),
            supplemental_graph_findings,
            errors,
        )

    @log_latency
    def corrective_retrieval(self, state: GraphState) -> dict[str, Any]:
        """Preserve strong chunks and search every requested facet when a score is low."""
        previous = list(state.get("selected_evidence", []))
        context_score = state.get("context_relevance_score")
        faith_score = state.get("faithfulness_score")
        coverage_score = state.get("answer_coverage_score")
        context_low = context_score is not None and context_score < self.context_relevance_retry_threshold
        faith_low = faith_score is not None and faith_score < self.faithfulness_retry_threshold
        coverage_low = coverage_score is not None and coverage_score < self.answer_coverage_retry_threshold
        needs_correction = context_low or faith_low or coverage_low

        updated_vector_candidates = list(state.get("vector_candidate_docs", []))
        updated_graph_docs = list(state.get("graph_docs", []))
        updated_graph_findings = list(state.get("graph_findings", []))
        updated_vector_findings = list(state.get("vector_findings", []))
        updated_graph_debug = list(state.get("graph_debug", []))
        if needs_correction:
            keep_fraction = (
                self.context_relevance_keep_fraction
                if context_low or coverage_low
                else self.faithfulness_keep_fraction
            )

            def relevance_score(document: Document) -> float:
                metadata = document.metadata or {}
                entity_priority = 1000.0 if metadata.get("query_entity_match", True) else 0.0
                value = metadata.get("correction_relevance_score")
                if value is None:
                    value = metadata.get("rerank_score")
                if value is None:
                    value = metadata.get("rrf_score")
                if value is None:
                    value = metadata.get("graph_score", 0.0)
                try:
                    return entity_priority + float(value)
                except (TypeError, ValueError):
                    return entity_priority

            reranker = getattr(self.retriever, "reranker", None)
            if reranker is not None and previous:
                try:
                    correction_scores = reranker.score(
                        state.get("question", ""), [document.page_content for document in previous]
                    )
                    for document, score in zip(previous, correction_scores):
                        document.metadata["correction_relevance_score"] = float(score)
                except Exception:
                    logger.exception("Could not compute common-query correction relevance scores")

            ranked_previous = sorted(previous, key=relevance_score, reverse=True)
            if len(ranked_previous) > 1:
                keep_count = min(
                    len(ranked_previous) - 1,
                    max(1, math.ceil(len(ranked_previous) * keep_fraction)),
                )
            else:
                keep_count = len(ranked_previous)

            keep_by_id: dict[str, Document] = {}
            represented_facets = list(dict.fromkeys(
                str(facet)
                for document in ranked_previous
                for facet in (document.metadata or {}).get("retrieval_facets", [])
            ))
            for facet in represented_facets:
                best = next((doc for doc in ranked_previous
                             if facet in (doc.metadata or {}).get("retrieval_facets", [])), None)
                if best is not None:
                    keep_by_id.setdefault(candidate_identity(best), best)
            for document in ranked_previous:
                if len(keep_by_id) >= keep_count:
                    break
                keep_by_id.setdefault(candidate_identity(document), document)

            keep_docs = list(keep_by_id.values())
            keep_ids = set(keep_by_id)
            replace_docs = [doc for doc in ranked_previous if candidate_identity(doc) not in keep_ids]
            weak_ids = {candidate_identity(doc) for doc in replace_docs}

            # Critical fix: the request's required facets are the search checklist.
            # Do not infer search targets only from discarded chunks; a facet that
            # was never retrieved would otherwise never receive a corrective search.
            target_facets = set(state.get("query_analysis", {}).get("requested_facets", []))
            target_facets.update(
                str(facet)
                for document in replace_docs
                for facet in (document.metadata or {}).get("retrieval_facets", [])
            )

            known_documents: dict[str, Document] = {}
            for document in (
                state.get("vector_candidate_docs", [])
                + state.get("vector_docs", [])
                + state.get("graph_docs", [])
                + previous
            ):
                known_documents.setdefault(candidate_identity(document), document)

            supplemental_vector, supplemental_graph, supplemental_graph_findings, supplemental_errors = (
                self._retrieve_supplemental_candidates(state, target_facets, known_documents)
            )
            supplemental_count = len(supplemental_vector) + len(supplemental_graph)
            updated_vector_candidates.extend(supplemental_vector)
            updated_graph_docs.extend(supplemental_graph)
            existing_vector_finding_ids = {
                str(item.get("evidence_id")) for item in updated_vector_findings
            }
            for document in supplemental_vector:
                evidence_id = candidate_identity(document)
                if evidence_id in existing_vector_finding_ids:
                    continue
                metadata = document.metadata or {}
                updated_vector_findings.append({
                    "evidence_id": evidence_id,
                    "source": metadata.get("filename") or metadata.get("source") or "Supplemental vector source",
                    "chunk_version_id": metadata.get("chunk_version_id"),
                    "page_number": metadata.get("page_number"),
                    "method": "Supplemental dense/BM25 retrieval + BGE reranking",
                    "score": metadata.get("rerank_score", metadata.get("rrf_score")),
                    "content": document.page_content[:1200],
                    "target_plan": ",".join(metadata.get("retrieval_facets", [])),
                })
                existing_vector_finding_ids.add(evidence_id)
            updated_vector_findings = updated_vector_findings[:40]
            updated_graph_findings.extend(supplemental_graph_findings)
            if supplemental_graph_findings:
                updated_graph_debug.append({
                    "query": state.get("question", ""),
                    "intent": "General",
                    "supplemental": True,
                    "paths_and_chunks": supplemental_graph_findings[:20],
                })

            selection_state = dict(state)
            selection_state["vector_candidate_docs"] = updated_vector_candidates
            selection_state["graph_docs"] = updated_graph_docs
            selected, selection_status = self._select_evidence(
                selection_state, exclude=weak_ids, preserve_docs=keep_docs
            )

            old_ids = {candidate_identity(doc) for doc in previous}
            new_ids = {candidate_identity(doc) for doc in selected}
            changed_count = len(old_ids.symmetric_difference(new_ids))
            failed_metrics = ", ".join(
                name for name, failed in (
                    ("context relevance", context_low),
                    ("faithfulness", faith_low),
                    ("answer coverage", coverage_low),
                ) if failed
            )
            reason = (
                f"Low {failed_metrics} score(s). Preserved {len(keep_docs)} strongest chunk(s); "
                f"searched required facets {sorted(target_facets)} and replaced {len(replace_docs)} weaker chunk(s)."
            )
            action = (
                f"Preserved {len(keep_docs)} chunk(s); added {supplemental_count} new candidate(s); "
                f"selected {len(selected)} chunk(s); changed evidence IDs={changed_count}."
            )
            status_parts = [selection_status, f"requested facets searched={len(target_facets)}"]
            if supplemental_errors:
                status_parts.append(f"supplemental retrieval warnings={len(supplemental_errors)}")
            status = "; ".join(status_parts)
            if supplemental_errors:
                logger.warning("Supplemental retrieval warnings: %s", supplemental_errors)
        else:
            selected = previous
            status = state.get("evidence_selection_status", "unchanged")
            reason = "No measured low RAGAS score; no corrective retrieval was performed."
            action = "No corrective pass required."

        return {
            "selected_evidence": selected,
            "documents": selected,
            "vector_candidate_docs": updated_vector_candidates,
            "graph_docs": updated_graph_docs,
            "graph_findings": updated_graph_findings,
            "vector_findings": updated_vector_findings,
            "graph_debug": updated_graph_debug,
            "evidence_selection_status": status,
            "retry_reason": reason,
            "corrective_retrieval_status": status,
            "correction_action": action,
        }

    def _evaluation_scores_are_low(self, evaluation: dict[str, Any]) -> list[tuple[str, float, float]]:
        scores = (
            ("faithfulness", evaluation.get("faithfulness"), self.faithfulness_retry_threshold),
            ("answer coverage", evaluation.get("answer_coverage"), self.answer_coverage_retry_threshold),
            ("context relevance", evaluation.get("context_relevance"), self.context_relevance_retry_threshold),
        )
        return [(name, float(value), threshold) for name, value, threshold in scores
                if value is not None and float(value) < threshold]

    def get_evaluation_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a snapshot of a background RAGAS job for the Streamlit poller."""
        with self._evaluation_jobs_lock:
            job = self._evaluation_jobs.get(str(job_id))
            return dict(job) if job is not None else None

    def _update_evaluation_job(self, job_id: str, **updates: Any) -> None:
        with self._evaluation_jobs_lock:
            if job_id in self._evaluation_jobs:
                self._evaluation_jobs[job_id].update(updates)

    @staticmethod
    def _evaluation_history_item(attempt: int, evaluation: dict[str, Any]) -> dict[str, Any]:
        return {
            "attempt": attempt,
            "status": evaluation.get("status", "unavailable"),
            "context_relevance": evaluation.get("context_relevance"),
            "faithfulness": evaluation.get("faithfulness"),
            "answer_coverage": evaluation.get("answer_coverage"),
            "metric_errors": evaluation.get("metric_errors", []),
        }

    def _run_background_evaluation(self, job_id: str, state: GraphState) -> None:
        started = time.perf_counter()
        history: list[dict[str, Any]] = []
        final_state = dict(state)
        try:
            if self.ragas_evaluator is None or not self.ragas_evaluator.available:
                result = {
                    "status": "unavailable",
                    "reason": self.evaluator_error or "RAGAS evaluator is unavailable",
                    "metric_errors": ["faithfulness", "answer_coverage", "context_relevance"],
                    "metric_error_details": {},
                }
            else:
                self._update_evaluation_job(job_id, stage="evaluating initial answer")
                result = self.ragas_evaluator.evaluate(
                    str(state.get("question", "")),
                    str(state.get("generation", "")),
                    list(state.get("selected_evidence", [])),
                )
                history.append(self._evaluation_history_item(1, result))
                low_scores = self._evaluation_scores_are_low(result)

                if low_scores and int(state.get("retries", self.max_retries)) > 0:
                    self._update_evaluation_job(
                        job_id,
                        stage="running one corrective evidence/answer pass",
                        initial_evaluation=result,
                    )
                    correction_input = dict(state)
                    correction_input.update({
                        "faithfulness_score": result.get("faithfulness"),
                        "answer_coverage_score": result.get("answer_coverage"),
                        "context_relevance_score": result.get("context_relevance"),
                    })
                    correction = self.corrective_retrieval(correction_input)
                    next_state = dict(correction_input)
                    next_state.update(correction)
                    next_state["previous_generation"] = str(state.get("generation", ""))
                    next_state["generation"] = str(state.get("generation", ""))
                    next_state["count"] = int(state.get("count", 1))
                    corrected = self.supervisor(next_state)
                    next_state.update(corrected)
                    if corrected.get("generation_status") == "ok" and corrected.get("generation"):
                        final_state = next_state
                        self._update_evaluation_job(job_id, stage="evaluating corrected answer")
                        result = self.ragas_evaluator.evaluate(
                            str(final_state.get("question", "")),
                            str(final_state.get("generation", "")),
                            list(final_state.get("selected_evidence", [])),
                        )
                        history.append(self._evaluation_history_item(2, result))
                    else:
                        # Keep the original answer and original scores if generation
                        # of the corrective answer itself failed.
                        result = dict(result)
                        result.setdefault("metric_warnings", {})
                        result["metric_warnings"]["corrective_pass"] = (
                            "Corrective answer generation failed; the original answer and scores were retained."
                        )
                        final_state = dict(state)

            self._update_evaluation_job(
                job_id,
                status="completed",
                stage="complete",
                evaluation_status=result.get("status", "unavailable"),
                evaluation_reason=result.get("reason", ""),
                metric_errors=result.get("metric_errors", []),
                metric_error_details=result.get("metric_error_details", {}),
                metric_warnings=result.get("metric_warnings", {}),
                metric_diagnostics=result.get("metric_diagnostics", {}),
                faithfulness=result.get("faithfulness"),
                answer_coverage=result.get("answer_coverage"),
                context_relevance=result.get("context_relevance"),
                evaluation_history=history,
                generation=str(final_state.get("generation", state.get("generation", ""))),
                generation_status=final_state.get("generation_status", state.get("generation_status", "ok")),
                generation_history=final_state.get("generation_history", state.get("generation_history", [])),
                selected_evidence=final_state.get("selected_evidence", state.get("selected_evidence", [])),
                graph_findings=final_state.get("graph_findings", state.get("graph_findings", [])),
                graph_debug=final_state.get("graph_debug", state.get("graph_debug", [])),
                vector_findings=final_state.get("vector_findings", state.get("vector_findings", [])),
                correction_action=final_state.get("correction_action", ""),
                retry_reason=final_state.get("retry_reason", ""),
                duration_seconds=round(time.perf_counter() - started, 3),
            )
            record_timing(
                "background_ragas_job", time.perf_counter() - started,
                status=result.get("status", "unavailable"),
            )
        except Exception as exc:
            logger.exception("Background RAGAS job %s failed", job_id)
            self._update_evaluation_job(
                job_id,
                status="error",
                stage="failed",
                evaluation_status="error",
                evaluation_reason=f"Background evaluation failed: {type(exc).__name__}: {exc}",
                duration_seconds=round(time.perf_counter() - started, 3),
            )
            record_timing(
                "background_ragas_job", time.perf_counter() - started,
                status="error", error_type=type(exc).__name__,
            )

    def _evaluation_future_done(self, future) -> None:
        """Release the background-worker reference, including cancelled queued jobs."""
        close_graph_now = False
        with self._evaluation_workers_lock:
            self._evaluation_workers_active = max(0, self._evaluation_workers_active - 1)
            close_graph_now = (
                self._close_graph_after_evaluations
                and self._evaluation_workers_active == 0
            )
        if close_graph_now:
            graph = getattr(self, "graph_retriever", None)
            if graph is not None:
                try:
                    graph.close()
                except Exception:
                    logger.debug("Deferred Neo4j driver close failed", exc_info=True)
                self.graph_retriever = None

    def schedule_evaluation(self, state: GraphState) -> dict[str, Any]:
        """Return the generated answer immediately and evaluate it on a worker thread."""
        query_started = state.get("query_started_at")
        elapsed = time.perf_counter() - query_started if query_started is not None else 0.0

        def record_answer_ready(status: str) -> None:
            record_timing("answer_ready", elapsed, status=status, operation="ragas_background")
            record_timing(
                "end_to_end_query", elapsed,
                evaluation_status=status,
                vector_result_count=len(state.get("vector_findings", [])),
                graph_result_count=len(state.get("graph_findings", [])),
            )

        generation = str(state.get("generation", "") or "")
        if state.get("generation_status") != "ok" or not generation:
            record_answer_ready("skipped")
            return {
                "evaluation_status": "skipped",
                "evaluation_reason": "RAGAS skipped because no valid answer was generated.",
                "evaluation_job_id": "",
                "faithfulness_score": None,
                "answer_coverage_score": None,
                "context_relevance_score": None,
            }
        if self.ragas_evaluator is None or not self.ragas_evaluator.available:
            record_answer_ready("unavailable")
            return {
                "evaluation_status": "unavailable",
                "evaluation_reason": self.evaluator_error or "RAGAS evaluator is unavailable.",
                "evaluation_job_id": "",
                "faithfulness_score": None,
                "answer_coverage_score": None,
                "context_relevance_score": None,
            }

        job_id = uuid.uuid4().hex
        with self._evaluation_jobs_lock:
            # Keep memory bounded; only remove completed jobs, never active jobs.
            completed_ids = [
                key for key, value in self._evaluation_jobs.items()
                if value.get("status") in {"completed", "error"}
            ]
            while len(self._evaluation_jobs) >= 40 and completed_ids:
                self._evaluation_jobs.pop(completed_ids.pop(0), None)
            self._evaluation_jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "stage": "queued for background evaluation",
                "created_at": time.time(),
            }

        snapshot = dict(state)
        # Snapshot the evidence objects so the background correction cannot
        # mutate data currently being rendered by the interactive request.
        for key in ("selected_evidence", "documents", "vector_docs", "vector_candidate_docs", "graph_docs"):
            snapshot[key] = [
                Document(page_content=doc.page_content, metadata=dict(doc.metadata or {}))
                for doc in state.get(key, [])
            ]
        with self._evaluation_workers_lock:
            self._evaluation_workers_active += 1
        try:
            future = self._evaluation_executor.submit(
                self._run_background_evaluation, job_id, snapshot
            )
            future.add_done_callback(self._evaluation_future_done)
        except RuntimeError as exc:
            self._evaluation_future_done(None)
            self._update_evaluation_job(
                job_id, status="error", stage="not scheduled",
                evaluation_status="unavailable",
                evaluation_reason=f"Background evaluator could not be scheduled: {exc}",
            )
            record_answer_ready("unavailable")
            return {
                "evaluation_status": "unavailable",
                "evaluation_reason": f"Background evaluator could not be scheduled: {exc}",
                "evaluation_job_id": "",
                "faithfulness_score": None,
                "answer_coverage_score": None,
                "context_relevance_score": None,
            }
        record_answer_ready("running")
        return {
            "evaluation_status": "running",
            "evaluation_reason": "Answer returned. RAGAS is evaluating in the background and does not delay the response.",
            "evaluation_job_id": job_id,
            "faithfulness_score": None,
            "answer_coverage_score": None,
            "context_relevance_score": None,
        }

    def route_evaluation(self, state: GraphState) -> str:
        def finish():
            query_started = state.get("query_started_at")
            if query_started is not None:
                record_timing("end_to_end_query", time.perf_counter() - query_started,
                              evaluation_status=state.get("evaluation_status", "unknown"),
                              vector_result_count=len(state.get("vector_findings", [])),
                              graph_result_count=len(state.get("graph_findings", [])))
        completed = int(state.get("count", 0))
        allowed = int(state.get("retries", self.max_retries))

        if state.get("generation_status") == "error":
            error_text = str(state.get("generation_error", "")).lower()
            # A quota/rate-limit response will not improve by immediately sending
            # the same request again. Retry only transport and transient server failures.
            retryable = any(token in error_text for token in (
                "timeout", "timed out", "connection reset", "connection error",
                "502", "503", "504", "server error", "temporarily unavailable",
                "returned an empty response", "incomplete response", "output-token ceiling",
            ))
            if retryable and completed <= allowed:
                logger.warning("Transient answer-generation failure; retrying once with the same bounded evidence")
                return "supervisor"
            finish()
            return END

        scores = (
            ("faithfulness", state.get("faithfulness_score"), self.faithfulness_retry_threshold),
            ("answer coverage", state.get("answer_coverage_score"), getattr(self, "answer_coverage_retry_threshold", 4.5)),
            ("context relevance", state.get("context_relevance_score"), getattr(self, "context_relevance_retry_threshold", 0.60)),
        )
        low = [(name, float(value), threshold) for name, value, threshold in scores
               if value is not None and float(value) < threshold]
        # N/A/error is not a low score and must never trigger a blind retry.
        if not low:
            finish()
            return END
        if completed <= allowed:
            logger.info("Quality threshold(s) missed: %s; running one corrective evidence/answer pass", low)
            return "corrective_retrieval"
        logger.warning("Quality threshold(s) still missed after %d answer attempt(s): %s", completed, low)
        finish()
        return END

    def build_workflow(self):
        graph = StateGraph(GraphState)
        graph.add_node("init_rag", self.init_rag)
        graph.add_node("analyze_query", self.analyze_query)
        graph.add_node("vector_expert", self.vector_expert)
        graph.add_node("graph_expert", self.graph_expert)
        graph.add_node("supervisor", self.supervisor)
        graph.add_node("schedule_evaluation", self.schedule_evaluation)
        graph.set_entry_point("init_rag")
        graph.add_edge("init_rag", "analyze_query")
        graph.add_edge("analyze_query", "vector_expert")
        graph.add_edge("analyze_query", "graph_expert")
        graph.add_edge(["vector_expert", "graph_expert"], "supervisor")
        graph.add_edge("supervisor", "schedule_evaluation")
        graph.add_edge("schedule_evaluation", END)
        return graph.compile()

    def close(self):
        executor = getattr(self, "_evaluation_executor", None)
        if executor is not None:
            # Do not block app disconnection on an in-flight remote judge call.
            # Queued jobs are cancelled; a worker that has actually started may
            # still need Neo4j for its corrective pass.
            executor.shutdown(wait=False, cancel_futures=True)
        with self._evaluation_workers_lock:
            active_workers = self._evaluation_workers_active
            if active_workers:
                self._close_graph_after_evaluations = True
        if not active_workers and self.graph_retriever:
            self.graph_retriever.close()
            self.graph_retriever = None
