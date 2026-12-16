"""RAGAS 0.4 collection metrics using Gemini's OpenAI-compatible endpoint."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import threading
import time
from typing import Any

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from telemetry import record_timing, trace_context

logger = logging.getLogger(__name__)
RAGAS_EVALUATOR_PATCH_VERSION = "2026.12.08.5"
RAGAS_METRIC_ORDER = ("faithfulness", "answer_coverage", "context_relevance")


class _ObservedRagasLLM(InstructorBaseRagasLLM):
    """Observe judge calls and retry configured transient 5xx request failures.

    This deliberately does NOT retry a complete RAGAS metric. A failed request
    is retried only for HTTP 500/502/503/504; 429, timeouts, parse errors,
    and all other failures are surfaced to the metric as unavailable.
    """

    def __init__(
        self,
        delegate,
        retry_attempts: int = 1,
        retry_delay_seconds: float = 0.25,
    ):
        self._delegate = delegate
        self.calls = 0
        self.retries = 0
        self.errors: list[Exception] = []
        self.recovered_errors: list[Exception] = []
        self.retry_attempts = max(0, int(retry_attempts))
        self.retry_delay_seconds = max(0.0, float(retry_delay_seconds))

    @staticmethod
    def _is_transient_server_error(exc: Exception) -> bool:
        # RagasEvaluator is defined later in this module; it exists by the time
        # this proxy is invoked.
        return RagasEvaluator._http_status(exc) in {500, 502, 503, 504}

    def generate(self, prompt: str, response_model):
        for attempt in range(self.retry_attempts + 1):
            self.calls += 1
            try:
                return self._delegate.generate(prompt, response_model)
            except Exception as exc:
                if not self._is_transient_server_error(exc) or attempt >= self.retry_attempts:
                    self.errors.append(exc)
                    raise
                self.recovered_errors.append(exc)
                self.retries += 1
                if self.retry_delay_seconds:
                    time.sleep(self.retry_delay_seconds)
        raise RuntimeError("RAGAS judge request retry loop ended unexpectedly")

    async def agenerate(self, prompt: str, response_model):
        for attempt in range(self.retry_attempts + 1):
            self.calls += 1
            try:
                return await self._delegate.agenerate(prompt, response_model)
            except Exception as exc:
                if not self._is_transient_server_error(exc) or attempt >= self.retry_attempts:
                    self.errors.append(exc)
                    raise
                self.recovered_errors.append(exc)
                self.retries += 1
                if self.retry_delay_seconds:
                    await asyncio.sleep(self.retry_delay_seconds)
        raise RuntimeError("RAGAS judge request retry loop ended unexpectedly")


class _BGEEmbeddingAdapter(BaseRagasEmbedding):
    """Bridge the already-loaded local BGE-M3 model to RAGAS's modern API."""

    def __init__(self, delegate):
        super().__init__()
        self._delegate = delegate
        self.model = str(
            getattr(delegate, "model_name", None)
            or getattr(delegate, "embedding_version", None)
            or "BAAI/bge-m3"
        )

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self._delegate.embed_query(text)

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return await asyncio.to_thread(self._delegate.embed_query, text)

    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return self._delegate.embed_documents(texts)

    async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return await asyncio.to_thread(self._delegate.embed_documents, texts)


class RagasEvaluator:
    """Score with RAGAS definitions; on any metric failure, report no score.

    No free-form judge score is accepted. RAGAS asks for typed intermediate
    outputs, validates them, and computes each metric's defined aggregation.
    """

    def __init__(
        self,
        llm=None,
        embeddings=None,
        max_output_tokens: int | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        request_timeout_seconds: float | None = None,
        metric_timeout_seconds: float | None = None,
        total_timeout_seconds: float | None = None,
        provider_retry_attempts: int = 1,
        provider_retry_delay_seconds: float = 0.25,
    ):
        self.unavailable_reason = ""
        self.provider_retry_attempts = max(0, int(provider_retry_attempts))
        self.provider_retry_delay_seconds = max(0.0, float(provider_retry_delay_seconds))
        # `llm` remains accepted for old call sites, but evaluation is
        # intentionally independent from the Groq answer-generation client.
        self.model_name = str(
            model_name or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
        ).strip()
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.base_url = str(
            base_url
            or os.getenv("GEMINI_OPENAI_BASE_URL")
            or "https://generativelanguage.googleapis.com/v1beta/openai/"
        ).rstrip("/") + "/"
        try:
            if embeddings is None:
                raise RuntimeError("RAGAS needs the shared BGE-M3 embeddings")
            if not self.model_name:
                raise RuntimeError("GEMINI_MODEL is empty; configure a Gemini judge model")
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set for RAGAS evaluation")
            from ragas.llms import llm_factory
            from ragas.metrics.collections import (
                ContextRelevance,
                DomainSpecificRubrics,
                Faithfulness,
            )

            self._llm_factory = llm_factory
            self._metric_types = {
                "faithfulness": Faithfulness,
                "answer_coverage": DomainSpecificRubrics,
                "context_relevance": ContextRelevance,
            }
            self.embeddings = _BGEEmbeddingAdapter(embeddings)
            # Use the application-level token budget for RAGAS structured output.
            # Timeout budgets below bound provider stalls and internal parse retries.
            configured_cap = max_output_tokens
            if configured_cap is None:
                configured_cap = int(os.getenv("RAGAS_MAX_OUTPUT_TOKENS", "2048"))
            self.max_output_tokens = max(512, int(configured_cap))
            # Keep the interactive request bounded even when Gemini is degraded.
            # RAGAS uses several independent judge calls, so both individual
            # metric time and the aggregate budget need explicit ceilings.
            def bounded(value, env_name: str, default: float, lower: float, upper: float) -> float:
                raw = value if value is not None else os.getenv(env_name, str(default))
                try:
                    parsed = float(raw)
                except (TypeError, ValueError):
                    parsed = default
                return min(max(parsed, lower), upper)

            self.request_timeout_seconds = bounded(
                request_timeout_seconds, "RAGAS_REQUEST_TIMEOUT_SECONDS", 15.0, 1.0, 30.0
            )
            self.metric_timeout_seconds = bounded(
                metric_timeout_seconds, "RAGAS_METRIC_TIMEOUT_SECONDS", 30.0, 2.0, 60.0
            )
            self.total_timeout_seconds = bounded(
                total_timeout_seconds, "RAGAS_TOTAL_TIMEOUT_SECONDS", 110.0, 3.0, 120.0
            )
        except Exception as exc:
            self.unavailable_reason = self._redact(str(exc))
            logger.warning("RAGAS evaluator unavailable: %s", self.unavailable_reason)
            self._llm_factory = None
            self._metric_types = None
            self.embeddings = None
            self.max_output_tokens = 1024
            self.request_timeout_seconds = 15.0
            self.metric_timeout_seconds = 30.0
            self.total_timeout_seconds = 110.0
        self._evaluation_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self._metric_types is not None

    def evaluate(
        self,
        question: str,
        answer: str,
        documents: list[Any],
        metric_names: list[str] | None = None,
        query_id: str | None = None,
        evaluation_job_id: str | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        requested = set(RAGAS_METRIC_ORDER if metric_names is None else map(str, metric_names))
        requested_metrics = [name for name in RAGAS_METRIC_ORDER if name in requested]
        if not requested_metrics:
            return {
                "status": "unavailable",
                "reason": "No valid RAGAS metric was selected.",
                "requested_metrics": [],
                "evaluated_metrics": [],
                "metrics_not_run": [],
                "not_requested_metrics": list(RAGAS_METRIC_ORDER),
            }
        if not self.available:
            return {
                "status": "unavailable",
                "reason": self.unavailable_reason or "RAGAS dependencies unavailable",
                "requested_metrics": requested_metrics,
                "evaluated_metrics": [],
                "metrics_not_run": requested_metrics,
                "not_requested_metrics": [name for name in RAGAS_METRIC_ORDER if name not in requested_metrics],
            }

        contexts = [
            text for document in documents
            if (text := str(getattr(document, "page_content", "") or "").strip())
        ]
        if not question.strip() or not answer.strip() or not contexts:
            return {
                "status": "unavailable",
                "reason": "RAGAS needs a non-empty question, answer, and retrieved context",
                "requested_metrics": requested_metrics,
                "evaluated_metrics": [],
                "metrics_not_run": requested_metrics,
                "not_requested_metrics": [name for name in RAGAS_METRIC_ORDER if name not in requested_metrics],
            }

        # Keep each scorer's failure isolated: one truncated/provider-failed
        # response must not discard scores successfully returned by other metrics.
        with trace_context(
            query_id=query_id or "",
            evaluation_job_id=evaluation_job_id or "",
            attempt=attempt,
            phase="ragas_evaluation",
        ):
            with self._evaluation_lock:
                try:
                    return asyncio.run(
                        self._evaluate_async(question, answer, contexts, requested_metrics)
                    )
                except Exception as exc:
                    logger.exception(
                        "RAGAS evaluation orchestration failed (%s): %s",
                        type(exc).__name__,
                        self._redact(str(exc))[:1200],
                    )
                    detail = self._safe_error(exc)
                    return {
                        "status": "error",
                        "reason": "RAGAS evaluation failed before all selected metric results were available.",
                        "metric_errors": requested_metrics,
                        "metric_error_details": {name: detail for name in requested_metrics},
                        "requested_metrics": requested_metrics,
                        "evaluated_metrics": [],
                        "metrics_not_run": list(requested_metrics),
                        "not_requested_metrics": [name for name in RAGAS_METRIC_ORDER if name not in requested_metrics],
                    }

    async def _evaluate_async(
        self, question: str, answer: str, contexts: list[str], metric_names: list[str]
    ) -> dict[str, Any]:
        """Run selected RAGAS metrics within strict budgets on the background worker.

        Metrics remain sequential to avoid increasing Gemini load. Normal mode
        explicitly selects Faithfulness, Answer Coverage, and Context Relevance;
        Fast mode explicitly selects Context Relevance only. SDK-level retries
        and whole-metric retries are disabled; a failed metric is N/A, but it
        does not stop later selected metrics from being attempted. The interactive
        answer is returned before this coroutine starts.
        """
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.request_timeout_seconds,
            # Do not hide retries inside the HTTP SDK. The evaluator records a
            # failed metric as unavailable/partial rather than retrying it.
            max_retries=0,
        )
        outputs: dict[str, float | None] = {
            "faithfulness": None,
            "answer_coverage": None,
            "context_relevance": None,
        }
        errors: dict[str, str] = {}
        warnings: dict[str, str] = {}
        metric_diagnostics: dict[str, dict[str, Any]] = {}
        attempted_metrics: list[str] = []
        evaluation_started = time.perf_counter()
        deadline = time.monotonic() + self.total_timeout_seconds

        try:
            try:
                judge = self._llm_factory(
                    self.model_name,
                    provider="openai",
                    client=client,
                    temperature=0.0,
                    max_tokens=self.max_output_tokens,
                )
            except Exception as exc:
                detail = self._safe_error(exc)
                logger.exception(
                    "RAGAS judge client initialization failed (%s): %s",
                    type(exc).__name__, self._redact(str(exc))[:1200],
                )
                return {
                    "status": "error",
                    "reason": "RAGAS could not initialize its structured-output judge client.",
                    "requested_metrics": list(metric_names),
                    "metric_errors": metric_names,
                    "metric_error_details": {name: detail for name in metric_names},
                    "evaluated_metrics": [],
                    "metrics_not_run": list(metric_names),
                    "not_requested_metrics": [name for name in RAGAS_METRIC_ORDER if name not in metric_names],
                }

            for name, metric_type in self._metric_types.items():
                if name not in metric_names:
                    continue
                metric_started = time.perf_counter()
                observed_judge = _ObservedRagasLLM(
                    judge,
                    retry_attempts=int(getattr(self, "provider_retry_attempts", 1)),
                    retry_delay_seconds=float(
                        getattr(self, "provider_retry_delay_seconds", 0.25)
                    ),
                )
                metric_status = "failed"
                metric_exception: Exception | None = None
                output_token_limit = 0
                try:
                    # A per-metric configuration/adapter failure must be handled
                    # like a metric failure, not abort the entire evaluation job.
                    output_token_limit = self._metric_output_limit(name)
                    self._set_judge_output_limit(judge, output_token_limit)
                    remaining_total = deadline - time.monotonic()
                    if remaining_total <= 0:
                        errors[name] = (
                            "Skipped because the RAGAS total evaluation time budget was exhausted; no score was reported."
                        )
                        metric_status = "skipped_budget"
                        continue

                    metric = self._make_metric(name, metric_type, observed_judge)
                    # Collection metrics have different schemas. ContextRelevance
                    # intentionally receives no `response` argument.
                    kwargs = {"user_input": question}
                    if name in {"faithfulness", "answer_coverage"}:
                        kwargs["response"] = answer
                    if name in {"faithfulness", "context_relevance"}:
                        kwargs["retrieved_contexts"] = contexts

                    call_timeout = min(self.metric_timeout_seconds, remaining_total)
                    attempted_metrics.append(name)
                    try:
                        result = await asyncio.wait_for(
                            metric.ascore(**kwargs), timeout=call_timeout
                        )
                    except asyncio.TimeoutError as exc:
                        metric_exception = TimeoutError(
                            f"RAGAS {name} exceeded its {call_timeout:.1f}-second time budget"
                        )
                        raise metric_exception from exc

                    raw_score = getattr(result, "value", result)
                    outputs[name] = (
                        self._rubric_score(raw_score)
                        if name == "answer_coverage"
                        else self._score(raw_score)
                    )

                    result_reason = str(getattr(result, "reason", "") or "").strip()
                    if outputs[name] is None:
                        if observed_judge.errors:
                            errors[name] = self._safe_error(observed_judge.errors[-1])
                        elif result_reason:
                            errors[name] = (
                                "RAGAS returned no finite score. Judge detail: "
                                + self._redact(result_reason)[:500]
                            )
                        else:
                            errors[name] = (
                                "RAGAS returned no finite score and exposed no judge exception or metric reason. "
                                "Check the recorded judge-call count and RAGAS server log."
                            )
                    elif observed_judge.errors:
                        # A collection metric can return one valid judge score
                        # even when its second judge failed. Preserve the score,
                        # but mark the incomplete judge run explicitly.
                        warnings[name] = (
                            "RAGAS returned a score, but at least one judge call failed: "
                            + self._safe_error(observed_judge.errors[-1])
                        )
                        metric_status = "partial"
                    elif observed_judge.recovered_errors:
                        statuses = sorted({self._http_status(error) for error in observed_judge.recovered_errors})
                        warnings[name] = (
                            "Recovered transient Gemini HTTP error(s) during individual judge calls: "
                            + ", ".join(str(status) for status in statuses if status is not None)
                        )
                        metric_status = "ok_retried"
                    else:
                        metric_status = "ok" if outputs[name] is not None else "failed"

                except Exception as exc:
                    metric_exception = metric_exception or exc
                    errors[name] = self._safe_error(exc)
                    metric_status = "timeout" if isinstance(exc, TimeoutError) else "failed"
                    logger.warning(
                        "RAGAS metric %s failed (%s): %s",
                        name, type(exc).__name__, self._redact(str(exc))[:1000],
                    )
                finally:
                    metric_elapsed = time.perf_counter() - metric_started
                    observed_error = metric_exception or (
                        observed_judge.errors[-1] if observed_judge.errors else None
                    )
                    recovered_statuses = sorted({
                        self._http_status(error)
                        for error in observed_judge.recovered_errors
                        if self._http_status(error) is not None
                    })
                    metric_diagnostics[name] = {
                        "status": metric_status,
                        "judge_calls": int(observed_judge.calls),
                        "failed_calls": int(len(observed_judge.errors)),
                        "transient_retries": int(observed_judge.retries),
                        "recovered_http_statuses": recovered_statuses,
                        "duration_seconds": round(metric_elapsed, 3),
                        "error_type": type(observed_error).__name__ if observed_error else "",
                        "http_status": self._http_status(observed_error) if observed_error else None,
                        "error": errors.get(name, ""),
                    }
                    record_timing(
                        "ragas_metric",
                        metric_elapsed,
                        metric=name,
                        status=metric_status,
                        llm_calls=observed_judge.calls,
                        llm_failures=len(observed_judge.errors),
                        llm_retries=observed_judge.retries,
                        error_type=type(observed_error).__name__ if observed_error else None,
                        http_status=self._http_status(observed_error) if observed_error else None,
                        retry_after_seconds=self._retry_after_seconds(observed_error) if observed_error else None,
                        output_token_limit=output_token_limit,
                        model=self.model_name,
                    )
        finally:
            try:
                await client.close()
            except Exception:
                logger.debug("RAGAS judge client close failed", exc_info=True)

        total_duration = time.perf_counter() - evaluation_started
        missing = [name for name in metric_names if outputs[name] is None]
        # Keep the two concepts separate: metrics_not_run are metrics selected
        # for this mode but not actually attempted; not_requested_metrics belong
        # to the other mode and were intentionally excluded by contract.
        not_run = [name for name in metric_names if name not in attempted_metrics]
        not_requested = [name for name in RAGAS_METRIC_ORDER if name not in metric_names]
        if len(missing) == len(metric_names):
            return {
                "status": "error",
                "requested_metrics": list(metric_names),
                "not_requested_metrics": not_requested,
                "reason": (
                    f"RAGAS could not complete a metric within the {self.total_timeout_seconds:.0f}-second evaluation budget; "
                    "no scores were reported."
                ),
                "metric_errors": missing,
                "metric_error_details": errors,
                "metric_diagnostics": metric_diagnostics,
                "evaluation_duration_seconds": round(total_duration, 3),
                "evaluated_metrics": attempted_metrics,
                "metrics_not_run": not_run,
            }
        if missing:
            return {
                "status": "partial",
                "requested_metrics": list(metric_names),
                "not_requested_metrics": not_requested,
                "reason": "Some selected RAGAS metrics did not produce a valid score; unavailable scores are shown as N/A.",
                "metric_errors": missing,
                "metric_error_details": errors,
                "metric_warnings": warnings,
                "metric_diagnostics": metric_diagnostics,
                "evaluation_duration_seconds": round(total_duration, 3),
                "evaluated_metrics": attempted_metrics,
                "metrics_not_run": not_run,
                **outputs,
            }
        return {
            "status": "ok",
            "requested_metrics": list(metric_names),
            "not_requested_metrics": not_requested,
            "reason": (
                "All selected RAGAS metrics returned valid scores. One or more transient judge errors were recovered."
                if warnings else "All selected RAGAS metrics returned valid scores."
            ),
            "metric_errors": [],
            "metric_error_details": {},
            "metric_warnings": warnings,
            "metric_diagnostics": metric_diagnostics,
            "evaluation_duration_seconds": round(total_duration, 3),
            "evaluated_metrics": attempted_metrics,
            "metrics_not_run": not_run,
            **outputs,
        }

    def _make_metric(self, name: str, metric_type, judge):
        if name == "answer_coverage":
            # RAGAS rubric score is ordinal (1..5), not a percentage. This
            # rubric measures requested-part coverage; Faithfulness separately
            # measures whether factual claims are supported.
            rubrics = {
                "score1_description": (
                    "Gives no substantive answer or merely repeats the request."
                ),
                "score2_description": (
                    "Answers a small part and leaves several explicit requests unanswered."
                ),
                "score3_description": (
                    "Addresses the main request but misses an important part, comparison, "
                    "qualification, or uncertainty."
                ),
                "score4_description": (
                    "Directly answers all major requests; only a minor requested detail is missing."
                ),
                "score5_description": (
                    "Substantively answers every explicit request and constraint. Repeated headings, "
                    "keyword overlap, source lists, or relevant quotes without explaining what they "
                    "establish do not count as coverage. A quote counts when it directly answers "
                    "the request. Do not score factual support; Faithfulness does that."
                ),
            }
            return metric_type(llm=judge, rubrics=rubrics, with_reference=False)
        if name == "context_relevance":
            # RAGAS 0.4.3 ContextRelevance does not accept max_retries in its
            # constructor. It performs its two relevance-judge calls internally.
            return metric_type(llm=judge)
        return metric_type(llm=judge)

    def _metric_output_limit(self, name: str) -> int:
        # These caps follow the RAGAS 0.4.3 output schemas: context relevance
        # returns one integer rating; answer coverage returns one rubric rating.
        # Faithfulness returns a list of claims and per-claim
        # rationales, so it retains the full configured evaluation token ceiling.
        if name == "context_relevance":
            return min(self.max_output_tokens, 512)
        if name == "answer_coverage":
            return min(self.max_output_tokens, 768)
        return self.max_output_tokens

    @staticmethod
    def _set_judge_output_limit(judge, token_limit: int) -> None:
        # The Gemini OpenAI-compatible chat endpoint uses `max_tokens`.
        arguments = getattr(judge, "model_args", None)
        if isinstance(arguments, dict):
            arguments.pop("max_completion_tokens", None)
            arguments["max_tokens"] = int(token_limit)

    @staticmethod
    def _is_incomplete_output(exc: Exception) -> bool:
        return any(
            "llmdidnotfinishexception" in type(candidate).__name__.lower()
            or "generation was not completed" in str(candidate).lower()
            for candidate in RagasEvaluator._exception_chain(exc)
        )

    @classmethod
    def _is_rate_limit(cls, exc: Exception) -> bool:
        message = " ".join(str(item).lower() for item in cls._exception_chain(exc))
        return cls._http_status(exc) == 429 or any(
            marker in message for marker in ("rate limit", "rate_limit", "too many requests")
        )

    @classmethod
    def _short_rate_limit_wait(cls, exc: Exception) -> float | None:
        """Retry only short-window 429s; never sleep through a daily quota reset."""
        if not cls._is_rate_limit(exc):
            return None
        message = " ".join(str(item).lower() for item in cls._exception_chain(exc))
        if any(marker in message for marker in ("tokens per day", "token per day", "tpd")):
            return None
        delay = cls._retry_after_seconds(exc)
        if delay is None or delay <= 0 or delay > 10:
            return None
        return delay

    @classmethod
    def _short_transient_server_wait(cls, exc: Exception) -> float | None:
        """Return a bounded retry delay for transient Gemini/provider 5xx errors."""
        if cls._http_status(exc) not in {500, 502, 503, 504}:
            return None
        delay = cls._retry_after_seconds(exc)
        if delay is not None:
            # Do not hold a query open for a long server-directed cooldown.
            if delay > 8:
                return None
            return max(0.25, delay)
        return 2.0

    @classmethod
    def _safe_error(cls, exc: Exception) -> str:
        message = " ".join(str(candidate).lower() for candidate in cls._exception_chain(exc))
        if RagasEvaluator._is_incomplete_output(exc):
            return (
                "The RAGAS judge response ended before its required structured output was complete. "
                "This metric was not scored."
            )
        if (
            cls._http_status(exc) == 429
            or "429" in message
            or "rate limit" in message
            or "rate_limit" in message
            or "quota" in message
        ):
            if "tokens per day" in message or "token per day" in message or "tpd" in message:
                detail = "The Gemini judge token quota was reached; no score was reported."
            else:
                detail = "The Gemini judge API rate-limited this metric; no score was reported."
            retry_after = cls._retry_after_seconds(exc)
            if retry_after is not None:
                detail += f" Retry after about {cls._format_duration(retry_after)}."
            return detail
        status = cls._http_status(exc)
        if status in {500, 502, 503, 504}:
            return (
                f"The Gemini judge returned HTTP {status}; the individual request retry did not recover it. "
                "The whole metric was not restarted, and no score was reported."
            )
        if "timeout" in message or "timed out" in message:
            return "The RAGAS judge timed out; no score was reported."
        if any(term in message for term in ("instructor", "adapter", "messages", "patch")):
            return (
                "RAGAS could not initialize or use its structured-output adapter; "
                "no score was reported. See the server log for details."
            )
        return "RAGAS could not complete this metric; no score was reported. See the server log for details."

    @staticmethod
    def _http_status(exc: Exception | None) -> int | None:
        for candidate in RagasEvaluator._exception_chain(exc):
            status = getattr(candidate, "status_code", None)
            if status is None:
                response = getattr(candidate, "response", None)
                status = getattr(response, "status_code", None)
            try:
                if status is not None:
                    return int(status)
            except (TypeError, ValueError):
                continue
        # Instructor may wrap an OpenAI/Gemini status in its message while
        # exposing neither `status_code` nor `response` on the wrapper itself.
        for candidate in RagasEvaluator._exception_chain(exc):
            match = re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?\s+|error\s+code:\s*|status(?:_code)?\s*[:=]\s*)([1-5]\d{2})",
                str(candidate),
                re.IGNORECASE,
            )
            if match:
                return int(match.group(1))
        return None

    @classmethod
    def _retry_after_seconds(cls, exc: Exception | None) -> float | None:
        if exc is None:
            return None
        candidates = cls._exception_chain(exc)
        for candidate in candidates:
            response = getattr(candidate, "response", None)
            headers = getattr(response, "headers", {}) or {}
            raw = headers.get("retry-after") or headers.get("x-ratelimit-reset-tokens")
            if raw:
                try:
                    return max(0.0, float(raw))
                except (TypeError, ValueError):
                    parsed = cls._duration_seconds(str(raw))
                    if parsed is not None:
                        return parsed
        for candidate in candidates:
            match = re.search(
                r"try again in\s+((?:\d+h)?(?:\d+m)?(?:\d+(?:\.\d+)?s)?)",
                str(candidate),
                re.IGNORECASE,
            )
            if match:
                parsed = cls._duration_seconds(match.group(1))
                if parsed is not None:
                    return parsed
        return None

    @staticmethod
    def _exception_chain(exc: Exception | None) -> list[Exception]:
        """Walk wrapped Instructor/OpenAI errors without logging their contents."""
        pending = [exc] if exc is not None else []
        seen: set[int] = set()
        result: list[Exception] = []
        while pending:
            current = pending.pop(0)
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))
            result.append(current)
            for nested in (
                getattr(current, "last_exception", None),
                getattr(current, "__cause__", None),
                getattr(current, "__context__", None),
            ):
                if isinstance(nested, Exception) and id(nested) not in seen:
                    pending.append(nested)
        return result

    @staticmethod
    def _duration_seconds(value: str) -> float | None:
        parts = re.findall(r"(\d+(?:\.\d+)?)(h|m|s)", value.lower())
        if not parts:
            return None
        factors = {"h": 3600.0, "m": 60.0, "s": 1.0}
        return sum(float(amount) * factors[unit] for amount, unit in parts)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total = int(round(seconds))
        minutes, remainder = divmod(total, 60)
        return f"{minutes} min {remainder} sec" if minutes else f"{remainder} sec"

    @staticmethod
    def _redact(value: str) -> str:
        return re.sub(
            r"(?i)(api[_ -]?key|authorization|bearer)\s*[:=]\s*\S+",
            r"\1=[REDACTED]",
            value,
        )

    @staticmethod
    def _score(value: Any) -> float | None:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            return None
        return score

    @staticmethod
    def _rubric_score(value: Any) -> float | None:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score) or score not in {1, 2, 3, 4, 5}:
            return None
        return score
