"""Strict YAML configuration reader with paths anchored to the application."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


_REQUIRED_SECTION_KEYS = {
    "models": {
        "answer", "evidence_review", "embedding", "embedding_device",
        "embedding_max_seq_length", "embedding_batch_size", "reranker",
        "reranker_device", "reranker_max_length", "reranker_batch_size",
        "entity_extraction",
    },
    "retrieval": {
        "fetch_k", "candidate_fetch_multiplier", "candidate_k", "per_plan_candidate_k",
        "top_k", "rrf_k", "bm25_k", "aspect_queries_enabled", "aspect_query_max",
        "graph_seed_entities", "graph_max_seed_terms", "graph_max_semantic_seed_attempts",
        "graph_paths", "graph_max_hops", "graph_path_fetch_multiplier",
        "graph_supporting_chunks", "graph_supporting_fetch_multiplier",
        "supplemental_candidate_k", "supplemental_global_unique_limit",
        "answer_review_supplemental_reserve", "coverage_keep_fraction",
    },
    "generation": {
        "answer_mode", "max_output_tokens", "model_max_retries", "max_context_chunks",
        "max_context_tokens", "prompt_max_chars_per_chunk", "debug_documents_per_stage",
        "evidence_fallback_max_sources", "evidence_fallback_max_chars_per_source",
        "fast_mode_max_excerpts",
        "evidence_review_all_claims", "grounding_validation_enabled",
        "answer_validation_retry_enabled", "answer_validation_retry_max_attempts",
        "answer_format_retry_max_attempts", "answer_retry_max_output_tokens",
        "evidence_review_max_output_tokens", "evidence_review_retry_max_output_tokens",
        "evidence_review_batch_size", "evidence_review_retry_attempts",
    },
    "relationship_extraction": {
        "max_output_tokens", "max_retries", "request_timeout_seconds",
        "retry_attempts", "retry_delay_seconds",
    },
    "ingestion": {
        "chunk_size", "chunk_overlap", "url_timeout_seconds", "file_workers",
        "url_workers", "relationship_workers", "neo4j_write_batch_size",
    },
    "evaluation": {
        "enabled", "request_timeout_seconds", "metric_timeout_seconds",
        "total_timeout_seconds", "provider", "model", "base_url",
        "faithfulness_retry_threshold", "answer_coverage_retry_threshold",
        "context_relevance_retry_threshold", "max_supervisor_retries",
        "worker_count", "provider_retry_attempts", "provider_retry_delay_seconds",
        "max_output_tokens",
    },
    "query_understanding": {
        "enabled", "provider", "model", "device", "max_new_tokens",
        "max_generation_seconds",
    },
}


_POSITIVE_INTEGER_SETTINGS = {
    "generation.max_output_tokens",
    "generation.answer_retry_max_output_tokens",
    "generation.evidence_review_max_output_tokens",
    "generation.evidence_review_retry_max_output_tokens",
    "generation.evidence_review_batch_size",
    "generation.max_context_chunks",
    "generation.max_context_tokens",
    "generation.prompt_max_chars_per_chunk",
    "generation.debug_documents_per_stage",
    "generation.evidence_fallback_max_sources",
    "generation.fast_mode_max_excerpts",
    "relationship_extraction.max_output_tokens",
    "retrieval.aspect_query_max", "retrieval.fetch_k", "retrieval.candidate_fetch_multiplier",
    "retrieval.candidate_k", "retrieval.per_plan_candidate_k",
    "retrieval.top_k", "retrieval.rrf_k", "retrieval.bm25_k",
    "retrieval.graph_seed_entities", "retrieval.graph_max_seed_terms",
    "retrieval.graph_paths", "retrieval.graph_max_hops",
    "retrieval.graph_path_fetch_multiplier", "retrieval.graph_supporting_chunks",
    "retrieval.graph_supporting_fetch_multiplier", "retrieval.supplemental_candidate_k",
    "retrieval.supplemental_global_unique_limit",
    "ingestion.file_workers", "ingestion.url_workers",
    "ingestion.relationship_workers", "ingestion.neo4j_write_batch_size",
    "ingestion.chunk_size", "ingestion.url_timeout_seconds",
    "relationship_extraction.max_output_tokens",
    "relationship_extraction.request_timeout_seconds",
    "models.embedding_max_seq_length", "models.embedding_batch_size",
    "models.reranker_max_length", "models.reranker_batch_size",
    "evaluation.worker_count", "query_understanding.max_new_tokens",
}

_NON_NEGATIVE_INTEGER_SETTINGS = {
    "generation.model_max_retries",
    "generation.answer_validation_retry_max_attempts",
    "generation.answer_format_retry_max_attempts",
    "generation.evidence_review_retry_attempts",
    "relationship_extraction.max_retries",
    "relationship_extraction.retry_attempts",
    "ingestion.chunk_overlap",
    "evaluation.max_supervisor_retries",
    "evaluation.provider_retry_attempts",
}


def validate_application_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate values that control model construction and retrieval/evaluation."""
    if not isinstance(config, dict):
        raise TypeError("application.yaml must contain a mapping")
    for section_name in ("models", "generation", "relationship_extraction", "retrieval",
                         "query_understanding", "evaluation", "ingestion"):
        section = config.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(f"application.yaml.{section_name} must be a mapping")
        missing = sorted(_REQUIRED_SECTION_KEYS[section_name] - section.keys())
        if missing:
            raise ValueError(
                f"application.yaml.{section_name} is missing required setting(s): "
                + ", ".join(missing)
            )
    for key in ("collection_name", "persist_directory", "prompts_file"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"application.yaml.{key} must be a non-empty string")

    models = config["models"]
    for key in ("answer", "evidence_review", "embedding", "reranker", "entity_extraction"):
        value = models.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"application.yaml.models.{key} must be a non-empty string")
    if models.get("embedding") != "BAAI/bge-m3":
        raise ValueError("application.yaml.models.embedding must be BAAI/bge-m3")
    if models.get("reranker") != "BAAI/bge-reranker-v2-m3":
        raise ValueError("application.yaml.models.reranker must be BAAI/bge-reranker-v2-m3")
    for key in ("embedding_device", "reranker_device"):
        if not isinstance(models.get(key), str) or not models[key].strip():
            raise ValueError(f"application.yaml.models.{key} must be a non-empty string")

    for dotted_key in _POSITIVE_INTEGER_SETTINGS:
        section_name, key = dotted_key.split(".", 1)
        value = config[section_name].get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"application.yaml.{dotted_key} must be a positive integer")
    for dotted_key in _NON_NEGATIVE_INTEGER_SETTINGS:
        section_name, key = dotted_key.split(".", 1)
        value = config[section_name].get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"application.yaml.{dotted_key} must be a non-negative integer")
    generation = config["generation"]
    answer_mode = str(generation.get("answer_mode", "normal")).strip().casefold()
    if answer_mode not in {"normal", "extractive_fast"}:
        raise ValueError(
            "application.yaml.generation.answer_mode must be 'normal' or 'extractive_fast'"
        )
    if generation["answer_retry_max_output_tokens"] < generation["max_output_tokens"]:
        raise ValueError("generation.answer_retry_max_output_tokens must be >= generation.max_output_tokens")
    if generation["evidence_review_retry_max_output_tokens"] < generation["evidence_review_max_output_tokens"]:
        raise ValueError("generation.evidence_review_retry_max_output_tokens must be >= generation.evidence_review_max_output_tokens")
    if generation["evidence_review_max_output_tokens"] < 256:
        raise ValueError("generation.evidence_review_max_output_tokens must be >= 256")
    if generation["max_output_tokens"] < 128:
        raise ValueError("generation.max_output_tokens must be >= 128")
    if config["relationship_extraction"]["max_output_tokens"] < 256:
        raise ValueError("relationship_extraction.max_output_tokens must be >= 256")
    relationship_retry_delay = config["relationship_extraction"]["retry_delay_seconds"]
    if isinstance(relationship_retry_delay, bool) or not isinstance(relationship_retry_delay, (int, float)) or not 0 <= relationship_retry_delay <= 10:
        raise ValueError("relationship_extraction.retry_delay_seconds must be between 0 and 10")
    if generation["max_context_tokens"] < 512:
        raise ValueError("generation.max_context_tokens must be >= 512")
    if generation["prompt_max_chars_per_chunk"] < 200:
        raise ValueError("generation.prompt_max_chars_per_chunk must be >= 200")
    if generation["evidence_fallback_max_chars_per_source"] < 120:
        raise ValueError("generation.evidence_fallback_max_chars_per_source must be >= 120")
    if generation["evidence_review_batch_size"] > 8:
        raise ValueError("generation.evidence_review_batch_size must be <= 8")
    if generation["answer_validation_retry_max_attempts"] > 2:
        raise ValueError("generation.answer_validation_retry_max_attempts must be <= 2")
    if generation["answer_format_retry_max_attempts"] > 2:
        raise ValueError("generation.answer_format_retry_max_attempts must be <= 2")
    if generation["model_max_retries"] > 10:
        raise ValueError("generation.model_max_retries must be <= 10")
    retries = generation.get("evidence_review_retry_attempts")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 2:
        raise ValueError("generation.evidence_review_retry_attempts must be an integer from 0 to 2")
    if not isinstance(generation.get("evidence_review_all_claims"), bool):
        raise ValueError("generation.evidence_review_all_claims must be a boolean")
    if not isinstance(generation.get("answer_validation_retry_enabled"), bool):
        raise ValueError("generation.answer_validation_retry_enabled must be a boolean")
    if not isinstance(generation.get("grounding_validation_enabled"), bool):
        raise ValueError("generation.grounding_validation_enabled must be a boolean")
    if config["retrieval"]["top_k"] > config["retrieval"]["candidate_k"]:
        raise ValueError("retrieval.top_k must not exceed retrieval.candidate_k")
    if config["retrieval"]["per_plan_candidate_k"] > config["retrieval"]["candidate_k"]:
        raise ValueError("retrieval.per_plan_candidate_k must not exceed retrieval.candidate_k")
    if config["retrieval"]["fetch_k"] < config["retrieval"]["candidate_k"]:
        raise ValueError("retrieval.fetch_k must be >= retrieval.candidate_k")
    keep_fraction = config["retrieval"].get("coverage_keep_fraction")
    if isinstance(keep_fraction, bool) or not isinstance(keep_fraction, (int, float)) or not 0 < keep_fraction <= 1:
        raise ValueError("retrieval.coverage_keep_fraction must be greater than 0 and <= 1")
    for key in ("graph_max_semantic_seed_attempts", "answer_review_supplemental_reserve"):
        value = config["retrieval"].get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"application.yaml.retrieval.{key} must be a non-negative integer")
    for section_name in ("query_understanding", "evaluation"):
        if not isinstance(config[section_name].get("enabled"), bool):
            raise ValueError(f"application.yaml.{section_name}.enabled must be a boolean")
    query_understanding = config["query_understanding"]
    for key in ("provider", "model", "device"):
        value = query_understanding.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"application.yaml.query_understanding.{key} must be a non-empty string")
    if query_understanding["provider"].casefold() not in {"transformers_local", "transformers"}:
        raise ValueError("query_understanding.provider must be 'transformers_local' or 'transformers'")
    generation_seconds = query_understanding.get("max_generation_seconds")
    if isinstance(generation_seconds, bool) or not isinstance(generation_seconds, (int, float)) or generation_seconds < 1:
        raise ValueError("query_understanding.max_generation_seconds must be >= 1")
    if query_understanding["max_new_tokens"] < 128:
        raise ValueError("query_understanding.max_new_tokens must be >= 128")
    if config["ingestion"]["chunk_overlap"] >= config["ingestion"]["chunk_size"]:
        raise ValueError("ingestion.chunk_overlap must be less than ingestion.chunk_size")
    if not isinstance(config["retrieval"].get("aspect_queries_enabled"), bool):
        raise ValueError("retrieval.aspect_queries_enabled must be a boolean")
    if config["retrieval"].get("aspect_query_max", 0) > 12:
        raise ValueError("retrieval.aspect_query_max must be <= 12")
    retrieval = config["retrieval"]
    if retrieval["graph_seed_entities"] > 10 or retrieval["graph_max_seed_terms"] > 30:
        raise ValueError("Graph retrieval seed limits exceed their supported maximum")
    if retrieval["graph_paths"] > 50 or retrieval["graph_supporting_chunks"] > 50:
        raise ValueError("Graph result limits must be <= 50")
    if retrieval["graph_max_hops"] > 5:
        raise ValueError("retrieval.graph_max_hops must be <= 5")
    if retrieval["graph_path_fetch_multiplier"] > 4 or retrieval["graph_supporting_fetch_multiplier"] > 4:
        raise ValueError("Graph fetch multipliers must be <= 4")
    if retrieval["graph_max_semantic_seed_attempts"] > retrieval["graph_max_seed_terms"]:
        raise ValueError("retrieval.graph_max_semantic_seed_attempts must not exceed graph_max_seed_terms")
    if generation["max_context_chunks"] > 12:
        raise ValueError("generation.max_context_chunks must be <= 12")
    if retrieval["answer_review_supplemental_reserve"] > retrieval["supplemental_global_unique_limit"]:
        raise ValueError("retrieval.answer_review_supplemental_reserve must not exceed supplemental_global_unique_limit")
    if retrieval["bm25_k"] < retrieval["top_k"]:
        raise ValueError("retrieval.bm25_k must not be lower than retrieval.top_k")
    if not isinstance(config["evaluation"].get("provider"), str) or config["evaluation"]["provider"] != "gemini_openai_compatible":
        raise ValueError("evaluation.provider must be 'gemini_openai_compatible'")
    evaluation = config["evaluation"]
    for key in (
        "request_timeout_seconds", "metric_timeout_seconds", "total_timeout_seconds",
        "faithfulness_retry_threshold", "answer_coverage_retry_threshold",
        "context_relevance_retry_threshold", "provider_retry_delay_seconds",
    ):
        value = evaluation.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"application.yaml.evaluation.{key} must be numeric")
    if evaluation["request_timeout_seconds"] < 1 or evaluation["request_timeout_seconds"] > 30:
        raise ValueError("evaluation.request_timeout_seconds must be between 1 and 30")
    if evaluation["metric_timeout_seconds"] < 2 or evaluation["metric_timeout_seconds"] > 60:
        raise ValueError("evaluation.metric_timeout_seconds must be between 2 and 60")
    if evaluation["total_timeout_seconds"] < 3 or evaluation["total_timeout_seconds"] > 120:
        raise ValueError("evaluation.total_timeout_seconds must be between 3 and 120")
    if not 0 <= evaluation["provider_retry_delay_seconds"] <= 10:
        raise ValueError("evaluation.provider_retry_delay_seconds must be between 0 and 10")
    if not 0 <= evaluation["faithfulness_retry_threshold"] <= 1:
        raise ValueError("evaluation.faithfulness_retry_threshold must be between 0 and 1")
    if not 1 <= evaluation["answer_coverage_retry_threshold"] <= 5:
        raise ValueError("evaluation.answer_coverage_retry_threshold must be between 1 and 5")
    if not 0 <= evaluation["context_relevance_retry_threshold"] <= 1:
        raise ValueError("evaluation.context_relevance_retry_threshold must be between 0 and 1")
    if evaluation.get("max_output_tokens", 0) < 512:
        raise ValueError("evaluation.max_output_tokens must be >= 512")
    for key in ("model", "base_url"):
        if not isinstance(evaluation.get(key), str) or not evaluation[key].strip():
            raise ValueError(f"application.yaml.evaluation.{key} must be a non-empty string")
    if config["ingestion"]["file_workers"] > 16 or config["ingestion"]["url_workers"] > 16:
        raise ValueError("ingestion file/url worker counts must be <= 16")
    return config


class YamlConfigReader:
    def __init__(self, yaml_file_path: str | Path):
        path = Path(yaml_file_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        self.yaml_file_path = path.resolve()
        self.config = self._load_yaml()

    def _load_yaml(self) -> dict[str, Any]:
        if not self.yaml_file_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {self.yaml_file_path}")
        with self.yaml_file_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Configuration must be a YAML mapping: {self.yaml_file_path}")
        return validate_application_config(data)

    def get_prompt_template(self, template_name: str) -> str:
        templates = self.config.get("prompt_templates", {})
        value = templates.get(template_name) if isinstance(templates, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise KeyError(f"Prompt template {template_name!r} is missing or empty")
        return value

    def get(self, variable_name: str, default=None):
        value: Any = self.config
        for part in str(variable_name).split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


class PromptConfigReader:
    """Load prompt-template YAML without applying application.yaml validation."""

    def __init__(self, yaml_file_path: str | Path):
        path = Path(yaml_file_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        self.yaml_file_path = path.resolve()
        if not self.yaml_file_path.is_file():
            raise FileNotFoundError(f"Prompt configuration not found: {self.yaml_file_path}")
        with self.yaml_file_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Prompt configuration must be a YAML mapping: {self.yaml_file_path}")
        self.config: dict[str, Any] = data

    def get_prompt_template(self, template_name: str) -> str:
        templates = self.config.get("prompt_templates", {})
        value = templates.get(template_name) if isinstance(templates, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise KeyError(f"Prompt template {template_name!r} is missing or empty")
        return value
