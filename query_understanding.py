"""Open-ended, local query planning for industrial record questions.

The query planner uses an instruction-following model, not a fixed intent
taxonomy. The provider is lazy and replaceable so planning can be tested with
deterministic mocks without loading a checkpoint.
"""
from __future__ import annotations

import json
import importlib
import logging
import os
import re
import threading
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

try:
    from graph_schema import ALL_RELATION_TYPES
except ImportError:
    from .graph_schema import ALL_RELATION_TYPES

logger = logging.getLogger(__name__)


class OpenModel(BaseModel):
    """Allow model-defined vocabulary while validating the structural contract."""
    model_config = {"extra": "ignore"}


class Operation(OpenModel):
    operation_description: str
    target_entities: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    requested_output: str = ""
    source_span: str = ""


class EntityReference(OpenModel):
    original_mention: str
    resolved_entity_id: str | None = None
    entity_type: str = "unknown"
    source_span: str = ""
    resolution_status: str = "unresolved"


class TemporalConstraint(OpenModel):
    original_date_expression: str
    normalized_start: str | None = None
    normalized_end: str | None = None
    temporal_role: str = "unspecified"
    associated_entity: str | None = None
    associated_event: str | None = None
    source_span: str = ""


class EventReference(OpenModel):
    event_description: str
    associated_entities: list[str] = Field(default_factory=list)
    associated_temporal_constraints: list[str] = Field(default_factory=list)
    source_span: str = ""
    resolution_status: str = "unresolved"


class InformationRequirement(OpenModel):
    requirement_id: str
    requirement_description: str
    specific_question_to_answer: str
    associated_entities: list[str] = Field(default_factory=list)
    associated_events: list[str] = Field(default_factory=list)
    associated_temporal_constraints: list[str] = Field(default_factory=list)
    evidence_expectation: str = ""
    relevant_relationships: list[str] = Field(default_factory=list)
    required_or_optional: str = "required"


class ComparisonRequirement(OpenModel):
    comparison_targets: list[str] = Field(default_factory=list)
    comparison_dimensions: list[str] = Field(default_factory=list)


class AnswerConstraints(OpenModel):
    required_information: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    negations: list[str] = Field(default_factory=list)
    uncertainty_requirements: list[str] = Field(default_factory=list)


class QueryAmbiguity(OpenModel):
    description: str
    affected_fields: list[str] = Field(default_factory=list)


class QueryPlan(OpenModel):
    original_query: str
    operations: list[Operation] = Field(default_factory=list)
    entities: list[EntityReference] = Field(default_factory=list)
    temporal_constraints: list[TemporalConstraint] = Field(default_factory=list)
    event_references: list[EventReference] = Field(default_factory=list)
    information_requirements: list[InformationRequirement] = Field(default_factory=list)
    comparison_requirements: list[ComparisonRequirement] = Field(default_factory=list)
    answer_constraints: AnswerConstraints = Field(default_factory=AnswerConstraints)
    ambiguities: list[QueryAmbiguity] = Field(default_factory=list)


class QueryPlanProvider(Protocol):
    def generate_plan(self, question: str) -> dict[str, Any] | str: ...


class LocalInstructionProvider:
    """Transformers-backed local provider; loads only a cached checkpoint."""
    def __init__(
        self,
        model_id: str,
        *,
        device: str,
        max_new_tokens: int,
        max_generation_seconds: float,
    ):
        if not str(model_id).strip():
            raise ValueError("query_understanding.model must be a non-empty string")
        self.requested_device = device
        self.model_id = str(model_id).strip()
        self.device = device
        self.max_new_tokens = max(128, int(max_new_tokens))
        self.max_generation_seconds = max(1.0, float(max_generation_seconds))
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self.loaded_checkpoint = None
        self.checkpoint_revision = None
        self.precision = None
        self.load_duration_seconds = None
        self.last_generation_diagnostics: dict[str, Any] = {}
        self.allowed_relationship_types = sorted(ALL_RELATION_TYPES)

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        import torch

        started = time.perf_counter()
        requested = str(self.requested_device).casefold()
        if requested == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
            logger.warning(
                "Local query model requested %s but this PyTorch build has no CUDA; falling back to CPU",
                requested,
            )
        else:
            self.device = requested

        config = AutoConfig.from_pretrained(
            self.model_id, local_files_only=True, trust_remote_code=False
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, local_files_only=True, trust_remote_code=False
        )
        # Preserve the checkpoint's stored precision. Converting this cached
        # BF16 checkpoint to FP32 on CPU doubles weight memory without helping
        # query-plan quality.
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, local_files_only=True, trust_remote_code=False,
            config=config, dtype="auto",
        ).to(self.device).eval()
        cached_config = None
        try:
            from huggingface_hub import try_to_load_from_cache
            cached_config = try_to_load_from_cache(self.model_id, "config.json")
        except Exception:
            pass
        self.loaded_checkpoint = (
            os.path.dirname(cached_config) if isinstance(cached_config, str)
            else str(getattr(self._model.config, "_name_or_path", self.model_id))
        )
        self.checkpoint_revision = getattr(config, "_commit_hash", None)
        self.precision = str(next(self._model.parameters()).dtype)
        self.load_duration_seconds = time.perf_counter() - started
        logger.info(
            "local_query_model_loaded %s",
            json.dumps({
                "model_id": self.model_id, "checkpoint": self.loaded_checkpoint,
                "checkpoint_revision": self.checkpoint_revision,
                "requested_device": self.requested_device, "device": self.device,
                "precision": self.precision,
                "parameter_count": sum(parameter.numel() for parameter in self._model.parameters()),
                "load_duration_seconds": round(self.load_duration_seconds, 3),
            }, ensure_ascii=False),
        )

    @staticmethod
    def _eos_ids(value) -> set[int]:
        if value is None:
            return set()
        return {int(item) for item in value} if isinstance(value, (list, tuple, set)) else {int(value)}

    def _generate_messages(self, messages: list[dict[str, str]], max_new_tokens: int) -> str:
        import torch

        try:
            self._load()
        except Exception as exc:
            self.last_generation_diagnostics = {
                "model_id": self.model_id, "checkpoint": self.loaded_checkpoint or self.model_id,
                "requested_device": self.requested_device, "device": self.device,
                "precision": self.precision, "prompt_tokens": None, "generated_tokens": 0,
                "finish_reason": "model_load_error", "raw_output": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
            logger.exception("local_query_model_load_failed %s", json.dumps(
                self.last_generation_diagnostics, ensure_ascii=False
            ))
            raise
        started = time.perf_counter()
        tokenization_started = time.perf_counter()
        encoded = self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        input_ids = encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]
        attention_mask = None if isinstance(encoded, torch.Tensor) else encoded.get("attention_mask")
        prompt_tokens = int(input_ids.shape[-1])
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        tokenization_seconds = time.perf_counter() - tokenization_started

        generation_started = time.perf_counter()
        try:
            with torch.inference_mode():
                result = self._model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=int(max_new_tokens),
                    max_time=self.max_generation_seconds,
                    do_sample=False,
                    eos_token_id=self._model.generation_config.eos_token_id,
                    pad_token_id=(self._tokenizer.pad_token_id
                                  if self._tokenizer.pad_token_id is not None
                                  else self._model.generation_config.eos_token_id),
                    return_dict_in_generate=True,
                )
        except Exception as exc:
            generation_seconds = time.perf_counter() - generation_started
            self.last_generation_diagnostics = {
                "model_id": self.model_id, "checkpoint": self.loaded_checkpoint,
                "checkpoint_revision": self.checkpoint_revision,
                "requested_device": self.requested_device, "device": self.device,
                "precision": self.precision, "prompt_tokens": prompt_tokens,
                "generated_tokens": 0, "max_new_tokens": int(max_new_tokens),
                "generation_seconds": round(generation_seconds, 3),
                "finish_reason": "generation_error",
                "error": f"{type(exc).__name__}: {exc}",
                "raw_output": "",
            }
            logger.exception("local_query_generation_failed %s", json.dumps(
                self.last_generation_diagnostics, ensure_ascii=False
            ))
            raise
        generation_seconds = time.perf_counter() - generation_started
        sequences = result.sequences
        generated_ids = sequences[0, prompt_tokens:]
        generated_token_count = int(generated_ids.shape[-1])
        raw_output = self._tokenizer.decode(generated_ids, skip_special_tokens=False)
        parseable_output = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        eos_ids = self._eos_ids(self._model.generation_config.eos_token_id)
        emitted_ids = [int(item) for item in generated_ids.detach().cpu().tolist()]
        if emitted_ids and emitted_ids[-1] in eos_ids:
            finish_reason = "eos"
        elif generated_token_count >= int(max_new_tokens):
            finish_reason = "max_new_tokens"
        elif generation_seconds >= self.max_generation_seconds:
            finish_reason = "max_time"
        else:
            finish_reason = "unknown"
        self.last_generation_diagnostics = {
            "model_id": self.model_id,
            "checkpoint": self.loaded_checkpoint,
            "checkpoint_revision": self.checkpoint_revision,
            "requested_device": self.requested_device,
            "device": self.device,
            "precision": self.precision,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_token_count,
            "max_new_tokens": int(max_new_tokens),
            "generation_seconds": round(generation_seconds, 3),
            "tokenization_seconds": round(tokenization_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "finish_reason": finish_reason,
            "eos_token_id": sorted(eos_ids),
            "raw_output": raw_output,
            "parseable_output": parseable_output,
        }
        logger.info("local_query_generation %s", json.dumps(self.last_generation_diagnostics, ensure_ascii=False))
        return parseable_output

    def generate_plan(self, question: str) -> str:
        with self._lock:
            output_shape = (
                '{"operations":[{"description":"string","targets":["string"],"constraints":["string"],'
                '"output":"string","span":"string"}],'
                '"entities":[{"mention":"string","type":"string","resolved_id":null,"span":"string",'
                '"resolution":"unresolved"}],'
                '"dates":[{"text":"exact date text","role":"string or unspecified","entity":null,"event":null,"span":"string"}],'
                '"events":[{"description":"string","entities":["mention"],"dates":["exact date text"],'
                '"span":"string","resolution":"unresolved"}],'
                '"requirements":[{"id":"r1","description":"string","question":"specific question",'
                '"entities":[],"events":[],"dates":[],"evidence":"needed source",'
                '"relationships":[],"required":"required or optional"}],'
                '"comparisons":[{"targets":[],"dimensions":[]}],"required_info":[],"exclusions":[],'
                '"negations":[],"uncertainties":[],"ambiguities":[]}'
            )
            prompt = [
                {"role": "system", "content": (
                    "Return exactly one valid JSON object and no markdown. Match this schema and types: "
                    + output_shape
                    + "\nFill it from the user's actual question; the strings above describe types, not values. "
                    "Use open-vocabulary operations and generate specific answer requirements. For a non-empty "
                    "question, operations and requirements must not be empty. All span values are strings; "
                    "all plural values are arrays. Copy date text exactly and never add an unstated year. "
                    "Preserve each date's role and only explicit entity/event links. Do not invent facts or links. "
                    "Preserve negation, exclusions, uncertainty, and ambiguity. There is no item-count limit. "
                    "Use only these graph relationship types when clearly relevant: "
                    + ", ".join(self.allowed_relationship_types)
                    + ". Return [] when no relationship applies."
                )},
                {"role": "user", "content": question},
            ]
            return self._generate_messages(prompt, self.max_new_tokens)

    def assess_coverage(self, plan: dict[str, Any], passages: list[dict[str, str]]) -> str:
        """Judge requirement support against source excerpts without a score cutoff."""
        with self._lock:
            prompt = [
                {"role": "system", "content": (
                    "For every supplied information requirement, decide whether at least one "
                    "supplied source passage directly supports an answer. Do not infer support "
                    "from filenames or retrieval rank. Return only JSON: {requirements:[{"
                    "requirement_id:string,supported:boolean,evidence_ids:[string],reason:string}]}. "
                    "Use supported=false when evidence is absent, ambiguous, or only indirectly related."
                )},
                {"role": "user", "content": json.dumps({
                    "requirements": plan.get("information_requirements", []),
                    "passages": passages,
                }, ensure_ascii=False)},
            ]
            return self._generate_messages(prompt, 350)


def create_query_plan_provider(config: dict[str, Any]) -> QueryPlanProvider:
    """Build a local provider from configuration or a local extension class.

    A custom provider class must implement ``generate_plan`` and may implement
    ``assess_coverage``. This keeps the planner contract independent from any
    one local model runtime.
    """
    provider_class = str(config.get("provider_class", "")).strip()
    if provider_class:
        module_name, separator, class_name = provider_class.partition(":")
        if not separator or not module_name or not class_name:
            raise ValueError("provider_class must use the form 'python.module:ClassName'")
        provider_type = getattr(importlib.import_module(module_name), class_name)
        options = config.get("provider_options", {}) or {}
        if not isinstance(options, dict):
            raise TypeError("provider_options must be a mapping")
        provider = provider_type(**options)
        if not callable(getattr(provider, "generate_plan", None)):
            raise TypeError("Configured query provider must implement generate_plan(question)")
        return provider

    provider_name = str(config["provider"]).casefold()
    if provider_name not in {"transformers_local", "transformers"}:
        raise ValueError(f"Unsupported local query provider: {provider_name}")
    return LocalInstructionProvider(
        model_id=str(config["model"]),
        device=str(config["device"]),
        max_new_tokens=int(config["max_new_tokens"]),
        max_generation_seconds=float(config["max_generation_seconds"]),
    )


class QueryPlanner:
    def __init__(self, provider: QueryPlanProvider):
        self.provider = provider

    @staticmethod
    def _payload(raw: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        text = str(raw).strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            for position, character in enumerate(text):
                if character != "{":
                    continue
                try:
                    payload, _ = decoder.raw_decode(text[position:])
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    return payload
            raise ValueError("Local query model did not return a JSON object")

    def plan(self, question: str) -> tuple[QueryPlan | None, float, str]:
        started = time.perf_counter()
        try:
            payload = self._payload(self.provider.generate_plan(question))
            if "information_requirements" not in payload and "requirements" in payload:
                def _items(value):
                    return value if isinstance(value, list) else []

                def _text(value):
                    return value if isinstance(value, str) else ""

                def _operation(item):
                    if isinstance(item, str):
                        return {"operation_description": item}
                    item = dict(item)
                    return {
                        "operation_description": _text(item.get(
                            "operation_description", item.get("description", item.get("operation", ""))
                        )),
                        "target_entities": item.get("target_entities", item.get("targets", [])),
                        "constraints": item.get("constraints", []),
                        "requested_output": _text(item.get("requested_output", item.get("output", ""))),
                        "source_span": _text(item.get("source_span", item.get("span", ""))),
                    }

                def _entity(item):
                    if isinstance(item, str):
                        return {"original_mention": item}
                    item = dict(item)
                    return {
                        "original_mention": item.get("original_mention", item.get("mention", "")),
                        "resolved_entity_id": item.get("resolved_entity_id", item.get("resolved_id")),
                        "entity_type": _text(item.get("entity_type", item.get("type", "unknown"))) or "unknown",
                        "source_span": _text(item.get("source_span", item.get("span", ""))),
                        "resolution_status": _text(item.get("resolution_status", item.get("resolution", "unresolved"))) or "unresolved",
                    }

                def _date(item):
                    if isinstance(item, str):
                        return {"original_date_expression": item}
                    item = dict(item)
                    date_text = item.get("original_date_expression", item.get("text", ""))
                    return {
                        "original_date_expression": date_text,
                        "normalized_start": item.get("normalized_start"),
                        "normalized_end": item.get("normalized_end"),
                        "temporal_role": _text(item.get("temporal_role", item.get("role", "unspecified"))) or "unspecified",
                        "associated_entity": item.get("associated_entity", item.get("entity")),
                        "associated_event": item.get("associated_event", item.get("event")),
                        "source_span": _text(item.get("source_span", item.get("span", date_text))),
                    }

                def _event(item):
                    if isinstance(item, str):
                        return {"event_description": item}
                    item = dict(item)
                    dates = item.get("associated_temporal_constraints", item.get("dates", []))
                    if isinstance(dates, str):
                        dates = [dates]
                    return {
                        "event_description": _text(item.get("event_description", item.get("description", ""))),
                        "associated_entities": item.get("associated_entities", item.get("entities", [])),
                        "associated_temporal_constraints": dates,
                        "source_span": _text(item.get("source_span", item.get("span", ""))),
                        "resolution_status": _text(item.get("resolution_status", item.get("resolution", "unresolved"))) or "unresolved",
                    }

                def _requirement(item, index):
                    item = dict(item)
                    required = item.get("required_or_optional", item.get("required", "required"))
                    if isinstance(required, bool):
                        required = "required" if required else "optional"
                    return {
                        "requirement_id": str(item.get("requirement_id", item.get("id", f"req_{index + 1}"))),
                        "requirement_description": item.get("requirement_description", item.get("description", item.get("question", ""))),
                        "specific_question_to_answer": item.get("specific_question_to_answer", item.get("question", "")),
                        "associated_entities": item.get("associated_entities", item.get("entities", [])),
                        "associated_events": item.get("associated_events", item.get("events", [])),
                        "associated_temporal_constraints": item.get("associated_temporal_constraints", item.get("dates", [])),
                        "evidence_expectation": item.get("evidence_expectation", item.get("evidence", "")),
                        "relevant_relationships": item.get("relevant_relationships", item.get("relationships", [])),
                        "required_or_optional": required,
                    }

                comparisons = []
                for item in _items(payload.get("comparisons", payload.get("comparison_requirements", []))):
                    if isinstance(item, dict):
                        comparisons.append({
                            "comparison_targets": item.get("comparison_targets", item.get("targets", [])),
                            "comparison_dimensions": item.get("comparison_dimensions", item.get("dimensions", [])),
                        })
                payload = {
                    "operations": [_operation(item) for item in _items(payload.get("operations", []))],
                    "entities": [_entity(item) for item in _items(payload.get("entities", []))],
                    "temporal_constraints": [_date(item) for item in _items(payload.get("dates", []))],
                    "event_references": [_event(item) for item in _items(payload.get("events", []))],
                    "information_requirements": [
                        _requirement(item, index)
                        for index, item in enumerate(_items(payload.get("requirements", [])))
                        if isinstance(item, dict)
                    ],
                    "comparison_requirements": comparisons,
                    "answer_constraints": {
                        "required_information": payload.get("required_information", payload.get("required_info", [])),
                        "negations": payload.get("negations", []),
                        "exclusions": payload.get("exclusions", []),
                        "uncertainty_requirements": payload.get("uncertainty_requirements", payload.get("uncertainties", [])),
                    },
                    "ambiguities": [
                        {"description": item, "affected_fields": []}
                        if isinstance(item, str) else item
                        for item in _items(payload.get("ambiguities", []))
                    ],
                }
            payload["original_query"] = question
            plan = QueryPlan.model_validate(payload)
            if question and (not plan.operations or not plan.information_requirements):
                raise ValueError("Local model returned an empty operation/requirement plan")
            logger.info("query_plan_validated %s", json.dumps({
                "status": "ok", "plan": plan.model_dump(mode="json")
            }, ensure_ascii=False))
            return plan, time.perf_counter() - started, "ok"
        except (ValueError, ValidationError, TypeError, RuntimeError) as exc:
            logger.error("Local query planning failed: %s; inference=%s", exc, json.dumps(
                getattr(self.provider, "last_generation_diagnostics", {}), ensure_ascii=False
            ))
            return None, time.perf_counter() - started, f"unavailable: {type(exc).__name__}: {exc}"
        except Exception as exc:
            logger.exception("Unexpected local query-planning failure")
            return None, time.perf_counter() - started, f"error: {type(exc).__name__}: {exc}"

    def assess_coverage(self, plan: dict[str, Any], passages: list[dict[str, str]]) -> dict[str, Any]:
        requirements = plan.get("information_requirements", [])
        if not requirements:
            return {"status": "no_requirements", "requirements": []}
        assessor = getattr(self.provider, "assess_coverage", None)
        if assessor is None:
            return {"status": "unavailable", "requirements": [],
                    "error": "Configured local provider has no coverage assessor"}
        try:
            raw = assessor(plan, passages)
            payload = self._payload(raw)
            by_id = {str(item.get("requirement_id")): item
                     for item in payload.get("requirements", []) if isinstance(item, dict)}
            passage_ids = {item.get("evidence_id") for item in passages}
            results = []
            for requirement in requirements:
                req_id = str(requirement.get("requirement_id", ""))
                item = by_id.get(req_id)
                if not item or not isinstance(item.get("supported"), bool):
                    results.append({"requirement_id": req_id, "supported": None,
                                    "evidence_ids": [], "reason": "coverage judgment missing"})
                    continue
                evidence_ids = [str(eid) for eid in item.get("evidence_ids", [])
                                if str(eid) in passage_ids]
                supported = bool(item["supported"] and evidence_ids)
                results.append({
                    "requirement_id": req_id, "supported": supported,
                    "evidence_ids": evidence_ids,
                    "reason": str(item.get("reason", "")),
                })
            return {"status": "ok", "requirements": results}
        except Exception as exc:
            logger.warning("Local evidence-coverage assessment failed: %s", exc)
            return {"status": "error", "requirements": [],
                    "error": f"{type(exc).__name__}: {exc}"}
