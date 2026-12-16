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

from telemetry import log_latency, record_timing, trace_context
from vectorstore_retriever import candidate_identity
import graph_retriever
from query_understanding import (
    QueryPlanner,
    create_query_plan_provider,
)

try:
    from grounding import (
        GROUNDING_VALIDATOR_VERSION,
        build_source_label_map,
        claims_needing_evidence_binding,
        claims_for_evidence_review,
        merge_claim_evidence_bindings,
        document_supports_date_anchor,
        extract_date_anchors,
        extract_identifier_mentions,
        format_date_anchor,
        normalize_unicode_text,
        source_label_for_document,
        temporal_metadata_for_document,
        validate_grounded_claims,
    )
except ImportError:  # Support package-style imports in tests and tooling.
    from .grounding import (
        GROUNDING_VALIDATOR_VERSION,
        build_source_label_map,
        claims_needing_evidence_binding,
        claims_for_evidence_review,
        merge_claim_evidence_bindings,
        document_supports_date_anchor,
        extract_date_anchors,
        extract_identifier_mentions,
        format_date_anchor,
        normalize_unicode_text,
        source_label_for_document,
        temporal_metadata_for_document,
        validate_grounded_claims,
    )

logger = logging.getLogger(__name__)
EVIDENCE_ATOM_SCHEMA_VERSION = "1.3.0"
NORMAL_MODE_PATCH_VERSION = "2026.12.14.4"

# Keep the two user-facing answer modes on explicit, non-overlapping RAGAS
# contracts. Normal scores answer quality with all three metrics; Fast is
# extractive and scores retrieval context relevance only.
_NORMAL_RAGAS_METRICS = ("faithfulness", "answer_coverage", "context_relevance")
_FAST_RAGAS_METRICS = ("context_relevance",)


def _ragas_metric_names_for_mode(fast_mode: bool) -> list[str]:
    return list(_FAST_RAGAS_METRICS if fast_mode else _NORMAL_RAGAS_METRICS)


logger.info(
    "Loaded grounding validator contract version=%s for workflow module=%s",
    GROUNDING_VALIDATOR_VERSION,
    __file__,
)


_DATE_PATTERN = re.compile(
    r"\b(?:"
    r"20\d{2}[-/]\d{1,2}[-/]\d{1,2}|"
    r"\d{1,2}[-/]\d{1,2}[-/]20\d{2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+20\d{2})?|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
    r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s+20\d{2})?"
    r")\b",
    re.IGNORECASE,
)

_COVERAGE_STOP_WORDS = {
    "a",
    "about",
    "after",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "address",
    "aspect",
    "by",
    "does",
    "establish",
    "for",
    "from",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "question",
    "requested",
    "the",
    "their",
    "this",
    "to",
    "what",
    "when",
    "with",
    "without",
}

_COVERAGE_META_TOKENS = {
    "assum",
    "conflict",
    "detail",
    "establish",
    "evid",
    "event",
    "record",
    "reconcil",
    "relat",
    "resolv",
}

_EXPOSITORY_BLOCK_PATTERN = re.compile(
    r"\b(?:corpus|dataset|retrieval)\b|shared identifiers and dates|separate records",
    re.IGNORECASE,
)


_WORKFLOW_FRONTMATTER_RE = re.compile(
    r"\A\s*---\s*\r?\n.*?\r?\n---(?:\s*\r?\n|\Z)", re.S
)


def _source_body_for_prompt(content: str) -> str:
    """Remove a leading YAML frontmatter block before model exposure."""
    value = str(content or "")
    match = _WORKFLOW_FRONTMATTER_RE.match(value)
    return value[match.end() :].strip() if match else value.strip()


def _split_source_evidence_atoms(content: str, max_atom_chars: int = 900) -> list[str]:
    """Return exact contiguous source substrings; never normalize or join text.

    Paragraph boundaries are preferred. Oversized paragraphs are cut at a nearby
    newline or sentence boundary when possible, otherwise at a fixed character
    boundary. Each returned atom remains a literal substring of the original body.
    """
    body = _source_body_for_prompt(content)
    if not body:
        return []
    max_atom_chars = max(100, int(max_atom_chars))
    paragraph_matches = list(re.finditer(r"\S.*?(?=\n[ \t]*\n|\Z)", body, flags=re.S))
    atoms: list[str] = []
    for paragraph_match in paragraph_matches:
        paragraph_start, paragraph_end = paragraph_match.span()
        cursor = paragraph_start
        while cursor < paragraph_end:
            remaining = paragraph_end - cursor
            if remaining <= max_atom_chars:
                piece = body[cursor:paragraph_end].strip()
                if piece:
                    atoms.append(piece)
                break
            hard_end = cursor + max_atom_chars
            # Prefer a natural boundary without changing or reassembling source text.
            window = body[cursor:hard_end]
            candidates = []
            newline = window.rfind("\n")
            if newline >= max_atom_chars // 3:
                candidates.append(cursor + newline + 1)
            sentence_matches = list(re.finditer(r"[.!?](?:[\"'’”)]*)?(?=\s|$)", window))
            if sentence_matches:
                sentence_end = cursor + sentence_matches[-1].end()
                if sentence_end - cursor >= max_atom_chars // 3:
                    candidates.append(sentence_end)
            cut = max(candidates) if candidates else hard_end
            if cut <= cursor:
                cut = hard_end
            piece = body[cursor:cut].strip()
            if piece:
                atoms.append(piece)
            cursor = cut
            while cursor < paragraph_end and body[cursor].isspace():
                cursor += 1
    return atoms


def _build_source_evidence_fallback(
    documents: list[Document],
    *,
    max_sources: int = 6,
    max_chars_per_source: int = 700,
) -> str:
    """Return useful exact source excerpts when answer synthesis cannot be completed.

    This is not a generated conclusion. It skips standalone headings/frontmatter,
    retains the first factual paragraphs, and labels record dates as record dates.
    """
    docs = list(documents or [])
    if not docs:
        return ""
    labels = build_source_label_map(docs)
    sections: list[str] = []
    seen: set[str] = set()
    for document in docs:
        label = source_label_for_document(document, labels)
        key = label.casefold()
        if not label or key in seen:
            continue
        body = _source_body_for_prompt(str(getattr(document, "page_content", "") or ""))
        atoms = _split_source_evidence_atoms(
            body, max_atom_chars=max(250, max_chars_per_source)
        )
        factual_atoms = [
            atom.strip()
            for atom in atoms
            if atom.strip()
            and not all(
                not line.strip() or re.match(r"^#{1,6}\s+", line.strip())
                for line in atom.splitlines()
            )
        ]
        if not factual_atoms:
            continue
        excerpt_parts: list[str] = []
        remaining = max(120, int(max_chars_per_source))
        for atom in factual_atoms:
            if remaining <= 0:
                break
            piece = atom[:remaining].rstrip()
            if piece:
                excerpt_parts.append(piece)
                remaining -= len(piece)
            if remaining > 0:
                remaining -= 2
        excerpt = "\n\n".join(excerpt_parts)
        if not excerpt:
            continue
        clipped = sum(len(part) for part in factual_atoms) > len(excerpt)
        temporal = temporal_metadata_for_document(document)
        details = []
        if temporal.get("document_types"):
            details.append(str(temporal["document_types"][0]))
        if temporal.get("record_dates"):
            details.append(
                "record date " + ", ".join(map(str, temporal["record_dates"]))
            )
        heading = f"**{label}**"
        if details:
            heading += " — " + "; ".join(details)
        if clipped:
            excerpt += (
                "\n[Excerpt shortened; consult the source record for the remainder.]"
            )
        sections.append(heading + "\n\n" + excerpt)
        seen.add(key)
        if len(sections) >= max(1, int(max_sources)):
            break
    if not sections:
        return ""
    return (
        "I could not complete a reliable synthesized answer for this turn. "
        "To preserve the retrieved information, here are exact excerpts from the selected source records. "
        "They are evidence to inspect, not a reconciled conclusion.\n\n"
        + "\n\n---\n\n".join(sections)
    )


def _build_aspect_retrieval_plans(
    question: str,
    requirements: list[dict[str, Any]] | None,
    max_queries: int = 8,
) -> list[dict[str, Any]]:
    """Use model-written requirement questions directly as retrieval subqueries."""
    limit = max(0, min(int(max_queries), 12))
    if limit == 0:
        return []
    plans: list[dict[str, Any]] = []
    seen: set[str] = set()
    for requirement in requirements or []:
        if not isinstance(requirement, dict):
            continue
        if str(requirement.get("required_or_optional", "required")).strip().casefold() == "optional":
            continue
        specific_question = str(requirement.get("specific_question_to_answer") or "").strip()
        if not specific_question:
            continue

        # These associations came from the validated model plan. Append any
        # associated scope the model did not include in its subquestion; do not
        # mine tokens from the original question or rewrite the model's wording.
        associated_scope: list[str] = []
        for key_name in (
            "associated_entities",
            "associated_events",
            "associated_temporal_constraints",
        ):
            values = requirement.get(key_name, [])
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple)):
                continue
            associated_scope.extend(str(value).strip() for value in values if str(value).strip())
        query_parts = [specific_question]
        question_folded = specific_question.casefold()
        query_parts.extend(
            value for value in dict.fromkeys(associated_scope)
            if value.casefold() not in question_folded
        )
        query = " ".join(query_parts).strip()
        key = re.sub(r"\s+", " ", query).casefold()
        if not query or key in seen:
            continue
        seen.add(key)
        requirement_id = str(
            requirement.get("requirement_id") or f"aspect_{len(plans) + 1}"
        )
        plans.append(
            {
                "plan_id": f"aspect_{len(plans) + 1:02d}",
                "plan_type": "model_requirement_query",
                "sub_query": query,
                "entities": list(dict.fromkeys(associated_scope)),
                "aspect_requirement_id": requirement_id,
                "aspect_description": str(requirement.get("requirement_description") or ""),
            }
        )
        if len(plans) >= limit:
            break
    return plans


def _materialize_evidence_atom_claims(
    raw_response: str,
    evidence_atom_registry: dict[str, dict[str, Any]],
    max_atoms_per_claim: int = 8,
) -> tuple[str, str]:
    """Resolve model citations locally while isolating bad claims from good ones.

    Preferred format: the model selects evidence IDs only. For compatibility with
    an older/cached prompt, exact legacy quotes are also accepted when they are
    provable substrings of a selected evidence atom. Python always restores the
    authoritative quote/source pair; free-form model quotations are never trusted.
    """
    try:
        payload = _parse_json_object(raw_response)
    except Exception as exc:
        return "", f"Could not parse answer claims JSON: {type(exc).__name__}: {exc}"
    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        return "", "The model response must contain a non-empty claims array."

    def norm(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    materialized: list[dict[str, Any]] = []
    rejected: list[str] = []
    registry = (
        evidence_atom_registry if isinstance(evidence_atom_registry, dict) else {}
    )
    for index, original_claim in enumerate(claims, start=1):
        if (
            not isinstance(original_claim, dict)
            or not str(original_claim.get("text") or "").strip()
        ):
            rejected.append(f"claim {index}: invalid structure or empty text")
            continue
        claim = dict(original_claim)
        selected_ids: list[str] = []
        evidence_rows: list[dict[str, str]] = []
        raw_ids = claim.get("evidence_ids")

        if isinstance(raw_ids, list) and raw_ids:
            if len(raw_ids) > max_atoms_per_claim:
                rejected.append(
                    f"claim {index}: citation list capped at {max_atoms_per_claim} evidence atoms"
                )
            for raw_id in raw_ids[:max_atoms_per_claim]:
                evidence_id = str(raw_id or "").strip()
                atom = registry.get(evidence_id)
                if not evidence_id or not isinstance(atom, dict):
                    rejected.append(
                        f"claim {index}: ignored unknown evidence ID {evidence_id!r}"
                    )
                    continue
                if evidence_id in selected_ids:
                    continue
                selected_ids.append(evidence_id)
                evidence_rows.append(
                    {
                        "source": str(atom.get("source_alias") or ""),
                        "quote": str(atom.get("text") or ""),
                    }
                )
        else:
            # Compatibility path: accept only exact text that already exists in a
            # selected atom. A model-written or stitched quote cannot be materialized.
            raw_evidence = claim.get("evidence")
            if raw_evidence is None and claim.get("source") and claim.get("quote"):
                raw_evidence = [
                    {"source": claim.get("source"), "quote": claim.get("quote")}
                ]
            if isinstance(raw_evidence, list):
                for evidence_item in raw_evidence:
                    if not isinstance(evidence_item, dict):
                        continue
                    quote = str(evidence_item.get("quote") or "").strip()
                    source = str(evidence_item.get("source") or "").strip().casefold()
                    if not quote:
                        continue
                    matches = []
                    for evidence_id, atom in registry.items():
                        atom_source = str(atom.get("source_alias") or "").casefold()
                        atom_label = str(atom.get("source_label") or "").casefold()
                        if source and source not in {atom_source, atom_label}:
                            continue
                        if norm(quote) and norm(quote) in norm(atom.get("text", "")):
                            matches.append((evidence_id, atom))
                    if not matches and source:
                        # Some old answers name the file basename while the UI
                        # exposes a path-derived label. Match basename only when unique.
                        source_base = source.replace("\\", "/").rsplit("/", 1)[-1]
                        for evidence_id, atom in registry.items():
                            label_base = (
                                str(atom.get("source_label") or "")
                                .replace("\\", "/")
                                .rsplit("/", 1)[-1]
                                .casefold()
                            )
                            if source_base == label_base and norm(quote) in norm(
                                atom.get("text", "")
                            ):
                                matches.append((evidence_id, atom))
                    if len(matches) == 1:
                        evidence_id, atom = matches[0]
                        if evidence_id not in selected_ids:
                            selected_ids.append(evidence_id)
                            evidence_rows.append(
                                {
                                    "source": str(atom.get("source_alias") or ""),
                                    "quote": quote,
                                }
                            )
                    elif len(matches) > 1:
                        rejected.append(
                            f"claim {index}: ambiguous legacy quotation; specify evidence_ids"
                        )
                    else:
                        rejected.append(
                            f"claim {index}: legacy quotation is not an exact selected-source substring"
                        )

        if not evidence_rows:
            rejected.append(
                f"claim {index}: no selected-source evidence could be resolved"
            )
            continue

        claim.pop("evidence_ids", None)
        claim.pop("source", None)
        claim.pop("quote", None)
        claim["evidence"] = evidence_rows

        # Date references are repaired only when one of the selected atoms proves
        # the date. Invalid/missing mappings are dropped; the deterministic source
        # validator then checks every date in the claim and rejects only that claim.
        raw_date_refs = claim.get("date_references", [])
        mapped_date_refs: list[dict[str, str]] = []
        if isinstance(raw_date_refs, list):
            for date_ref in raw_date_refs:
                if not isinstance(date_ref, dict):
                    rejected.append(f"claim {index}: ignored malformed date reference")
                    continue
                requested_id = str(date_ref.get("evidence_id") or "").strip()
                source_hint = str(date_ref.get("source") or "").strip().casefold()
                date_value = str(
                    date_ref.get("value", date_ref.get("date", ""))
                ).strip()
                if not date_value:
                    rejected.append(
                        f"claim {index}: ignored date reference with no value"
                    )
                    continue

                def has_matching_date(
                    candidate_text: str, supported_values: Any
                ) -> bool:
                    candidate_anchors = extract_date_anchors(candidate_text)
                    if not candidate_anchors:
                        return False
                    values = (
                        supported_values
                        if isinstance(supported_values, (list, tuple, set))
                        else [supported_values]
                    )
                    supported_anchors = [
                        anchor
                        for value in values
                        for anchor in extract_date_anchors(str(value or ""))
                    ]
                    return any(
                        candidate[0] == supported[0]
                        and candidate[1] == supported[1]
                        and (candidate[2] is None or candidate[2] == supported[2])
                        for candidate in candidate_anchors
                        for supported in supported_anchors
                    )

                def date_basis(atom: dict[str, Any]) -> str:
                    if has_matching_date(date_value, atom.get("text", "")):
                        return "quote_text"
                    if has_matching_date(
                        date_value, atom.get("metadata_record_date", [])
                    ):
                        return "record_date"
                    if has_matching_date(
                        date_value, atom.get("metadata_event_time", [])
                    ):
                        return "event_time"
                    return ""

                candidates: list[tuple[str, dict[str, Any], str]] = []
                if requested_id in selected_ids:
                    atom = registry.get(requested_id, {})
                    basis = date_basis(atom)
                    if basis:
                        candidates.append((requested_id, atom, basis))
                else:
                    # Legacy source/value references are resolved against the atoms
                    # already cited by this claim, never against the whole corpus.
                    for candidate_id in selected_ids:
                        atom = registry.get(candidate_id, {})
                        if source_hint:
                            hints = {
                                str(atom.get("source_alias") or "").casefold(),
                                str(atom.get("source_label") or "").casefold(),
                                str(atom.get("source_label") or "")
                                .replace("\\", "/")
                                .rsplit("/", 1)[-1]
                                .casefold(),
                            }
                            hint_base = source_hint.replace("\\", "/").rsplit("/", 1)[
                                -1
                            ]
                            if source_hint not in hints and hint_base not in hints:
                                continue
                        basis = date_basis(atom)
                        if basis:
                            candidates.append((candidate_id, atom, basis))
                # If several selected passages independently support the same date,
                # keep all of them. The validator still checks the exact source/date pair.
                seen_date_sources: set[tuple[str, str]] = set()
                for resolved_id, atom, basis in candidates:
                    marker = (str(atom.get("source_alias") or ""), basis)
                    if marker in seen_date_sources:
                        continue
                    seen_date_sources.add(marker)
                    mapped_date_refs.append(
                        {
                            "value": date_value,
                            "source": str(atom.get("source_alias") or ""),
                            "basis": basis,
                        }
                    )
                if not candidates:
                    rejected.append(
                        f"claim {index}: ignored date with no provenance in its cited atom(s)"
                    )
        else:
            rejected.append(
                f"claim {index}: malformed date_references; source validation will check quoted dates"
            )
        if mapped_date_refs:
            claim["date_references"] = mapped_date_refs
        else:
            claim.pop("date_references", None)
        materialized.append(claim)

    if not materialized:
        detail = "; ".join(rejected[:8])
        return "", detail or "No claim could be connected to selected source evidence."
    payload["claims"] = materialized
    payload.pop("materialization_rejections", None)
    return json.dumps(payload, ensure_ascii=False), "; ".join(rejected[:8])


def _restore_model_source_aliases(
    raw_response: str, source_label_by_alias: dict[str, str]
) -> str:
    """Restore opaque source aliases before deterministic source validation.

    The answer model receives SOURCE_01-style labels rather than filenames. This
    function translates only the `source` fields in evidence/date_references;
    claim text, quotation text, and identifiers are never rewritten.
    """
    raw = str(raw_response or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        payload = None
        decoder = json.JSONDecoder()
        for position, character in enumerate(raw):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(raw[position:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and isinstance(
                candidate.get("claims"), list
            ):
                payload = candidate
                break
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
        return raw_response
    for claim in payload["claims"]:
        if not isinstance(claim, dict):
            continue
        for field in ("evidence", "date_references"):
            items = claim.get(field, [])
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                alias = str(item.get("source", "")).strip()
                if alias in source_label_by_alias:
                    item["source"] = source_label_by_alias[alias]
    return json.dumps(payload, ensure_ascii=False)


def _coverage_tokens(value: Any) -> set[str]:
    text = normalize_unicode_text(str(value or "")).casefold()
    tokens = re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text)
    result: set[str] = set()
    for token in tokens:
        if token in _COVERAGE_STOP_WORDS:
            continue
        if len(token) > 5 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 5 and token.endswith("ing"):
            token = token[:-3]
        elif len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        result.add(token)
    return result


def _answer_signal_tokens(value: Any) -> set[str]:
    """Drop request-framing words that create matches without identifying evidence."""
    return _coverage_tokens(value) - _COVERAGE_META_TOKENS


def _evidence_text_blocks(value: Any) -> list[str]:
    """Keep factual paragraphs and omit corpus/retrieval descriptions from evidence signals."""
    return [
        block.strip()
        for block in re.split(r"\n\s*\n", str(value or ""))
        if block.strip() and not _EXPOSITORY_BLOCK_PATTERN.search(block)
    ]


def _validated_answer_claim_items(answer_text: Any) -> list[dict[str, str]]:
    """Parse bullet claims returned by the deterministic source validator.

    Coverage must be computed from claims that survived source validation, not
    from the model's pre-validation JSON or the initially empty output buffer.
    """
    items: list[dict[str, str]] = []
    for line in str(answer_text or "").splitlines():
        stripped = line.strip()
        if not stripped or not re.match(r"^[-•]\s+", stripped):
            continue
        text = re.sub(r"^[-•]\s+", "", stripped).strip()
        if text:
            items.append({"text": text})
    return items


def _claims_json_to_bullets(raw_response: str) -> str:
    payload = _parse_json_object(raw_response)
    claims = payload.get("claims")

    if not isinstance(claims, list) or not claims:
        raise ValueError("Answer claims JSON has no non-empty claims array.")

    bullets = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue

        claim_text = str(claim.get("text") or "").strip()
        if claim_text:
            bullets.append(f"- {claim_text}")

    if not bullets:
        raise ValueError("Answer claims JSON contains no usable claim text.")

    return "\n".join(bullets)


def _grounded_claims_model_kwargs(model_name: str) -> dict[str, Any] | None:
    """Request JSON mode with GPT-OSS reasoning configured for structured output."""
    name = str(model_name or "").casefold()
    if name:
        # Strict json_schema mode was rejected by the configured Groq endpoint
        # with json_validate_failed. GPT-OSS also requires parsed/hidden reasoning
        # format in JSON mode; hidden + low keeps reasoning from consuming the
        # answer budget. Local validation still enforces the claims schema.
        kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}}
        if name in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
            kwargs["reasoning_format"] = "hidden"
            kwargs["reasoning_effort"] = "low"
        return kwargs
    return None


def _response_finish_reason(response: Any) -> str:
    """Read common provider finish-reason fields without assuming one SDK shape."""
    containers = [
        getattr(response, "response_metadata", None),
        getattr(response, "additional_kwargs", None),
    ]
    if isinstance(response, dict):
        containers.extend((response.get("response_metadata"), response.get("metadata")))
    keys = (
        "finish_reason",
        "finishReason",
        "stop_reason",
        "stopReason",
        "termination_reason",
    )
    for container in containers:
        if not isinstance(container, dict):
            continue
        for key in keys:
            value = container.get(key)
            if value is not None and str(value).strip():
                raw = str(value).strip()
                folded = raw.casefold().replace("-", "_").replace(" ", "_")
                if folded in {
                    "length",
                    "max_tokens",
                    "max_output_tokens",
                    "max_new_tokens",
                    "max_tokens_exceeded",
                    "token_limit",
                    "max_token_limit",
                }:
                    return "length"
                if "max_token" in folded or "length" in folded:
                    return "length"
                return raw
    return "unavailable"


def _response_text(response: Any) -> str:
    """Extract text content and reject non-text multimodal blocks explicitly."""
    if isinstance(response, dict):
        value = response.get("content", response)
    else:
        value = getattr(response, "content", response)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        pieces = []
        for part in value:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    pieces.append(text)
                elif part.get("type") in {None, "text"} and text is not None:
                    pieces.append(str(text))
                else:
                    raise ValueError(
                        f"Provider returned a non-text content block ({part.get('type', 'unknown')})"
                    )
            elif isinstance(getattr(part, "text", None), str):
                pieces.append(part.text)
            else:
                raise ValueError(
                    "Provider returned an unexpected structured content block"
                )
        return "".join(pieces)
    return str(value)


def _response_usage(response: Any) -> dict[str, int | float]:
    """Normalize optional token usage metadata from common chat SDK shapes."""
    sources = [getattr(response, "usage_metadata", None)]
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        sources.extend((metadata.get("token_usage"), metadata.get("usage")))
    if isinstance(response, dict):
        sources.extend((response.get("usage_metadata"), response.get("usage")))
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens", "inputTokens"),
        "output_tokens": ("output_tokens", "completion_tokens", "outputTokens"),
        "total_tokens": ("total_tokens", "totalTokens"),
    }
    result: dict[str, int | float] = {}
    for source in sources:
        if not isinstance(source, dict):
            continue
        for target, names in aliases.items():
            for name in names:
                value = source.get(name)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    result[target] = value
                    break
    return result


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from plain JSON, a code fence, or surrounding prose."""
    raw = str(text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
        decoder = json.JSONDecoder()
        for position, character in enumerate(raw):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(raw[position:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
    if not isinstance(payload, dict):
        raise ValueError("Response did not contain a complete JSON object")
    return payload


class EvidenceReviewError(RuntimeError):
    """A bounded claim or completeness review did not return a complete result."""

    def __init__(self, message: str, diagnostics: dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


def _display_source_label(metadata: dict[str, Any]) -> str:
    """Return a user-facing file label, never an internal graph/chunk identifier."""
    for key in ("filename", "source_file", "source_uri", "source"):
        value = metadata.get(key)
        if not value:
            continue
        label = os.path.basename(urlparse(str(value)).path or str(value))
        if label and not re.search(
            r"(?:doc(?:ument)?[_-]|chunk[_-])", label, flags=re.IGNORECASE
        ):
            return label
    return "source document"


def _is_required_information(requirement: dict[str, Any]) -> bool:
    value = requirement.get("required_or_optional", "required")
    return value is not False and str(value).strip().casefold() not in {
        "optional",
        "false",
        "no",
    }


def _identifier_family(identifier: str) -> str:
    """Return the alphabetic family of a structured identifier, if present.

    This is used only as a negative retrieval signal: when a question explicitly
    names one entity, a candidate about a different identifier from the same
    family is less relevant unless it also contains the requested identifier.
    It does not classify document types or prescribe domain-specific prefixes.
    """
    normalized = normalize_unicode_text(identifier).strip()
    match = re.match(r"^([A-Za-z][A-Za-z0-9]*)[-_/][A-Za-z0-9]+$", normalized)
    return match.group(1).casefold() if match else ""


def _document_source_ids(document: Document) -> set[str]:
    metadata = dict(document.metadata or {})
    values = [
        metadata.get(key, "")
        for key in ("filename", "source_file", "source_uri", "source")
    ]
    return {
        value.casefold()
        for value in extract_identifier_mentions(" ".join(map(str, values)))
    }


class GraphState(TypedDict, total=False):
    question: str
    answer_mode: str
    grounding_validation_enabled: bool
    query_understanding_enabled: bool
    query_id: str
    query_plan: dict[str, Any]
    query_understanding_status: str
    planner_status: str
    evidence_coverage: dict[str, Any]
    retrieval_counts: dict[str, int]
    graph_retrieval_counts: dict[str, int]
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
    evaluation_metric_diagnostics: dict[str, Any]
    evaluation_metrics_requested: list[str]
    evaluation_metrics_evaluated: list[str]
    evaluation_metrics_not_run: list[str]
    evaluation_metrics_not_requested: list[str]
    evaluation_duration_seconds: float | None
    generation_status: str
    generation_error: str
    generation_finish_reason: str
    generation_token_usage: dict[str, Any]
    generation_diagnostics: dict[str, Any]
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
        evaluation_worker_count: int = 1,
        evaluation_provider_retry_attempts: int = 1,
        evaluation_provider_retry_delay_seconds: float = 0.25,
        query_understanding_config: dict[str, Any] | None = None,
        query_planner=None,
    ):
        self.retriever = retriever
        self.embedding_engine = embedding_engine
        self.llm = agents.get("llm")
        self.evidence_review_llm = agents.get("evidence_review_llm") or self.llm
        self.evidence_review_model_name = str(
            agents.get("evidence_review_model_name")
            or getattr(self.evidence_review_llm, "model_name", "")
            or ""
        )
        self.supervisor_prompt = agents.get("supervisor_prompt")
        self.evidence_binding_prompt = agents.get("evidence_binding_prompt")
        self.max_retries = max(0, int(max_retries))
        self.evaluation_worker_count = max(1, int(evaluation_worker_count))
        self.evaluation_provider_retry_attempts = max(
            0, int(evaluation_provider_retry_attempts)
        )
        self.evaluation_provider_retry_delay_seconds = max(
            0.0, float(evaluation_provider_retry_delay_seconds)
        )
        self.generation_config = generation_config or {}
        self.retrieval_config = retrieval_config or {}
        self.aspect_queries_enabled = bool(
            self.retrieval_config.get("aspect_queries_enabled", True)
        )
        self.aspect_query_max = max(
            0, min(int(self.retrieval_config.get("aspect_query_max", 8)), 12)
        )
        self.fast_extractive_mode = (
            str(self.generation_config.get("answer_mode", "")).strip().casefold()
            == "extractive_fast"
        )
        self.answer_max_output_tokens = int(
            self.generation_config.get("max_output_tokens", 900)
        )
        self.answer_retry_max_output_tokens = int(
            self.generation_config.get(
                "answer_retry_max_output_tokens",
                max(self.answer_max_output_tokens, 1536),
            )
        )
        self.grounding_validation_enabled_default = bool(
            self.generation_config.get("grounding_validation_enabled", False)
        )
        self.answer_validation_retry_enabled = bool(
            self.generation_config.get("answer_validation_retry_enabled", True)
        )
        self.answer_validation_retry_max_attempts = max(
            0, int(self.generation_config.get("answer_validation_retry_max_attempts", 1))
        )
        self.answer_format_retry_max_attempts = max(
            0, int(self.generation_config.get("answer_format_retry_max_attempts", 1))
        )
        self.evidence_review_max_output_tokens = int(
            self.generation_config.get("evidence_review_max_output_tokens", 512)
        )
        self.evidence_review_retry_max_output_tokens = int(
            self.generation_config.get(
                "evidence_review_retry_max_output_tokens",
                self.evidence_review_max_output_tokens,
            )
        )
        self.evidence_review_batch_size = max(
            1, int(self.generation_config.get("evidence_review_batch_size", 8))
        )
        self.evidence_review_retry_attempts = max(
            0,
            min(
                2, int(self.generation_config.get("evidence_review_retry_attempts", 1))
            ),
        )
        self.max_context_chunks = max(
            1, min(int(self.generation_config.get("max_context_chunks", 5)), 12)
        )
        self.max_context_tokens = max(
            512, int(self.generation_config.get("max_context_tokens", 1800))
        )
        self.prompt_max_chars = max(
            200, int(self.generation_config.get("prompt_max_chars_per_chunk", 1200))
        )
        self.debug_documents_per_stage = max(
            1, int(self.generation_config.get("debug_documents_per_stage", 8))
        )
        self.evidence_fallback_max_sources = int(
            self.generation_config.get("evidence_fallback_max_sources", 6)
        )
        self.evidence_fallback_max_chars_per_source = int(
            self.generation_config.get("evidence_fallback_max_chars_per_source", 700)
        )
        self.fast_mode_max_excerpts = int(
            self.generation_config.get("fast_mode_max_excerpts", 6)
        )
        # Re-ground every claim, not only claims with an empty evidence array.
        # A non-empty quote can still omit part of a compound factual claim.
        self.evidence_review_all_claims = bool(
            self.generation_config.get("evidence_review_all_claims", False)
        )
        self.query_understanding_config = query_understanding_config or {}
        self.query_understanding_enabled_default = bool(
            self.query_understanding_config.get("enabled", False)
        )
        self.query_planner = query_planner
        self._query_planner_lock = threading.RLock()
        self._query_planner_error = ""
        self.supplemental_candidate_k = max(
            1, int(self.retrieval_config.get("supplemental_candidate_k", 12))
        )
        self.supplemental_global_unique_limit = max(
            1, int(self.retrieval_config.get("supplemental_global_unique_limit", 8))
        )
        # Keep the shared supplemental budget bounded and leave reserved capacity
        # for a later metric-triggered corrective retrieval pass.
        self.answer_review_supplemental_reserve = min(
            self.supplemental_global_unique_limit,
            max(
                0,
                int(self.retrieval_config.get("answer_review_supplemental_reserve", 4)),
            ),
        )
        # Preserve a portion of the selected context during metric-triggered
        # correction so that useful source evidence is not discarded wholesale.
        self.coverage_keep_fraction = float(
            self.retrieval_config.get("coverage_keep_fraction", 0.75)
        )
        if not 0.0 < self.coverage_keep_fraction <= 1.0:
            raise ValueError("coverage_keep_fraction must be in (0, 1]")
        self.faithfulness_retry_threshold = float(faithfulness_retry_threshold)
        self.answer_coverage_retry_threshold = float(answer_coverage_retry_threshold)
        self.context_relevance_retry_threshold = float(
            context_relevance_retry_threshold
        )
        if any(
            not 0.0 <= threshold <= 1.0
            for threshold in (
                self.faithfulness_retry_threshold,
                self.context_relevance_retry_threshold,
            )
        ):
            raise ValueError(
                "Faithfulness and context relevance thresholds must be between 0 and 1"
            )
        if not 1.0 <= self.answer_coverage_retry_threshold <= 5.0:
            raise ValueError("RAGAS answer coverage threshold must be between 1 and 5")

        self.graph_retriever = None
        self.graph_error = ""
        try:
            # Vector retrieval already runs in its own parallel branch. Do not inject
            # the Chroma adapter here, which would repeat dense search.
            self.graph_retriever = graph_retriever.GraphRetriever(
                embedding_engine=embedding_engine,
                max_seed_entities=int(
                    self.retrieval_config.get("graph_seed_entities", 2)
                ),
                max_paths=int(self.retrieval_config.get("graph_paths", 5)),
                max_supporting_chunks=int(
                    self.retrieval_config.get("graph_supporting_chunks", 3)
                ),
                max_hops=int(self.retrieval_config.get("graph_max_hops", 2)),
                path_fetch_multiplier=int(
                    self.retrieval_config.get("graph_path_fetch_multiplier", 2)
                ),
                supporting_chunk_fetch_multiplier=int(
                    self.retrieval_config.get("graph_supporting_fetch_multiplier", 2)
                ),
                max_seed_terms=int(
                    self.retrieval_config.get("graph_max_seed_terms", 10)
                ),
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
                    provider_retry_attempts=self.evaluation_provider_retry_attempts,
                    provider_retry_delay_seconds=self.evaluation_provider_retry_delay_seconds,
                )
                self.evaluator_error = self.ragas_evaluator.unavailable_reason
            except Exception as exc:
                self.evaluator_error = str(exc)
                logger.warning("RAGAS evaluator unavailable: %s", exc)

        # RAGAS must never hold the interactive answer path open. A single worker
        # avoids concurrent Gemini bursts; the job result is polled by Streamlit.
        self._evaluation_executor = ThreadPoolExecutor(
            max_workers=self.evaluation_worker_count, thread_name_prefix="plantops-ragas"
        )
        self._evaluation_jobs: dict[str, dict[str, Any]] = {}
        self._evaluation_jobs_lock = threading.RLock()
        self._close_graph_after_evaluations = False
        self._evaluation_workers_active = 0
        self._evaluation_workers_lock = threading.RLock()

    def init_rag(self, state: GraphState) -> dict[str, Any]:
        grounding_validation_enabled = bool(
            state.get(
                "grounding_validation_enabled",
                getattr(self, "grounding_validation_enabled_default", False),
            )
        )
        query_understanding_enabled = bool(
            state.get(
                "query_understanding_enabled",
                getattr(self, "query_understanding_enabled_default", False),
            )
        )
        return {
            "question": state.get("question", ""),
            "query_id": state.get("query_id") or uuid.uuid4().hex,
            "grounding_validation_enabled": grounding_validation_enabled,
            "query_understanding_enabled": query_understanding_enabled,
            "query_plan": {},
            "query_understanding_status": "pending",
            "planner_status": "pending",
            "evidence_coverage": {},
            "retrieval_counts": {},
            "graph_retrieval_counts": {},
            "retries": min(
                self.max_retries, max(0, int(state.get("retries", self.max_retries)))
            ),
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
            "evaluation_metric_diagnostics": {},
            "evaluation_metrics_evaluated": [],
            "evaluation_metrics_not_run": [],
            "evaluation_duration_seconds": None,
            "corrective_retrieval_status": "not_needed",
            "correction_action": "",
            "generation_history": [],
        }

    def _get_query_planner(self):
        """Create the configured planner only when a request enables it."""
        if getattr(self, "query_planner", None) is not None or getattr(
            self, "_query_planner_error", ""
        ):
            return getattr(self, "query_planner", None)
        lock = getattr(self, "_query_planner_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._query_planner_lock = lock
        with lock:
            if getattr(self, "query_planner", None) is not None or getattr(
                self, "_query_planner_error", ""
            ):
                return getattr(self, "query_planner", None)
            try:
                self.query_planner = QueryPlanner(
                    create_query_plan_provider(
                        getattr(self, "query_understanding_config", {}) or {}
                    )
                )
            except Exception as exc:
                self._query_planner_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Configured query-understanding provider could not be created")
        return self.query_planner

    @log_latency
    def analyze_query(self, state: GraphState) -> dict[str, Any]:
        """Use a validated model plan when enabled; otherwise search the original question."""
        question = str(state.get("question", "") or "")
        enabled = bool(
            state.get(
                "query_understanding_enabled",
                getattr(self, "query_understanding_enabled_default", False),
            )
        )
        planner_status = "disabled by request or application.yaml"
        duration = 0.0
        plan = None

        if enabled:
            planner = self._get_query_planner()
            if planner is None:
                planner_status = "unavailable: " + (
                    self._query_planner_error or "configured planner is unavailable"
                )
            else:
                plan, duration, planner_status = planner.plan(question)

        if not enabled:
            status = "disabled_original_question_only"
            plan_data: dict[str, Any] = {"original_query": question}
        elif plan is None:
            status = "planner_failed_original_question_fallback"
            plan_data = {"original_query": question}
            logger.warning(
                "Query understanding failed; searching only the original question: %s",
                planner_status,
            )
        else:
            status = "model_plan_validated"
            plan_data = plan.model_dump(mode="json")

        entity_mentions = [
            item.get("original_mention", "")
            for item in plan_data.get("entities", [])
            if isinstance(item, dict)
        ]
        dates = [
            item.get("original_date_expression", "")
            for item in plan_data.get("temporal_constraints", [])
            if isinstance(item, dict)
        ]
        query_id = str(state.get("query_id") or "")
        retrieval_plan = {
            "plan_id": "original_question",
            "query_id": query_id,
            "sub_query": question,
            "plan_type": "original_question",
            "structured_plan": plan_data,
        }
        analysis = {
            "structured_plan": plan_data,
            "entities": entity_mentions,
            "dates": dates,
            "decomposition": [retrieval_plan],
            "requirements": plan_data.get("information_requirements", []),
            "planning_status": status,
            "planner_status": planner_status,
            "query_understanding_enabled": enabled,
            "planning_latency_seconds": round(duration, 4),
        }
        record_timing(
            "query_understanding",
            duration,
            status=status,
            query_id=query_id,
            operation_count=len(plan_data.get("operations", [])),
            entity_count=len(entity_mentions),
            date_count=len(dates),
            event_count=len(plan_data.get("event_references", [])),
            requirement_count=len(plan_data.get("information_requirements", [])),
        )
        return {
            "query_plan": plan_data,
            "query_analysis": analysis,
            "query_understanding_status": status,
            "planner_status": planner_status,
        }
    @log_latency
    def vector_expert(self, state: GraphState) -> dict[str, Any]:
        started = time.perf_counter()
        decomposition = state.get("query_analysis", {}).get("decomposition") or [
            {"sub_query": state.get("question", ""), "entities": []}
        ]
        # Search the original question once, then use a bounded set of explicit
        # aspect queries. All results enter one globally capped candidate pool and
        # one cross-encoder ranking pass; facets do not receive separate contexts.
        original_plan = next(
            (
                plan
                for plan in decomposition
                if plan.get("plan_type") == "original_question"
            ),
            decomposition[0],
        )
        # Keep the global query, then add one bounded hybrid search for each
        # independently requested aspect. The selector still applies one shared
        # candidate/context budget and performs only one global reranker pass.
        decomposition = [original_plan]
        if self.aspect_queries_enabled:
            query_plan = state.get("query_plan") or state.get("query_analysis", {}).get(
                "structured_plan", {}
            )
            facet_plans = _build_aspect_retrieval_plans(
                str(state.get("question", "") or ""),
                query_plan.get("information_requirements", []),
                max_queries=self.aspect_query_max,
            )
            decomposition.extend(facet_plans)
        if self.retriever is None:
            return {
                "vector_findings": [],
                "vector_docs": [],
                "vector_candidate_docs": [],
                "vector_status": "unavailable: retriever not initialized",
            }
        docs: dict[str, Document] = {}
        candidate_docs: dict[str, Document] = {}
        retrieval_counts = {
            "dense_queries": 0,
            "sparse_queries": 0,
            "rrf_candidates": 0,
            "unique_vector_candidates": 0,
            "aspect_queries": max(0, len(decomposition) - 1),
        }
        findings = []
        failures: list[dict[str, str]] = []
        debug: list[dict[str, Any]] = []
        searched_queries = set()
        context_chunk_budget = max(1, int(getattr(self, "max_context_chunks", 10)))
        explicit_entities = list(state.get("query_analysis", {}).get("entities", []))
        # When the local semantic planner is disabled/unavailable, retain exact
        # structured identifiers from the original query. Unicode normalization
        # is centralized in grounding.py so typographic variants of the same structured identifier resolve alike.
        question = str(state.get("question", "") or "")
        query_identifiers = list(
            dict.fromkeys(
                [value.casefold() for value in extract_identifier_mentions(question)]
                + [
                    value.casefold()
                    for value in extract_identifier_mentions(
                        " ".join(map(str, explicit_entities))
                    )
                ]
            )
        )
        retrieval_config = getattr(self, "retrieval_config", {}) or {}
        per_plan_limit = max(
            1,
            min(
                int(retrieval_config.get("candidate_k", 24)),
                int(retrieval_config.get("per_plan_candidate_k", 24)),
            ),
        )
        for plan in decomposition:
            sub_query = plan.get("sub_query") or state.get("question", "")
            if sub_query in searched_queries:
                continue
            searched_queries.add(sub_query)
            try:
                if hasattr(self.retriever, "retrieve"):
                    retrieval_counts["dense_queries"] += 1
                    retrieval_counts["sparse_queries"] += 1
                    retrieval = self.retriever.retrieve(
                        sub_query, plan, defer_reranking=True
                    )
                    results = retrieval.get("reranked_docs", [])
                    ranked_pool = retrieval.get("reranked_candidates", results)
                    retrieval_counts["rrf_candidates"] += len(
                        retrieval.get("base_docs", [])
                    )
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
                        searchable = " ".join(
                            (
                                current.page_content,
                                str(metadata.get("filename", "")),
                                str(metadata.get("source_file", "")),
                                str(metadata.get("source_uri", "")),
                                str(metadata.get("section_path", "")),
                            )
                        )
                        candidate_ids = {
                            value.casefold()
                            for value in extract_identifier_mentions(searchable)
                        }
                        metadata["query_entity_match"] = (
                            bool(set(query_identifiers).intersection(candidate_ids))
                            if query_identifiers
                            else None
                        )
                        metadata["query_entity_ids"] = sorted(
                            set(query_identifiers).intersection(candidate_ids)
                        )
                        origins = list(metadata.get("retrieval_plan_ids", []))
                        plan_id = str(plan.get("plan_id") or "original_question")
                        if plan_id not in origins:
                            origins.append(plan_id)
                        metadata["retrieval_plan_ids"] = origins
                        if plan.get("aspect_requirement_id"):
                            aspect_ids = list(
                                metadata.get("aspect_requirement_ids", [])
                            )
                            if plan["aspect_requirement_id"] not in aspect_ids:
                                aspect_ids.append(plan["aspect_requirement_id"])
                            metadata["aspect_requirement_ids"] = aspect_ids
                        metadata["retrieval_sources"] = list(
                            dict.fromkeys(
                                list(metadata.get("retrieval_sources", [])) + ["vector"]
                            )
                        )
                    candidate_pool_stage = (
                        "rrf_candidate_pool_for_global_rerank"
                        if retrieval.get("reranker_status")
                        == "deferred_to_global_reranker"
                        else "bge_reranked_candidate_pool"
                    )
                    result_stage = (
                        "plan_top_candidates_for_global_rerank"
                        if retrieval.get("reranker_status")
                        == "deferred_to_global_reranker"
                        else "bge_reranked"
                    )
                    stages = (
                        ("chroma_dense", retrieval.get("dense_docs", [])),
                        ("bm25_sparse", retrieval.get("sparse_docs", [])),
                        ("rrf_candidates", retrieval.get("base_docs", [])),
                        (
                            candidate_pool_stage,
                            retrieval.get("reranked_candidates", results),
                        ),
                        (result_stage, retrieval.get("reranked_docs", [])),
                    )
                    for stage, stage_docs in stages:
                        debug.append(
                            {
                                "query": sub_query,
                                "plan_id": plan.get("plan_id", "unknown"),
                                "plan_type": plan.get("plan_type", "unknown"),
                                "structured_plan": plan.get("structured_plan", {}),
                                "stage": stage,
                                "reranker_status": retrieval.get("reranker_status"),
                                "errors": retrieval.get("errors", []),
                                "documents": self._serialize_documents(
                                    stage_docs,
                                    getattr(self, "debug_documents_per_stage", 8),
                                ),
                            }
                        )
                    for retrieval_error in retrieval.get("errors", []):
                        failures.append(
                            {
                                "structured_plan": plan.get("structured_plan", {}),
                                "query": sub_query,
                                "stage": str(retrieval_error.get("stage", "retrieval")),
                                "error": str(
                                    retrieval_error.get("error", retrieval_error)
                                ),
                            }
                        )
                else:
                    results = self.retriever.invoke(sub_query, plan)
                    debug.append(
                        {
                            "query": sub_query,
                            "plan_id": plan.get("plan_id", "unknown"),
                            "plan_type": plan.get("plan_type", "unknown"),
                            "plan_id": str(plan.get("plan_id", "original_question")),
                            "stage": "retriever_output",
                            "documents": self._serialize_documents(
                                results, getattr(self, "debug_documents_per_stage", 8)
                            ),
                        }
                    )
                for document in results:
                    key = candidate_identity(document)
                    docs.setdefault(key, document)
                    metadata = document.metadata or {}
                    findings.append(
                        {
                            "evidence_id": key,
                            "source": metadata.get("filename")
                            or metadata.get("source")
                            or "Unknown source",
                            "document_id": metadata.get("document_id"),
                            "chunk_version_id": metadata.get("chunk_version_id"),
                            "page_number": metadata.get("page_number"),
                            "section_path": metadata.get("section_path"),
                            "method": "Hybrid dense/BM25 candidate; final ranking uses the shared original-question pass",
                            "score": metadata.get(
                                "rerank_score", metadata.get("rrf_score")
                            ),
                            "retrieval_stage": metadata.get(
                                "retrieval_stage", "unknown"
                            ),
                            "content": document.page_content[
                                : getattr(self, "prompt_max_chars", 900)
                            ],
                            "target_plan": plan.get("plan_id", "original_question"),
                        }
                    )
            except Exception as exc:
                failures.append(
                    {"query": sub_query, "stage": "vector_branch", "error": str(exc)}
                )
                logger.exception(
                    "Vector retrieval failed for query plan %s", plan.get("plan_id")
                )
        # Keep the strongest single appearance of each candidate across subqueries.
        by_key: dict[str, dict] = {}
        for item in findings:
            existing = by_key.get(item["evidence_id"])
            if existing is None or (item.get("score") or 0.0) > (
                existing.get("score") or 0.0
            ):
                by_key[item["evidence_id"]] = item
        findings = list(by_key.values())[
            : max(20, getattr(self, "max_context_chunks", 10) * 4)
        ]
        record_timing(
            "vector_branch", time.perf_counter() - started, result_count=len(docs)
        )
        retrieval_counts["unique_vector_candidates"] = len(candidate_docs)
        status = (
            "ok" if not failures else f"partial: {len(failures)} query plan(s) failed"
        )
        return {
            "vector_findings": findings,
            "vector_docs": list(docs.values()),
            "vector_candidate_docs": list(candidate_docs.values()),
            "retrieval_counts": retrieval_counts,
            "vector_status": status,
            "vector_errors": failures,
            "vector_debug": debug,
        }

    @staticmethod
    def _serialize_documents(documents, limit: int) -> list[dict[str, Any]]:
        output = []
        for rank, document in enumerate(list(documents or [])[:limit], start=1):
            metadata = dict(getattr(document, "metadata", {}) or {})
            output.append(
                {
                    "rank": rank,
                    "source": metadata.get("filename")
                    or metadata.get("source")
                    or "unknown",
                    "document_id": metadata.get("document_id"),
                    "chunk_id": metadata.get("chunk_id"),
                    "chunk_version_id": metadata.get("chunk_version_id"),
                    "score": metadata.get("rerank_score", metadata.get("rrf_score")),
                    "metadata": metadata,
                    "content": str(getattr(document, "page_content", "")),
                }
            )
        return output

    @log_latency
    def graph_expert(self, state: GraphState) -> dict[str, Any]:
        """Run a bounded graph traversal from the structured plan's scope."""
        started = time.perf_counter()
        if not self.graph_retriever:
            reason = self.graph_error or "Neo4j is not connected"
            return {
                "graph_findings": [],
                "graph_docs": [],
                "graph_status": f"unavailable: {reason}",
                "graph_errors": [{"stage": "graph_initialization", "error": reason}],
                "graph_debug": [{"status": "unavailable", "error": reason}],
            }

        analysis = state.get("query_analysis", {}) or {}
        query_analysis = {
            "query_plan": state.get("query_plan")
            or analysis.get("structured_plan", {}),
            "entities": list(
                dict.fromkeys(
                    list(analysis.get("entities", []) or [])
                    + extract_identifier_mentions(str(state.get("question", "") or ""))
                )
            ),
            "dates": analysis.get("dates", [])
            or [
                format_date_anchor(value)
                for value in extract_date_anchors(str(state.get("question", "") or ""))
            ],
            "query_id": state.get("query_id", ""),
            "plan_id": "graph_query_plan",
        }
        try:
            graph_data = self.graph_retriever.retrieve(
                str(state.get("question", "")), query_analysis
            )
            docs: dict[str, Document] = {}
            findings: list[dict[str, Any]] = []
            for path in graph_data.get("paths", []):
                findings.append(
                    {
                        "evidence_id": "claim-path:"
                        + ",".join(path.get("claim_ids", [])),
                        "source": "Neo4j graph path",
                        "method": "Graph-derived path",
                        "inferred_edges": path.get("inferred_flags", []),
                        "inferred_edge_count": path.get("inferred_edge_count", 0),
                        "required_relationship_matches": path.get(
                            "required_relationship_matches", 0
                        ),
                        "hop_count": path.get("hop_count"),
                        "claim_ids": path.get("claim_ids", []),
                        "content": " -> ".join(
                            f"{name} — {kind}"
                            for name, kind in zip(
                                path.get("node_names", []), path.get("node_types", [])
                            )
                        ),
                        "target_plan": "graph_query_plan",
                    }
                )
            for chunk in graph_data.get("supporting_chunks", []):
                metadata = {
                    key: chunk.get(key)
                    for key in (
                        "chunk_id",
                        "chunk_version_id",
                        "document_id",
                        "source",
                        "filename",
                        "page_number",
                        "section_path",
                        "active_revision",
                        "document_type",
                        "record_date",
                        "event_time",
                    )
                    if chunk.get(key) is not None
                }
                metadata["retrieval_sources"] = ["graph"]
                explicit_entities = query_analysis.get("entities", [])
                if explicit_entities:
                    searchable = " ".join(
                        (
                            chunk.get("text", ""),
                            str(metadata.get("filename", "")),
                            str(metadata.get("source", "")),
                            str(metadata.get("section_path", "")),
                        )
                    )
                    candidate_ids = {
                        value.casefold()
                        for value in extract_identifier_mentions(searchable)
                    }
                    requested_ids = {
                        value.casefold()
                        for value in extract_identifier_mentions(
                            " ".join(map(str, explicit_entities))
                        )
                    }
                    metadata["query_entity_match"] = bool(
                        candidate_ids.intersection(requested_ids)
                    )
                    metadata["query_entity_ids"] = sorted(
                        candidate_ids.intersection(requested_ids)
                    )
                document = Document(
                    page_content=chunk.get("text", ""), metadata=metadata
                )
                key = candidate_identity(document)
                docs.setdefault(key, document)
                findings.append(
                    {
                        "evidence_id": key,
                        "source": metadata.get("filename")
                        or metadata.get("source")
                        or "Graph-supported chunk",
                        "chunk_version_id": metadata.get("chunk_version_id"),
                        "page_number": metadata.get("page_number"),
                        "section_path": metadata.get("section_path"),
                        "method": "Graph-supported source chunk",
                        "score": chunk.get("graph_score"),
                        "content": document.page_content[:1200],
                        "target_plan": "graph_query_plan",
                    }
                )
            unique_findings = {}
            for item in findings:
                unique_findings.setdefault(
                    item.get("evidence_id") or json.dumps(item, sort_keys=True), item
                )
            diagnostics = graph_data.get("diagnostics", {})
            debug = [
                {
                    "query": state.get("question", ""),
                    "query_plan": query_analysis.get("query_plan", {}),
                    "seed_entities": graph_data.get("seed_entities", []),
                    "diagnostics": diagnostics,
                    "paths": graph_data.get("paths", []),
                    "supporting_chunks": graph_data.get("supporting_chunks", []),
                }
            ]
            record_timing(
                "graph_branch", time.perf_counter() - started, result_count=len(docs)
            )
            return {
                "graph_findings": list(unique_findings.values())[:20],
                "graph_docs": list(docs.values()),
                "graph_retrieval_counts": {
                    "seed_entities": len(graph_data.get("seed_entities", [])),
                    "graph_paths": len(graph_data.get("paths", [])),
                    "supporting_chunks": len(graph_data.get("supporting_chunks", [])),
                },
                "graph_status": (
                    "ok"
                    if docs or graph_data.get("paths")
                    else "ok: no graph evidence matched"
                ),
                "graph_errors": [],
                "graph_debug": debug,
            }
        except Exception as exc:
            logger.exception("Graph retrieval failed")
            record_timing(
                "graph_branch",
                time.perf_counter() - started,
                status="error",
                error_type=type(exc).__name__,
            )
            return {
                "graph_findings": [],
                "graph_docs": [],
                "graph_status": f"unavailable: {type(exc).__name__}: {exc}",
                "graph_errors": [{"stage": "neo4j_graph_branch", "error": str(exc)}],
                "graph_debug": [
                    {"query": state.get("question", ""), "error": str(exc)}
                ],
            }

    def _select_evidence(
        self,
        state: GraphState,
        exclude: set[str] | None = None,
        preserve_docs: list[Document] | None = None,
    ) -> tuple[list[Document], str]:
        """Rank candidates, retaining explicitly preserved evidence and excluding weak chunks."""
        started = time.perf_counter()
        fast_extractive_mode = self._fast_mode_for_state(state)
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
                origins = list(metadata.get("retrieval_plan_ids", []))
                for plan_id in incoming.get("retrieval_plan_ids", []):
                    if plan_id not in origins:
                        origins.append(plan_id)
                if origins:
                    metadata["retrieval_plan_ids"] = origins
                if (
                    metadata.get("rerank_score") is None
                    and incoming.get("rerank_score") is not None
                ):
                    metadata["rerank_score"] = incoming["rerank_score"]
                if (
                    metadata.get("correction_relevance_score") is None
                    and incoming.get("correction_relevance_score") is not None
                ):
                    metadata["correction_relevance_score"] = incoming[
                        "correction_relevance_score"
                    ]
        query_analysis = state.get("query_analysis", {}) or {}
        plan_data = state.get("query_plan") or query_analysis.get("structured_plan", {})
        requirements = plan_data.get("information_requirements", [])
        question = str(state.get("question", "") or "")
        target_identifiers = {
            value.casefold()
            for value in (
                extract_identifier_mentions(question)
                + extract_identifier_mentions(
                    " ".join(
                        str(item.get("original_mention", ""))
                        for item in plan_data.get("entities", [])
                        if isinstance(item, dict)
                    )
                )
            )
        }
        query_date_anchors = extract_date_anchors(question)
        query_tokens_for_selection = _coverage_tokens(question)
        target_families = {
            family
            for family in (_identifier_family(value) for value in target_identifiers)
            if family
        }

        # Identify IDs explicitly linked in passages that mention a requested ID.
        # This is generic entity-chain expansion, not a PO/WO/audit taxonomy.
        candidate_identifier_sets: dict[str, set[str]] = {}
        candidate_date_anchors: dict[str, set[tuple[int, int, int | None]]] = {}
        linked_identifiers: set[str] = set()
        for key, document in candidates.items():
            metadata = dict(document.metadata or {})
            searchable = " ".join(
                (
                    str(document.page_content or ""),
                    str(metadata.get("filename", "")),
                    str(metadata.get("source_file", "")),
                    str(metadata.get("source_uri", "")),
                    str(metadata.get("section_path", "")),
                )
            )
            identifiers = {
                value.casefold() for value in extract_identifier_mentions(searchable)
            }
            candidate_identifier_sets[key] = identifiers
            candidate_date_anchors[key] = {
                anchor
                for anchor in query_date_anchors
                if document_supports_date_anchor(document, anchor)
            }
            direct = identifiers.intersection(target_identifiers)
            if direct:
                # Exclude the source document's own ID. Keep only identifiers
                # co-mentioned in the body of a passage that also names a target.
                body_ids = {
                    value.casefold()
                    for value in extract_identifier_mentions(
                        str(document.page_content or "")
                    )
                }
                own_ids = _document_source_ids(document)
                linked_identifiers.update(body_ids - target_identifiers - own_ids)

            metadata["query_entity_ids"] = sorted(
                identifiers.intersection(target_identifiers)
            )
            metadata["query_entity_match"] = (
                bool(identifiers.intersection(target_identifiers))
                if target_identifiers
                else None
            )
            metadata["query_date_anchor_hits"] = [
                format_date_anchor(anchor)
                for anchor in sorted(candidate_date_anchors[key])
            ]
            metadata["query_linked_identifier_hits"] = sorted(
                identifiers.intersection(linked_identifiers)
            )
            document.metadata = metadata

        # Revisit link-hit metadata after the complete linked-ID set is known.
        for key, document in candidates.items():
            metadata = document.metadata or {}
            metadata["query_linked_identifier_hits"] = sorted(
                candidate_identifier_sets.get(key, set()).intersection(
                    linked_identifiers
                )
            )

        reranker = getattr(getattr(self, "retriever", None), "reranker", None)
        if fast_extractive_mode:
            reranker = None
            status = "fast mode: fused retrieval order; cross-encoder reranking skipped"
        else:
            status = "global BGE reranking against the original question"
        retrieval_config = getattr(self, "retrieval_config", {}) or {}
        initial_candidate_limit = max(1, int(retrieval_config.get("candidate_k", 24)))
        supplemental_ids = {
            key
            for key, document in candidates.items()
            if (document.metadata or {}).get("supplemental_candidate") is True
        }
        supplemental_limit = min(
            max(0, int(getattr(self, "supplemental_global_unique_limit", 8))),
            len(supplemental_ids),
        )
        candidate_pool_limit = initial_candidate_limit + supplemental_limit

        # Fuse the initial vector and graph candidate lists before the global
        # cross-encoder pass. A single candidate budget applies across both
        # modalities; later targeted retrieval can add only its configured
        # number of new unique candidates.
        rank_scores: dict[str, float] = {key: 0.0 for key in candidates}
        rrf_k = max(1, int(retrieval_config.get("rrf_k", 60)))
        vector_ranked = state.get("vector_candidate_docs", []) or state.get(
            "vector_docs", []
        )
        for source_documents in (vector_ranked, state.get("graph_docs", [])):
            seen_in_source: set[str] = set()
            for rank, document in enumerate(source_documents, start=1):
                key = candidate_identity(document)
                if key not in rank_scores or key in seen_in_source:
                    continue
                seen_in_source.add(key)
                rank_scores[key] += 1.0 / (rrf_k + rank)

        def has_unrequested_same_family_entity(key: str) -> bool:
            """Reject another entity in a requested ID family unless the passage also names a target.

            This is an identity guard, not a query-specific document/category rule.
            If a question names multiple IDs from one family, all of them are in
            target_identifiers and their records remain eligible. A passage about
            A different entity from the same identifier family cannot consume scarce context
            slots unless it also explicitly mentions a requested ID.
            """
            identifiers = candidate_identifier_sets.get(key, set())
            if not target_families or identifiers.intersection(target_identifiers):
                return False
            return any(
                _identifier_family(value) in target_families for value in identifiers
            )

        conflicting_candidate_ids = {
            key for key in candidates if has_unrequested_same_family_entity(key)
        }
        eligible_candidate_ids = [
            key for key in candidates if key not in conflicting_candidate_ids
        ]
        ordered_pool_ids = sorted(
            eligible_candidate_ids,
            key=lambda key: (
                -len(
                    candidate_identifier_sets.get(key, set()).intersection(
                        target_identifiers
                    )
                ),
                -len(candidate_date_anchors.get(key, set())),
                -len(
                    candidate_identifier_sets.get(key, set()).intersection(
                        linked_identifiers
                    )
                ),
                -rank_scores.get(key, 0.0),
                key,
            ),
        )
        preserve_ids = list(
            dict.fromkeys(
                candidate_identity(document)
                for document in preserve_docs
                if candidate_identity(document) in candidates
                and not has_unrequested_same_family_entity(candidate_identity(document))
            )
        )
        bounded_ids = preserve_ids[:candidate_pool_limit]
        for key in ordered_pool_ids:
            if len(bounded_ids) >= candidate_pool_limit:
                break
            if key not in bounded_ids:
                bounded_ids.append(key)
        candidate_pool_before_cap = len(candidates)
        candidate_list = [candidates[key] for key in bounded_ids]
        for key in bounded_ids:
            candidates[key].metadata["global_fusion_score"] = rank_scores.get(key, 0.0)
        if candidate_list and reranker is not None:
            try:
                query_text = str(state.get("question", ""))
                passages = [doc.page_content for doc in candidate_list]
                # One CrossEncoder pass against the full user query.
                score_queries = [query_text]
                if hasattr(reranker, "score_pairs"):
                    pairs = [
                        (query, passage)
                        for query in score_queries
                        for passage in passages
                    ]
                    scores = reranker.score_pairs(pairs)
                    state.setdefault("retrieval_counts", {})["crossencoder_pairs"] = (
                        len(pairs)
                    )
                    score_matrix = [
                        scores[index * len(passages) : (index + 1) * len(passages)]
                        for index in range(len(score_queries))
                    ]
                else:
                    score_matrix = [
                        reranker.score(query, passages) for query in score_queries
                    ]
                for index, document in enumerate(candidate_list):
                    metadata = document.metadata
                    metadata["query_relevance_score"] = float(score_matrix[0][index])
                    metadata["rerank_score"] = float(score_matrix[0][index])
                    metadata["retrieval_stage"] = "global_original_question_rerank"
            except Exception as exc:
                status = f"partial: global GPU reranking failed: {type(exc).__name__}"
                logger.exception("Global GPU reranking failed")
                for document in candidate_list:
                    metadata = document.metadata
                    metadata["query_relevance_score"] = float(
                        metadata.get("rrf_score", metadata.get("graph_score", 0.0))
                        or 0.0
                    )
        else:
            status = "partial: global reranker unavailable; using retrieval scores"
            for document in candidate_list:
                metadata = document.metadata
                metadata["query_relevance_score"] = float(
                    metadata.get("rrf_score", metadata.get("graph_score", 0.0)) or 0.0
                )

        def candidate_sort_key(pair):
            key, document = pair
            metadata = document.metadata or {}
            score = metadata.get("correction_relevance_score")
            if score is None:
                score = metadata.get("query_relevance_score")
            if score is None:
                score = metadata.get("rerank_score")
            if score is None:
                score = metadata.get("rrf_score")
            relevance = float(score or 0.0)
            ids = candidate_identifier_sets.get(key, set())
            direct_hits = ids.intersection(target_identifiers)
            linked_hits = ids.intersection(linked_identifiers)
            date_hits = candidate_date_anchors.get(key, set())
            unanchored_context = bool(target_identifiers) and not (
                direct_hits or linked_hits or date_hits
            )
            same_family_other_ids = {
                value
                for value in ids
                if value not in target_identifiers
                and _identifier_family(value) in target_families
            }
            # A different entity from the same identifier family is a negative
            # identity signal, never a positive match. Direct matches still win
            # when a document legitimately mentions multiple related entities.
            unrelated_entity = bool(same_family_other_ids) and not direct_hits
            return (
                unrelated_entity,
                -len(direct_hits),
                unanchored_context,
                -len(date_hits),
                -len(linked_hits),
                score is None,
                -relevance,
                pair[0],
            )

        # Only the globally bounded, fused pool may enter final selection.
        # Sorting the unbounded `candidates` dictionary here would silently
        # re-introduce graph/vector documents that never entered the capped
        # reranking pool, defeating candidate_k and making reranker scores
        # incomparable for those unscored documents.
        bounded_candidates = [(key, candidates[key]) for key in bounded_ids]
        ordered = sorted(bounded_candidates, key=candidate_sort_key)
        selected: list[Document] = []
        selected_ids: set[str] = set()
        dynamic_chunk_target = int(getattr(self, "max_context_chunks", 5)) + min(
            2, max(0, int(state.get("_answer_recovery_extra_context_chunks", 0) or 0))
        )
        token_budget = int(getattr(self, "max_context_tokens", 1800))
        used_tokens = 0

        def document_cost(document: Document) -> int:
            metadata = document.metadata or {}
            label = _display_source_label(metadata)
            section = str(metadata.get("section_path") or "")
            content_chars = min(
                len(document.page_content), int(getattr(self, "prompt_max_chars", 1200))
            )
            # A conservative character estimate avoids needing a remote or
            # model-specific tokenizer in the online answer path.
            return max(
                1, math.ceil((content_chars + len(label) + len(section) + 100) / 3.2)
            )

        def add_document(key: str, document: Document) -> None:
            nonlocal used_tokens
            if key in selected_ids or len(selected) >= dynamic_chunk_target:
                return
            cost = document_cost(document)
            if used_tokens + cost > token_budget:
                return
            selected_ids.add(key)
            copied = Document(
                page_content=document.page_content,
                metadata=dict(document.metadata or {}),
            )
            selected.append(copied)
            used_tokens += cost

        # Compute local relative requirement relevance. It guides diversity,
        # but is never represented as proof of support. Fast mode uses token
        # overlap over its already-bounded pool; it makes no embedding call.
        requirement_ranked: list[list[tuple[str, Document]]] = []
        embedding_engine = getattr(self, "embedding_engine", None)
        if (
            requirements
            and candidate_list
            and embedding_engine is not None
            and not fast_extractive_mode
        ):
            try:
                requirement_texts = [
                    str(
                        item.get("specific_question_to_answer")
                        or item.get("requirement_description")
                        or ""
                    )
                    for item in requirements
                ]
                passages = [
                    doc.page_content[: self.prompt_max_chars] for doc in candidate_list
                ]
                vectors = embedding_engine.embed_documents(requirement_texts + passages)
                req_vectors = vectors[: len(requirement_texts)]
                passage_vectors = vectors[len(requirement_texts) :]
                for req_index, requirement in enumerate(requirements):
                    scores = []
                    req_vector = req_vectors[req_index]
                    for candidate_index, document in enumerate(candidate_list):
                        passage_vector = passage_vectors[candidate_index]
                        score = sum(
                            float(a) * float(b)
                            for a, b in zip(req_vector, passage_vector)
                        )
                        document.metadata.setdefault("requirement_relevance", {})[
                            str(requirement.get("requirement_id", req_index))
                        ] = score
                        scores.append((score, candidate_identity(document), document))
                    scores.sort(key=lambda item: (-item[0], item[1]))
                    requirement_ranked.append(
                        [
                            (candidate_identity(document), document)
                            for _, _, document in scores
                        ]
                    )
            except Exception:
                logger.exception("Requirement-aware local candidate ranking failed")
                status += "; dynamic requirement ranking unavailable"
        elif requirements and candidate_list and fast_extractive_mode:
            passage_terms = {
                candidate_identity(document): _coverage_tokens(
                    document.page_content[
                        : int(getattr(self, "prompt_max_chars", 1200))
                    ]
                )
                for document in candidate_list
            }
            token_document_frequency: dict[str, int] = {}
            for terms in passage_terms.values():
                for token in terms:
                    token_document_frequency[token] = (
                        token_document_frequency.get(token, 0) + 1
                    )
            for req_index, requirement in enumerate(requirements):
                requirement_text = " ".join(
                    (
                        str(requirement.get("specific_question_to_answer") or ""),
                        str(requirement.get("requirement_description") or ""),
                    )
                )
                terms = _coverage_tokens(requirement_text)
                if not terms:
                    continue
                scores: list[tuple[float, str, Document]] = []
                for document in candidate_list:
                    key = candidate_identity(document)
                    direct_hits = candidate_identifier_sets.get(
                        key, set()
                    ).intersection(target_identifiers)
                    linked_hits = candidate_identifier_sets.get(
                        key, set()
                    ).intersection(linked_identifiers)
                    date_hits = candidate_date_anchors.get(key, set())
                    if target_identifiers and not (
                        direct_hits or linked_hits or date_hits
                    ):
                        continue
                    matched = terms.intersection(passage_terms.get(key, set()))
                    if not matched:
                        continue
                    # Rare terms in the current pool carry more weight than
                    # generic words repeated across many retrieved passages.
                    score = sum(
                        math.log(
                            (len(candidate_list) + 1)
                            / (token_document_frequency.get(token, 0) + 1)
                        )
                        + 1.0
                        for token in matched
                    ) / max(1.0, math.sqrt(len(terms)))
                    document.metadata.setdefault("requirement_relevance", {})[
                        str(requirement.get("requirement_id", req_index))
                    ] = score
                    scores.append((score, key, document))
                scores.sort(
                    key=lambda item: (-item[0], candidate_sort_key((item[1], item[2])))
                )
                if scores:
                    requirement_ranked.append(
                        [(key, document) for _, key, document in scores]
                    )

        # Keep explicitly retained evidence first during a corrective pass so
        # dynamic requirement ranking cannot silently evict every earlier chunk.
        for document in preserve_docs:
            key = candidate_identity(document)
            candidate = candidates.get(key)
            if candidate is not None:
                add_document(key, candidate)

        # When semantic planning is unavailable, preserve the query's explicit
        # identity and date anchors. These are extracted structurally from the
        # user text and source metadata; no fixed facet/category list is used.
        if not requirements or fast_extractive_mode:
            for target_id in sorted(target_identifiers):
                match = next(
                    (
                        (key, document)
                        for key, document in ordered
                        if target_id in candidate_identifier_sets.get(key, set())
                    ),
                    None,
                )
                if match is not None:
                    add_document(match[0], match[1])
            for date_anchor in query_date_anchors:
                match = next(
                    (
                        (key, document)
                        for key, document in ordered
                        if date_anchor in candidate_date_anchors.get(key, set())
                        and key not in selected_ids
                        and (
                            not target_identifiers
                            or candidate_identifier_sets.get(key, set()).intersection(
                                target_identifiers
                            )
                            or candidate_identifier_sets.get(key, set()).intersection(
                                linked_identifiers
                            )
                            or len(
                                query_tokens_for_selection.intersection(
                                    _coverage_tokens(document.page_content)
                                )
                            )
                            >= 2
                        )
                    ),
                    None,
                )
                if match is not None:
                    add_document(match[0], match[1])
        # Round-robin facet matches before generic linked-ID expansion. This
        # gives each explicit request part a chance to enter the fixed context
        # budget; it does not label a lexical match as semantic support.
        for rank in range(len(candidate_list)):
            for ranked_for_requirement in requirement_ranked:
                if rank < len(ranked_for_requirement):
                    key, document = ranked_for_requirement[rank]
                    add_document(key, document)

        # Then preserve source passages that elaborate linked identifiers
        # (for example, a referenced order) if budget remains.
        if not requirements or fast_extractive_mode:
            for key, document in ordered:
                if len(selected) >= dynamic_chunk_target:
                    break
                if candidate_identifier_sets.get(key, set()).intersection(
                    linked_identifiers
                ):
                    add_document(key, document)

        for key, document in ordered:
            if len(selected) >= dynamic_chunk_target:
                break
            add_document(key, document)

        status += (
            f"; selected {len(selected)}/{dynamic_chunk_target} passages; "
            f"estimated context {used_tokens}/{token_budget} tokens"
        )
        counts = state.setdefault("retrieval_counts", {})
        counts.update(
            {
                "candidate_pool_unique": len(candidate_list),
                "candidate_pool_before_cap": candidate_pool_before_cap,
                "candidate_pool_limit": candidate_pool_limit,
                "candidate_identity_conflicts_excluded": len(conflicting_candidate_ids),
                "final_selected_passages": len(selected),
                "estimated_context_tokens": used_tokens,
            }
        )

        record_timing(
            "global_evidence_selection",
            time.perf_counter() - started,
            candidate_count=len(candidates),
            result_count=len(selected),
            context_tokens=used_tokens,
            status=status,
        )
        return selected, status

    def _fast_mode_for_state(self, state: GraphState | None = None) -> bool:
        """Resolve per-request answer mode, falling back to YAML for non-UI callers."""
        requested_mode = (state or {}).get("answer_mode")
        if requested_mode is None:
            return bool(getattr(self, "fast_extractive_mode", False))
        return str(requested_mode).strip().casefold() == "extractive_fast"

    def _evaluation_fast_mode_for_state(self, state: GraphState | None = None) -> bool:
        """Resolve evaluation metrics without allowing stale diagnostics to override an explicit mode."""
        values = state or {}
        requested_mode = values.get("answer_mode")
        if requested_mode is not None and str(requested_mode).strip():
            return self._fast_mode_for_state(values)
        # Compatibility for persisted pre-mode jobs only. Current UI requests
        # always carry answer_mode, which is authoritative even if old diagnostics
        # contain an extractive_fast marker from an earlier turn.
        diagnostic_mode = (
            str((values.get("generation_diagnostics") or {}).get("status", ""))
            .strip()
            .casefold()
        )
        if diagnostic_mode == "extractive_fast":
            return True
        return self._fast_mode_for_state(values)

    @log_latency
    def supervisor(self, state: GraphState) -> dict[str, Any]:
        """Answer from selected evidence, using the configured fast mode when enabled."""
        fast_extractive_mode = self._fast_mode_for_state(state)
        validation_enabled = bool(
            state.get(
                "grounding_validation_enabled",
                getattr(
                    self,
                    "grounding_validation_enabled_default",
                    getattr(self, "grounding_validation_enabled", False),
                ),
            )
        )
        if not fast_extractive_mode and (
            self.llm is None or self.supervisor_prompt is None
        ):
            raise RuntimeError("Supervisor model or configured prompt is unavailable")
        question = state.get("question", "")
        current_count = int(state.get("count", 0)) + 1
        vector_findings = state.get("vector_findings", [])
        graph_findings = state.get("graph_findings", [])
        if state.get("correction_action"):
            selected = list(state.get("selected_evidence", []))
            selection_status = state.get(
                "evidence_selection_status", "corrected evidence selection"
            )
        else:
            selected, selection_status = self._select_evidence(state)
        plan_data = state.get("query_plan") or state.get("query_analysis", {}).get(
            "structured_plan", {}
        )
        if fast_extractive_mode:
            return self._fast_extractive_result(
                state=state,
                question=question,
                current_count=current_count,
                selected=selected,
                selection_status=selection_status,
                plan_data=plan_data,
                vector_findings=vector_findings,
                graph_findings=graph_findings,
            )
        coverage_started = time.perf_counter()
        planner = getattr(self, "query_planner", None)

        def assess_selected_coverage(passages):
            if planner is not None and passages:
                coverage_source_labels = build_source_label_map(passages)
                return planner.assess_coverage(
                    plan_data,
                    [
                        {
                            "evidence_id": candidate_identity(document),
                            "source": source_label_for_document(
                                document, coverage_source_labels
                            ),
                            "content": str(document.page_content)[
                                : getattr(self, "prompt_max_chars", 1200)
                            ],
                        }
                        for document in passages
                    ],
                )
            requirements = plan_data.get("information_requirements", [])
            if not passages:
                return {
                    "status": "not_evaluated_no_selected_passages",
                    "requirements": [
                        {
                            "requirement_id": str(item.get("requirement_id", "")),
                            "supported": None,
                            "evidence_ids": [],
                            "reason": "No selected source passages were available for coverage assessment.",
                        }
                        for item in requirements
                    ],
                }
            if requirements:
                return {
                    "status": "scope_preserved_not_semantically_assessed",
                    "requirements": [
                        {
                            "requirement_id": str(item.get("requirement_id", "")),
                            "supported": None,
                            "evidence_ids": [],
                            "reason": "Requirement extracted deterministically; semantic coverage was not evaluated by the disabled planner.",
                        }
                        for item in requirements
                    ],
                    "error": "Coverage remains pending the all-question evidence review.",
                }
            return {
                "status": "unavailable_no_requirements",
                "requirements": [],
                "error": "No requirements were extracted from the question.",
            }

        coverage = assess_selected_coverage(selected)
        state["evidence_coverage"] = coverage
        supplemental_count = 0
        if planner is not None and selected and not state.get("correction_action"):
            required_ids = {
                str(item.get("requirement_id"))
                for item in plan_data.get("information_requirements", [])
                if _is_required_information(item)
            }
            has_gap = any(
                item.get("supported") is False
                and str(item.get("requirement_id")) in required_ids
                for item in coverage.get("requirements", [])
            )
            if has_gap:
                known_documents: dict[str, Document] = {}
                for document in (
                    state.get("vector_candidate_docs", [])
                    + state.get("vector_docs", [])
                    + state.get("graph_docs", [])
                    + selected
                ):
                    known_documents.setdefault(candidate_identity(document), document)
                supplemental, supplemental_errors = (
                    self._retrieve_supplemental_candidates(state, known_documents)
                )
                supplemental_count = len(supplemental)
                if supplemental:
                    state["vector_candidate_docs"] = (
                        list(state.get("vector_candidate_docs", [])) + supplemental
                    )
                    selected, selection_status = self._select_evidence(state)
                    state["selected_evidence"] = selected
                    state["evidence_selection_status"] = selection_status
                    coverage = assess_selected_coverage(selected)
                    state["evidence_coverage"] = coverage
                    state["retrieval_counts"] = dict(state.get("retrieval_counts", {}))
                    state["retrieval_counts"]["supplemental_unique_candidates"] = (
                        int(
                            state["retrieval_counts"].get(
                                "supplemental_unique_candidates", 0
                            )
                            or 0
                        )
                        + supplemental_count
                    )
                    if supplemental_errors:
                        selection_status += f"; supplemental retrieval warnings={len(supplemental_errors)}"
        elif planner is None and selected and not state.get("correction_action"):
            # A disabled local planner must not disable every form of targeted
            # retrieval. Recover explicitly named dates and source-linked IDs in
            # one globally bounded supplemental pass. No fixed facet expansion.
            known_documents: dict[str, Document] = {}
            for document in (
                state.get("vector_candidate_docs", [])
                + state.get("vector_docs", [])
                + state.get("graph_docs", [])
                + selected
            ):
                known_documents.setdefault(candidate_identity(document), document)
            supplemental, supplemental_errors = (
                self._retrieve_anchor_supplemental_candidates(state, known_documents)
            )
            supplemental_count = len(supplemental)
            if supplemental:
                state["vector_candidate_docs"] = (
                    list(state.get("vector_candidate_docs", [])) + supplemental
                )
                # Re-select from the complete bounded pool. Do not preserve the
                # first-pass set wholesale: that could retain a wrong-entity
                # passage and prevent newly recovered date/source evidence from
                # entering the fixed context budget.
                selected, selection_status = self._select_evidence(state)
                state["selected_evidence"] = selected
                state["evidence_selection_status"] = selection_status
                state["retrieval_counts"] = dict(state.get("retrieval_counts", {}))
                state["retrieval_counts"]["supplemental_unique_candidates"] = (
                    int(
                        state["retrieval_counts"].get(
                            "supplemental_unique_candidates", 0
                        )
                        or 0
                    )
                    + supplemental_count
                )
            if supplemental_errors:
                selection_status += f"; explicit-anchor supplemental warnings={len(supplemental_errors)}"
        record_timing(
            "requirement_coverage_assessment",
            time.perf_counter() - coverage_started,
            status=coverage.get("status", "unknown"),
            requirement_count=len(plan_data.get("information_requirements", [])),
            selected_count=len(selected),
            query_id=state.get("query_id", ""),
            supplemental_count=supplemental_count,
        )
        if vector_findings and graph_findings:
            evidence_status = "Both vector/BM25 and graph retrieval returned evidence"
        elif vector_findings:
            evidence_status = (
                "Vector/BM25 evidence returned; graph evidence unavailable or empty"
            )
        elif graph_findings:
            evidence_status = (
                "Graph evidence returned; vector evidence unavailable or empty"
            )
        else:
            evidence_status = "No source evidence was retrieved"
        retry_guidance = ""
        if current_count > 1:
            retry_guidance = str(
                state.get("retry_reason")
                or (
                    "CORRECTION: The previous attempt did not meet a configured quality threshold. "
                    "Answer the exact question directly using only this evidence. Do not repeat unsupported claims; "
                    "state explicitly when the evidence cannot establish a fact."
                )
            )
            previous = str(
                state.get("generation") or state.get("previous_generation") or ""
            ).strip()
            if previous and not state.get("_suppress_previous_generation_in_retry"):
                retry_guidance += (
                    " The previous answer was: "
                    + previous[:500]
                    + " Replace it with a complete, direct answer; do not merely repeat it."
                )

        evidence_source_labels = build_source_label_map(selected)
        # Do not expose filenames or document IDs to the answer model as source
        # labels. IDs such as INC-YYMMDD can be misread as event dates even when
        # the typed record metadata says something else. The model cites stable
        # opaque aliases; they are restored to the exact source labels locally
        # before deterministic source validation.
        source_alias_by_label: dict[str, str] = {}
        for document in selected:
            label = source_label_for_document(document, evidence_source_labels)
            source_alias_by_label.setdefault(
                label, f"SOURCE_{len(source_alias_by_label) + 1:02d}"
            )
        source_label_by_alias = {
            alias: label for label, alias in source_alias_by_label.items()
        }

        # Render temporal provenance from the same selected chunk as each evidence
        # row. This prevents an event timestamp from another chunk in the same file
        # being presented as support for the current passage.
        def compact_docs(documents):
            rows = []
            registry: dict[str, dict[str, Any]] = {}
            atom_counter = 0
            for document in documents:
                label = source_label_for_document(document, evidence_source_labels)
                alias = source_alias_by_label.get(label, label)
                raw_content = str(document.page_content or "")
                body = _source_body_for_prompt(raw_content)
                temporal = temporal_metadata_for_document(document)
                atom_rows = []
                for atom_text in _split_source_evidence_atoms(
                    body,
                    max_atom_chars=max(
                        250, min(getattr(self, "prompt_max_chars", 1200), 900)
                    ),
                ):
                    atom_counter += 1
                    evidence_id = f"E{atom_counter:03d}"
                    atom_rows.append({"evidence_id": evidence_id, "text": atom_text})
                    registry[evidence_id] = {
                        "source_alias": alias,
                        "text": atom_text,
                        "source_label": label,
                        "metadata_document_type": list(
                            temporal.get("document_types", [])
                        ),
                        "metadata_record_id": list(temporal.get("record_ids", [])),
                        "metadata_record_date": list(temporal.get("record_dates", [])),
                        "metadata_event_time": list(temporal.get("event_dates", [])),
                    }
                rows.append(
                    {
                        "source": alias,
                        "metadata_document_type": temporal.get("document_types", []),
                        "metadata_record_id": temporal.get("record_ids", []),
                        "metadata_record_date": temporal.get("record_dates", []),
                        "metadata_event_time": temporal.get("event_dates", []),
                        "date_policy": "record_date dates this record; event_time only dates an event when typed as such; record_id identifies this source record",
                        "evidence_atoms": atom_rows,
                    }
                )
            return json.dumps(rows, ensure_ascii=False, separators=(",", ":")), registry

        evidence_context, evidence_atom_registry = compact_docs(selected)

        def restore_model_source_aliases(raw_response: str) -> str:
            return _restore_model_source_aliases(raw_response, source_label_by_alias)

        def compact_plan_for_prompt(plan):
            """Keep requirement scope while omitting verbose planner metadata."""
            if not isinstance(plan, dict):
                return {"requirements": []}
            requirements = []
            source_requirements = plan.get("information_requirements", [])
            if not isinstance(source_requirements, list):
                source_requirements = []
            for item in source_requirements:
                if not isinstance(item, dict):
                    continue
                row = {
                    "id": str(item.get("requirement_id", "")),
                    "ask": str(
                        item.get("specific_question_to_answer")
                        or item.get("requirement_description")
                        or ""
                    ),
                }
                for key in (
                    "required_or_optional",
                    "associated_entities",
                    "associated_events",
                    "associated_temporal_constraints",
                    "relevant_relationships",
                ):
                    value = item.get(key)
                    if value not in (None, "", [], {}):
                        row[key] = value
                requirements.append(row)
            compact = {"requirements": requirements}
            for key in (
                "constraints",
                "entities",
                "temporal_constraints",
                "event_references",
            ):
                value = plan.get(key)
                if value not in (None, "", [], {}):
                    compact[key] = value
            operation_constraints = []
            operations = plan.get("operations", [])
            if not isinstance(operations, list):
                operations = []
            for operation in operations:
                if not isinstance(operation, dict):
                    continue
                constraints = operation.get("constraints", [])
                if isinstance(constraints, str):
                    constraints = [constraints]
                if not isinstance(constraints, (list, tuple)):
                    constraints = []
                operation_constraints.extend(
                    str(constraint).strip()
                    for constraint in constraints
                    if str(constraint).strip()
                )
            operation_constraints = list(dict.fromkeys(operation_constraints))
            if operation_constraints:
                existing_constraints = compact.get("constraints", [])
                if not isinstance(existing_constraints, list):
                    existing_constraints = [existing_constraints]
                combined_constraints = []
                seen_constraint_keys = set()
                for constraint in existing_constraints + operation_constraints:
                    key = json.dumps(
                        constraint, ensure_ascii=False, sort_keys=True, default=str
                    )
                    if key not in seen_constraint_keys:
                        combined_constraints.append(constraint)
                        seen_constraint_keys.add(key)
                compact["constraints"] = combined_constraints
            return compact

        def compact_coverage_for_prompt(value):
            """Exclude repeated heuristic explanations and internal evidence IDs."""
            if not isinstance(value, dict):
                return {"status": "unavailable", "requirements": []}
            coverage_requirements = value.get("requirements", [])
            if not isinstance(coverage_requirements, list):
                coverage_requirements = []
            return {
                "status": str(value.get("status", "unknown")),
                "requirements": [
                    {
                        "id": str(item.get("requirement_id", "")),
                        "supported": item.get("supported"),
                    }
                    for item in coverage_requirements
                    if isinstance(item, dict)
                ],
            }

        graph_paths = [
            item
            for item in graph_findings
            if item.get("method") == "Graph-derived path"
        ][:3]
        if not selected:
            # Do not spend an answer-model call inventing a reply when both
            # retrieval branches supplied no usable source passage. A graph path
            # without its supporting source passage cannot establish a fact.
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
                "generation_diagnostics": {"status": "skipped_no_evidence"},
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
        graph_path_view = json.dumps(
            [
                {
                    "relationship_path": item.get("content"),
                    "inferred_edges": item.get("inferred_edges", []),
                }
                for item in graph_paths
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        prompt_text = self.supervisor_prompt.format(
            question=question,
            vector_evidence=evidence_context,
            graph_evidence=graph_path_view,
            retry_guidance=retry_guidance,
            max_context_chunks=getattr(self, "max_context_chunks", 5),
            selection_status=selection_status,
            query_plan=json.dumps(
                compact_plan_for_prompt(plan_data),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            evidence_coverage=json.dumps(
                compact_coverage_for_prompt(coverage),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )

        generation_started = time.perf_counter()
        generation_error = ""
        finish_reason = "unavailable"
        token_usage = {}
        response = None
        generation = ""
        grounding_error = ""
        generation_partial = False
        partial_rejections: list[str] = []
        reviewer_unavailable = False
        raw_generation = ""
        grounding_response = ""
        generation_diagnostics: dict[str, Any] = {
            "status": "answer_generation_started",
            "evidence_atom_schema_version": EVIDENCE_ATOM_SCHEMA_VERSION,
            "normal_mode_patch_version": NORMAL_MODE_PATCH_VERSION,
            "validation_enabled": validation_enabled,
            "validation_disabled": not validation_enabled,
            "deterministic_validation_status": (
                "enabled" if validation_enabled else "disabled"
            ),
            "semantic_evidence_review_enabled": self.evidence_review_all_claims,
            "semantic_evidence_review_status": (
                "pending" if self.evidence_review_all_claims else "disabled"
            ),
            "answer_model_attempts": 0,
            "evidence_binding_status": (
                "pending_all_claim_review"
                if self.evidence_review_all_claims
                else "not_run_single_pass"
            ),
            "source_validation_mode": (
                "semantic_review_plus_deterministic_validation"
                if self.evidence_review_all_claims and validation_enabled
                else (
                    "semantic_review_only"
                    if self.evidence_review_all_claims
                    else (
                        "deterministic_validation"
                        if validation_enabled
                        else "deterministic_validation_disabled"
                    )
                )
            ),
            "configured_answer_output_tokens": self.answer_max_output_tokens,
            "configured_answer_retry_output_tokens": self.answer_retry_max_output_tokens,
            "configured_claim_review_enabled": self.evidence_review_all_claims,
            "partial_claim_release_enabled": True,
            "evidence_fallback_enabled": True,
            "answer_prompt_char_count": len(prompt_text),
            "selected_passage_char_count": sum(
                len(
                    _source_body_for_prompt(str(document.page_content or ""))[
                        : getattr(self, "prompt_max_chars", 1200)
                    ]
                )
                for document in selected
            ),
            "evidence_atom_count": len(evidence_atom_registry),
            "query_understanding_status": state.get(
                "query_understanding_status", "unknown"
            ),
            "dynamic_requirement_count": len(
                plan_data.get("information_requirements", [])
            ),
            "requirement_coverage_status": coverage.get("status", "unavailable"),
        }
        try:
            model = self.llm
            usage_totals: dict[str, int | float] = {}
            structured_output_kwargs = _grounded_claims_model_kwargs(
                getattr(self.llm, "model_name", "")
            )

            # Retry only malformed/truncated output. Source validation is local;
            # the optional remote semantic review is advisory and fails soft.
            review_items: list[dict[str, Any]] = []
            format_retry_limit = max(
                0, int(getattr(self, "answer_format_retry_max_attempts", 1))
            )
            for attempt in range(format_retry_limit + 1):
                generation_diagnostics["answer_model_attempts"] = attempt + 1
                attempt_prompt = prompt_text
                if attempt:
                    attempt_prompt += (
                        "\nBOUNDED FORMAT RETRY: Return the required JSON schema exactly. "
                        "Each claim may cite 1-8 distinct evidence_ids copied from the supplied evidence_atoms. "
                        "Use multiple atoms when a comparison genuinely needs multiple source records. "
                        "Do not return evidence/source/quote fields or invent evidence IDs. "
                        "Map every date reference to the specific evidence_id that supports that date."
                    )
                bind_kwargs = dict(structured_output_kwargs or {})
                # Apply the configured first-call budget even if a cached or
                # directly constructed model client still carries its older cap.
                bind_kwargs["max_tokens"] = self.answer_max_output_tokens
                if attempt:
                    bind_kwargs["max_tokens"] = max(
                        self.answer_max_output_tokens,
                        self.answer_retry_max_output_tokens,
                    )
                attempt_model = (
                    model.bind(**bind_kwargs)
                    if bind_kwargs and callable(getattr(model, "bind", None))
                    else model
                )
                response = attempt_model.invoke(
                    [
                        SystemMessage(
                            content=(
                                "You are an evidence-grounded industrial assistant. Return only the requested "
                                "JSON claims. Use one atomic factual assertion per claim and never invent facts."
                            )
                        ),
                        HumanMessage(content=attempt_prompt),
                    ]
                )
                finish_reason = _response_finish_reason(response)
                for key, value in _response_usage(response).items():
                    usage_totals[key] = usage_totals.get(key, 0) + value
                raw_generation = _response_text(response)
                generation_diagnostics["answer_raw_preview"] = raw_generation[:4000]
                if finish_reason == "length":
                    grounding_error = "Answer model reached its output-token ceiling; the response may be incomplete."
                    generation_diagnostics["answer_truncated"] = True
                    if attempt < format_retry_limit:
                        continue
                    raise RuntimeError(
                        "Answer model reached its output-token ceiling after the bounded answer retry; "
                        "no claims were reviewed or displayed."
                    )
                try:
                    grounding_response, atom_error = _materialize_evidence_atom_claims(
                        raw_generation, evidence_atom_registry
                    )
                    if atom_error and not grounding_response:
                        raise ValueError(atom_error)
                    if atom_error:
                        generation_partial = True
                        generation_diagnostics[
                            "evidence_atom_materialization_warnings"
                        ] = atom_error[:2000]
                    review_items = claims_for_evidence_review(grounding_response)
                    missing_bindings = claims_needing_evidence_binding(
                        grounding_response
                    )
                    generation_diagnostics["evidence_atom_materialization"] = (
                        "resolved_locally"
                    )
                    generation_diagnostics["claim_count"] = len(review_items)
                    generation_diagnostics["claims_missing_evidence"] = [
                        item["claim_index"] for item in missing_bindings
                    ]
                    generation_diagnostics["claims_requiring_full_evidence_review"] = [
                        item["claim_index"] for item in review_items
                    ]
                    break
                except Exception as parse_exc:
                    generation_diagnostics["claim_parse_diagnostic"] = (
                        f"{type(parse_exc).__name__}: {parse_exc}"
                    )
                    grounding_error = str(parse_exc)
                    logger.warning(
                        "Answer model returned an unusable claims structure on attempt %d/2: %s",
                        attempt + 1,
                        parse_exc,
                    )
            else:
                raise ValueError(
                    "Answer model did not return a valid non-empty claims structure after one retry: "
                    + grounding_error
                )

            source_validation_retry_state: dict[str, Any] | None = None
            source_validation_retry_details: dict[str, Any] = {}
            review_rejected_all = False
            if self.evidence_review_all_claims:
                # Semantic review is useful, but its outage must not blank a turn.
                # On reviewer failure, continue with deterministic source checks;
                # unsupported claims will still be filtered by the local validator.
                generation_diagnostics["evidence_binding_status"] = (
                    "reviewing_all_claims"
                )
                generation_diagnostics["semantic_evidence_review_status"] = "running"
                binding_started = time.perf_counter()
                try:
                    usage_before = dict(usage_totals)
                    try:
                        if self.evidence_binding_prompt is None:
                            raise RuntimeError(
                                "The evidence-review prompt is not configured"
                            )
                        binding_payload, reviewer_diagnostics = self._review_all_claims(
                            question=question,
                            review_items=review_items,
                            source_evidence=evidence_context,
                            usage_totals=usage_totals,
                        )
                    except Exception as review_exc:
                        reviewer_unavailable = True
                        generation_diagnostics["semantic_evidence_review_status"] = "unavailable"
                        generation_diagnostics["evidence_binding_status"] = (
                            "review_unavailable_deterministic_fallback"
                        )
                        generation_diagnostics["evidence_binding_error"] = (
                            f"{type(review_exc).__name__}: {review_exc}"
                        )
                        reviewer_diagnostics = {
                            "expected_claim_indexes": [
                                item["claim_index"] for item in review_items
                            ],
                            "returned_claim_indexes": [],
                            "missing_claim_indexes": [
                                item["claim_index"] for item in review_items
                            ],
                            "retry_attempts": 0,
                            "finish_reasons": [],
                            "review_batch_count": 0,
                        }
                        binding_payload = {
                            "bindings": [
                                {
                                    "claim_index": item["claim_index"],
                                    "support_status": "supported",
                                    "support_reason": "Semantic reviewer unavailable; local source validator remains authoritative.",
                                }
                                for item in review_items
                            ],
                        }
                    binding_content = json.dumps(binding_payload, ensure_ascii=False)
                    # Keep the actual claim bindings in the turn's error diagnostics.
                    # The UI reveals them only when the answer/evaluation fails.
                    generation_diagnostics["evidence_binding_raw_preview"] = (
                        binding_content[:6000]
                    )
                    generation_diagnostics.update(
                        {
                            "evidence_binding_expected_claim_indexes": reviewer_diagnostics.get(
                                "expected_claim_indexes", []
                            ),
                            "evidence_binding_returned_claim_indexes": reviewer_diagnostics.get(
                                "returned_claim_indexes", []
                            ),
                            "evidence_binding_missing_claim_indexes": reviewer_diagnostics.get(
                                "missing_claim_indexes", []
                            ),
                            "evidence_binding_retry_attempts": reviewer_diagnostics.get(
                                "retry_attempts", 0
                            ),
                            "evidence_binding_review_batches": reviewer_diagnostics.get(
                                "claim_batches", []
                            ),
                            "evidence_binding_review_batch_count": reviewer_diagnostics.get(
                                "review_batch_count", 0
                            ),
                            "evidence_binding_finish_reasons": reviewer_diagnostics.get(
                                "finish_reasons", []
                            ),
                            "evidence_binding_finish_reason": reviewer_diagnostics.get(
                                "finish_reason", "unavailable"
                            ),
                            "evidence_binding_token_usage": {
                                key: usage_totals.get(key, 0) - usage_before.get(key, 0)
                                for key in (
                                    "input_tokens",
                                    "output_tokens",
                                    "total_tokens",
                                )
                                if key in usage_totals
                            },
                        }
                    )

                    merged_response, binding_merge_error = (
                        merge_claim_evidence_bindings(
                            grounding_response,
                            binding_content,
                            [item["claim_index"] for item in review_items],
                        )
                    )
                    if binding_merge_error:
                        generation_diagnostics["semantic_evidence_review_status"] = "rejected"
                        generation_diagnostics["evidence_binding_status"] = (
                            "review_rejected"
                        )
                        generation_diagnostics["evidence_binding_error"] = (
                            binding_merge_error
                        )
                        grounding_error = binding_merge_error
                    else:
                        merged_payload = json.loads(merged_response)

                        generation_diagnostics["semantic_evidence_review_status"] = "completed"
                        merged_review_rejections = merged_payload.get(
                            "review_rejections", []
                        )
                        all_claims_rejected = bool(merged_review_rejections) and not merged_payload.get("claims")
                        review_rejected_all = all_claims_rejected
                        if all_claims_rejected:
                            generation = ""
                            generation_partial = True
                            generation_error = (
                                "Semantic evidence review rejected every proposed answer claim."
                            )
                            generation_diagnostics[
                                "semantic_evidence_review_status"
                            ] = "completed_all_claims_rejected"
                            generation_diagnostics["evidence_binding_status"] = (
                                "review_rejected"
                            )
                            generation_diagnostics["review_rejections"] = (
                                merged_review_rejections
                            )
                            generation_diagnostics["deterministic_validation_status"] = (
                                "not_run_no_supported_claims"
                            )
                        else:
                            if validation_enabled:
                                binding_validation_started = time.perf_counter()
                                generation, grounding_error = (
                                    self._validate_grounded_claims(
                                        restore_model_source_aliases(merged_response),
                                        selected,
                                        max_quote_chars=getattr(
                                            self, "prompt_max_chars", 1200
                                        ),
                                        question=question,
                                        allow_partial=True,
                                    )
                                )
                                if generation and grounding_error:
                                    partial_rejections.append(grounding_error)
                                    generation_diagnostics[
                                        "partial_validation_rejections"
                                    ] = partial_rejections[-4:]
                                    generation_partial = True
                                    grounding_error = ""

                                record_timing(
                                    "grounded_claim_validation",
                                    time.perf_counter() - binding_validation_started,
                                    status="error" if grounding_error else "ok",
                                    attempt="all_claim_evidence_review",
                                    query_id=state.get("query_id", ""),
                                )
                            else:
                                generation = _claims_json_to_bullets(merged_response)
                                grounding_error = ""
                                generation_diagnostics["source_validation_mode"] = (
                                    "grounding_validation_disabled"
                                )

                            if merged_review_rejections:
                                generation_partial = True
                                generation_diagnostics["review_rejections"] = (
                                    merged_review_rejections
                                )

                            if not validation_enabled:
                                generation_diagnostics["evidence_binding_status"] = (
                                    "review_unavailable_grounding_disabled"
                                    if reviewer_unavailable
                                    else (
                                        "semantic_review_partial_grounding_disabled"
                                        if generation_partial
                                        else "semantic_review_only_grounding_disabled"
                                    )
                                )
                            else:
                                generation_diagnostics["evidence_binding_status"] = (
                                    "review_unavailable_deterministic_fallback"
                                    if reviewer_unavailable
                                    else (
                                        "validated_with_partial_claims"
                                        if generation_partial
                                        else (
                                            "validated_all_claims"
                                            if not grounding_error
                                            else "reviewed_but_grounding_failed"
                                        )
                                    )
                                )

                            generation_diagnostics["evidence_binding_validation_error"] = (
                                grounding_error
                            )
                finally:
                    binding_status = (
                        "source_validation_retry"
                        if source_validation_retry_state is not None
                        else "review_rejected" if review_rejected_all
                        else "error" if grounding_error else "ok"
                    )
                    record_timing(
                        "grounding_evidence_binding",
                        time.perf_counter() - binding_started,
                        status=binding_status,
                        query_id=state.get("query_id", ""),
                        claim_count=len(review_items),
                    )

            else:
                # Normal mode runs deterministic source validation only when enabled.
                # A bounded fresh-draft repair is attempted only after a rejection.
                # Request completeness is measured by background RAGAS Answer Coverage;
                # do not run a separate omission search or a second answer round for it.
                generation_diagnostics["evidence_binding_status"] = (
                    "skipped_configured_review_disabled"
                )

                if validation_enabled:
                    generation_diagnostics["source_validation_mode"] = (
                        "deterministic_quote_and_provenance_partial_release"
                    )

                    validation_started = time.perf_counter()
                    generation, grounding_error = self._validate_grounded_claims(
                        restore_model_source_aliases(grounding_response),
                        selected,
                        max_quote_chars=getattr(self, "prompt_max_chars", 1200),
                        question=question,
                        allow_partial=True,
                    )

                    if generation and grounding_error:
                        partial_rejections.append(grounding_error)
                        generation_diagnostics["partial_validation_rejections"] = (
                            partial_rejections[-4:]
                        )
                        generation_partial = True
                        grounding_error = ""

                    record_timing(
                        "grounded_claim_validation",
                        time.perf_counter() - validation_started,
                        status="error" if grounding_error else "ok",
                        attempt="single_pass_source_validation",
                        query_id=state.get("query_id", ""),
                    )

                    generation_diagnostics["evidence_binding_validation_error"] = (
                        grounding_error
                    )
                    validated_items = _validated_answer_claim_items(generation)
                    generation_diagnostics["validated_claim_count"] = len(
                        validated_items
                    )

                    generation_diagnostics["evidence_binding_status"] = (
                        "partial_claims_validated"
                        if generation and partial_rejections
                        else (
                            "deterministic_source_validation_passed"
                            if generation and not grounding_error
                            else "no_claims_passed_source_validation"
                        )
                    )

                    record_timing(
                        "grounding_evidence_binding",
                        0.0,
                        status="skipped_single_pass",
                        query_id=state.get("query_id", ""),
                        claim_count=len(review_items),
                    )

                else:
                    generation = _claims_json_to_bullets(grounding_response)
                    grounding_error = ""
                    generation_diagnostics["source_validation_mode"] = (
                        "grounding_validation_disabled"
                    )
                    generation_diagnostics["evidence_binding_validation_error"] = ""
                    generation_diagnostics["evidence_binding_status"] = (
                        "grounding_validation_disabled"
                    )

                validation_retry_count = max(
                    0, int(state.get("_answer_validation_retry_count", 0) or 0)
                )
                if validation_retry_count == 0 and state.get(
                    "_answer_validation_retry_attempted"
                ):
                    # Preserve compatibility with in-flight states created by
                    # the previous one-retry contract.
                    validation_retry_count = 1
                validation_retry_limit = max(
                    0, int(getattr(self, "answer_validation_retry_max_attempts", 1))
                )
                retry_validation = bool(
                    validation_enabled
                    and grounding_error
                    and getattr(self, "answer_validation_retry_enabled", True)
                    and validation_retry_count < validation_retry_limit
                )
                if retry_validation:
                    recovery_details = {
                        "triggered": True,
                        "source_validation_error": str(grounding_error)[:1500],
                        "validation_retry_count": validation_retry_count + 1,
                        "validation_retry_limit": validation_retry_limit,
                        "status": "retrying_after_source_validation_failure",
                    }
                    retry_state = dict(state)
                    retry_state["selected_evidence"] = list(selected)
                    retry_state["evidence_selection_status"] = selection_status
                    retry_state["correction_action"] = "source_validation_retry"
                    retry_state["_answer_validation_retry_count"] = (
                        validation_retry_count + 1
                    )
                    retry_state["_answer_validation_retry_attempted"] = True
                    retry_state["count"] = current_count
                    retry_state["previous_generation"] = ""
                    retry_state["_suppress_previous_generation_in_retry"] = True
                    retry_state["_answer_round_index"] = (
                        int(state.get("_answer_round_index", current_count)) + 1
                    )
                    retry_state["_first_answer_raw_preview"] = (
                        state.get("_first_answer_raw_preview") or raw_generation
                    )
                    retry_state["retry_reason"] = (
                        "DETERMINISTIC SOURCE VALIDATION REJECTED THE PRIOR ANSWER. Ignore the prior draft. "
                        "Return a fresh JSON answer using only the CURRENT DIRECT SOURCE ATOMS. "
                        "Each claim may cite 1-8 distinct evidence_ids copied from evidence_atoms. "
                        "Use multiple atoms for a genuine multi-record comparison, but do not merge unrelated facts. "
                        "Do not return quote, source, or evidence fields; Python reconstructs each exact quotation. "
                        "Map each date to the specific evidence_id that supports it. "
                        "A date in an atom may support only the claim and date reference that cite that atom. "
                        "A record_date dates its document only; name its metadata_document_type near that date. "
                        "Use event_time only when that same row has matching metadata_event_time. "
                        "Never infer dates from IDs, filenames, titles, or the question. "
                        "Never infer an identifier, relationship, quantity, completion, receipt, repair, or cause. "
                        "Omit any fact that one selected atom cannot support. "
                        "Validator feedback: " + str(grounding_error)[:1500]
                    )
                    retry_state["_normal_mode_recovery_details"] = (
                        state.get("_normal_mode_recovery_details") or recovery_details
                    )
                    retry_state["vector_debug"] = list(
                        state.get("vector_debug", [])
                    ) + [
                        {
                            "stage": "normal_mode_source_validation_retry",
                            "status": recovery_details["status"],
                        }
                    ]
                    source_validation_retry_state = retry_state
                    source_validation_retry_details = recovery_details
                    generation_diagnostics["normal_mode_recovery"] = recovery_details

            if source_validation_retry_state is not None:
                # Preserve the first draft in diagnostics, then perform the
                # one bounded source-validation retry.
                record_timing(
                    "answer_generation_source_validation_retry_round",
                    time.perf_counter() - generation_started,
                    status=source_validation_retry_details.get("status", "retrying"),
                    query_id=state.get("query_id", ""),
                    new_candidate_count=source_validation_retry_details.get(
                        "new_candidate_count", 0
                    ),
                )
                retry_result = self.supervisor(source_validation_retry_state)
                retry_diagnostics = retry_result.get("generation_diagnostics") or {}
                recovery_chain = source_validation_retry_state.get(
                    "_normal_mode_recovery_details", source_validation_retry_details
                )
                if isinstance(recovery_chain, dict):
                    recovery_chain = dict(recovery_chain)
                    previous_recovery = retry_diagnostics.get("normal_mode_recovery")
                    if isinstance(previous_recovery, dict):
                        recovery_chain["validation_retry_count"] = max(
                            int(recovery_chain.get("validation_retry_count", 0) or 0),
                            int(
                                previous_recovery.get("validation_retry_count", 0) or 0
                            ),
                        )
                        recovery_chain["answer_rounds"] = max(
                            int(recovery_chain.get("answer_rounds", 0) or 0),
                            int(previous_recovery.get("answer_rounds", 0) or 0),
                        )
                retry_diagnostics["normal_mode_recovery"] = recovery_chain
                first_preview = (
                    source_validation_retry_state.get("_first_answer_raw_preview")
                    or raw_generation
                )
                retry_diagnostics["first_answer_raw_preview"] = str(first_preview)[
                    :3000
                ]
                round_count = int(
                    source_validation_retry_state.get(
                        "_answer_round_index", current_count + 1
                    )
                )
                retry_diagnostics["total_answer_rounds"] = max(
                    int(retry_diagnostics.get("total_answer_rounds", 0) or 0),
                    round_count,
                )
                recovery_diagnostics = retry_diagnostics.get("normal_mode_recovery")
                if isinstance(recovery_diagnostics, dict):
                    recovery_diagnostics = dict(recovery_diagnostics)
                    recovery_diagnostics["validation_retry_count"] = max(
                        int(recovery_diagnostics.get("validation_retry_count", 0) or 0),
                        int(
                            source_validation_retry_state.get(
                                "_answer_validation_retry_count", 0
                            )
                            or 0
                        ),
                    )
                    recovery_diagnostics["answer_rounds"] = max(
                        int(recovery_diagnostics.get("answer_rounds", 0) or 0),
                        round_count,
                    )
                    retry_diagnostics["normal_mode_recovery"] = recovery_diagnostics
                retry_result["generation_diagnostics"] = retry_diagnostics
                return retry_result

            if source_validation_retry_details:
                generation_diagnostics["source_validation_retry"] = (
                    source_validation_retry_details
                )

            # Restrict the displayed Sources line to records cited by retained
            # claims, not every candidate in the context pool.
            validated_texts = {
                item["text"] for item in _validated_answer_claim_items(generation)
            }
            used_aliases: list[str] = []
            for item in review_items:
                if str(item.get("text", "")).strip() not in validated_texts:
                    continue
                for alias in item.get("existing_evidence_sources", []) or []:
                    alias = str(alias).strip()
                    if alias and alias not in used_aliases:
                        used_aliases.append(alias)
            generation_diagnostics["source_labels_used"] = list(
                dict.fromkeys(
                    source_label_by_alias.get(alias, alias) for alias in used_aliases
                )
            )

            token_usage = usage_totals
            if grounding_error:
                generation = ""
                validation_name = (
                    "all-claim evidence review"
                    if self.evidence_review_all_claims
                    else (
                        "deterministic source validation"
                        if validation_enabled
                        else "claim parsing or evidence materialization"
                    )
                )
                generation_error = (
                    f"Answer rejected after {validation_name}: {grounding_error}"
                )
                finish_reason = "grounding_validation_failed"
                generation_diagnostics["status"] = "rejected"
                generation_diagnostics["final_error"] = generation_error
            else:
                generation_diagnostics["status"] = (
                    "partial"
                    if generation_partial
                    else (
                        (
                            "semantic_review_unavailable_validation_disabled"
                            if reviewer_unavailable
                            else "semantic_review_only_validation_disabled"
                        )
                        if self.evidence_review_all_claims and not validation_enabled
                        else "grounding_validation_disabled"
                        if not validation_enabled
                        else (
                            "review_unavailable_deterministic_fallback"
                            if reviewer_unavailable
                            else (
                                "verified"
                                if self.evidence_review_all_claims
                                else "source_validated"
                            )
                        )
                    )
                )
            logger.info(
                "Answer generation metadata: finish_reason=%s token_usage=%s diagnostics_status=%s",
                finish_reason,
                token_usage or "unavailable",
                generation_diagnostics.get("status"),
            )
        except Exception as exc:
            generation_error = str(exc)
            finish_reason = (
                "answer_length_retry_exhausted"
                if finish_reason == "length"
                else (
                    "review_incomplete"
                    if isinstance(exc, EvidenceReviewError)
                    else "provider_error"
                )
            )
            if isinstance(exc, EvidenceReviewError):
                reviewer_diagnostics = exc.diagnostics
                generation_diagnostics.update(
                    {
                        "evidence_binding_review_diagnostics": reviewer_diagnostics,
                        "evidence_binding_expected_claim_indexes": reviewer_diagnostics.get(
                            "expected_claim_indexes", []
                        ),
                        "evidence_binding_returned_claim_indexes": reviewer_diagnostics.get(
                            "returned_claim_indexes", []
                        ),
                        "evidence_binding_missing_claim_indexes": reviewer_diagnostics.get(
                            "missing_claim_indexes", []
                        ),
                        "evidence_binding_retry_attempts": reviewer_diagnostics.get(
                            "retry_attempts", 0
                        ),
                        "evidence_binding_finish_reasons": reviewer_diagnostics.get(
                            "finish_reasons", []
                        ),
                        "evidence_binding_error": str(exc),
                        "evidence_binding_status": "review_incomplete",
                    }
                )
            if generation_diagnostics.get("evidence_binding_status") in {
                "reviewing_all_claims",
                "review_gaps_detected",
            }:
                generation_diagnostics["evidence_binding_error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                if not isinstance(exc, EvidenceReviewError):
                    generation_diagnostics["evidence_binding_status"] = "review_error"
            generation_diagnostics["status"] = "error"
            generation_diagnostics["final_error"] = generation_error
            logger.exception("Supervisor answer generation/grounding failed")
            generation = ""
        # Chunk/document UUIDs are internal trace IDs. Users see document names
        # in the single Sources line added by the UI, never these inline tokens.
        generation = re.sub(
            r"\s*\[[^\]]*(?:doc(?:ument)?[_-]|chunk[_-]|document\s+id|chunk\s+id)[^\]]*\]",
            "",
            generation,
            flags=re.IGNORECASE,
        ).strip()
        # Strip remaining square-bracket wrappers while retaining their readable
        # contents (for example, a bracketed identifier remains readable text).
        generation = re.sub(r"\[([^\]\n]+)\]", r"\1", generation).strip()
        generation = re.sub(
            r"(?is)\n\s*(?:---\s*)?(?:\*\*)?sources(?:\*\*)?\s*:\s*.*$",
            "",
            generation,
        ).strip()
        previous_generation = str(state.get("previous_generation", ""))
        if not generation and not generation_error:
            generation_error = "The answer model returned an empty response."
        if (
            finish_reason.casefold() in {"length", "max_tokens", "max_output_tokens"}
            and generation
        ):
            generation_error = "The answer model reached its output-token ceiling; the response may be incomplete."
            previous_generation = generation
            generation = ""
            logger.warning(
                "Answer reached output token ceiling (%s); scheduling a bounded retry if available",
                finish_reason,
            )
        if generation and self._has_unfinished_formatting(generation):
            previous_generation = generation
            generation_error = "The answer model returned an incomplete response with unfinished Markdown formatting."
            generation = ""

        # Never turn a synthesis/reviewer/formatting failure into an empty chat
        # bubble when retrieval did find useful records. Preserve the original
        # error in diagnostics and show exact, labelled excerpts instead.
        if not generation and generation_error and selected:
            fallback = _build_source_evidence_fallback(
                selected,
                max_sources=int(getattr(self, "evidence_fallback_max_sources", 6)),
                max_chars_per_source=int(
                    getattr(self, "evidence_fallback_max_chars_per_source", 700)
                ),
            )
            if fallback:
                original_error = generation_error
                generation = fallback
                generation_partial = True
                generation_diagnostics["status"] = "partial_evidence_fallback"
                generation_diagnostics["source_excerpt_fallback"] = True
                generation_diagnostics["source_excerpt_count"] = min(
                    len({source_label_for_document(document) for document in selected}),
                    int(getattr(self, "evidence_fallback_max_sources", 6)),
                )
                generation_diagnostics["synthesis_error"] = original_error
                generation_diagnostics.pop("final_error", None)
                generation_error = ""
                finish_reason = "source_excerpt_fallback"
        record_timing(
            "answer_generation",
            time.perf_counter() - generation_started,
            status=(
                "error"
                if generation_error
                else "partial" if generation_partial else "ok"
            ),
        )
        generation_history = list(state.get("generation_history", []))
        if generation:
            generation_history.append(
                {
                    "attempt": current_count,
                    "answer": generation,
                    "finish_reason": finish_reason,
                    "token_usage": token_usage,
                }
            )

        return {
            "generation": generation,
            "count": current_count,
            "documents": selected,
            "selected_evidence": selected,
            "evidence_selection_status": selection_status,
            "query_plan": plan_data,
            "query_understanding_status": state.get(
                "query_understanding_status", "unknown"
            ),
            "grounding_validation_enabled": validation_enabled,
            "query_understanding_enabled": bool(
                state.get("query_understanding_enabled", False)
            ),
            "planner_status": state.get("planner_status", "unknown"),
            "evidence_coverage": coverage,
            "retrieval_counts": state.get("retrieval_counts", {}),
            "graph_retrieval_counts": state.get("graph_retrieval_counts", {}),
            "selected_chunk_count": len(selected),
            "vector_findings": vector_findings,
            "graph_findings": graph_findings,
            "vector_status": state.get("vector_status", "unknown"),
            "graph_status": state.get("graph_status", "unknown"),
            "vector_errors": state.get("vector_errors", []),
            "graph_errors": state.get("graph_errors", []),
            "vector_debug": state.get("vector_debug", []),
            "graph_debug": state.get("graph_debug", []),
            "generation_status": (
                "partial"
                if generation_partial and not generation_error
                else "error" if generation_error else "ok"
            ),
            "generation_error": generation_error,
            "generation_finish_reason": finish_reason,
            "generation_token_usage": token_usage,
            "generation_diagnostics": generation_diagnostics,
            "previous_generation": previous_generation,
            "generation_history": generation_history,
            "system_confidence": evidence_status,
            "evaluation_status": (
                "pending" if generation and not generation_error else "skipped"
            ),
            "evaluation_reason": (
                "Normal-mode partial answer: RAGAS will assess faithfulness, request coverage, and context relevance."
                if generation_partial and not generation_error
                else (
                    "RAGAS will run in the background."
                    if generation and not generation_error
                    else "RAGAS requires a non-empty answer."
                )
            ),
            "evaluation_metric_errors": [],
            "context_relevance_score": None,
            "faithfulness_score": None,
            "answer_coverage_score": None,
        }

    def _fast_extractive_result(
        self,
        *,
        state: GraphState,
        question: str,
        current_count: int,
        selected: list[Document],
        selection_status: str,
        plan_data: dict[str, Any],
        vector_findings: list[Any],
        graph_findings: list[Any],
    ) -> dict[str, Any]:
        """Return a concise, dated digest of selected source text without an answer-model call."""
        started = time.perf_counter()
        query_tokens = _answer_signal_tokens(question)
        query_ids = {
            value.casefold() for value in extract_identifier_mentions(question)
        }
        query_dates = extract_date_anchors(question)
        source_labels = build_source_label_map(selected)
        requirement_terms: list[set[str]] = []
        for requirement in plan_data.get("information_requirements", []):
            if not isinstance(requirement, dict):
                continue
            searchable = " ".join(
                (
                    str(requirement.get("requirement_description") or ""),
                    str(requirement.get("specific_question_to_answer") or ""),
                )
            )
            terms = _answer_signal_tokens(searchable)
            if terms:
                requirement_terms.append(terms)

        # Keep paragraph structure and short headings so qualifiers such as
        # "Finding", "Status", and "Action" stay attached to their evidence.
        source_records: dict[str, dict[str, Any]] = {}
        for document in selected:
            source = source_label_for_document(document, source_labels)
            content = str(document.page_content or "")
            frontmatter = re.match(
                r"\A\s*---\s*\r?\n.*?\r?\n---\s*(?:\r?\n|$)",
                content,
                flags=re.DOTALL,
            )
            if frontmatter:
                content = content[frontmatter.end() :]
            content = "\n\n".join(_evidence_text_blocks(content))

            blocks: list[tuple[str, str]] = []
            current_lines: list[str] = []
            pending_heading = ""
            current_heading = ""

            def flush_block() -> None:
                nonlocal current_lines, current_heading
                value = " ".join(
                    part.strip() for part in current_lines if part.strip()
                ).strip()
                if value:
                    blocks.append((current_heading, value))
                current_lines = []
                current_heading = ""

            for line in content.splitlines():
                stripped = line.strip()
                if not stripped:
                    flush_block()
                    continue
                heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
                if heading:
                    flush_block()
                    pending_heading = heading.group(1).strip()
                    continue
                if re.match(
                    r"^(?:document_id|synthetic)\s*:",
                    stripped,
                    flags=re.IGNORECASE,
                ):
                    continue
                bullet = re.match(r"^\s*[-*]\s+(.+)$", line)
                if bullet:
                    flush_block()
                    current_heading = pending_heading
                    current_lines.append(bullet.group(1).strip())
                    pending_heading = ""
                    flush_block()
                    continue
                if pending_heading:
                    current_heading = pending_heading
                    pending_heading = ""
                current_lines.append(stripped)
            flush_block()

            metadata = document.metadata or {}
            temporal = temporal_metadata_for_document(document)
            record_date_labels = temporal.get("record_dates", [])
            record_date_anchors = [
                anchor for anchor in extract_date_anchors(" ".join(record_date_labels))
            ]
            scope_ids = {
                value.casefold()
                for value in extract_identifier_mentions(
                    " ".join(
                        (
                            str(document.page_content or ""),
                            str(metadata.get("filename", "")),
                            str(metadata.get("source_file", "")),
                            str(metadata.get("section_path", "")),
                        )
                    )
                )
            }
            supports_requested_date = any(
                document_supports_date_anchor(document, anchor)
                for anchor in query_dates
            )
            date_and_facet_match = supports_requested_date and bool(
                query_tokens.intersection(_coverage_tokens(content))
            )
            linked_identifier_hits = (
                metadata.get("query_linked_identifier_hits", []) or []
            )
            if query_ids and not (
                query_ids.intersection(scope_ids)
                or linked_identifier_hits
                or date_and_facet_match
            ):
                continue
            record = source_records.setdefault(
                source,
                {
                    "source": source,
                    "date_labels": list(record_date_labels),
                    "date_anchors": list(record_date_anchors),
                    "document_type": (temporal.get("document_types") or [""])[0],
                    "candidate_excerpts": [],
                },
            )
            record["date_labels"] = list(
                dict.fromkeys(record["date_labels"] + list(record_date_labels))
            )
            record["date_anchors"] = list(
                dict.fromkeys(record["date_anchors"] + record_date_anchors)
            )

            for heading, block in blocks:
                # Corpus descriptions explain how records are organized; they
                # are not evidence about the event described by those records.
                if _EXPOSITORY_BLOCK_PATTERN.search(block):
                    continue
                block_terms = _answer_signal_tokens(" ".join((heading, block)))
                if len(block_terms) < 4:
                    continue
                # Keep short paragraphs intact. For long ones, score adjacent
                # sentence windows so a quote remains bounded without cutting
                # through a sentence or dropping its qualification.
                excerpts = [block] if len(block) <= 560 else []
                if not excerpts:
                    sentences = [
                        item.strip()
                        for item in re.split(r"(?<=[.!?])\s+", block)
                        if item.strip()
                    ]
                    for index, sentence in enumerate(sentences):
                        if len(sentence) <= 560:
                            excerpts.append(sentence)
                        if index + 1 < len(sentences):
                            pair = sentence + " " + sentences[index + 1]
                            if len(pair) <= 560:
                                excerpts.append(pair)
                    if not excerpts and len(block) <= 900:
                        excerpts.append(block)

                for excerpt in excerpts:
                    # Chunk boundaries can cut a sentence mid-phrase. Avoid
                    # displaying a quote that ends in a dangling connector.
                    tail = excerpt.rstrip(" .!?;,:\"'”’").casefold()
                    if re.search(
                        r"\b(?:in|on|at|to|from|with|of|for|the|a|an|and|or|by|that|which|whose|its|their)$",
                        tail,
                    ):
                        continue
                    excerpt_terms = _answer_signal_tokens(excerpt)
                    if len(excerpt_terms) < 4:
                        continue
                    scoring_terms = _answer_signal_tokens(" ".join((heading, excerpt)))
                    query_overlap = len(query_tokens.intersection(scoring_terms))
                    requirement_overlap = max(
                        (
                            len(terms.intersection(excerpt_terms))
                            / max(1.0, math.sqrt(len(terms)))
                            for terms in requirement_terms
                        ),
                        default=0.0,
                    )
                    facet_match = any(
                        bool(terms)
                        and len(terms.intersection(excerpt_terms)) >= min(2, len(terms))
                        for terms in requirement_terms
                    )
                    excerpt_ids = {
                        value.casefold()
                        for value in extract_identifier_mentions(
                            " ".join((heading, excerpt))
                        )
                    }
                    id_match = bool(query_ids.intersection(excerpt_ids))
                    excerpt_date_match = bool(
                        set(
                            extract_date_anchors(" ".join((heading, excerpt)))
                        ).intersection(query_dates)
                    )
                    linked_anchor = bool(linked_identifier_hits)
                    if query_ids and not (
                        id_match
                        or excerpt_date_match
                        or (linked_anchor and facet_match)
                        or (query_overlap >= 2 and requirement_overlap >= 0.5)
                    ):
                        continue
                    if query_overlap < 1 and not facet_match:
                        continue
                    score = (
                        query_overlap / max(1.0, math.sqrt(max(1, len(query_tokens))))
                        + min(1.0, requirement_overlap) * 0.8
                        + (1.5 if id_match else 0.0)
                        + (1.0 if excerpt_date_match else 0.0)
                    )
                    record["candidate_excerpts"].append(
                        {
                            "text": excerpt,
                            "score": score,
                            "term_hits": query_overlap,
                            "requirement_overlap": requirement_overlap,
                            "date_match": excerpt_date_match,
                            "terms": scoring_terms,
                        }
                    )

        # Keep one primary excerpt from each source, then allow a small number
        # of distinct supporting excerpts when a source has multiple selected
        # chunks. This preserves source diversity without dropping all but one
        # useful passage from a multi-section record.
        primary: list[dict[str, Any]] = []
        secondary: list[dict[str, Any]] = []
        for record in source_records.values():
            candidates_for_source = sorted(
                record["candidate_excerpts"],
                key=lambda item: (
                    -item["score"],
                    -item["term_hits"],
                    -len(item["text"]),
                    item["text"],
                ),
            )
            if not candidates_for_source:
                continue
            best = candidates_for_source[0]
            primary.append({**record, **best})
            added_for_source = 1
            selected_from_source = [best]
            for candidate in candidates_for_source[1:]:
                if added_for_source >= 3:
                    break
                if not (
                    candidate["term_hits"] > 0
                    or candidate["requirement_overlap"] > 0
                    or candidate["date_match"]
                ):
                    continue
                max_overlap = max(
                    (
                        len(existing["terms"].intersection(candidate["terms"]))
                        / max(1, len(existing["terms"].union(candidate["terms"])))
                    )
                    for existing in selected_from_source
                )
                if max_overlap >= 0.75:
                    continue
                secondary.append({**record, **candidate})
                selected_from_source.append(candidate)
                added_for_source += 1

        def record_order(row: dict[str, Any]) -> tuple[Any, ...]:
            anchors = row.get("date_anchors", [])
            if not anchors:
                return (1, 9999, 12, 31, str(row.get("source", "")).casefold())
            month, day, year = min(
                anchors,
                key=lambda value: (
                    value[2] if value[2] is not None else 9999,
                    value[0],
                    value[1],
                ),
            )
            return (
                0,
                year if year is not None else 9999,
                month,
                day,
                str(row.get("source", "")).casefold(),
            )

        secondary.sort(
            key=lambda row: (
                -row["score"],
                -row["term_hits"],
                str(row["source"]).casefold(),
                row["text"],
            )
        )
        max_excerpt_count = min(
            self.fast_mode_max_excerpts,
            max(len(selected), len(source_records) + 1),
        )
        ranked = primary + secondary[: max(0, max_excerpt_count - len(primary))]
        ranked.sort(
            key=lambda row: (
                record_order(row),
                -row["score"],
                str(row["text"]),
            )
        )
        if ranked:
            dated_groups: dict[str, list[str]] = {}
            for row in ranked:
                date_labels = row.get("date_labels", [])
                date_key = date_labels[0] if date_labels else ""
                dated_groups.setdefault(date_key, [])
                if row["text"] not in dated_groups[date_key]:
                    dated_groups[date_key].append(row["text"])
            answer_paragraphs = []
            for date_label, excerpts in dated_groups.items():
                quoted_text = "; ".join(f"“{excerpt}”" for excerpt in excerpts)
                record_noun = "record" if len(excerpts) == 1 else "records"
                verb = "states" if len(excerpts) == 1 else "state"
                if date_label:
                    lead = f"On {date_label}, the {record_noun} {verb}"
                else:
                    lead = f"The undated {record_noun} {verb}"
                paragraph = f"{lead}: {quoted_text}"
                if not excerpts[-1].rstrip().endswith((".", "?", "!")):
                    paragraph += "."
                answer_paragraphs.append(paragraph)
            answer = "\n\n".join(answer_paragraphs)
        else:
            answer = (
                "No source passages were selected, so no factual answer can be given."
            )

        elapsed = time.perf_counter() - started
        record_timing(
            "fast_extractive_answer",
            elapsed,
            status="ok" if ranked else "no_selected_passages",
            query_id=state.get("query_id", ""),
            excerpt_count=len(ranked),
            model_calls=0,
            token_usage=0,
        )
        record_timing(
            "answer_generation",
            elapsed,
            status="ok" if ranked else "no_selected_passages",
            query_id=state.get("query_id", ""),
            mode="extractive_fast",
            model_calls=0,
        )

        diagnostics = {
            "status": "extractive_fast" if ranked else "no_selected_passages",
            "validation_enabled": bool(state.get("grounding_validation_enabled", False)),
            "validation_disabled": not bool(state.get("grounding_validation_enabled", False)),
            "deterministic_validation_status": (
                "not_applicable_extractively_grounded"
                if state.get("grounding_validation_enabled", False)
                else "disabled"
            ),
            "semantic_evidence_review_enabled": False,
            "semantic_evidence_review_status": "not_applicable_extractive_fast",
            "answer_model_attempts": 0,
            "evidence_binding_status": "skipped_no_model_calls",
            "answer_composition_mode": "chronological_prose_from_selected_source_text",
            "selected_source_count": len(source_records),
            "source_labels_used": list(dict.fromkeys(row["source"] for row in ranked)),
            "source_excerpt_count": len(ranked),
            "answer_model_token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
        }
        return {
            "generation": answer,
            "count": current_count,
            "documents": selected,
            "selected_evidence": selected,
            "evidence_selection_status": selection_status,
            "query_plan": plan_data,
            "query_understanding_status": state.get(
                "query_understanding_status", "unknown"
            ),
            "grounding_validation_enabled": bool(
                state.get("grounding_validation_enabled", False)
            ),
            "query_understanding_enabled": bool(
                state.get("query_understanding_enabled", False)
            ),
            "planner_status": state.get("planner_status", "unknown"),
            "evidence_coverage": {},
            "retrieval_counts": state.get("retrieval_counts", {}),
            "graph_retrieval_counts": state.get("graph_retrieval_counts", {}),
            "selected_chunk_count": len(selected),
            "vector_findings": vector_findings,
            "graph_findings": graph_findings,
            "vector_status": state.get("vector_status", "unknown"),
            "graph_status": state.get("graph_status", "unknown"),
            "vector_errors": state.get("vector_errors", []),
            "graph_errors": state.get("graph_errors", []),
            "vector_debug": state.get("vector_debug", []),
            "graph_debug": state.get("graph_debug", []),
            "generation_status": "ok" if ranked else "error",
            "generation_error": "" if ranked else "No source passages were selected.",
            "generation_finish_reason": "extractive_fast",
            "generation_token_usage": {},
            "generation_diagnostics": diagnostics,
            "previous_generation": "",
            "generation_history": [],
            "system_confidence": state.get(
                "system_confidence", "retrieved source excerpts"
            ),
            "evaluation_status": "pending",
            "evaluation_reason": "RAGAS is scheduled after the answer is returned.",
            "evaluation_metric_errors": [],
            "context_relevance_score": None,
            "faithfulness_score": None,
            "answer_coverage_score": None,
        }

    def _invoke_evidence_review(
        self,
        prompt_text: str,
        role: str,
        token_limit: int,
        claim_count: int,
    ) -> tuple[str, str, dict[str, int | float]]:
        model = getattr(self, "evidence_review_llm", None) or getattr(self, "llm", None)
        if model is None:
            raise RuntimeError("Evidence-review model is not configured")
        model_name = str(
            getattr(self, "evidence_review_model_name", "")
            or getattr(model, "model_name", "")
            or ""
        )
        kwargs = _grounded_claims_model_kwargs(model_name) or {}
        bind = getattr(model, "bind", None)
        if callable(bind):
            review_model = bind(max_tokens=int(token_limit), **kwargs)
        else:
            configured_limit = getattr(model, "max_tokens", None)
            if configured_limit is not None and int(configured_limit) < int(
                token_limit
            ):
                raise RuntimeError(
                    "Evidence-review model cannot apply the configured per-call output budget"
                )
            review_model = model
        started = time.perf_counter()
        try:
            response = review_model.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a source-evidence reviewer. Return only the JSON object requested. "
                            "Preserve exact claim indexes and never rewrite claim text."
                        )
                    ),
                    HumanMessage(content=prompt_text),
                ]
            )
            content = _response_text(response)
            finish_reason = _response_finish_reason(response)
            usage = _response_usage(response)
            record_timing(
                "evidence_review_model_call",
                time.perf_counter() - started,
                status="ok",
                finish_reason=finish_reason,
                model_role=role,
                claim_count=claim_count,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                total_tokens=usage.get("total_tokens"),
                output_token_limit=token_limit,
            )
            return content, finish_reason, usage
        except Exception as exc:
            record_timing(
                "evidence_review_model_call",
                time.perf_counter() - started,
                status="error",
                finish_reason="provider_error",
                model_role=role,
                claim_count=claim_count,
                error_type=type(exc).__name__,
                output_token_limit=token_limit,
            )
            raise

    def _review_all_claims(
        self,
        question: str,
        review_items: list[dict[str, Any]],
        source_evidence: str,
        usage_totals: dict[str, int | float],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Review immutable claims in bounded batches against their selected sources."""
        binding_prompt = getattr(self, "evidence_binding_prompt", None)
        if binding_prompt is None:
            raise EvidenceReviewError(
                "The all-claim evidence-review prompt is required",
                {
                    "expected_claim_indexes": [
                        item["claim_index"] for item in review_items
                    ],
                    "returned_claim_indexes": [],
                    "missing_claim_indexes": [
                        item["claim_index"] for item in review_items
                    ],
                    "retry_attempts": 0,
                },
            )

        expected = [int(item["claim_index"]) for item in review_items]
        items_by_index = {int(item["claim_index"]): item for item in review_items}
        batch_size = max(1, int(getattr(self, "evidence_review_batch_size", 8)))
        retry_limit = max(
            0, min(2, int(getattr(self, "evidence_review_retry_attempts", 1)))
        )
        base_tokens = max(
            256, int(getattr(self, "evidence_review_max_output_tokens", 512))
        )
        retry_tokens = max(
            base_tokens,
            int(getattr(self, "evidence_review_retry_max_output_tokens", base_tokens)),
        )
        diagnostics: dict[str, Any] = {
            "expected_claim_indexes": expected,
            "returned_claim_indexes": [],
            "missing_claim_indexes": expected[:],
            "review_batch_count": 0,
            "retry_attempts": 0,
            "claim_batches": [],
            "finish_reasons": [],
        }
        accepted: dict[int, dict[str, Any]] = {}

        def format_binding_prompt(
            items: list[dict[str, Any]], retry_note: str = ""
        ) -> str:
            rendered = binding_prompt.format(
                question=question,
                claims_to_review=json.dumps(items, ensure_ascii=False),
                source_evidence=source_evidence,
            )
            if retry_note:
                rendered += "\n\nRETRY INSTRUCTION: " + retry_note
            return rendered

        def review_unit(requested: list[int], depth: int) -> dict[int, dict[str, Any]]:
            token_limit = base_tokens if depth == 0 else retry_tokens
            requested = list(dict.fromkeys(requested))
            prompt = format_binding_prompt(
                [items_by_index[index] for index in requested],
                "Return one complete binding for each of these indexes only: "
                + ", ".join(map(str, requested))
                + ".",
            )
            record = {"requested_claim_indexes": requested, "attempt": depth + 1}
            diagnostics["review_batch_count"] += 1
            try:
                content, finish_reason, usage = self._invoke_evidence_review(
                    prompt, "claim_binding", token_limit, len(requested)
                )
                for key, value in usage.items():
                    usage_totals[key] = usage_totals.get(key, 0) + value
                diagnostics["finish_reasons"].append(finish_reason)
                record["finish_reason"] = finish_reason
                record["output_tokens"] = usage.get("output_tokens")
                payload = _parse_json_object(content)
                bindings = payload.get("bindings")
                if not isinstance(bindings, list):
                    raise ValueError("Evidence reviewer omitted the bindings array")
            except Exception as exc:
                record["schema_error"] = f"{type(exc).__name__}: {exc}"
                diagnostics["claim_batches"].append(record)
                if depth >= retry_limit:
                    raise EvidenceReviewError(
                        f"Evidence review failed for claim indexes {requested}: {exc}",
                        diagnostics,
                    ) from exc
                diagnostics["retry_attempts"] += 1
                retry_groups = (
                    [[index] for index in requested]
                    if len(requested) > 1
                    else [requested]
                )
                result: dict[int, dict[str, Any]] = {}
                for group in retry_groups:
                    result.update(review_unit(group, depth + 1))
                return result

            seen: set[int] = set()
            current: dict[int, dict[str, Any]] = {}
            invalid: set[int] = set()
            unknown = False
            duplicate: set[int] = set()
            for binding in bindings:
                if not isinstance(binding, dict):
                    invalid.update(requested)
                    continue
                index = binding.get("claim_index")
                if isinstance(index, bool) or not isinstance(index, int):
                    invalid.update(requested)
                    continue
                if index not in requested:
                    unknown = True
                    continue
                if index in seen:
                    duplicate.add(index)
                    current.pop(index, None)
                    continue
                seen.add(index)
                status = str(binding.get("support_status", "")).strip().casefold()
                evidence = binding.get("evidence")
                date_refs = binding.get("date_references", [])
                reason = binding.get("support_reason", "")
                echoed = binding.get("claim_text", binding.get("text"))
                original = str(items_by_index[index].get("text", ""))
                valid_evidence = evidence is None or (
                    isinstance(evidence, list)
                    and all(
                        isinstance(row, dict)
                        and isinstance(row.get("source"), str)
                        and isinstance(row.get("quote"), str)
                        for row in evidence
                    )
                )
                if (
                    status not in {"supported", "unsupported"}
                    or not isinstance(reason, str)
                    or not valid_evidence
                    or (evidence is not None and not evidence)
                    or not isinstance(date_refs, list)
                    or (echoed is not None and echoed != original)
                ):
                    invalid.add(index)
                    continue
                current[index] = binding

            if unknown:
                record["schema_error"] = (
                    "Evidence reviewer returned unknown claim indexes"
                )
                current.clear()
                invalid.update(requested)
            if duplicate:
                record["duplicate_claim_indexes"] = sorted(duplicate)
                for index in duplicate:
                    current.pop(index, None)
                    invalid.add(index)
            pending = sorted((set(requested) - set(current)) | invalid)
            record["returned_claim_indexes"] = sorted(current)
            record["missing_claim_indexes"] = pending
            record["token_limit"] = token_limit
            diagnostics["claim_batches"].append(record)
            record_timing(
                "evidence_review_batch",
                0.0,
                status=(
                    "incomplete" if pending or finish_reason == "length" else "complete"
                ),
                finish_reason=finish_reason,
                model_role="claim_binding",
                claim_count=len(requested),
                expected_claim_count=len(requested),
                returned_claim_count=len(current),
                missing_claim_indexes=",".join(map(str, pending)),
                review_retries=depth,
            )

            if finish_reason == "length":
                # No binding from a provider-truncated response is counted as
                # complete. Retry the requested indexes and split them into
                # single-claim calls when the batch was larger.
                record["provider_reported_missing_claim_indexes"] = pending[:]
                current.clear()
                pending = requested
                record["retry_claim_indexes"] = pending
                record["schema_error"] = (
                    "Provider reported a length stop; returned bindings were not accepted"
                )

            if not pending and finish_reason != "length":
                return current
            if depth >= retry_limit:
                raise EvidenceReviewError(
                    "Evidence reviewer returned an incomplete batch; missing or invalid claim indexes "
                    f"{pending}. Finish reason: {finish_reason}.",
                    diagnostics,
                )
            diagnostics["retry_attempts"] += 1
            if finish_reason == "length" and len(pending) > 1:
                retry_groups = [[index] for index in pending]
            else:
                retry_groups = [[index] for index in pending]
            result = dict(current)
            for group in retry_groups:
                result.update(review_unit(group, depth + 1))
            return result

        try:
            for offset in range(0, len(expected), batch_size):
                batch = expected[offset : offset + batch_size]
                accepted.update(review_unit(batch, 0))
        except EvidenceReviewError as exc:
            returned = sorted(accepted)
            diagnostics["returned_claim_indexes"] = returned
            diagnostics["missing_claim_indexes"] = sorted(set(expected) - set(returned))
            diagnostics["expected_claim_indexes"] = expected
            diagnostics["retry_attempts"] = int(diagnostics.get("retry_attempts", 0))
            raise EvidenceReviewError(str(exc), diagnostics) from exc

        diagnostics["returned_claim_indexes"] = sorted(accepted)
        diagnostics["missing_claim_indexes"] = sorted(set(expected) - set(accepted))
        if (
            diagnostics["missing_claim_indexes"]
            or diagnostics["returned_claim_indexes"] != expected
        ):
            raise EvidenceReviewError(
                "Evidence review did not account for every original claim index exactly once",
                diagnostics,
            )

        result = {"bindings": [accepted[index] for index in expected]}
        diagnostics["review_retries"] = diagnostics["retry_attempts"]
        diagnostics["finish_reason"] = (
            diagnostics["finish_reasons"][-1]
            if diagnostics["finish_reasons"]
            else "unavailable"
        )
        return result, diagnostics

    @staticmethod
    def _validate_grounded_claims(
        raw_response: str,
        documents: list[Document],
        max_quote_chars: int = 1800,
        question: str = "",
        allow_partial: bool = False,
    ) -> tuple[str, str]:
        """Validate exact quotes and typed source provenance for factual claims.

        ``question`` remains in the wrapper signature for compatibility, but the
        validator deliberately does not treat user-supplied dates as evidence.
        """
        return validate_grounded_claims(
            raw_response,
            documents,
            question=question,
            max_quote_chars=max_quote_chars,
            allow_partial=allow_partial,
        )

    @staticmethod
    def _has_unfinished_formatting(text: str) -> bool:
        """Reject dangling Markdown delimiters instead of presenting a broken answer."""
        value = (text or "").rstrip()
        return (
            value.endswith("**")
            and value.count("**") % 2 == 1
            or value.endswith("__")
            and value.count("__") % 2 == 1
            or value.endswith("```")
            and value.count("```") % 2 == 1
        )

    @log_latency
    def evaluate_answer(self, state: GraphState) -> dict[str, Any]:
        """Score each generated answer, including the supervisor's corrected answer."""
        generation = str(state.get("generation", ""))
        fast_mode = self._fast_mode_for_state(state)
        if state.get("generation_status") == "no_evidence":
            evaluation = {
                "status": "skipped",
                "reason": "No retrieved evidence was available for evaluation.",
            }
        elif state.get("generation_status") not in {"ok", "partial"} or not generation:
            evaluation = {
                "status": "skipped",
                "reason": "Evaluation requires a non-empty answer.",
            }
        elif self.ragas_evaluator:
            started = time.perf_counter()
            try:
                evaluation = self.ragas_evaluator.evaluate(
                    state.get("question", ""),
                    generation,
                    list(state.get("selected_evidence", [])),
                    metric_names=_ragas_metric_names_for_mode(fast_mode),
                )
            except Exception as exc:
                evaluation = {"status": "error", "reason": str(exc)}
                logger.exception("RAGAS answer evaluation failed")
            record_timing(
                "ragas_evaluation",
                time.perf_counter() - started,
                status=evaluation.get("status"),
            )
        else:
            evaluation = {
                "status": "unavailable",
                "reason": self.evaluator_error or "RAGAS unavailable",
            }

        status = str(evaluation.get("status", "unavailable"))
        usable = status in {"ok", "partial"}
        faithfulness = evaluation.get("faithfulness") if usable else None
        answer_coverage = evaluation.get("answer_coverage") if usable else None
        context_relevance = evaluation.get("context_relevance") if usable else None
        metric_error_details = evaluation.get("metric_error_details", {})
        metric_warnings = evaluation.get("metric_warnings", {})
        history = list(state.get("evaluation_history", []))
        history.append(
            {
                "attempt": int(state.get("count", 0)),
                "status": status,
                "context_relevance": context_relevance,
                "faithfulness": faithfulness,
                "answer_coverage": answer_coverage,
                "metric_errors": evaluation.get("metric_errors", []),
            }
        )
        return {
            "evaluation_status": status,
            "evaluation_history": history,
            "evaluation_reason": evaluation.get("reason", ""),
            "evaluation_metric_errors": evaluation.get("metric_errors", []),
            "evaluation_metric_error_details": metric_error_details,
            "evaluation_metric_warnings": metric_warnings,
            "evaluation_metric_diagnostics": evaluation.get("metric_diagnostics", {}),
            "evaluation_metrics_requested": evaluation.get(
                "requested_metrics", _ragas_metric_names_for_mode(fast_mode)
            ),
            "evaluation_metrics_evaluated": evaluation.get("evaluated_metrics", []),
            "evaluation_metrics_not_run": evaluation.get(
                "metrics_not_run", _ragas_metric_names_for_mode(fast_mode)
            ),
            "evaluation_metrics_not_requested": evaluation.get(
                "not_requested_metrics",
                [
                    name
                    for name in _NORMAL_RAGAS_METRICS
                    if name not in _ragas_metric_names_for_mode(fast_mode)
                ],
            ),
            "evaluation_duration_seconds": evaluation.get(
                "evaluation_duration_seconds"
            ),
            "context_relevance_score": context_relevance,
            "faithfulness_score": faithfulness,
            "answer_coverage_score": answer_coverage,
        }

    def _retrieve_anchor_supplemental_candidates(
        self, state: GraphState, known_documents: dict[str, Document]
    ) -> tuple[list[Document], list[str]]:
        """Run one bounded retrieval pass over unresolved explicit query anchors.

        The query is assembled from identifiers and dates stated by the user,
        plus identifiers explicitly co-mentioned in retrieved passages that
        match a requested identifier. This lets the system follow source-linked
        records without a fixed document taxonomy or a per-facet search loop.
        """
        if self.retriever is None or not hasattr(self.retriever, "retrieve"):
            return [], []
        question = str(state.get("question", "") or "")
        target_ids = list(dict.fromkeys(extract_identifier_mentions(question)))
        date_anchors = extract_date_anchors(question)
        if not target_ids and not date_anchors:
            return [], []

        counts = state.get("retrieval_counts", {}) or {}
        already_added = max(
            0, int(counts.get("supplemental_unique_candidates", 0) or 0)
        )
        remaining_global = max(0, self.supplemental_global_unique_limit - already_added)
        reserve = min(
            int(
                getattr(
                    self,
                    "answer_review_supplemental_reserve",
                    (getattr(self, "retrieval_config", {}) or {}).get(
                        "answer_review_supplemental_reserve", 4
                    ),
                )
            ),
            remaining_global,
        )
        remaining_budget = max(0, remaining_global - reserve)
        if remaining_budget <= 0:
            return [], []

        target_set = {value.casefold() for value in target_ids}
        source_ids: set[str] = set()
        linked_ids: set[str] = set()
        known_date_hits: set[tuple[int, int, int | None]] = set()
        for document in known_documents.values():
            source_ids.update(_document_source_ids(document))
            if any(
                anchor
                for anchor in date_anchors
                if document_supports_date_anchor(document, anchor)
            ):
                known_date_hits.update(
                    anchor
                    for anchor in date_anchors
                    if document_supports_date_anchor(document, anchor)
                )
            body_ids = {
                value.casefold()
                for value in extract_identifier_mentions(
                    str(document.page_content or "")
                )
            }
            if body_ids.intersection(target_set):
                linked_ids.update(
                    body_ids - target_set - _document_source_ids(document)
                )

        # Search only when at least one explicitly named date lacks a candidate
        # or a source-linked identifier has no corresponding source document.
        missing_dates = [
            anchor for anchor in date_anchors if anchor not in known_date_hits
        ]
        missing_linked_ids = sorted(linked_ids - source_ids)
        if not missing_dates and not missing_linked_ids:
            return [], []

        query_terms = list(target_ids)
        query_terms.extend(format_date_anchor(value) for value in date_anchors)
        query_terms.extend(value.upper() for value in missing_linked_ids)
        targeted_query = " ".join(
            dict.fromkeys(
                normalize_unicode_text(value).strip()
                for value in query_terms
                if str(value).strip()
            )
        )
        if not targeted_query:
            return [], []

        plan = {
            "plan_id": "explicit_anchor_expansion",
            "plan_type": "explicit_anchor_expansion",
            "sub_query": targeted_query,
            "entities": target_ids + missing_linked_ids,
        }
        errors: list[str] = []
        additions: dict[str, Document] = {}
        try:
            retrieval = self.retriever.retrieve(
                targeted_query,
                plan,
                candidate_k=self.supplemental_candidate_k,
                defer_reranking=True,
            )
            ranked = retrieval.get("reranked_candidates") or retrieval.get(
                "reranked_docs", []
            )
            for candidate in ranked:
                key = candidate_identity(candidate)
                if key in known_documents or key in additions:
                    continue
                metadata = dict(candidate.metadata or {})
                searchable = " ".join(
                    (
                        str(candidate.page_content or ""),
                        str(metadata.get("filename", "")),
                        str(metadata.get("source_file", "")),
                        str(metadata.get("source_uri", "")),
                        str(metadata.get("section_path", "")),
                    )
                )
                candidate_ids = {
                    value.casefold()
                    for value in extract_identifier_mentions(searchable)
                }
                metadata["query_entity_match"] = (
                    bool(candidate_ids.intersection(target_set)) if target_set else None
                )
                metadata["query_entity_ids"] = sorted(
                    candidate_ids.intersection(target_set)
                )
                metadata["query_linked_identifier_hits"] = sorted(
                    candidate_ids.intersection(linked_ids)
                )
                metadata["supplemental_candidate"] = True
                metadata["supplemental_reason"] = (
                    "explicit entity/date/source-link anchor gap"
                )
                metadata["retrieval_plan_ids"] = list(
                    dict.fromkeys(
                        list(metadata.get("retrieval_plan_ids", [])) + [plan["plan_id"]]
                    )
                )
                metadata["retrieval_sources"] = sorted(
                    set(metadata.get("retrieval_sources", [])) | {"vector"}
                )
                additions[key] = Document(
                    page_content=candidate.page_content, metadata=metadata
                )
                known_documents[key] = additions[key]
                if len(additions) >= remaining_budget:
                    break
            for item in retrieval.get("errors", []):
                errors.append(
                    f"{item.get('stage', 'retrieval')}: {item.get('error', item)}"
                )
        except Exception as exc:
            errors.append(f"anchor_supplemental: {type(exc).__name__}: {exc}")
            logger.exception("Explicit-anchor supplemental retrieval failed")

        record_timing(
            "explicit_anchor_supplemental_retrieval",
            0.0,
            status=(
                "ok"
                if additions and not errors
                else ("partial" if errors else "no_new_candidates")
            ),
            query_id=state.get("query_id", ""),
            query_chars=len(targeted_query),
            candidate_count=len(additions),
            missing_date_count=len(missing_dates),
            missing_linked_id_count=len(missing_linked_ids),
        )
        return list(additions.values()), errors

    def _retrieve_supplemental_candidates(
        self,
        state: GraphState,
        known_documents: dict[str, Document],
    ) -> tuple[list[Document], list[str]]:
        """Search once using only information requirements judged unsupported."""
        plan_data = state.get("query_plan") or state.get("query_analysis", {}).get(
            "structured_plan", {}
        )
        coverage_rows = (state.get("evidence_coverage") or {}).get("requirements", [])
        counts = state.get("retrieval_counts", {}) or {}
        already_added = max(
            0, int(counts.get("supplemental_unique_candidates", 0) or 0)
        )
        remaining_global = max(0, self.supplemental_global_unique_limit - already_added)
        # The explicit-anchor pass already leaves the configured reserve for
        # this semantic coverage pass. Do not subtract the same reserve again.
        remaining_budget = remaining_global
        if remaining_budget == 0:
            return [], []
        unsupported = {
            str(item.get("requirement_id"))
            for item in coverage_rows
            if item.get("supported") is False
        }
        requirements = [
            item
            for item in plan_data.get("information_requirements", [])
            if str(item.get("requirement_id")) in unsupported
            and _is_required_information(item)
        ]
        if not requirements:
            return [], []
        entity_map = {
            str(item.get("original_mention", "")): item
            for item in plan_data.get("entities", [])
            if isinstance(item, dict)
        }
        event_map = {
            str(item.get("event_description", "")): item
            for item in plan_data.get("event_references", [])
            if isinstance(item, dict)
        }
        date_map = {
            str(item.get("original_date_expression", "")): item
            for item in plan_data.get("temporal_constraints", [])
            if isinstance(item, dict)
        }
        targeted_parts = []
        for requirement in requirements:
            targeted_parts.append(
                str(
                    requirement.get("specific_question_to_answer")
                    or requirement.get("requirement_description")
                    or ""
                )
            )
            for mention in requirement.get("associated_entities", []):
                if mention in entity_map:
                    targeted_parts.append(mention)
            for event in requirement.get("associated_events", []):
                targeted_parts.append(
                    event_map.get(event, {}).get("event_description", event)
                )
            for date in requirement.get("associated_temporal_constraints", []):
                targeted_parts.append(
                    date_map.get(date, {}).get("original_date_expression", date)
                )
        targeted_query = " ".join(
            dict.fromkeys(part.strip() for part in targeted_parts if part.strip())
        )
        if not targeted_query:
            return [], []
        plans = state.get("query_analysis", {}).get("decomposition", []) or [
            {
                "sub_query": state.get("question", ""),
                "entities": [],
            }
        ]
        # One bounded supplemental query, synthesized from actual uncovered
        # requirements rather than replaying the original question.
        target_plans = [
            next(
                (
                    plan
                    for plan in plans
                    if plan.get("plan_type") == "original_question"
                ),
                plans[0],
            )
        ]
        target_plans[0] = dict(
            target_plans[0], sub_query=targeted_query, plan_id="uncovered_requirements"
        )

        supplemental_vector: dict[str, Document] = {}
        errors: list[str] = []

        for plan in target_plans:
            if len(supplemental_vector) >= remaining_budget:
                break
            query = str(plan.get("sub_query") or state.get("question", ""))
            if self.retriever is None or not hasattr(self.retriever, "retrieve"):
                continue
            try:
                retrieval = self.retriever.retrieve(
                    query,
                    plan,
                    candidate_k=self.supplemental_candidate_k,
                    defer_reranking=True,
                )
                ranked = retrieval.get("reranked_candidates") or retrieval.get(
                    "reranked_docs", []
                )
                for candidate in ranked:
                    key = candidate_identity(candidate)
                    metadata = dict(candidate.metadata or {})
                    explicit_entities = state.get("query_analysis", {}).get(
                        "entities", []
                    )
                    if explicit_entities:
                        searchable = " ".join(
                            (
                                candidate.page_content,
                                str(metadata.get("filename", "")),
                                str(metadata.get("source", "")),
                                str(metadata.get("document_id", "")),
                            )
                        )
                        metadata["query_entity_match"] = any(
                            re.search(
                                r"(?<![A-Za-z0-9])"
                                + re.escape(str(entity))
                                + r"(?![A-Za-z0-9])",
                                searchable,
                                re.IGNORECASE,
                            )
                            for entity in explicit_entities
                        )
                    else:
                        metadata["query_entity_match"] = None
                    plan_id = str(plan.get("plan_id") or "supplemental")
                    metadata["retrieval_sources"] = list(
                        dict.fromkeys(
                            list(metadata.get("retrieval_sources", [])) + ["vector"]
                        )
                    )

                    existing = known_documents.get(key) or supplemental_vector.get(key)
                    if existing is not None:
                        existing_metadata = existing.metadata
                        search_plans = existing_metadata.setdefault(
                            "supplemental_search_plan_ids", []
                        )
                        if plan_id not in search_plans:
                            search_plans.append(plan_id)
                        sources = set(existing_metadata.get("retrieval_sources", []))
                        sources.add("vector")
                        existing_metadata["retrieval_sources"] = sorted(sources)
                        continue

                    origins = list(metadata.get("retrieval_plan_ids", []))
                    if plan_id not in origins:
                        origins.append(plan_id)
                    metadata["retrieval_plan_ids"] = origins
                    metadata["supplemental_candidate"] = True

                    supplemental_vector[key] = Document(
                        page_content=candidate.page_content, metadata=metadata
                    )
                    known_documents[key] = supplemental_vector[key]
                    if len(supplemental_vector) >= remaining_budget:
                        break

                for item in retrieval.get("errors", []):
                    errors.append(
                        f"{item.get('stage', 'retrieval')}: {item.get('error', item)}"
                    )
            except Exception as exc:
                errors.append(f"vector: {type(exc).__name__}: {exc}")
                logger.exception("Supplemental vector retrieval failed")

        return list(supplemental_vector.values()), errors

    @log_latency
    def corrective_retrieval(self, state: GraphState) -> dict[str, Any]:
        """Preserve strong chunks and search only requirements judged unsupported."""
        previous = list(state.get("selected_evidence", []))
        context_score = state.get("context_relevance_score")
        faith_score = state.get("faithfulness_score")
        coverage_score = state.get("answer_coverage_score")
        context_low = (
            context_score is not None
            and context_score < self.context_relevance_retry_threshold
        )
        faith_low = (
            faith_score is not None and faith_score < self.faithfulness_retry_threshold
        )
        coverage_low = (
            coverage_score is not None
            and coverage_score < self.answer_coverage_retry_threshold
        )
        needs_correction = context_low or faith_low or coverage_low

        # Faithfulness measures support for the answer's claims. A low score
        # alone calls for a stricter answer from the same evidence, not another
        # broad retrieval round.
        if faith_low and not context_low and not coverage_low:
            status = state.get("evidence_selection_status", "unchanged")
            return {
                "selected_evidence": previous,
                "documents": previous,
                "evidence_selection_status": status,
                "retry_reason": (
                    "Faithfulness was below threshold. Regenerate from the same source passages, "
                    "preserve uncertainty, and remove unsupported statements."
                ),
                "corrective_retrieval_status": "no retrieval; faithfulness-only regeneration",
                "correction_action": "Regenerated the answer from the existing evidence without a second search.",
            }

        updated_vector_candidates = list(state.get("vector_candidate_docs", []))
        updated_graph_docs = list(state.get("graph_docs", []))
        updated_graph_findings = list(state.get("graph_findings", []))
        updated_vector_findings = list(state.get("vector_findings", []))
        updated_graph_debug = list(state.get("graph_debug", []))
        supplemental_count = 0
        if needs_correction:
            keep_fraction = self.coverage_keep_fraction if coverage_low else 1.0

            def relevance_score(document: Document) -> float:
                metadata = document.metadata or {}
                entity_priority = (
                    0.35 if metadata.get("query_entity_match", True) else 0.0
                )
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
                        state.get("question", ""),
                        [document.page_content for document in previous],
                    )
                    for document, score in zip(previous, correction_scores):
                        document.metadata["correction_relevance_score"] = float(score)
                except Exception:
                    logger.exception(
                        "Could not compute common-query correction relevance scores"
                    )

            ranked_previous = sorted(previous, key=relevance_score, reverse=True)
            if len(ranked_previous) > 1:
                keep_count = min(
                    len(ranked_previous) - 1,
                    max(1, math.ceil(len(ranked_previous) * keep_fraction)),
                )
            else:
                keep_count = len(ranked_previous)

            keep_by_id: dict[str, Document] = {}
            for document in ranked_previous:
                if len(keep_by_id) >= keep_count:
                    break
                keep_by_id.setdefault(candidate_identity(document), document)

            keep_docs = list(keep_by_id.values())
            keep_ids = set(keep_by_id)
            replace_docs = [
                doc
                for doc in ranked_previous
                if candidate_identity(doc) not in keep_ids
            ]
            weak_ids = {candidate_identity(doc) for doc in replace_docs}

            known_documents: dict[str, Document] = {}
            for document in (
                state.get("vector_candidate_docs", [])
                + state.get("vector_docs", [])
                + state.get("graph_docs", [])
                + previous
            ):
                known_documents.setdefault(candidate_identity(document), document)

            if coverage_low:
                supplemental_vector, supplemental_errors = (
                    self._retrieve_supplemental_candidates(state, known_documents)
                )
            else:
                supplemental_vector, supplemental_errors = [], []
            supplemental_count = len(supplemental_vector)
            updated_vector_candidates.extend(supplemental_vector)
            existing_vector_finding_ids = {
                str(item.get("evidence_id")) for item in updated_vector_findings
            }
            for document in supplemental_vector:
                evidence_id = candidate_identity(document)
                if evidence_id in existing_vector_finding_ids:
                    continue
                metadata = document.metadata or {}
                updated_vector_findings.append(
                    {
                        "evidence_id": evidence_id,
                        "source": metadata.get("filename")
                        or metadata.get("source")
                        or "Supplemental vector source",
                        "chunk_version_id": metadata.get("chunk_version_id"),
                        "page_number": metadata.get("page_number"),
                        "method": "Supplemental dense/BM25 retrieval + BGE reranking",
                        "score": metadata.get(
                            "rerank_score", metadata.get("rrf_score")
                        ),
                        "content": document.page_content[:1200],
                        "target_plan": ",".join(metadata.get("retrieval_plan_ids", [])),
                    }
                )
                existing_vector_finding_ids.add(evidence_id)
            updated_vector_findings = updated_vector_findings[:40]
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
                name
                for name, failed in (
                    ("context relevance", context_low),
                    ("faithfulness", faith_low),
                    ("answer coverage", coverage_low),
                )
                if failed
            )
            reason = (
                f"Low {failed_metrics} score(s). Preserved {len(keep_docs)} relevant chunk(s); "
                + (
                    f"ran one bounded search for uncovered query-plan requirements and replaced {len(replace_docs)} weaker chunk(s)."
                    if coverage_low
                    else f"reranked the existing candidate pool and replaced {len(replace_docs)} weaker chunk(s)."
                )
            )
            action = (
                f"Preserved {len(keep_docs)} chunk(s); added {supplemental_count} new candidate(s); "
                f"selected {len(selected)} chunk(s); changed evidence IDs={changed_count}."
            )
            status_parts = [selection_status]
            if coverage_low:
                status_parts.append(
                    "one global supplemental search for uncovered requirements"
                )
            if supplemental_errors:
                status_parts.append(
                    f"supplemental retrieval warnings={len(supplemental_errors)}"
                )
            status = "; ".join(status_parts)
            if supplemental_errors:
                logger.warning(
                    "Supplemental retrieval warnings: %s", supplemental_errors
                )
        else:
            selected = previous
            status = state.get("evidence_selection_status", "unchanged")
            reason = (
                "No measured low RAGAS score; no corrective retrieval was performed."
            )
            action = "No corrective pass required."

        retrieval_counts = dict(state.get("retrieval_counts", {}) or {})
        retrieval_counts["supplemental_unique_candidates"] = (
            int(retrieval_counts.get("supplemental_unique_candidates", 0) or 0)
            + supplemental_count
        )

        return {
            "selected_evidence": selected,
            "documents": selected,
            "vector_candidate_docs": updated_vector_candidates,
            "graph_docs": updated_graph_docs,
            "graph_findings": updated_graph_findings,
            "vector_findings": updated_vector_findings,
            "graph_debug": updated_graph_debug,
            "retrieval_counts": retrieval_counts,
            "evidence_selection_status": status,
            "retry_reason": reason,
            "corrective_retrieval_status": status,
            "correction_action": action,
        }

    def _evaluation_scores_are_low(
        self, evaluation: dict[str, Any]
    ) -> list[tuple[str, float, float]]:
        scores = (
            (
                "faithfulness",
                evaluation.get("faithfulness"),
                self.faithfulness_retry_threshold,
            ),
            (
                "answer coverage",
                evaluation.get("answer_coverage"),
                self.answer_coverage_retry_threshold,
            ),
            (
                "context relevance",
                evaluation.get("context_relevance"),
                self.context_relevance_retry_threshold,
            ),
        )
        return [
            (name, float(value), threshold)
            for name, value, threshold in scores
            if value is not None and float(value) < threshold
        ]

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
    def _evaluation_history_item(
        attempt: int, evaluation: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "attempt": attempt,
            "status": evaluation.get("status", "unavailable"),
            "requested_metrics": evaluation.get("requested_metrics", []),
            "evaluated_metrics": evaluation.get("evaluated_metrics", []),
            "metrics_not_run": evaluation.get("metrics_not_run", []),
            "not_requested_metrics": evaluation.get("not_requested_metrics", []),
            "context_relevance": evaluation.get("context_relevance"),
            "faithfulness": evaluation.get("faithfulness"),
            "answer_coverage": evaluation.get("answer_coverage"),
            "metric_errors": evaluation.get("metric_errors", []),
        }

    def _run_background_evaluation(self, job_id: str, state: GraphState) -> None:
        started = time.perf_counter()
        history: list[dict[str, Any]] = []
        final_state = dict(state)
        # An explicit per-request mode wins. Legacy diagnostic markers are used
        # only for persisted jobs which predate the answer_mode field.
        extractive_fast = self._evaluation_fast_mode_for_state(state)
        metric_names = _ragas_metric_names_for_mode(extractive_fast)
        try:
            if self.ragas_evaluator is None or not self.ragas_evaluator.available:
                result = {
                    "status": "unavailable",
                    "reason": self.evaluator_error or "RAGAS evaluator is unavailable",
                    "metric_errors": [],
                    "metric_error_details": {},
                    "requested_metrics": list(metric_names),
                    "evaluated_metrics": [],
                    "metrics_not_run": list(metric_names),
                    "not_requested_metrics": [
                        name
                        for name in _NORMAL_RAGAS_METRICS
                        if name not in metric_names
                    ],
                }
            else:
                self._update_evaluation_job(job_id, stage="evaluating initial answer")
                result = self.ragas_evaluator.evaluate(
                    str(state.get("question", "")),
                    str(state.get("generation", "")),
                    list(state.get("selected_evidence", [])),
                    metric_names=metric_names,
                    query_id=str(state.get("query_id", "")),
                    evaluation_job_id=job_id,
                    attempt=1,
                )
                history.append(self._evaluation_history_item(1, result))
                low_scores = self._evaluation_scores_are_low(result)

                if (
                    low_scores
                    and state.get("evaluation_mode") == "benchmark"
                    and not extractive_fast
                    and int(state.get("retries", self.max_retries)) > 0
                ):
                    metric_name_map = {
                        "faithfulness": "faithfulness",
                        "answer coverage": "answer_coverage",
                        "context relevance": "context_relevance",
                    }
                    failed_metric_names = [
                        metric_name_map[name] for name, _, _ in low_scores
                    ]
                    self._update_evaluation_job(
                        job_id,
                        stage="running targeted corrective evidence/answer pass",
                        initial_evaluation=result,
                    )
                    correction_input = dict(state)
                    correction_input.update(
                        {
                            "faithfulness_score": result.get("faithfulness"),
                            "answer_coverage_score": result.get("answer_coverage"),
                            "context_relevance_score": result.get("context_relevance"),
                        }
                    )
                    correction = self.corrective_retrieval(correction_input)
                    next_state = dict(correction_input)
                    next_state.update(correction)
                    next_state["previous_generation"] = str(state.get("generation", ""))
                    next_state["generation"] = str(state.get("generation", ""))
                    next_state["count"] = int(state.get("count", 1))
                    corrected = self.supervisor(next_state)
                    next_state.update(corrected)
                    if corrected.get("generation_status") in {
                        "ok",
                        "partial",
                    } and corrected.get("generation"):
                        final_state = next_state
                        self._update_evaluation_job(
                            job_id,
                            stage="evaluating corrected answer with failed metric(s) only",
                        )
                        result = self.ragas_evaluator.evaluate(
                            str(final_state.get("question", "")),
                            str(final_state.get("generation", "")),
                            list(final_state.get("selected_evidence", [])),
                            metric_names=failed_metric_names,
                            query_id=str(state.get("query_id", "")),
                            evaluation_job_id=job_id,
                            attempt=2,
                        )
                        history.append(self._evaluation_history_item(2, result))
                    else:
                        # Keep the original answer and original scores if generation
                        # of the corrective answer itself failed.
                        result = dict(result)
                        result.setdefault("metric_warnings", {})
                        result["metric_warnings"][
                            "corrective_pass"
                        ] = "Corrective answer generation failed; the original answer and scores were retained."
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
                requested_metrics=metric_names,
                evaluated_metrics=result.get("evaluated_metrics", []),
                metrics_not_run=result.get("metrics_not_run", []),
                not_requested_metrics=result.get("not_requested_metrics", []),
                faithfulness=result.get("faithfulness"),
                answer_coverage=result.get("answer_coverage"),
                context_relevance=result.get("context_relevance"),
                evaluation_history=history,
                generation=str(
                    final_state.get("generation", state.get("generation", ""))
                ),
                generation_status=final_state.get(
                    "generation_status", state.get("generation_status", "ok")
                ),
                generation_history=final_state.get(
                    "generation_history", state.get("generation_history", [])
                ),
                selected_evidence=final_state.get(
                    "selected_evidence", state.get("selected_evidence", [])
                ),
                evidence_coverage=final_state.get(
                    "evidence_coverage", state.get("evidence_coverage", {})
                ),
                generation_diagnostics=final_state.get(
                    "generation_diagnostics", state.get("generation_diagnostics", {})
                ),
                graph_findings=final_state.get(
                    "graph_findings", state.get("graph_findings", [])
                ),
                graph_debug=final_state.get(
                    "graph_debug", state.get("graph_debug", [])
                ),
                vector_findings=final_state.get(
                    "vector_findings", state.get("vector_findings", [])
                ),
                correction_action=final_state.get("correction_action", ""),
                retry_reason=final_state.get("retry_reason", ""),
                duration_seconds=round(time.perf_counter() - started, 3),
            )
            record_timing(
                "background_ragas_job",
                time.perf_counter() - started,
                status=result.get("status", "unavailable"),
                query_id=str(state.get("query_id", "")),
                evaluation_job_id=job_id,
            )
        except Exception as exc:
            logger.exception("Background RAGAS job %s failed", job_id)
            self._update_evaluation_job(
                job_id,
                status="error",
                stage="failed",
                evaluation_status="error",
                evaluation_reason=f"Background evaluation failed: {type(exc).__name__}: {exc}",
                requested_metrics=metric_names,
                evaluated_metrics=[],
                metrics_not_run=metric_names,
                not_requested_metrics=[
                    name for name in _NORMAL_RAGAS_METRICS if name not in metric_names
                ],
                metric_errors=metric_names,
                metric_error_details={
                    name: f"Background evaluation failed: {type(exc).__name__}: {exc}"
                    for name in metric_names
                },
                duration_seconds=round(time.perf_counter() - started, 3),
            )
            record_timing(
                "background_ragas_job",
                time.perf_counter() - started,
                status="error",
                error_type=type(exc).__name__,
                query_id=str(state.get("query_id", "")),
                evaluation_job_id=job_id,
            )

    def _evaluation_future_done(self, future) -> None:
        """Release the background-worker reference, including cancelled queued jobs."""
        close_graph_now = False
        with self._evaluation_workers_lock:
            self._evaluation_workers_active = max(
                0, self._evaluation_workers_active - 1
            )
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
        elapsed = (
            time.perf_counter() - query_started if query_started is not None else 0.0
        )

        def record_answer_ready(status: str) -> None:
            record_timing(
                "answer_ready", elapsed, status=status, operation="ragas_background"
            )
            record_timing(
                "end_to_end_query",
                elapsed,
                evaluation_status=status,
                vector_result_count=len(state.get("vector_findings", [])),
                graph_result_count=len(state.get("graph_findings", [])),
            )

        generation = str(state.get("generation", "") or "")
        fast_mode = self._evaluation_fast_mode_for_state(state)
        requested_metrics = _ragas_metric_names_for_mode(fast_mode)
        generation_status = str(state.get("generation_status", ""))
        if generation_status not in {"ok", "partial"} or not generation:
            record_answer_ready("skipped")
            return {
                "evaluation_status": "skipped",
                "answer_mode": "extractive_fast" if fast_mode else "normal",
                "evaluation_reason": (
                    "No non-empty answer was produced, so RAGAS was not run."
                    if not generation
                    else f"RAGAS was not run because generation status was {generation_status!r}."
                ),
                "evaluation_job_id": "",
                "faithfulness_score": None,
                "answer_coverage_score": None,
                "context_relevance_score": None,
                "evaluation_metrics_requested": requested_metrics,
                "evaluation_metrics_evaluated": [],
                "evaluation_metrics_not_run": requested_metrics,
                "evaluation_metrics_not_requested": [
                    name
                    for name in _NORMAL_RAGAS_METRICS
                    if name not in requested_metrics
                ],
            }
        if self.ragas_evaluator is None or not self.ragas_evaluator.available:
            record_answer_ready("unavailable")
            return {
                "evaluation_status": "unavailable",
                "answer_mode": "extractive_fast" if fast_mode else "normal",
                "evaluation_reason": self.evaluator_error
                or "RAGAS evaluator is unavailable.",
                "evaluation_job_id": "",
                "evaluation_metrics_requested": requested_metrics,
                "evaluation_metrics_evaluated": [],
                "evaluation_metrics_not_run": requested_metrics,
                "evaluation_metrics_not_requested": [
                    name
                    for name in _NORMAL_RAGAS_METRICS
                    if name not in requested_metrics
                ],
                "faithfulness_score": None,
                "answer_coverage_score": None,
                "context_relevance_score": None,
            }

        job_id = uuid.uuid4().hex
        with self._evaluation_jobs_lock:
            # Keep memory bounded; only remove completed jobs, never active jobs.
            completed_ids = [
                key
                for key, value in self._evaluation_jobs.items()
                if value.get("status") in {"completed", "error"}
            ]
            while len(self._evaluation_jobs) >= 40 and completed_ids:
                self._evaluation_jobs.pop(completed_ids.pop(0), None)
            self._evaluation_jobs[job_id] = {
                "job_id": job_id,
                "query_id": str(state.get("query_id", "")),
                "status": "running",
                "stage": "queued for background evaluation",
                "answer_mode": "extractive_fast" if fast_mode else "normal",
                "requested_metrics": requested_metrics,
                "generation_status": generation_status,
                "created_at": time.time(),
            }

        snapshot = dict(state)
        snapshot["evaluation_job_id"] = job_id
        # Snapshot the evidence objects so the background correction cannot
        # mutate data currently being rendered by the interactive request.
        for key in (
            "selected_evidence",
            "documents",
            "vector_docs",
            "vector_candidate_docs",
            "graph_docs",
        ):
            snapshot[key] = [
                Document(
                    page_content=doc.page_content, metadata=dict(doc.metadata or {})
                )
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
                job_id,
                status="error",
                stage="not scheduled",
                evaluation_status="unavailable",
                evaluation_reason=f"Background evaluator could not be scheduled: {exc}",
            )
            record_answer_ready("unavailable")
            return {
                "evaluation_status": "unavailable",
                "answer_mode": "extractive_fast" if fast_mode else "normal",
                "evaluation_reason": f"Background evaluator could not be scheduled: {exc}",
                "evaluation_job_id": "",
                "evaluation_metrics_requested": requested_metrics,
                "evaluation_metrics_evaluated": [],
                "evaluation_metrics_not_run": requested_metrics,
                "evaluation_metrics_not_requested": [
                    name
                    for name in _NORMAL_RAGAS_METRICS
                    if name not in requested_metrics
                ],
                "faithfulness_score": None,
                "answer_coverage_score": None,
                "context_relevance_score": None,
            }
        record_answer_ready("running")
        return {
            "evaluation_status": "running",
            "answer_mode": "extractive_fast" if fast_mode else "normal",
            "evaluation_reason": "Answer returned. RAGAS is evaluating in the background and does not delay the response.",
            "evaluation_job_id": job_id,
            "evaluation_metrics_requested": requested_metrics,
            "evaluation_metrics_evaluated": [],
            "evaluation_metrics_not_run": [],
            "evaluation_metrics_not_requested": [
                name for name in _NORMAL_RAGAS_METRICS if name not in requested_metrics
            ],
            "faithfulness_score": None,
            "answer_coverage_score": None,
            "context_relevance_score": None,
        }

    def route_evaluation(self, state: GraphState) -> str:
        def finish():
            query_started = state.get("query_started_at")
            if query_started is not None:
                record_timing(
                    "end_to_end_query",
                    time.perf_counter() - query_started,
                    evaluation_status=state.get("evaluation_status", "unknown"),
                    vector_result_count=len(state.get("vector_findings", [])),
                    graph_result_count=len(state.get("graph_findings", [])),
                )

        completed = int(state.get("count", 0))
        allowed = int(state.get("retries", self.max_retries))

        if state.get("generation_status") == "error":
            error_text = str(state.get("generation_error", "")).lower()
            # A quota/rate-limit response will not improve by immediately sending
            # the same request again. Retry only transport and transient server failures.
            retryable = any(
                token in error_text
                for token in (
                    "timeout",
                    "timed out",
                    "connection reset",
                    "connection error",
                    "502",
                    "503",
                    "504",
                    "server error",
                    "temporarily unavailable",
                    "returned an empty response",
                    "incomplete response",
                    "output-token ceiling",
                )
            )
            if retryable and completed <= allowed:
                logger.warning(
                    "Transient answer-generation failure; retrying once with the same bounded evidence"
                )
                return "supervisor"
            finish()
            return END

        scores = (
            (
                "faithfulness",
                state.get("faithfulness_score"),
                self.faithfulness_retry_threshold,
            ),
            (
                "answer coverage",
                state.get("answer_coverage_score"),
                getattr(self, "answer_coverage_retry_threshold", 4.5),
            ),
            (
                "context relevance",
                state.get("context_relevance_score"),
                getattr(self, "context_relevance_retry_threshold", 0.60),
            ),
        )
        low = [
            (name, float(value), threshold)
            for name, value, threshold in scores
            if value is not None and float(value) < threshold
        ]
        # N/A/error is not a low score and must never trigger a blind retry.
        if not low:
            finish()
            return END
        if completed <= allowed:
            logger.info(
                "Quality threshold(s) missed: %s; running one corrective evidence/answer pass",
                low,
            )
            return "corrective_retrieval"
        logger.warning(
            "Quality threshold(s) still missed after %d answer attempt(s): %s",
            completed,
            low,
        )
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
