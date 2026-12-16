"""Source-level validation for structured, evidence-grounded answer claims.

The validator is intentionally independent of LangChain/LangGraph. It enforces
source identity, exact quoted excerpts, typed temporal provenance, literal
identifier provenance, and numeric-value provenance. It does not use the
question's wording or a fixed list of domain-specific date/measurement cues as
proof of a fact.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import PurePosixPath
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit


# Bump only when the grounding contract changes. The Colab launcher checks this
# marker so it cannot quietly start with an older uploaded validator.
GROUNDING_VALIDATOR_VERSION = "2.9.1"


_DASH_TRANSLATION = str.maketrans({
    # Unicode hyphens/minus signs commonly emitted by LLMs and copied from
    # documents. Normalize them before parsing dates, IDs, and quantities.
    **{ord(char): "-" for char in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"},
    # Non-breaking/narrow spaces often appear between a value and its unit.
    **{ord(char): " " for char in "\u00a0\u2007\u202f\u2009\u200a"},
})


def normalize_unicode_text(value: Any) -> str:
    """Normalize typographic variants without changing semantic content.

    NFKC handles full-width Latin/digits and compatibility spaces; the explicit
    translation then canonicalizes dash and whitespace variants that NFKC may
    leave distinct. This is shared by ID, date, quote, and quantity matching.
    """
    return unicodedata.normalize("NFKC", str(value or "")).translate(_DASH_TRANSLATION)


_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_PATTERN = (
    "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    "Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    "Nov(?:ember)?|Dec(?:ember)?"
)
_DATE_PATTERNS = (
    re.compile(r"(?<!\d)(20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", re.I),
    re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](20\d{2})(?!\d)", re.I),
    re.compile(
        rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(20\d{{2}}))?\b",
        re.I,
    ),
    re.compile(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\.?(?:\s*,?\s*(20\d{{2}}))?\b",
        re.I,
    ),
)
_COMPACT_DATE = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")

# This is a structural identifier recognizer, not a list of expected assets or
# purchase orders. It accepts common industrial IDs without naming a dataset ID.
_INDUSTRIAL_ID = re.compile(
    # Generic structured identifier: alphabetic prefix plus one or more
    # delimited alphanumeric segments, with at least one digit. The two
    # additional forms cover common standards/clause references. No asset,
    # work-order, purchase-order, vendor, or project ID is privileged.
    r"\b(?:(?=[A-Za-z0-9_./-]*\d)[A-Za-z][A-Za-z0-9]*(?:[-_/][A-Za-z0-9]+)+|"
    r"ISO\s?\d{4,5}|Clause\s\d+(?:\.\d+)*)\b",
    re.I,
)

# Date-role field names are metadata schema, not natural-language cue words.
# Generic prose such as "baseline", "review", "failure", or "occurred" is not
# used to decide whether a date is evidence.
_RECORD_DATE_FIELDS = frozenset({"record_date", "document_date", "date"})
_EVENT_DATE_FIELDS = frozenset({"event_date", "event_time", "occurred_at"})
_FRONTMATTER_RE = re.compile(r"\A\s*---\s*\r?\n(?P<body>.*?)\r?\n---(?:\s*\r?\n|\Z)", re.S)
_FRONTMATTER_LINE_RE = re.compile(
    r"^\s*(?P<key>[A-Za-z][A-Za-z0-9_-]*)\s*:\s*(?P<value>.*?)\s*$"
)


def _frontmatter_fields(text: str) -> dict[str, str]:
    """Read simple scalar frontmatter fields without depending on PyYAML.

    The grounding module is deliberately dependency-light. These fields are
    provenance metadata, not a domain-specific vocabulary.
    """
    match = _FRONTMATTER_RE.match(str(text or ""))
    if not match:
        return {}
    result: dict[str, str] = {}
    for line in match.group("body").splitlines():
        field_match = _FRONTMATTER_LINE_RE.match(line)
        if not field_match:
            continue
        key = field_match.group("key").strip().casefold().replace("-", "_")
        value = re.sub(r"\s+#.*$", "", field_match.group("value")).strip().strip("'\"")
        if value:
            result[key] = value
    return result

# Extract any numeric literal followed by an optional unit token. Units are not
# enumerated: kWh, ppm, mg/L, mm/s, m³/h, degC, and previously unseen unit
# strings are treated consistently. Date and identifier spans are excluded.
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])(?P<number>[+-]?(?:\d{1,3}(?:[,.]\d{3})+(?:[,.]\d+)?|\d+(?:[.,]\d+)?)(?:[eE][+-]?\d+)?)"
)
_UNIT_AFTER_PATTERN = re.compile(
    r"\s*(?P<unit>[%°µμA-Za-z][\wµμ°%]*(?:\s*[/·^]\s*[\wµμ°%]+)*)",
    re.UNICODE,
)
_UNIT_STOPWORDS = frozenset({
    "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "being", "the", "this", "that", "these", "those", "to", "from", "at", "on",
    "in", "of", "by", "with", "without", "as", "after", "before", "during",
    "which", "who", "when", "where", "while", "because", "then", "than", "also",
    "approximately", "about", "around", "recorded", "measured", "reported", "showed",
})


def _source_identity(metadata: dict[str, Any]) -> str:
    """Stable identity for all chunks belonging to one logical source file."""
    for key in ("document_id", "source_uri", "source_file", "source"):
        value = metadata.get(key)
        if value:
            return str(value).strip().replace("\\", "/").casefold()
    return str(metadata.get("filename") or "unknown source").strip().casefold()


def _source_basename(metadata: dict[str, Any]) -> str:
    for key in ("filename", "source_file", "source_uri", "source"):
        value = metadata.get(key)
        if not value:
            continue
        raw = str(value).strip().replace("\\", "/")
        parsed = urlsplit(raw)
        path = unquote(parsed.path) if parsed.scheme else raw
        name = PurePosixPath(path).name or PurePosixPath(raw).name
        if name and not re.search(r"(?:doc(?:ument)?[_-]|chunk[_-])", name, re.I):
            return name
    return "source document"


def _section_path_without_filename(section_path: str, metadata: dict[str, Any]) -> str:
    """Remove a loader-added filename prefix before using section scope as evidence.

    File names and source labels are provenance locators, not quoted source text.
    Some loaders set ``section_path`` to ``<filename> > Text Content``; retaining
    that prefix would let an identifier in a filename ground a claim identifier.
    """
    value = str(section_path or "").strip()
    basename = _source_basename(metadata).strip()
    if not value or not basename or basename == "source document":
        return value
    if value.casefold() == basename.casefold():
        return ""
    prefix = basename + " > "
    if value.casefold().startswith(prefix.casefold()):
        return value[len(prefix):].strip()
    return value


def build_source_label_map(documents: Iterable[Any]) -> dict[str, str]:
    """Create unique, user-safe labels for logical source documents.

    Chunks from the same document share a label. Duplicate basenames are first
    disambiguated by parent folder. If parent folders also collide (for example,
    two URLs ending in the same path), a stable identity suffix guarantees that
    every label remains unique.
    """
    source_rows: dict[str, dict[str, Any]] = {}
    basename_groups: dict[str, set[str]] = defaultdict(set)
    for document in documents:
        metadata = dict(getattr(document, "metadata", {}) or {})
        identity = _source_identity(metadata)
        basename = _source_basename(metadata)
        source_rows.setdefault(identity, {"basename": basename, "metadata": metadata})
        basename_groups[basename.casefold()].add(identity)

    labels: dict[str, str] = {}
    for identity, row in source_rows.items():
        basename = row["basename"]
        if len(basename_groups[basename.casefold()]) == 1:
            labels[identity] = basename
            continue
        metadata = row["metadata"]
        raw = str(metadata.get("source_uri") or metadata.get("source_file") or identity)
        normalized = raw.replace("\\", "/")
        parent = PurePosixPath(urlsplit(normalized).path or normalized).parent.name
        suffix = parent if parent and parent not in {".", "/"} else "source"
        labels[identity] = f"{basename} [{suffix}]"

    # Parent-folder names are not guaranteed unique. Resolve any remaining label
    # collisions deterministically without exposing full filesystem paths.
    groups: dict[str, list[str]] = defaultdict(list)
    for identity, label in labels.items():
        groups[label.casefold()].append(identity)
    for identities in groups.values():
        if len(identities) > 1:
            for identity in identities:
                labels[identity] = f"{labels[identity]} [{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:8]}]"
    return labels


def source_label_for_document(document: Any, labels: dict[str, str] | None = None) -> str:
    metadata = dict(getattr(document, "metadata", {}) or {})
    active = labels if labels is not None else build_source_label_map([document])
    return active.get(_source_identity(metadata), _source_basename(metadata))



def _parse_json_object(raw_response: str) -> dict[str, Any]:
    """Parse one JSON object, tolerating a surrounding code fence or prose."""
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
            if isinstance(candidate, dict):
                payload = candidate
                break
    if not isinstance(payload, dict):
        raise ValueError("Model response did not contain a JSON object")
    return payload


def claims_needing_evidence_binding(raw_response: str) -> list[dict[str, Any]]:
    """Return claim indexes/text when the answer model omitted its evidence array.

    This helper does not infer or attach evidence. It only identifies which
    claim texts need a separate source-binding pass.
    """
    payload = _parse_json_object(raw_response)
    claims = payload.get("claims")
    if not isinstance(claims, list):
        raise ValueError("Model response has no claims array")
    missing: list[dict[str, Any]] = []
    for index, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            continue
        evidence = claim.get("evidence")
        if evidence is None and claim.get("source") and claim.get("quote"):
            continue  # Legacy single-source claim shape is already supported by the validator.
        if not isinstance(evidence, list) or not evidence:
            text = str(claim.get("text") or "").strip()
            if text:
                missing.append({"claim_index": index, "text": text})
    return missing


def claims_for_evidence_review(raw_response: str) -> list[dict[str, Any]]:
    """Return each claim and its cited source labels for compact semantic review.

    Full selected passages are supplied separately to the reviewer. Repeating
    copied quotes here bloats the prompt and makes the reviewer regenerate text
    that the local exact-quote validator already checks.
    """
    payload = _parse_json_object(raw_response)
    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("Model response has no non-empty claims array")
    reviewed: list[dict[str, Any]] = []
    for index, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            raise ValueError(f"Claim {index} has an invalid structure")
        text = str(claim.get("text") or "").strip()
        if not text:
            raise ValueError(f"Claim {index} has empty text")
        evidence = claim.get("evidence")
        if evidence is None and claim.get("source") and claim.get("quote"):
            evidence = [{"source": claim.get("source"), "quote": claim.get("quote")}]
        source_labels = []
        for row in evidence if isinstance(evidence, list) else []:
            if isinstance(row, dict):
                label = str(row.get("source") or "").strip()
                if label and label not in source_labels:
                    source_labels.append(label)
        reviewed.append({
            "claim_index": index,
            "text": text,
            "existing_evidence_sources": source_labels,
            "existing_date_references": claim.get("date_references", []),
        })
    return reviewed


def merge_claim_evidence_bindings(
    raw_claim_response: str, raw_binding_response: str,
    requested_claim_indexes: Iterable[int],
) -> tuple[str, str]:
    """Keep supported claims and quarantine unsupported ones individually.

    A single weak claim must not discard independently supported claims. The
    deterministic validator still runs after this filter; the reviewer cannot
    rewrite claim text or replace the answer's source quotations.
    """
    try:
        answer_payload = _parse_json_object(raw_claim_response)
        binding_payload = _parse_json_object(raw_binding_response)
    except ValueError as exc:
        return "", str(exc)

    claims = answer_payload.get("claims")
    bindings = binding_payload.get("bindings")
    if not isinstance(claims, list) or not isinstance(bindings, list):
        return "", "Evidence reviewer returned an invalid claims/bindings structure"

    requested_values = list(requested_claim_indexes)
    requested: set[int] = set()
    for value in requested_values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return "", f"Requested claim index {value!r} is invalid"
        if value in requested:
            return "", f"Requested claim index {value} appears more than once"
        requested.add(value)

    by_index: dict[int, dict[str, Any]] = {}
    for binding in bindings:
        if not isinstance(binding, dict):
            return "", "Evidence reviewer returned a binding with an invalid structure"
        raw_index = binding.get("claim_index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            return "", f"Evidence reviewer returned invalid claim index {raw_index!r}"
        if raw_index not in requested:
            return "", f"Evidence reviewer returned unknown claim index {raw_index}"
        if raw_index in by_index:
            return "", f"Evidence reviewer returned duplicate claim index {raw_index}"
        by_index[raw_index] = binding

    missing_bindings = sorted(requested - set(by_index))
    if missing_bindings:
        return "", f"Evidence reviewer omitted claim indexes {missing_bindings}"

    kept_claims: list[dict[str, Any]] = []
    rejected_claims: list[dict[str, Any]] = []
    for index in sorted(requested):
        if index > len(claims) or not isinstance(claims[index - 1], dict):
            return "", f"Evidence reviewer referenced invalid claim index {index}"
        claim = claims[index - 1]
        binding = by_index[index]
        echoed_text = binding.get("claim_text", binding.get("text"))
        original_text = str(claim.get("text") or "")
        if echoed_text is not None and echoed_text != original_text:
            return "", f"Evidence reviewer changed immutable claim text at index {index}"
        support_status = str(binding.get("support_status", "")).strip().casefold()
        support_reason = str(binding.get("support_reason", "")).strip()
        if support_status not in {"supported", "unsupported"}:
            return "", f"Evidence reviewer returned an invalid support status for claim {index}"
        if support_status == "unsupported":
            rejected_claims.append({
                "claim_index": index,
                "reason": support_reason or "The selected evidence did not establish every part of this claim.",
            })
            continue

        # Reviewer verdicts are advisory to deterministic provenance: they may
        # correct date-basis hints, but source quotes remain those selected by
        # the answer model and subsequently checked against original passages.
        original_refs = claim.get("date_references", [])
        reviewed_refs = binding.get("date_references", [])
        merged_refs: list[dict[str, Any]] = []
        seen_refs: set[tuple[str, str, str]] = set()
        for reference in (
            (original_refs if isinstance(original_refs, list) else [])
            + (reviewed_refs if isinstance(reviewed_refs, list) else [])
        ):
            if not isinstance(reference, dict):
                continue
            value = str(reference.get("value", reference.get("date", ""))).strip()
            source = str(reference.get("source", "")).strip()
            basis = str(reference.get("basis", "")).strip().casefold()
            key = (normalize_unicode_text(value).casefold(), source.casefold(), basis)
            if value and source and key not in seen_refs:
                seen_refs.add(key)
                merged_refs.append({**reference, "value": value, "source": source, "basis": basis})
        if merged_refs:
            claim["date_references"] = merged_refs
        elif not isinstance(original_refs, list) or not original_refs:
            claim.pop("date_references", None)
        kept_claims.append(claim)

    answer_payload["claims"] = kept_claims
    answer_payload["review_rejections"] = rejected_claims
    return json.dumps(answer_payload, ensure_ascii=False), ""


def _valid_date(month: int, day: int, year: int | None) -> bool:
    try:
        date(year or 2000, month, day)
        return True
    except ValueError:
        return False


def _date_mentions(text: str, *, compact: bool = False) -> list[tuple[tuple[int, int, int | None], int, int]]:
    """Extract normalized (month, day, year) values with source text offsets."""
    value = normalize_unicode_text(text)
    mentions: list[tuple[tuple[int, int, int | None], int, int]] = []
    occupied: list[tuple[int, int]] = []

    def add(match: re.Match, month: int, day: int, year: int | None) -> None:
        if not _valid_date(month, day, year):
            return
        span = match.span()
        if any(span[0] < end and span[1] > start for start, end in occupied):
            return
        mentions.append(((month, day, year), span[0], span[1]))
        occupied.append(span)

    for index, pattern in enumerate(_DATE_PATTERNS):
        for match in pattern.finditer(value):
            parts = match.groups()
            if index == 0:
                year, month, day = map(int, parts)
                add(match, month, day, year)
            elif index == 1:
                first, second, year = map(int, parts)
                if first > 12:
                    add(match, second, first, year)
                elif second > 12:
                    add(match, first, second, year)
                else:
                    # Ambiguous numeric dates are represented both ways. The
                    # verifier never assumes a locale; the model should retain
                    # the source's literal representation in date_references.
                    add(match, first, second, year)
                    if first != second and _valid_date(second, first, year):
                        mentions.append(((second, first, year), match.start(), match.end()))
            elif index == 2:
                month_name, day_text, year_text = parts
                month = _MONTHS.get(month_name.casefold().rstrip(".")[:4])
                month = month or _MONTHS.get(month_name.casefold()[:3])
                if month:
                    add(match, month, int(day_text), int(year_text) if year_text else None)
            else:
                day_text, month_name, year_text = parts
                month = _MONTHS.get(month_name.casefold().rstrip(".")[:4])
                month = month or _MONTHS.get(month_name.casefold()[:3])
                if month:
                    add(match, month, int(day_text), int(year_text) if year_text else None)

    if compact:
        for match in _COMPACT_DATE.finditer(value):
            year, month, day = map(int, match.groups())
            if _valid_date(month, day, year):
                mentions.append(((month, day, year), match.start(), match.end()))
    return mentions


def _date_set(text: str, *, compact: bool = False) -> set[tuple[int, int, int | None]]:
    return {item[0] for item in _date_mentions(text, compact=compact)}


def extract_date_anchors(text: str) -> list[tuple[int, int, int | None]]:
    """Extract explicit calendar-date anchors from arbitrary query text.

    Compact YYYYMMDD values are intentionally not inferred here because they
    commonly occur inside source and asset identifiers.
    """
    return list(dict.fromkeys(item[0] for item in _date_mentions(text, compact=False)))


def format_date_anchor(value: tuple[int, int, int | None]) -> str:
    """Public formatter paired with :func:`extract_date_anchors`."""
    return _format_date(value)


def document_supports_date_anchor(document: Any, anchor: tuple[int, int, int | None]) -> bool:
    """Whether a source passage contains an explicit or typed occurrence of a date.

    This is a retrieval-selection signal only; it does not assign the date's
    semantic role or authorize a factual answer. Final grounding still applies
    the stricter source/date-role checks below.
    """
    metadata = dict(getattr(document, "metadata", {}) or {})
    content = str(getattr(document, "page_content", "") or "")
    record_dates, event_dates = _metadata_dates(metadata, content)
    body_dates = _date_set(_strip_frontmatter(content), compact=False)
    return _date_matches(anchor, record_dates | event_dates | body_dates)


def _date_matches(
    candidate: tuple[int, int, int | None],
    supported: set[tuple[int, int, int | None]],
) -> bool:
    month, day, year = candidate
    return any(
        month == other_month and day == other_day
        and (year is None or year == other_year)
        for other_month, other_day, other_year in supported
    )


def _format_date(value: tuple[int, int, int | None]) -> str:
    month, day, year = value
    month_name = {
        1: "January", 2: "February", 3: "March", 4: "April",
        5: "May", 6: "June", 7: "July", 8: "August",
        9: "September", 10: "October", 11: "November", 12: "December",
    }.get(month, str(month))
    return f"{month_name} {day}" + (f", {year}" if year else "")


def _normal_space(value: str) -> str:
    return re.sub(r"\s+", " ", normalize_unicode_text(value)).strip()


def _industrial_ids(value: str) -> list[str]:
    normalized = normalize_unicode_text(value)
    return _INDUSTRIAL_ID.findall(normalized)


def extract_identifier_mentions(value: str) -> list[str]:
    """Public shared identifier extractor used by workflow diagnostics and validation."""
    return _industrial_ids(value)


def _normal_number(number: str) -> str:
    """Normalize decimal and grouping separators without losing magnitude."""
    value = str(number).strip()
    if "," in value and "." in value:
        if value.rfind(",") > value.rfind("."):
            value = value.replace(".", "").replace(",", ".")
        else:
            value = value.replace(",", "")
    elif "," in value:
        groups = value.split(",")
        if len(groups) > 2:
            first = groups[0].lstrip("+-")
            western_grouping = 1 <= len(first) <= 3 and all(len(group) == 3 for group in groups[1:])
            indian_grouping = (
                1 <= len(first) <= 3 and len(groups[-1]) == 3
                and all(len(group) == 2 for group in groups[1:-1])
            )
            value = "".join(groups) if western_grouping or indian_grouping else value
        else:
            left, right = groups
            value = left + right if len(right) == 3 and left.lstrip("+-").isdigit() else left + "." + right
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    try:
        return str(int(value)) if re.fullmatch(r"[-+]?\d+", value) else value
    except ValueError:
        return value


def _normal_unit(unit: str) -> str:
    value = re.sub(r"\s+", "", str(unit).casefold())
    value = value.replace("µ", "u").replace("μ", "u")
    value = value.replace("°", "deg")
    # Common typography variants for temperature notation.
    if value in {"c", "degc"}:
        return "c"
    if value in {"f", "degf"}:
        return "f"
    return value


def _measurements(text: str) -> set[tuple[str, str]]:
    """Return generic numeric-value/unit pairs without a fixed unit vocabulary."""
    # Normalize before computing *both* the exclusion spans and numeric spans.
    # Previously the ID/date regexes saw ASCII hyphens only, so values inside
    # strings such as PMP‑102 and 2025‑04‑04 leaked through as bare numbers.
    value = normalize_unicode_text(text)
    excluded: list[tuple[int, int]] = [
        (start, end) for _, start, end in _date_mentions(value)
    ]
    excluded.extend(match.span() for match in _INDUSTRIAL_ID.finditer(value))
    result: set[tuple[str, str]] = set()
    for match in _NUMBER_PATTERN.finditer(value):
        start, end = match.span("number")
        if any(start < excluded_end and end > excluded_start for excluded_start, excluded_end in excluded):
            continue
        number = _normal_number(match.group("number"))
        suffix = _UNIT_AFTER_PATTERN.match(value[end:])
        unit = suffix.group("unit") if suffix else ""
        if unit.casefold() in _UNIT_STOPWORDS:
            unit = ""
        result.add((number, _normal_unit(unit)))
    return result


def _quantity_supported(
    candidate: tuple[str, str],
    supported: set[tuple[str, str]],
) -> bool:
    number, unit = candidate
    return any(
        number == source_number and (not unit or unit == source_unit)
        for source_number, source_unit in supported
    )


def _frontmatter_date_roles(text: str) -> tuple[set[tuple[int, int, int | None]], set[tuple[int, int, int | None]]]:
    """Read typed date fields from an initial YAML-style frontmatter block."""
    match = _FRONTMATTER_RE.match(str(text or ""))
    if not match:
        return set(), set()
    record_dates: set[tuple[int, int, int | None]] = set()
    event_dates: set[tuple[int, int, int | None]] = set()
    for line in match.group("body").splitlines():
        field_match = _FRONTMATTER_LINE_RE.match(line)
        if not field_match:
            continue
        key = field_match.group("key").strip().casefold().replace("-", "_")
        raw_value = field_match.group("value").strip()
        # Remove simple YAML comments and scalar quotes; date strings themselves
        # remain unchanged for the common ISO and named-date formats.
        raw_value = re.sub(r"\s+#.*$", "", raw_value).strip().strip("'\"")
        dates = _date_set(raw_value)
        if key in _RECORD_DATE_FIELDS:
            record_dates.update(dates)
        elif key in _EVENT_DATE_FIELDS:
            event_dates.update(dates)
    return record_dates, event_dates


def _strip_frontmatter(text: str) -> str:
    value = str(text or "")
    match = _FRONTMATTER_RE.match(value)
    return value[match.end():] if match else value


def _metadata_dates(
    metadata: dict[str, Any], content: str = ""
) -> tuple[set[tuple[int, int, int | None]], set[tuple[int, int, int | None]]]:
    """Extract typed record/event dates from metadata and source frontmatter.

    Filename digits are deliberately not interpreted as dates. A filename may
    contain an identifier, batch number, or revision rather than a record date.
    """
    record_text = " ".join(str(metadata.get(key) or "") for key in _RECORD_DATE_FIELDS)
    event_text = " ".join(str(metadata.get(key) or "") for key in _EVENT_DATE_FIELDS)
    record_dates = _date_set(record_text)
    event_dates = _date_set(event_text)
    frontmatter_record, frontmatter_event = _frontmatter_date_roles(content)
    record_dates.update(frontmatter_record)
    event_dates.update(frontmatter_event)
    return record_dates, event_dates


def temporal_metadata_for_document(document: Any) -> dict[str, list[str]]:
    """Return typed temporal metadata for one selected passage/document chunk."""
    metadata = dict(getattr(document, "metadata", {}) or {})
    content = str(getattr(document, "page_content", "") or "")
    record_dates, event_dates = _metadata_dates(metadata, content)
    fields = _frontmatter_fields(content)
    document_type = str(metadata.get("document_type") or fields.get("document_type") or "").strip()
    # `document_id` in frontmatter is the source record's own ID (for example,
    # WO-250404). Chroma's metadata.document_id is an internal UUID and is not
    # treated as a user-facing industrial identifier.
    record_id = str(fields.get("document_id") or "").strip()
    record_ids = sorted(set(_industrial_ids(record_id))) if record_id else []
    return {
        "record_dates": sorted(_format_date(value) for value in record_dates),
        "event_dates": sorted(_format_date(value) for value in event_dates),
        "document_types": [document_type] if document_type else [],
        "record_ids": record_ids,
    }



def _document_type_tokens(value: str) -> set[str]:
    """Tokenize open-vocabulary document types, including CamelCase values."""
    text = normalize_unicode_text(value)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {token.casefold() for token in re.findall(r"[A-Za-z0-9]+", text) if len(token) > 1}


def _record_type_is_named_near_date(
    claim_text: str, start: int, end: int, document_types: set[str]
) -> bool:
    """Allow a metadata record date when the claim names that record's type.

    This handles claims that attach a date to a named record when the quoted body
    omits the date but the cited source has matching typed record metadata. The check
    uses each source's own open-vocabulary document_type; it does not maintain
    a list of audit/inspection/PO/work-order labels.
    """
    context = normalize_unicode_text(claim_text[max(0, start - 64):min(len(claim_text), end + 64)])
    context_tokens = {token.casefold() for token in re.findall(r"[A-Za-z0-9]+", context)}
    # Explicitly naming a record/document date is a generic temporal role, not
    # a domain-specific document taxonomy.
    if re.search(r"\b(?:record|document)\s+(?:date|is\s+dated|was\s+dated|dated)\b", context, re.I):
        return True
    for document_type in document_types:
        type_tokens = _document_type_tokens(document_type)
        if type_tokens and type_tokens.issubset(context_tokens):
            return True
    return False


def _date_reference_is_supported(
    date_value: tuple[int, int, int | None],
    claim_text: str,
    date_span: tuple[int, int],
    references: Any,
    cited_sources: set[str],
    temporal_by_source: dict[str, dict[str, set[Any]]],
    quote_by_source: dict[str, list[str]],
    passages_by_source: dict[str, list[dict[str, Any]]],
) -> bool:
    """Resolve a claim date against exact quotes and typed source provenance.

    ``date_references`` are provenance hints, not authority. When references are
    present, a date must map to a source that is actually cited; a date in source
    A cannot satisfy a reference to source B. For that matched source, typed
    record-date metadata may resolve a record-date claim even if the model chose
    the wrong basis label. The document type must be named near the date, which
    keeps a report's issue date distinct from the event it describes.

    Event-time metadata remains stricter: it requires a source-linked reference
    whose basis is ``event_time``. Exact dates in the quote body can establish
    themselves, but only from a source mapped to that date when references exist.
    """
    start, end = date_span
    refs = references if isinstance(references, list) else []
    matching_refs: list[tuple[str, str]] = []
    date_refs: list[tuple[str, str]] = []
    for reference in refs:
        if not isinstance(reference, dict):
            continue
        source = str(reference.get("source", "")).strip().casefold()
        raw_value = str(reference.get("value", reference.get("date", ""))).strip()
        ref_dates = _date_set(raw_value, compact=False)
        if raw_value and any(_date_matches(date_value, {ref_date}) for ref_date in ref_dates):
            declared_basis = str(reference.get("basis", "")).strip().casefold()
            date_refs.append((source, declared_basis))
            if source in cited_sources:
                matching_refs.append((source, declared_basis))

    # A date omitted from date_references can still be established directly by
    # an exact quote from the cited source. References for other dates in the
    # same claim must not suppress that direct textual evidence. If the model
    # did explicitly map this date, however, honor that mapping and do not let a
    # quote from a different source satisfy it.
    if not date_refs:
        for source in cited_sources:
            if any(
                _date_matches(date_value, _date_set(_strip_frontmatter(quote), compact=False))
                for quote in quote_by_source.get(source, [])
            ):
                return True

    for source, declared_basis in matching_refs:
        source_quotes = quote_by_source.get(source, [])
        if any(
            _date_matches(date_value, _date_set(_strip_frontmatter(quote), compact=False))
            for quote in source_quotes
        ):
            return True

        source_metadata = temporal_by_source.get(source, {})
        # A record date can establish the date of that record, not the event
        # described by it. Resolve it from the cited source itself when the claim
        # names the source's actual open-vocabulary document type near the date.
        # The model's wrong `quote_text` basis must not block valid record metadata.
        if _date_matches(date_value, source_metadata.get("record_dates", set())):
            if _record_type_is_named_near_date(
                claim_text, start, end, source_metadata.get("document_types", set())
            ):
                return True
        # Event time is accepted only on an explicitly source-linked event_time
        # reference and only when that metadata belongs to the selected passage.
        if declared_basis == "event_time" and _date_matches(
            date_value, source_metadata.get("event_dates", set())
        ):
            for passage in passages_by_source.get(source, []):
                passage_text = _normal_space(passage.get("content", ""))
                quote_is_here = any(
                    _normal_space(quote) in passage_text for quote in source_quotes
                )
                if quote_is_here and _date_matches(date_value, passage.get("event_dates", set())):
                    return True

    return False

def _date_provenance_diagnostic(
    date_value: tuple[int, int, int | None],
    claim_text: str,
    date_span: tuple[int, int],
    references: Any,
    cited_sources: set[str],
    temporal_by_source: dict[str, dict[str, set[Any]]],
    quote_by_source: dict[str, list[str]],
) -> str:
    """Explain which source provenance was available when a date was rejected."""
    start, end = date_span
    refs = []
    for item in references if isinstance(references, list) else []:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "")).strip()
        value = str(item.get("value", item.get("date", ""))).strip()
        basis = str(item.get("basis", "")).strip()
        if source:
            refs.append(f"{source}:{value or '?'}:{basis or '?'}")
    source_details = []
    for source in sorted(cited_sources):
        metadata = temporal_by_source.get(source, {})
        record_dates = sorted(_format_date(value) for value in metadata.get("record_dates", set()))
        event_dates = sorted(_format_date(value) for value in metadata.get("event_dates", set()))
        document_types = sorted(metadata.get("document_types", set()))
        quote_dates = sorted({
            _format_date(value)
            for quote in quote_by_source.get(source, [])
            for value in _date_set(_strip_frontmatter(quote), compact=False)
        })
        type_match = _record_type_is_named_near_date(
            claim_text, start, end, metadata.get("document_types", set())
        )
        source_details.append(
            f"{source}(record_dates={record_dates},event_dates={event_dates},"
            f"document_types={document_types},claim_names_record_type={type_match},"
            f"quoted_dates={quote_dates})"
        )
    return f"references={refs}; cited_source_provenance={source_details}"

def _section_context_for_quote(content: str, quote: str, metadata_section: str = "") -> str:
    """Resolve Markdown heading scope at the location of an exact quoted excerpt.

    Markdown headings are part of page_content in the current loader, while
    section_path may remain a generic file-level label. Resolve only headings
    preceding this quote; headings elsewhere in the same document must not leak
    entity scope into unrelated passages. If the same quote occurs under more
    than one distinct heading path, do not guess which section the model meant.
    """
    source = str(content or "")
    quoted = str(quote or "").strip()
    if not source or not quoted:
        return str(metadata_section or "")

    tokens = [token for token in re.split(r"\s+", quoted) if token]
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    matches = list(re.finditer(pattern, source, flags=re.IGNORECASE)) if pattern else []
    if not matches:
        return str(metadata_section or "")

    heading_paths: set[tuple[str, ...]] = set()
    for match in matches:
        heading_stack: list[tuple[int, str]] = []
        for line in source[:match.start()].splitlines():
            heading = re.match(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$", line)
            if not heading:
                continue
            level = len(heading.group(1))
            heading_text = heading.group(2).strip()
            heading_stack = [entry for entry in heading_stack if entry[0] < level]
            heading_stack.append((level, heading_text))
        heading_paths.add(tuple(text for _, text in heading_stack))

    # Repeated identical quotations under different headings are ambiguous.
    if len(heading_paths) != 1:
        return str(metadata_section or "")

    parts = [str(metadata_section or "").strip()]
    parts.extend(next(iter(heading_paths)))
    return " / ".join(part for part in parts if part)


def _evidence_statements(
    text: str, section_context: str = ""
) -> list[tuple[set[str], set[tuple[str, str]], set[str]]]:
    """Return (all scoped IDs, quantities, explicit text IDs) per statement.

    IDs inherited from a section heading can scope measurements to the section's
    entity. They are kept separate from IDs written in the passage: a heading
    alone must never create a relationship edge to another ID in the body.
    """
    statements: list[tuple[set[str], set[tuple[str, str]], set[str]]] = []
    heading_ids: set[str] = {value.casefold() for value in _industrial_ids(section_context)}
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^#{1,6}\s+", line):
            found = {value.casefold() for value in _industrial_ids(line)}
            if found:
                heading_ids = found
            continue
        for part in re.split(r"(?<=[.!?])\s+", line):
            part = part.strip()
            if not part:
                continue
            explicit_ids = {value.casefold() for value in _industrial_ids(part)}
            all_ids = set(heading_ids) | explicit_ids
            quantities = _measurements(part)
            statements.append((all_ids, quantities, explicit_ids))
    return statements


def _ids_form_connected_evidence(
    claim_ids: list[str], quotes: list[str], sections: list[str] | None = None
) -> bool:
    """Require an explicit text-evidence chain between multiple claimed IDs."""
    ids = list(dict.fromkeys(value.casefold() for value in claim_ids))
    if len(ids) <= 1:
        return True
    sections = sections or [""] * len(quotes)
    adjacency: dict[str, set[str]] = {value: set() for value in ids}
    for quote, section in zip(quotes, sections):
        for _, _, explicit_ids in _evidence_statements(quote, section):
            present = [value for value in explicit_ids if value in adjacency]
            for left in present:
                adjacency[left].update(value for value in present if value != left)
    seen: set[str] = set()
    stack = [ids[0]]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(adjacency[current] - seen)
    return len(seen) == len(ids)


def _measurement_is_bound_to_claim_id(
    measurement: tuple[str, str], claim_ids: list[str], quotes: list[str],
    sections: list[str] | None = None,
) -> bool:
    required_ids = {value.casefold() for value in claim_ids}
    sections = sections or [""] * len(quotes)
    for quote, section in zip(quotes, sections):
        for statement_ids, statement_quantities, _ in _evidence_statements(quote, section):
            if any(_quantity_supported(measurement, {candidate}) for candidate in statement_quantities) and statement_ids.intersection(required_ids):
                return True
    return False


_COMPLETION_ASSERTION_PATTERNS = (
    re.compile(
        r"\b(?:was|were|has been|have been|had been|already|successfully)\s+"
        r"(?:fully\s+)?(?:completed|performed|conducted|executed|installed|replaced|"
        r"repaired|verified|received|delivered|closed|approved|commissioned)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:test|inspection|check|review|replacement|repair|installation|delivery|"
        r"receipt|verification|operation|action|work)\b.{0,28}\b"
        r"(?:completed|performed|conducted|executed|installed|replaced|repaired|"
        r"verified|received|delivered|closed|approved|commissioned)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:maintenance|operator|technician|team|staff|supplier|stores|auditor|crew|"
        r"personnel)\s+(?:has\s+|have\s+|had\s+)?(?:completed|performed|conducted|"
        r"executed|installed|replaced|repaired|verified|received|delivered|closed|"
        r"approved|commissioned)\b",
        re.IGNORECASE,
    ),
)
_ACTION_CATEGORIES = {
    "test": re.compile(r"\b(?:no[ -]?load\s+test|test(?:s|ing)?|trial)\b", re.I),
    "inspection": re.compile(r"\binspection(?:s)?\b", re.I),
    "check": re.compile(r"\bchecks?\b", re.I),
    "alignment": re.compile(r"\balign(?:ment|ed|ing)?\b", re.I),
    "replacement": re.compile(r"\breplac(?:e|ed|ement|ing)\b", re.I),
    "repair": re.compile(r"\brepair(?:ed|ing|s)?\b", re.I),
    "installation": re.compile(r"\binstall(?:ed|ation|ing|s)?\b", re.I),
    "delivery": re.compile(r"\bdeliver(?:ed|y|ing|ies)?\b", re.I),
    "receipt": re.compile(r"\breceiv(?:e|ed|ing|es)\b", re.I),
    "closure": re.compile(r"\bclos(?:e|ed|ure|ing)\b", re.I),
    "review": re.compile(r"\breview(?:ed|ing|s)?\b", re.I),
    "verification": re.compile(r"\bverif(?:y|ied|ication|ying)\b", re.I),
    "operation": re.compile(r"\boperat(?:e|ed|ion|ions|ing)\b", re.I),
    "documentation": re.compile(r"\bdocument(?:ed|ation|ing|s)?\b", re.I),
}
_DIRECTIVE_WORDS = re.compile(
    r"\b(?:must|should|shall|needs?\s+to|required\s+to|recommend(?:s|ed)?|"
    r"requested|planned|pending|before|until|conduct|perform|complete|verify|"
    r"inspect|replace|document|confirm|check|await(?:ing)?)\b",
    re.IGNORECASE,
)
_COMPLETED_EVIDENCE_PATTERNS = (
    re.compile(
        r"\b(?:was|were|has been|have been|had been|already|successfully)\s+"
        r"(?:fully\s+)?(?:completed|performed|conducted|executed|installed|replaced|"
        r"repaired|verified|received|delivered|closed|approved|commissioned)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:maintenance|operator|technician|team|staff|supplier|stores|auditor|crew|"
        r"personnel)\s+(?:has\s+|have\s+|had\s+)?(?:completed|performed|conducted|"
        r"executed|installed|replaced|repaired|verified|received|delivered|closed|"
        r"approved|commissioned)\b",
        re.IGNORECASE,
    ),
)


def _clause_prefix(text: str, end: int) -> str:
    """Return the current clause prefix, so earlier negation cannot mask later claims."""
    prefix = text[:end]
    boundary = max(
        prefix.rfind("."), prefix.rfind(";"), prefix.rfind("!"), prefix.rfind("?"),
        prefix.rfind(" but "), prefix.rfind(" however "), prefix.rfind(" although "),
    )
    return prefix[boundary + 1:]


def _is_negated_or_modal_completion(text: str, match_start: int) -> bool:
    prefix = _clause_prefix(text, match_start)
    # Do not treat the technical phrase "no-load test" as a negation. Detect
    # actual absence statements only when "no" is followed by an action noun.
    if re.search(
        r"\bno\s+(?:such\s+)?(?:test|inspection|check|review|replacement|repair|"
        r"installation|delivery|receipt|verification|operation|action|work)\b"
        r"[^.!?;]{0,45}$",
        prefix,
        re.IGNORECASE,
    ):
        return True
    return bool(re.search(
        r"\b(?:not|never|without|may|might|could|should|shall|will|would|must|"
        r"pending|planned|requested|recommended|required|needs\s+to|to\s+be)\b"
        r"[^.!?;]{0,55}$",
        prefix,
        re.IGNORECASE,
    ))


def _completed_action_categories(text: str, *, claim: bool) -> set[str]:
    """Find action categories explicitly described as completed in a claim or source."""
    value = normalize_unicode_text(text)
    categories: set[str] = set()
    patterns = _COMPLETION_ASSERTION_PATTERNS if claim else _COMPLETED_EVIDENCE_PATTERNS
    for pattern in patterns:
        for match in pattern.finditer(value):
            if claim and _is_negated_or_modal_completion(value, match.start()):
                continue
            context = value[max(0, match.start() - 80):min(len(value), match.end() + 40)]
            matched_categories = {
                name for name, category_pattern in _ACTION_CATEGORIES.items()
                if category_pattern.search(context)
            }
            categories.update(matched_categories or {"generic"})
    if not claim:
        # Phrases such as "after replacement" state that replacement preceded
        # the follow-up instruction; they do not say the follow-up was completed.
        for category in ("replacement", "repair", "installation", "delivery", "receipt"):
            if re.search(rf"\bafter\s+{category}\b", value, re.I):
                categories.add(category)
    return categories


def _prescribed_action_categories(text: str) -> set[str]:
    """Find actions that the evidence directs, requests, or leaves pending."""
    value = normalize_unicode_text(text)
    categories: set[str] = set()
    for name, category_pattern in _ACTION_CATEGORIES.items():
        for match in category_pattern.finditer(value):
            context = value[max(0, match.start() - 70):min(len(value), match.end() + 70)]
            if _DIRECTIVE_WORDS.search(context):
                categories.add(name)
                break
    return categories


def _completion_claim_conflicts_with_evidence(claim_text: str, quotes: list[str]) -> bool:
    """Catch planned-versus-completed inversions without rejecting unrelated actions."""
    claim_actions = _completed_action_categories(claim_text, claim=True)
    if not claim_actions:
        return False
    evidence_text = normalize_unicode_text("\n".join(quotes))
    evidence_completed = _completed_action_categories(evidence_text, claim=False)
    evidence_prescribed = _prescribed_action_categories(evidence_text)
    unsupported_completed_actions = claim_actions - evidence_completed
    if not unsupported_completed_actions:
        return False
    if "generic" in unsupported_completed_actions:
        return bool(evidence_prescribed and not evidence_completed)
    return bool(unsupported_completed_actions.intersection(evidence_prescribed))


def validate_grounded_claims(
    raw_response: str,
    documents: list[Any],
    *,
    question: str = "",
    max_quote_chars: int = 1800,
    allow_partial: bool = False,
) -> tuple[str, str]:
    """Validate claims against exact selected-source excerpts and typed provenance.

    ``question`` is retained for call-site compatibility and diagnostics only.
    It is never treated as evidence: a date, ID, or number appearing only in the
    user's question cannot authorize the answer to state it as a fact.

    A date stated directly in an exact quoted body passage is supported by that
    quotation. Otherwise, the generator must provide a ``date_references`` entry
    whose source is cited and whose typed basis matches record-date or event-time
    metadata. This avoids relying on natural-language cue lists and tolerates a
    model that labels a body-text date with the wrong metadata basis.
    """
    del question  # Explicitly prevent user-query text from becoming evidence.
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
            if isinstance(candidate, dict) and isinstance(candidate.get("claims"), list):
                payload = candidate
                break
        if payload is None:
            return "", "The answer was not valid JSON with source-verifiable claims."

    claims = payload.get("claims") if isinstance(payload, dict) else None
    if not isinstance(claims, list) or not claims:
        return "", "The answer contained no source-verifiable claims."

    document_list = list(documents or [])
    source_labels = build_source_label_map(document_list)
    source_passages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    temporal_by_source: dict[str, dict[str, set[tuple[int, int, int | None]]]] = {}
    for document in document_list:
        metadata = dict(getattr(document, "metadata", {}) or {})
        source = source_label_for_document(document, source_labels).casefold()
        full_content = str(getattr(document, "page_content", "") or "")
        passage = full_content[:max_quote_chars]
        record_dates, event_dates = _metadata_dates(metadata, full_content)
        frontmatter = _frontmatter_fields(full_content)
        document_type = str(metadata.get("document_type") or frontmatter.get("document_type") or "").strip()
        temporal = temporal_by_source.setdefault(
            source, {"record_dates": set(), "event_dates": set(), "document_types": set(), "record_ids": set()}
        )
        temporal["record_dates"].update(record_dates)
        temporal["event_dates"].update(event_dates)
        if document_type:
            temporal["document_types"].add(document_type)
        # A typed frontmatter document_id establishes the identity of this source
        # record. It is distinct from an arbitrary ID in a filename or an internal
        # Chroma UUID. It may support the source's own record ID in a claim.
        source_record_id = _frontmatter_fields(full_content).get("document_id", "")
        temporal["record_ids"].update(value.casefold() for value in _industrial_ids(source_record_id))
        source_passages[source].append({
            "content": passage,
            "section": _section_path_without_filename(
                str(metadata.get("section_path") or ""), metadata
            ),
            # Keep event-time provenance on the selected chunk that carries it.
            "event_dates": event_dates,
            "record_dates": record_dates,
            "document_type": document_type,
        })

    verified: list[str] = []
    rejected: list[str] = []

    for index, item in enumerate(claims, start=1):
        if not isinstance(item, dict):
            rejected.append(f"claim {index} had an invalid shape")
            continue
        text = str(item.get("text", "")).strip()
        normalized_claim_text = normalize_unicode_text(text)
        evidence = item.get("evidence")
        if evidence is None and item.get("source") and item.get("quote"):
            evidence = [{"source": item.get("source"), "quote": item.get("quote")}]
        if not isinstance(evidence, list) or not evidence:
            rejected.append(f"claim {index} did not provide source evidence")
            continue

        verified_quotes: list[str] = []
        verified_sources: list[str] = []
        quote_by_source: dict[str, list[str]] = defaultdict(list)
        evidence_error = False

        for evidence_item in evidence:
            if not isinstance(evidence_item, dict):
                evidence_error = True
                break
            source_label = str(evidence_item.get("source", "")).strip()
            quote = str(evidence_item.get("quote", "")).strip()
            source_key = source_label.casefold()
            candidate_passages = source_passages.get(source_key, [])
            normalized_quote = _normal_space(quote)
            # A quote can occur in more than one overlapping chunk from the same
            # source. Retain every exact match so section scope and date metadata
            # are not selected arbitrarily from the first matching chunk.
            matches = [
                passage for passage in candidate_passages
                if normalized_quote and normalized_quote in _normal_space(passage["content"])
            ]
            if not source_label or not quote or not matches:
                evidence_error = True
                break
            verified_quotes.append(quote)
            verified_sources.append(source_label)
            quote_by_source[source_key].append(quote)

        if not text or evidence_error or not verified_quotes:
            rejected.append(f"claim {index} did not match every quote to a selected source passage")
            continue
        if any(source.casefold() in text.casefold() for source in verified_sources):
            rejected.append(f"claim {index} put a source label in the user-facing text")
            continue
        if _completion_claim_conflicts_with_evidence(text, verified_quotes):
            rejected.append(
                f"claim {index} describes an action as completed, but its cited passages only prescribe or request the action"
            )
            continue

        # Rebuild aligned quote/section pairs, accounting for overlapping chunks.
        aligned_quotes: list[str] = []
        aligned_sections: list[str] = []
        for evidence_item in evidence:
            source_key = str(evidence_item.get("source", "")).strip().casefold()
            quote = str(evidence_item.get("quote", "")).strip()
            normalized_quote = _normal_space(quote)
            for passage in source_passages.get(source_key, []):
                if normalized_quote and normalized_quote in _normal_space(passage["content"]):
                    aligned_quotes.append(quote)
                    aligned_sections.append(_section_context_for_quote(
                        passage["content"], quote, passage["section"]
                    ))

        claim_ids = _industrial_ids(text)
        cited_source_keys = {value.casefold() for value in verified_sources}
        quote_ids = {
            value.casefold()
            for quote, section in zip(aligned_quotes, aligned_sections)
            for value in (_industrial_ids(quote) + _industrial_ids(section))
        }
        cited_record_ids = set().union(*(
            temporal_by_source.get(source, {}).get("record_ids", set())
            for source in cited_source_keys
        )) if cited_source_keys else set()
        missing_ids = [
            value for value in claim_ids
            if value.casefold() not in quote_ids and value.casefold() not in cited_record_ids
        ]
        if not missing_ids and len(set(value.casefold() for value in claim_ids)) > 1:
            if not _ids_form_connected_evidence(claim_ids, aligned_quotes, aligned_sections):
                # The primary identifier of a source record is connected to the
                # quoted content of that same record by source identity. Do not
                # extend this exception to two arbitrary IDs that merely occur in
                # separate sentences or separate documents.
                self_record_connection = False
                for source in cited_source_keys:
                    record_ids = temporal_by_source.get(source, {}).get("record_ids", set())
                    if not record_ids.intersection(value.casefold() for value in claim_ids):
                        continue
                    source_quote_ids = {
                        value.casefold()
                        for quote in quote_by_source.get(source, [])
                        for value in _industrial_ids(quote)
                    }
                    other_claim_ids = {
                        value.casefold() for value in claim_ids
                        if value.casefold() not in record_ids
                    }
                    if other_claim_ids and other_claim_ids.issubset(source_quote_ids):
                        self_record_connection = True
                        break
                if not self_record_connection:
                    missing_ids = ["relationship between cited identifiers is not established by explicit source text"]

        missing_dates: list[str] = []
        date_diagnostics: list[str] = []
        date_references = item.get("date_references", [])
        for date_value, date_start, date_end in _date_mentions(normalized_claim_text):
            if not _date_reference_is_supported(
                date_value, normalized_claim_text, (date_start, date_end), date_references,
                cited_source_keys, temporal_by_source, quote_by_source, source_passages,
            ):
                missing_dates.append(_format_date(date_value))
                date_diagnostics.append(_date_provenance_diagnostic(
                    date_value, normalized_claim_text, (date_start, date_end), date_references,
                    cited_source_keys, temporal_by_source, quote_by_source,
                ))

        quote_quantities = set().union(*(_measurements(quote) for quote in verified_quotes))
        claim_quantities = _measurements(text)
        missing_quantities = {
            candidate for candidate in claim_quantities
            if not _quantity_supported(candidate, quote_quantities)
        }
        if not missing_quantities and claim_ids and claim_quantities:
            for quantity in claim_quantities:
                if not _measurement_is_bound_to_claim_id(
                    quantity, claim_ids, aligned_quotes, aligned_sections
                ):
                    missing_quantities.add(quantity)

        if missing_ids or missing_dates or missing_quantities:
            details = []
            if missing_ids:
                details.append(f"identifiers={missing_ids}")
            if missing_dates:
                details.append(
                    f"dates={missing_dates}; no matching exact-quote or typed source provenance. "
                    + "; ".join(date_diagnostics[:3])
                )
            if missing_quantities:
                details.append(f"numeric_values={sorted(missing_quantities)}")
            rejected.append(f"claim {index} introduced unsupported " + ", ".join(details))
            continue
        verified.append(text)

    # Default mode remains fail-closed for compatibility. Interactive normal mode
    # opts into partial results: invalid claims are withheld individually while
    # independently verified claims remain useful. The caller must label the
    # answer partial and expose the rejection summary as an evidence limitation.
    rejection_summary = "; ".join(rejected[:6])
    if rejected and not allow_partial:
        return "", rejection_summary
    if not verified:
        return "", rejection_summary or "The answer had no claims that passed source verification."
    return "\n".join(f"- {claim}" for claim in verified), rejection_summary if rejected else ""
