"""Shared, versioned industrial GraphRAG schema and retrieval policy."""

SCHEMA_VERSION = "2.0.0"
EXTRACTION_VERSION = "industrial-relations-v3"
PROMPT_VERSION = "relation-prompt-v2"
PARSER_VERSION = "document-loader-v2"
CHUNKER_VERSION = "structure-overlap-v2"
INFERENCE_RULES_VERSION = "rules-v3"

ENTITY_TYPES = frozenset({
    "ASSET", "COMPONENT", "SENSOR", "WORK_ORDER", "EVENT", "VENDOR",
    "PERSON", "LOCATION", "PART", "DOCUMENT", "PURCHASE_ORDER", "INSPECTION",
})

# Directions are expressed as (subject type, relation, object type).
RELATION_SCHEMA = {
    ("ASSET", "HAS_COMPONENT", "COMPONENT"),
    ("ASSET", "LOCATED_IN", "LOCATION"),
    ("ASSET", "SUPPLIED_BY", "VENDOR"),
    ("SENSOR", "MEASURES", "ASSET"), ("SENSOR", "LOCATED_IN", "ASSET"),
    ("ASSET", "HAS_SENSOR", "SENSOR"), ("ASSET", "USES_PART", "PART"),
    ("EVENT", "FAILED_ON", "ASSET"), ("EVENT", "OBSERVED_ON", "ASSET"),
    ("EVENT", "DETECTED", "ASSET"), ("EVENT", "AFFECTS", "ASSET"),
    ("EVENT", "FAILED_ON", "COMPONENT"), ("EVENT", "OBSERVED_ON", "COMPONENT"),
    ("EVENT", "DETECTED", "COMPONENT"), ("EVENT", "CAUSED", "EVENT"),
    ("EVENT", "LED_TO", "EVENT"), ("EVENT", "PRECEDED_FAILURE", "EVENT"),
    ("EVENT", "PREVENTED", "EVENT"), ("WORK_ORDER", "TARGETS", "ASSET"),
    ("WORK_ORDER", "REPAIRED_BY", "VENDOR"), ("WORK_ORDER", "INSPECTED_BY", "PERSON"),
    ("WORK_ORDER", "REQUIRES", "PART"), ("WORK_ORDER", "RESOLVED_BY", "PERSON"),
    ("WORK_ORDER", "GENERATED_FROM", "EVENT"), ("WORK_ORDER", "GENERATED", "PERSON"),
    ("WORK_ORDER", "DELAYED_BY", "VENDOR"), ("WORK_ORDER", "DELAYED_BY", "PURCHASE_ORDER"),
    ("PURCHASE_ORDER", "BLOCKS", "WORK_ORDER"), ("PART", "SUPPLIED_BY", "VENDOR"),
    ("PERSON", "INSPECTED_BY", "ASSET"), ("INSPECTION", "TARGETS", "ASSET"),
    ("INSPECTION", "INSPECTED_BY", "PERSON"), ("INSPECTION", "GENERATED_FROM", "EVENT"),
    ("DOCUMENT", "RELATED_TO", "ASSET"), ("DOCUMENT", "RELATED_TO", "EVENT"),
}
RELATION_TYPES = frozenset(rel for _, rel, _ in RELATION_SCHEMA)
INFERRED_RELATION_TYPES = frozenset({"CONTRIBUTED_TO_FAILURE"})
ALL_RELATION_TYPES = RELATION_TYPES | INFERRED_RELATION_TYPES

# Only justified structural rule templates. Claims keep explicit premise links.
INFERENCE_RULES = {
    "supply_chain_bottleneck": {
        "name": "supply_chain_bottleneck",
        "version": INFERENCE_RULES_VERSION,
        "premises": ("DELAYED_BY", "TARGETS", "FAILED_ON"),
        "conclusion": "CONTRIBUTED_TO_FAILURE",
        "description": "A delayed vendor is associated with an asset failure; this is contribution, not proven causation.",
    }
}
