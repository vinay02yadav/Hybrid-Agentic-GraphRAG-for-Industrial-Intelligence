import json
import logging
import os
import re
import difflib
import time
from typing import Any, Dict, List

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from neo4j import GraphDatabase
from langchain_groq import ChatGroq

from gliner import GLiNER
from embeddings import LocalSentenceTransformerEmbeddings

logger = logging.getLogger(__name__)

ALLOWED_BASE_TYPES = {
    "ASSET",
    "COMPONENT",
    "SENSOR",
    "WORK_ORDER",
    "EVENT",
    "VENDOR",
    "PERSON",
    "LOCATION",
    "PART",
    "DOCUMENT",
    "PURCHASE_ORDER",
    "INSPECTION",
}

ALLOWED_RELATIONS = {
    "HAS_COMPONENT",
    "LOCATED_IN",
    "SUPPLIED_BY",
    "HAS_SENSOR",
    "USES_PART",
    "MEASURES",
    "DETECTED",
    "TARGETS",
    "GENERATED",
    "INSPECTED_BY",
    "REPAIRED_BY",
    "REQUIRES",
    "CAUSED",
    "LED_TO",
    "PREVENTED",
    "DELAYED_BY",
    "RESOLVED_BY",
    "OCCURRED_BEFORE",
    "RELATED_TO",
    "OBSERVED_ON",
    "FAILED_ON",
    "BLOCKS",
    "AFFECTS",
    "GENERATED_FROM",
}

VALIDATION_SCHEMA = {
    ("ASSET", "COMPONENT"): {"HAS_COMPONENT"},
    ("ASSET", "LOCATION"): {"LOCATED_IN"},
    ("ASSET", "VENDOR"): {"SUPPLIED_BY", "REPAIRED_BY"},
    ("SENSOR", "ASSET"): {"MEASURES", "LOCATED_IN"},
    ("EVENT", "ASSET"): {"FAILED_ON", "CAUSED", "OBSERVED_ON", "DETECTED", "AFFECTS"},
    ("EVENT", "COMPONENT"): {"FAILED_ON", "CAUSED", "OBSERVED_ON", "DETECTED"},
    ("EVENT", "EVENT"): {"LED_TO", "OCCURRED_BEFORE", "CAUSED", "PREVENTED"},
    ("WORK_ORDER", "ASSET"): {"TARGETS", "REPAIRED_BY", "INSPECTED_BY"},
    ("WORK_ORDER", "VENDOR"): {"DELAYED_BY"},
    ("PART", "VENDOR"): {"SUPPLIED_BY"},
    ("PERSON", "WORK_ORDER"): {"GENERATED", "RESOLVED_BY"},
    ("PERSON", "ASSET"): {"INSPECTED_BY"},
    ("PURCHASE_ORDER", "WORK_ORDER"): {"BLOCKS", "DELAYED_BY"},
    ("WORK_ORDER", "EVENT"): {"GENERATED_FROM", "RESOLVED_BY"},
    ("INSPECTION", "ASSET"): {"AFFECTS", "TARGETS", "INSPECTED_BY"},
    ("INSPECTION", "EVENT"): {"GENERATED_FROM", "LED_TO"},
}

GRAPH_INFERENCE_RULES = [
    {
        "name": "Event Progression",
        "cypher": """
        MATCH (obs:EVENT)-[:OBSERVED_ON|DETECTED]->(a:ASSET)<-[:TARGETS|REPAIRED_BY]-(maint:WORK_ORDER)
        WHERE id(obs) <> id(maint)
        MERGE (obs)-[r:LED_TO]->(maint)
        ON CREATE SET r.inferred = true, r.rule = 'Event Progression'
        """,
    },
    {
        "name": "Supply Chain Bottleneck",
        "cypher": """
        MATCH (v:VENDOR)<-[:DELAYED_BY]-(w:WORK_ORDER)-[:TARGETS]->(a:ASSET)<-[:FAILED_ON]-(fail:EVENT)
        MERGE (v)-[r:CONTRIBUTED_TO_FAILURE]->(fail)
        ON CREATE SET r.inferred = true, r.rule = 'Supply Chain Bottleneck'
        """,
    },
]

RELATION_EXTRACTION_PROMPT = """
You are a deterministic industrial knowledge graph extractor.

Read the following text chunk:
{chunk_text}

Extract relationships ONLY between these verified entities:
{entities_list}

ALLOWED RELATIONSHIPS (DO NOT INVENT OTHERS):
{allowed_relations}

Return valid JSON in this exact structure:
{{
  "relationships": [
    {{
      "source": "exact entity name",
      "target": "exact entity name",
      "relation": "MUST BE FROM ALLOWED LIST", 
      "exact_sentence": "The verbatim sentence from the text proving this"
    }}
  ]
}}
If no valid relationships exist, return [].
"""


class GraphBuilder:
    def __init__(
        self,
        embedding_engine: LocalSentenceTransformerEmbeddings,
        temperature: float = 0.0,
    ):
        load_dotenv()
        self.uri = os.getenv("NEO4J_URI")
        self.username = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        self.api_key = os.getenv("GROQ_API_KEY")

        if not self.uri or not self.username or not self.password:
            raise RuntimeError("Missing Neo4j configuration in .env.")

        self.driver = GraphDatabase.driver(
            self.uri, auth=(self.username, self.password)
        )

        import yaml_reader

        yaml_config = yaml_reader.YamlConfigReader("application.yaml")
        self.llm = ChatGroq(
            model_name=yaml_config.get("model") or "llama-3.3-70b-versatile",
            temperature=temperature,
            api_key=self.api_key,
        )

        self.relation_chain = (
            PromptTemplate(
                template=RELATION_EXTRACTION_PROMPT,
                input_variables=["chunk_text", "entities_list", "allowed_relations"],
            )
            | self.llm
            | JsonOutputParser()
        )

        self._verify_connection()
        self._create_constraints_and_indexes()

        self.master_entities = {}
        logger.info(
            "Loading GLiNER and utilizing shared BGE Embedding wrapper for Organic Learning..."
        )
        self.gliner_model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
        self.embedding_engine = embedding_engine

    def _verify_connection(self) -> None:
        try:
            self.driver.verify_connectivity()
            logger.info("Neo4j connectivity verified.")
        except Exception as exc:
            self.driver.close()
            raise RuntimeError(f"Could not connect to Neo4j: {exc}") from exc

    def _create_constraints_and_indexes(self) -> None:
        queries = [
            "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_key IS UNIQUE",
            "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.name)",
        ]
        with self.driver.session(database=self.database) as session:
            for query in queries:
                session.run(query)

    def build_graph(self, documents: List[Document]) -> Dict[str, int]:
        if not documents:
            return {"chunks_processed": 0}

        # TRACKING METRICS ADDED HERE
        summary = {
            "chunks_processed": 0,
            "entities_created": 0,
            "edges_inferred": 0,
            "llm_calls_made": 0,
            "llm_calls_bypassed": 0,
        }

        for document in documents:
            try:
                metadata = dict(document.metadata or {})
                self._validate_chunk_metadata(metadata)

                extraction = self._extract_graph_data(document.page_content, metadata)
                self._store_chunk(
                    document.page_content,
                    metadata,
                    extraction["entities"],
                    extraction["relationships"],
                )

                summary["chunks_processed"] += 1
                summary["entities_created"] += len(extraction["entities"])

                # Update Tracking
                if extraction["llm_used"]:
                    summary["llm_calls_made"] += 1
                else:
                    summary["llm_calls_bypassed"] += 1

            except Exception as exc:
                logger.exception(
                    f"Graph indexing failed for chunk {metadata.get('chunk_id')}: {exc}"
                )

        inferred = self._run_topological_enrichment()
        summary["edges_inferred"] = inferred

        # BOLD TERMINAL REPORT FOR INTERVIEWS/CLIENTS
        total = summary["chunks_processed"]
        bypassed = summary["llm_calls_bypassed"]
        savings = (bypassed / total * 100) if total > 0 else 0

        report = f"""
\033[1;32m
=========================================================
💰 GRAPH INGESTION EFFICIENCY & COST SAVINGS REPORT 💰
=========================================================
Total Chunks Processed   : {total}
LLM Calls Prevented      : {bypassed} 
LLM Calls Made           : {summary['llm_calls_made']}

🚀 API Cost Savings      : {savings:.1f}% 
(Thanks to GLiNER, Regex, and single-entity filtering!)
=========================================================
\033[0m
"""
        print(report)
        logger.info(f"Graph build complete: {summary}")
        return summary

    def _extract_graph_data(
        self, chunk_text: str, metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        if metadata is None:
            metadata = {}
        resolved_entities = {}
        llm_used = False  # Track if LLM was triggered

        text_to_scan = (
            chunk_text
            + " "
            + str(metadata.get("source", ""))
            + " "
            + str(metadata.get("section_path", ""))
        )
        industrial_patterns = {
            "ASSET": r"\b([A-Z]{1,3}-\d{3})\b",
            "WORK_ORDER": r"\b(WO-\d{4})\b",
            "PURCHASE_ORDER": r"\b(PO-\d{4})\b",
            "EVENT": r"\b(EV-\d{4}|INC-\d{4})\b",
            "INSPECTION": r"\b(IR-\d{4}|INSP-\d{4})\b",
            "DOCUMENT": r"\b(OEM-\d{4}|SOP-\d{4})\b",
        }

        for base_type, pattern in industrial_patterns.items():
            for match in re.finditer(pattern, text_to_scan):
                ent_name = match.group(1)
                resolved_data = self._resolve_entity_deterministic(
                    ent_name, fallback_base_type=base_type
                )
                resolved_entities[resolved_data["entity_key"]] = resolved_data

        gliner_results = self.gliner_model.predict_entities(
            chunk_text, list(ALLOWED_BASE_TYPES), threshold=0.5
        )
        for ent in gliner_results:
            raw_name = ent["text"].strip()
            if len(raw_name) > 2:
                resolved_data = self._resolve_entity_deterministic(
                    raw_name, fallback_base_type=ent["label"].upper()
                )
                if resolved_data["entity_key"] not in resolved_entities:
                    resolved_entities[resolved_data["entity_key"]] = resolved_data

        final_entities = list(resolved_entities.values())
        validated_relationships = []
        name_to_node = {e["name"]: e for e in final_entities}

        for e1 in final_entities:
            for e2 in final_entities:
                if e1["entity_key"] == e2["entity_key"]:
                    continue

                t1, t2 = e1["base_type"], e2["base_type"]
                rel = None

                if t1 == "PURCHASE_ORDER" and t2 == "WORK_ORDER":
                    rel = "BLOCKS"
                elif t1 == "WORK_ORDER" and t2 == "EVENT":
                    rel = "GENERATED_FROM"
                elif t1 == "INSPECTION" and t2 == "ASSET":
                    rel = "INSPECTED_BY"
                elif t1 == "EVENT" and t2 == "ASSET":
                    rel = "FAILED_ON"
                elif t1 == "WORK_ORDER" and t2 == "ASSET":
                    rel = "TARGETS"
                elif t1 == "DOCUMENT" and t2 == "ASSET":
                    rel = "RELATED_TO"

                if rel:
                    validated_relationships.append(
                        {
                            "source_key": e1["entity_key"],
                            "target_key": e2["entity_key"],
                            "relation": rel,
                            "exact_sentence": "Deterministically mapped via structural co-occurrence.",
                        }
                    )

        if len(final_entities) > 1:
            llm_used = True  # We are officially calling the LLM
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    response = self.relation_chain.invoke(
                        {
                            "chunk_text": chunk_text,
                            "entities_list": json.dumps(list(name_to_node.keys())),
                            "allowed_relations": ", ".join(ALLOWED_RELATIONS),
                        }
                    )
                    for rel in response.get("relationships", []):
                        src_name, tgt_name = rel.get("source"), rel.get("target")
                        if src_name in name_to_node and tgt_name in name_to_node:
                            src_node, tgt_node = (
                                name_to_node[src_name],
                                name_to_node[tgt_name],
                            )
                            rel_type = self._clean_relation(rel.get("relation"))
                            if self._is_relation_valid(
                                src_node["base_type"], tgt_node["base_type"], rel_type
                            ):
                                validated_relationships.append(
                                    {
                                        "source_key": src_node["entity_key"],
                                        "target_key": tgt_node["entity_key"],
                                        "relation": rel_type,
                                        "exact_sentence": rel.get("exact_sentence", ""),
                                    }
                                )
                    break
                except Exception as e:
                    error_msg = str(e).lower()
                    if "429" in error_msg or "rate limit" in error_msg:
                        match_sec = re.search(r"try again in ([\d\.]+)s", error_msg)
                        match_ms = re.search(r"try again in ([\d\.]+)ms", error_msg)
                        match_min = re.search(r"try again in ([\d\.]+)m", error_msg)

                        if match_sec:
                            wait_time = float(match_sec.group(1)) + 1.0
                        elif match_ms:
                            wait_time = (float(match_ms.group(1)) / 1000.0) + 1.0
                        elif match_min:
                            wait_time = (float(match_min.group(1)) * 60.0) + 1.0
                        else:
                            wait_time = (2**attempt) * 2.0

                        logger.warning(
                            f"⏳ Rate Limit hit in Graph Builder. Pausing pipeline for {wait_time:.2f} seconds... (Attempt {attempt+1}/{max_retries})"
                        )
                        time.sleep(wait_time)
                    else:
                        logger.warning(
                            f"Relation extraction failed (non-rate limit): {e}"
                        )
                        break

        return {
            "entities": final_entities,
            "relationships": validated_relationships,
            "llm_used": llm_used,
        }

    def _resolve_entity_deterministic(
        self, raw_name: str, fallback_base_type: str
    ) -> Dict[str, str]:
        normalized = raw_name.strip().lower()
        base_key = re.sub(r"[^a-z0-9]", "", normalized)

        if base_key in self.master_entities:
            master = self.master_entities[base_key]
            return {
                "entity_key": master["canonical_key"],
                "name": master["raw_id"],
                "base_type": master["base_type"],
                "specific_type": master["specific_type"],
            }

        best_syn_score, best_syn_master = 0.0, None
        for master in self.master_entities.values():
            score = difflib.SequenceMatcher(
                None, normalized, master["search_string"]
            ).ratio()
            if score > best_syn_score:
                best_syn_score, best_syn_master = score, master

        if best_syn_score > 0.88 and best_syn_master:
            return {
                "entity_key": best_syn_master["canonical_key"],
                "name": best_syn_master["raw_id"],
                "base_type": best_syn_master["base_type"],
                "specific_type": best_syn_master["specific_type"],
            }

        if self.master_entities:
            query_vector = np.array(self.embedding_engine.embed_query(raw_name))
            best_sem_score, best_sem_master = 0.0, None
            for master in self.master_entities.values():
                if fallback_base_type == master["base_type"]:
                    master_vector = np.array(master["embedding"])
                    sim = np.dot(query_vector, master_vector) / (
                        np.linalg.norm(query_vector) * np.linalg.norm(master_vector)
                    )
                    if sim > best_sem_score:
                        best_sem_score, best_sem_master = sim, master

            if best_sem_score > 0.90 and best_sem_master:
                return {
                    "entity_key": best_sem_master["canonical_key"],
                    "name": best_sem_master["raw_id"],
                    "base_type": best_sem_master["base_type"],
                    "specific_type": best_sem_master["specific_type"],
                }

        safe_name = self._clean_name(raw_name)
        new_entry = {
            "canonical_key": base_key,
            "raw_id": safe_name,
            "search_string": normalized,
            "base_type": fallback_base_type,
            "specific_type": fallback_base_type,
            "embedding": self.embedding_engine.embed_query(safe_name),
        }
        self.master_entities[base_key] = new_entry

        return {
            "entity_key": base_key,
            "name": safe_name,
            "base_type": fallback_base_type,
            "specific_type": fallback_base_type,
        }

    def _is_relation_valid(self, src_type: str, tgt_type: str, relation: str) -> bool:
        if relation not in ALLOWED_RELATIONS:
            return False
        allowed_set = VALIDATION_SCHEMA.get((src_type, tgt_type))
        if allowed_set and relation in allowed_set:
            return True
        return relation == "RELATED_TO"

    def _run_topological_enrichment(self) -> int:
        logger.info("Executing Phase 2: Configurable Edge Inference (Cypher)...")
        inferred_count = 0
        with self.driver.session(database=self.database) as session:
            for rule in GRAPH_INFERENCE_RULES:
                try:
                    result = session.run(rule["cypher"])
                    count = result.consume().counters.relationships_created
                    inferred_count += count
                    if count > 0:
                        logger.info(
                            f"Rule '{rule['name']}' inferred {count} new edges."
                        )
                except Exception as e:
                    logger.error(f"Failed to execute rule '{rule['name']}': {e}")
        return inferred_count

    def _store_chunk(
        self, chunk_text: str, metadata: Dict, entities: List, relationships: List
    ) -> None:
        chunk_props = {
            "chunk_id": str(metadata["chunk_id"]),
            "document_id": str(metadata.get("document_id", "doc")),
            "text": chunk_text,
            "source": str(metadata.get("source", "Unknown")),
            "section_path": str(metadata.get("section_path", "Main")),
        }
        with self.driver.session(database=self.database) as session:
            session.execute_write(
                self._write_transaction, chunk_props, entities, relationships
            )

    def _write_transaction(
        self, tx, chunk_props: Dict, entities: List, relationships: List
    ) -> None:
        tx.run(
            """
            MERGE (d:Document {document_id: $document_id}) SET d.source = $source
            MERGE (c:Chunk {chunk_id: $chunk_id}) SET c.text = $text, c.section_path = $section_path
            MERGE (d)-[:HAS_CHUNK]->(c)
            """,
            **chunk_props,
        )

        for e in entities:
            base = self._clean_entity_type(e["base_type"])
            spec = self._clean_entity_type(e["specific_type"])
            labels = f":{base}" if base == spec else f":{base}:{spec}"

            tx.run(
                f"""
                MERGE (n:Entity {{entity_key: $entity_key}})
                ON CREATE SET n.name = $name, n.base_type = $base_type, n.specific_type = $specific_type
                SET n{labels}
                WITH n
                MATCH (c:Chunk {{chunk_id: $chunk_id}})
                MERGE (n)-[:MENTIONED_IN]->(c)
                """,
                entity_key=e["entity_key"],
                name=e["name"],
                base_type=e["base_type"],
                specific_type=e["specific_type"],
                chunk_id=chunk_props["chunk_id"],
            )

        for r in relationships:
            tx.run(
                f"""
                MATCH (s:Entity {{entity_key: $source_key}}), (t:Entity {{entity_key: $target_key}})
                MERGE (s)-[rel:{r['relation']}]->(t)
                ON CREATE SET 
                    rel.exact_sentence = $exact_sentence,
                    rel.chunk_ids = [$chunk_id]
                ON MATCH SET 
                    rel.chunk_ids = CASE WHEN NOT $chunk_id IN rel.chunk_ids THEN rel.chunk_ids + $chunk_id ELSE rel.chunk_ids END
                """,
                source_key=r["source_key"],
                target_key=r["target_key"],
                exact_sentence=r["exact_sentence"],
                chunk_id=chunk_props["chunk_id"],
            )

    @staticmethod
    def _validate_chunk_metadata(metadata: Dict[str, Any]) -> None:
        if not metadata.get("chunk_id"):
            raise ValueError("Missing chunk_id in metadata.")

    @staticmethod
    def _clean_name(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value)).strip()[:200]

    @staticmethod
    def _clean_entity_type(value: Any) -> str:
        return re.sub(r"[^A-Z0-9_]", "_", str(value).upper()).strip("_")[:80] or "OTHER"

    @staticmethod
    def _clean_relation(value: Any) -> str:
        return re.sub(r"[^A-Z0-9_]", "_", str(value).upper()).strip("_")[:100]

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
