import logging
import os
import re
from typing import Any, Dict, List

import numpy as np
from dotenv import load_dotenv
from neo4j import GraphDatabase

from embeddings import LocalSentenceTransformerEmbeddings

logger = logging.getLogger(__name__)

INTENT_ROUTING_MAP = {
    "RootCause": [
        "CAUSED",
        "LED_TO",
        "PRECEDED_FAILURE",
        "FAILED_ON",
        "CONTRIBUTED_TO_FAILURE",
        "HAS_COMPONENT",
        "DETECTED",
        "OBSERVED_ON",
        "GENERATED_FROM",
    ],
    "Maintenance": [
        "REPAIRED_BY",
        "INSPECTED_BY",
        "TARGETS",
        "REQUIRES",
        "RESOLVED_BY",
        "GENERATED",
        "RELATED_TO",
    ],
    "SupplyChain": [
        "SUPPLIED_BY",
        "DELAYED_BY",
        "USES_PART",
        "CONTRIBUTED_TO_FAILURE",
        "BLOCKS",
    ],
    "Operations": ["MEASURES", "OBSERVED_ON", "LOCATED_IN", "HAS_SENSOR"],
    "General": [],
}

RELATION_WEIGHTS = {
    "CONTRIBUTED_TO_FAILURE": 20,
    "PRECEDED_FAILURE": 20,
    "CAUSED": 15,
    "FAILED_ON": 15,
    "LED_TO": 15,
    "PREVENTED": 15,
    "AFFECTS": 15,
    "BLOCKS": 15,
    "GENERATED_FROM": 10,
    "DELAYED_BY": 15,
    "REPAIRED_BY": 10,
    "RESOLVED_BY": 10,
    "TARGETS": 8,
    "DETECTED": 8,
    "MEASURES": 5,
    "HAS_COMPONENT": 2,
    "LOCATED_IN": 2,
    "RELATED_TO": 1,
}


class GraphRetriever:
    def __init__(
        self,
        embedding_engine: LocalSentenceTransformerEmbeddings,
        max_seed_entities: int = 3,
        max_paths: int = 15,
        max_supporting_chunks: int = 12,
    ):
        load_dotenv()
        self.uri = os.getenv("NEO4J_URI")
        self.username = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")

        if not self.uri or not self.username or not self.password:
            raise RuntimeError("Missing Neo4j configuration.")

        self.max_seed_entities = max_seed_entities
        self.max_paths = max_paths
        self.max_supporting_chunks = max_supporting_chunks
        self.driver = GraphDatabase.driver(
            self.uri, auth=(self.username, self.password)
        )

        logger.info("Utilizing shared BGE Embedding engine for Semantic Search...")

        self.embedding_engine = embedding_engine
        self.entity_vector_cache = []

        try:
            self.driver.verify_connectivity()
            self.refresh_cache()
        except Exception as exc:
            self.driver.close()
            raise RuntimeError(f"Could not connect to Neo4j: {exc}") from exc

    def refresh_cache(self):
        self.entity_vector_cache = []
        logger.info("Refreshing Rich Semantic Entity Cache from Neo4j...")
        query = "MATCH (e:Entity) RETURN e.entity_key AS key, e.name AS name, e.base_type AS btype, e.specific_type AS stype"
        with self.driver.session(database=self.database) as session:
            records = session.run(query).data()
            if not records:
                return
            rich_texts = []
            for r in records:
                btype = r.get("btype") or "OTHER"
                stype = r.get("stype") or "OTHER"
                final_type = stype if stype != "OTHER" else btype
                rich_texts.append(
                    f"Name: {r['name']} | Type: {final_type} | Category: {btype}"
                )

            raw_embeddings = self.embedding_engine.embed_documents(rich_texts)
            embeddings = [np.array(vec) for vec in raw_embeddings]

            for idx, r in enumerate(records):
                self.entity_vector_cache.append(
                    {
                        "key": r["key"],
                        "name": r["name"],
                        "search_string": re.sub(r"[^a-z0-9]", "", r["name"].lower()),
                        "type": r.get("btype") or "OTHER",
                        "embedding": embeddings[idx],
                    }
                )

    def retrieve(
        self, question: str, query_analysis: dict = None, vector_sources: list = None
    ) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            return self._empty_result()
        if vector_sources is None:
            vector_sources = []

        intent = (
            query_analysis.get("intent", "General") if query_analysis else "General"
        )
        raw_entities = query_analysis.get("entities", []) if query_analysis else []

        if not raw_entities:
            raw_entities = self._make_search_terms(question)

        seed_entities = self._robust_seed_search(raw_entities)
        if not seed_entities:
            return self._empty_result()

        seed_keys = [e["entity_key"] for e in seed_entities]
        allowed_relations = INTENT_ROUTING_MAP.get(intent, [])
        paths = self._traverse_directional_paths(seed_keys, allowed_relations, intent)
        supporting_chunks = self._find_supporting_chunks(
            seed_keys, paths, vector_sources
        )

        return {
            "seed_entities": seed_entities,
            "paths": paths,
            "supporting_chunks": supporting_chunks,
        }

    def _robust_seed_search(self, raw_entities: List[str]) -> List[Dict[str, str]]:
        if not self.entity_vector_cache or not raw_entities:
            return []
        matched_seeds = []
        seen_keys = set()

        for raw_ent in raw_entities:
            normalized_query = re.sub(r"[^a-z0-9]", "", raw_ent.lower())
            matched_via_text = False

            # 1. Exact & Syntactic Search (Safe for Numbers)
            for ent in self.entity_vector_cache:
                if (
                    normalized_query == ent["search_string"]
                    or raw_ent.upper() == ent["key"]
                ):
                    if ent["key"] not in seen_keys:
                        matched_seeds.append(
                            {
                                "entity_key": ent["key"],
                                "name": ent["name"],
                                "type": ent["type"],
                            }
                        )
                        seen_keys.add(ent["key"])
                        matched_via_text = True
                        break

            # 2. Semantic Fallback
            if not matched_via_text:

                # --- CRITICAL FIX: THE NUMBER BLEED GUARDRAIL ---
                contains_digit = any(char.isdigit() for char in raw_ent)
                if contains_digit:
                    logger.warning(
                        f"Blocked semantic fallback for '{raw_ent}' to prevent hallucination (Number Bleed check)."
                    )
                    continue
                # ------------------------------------------------

                q_vec = np.array(self.embedding_engine.embed_query(raw_ent))

                best_score, best_entity = 0.0, None
                for ent in self.entity_vector_cache:
                    sim = np.dot(q_vec, ent["embedding"]) / (
                        np.linalg.norm(q_vec) * np.linalg.norm(ent["embedding"])
                    )
                    if sim > best_score:
                        best_score, best_entity = sim, ent
                if (
                    best_entity is not None
                    and best_score > 0.88  # Boosted slightly for extra safety
                    and best_entity["key"] not in seen_keys
                ):
                    matched_seeds.append(
                        {
                            "entity_key": best_entity["key"],
                            "name": best_entity["name"],
                            "type": best_entity["type"],
                        }
                    )
                    seen_keys.add(best_entity["key"])

            if len(matched_seeds) >= self.max_seed_entities:
                break

        return matched_seeds

    def _traverse_directional_paths(
        self, seed_keys: List[str], allowed_relations: List[str], intent: str
    ) -> List[Dict[str, Any]]:
        rel_filter = ""
        if allowed_relations:
            rels_str = ", ".join([f"'{r}'" for r in allowed_relations])
            rel_filter = f"AND ALL(r IN rels WHERE type(r) IN [{rels_str}])"
        else:
            rel_filter = "AND ALL(r IN rels WHERE type(r) <> 'MENTIONED_IN' AND type(r) <> 'HAS_CHUNK')"

        if intent == "SupplyChain":
            direction_match = "MATCH path = (seed)<-[rels*1..4]-(target:Entity)"
        elif intent in ["RootCause", "Maintenance"]:
            direction_match = "MATCH path = (seed)-[rels*1..4]->(target:Entity)"
        else:
            direction_match = "MATCH path = (seed)-[rels*1..3]-(target:Entity)"

        query = f"""
        MATCH (seed:Entity)
        WHERE seed.entity_key IN $seed_keys

        {direction_match}
        WHERE length(path) > 0 {rel_filter}

        WITH path, nodes(path) AS ns, relationships(path) AS rs
        WITH path, ns, rs,
             reduce(inf = 0.0, r IN rs | inf + CASE WHEN coalesce(r.inferred, false) = true THEN 15.0 ELSE 0.0 END) AS inference_boost,
             reduce(w = 0.0, r IN rs | w + toFloat(coalesce($rel_weights[type(r)], 5.0))) AS semantic_weight
             
        WITH path, ns, rs, inference_boost, semantic_weight,
             toFloat(length(path) * 2.0) + inference_boost + semantic_weight AS path_score
        
        ORDER BY path_score DESC
        LIMIT $limit

        RETURN 
            [n IN ns | coalesce(n.name, n.id)] AS node_names,
            [n IN ns | coalesce(n.specific_type, n.base_type, 'OTHER')] AS node_types,
            [r IN rs | type(r)] AS rel_types,
            [r IN rs | coalesce(r.inferred, false)] AS inferred_flags,
            [r IN rs | coalesce(r.rule, '')] AS rules,
            [r IN rs | coalesce(r.exact_sentence, '')] AS sentences,
            [r IN rs | coalesce(r.chunk_ids, [])] AS chunks_lists,
            path_score
        """

        with self.driver.session(database=self.database) as session:
            records = session.run(
                query,
                seed_keys=seed_keys,
                rel_weights=RELATION_WEIGHTS,
                limit=self.max_paths,
            )
            unique_paths, seen_signatures = [], set()
            for r in records:
                signature = (tuple(r["node_names"]), tuple(r["rel_types"]))
                if signature not in seen_signatures:
                    seen_signatures.add(signature)
                    flat_chunks = list(
                        {chunk for sublist in r["chunks_lists"] for chunk in sublist}
                    )
                    unique_paths.append(
                        {
                            "node_names": r["node_names"],
                            "node_types": r["node_types"],
                            "rel_types": r["rel_types"],
                            "inferred_flags": r["inferred_flags"],
                            "rules": r["rules"],
                            "sentences": r["sentences"],
                            "path_chunk_ids": flat_chunks,
                            "score": r["path_score"],
                        }
                    )
            return unique_paths

    def _find_supporting_chunks(
        self, seed_keys: List[str], paths: List[Dict[str, Any]], vector_sources: list
    ) -> List[Dict[str, Any]]:
        path_chunk_ids = list(
            {chunk for path in paths for chunk in path["path_chunk_ids"]}
        )

        path_scores_map = {}
        for p in paths:
            for cid in p["path_chunk_ids"]:
                path_scores_map[cid] = max(
                    path_scores_map.get(cid, 0), p.get("score", 0)
                )

        query = """
        MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk)
        WHERE e.entity_key IN $seed_keys OR c.chunk_id IN $path_chunk_ids
        WITH c, count(DISTINCT e) AS entity_overlap
        
        WITH c, entity_overlap, 
             size([x IN $vector_sources WHERE x = c.source]) AS times_found_by_vector
             
        WITH c, entity_overlap,
             CASE 
                WHEN times_found_by_vector = 0 THEN 20
                WHEN times_found_by_vector = 1 THEN 10
                WHEN times_found_by_vector = 2 THEN 5
                ELSE 0 
             END AS diversity_boost
             
        RETURN DISTINCT c.chunk_id AS chunk_id, c.text AS text, c.source AS source, 
               c.section_path AS section_path, c.page_number AS page_number,
               entity_overlap, diversity_boost
        """
        with self.driver.session(database=self.database) as session:
            records = session.run(
                query,
                seed_keys=seed_keys,
                path_chunk_ids=path_chunk_ids,
                vector_sources=vector_sources,
            )

            scored_chunks = []
            for r in records:
                cid = r["chunk_id"]
                path_weight = path_scores_map.get(cid, 0)
                final_score = (
                    (r["entity_overlap"] * 10) + path_weight + r["diversity_boost"]
                )

                scored_chunks.append(
                    {
                        "chunk_id": cid,
                        "text": r["text"],
                        "source": r["source"],
                        "section_path": r["section_path"],
                        "page_number": r["page_number"],
                        "score": final_score,
                    }
                )

            return sorted(scored_chunks, key=lambda x: x["score"], reverse=True)[
                : self.max_supporting_chunks
            ]

    @staticmethod
    def _make_search_terms(question: str) -> list[str]:
        normalized = re.sub(r"[^a-z0-9\s-]", " ", question.lower())
        tokens = [
            t for t in re.sub(r"\s+", " ", normalized).strip().split() if len(t) > 1
        ]
        return [
            " ".join(tokens[start : start + w])
            for w in (4, 3, 2)
            for start in range(len(tokens) - w + 1)
        ] + tokens[:20]

    @staticmethod
    def _empty_result() -> dict[str, Any]:
        return {"seed_entities": [], "paths": [], "supporting_chunks": []}

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
