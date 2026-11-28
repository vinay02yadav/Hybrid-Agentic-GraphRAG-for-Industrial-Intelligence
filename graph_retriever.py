"""Intent-aware, provenance-filtered graph and vector retrieval."""
from __future__ import annotations

import logging
import os
import re
from typing import Any
from telemetry import log_latency

try:
    from graph_schema import ALL_RELATION_TYPES, INTENT_ROUTING_MAP, RELATION_WEIGHTS
except ImportError:
    from .graph_schema import ALL_RELATION_TYPES, INTENT_ROUTING_MAP, RELATION_WEIGHTS

logger = logging.getLogger(__name__)


class GraphRetriever:
    def __init__(self, embedding_engine=None, max_seed_entities: int = 2,
                 max_paths: int = 5, max_supporting_chunks: int = 3,
                 driver=None, database: str | None = None, vector_adapter=None,
                 max_hops: int = 2, path_fetch_multiplier: int = 2,
                 supporting_chunk_fetch_multiplier: int = 2,
                 max_seed_terms: int = 10,
                 max_semantic_seed_attempts: int = 2):
        self.embedding_engine = embedding_engine
        self.max_seed_entities = max(1, min(int(max_seed_entities), 10))
        self.max_paths = max(1, min(int(max_paths), 50))
        self.max_supporting_chunks = max(1, min(int(max_supporting_chunks), 50))
        self.max_hops = max(1, min(int(max_hops), 5))
        # A small over-fetch compensates for duplicate/cyclic paths filtered in
        # Python. The previous hard-coded x4 pool was unnecessarily expensive.
        self.path_fetch_multiplier = max(1, min(int(path_fetch_multiplier), 4))
        # The Cypher query already uses DISTINCT; x2 is a modest safety buffer.
        self.supporting_chunk_fetch_multiplier = max(
            1, min(int(supporting_chunk_fetch_multiplier), 4)
        )
        # Prevent a long question from creating dozens of sequential Neo4j
        # seed lookups and repeated BGE entity-vector queries.
        self.max_seed_terms = max(1, min(int(max_seed_terms), 30))
        self.max_semantic_seed_attempts = max(
            0, min(int(max_semantic_seed_attempts), self.max_seed_terms)
        )
        self.vector_adapter = vector_adapter
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver = driver
        owns_driver = False
        if self.driver is None:
            from dotenv import load_dotenv
            from neo4j import GraphDatabase
            load_dotenv()
            uri = os.getenv("NEO4J_URI")
            username = os.getenv("NEO4J_USERNAME")
            password = os.getenv("NEO4J_PASSWORD")
            if not all((uri, username, password)):
                raise RuntimeError(
                    "Missing Neo4j configuration (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)."
                )
            self.driver = GraphDatabase.driver(uri.strip(), auth=(username, password))
            owns_driver = True
        try:
            self.driver.verify_connectivity()
            self.vector_index_status = self._check_entity_vector_index()
        except Exception:
            # A failed connectivity check happens before this object is fully
            # constructed, so WorkflowManager cannot call close() on it.
            if owns_driver and self.driver is not None:
                self.driver.close()
                self.driver = None
            raise

    def _check_entity_vector_index(self) -> str:
        """Report the actual Neo4j ANN vector-index state; relationship walks are separate."""
        try:
            with self.driver.session(database=self.database) as session:
                rows = session.run(
                    "SHOW VECTOR INDEXES YIELD name, state "
                    "WHERE name = 'entity_embedding_m3_idx' RETURN name, state"
                ).data()
            if not rows:
                return "missing: entity_embedding_m3_idx"
            state = str(rows[0].get("state", "unknown")).upper()
            return f"{state}: Neo4j vector ANN/HNSW entity index"
        except Exception as exc:
            logger.warning("Could not inspect Neo4j vector index state: %s", exc)
            return f"unknown: {type(exc).__name__}"

    @log_latency
    def retrieve(
        self,
        question: str,
        query_analysis: dict | None = None,
        supporting_chunk_limit: int | None = None,
    ) -> dict[str, Any]:
        question = (question or "").strip()
        chunk_limit = max(
            self.max_supporting_chunks,
            int(supporting_chunk_limit or self.max_supporting_chunks),
        )
        if not question:
            return self._empty_result()
        analysis = self._validate_analysis(query_analysis or {})
        intent = analysis["intent"]
        raw_entities = (analysis["entities"] or self._make_search_terms(question))[:self.max_seed_terms]
        seeds = self._robust_seed_search(raw_entities, analysis.get("entity_types"))
        if not seeds:
            return {
                "seed_entities": [],
                "paths": [],
                "supporting_chunks": [],
                "diagnostics": {
                    "seed_status": "not_found",
                    "seed_terms": raw_entities,
                    "vector_index_status": self.vector_index_status,
                    "message": "No matching Neo4j entity was found for the query's exact identifiers or permitted semantic terms.",
                },
            }
        rels = sorted(INTENT_ROUTING_MAP[intent])
        paths = self._traverse_directional_paths([e["entity_key"] for e in seeds], rels, intent, analysis)
        graph_chunks = self._find_supporting_chunks(
            [e["entity_key"] for e in seeds], paths, analysis, limit=chunk_limit
        )
        if not paths:
            outcome = "no_qualifying_active_paths"
            message = "Seed entities matched, but no active path matched the intent, relationship, and date filters."
        elif not graph_chunks:
            outcome = "paths_without_supporting_chunks"
            message = "Active paths matched, but no active source chunks were linked as supporting evidence."
        else:
            outcome = "evidence_found"
            message = "Active graph paths and supporting source chunks were found."
        return {
            "seed_entities": seeds,
            "paths": paths,
            "supporting_chunks": graph_chunks[:chunk_limit],
            "diagnostics": {
                "seed_status": "matched",
                "outcome": outcome,
                "intent": intent,
                "allowed_relationships": rels,
                "vector_index_status": self.vector_index_status,
                "message": message,
            },
        }

    @staticmethod
    def _validate_analysis(value: dict) -> dict:
        known_intents = set(INTENT_ROUTING_MAP)
        intent = value.get("intent", "General")
        if isinstance(intent, list):
            intent = intent[0] if intent else "General"
        if intent not in known_intents:
            intent = "General"
        entities = value.get("entities", [])
        if isinstance(entities, str):
            entities = [entities]
        entities = [str(e).strip() for e in entities if str(e).strip()][:20]
        filters = value.get("filters", {})
        if not isinstance(filters, dict):
            filters = {}
        types = value.get("entity_types", [])
        if isinstance(types, str):
            types = [types]
        required = value.get("required_relationships", [])
        if isinstance(required, str):
            required = [required]
        time_constraints=value.get("time_constraints", {})
        if not isinstance(time_constraints,dict): time_constraints={}
        return {"intent": intent, "entities": entities, "filters": filters,
                "time_constraints": time_constraints,
                "entity_types": [str(x).upper() for x in types],
                "required_relationships": [str(x).upper() for x in required if str(x).upper() in ALL_RELATION_TYPES]}

    def _robust_seed_search(self, raw_entities: list[str], entity_types: list[str] | None = None) -> list[dict]:
        result, seen = [], set()
        semantic_attempts = 0
        with self.driver.session(database=self.database) as session:
            for raw in raw_entities:
                norm = self._normalize(raw)
                row = session.run("""MATCH (e:Entity) WHERE e.normalized_name=$norm OR $norm IN coalesce(e.aliases,[])
                    RETURN e.entity_key AS key,e.name AS name,e.base_type AS type,e.specific_type AS specific LIMIT 10""", norm=norm).data()
                # Canonical industrial identifiers are exact only; avoid semantic digit bleed.
                if not row and re.search(r"\d", raw):
                    row = session.run("MATCH (e:Entity) WHERE toUpper(e.name)=$raw RETURN e.entity_key AS key,e.name AS name,e.base_type AS type,e.specific_type AS specific LIMIT 10", raw=raw.upper()).data()
                if (
                    not row
                    and not re.search(r"\d", raw)
                    and self.embedding_engine
                    and semantic_attempts < self.max_semantic_seed_attempts
                ):
                    semantic_attempts += 1
                    query = self.embedding_engine.embed_query(raw)
                    try:
                        row = session.run("""CALL db.index.vector.queryNodes('entity_embedding_m3_idx',20,$embedding)
                            YIELD node,score
                            WHERE ($types IS NULL OR node.base_type IN $types)
                            RETURN node.entity_key AS key,node.name AS name,node.base_type AS type,
                                node.specific_type AS specific,score ORDER BY score DESC LIMIT 1""",
                            embedding=query, types=entity_types or None).data()
                        row = [item for item in row if float(item.get("score", 0.0)) >= .97]
                    except Exception as exc:
                        logger.debug("Indexed BGE-M3 entity lookup unavailable: %s", exc)
                        row = []
                for item in row:
                    if item["key"] not in seen and (not entity_types or item.get("type") in entity_types):
                        result.append({"entity_key":item["key"],"name":item["name"],"type":item.get("specific") or item.get("type")})
                        seen.add(item["key"])
                if len(result)>=self.max_seed_entities:
                    break
        return result[:self.max_seed_entities]

    def _traverse_directional_paths(self, seed_keys: list[str], allowed_relations: list[str], intent: str, analysis: dict | None = None) -> list[dict]:
        rels=sorted(set(allowed_relations).intersection(ALL_RELATION_TYPES))
        if not rels:
            return []
        # Compile the intent whitelist into the variable-length pattern so disallowed
        # relationship types are never expanded as candidate paths.
        rel_pattern="|".join(re.escape(x) for x in rels)
        depth=self.max_hops
        analysis=analysis or {}
        required=analysis.get("required_relationships",[])
        time_constraints=analysis.get("time_constraints",{})
        since=time_constraints.get("since") or time_constraints.get("start")
        until=time_constraints.get("until") or time_constraints.get("end")
        if intent == "SupplyChain":
            pattern=f"(seed)<-[rels:{rel_pattern}*1..{depth}]-(target:Entity)"
        elif intent == "Maintenance":
            pattern=f"(seed)<-[rels:{rel_pattern}*1..{depth}]-(target:Entity)"
        elif intent == "RootCause":
            pattern=f"(seed)<-[rels:{rel_pattern}*1..{depth}]-(target:Entity)"
        else:
            pattern=f"(seed)-[rels:{rel_pattern}*1..{depth}]-(target:Entity)"
        query=f"""
        MATCH (seed:Entity) WHERE seed.entity_key IN $seed_keys
        MATCH path={pattern}
        WHERE all(r IN rels WHERE coalesce(r.is_active,false)=true)
          AND all(r IN rels WHERE EXISTS {{ MATCH (cl:Claim {{status:'active'}}) WHERE cl.claim_id=r.claim_id }})
          AND all(req IN $required WHERE req IN [r IN rels | type(r)])
          AND all(r IN rels WHERE EXISTS {{ MATCH (cl:Claim {{status:'active'}}) WHERE cl.claim_id=r.claim_id
              AND ($since IS NULL OR coalesce(toString(cl.event_time),toString(cl.occurred_at),'') >= $since)
                AND ($until IS NULL OR coalesce(toString(cl.event_time),toString(cl.occurred_at),'') <= $until) }})
          AND size(nodes(path))=size(apoc.coll.toSet([n IN nodes(path) | n.entity_key]))
        WITH path,nodes(path) AS ns,relationships(path) AS rs,
             reduce(score=0.0,r IN rels | score + coalesce($weights[type(r)],0.5) + coalesce(r.confidence,0.5)) AS edge_score
        WITH ns,rs,edge_score - 1.25*size(rs) AS score
        ORDER BY score DESC LIMIT $limit
        RETURN [n IN ns | coalesce(n.name,n.entity_key)] AS node_names,
               [n IN ns | coalesce(n.specific_type,n.base_type,'OTHER')] AS node_types,
               [r IN rs | type(r)] AS rel_types,
               [r IN rs | coalesce(r.inferred,false)] AS inferred_flags,
               [r IN rs | coalesce(r.claim_id,'')] AS claim_ids,
               [r IN rs | coalesce(r.confidence,0.0)] AS confidences, score
        """
        # apoc is not guaranteed. Remove cycle expression and enforce unique nodes in Python.
        query=query.replace("AND size(nodes(path))=size(apoc.coll.toSet([n IN nodes(path) | n.entity_key]))", "")
        with self.driver.session(database=self.database) as session:
            path_fetch_limit = self.max_paths * self.path_fetch_multiplier
            rows=session.run(query,seed_keys=seed_keys,weights=RELATION_WEIGHTS,limit=path_fetch_limit,
                required=required,since=str(since) if since else None,until=str(until) if until else None).data()
        out=[]; seen=set()
        for r in rows:
            signature=(tuple(r["node_names"]),tuple(r["rel_types"]))
            if signature in seen or len(set(r["node_names"])) != len(r["node_names"]):
                continue
            seen.add(signature)
            out.append({"node_names":r["node_names"],"node_types":r["node_types"],"rel_types":r["rel_types"],
                "inferred_flags":r["inferred_flags"],"claim_ids":r["claim_ids"],"confidence":r["confidences"],"score":float(r["score"])})
            if len(out)>=self.max_paths: break
        return out

    def _find_supporting_chunks(
        self,
        seed_keys: list[str],
        paths: list[dict],
        analysis: dict,
        limit: int | None = None,
    ) -> list[dict]:
        limit = max(self.max_supporting_chunks, int(limit or self.max_supporting_chunks))
        claim_ids=list({cid for p in paths for cid in p.get("claim_ids",[]) if cid})
        with self.driver.session(database=self.database) as session:
            rows=session.run("""MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk {is_active:true})
                OPTIONAL MATCH (e:Entity)-[:MENTIONED_IN]->(c) WHERE e.entity_key IN $seeds
                OPTIONAL MATCH (c)-[:HAS_EVIDENCE]->(ev:Evidence {is_active:true})-[:SUPPORTS_CLAIM]->(cl:Claim {status:'active'})
                WHERE cl.claim_id IN $claim_ids OR EXISTS { MATCH (cl)-[:DERIVED_FROM]->(derived:Claim) WHERE derived.claim_id IN $claim_ids AND derived.status='active' }
                WITH d,c,count(DISTINCT e) AS mentions,count(DISTINCT cl) AS claim_matches
                WHERE (mentions>0 OR claim_matches>0)
                  AND ($source IS NULL OR c.source=$source)
                  AND ($document_id IS NULL OR c.document_id=$document_id)
                RETURN DISTINCT c.chunk_id AS chunk_id,c.chunk_version_id AS chunk_version_id,c.document_id AS document_id,
                    c.text AS text,c.source AS source,c.filename AS filename,c.page_number AS page_number,c.section_path AS section_path,
                    d.current_revision AS active_revision,mentions,claim_matches ORDER BY mentions DESC,claim_matches DESC LIMIT $limit""",
                seeds=seed_keys,claim_ids=claim_ids,
                limit=limit * self.supporting_chunk_fetch_multiplier,
                source=analysis.get("filters",{}).get("source"),document_id=analysis.get("filters",{}).get("document_id")).data()
        return [{"chunk_id":r["chunk_id"],"chunk_version_id":r["chunk_version_id"],"document_id":r["document_id"],
                 "source":r["source"],"filename":r["filename"],"page_number":r["page_number"],"section_path":r["section_path"],
                 "text":r["text"],"active_revision":r["active_revision"],"graph_score":float(r["mentions"]+r["claim_matches"]),"retrieval_sources":["graph"]} for r in rows]

    def _vector_search(self, question: str, analysis: dict) -> list[dict]:
        if not self.vector_adapter:
            return []
        where={}
        filters=analysis.get("filters",{})
        for key in ("document_id","source","filename"):
            if key in filters and isinstance(filters[key],str): where[key]=filters[key]
        try:
            rows=[]
            time_constraints=analysis.get("time_constraints",{})
            since=time_constraints.get("since") or time_constraints.get("start")
            until=time_constraints.get("until") or time_constraints.get("end")
            searched=self.vector_adapter.search_chunks(
                question,
                k=self.max_supporting_chunks * self.supporting_chunk_fetch_multiplier,
                where=where or None,
            )
            version_ids=[r["chunk_version_id"] for r in searched]
            with self.driver.session(database=self.database) as session:
                active_rows=session.run("""MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk {is_active:true})
                    WHERE c.chunk_version_id IN $ids RETURN c.chunk_version_id AS id,d.current_revision AS revision""",ids=version_ids).data()
            active={r["id"]:r["revision"] for r in active_rows}
            for r in searched:
                if r["chunk_version_id"] not in active:
                    continue
                metadata=r["metadata"]
                event_time=str(metadata.get("event_time") or metadata.get("occurred_at") or "")
                if (since or until) and (not event_time or (since and event_time<str(since)) or (until and event_time>str(until))):
                    continue
                rows.append({"chunk_id":metadata.get("chunk_id"),"chunk_version_id":r["chunk_version_id"],
                "document_id":metadata.get("document_id"),"source":metadata.get("source"),
                "filename":metadata.get("filename"),"page_number":metadata.get("page_number"),
                "section_path":metadata.get("section_path"),"text":r["text"],
                "active_revision":active[r["chunk_version_id"]],"vector_distance":r.get("distance"),"retrieval_sources":["vector"]})
            return rows
        except Exception:
            logger.exception("Vector retrieval failed")
            return []

    def _fuse_chunks(self, graph_rows: list[dict], vector_rows: list[dict]) -> list[dict]:
        # Reciprocal Rank Fusion on immutable chunk version IDs, k=60.
        fused={}
        for rows, source in ((graph_rows,"graph"),(vector_rows,"vector")):
            for rank,row in enumerate(rows,1):
                key=row.get("chunk_version_id") or row.get("chunk_id")
                if not key: continue
                value=fused.setdefault(key,{**row,"retrieval_sources":[],"rrf_score":0.0})
                value["rrf_score"]+=1/(60+rank)
                if source not in value["retrieval_sources"]: value["retrieval_sources"].append(source)
                for field in ("text","source","filename","page_number","section_path","document_id","active_revision","chunk_id"):
                    if not value.get(field) and row.get(field): value[field]=row[field]
        return sorted(fused.values(),key=lambda x:x["rrf_score"],reverse=True)[:self.max_supporting_chunks]

    @staticmethod
    def _normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+","",value.casefold())

    @staticmethod
    def _make_search_terms(question: str) -> list[str]:
        tokens=re.sub(r"[^a-z0-9\s-]"," ",question.lower()).split()
        terms=[" ".join(tokens[i:i+w]) for w in (4,3,2) for i in range(max(0,len(tokens)-w+1))]
        return list(dict.fromkeys(terms+tokens[:20]))

    @staticmethod
    def _empty_result() -> dict:
        return {"seed_entities":[],"paths":[],"supporting_chunks":[]}

    def close(self):
        if self.driver is not None: self.driver.close()
