import logging
import json
import re
from typing import List, Dict, Any
from typing_extensions import TypedDict
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from langchain_core.messages import SystemMessage, HumanMessage
from telemetry import log_latency
import graph_retriever
import warnings

warnings.filterwarnings("ignore", module="transformers")
logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    question: str
    generation: str
    query_analysis: dict
    documents: List[Document]
    vector_docs: List[Document]
    graph_docs: List[Document]
    vector_findings: List[Dict[str, Any]]
    graph_findings: List[Dict[str, Any]]
    count: int
    retries: int
    system_confidence: str
    context_precision_score: float
    faithfulness_score: float
    faithfulness_reasoning: str
    answer_relevance_score: float
    answer_relevance_reasoning: str


class WorkflowManager:
    # FIX: ADDED embedding_engine injection parameter
    def __init__(
        self,
        retriever,
        agents: Dict[str, Any],
        max_retries: int = 2,
        embedding_engine=None,
    ):
        self.retriever = retriever
        self.rag_chain = agents.get("rag_chain")
        self.llm = agents.get("llm")
        self.max_retries = max_retries

        try:
            # FIX: Injected the engine into the graph retriever
            self.graph_retriever = graph_retriever.GraphRetriever(
                embedding_engine=embedding_engine
            )
        except Exception as e:
            logger.error(f"Neo4j is offline. Graph disabled. Reason: {e}")
            self.graph_retriever = None

        try:
            import ragas_evaluator

            self.ragas_evaluator = ragas_evaluator.RagasEvaluator()
        except Exception as e:
            logger.warning(f"Ragas Evaluator offline: {e}")
            self.ragas_evaluator = None

    def init_rag(self, state: GraphState) -> Dict[str, Any]:
        logger.info("--- NODE: INITIALIZING DECOMPOSED MULTI-AGENT STATE ---")
        return {
            "question": state["question"],
            "retries": state.get("retries", self.max_retries),
            "count": state.get("count", 0),
            "generation": "",
            "documents": [],
            "vector_docs": [],
            "graph_docs": [],
            "vector_findings": [],
            "graph_findings": [],
            "system_confidence": "Unknown",
            "context_precision_score": 0.0,
            "faithfulness_score": 0.0,
            "faithfulness_reasoning": "Verification pending...",
            "answer_relevance_score": 0.0,
            "answer_relevance_reasoning": "Validation pending...",
        }

    @log_latency
    def analyze_query(self, state: GraphState) -> Dict[str, Any]:
        logger.info("--- NODE: SEMANTIC QUERY DECOMPOSITION ---")
        question = state["question"]

        # 1. Resolve Entities ONCE
        industrial_pattern = (
            r"\b([A-Za-z]{1,4}-\d{3,6}|ISO\s?\d{4,5}|Clause\s\d(?:\.\d)?|SAP-\d{4,6})\b"
        )
        found_entities = list(
            set(re.findall(industrial_pattern, question, re.IGNORECASE))
        )
        found_entities = [e.upper() for e in found_entities]

        # 2. Semantic Intent Mining
        q_lower = question.lower()
        intents_found = set()

        if any(
            w in q_lower
            for w in [
                "delay",
                "vendor",
                "po",
                "purchase",
                "supply",
                "procurement",
                "supplier",
            ]
        ):
            intents_found.add("SupplyChain")
        if any(
            w in q_lower
            for w in [
                "failure",
                "cause",
                "incident",
                "why",
                "abnormal",
                "root",
                "break",
            ]
        ):
            intents_found.add("RootCause")
        if any(
            w in q_lower
            for w in [
                "maintenance",
                "work order",
                "wo",
                "inspection",
                "recommendation",
                "fix",
                "repair",
                "calibration",
            ]
        ):
            intents_found.add("Maintenance")

        if not intents_found:
            intents_found.add("Operations")

        # 3. Build Semantic Retrieval Plans
        decomposition = []
        entity_str = " ".join(found_entities) if found_entities else "plant operations"

        for intent in intents_found:
            target_query = f"{entity_str} {intent.lower()} information"
            decomposition.append(
                {
                    "sub_query": target_query,
                    "intent": intent,
                    "entities": found_entities,
                }
            )

        logger.info(f"Generated Semantic Retrieval Plans: {decomposition}")
        return {"query_analysis": {"decomposition": decomposition}}

    @log_latency
    def vector_expert(self, state: GraphState) -> Dict[str, Any]:
        logger.info("--- NODE: VECTOR EXPERT (FOCUSED RETRIEVAL) ---")
        query_analysis = state.get("query_analysis", {})
        decomposition = query_analysis.get(
            "decomposition",
            [{"sub_query": state["question"], "intent": "General", "entities": []}],
        )

        all_docs = []
        evidence_json = []
        seen_chunks = set()

        try:
            if self.retriever is None:
                return {"vector_findings": [], "vector_docs": []}

            for plan in decomposition:
                docs = self.retriever.invoke(plan["sub_query"], plan)
                for doc in docs:
                    chunk_id = doc.metadata.get("chunk_id", doc.page_content[:50])
                    if chunk_id not in seen_chunks:
                        seen_chunks.add(chunk_id)
                        all_docs.append(doc)
                        evidence_json.append(
                            {
                                "source": doc.metadata.get("source", "Unknown"),
                                "method": "Vector/BM25 True RRF",
                                "score": doc.metadata.get("rerank_score", 0.0),
                                "content": doc.page_content[:800],
                                "target_plan": plan["intent"],
                            }
                        )

        except Exception as e:
            logger.error(f"Vector Agent Failed: {e}")

        evidence_json = sorted(evidence_json, key=lambda x: x["score"], reverse=True)[
            :10
        ]
        return {"vector_findings": evidence_json, "vector_docs": all_docs}

    @log_latency
    def graph_expert(self, state: GraphState) -> Dict[str, Any]:
        logger.info("--- NODE: GRAPH EXPERT (CROSS-COORDINATING) ---")
        query_analysis = state.get("query_analysis", {})
        decomposition = query_analysis.get(
            "decomposition",
            [{"sub_query": state["question"], "intent": "General", "entities": []}],
        )
        vector_docs = state.get("vector_docs", [])
        found_sources = [doc.metadata.get("source", "Unknown") for doc in vector_docs]

        all_docs = []
        evidence_json = []

        try:
            if not self.graph_retriever:
                return {"graph_findings": [], "graph_docs": []}

            retrieve_func = getattr(self.graph_retriever, "retrieve", None)
            if retrieve_func:
                for plan in decomposition:
                    graph_data = retrieve_func(plan["sub_query"], plan, found_sources)

                    if graph_data.get("paths"):
                        for idx, p in enumerate(graph_data["paths"][:3]):
                            path_str = " -> ".join(
                                [
                                    f"{n} [{t}]"
                                    for n, t in zip(p["node_names"], p["node_types"])
                                ]
                            )
                            evidence_json.append(
                                {
                                    "source": "Neo4j Topology",
                                    "method": f"Directional {plan['intent']} Traversal",
                                    "score": p.get("score", 1),
                                    "content": path_str,
                                    "target_plan": plan["intent"],
                                }
                            )

                    for chunk in graph_data.get("supporting_chunks", [])[:5]:
                        doc = Document(
                            page_content=chunk.get("text", ""),
                            metadata={"source": chunk.get("source", "Neo4j")},
                        )
                        all_docs.append(doc)
                        evidence_json.append(
                            {
                                "source": chunk.get("source", "Unknown"),
                                "method": "Graph Context Feedback",
                                "score": chunk.get("score", 1),
                                "content": chunk.get("text", "")[:800],
                                "target_plan": plan["intent"],
                            }
                        )

        except Exception as e:
            logger.error(f"Graph search error: {e}")

        evidence_json = sorted(evidence_json, key=lambda x: x["score"], reverse=True)[
            :10
        ]
        return {"graph_findings": evidence_json, "graph_docs": all_docs}

    @log_latency
    def supervisor(self, state: GraphState) -> Dict[str, Any]:
        logger.info("--- NODE: SUPERVISOR SYNTHESIS (STRICT LOGIC) ---")
        question = state["question"]
        current_count = state.get("count", 0) + 1

        v_find = state.get("vector_findings", [])
        g_find = state.get("graph_findings", [])
        merged_docs = state.get("vector_docs", []) + state.get("graph_docs", [])

        v_scores = [v["score"] for v in v_find if isinstance(v["score"], float)]
        top_v = v_scores[0] if v_scores else 0.0

        v_sources = {v["source"] for v in v_find}
        g_sources = {g["source"] for g in g_find if g["source"] != "Neo4j Topology"}
        agreement = len(v_sources.intersection(g_sources)) > 0

        if top_v > 0.85 and agreement:
            system_confidence = "High (Cross-Engine Agreement)"
        elif top_v > 0.70 or len(g_find) > 0:
            system_confidence = "Medium (Partial Evidence)"
        else:
            system_confidence = "Low (Weak Evidence Margin)"

        try:
            supervisor_prompt = f"""
            You are an elite, precise industrial reasoning engine. Your ONLY goal is absolute factual accuracy based exclusively on the provided JSON evidence arrays.

            CRITICAL RULES:
            1. NO GUESSING OR INFERRING: If a specific entity is not explicitly named, you MUST state "Unknown".
            2. STRICT MATH LOGIC: When comparing numbers, evaluate decimals strictly mathematically.
            3. NO CONTEXT BLEED: Answer ONLY what was asked. 
            4. CONCISENESS: Output direct, bulleted answers.

            [VECTOR EVIDENCE]
            {json.dumps(v_find, indent=2)}

            [GRAPH EVIDENCE]
            {json.dumps(g_find, indent=2)}

            COMPOUND QUESTION: {question}
            """

            response = self.llm.invoke(
                [
                    SystemMessage(
                        content="You are a precise industrial reasoning engine bound by strict factual rules."
                    ),
                    HumanMessage(content=supervisor_prompt),
                ]
            )
            generation = response.content

            if self.ragas_evaluator:
                logger.info("Triggering RagasEvaluator for Hallucination Check...")
                scores = self.ragas_evaluator.evaluate(
                    question=question, answer=generation, documents=merged_docs
                )

                cp_score = float(scores.get("context_precision", 0.0) or 0.0)
                f_score = float(scores.get("faithfulness", 0.0) or 0.0)
                ar_score = float(scores.get("answer_relevancy", 0.0) or 0.0)

                f_reasoning = (
                    "RAGAS successfully verified generation against retrieved chunks."
                )
                ar_reasoning = "RAGAS evaluated alignment with user query."
            else:
                logger.warning(
                    "RAGAS Evaluator is offline. Scores setting to 0.0 for safety."
                )
                cp_score, f_score, ar_score = 0.0, 0.0, 0.0
                f_reasoning = "RAGAS offline. Unable to verify faithfulness."
                ar_reasoning = "RAGAS offline. Unable to verify relevancy."

        except Exception as e:
            logger.exception("Supervisor generation failed")
            generation = "Error synthesizing final answer. Please check system engine execution logs."
            cp_score, f_score, ar_score = 0.0, 0.0, 0.0
            system_confidence = "Failed"
            f_reasoning, ar_reasoning = "Pipeline crash.", "Pipeline crash."

        return {
            "generation": generation,
            "count": current_count,
            "documents": merged_docs,
            "question": question,
            "system_confidence": system_confidence,
            "context_precision_score": cp_score,
            "faithfulness_score": f_score,
            "faithfulness_reasoning": f_reasoning,
            "answer_relevance_score": ar_score,
            "answer_relevance_reasoning": ar_reasoning,
        }

    def route_evaluation(self, state: GraphState) -> str:
        """
        Grades the Supervisor's homework. If Faithfulness is < 75%, it forces
        the system to loop back and try again until it hits the retry limit.
        """
        count = state.get("count", 0)
        retries = state.get("retries", self.max_retries)
        f_score = state.get("faithfulness_score", 0.0)

        if state.get("system_confidence") == "Failed":
            return END

        if f_score < 75.0:
            if count > retries:
                logger.warning(
                    f"--- DECISION: HALLUCINATION ({f_score}%) BUT RETRY LIMIT REACHED. ENDING. ---"
                )
                return END
            else:
                logger.info(
                    f"--- DECISION: HALLUCINATION DETECTED ({f_score}%). TRIGGERING RETRY LOOP {count}/{retries} ---"
                )
                return "analyze_query"
        else:
            logger.info(
                f"--- DECISION: FAITHFUL GENERATION ({f_score}%). ENDING WORKFLOW ---"
            )
            return END

    def build_workflow(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("init_rag", self.init_rag)
        workflow.add_node("analyze_query", self.analyze_query)
        workflow.add_node("vector_expert", self.vector_expert)
        workflow.add_node("graph_expert", self.graph_expert)
        workflow.add_node("supervisor", self.supervisor)

        workflow.set_entry_point("init_rag")

        workflow.add_edge("init_rag", "analyze_query")
        workflow.add_edge("analyze_query", "vector_expert")
        workflow.add_edge("vector_expert", "graph_expert")
        workflow.add_edge("graph_expert", "supervisor")

        # FIXED: Replaced direct-to-END edge with Conditional AgentTrust Routing
        workflow.add_conditional_edges(
            "supervisor",
            self.route_evaluation,
            {"analyze_query": "analyze_query", END: END},
        )

        return workflow.compile()
