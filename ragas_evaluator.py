import logging
import numpy as np
from typing import Any

from embeddings import LocalSentenceTransformerEmbeddings
import yaml_reader

logger = logging.getLogger(__name__)


class RagasEvaluator:
    """
    A blazing fast, deterministic evaluator that completely bypasses LLM-as-a-judge.
    It uses your local BGE embedding engine and pure Cosine Similarity math to calculate
    telemetry scores instantly with zero API calls.
    """

    def __init__(self):
        yaml_config = yaml_reader.YamlConfigReader("application.yaml")
        embed_model = yaml_config.get("embedding_model") or "BAAI/bge-small-en-v1.5"

        # We reuse your local embedding engine - no cloud APIs needed
        self.embeddings = LocalSentenceTransformerEmbeddings(model_name=embed_model)

    def evaluate(self, question: str, answer: str, documents: list[Any]) -> dict:
        if not question or not answer:
            logger.warning("Empty question or answer provided to telemetry.")
            return self._empty_scores()

        if not documents:
            logger.warning("No documents provided to telemetry.")
            return self._empty_scores()

        # 1. Extract contexts and Chunk IDs
        contexts = []
        chunk_ids = []
        for doc in documents:
            text = getattr(doc, "page_content", "")
            if text and text.strip():
                contexts.append(text.strip())

            meta = getattr(doc, "metadata", {})
            chunk_id = (
                meta.get("chunk_id")
                or meta.get("global_chunk_id")
                or meta.get("source")
                or meta.get("document_id")
            )
            if chunk_id and str(chunk_id) not in chunk_ids:
                chunk_ids.append(str(chunk_id))

        if not contexts:
            return self._empty_scores()

        combined_context = " ".join(contexts)

        # ==============================================================================
        # 2. DETERMINISTIC MATH CALCULATIONS (Cosine Similarity)
        # ==============================================================================
        try:
            # Convert text into mathematical vectors
            q_vec = np.array(self.embeddings.embed_query(question))
            a_vec = np.array(self.embeddings.embed_query(answer))
            c_vec = np.array(self.embeddings.embed_query(combined_context))

            # Faithfulness: How mathematically similar is the Answer to the Context?
            faith_score = self._cosine_sim(a_vec, c_vec) * 100.0

            # Answer Relevancy: How mathematically similar is the Answer to the Question?
            rel_score = self._cosine_sim(q_vec, a_vec) * 100.0

            # Context Precision: How mathematically similar is the Context to the Question?
            # (Boosted slightly since context usually contains extraneous text)
            context_score = min(100.0, self._cosine_sim(q_vec, c_vec) * 120.0)

            return {
                "faithfulness": round(max(0.0, faith_score), 1),
                "answer_relevancy": round(max(0.0, rel_score), 1),
                "context_precision": round(max(0.0, context_score), 1),
                "retrieved_chunk_ids": chunk_ids,
            }

        except Exception as exc:
            logger.exception("Mathematical evaluation failed: %s", exc)
            return self._empty_scores()

    @staticmethod
    def _cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculates the cosine similarity between two vectors."""
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    @staticmethod
    def _empty_scores() -> dict[str, Any]:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "retrieved_chunk_ids": [],
        }
