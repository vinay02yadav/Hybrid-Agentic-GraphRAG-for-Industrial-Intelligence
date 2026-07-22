import hashlib
import logging
import os
import pickle
import re
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_cohere import CohereRerank

logger = logging.getLogger(__name__)


class HybridRerankingRetriever:
    def __init__(
        self, dense_retriever, sparse_retriever, reranker_model: str | None, top_k: int
    ):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.top_k = top_k
        self.max_tokens = 6000  # Increased token budget to prevent starvation

        if reranker_model:
            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                logger.warning("COHERE_API_KEY not found in .env. Reranking disabled.")
                self.reranker = None
            else:
                self.reranker = CohereRerank(
                    model="rerank-english-v3.0", top_n=top_k, cohere_api_key=api_key
                )
        else:
            self.reranker = None

    def retrieve(
        self, query: str, query_analysis: dict = None
    ) -> dict[str, list[Document]]:
        try:
            dense_docs = self.dense_retriever.invoke(query)
        except Exception as e:
            logger.error(f"Dense retrieval failed: {e}")
            dense_docs = []

        sparse_docs = (
            self.sparse_retriever.invoke(query) if self.sparse_retriever else []
        )

        # TRUE RRF IMPLEMENTATION
        doc_scores = {}
        doc_map = {}

        for i, doc in enumerate(dense_docs):
            doc_id = doc.metadata.get("document_id") or doc.metadata.get(
                "source", "Unknown"
            )
            if doc_id not in doc_scores:
                doc_scores[doc_id] = 0.0
                doc_map[doc_id] = []
            doc_scores[doc_id] += 1.0 / (60.0 + i)
            if doc.page_content not in [d.page_content for d in doc_map[doc_id]]:
                doc_map[doc_id].append(doc)

        for i, doc in enumerate(sparse_docs):
            doc_id = doc.metadata.get("document_id") or doc.metadata.get(
                "source", "Unknown"
            )
            if doc_id not in doc_scores:
                doc_scores[doc_id] = 0.0
                doc_map[doc_id] = []
            doc_scores[doc_id] += 1.0 / (60.0 + i)
            if doc.page_content not in [d.page_content for d in doc_map[doc_id]]:
                doc_map[doc_id].append(doc)

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        diverse_docs = []
        current_tokens = 0
        for doc_id, score in sorted_docs:
            # INCREASED TO 5: Extracts deeper context to catch missing facts
            for doc in doc_map[doc_id][:5]:
                estimated_tokens = len(doc.page_content) // 4
                if current_tokens + estimated_tokens > self.max_tokens:
                    break
                diverse_docs.append(doc)
                current_tokens += estimated_tokens

        base_docs = diverse_docs

        if not base_docs:
            return {
                "dense_docs": dense_docs,
                "sparse_docs": sparse_docs,
                "base_docs": [],
                "reranked_docs": [],
            }

        if self.reranker is None:
            reranked_docs = base_docs[: self.top_k]
            for rank, document in enumerate(reranked_docs, start=1):
                document.metadata["rerank_rank"] = rank
                document.metadata["retrieval_stage"] = "final_generation_context"
            return {
                "dense_docs": dense_docs,
                "sparse_docs": sparse_docs,
                "base_docs": base_docs,
                "reranked_docs": reranked_docs,
            }

        try:
            compressed_docs = self.reranker.compress_documents(base_docs, query)
            reranked_docs = []
            for rank, document in enumerate(compressed_docs, start=1):
                document.metadata = dict(document.metadata or {})
                document.metadata["rerank_score"] = float(
                    document.metadata.get("relevance_score", 0.0)
                )
                document.metadata["rerank_rank"] = rank
                document.metadata["retrieval_stage"] = "final_generation_context"
                reranked_docs.append(document)
        except Exception as e:
            logger.error(f"Cohere API reranking failed: {e}")
            reranked_docs = base_docs[: self.top_k]

        return {
            "dense_docs": dense_docs,
            "sparse_docs": sparse_docs,
            "base_docs": base_docs,
            "reranked_docs": reranked_docs,
        }

    def invoke(self, query: str, query_analysis: dict = None) -> list[Document]:
        return self.retrieve(query, query_analysis)["reranked_docs"]

    def get_relevant_documents(self, query: str) -> list[Document]:
        return self.invoke(query)


RerankingRetriever = HybridRerankingRetriever


class VectorStoreRetriever:
    def __init__(
        self,
        documents: list[Document] | None,
        collection_name: str,
        embedding_model,
        reranker_model: str,
        fetch_k: int = 50,
        rerank_top_k: int = 10,
        persist_directory: str = "./chroma_db",
    ):
        self.documents = documents or []
        self.collection_name = collection_name
        self.rerank_top_k = rerank_top_k
        self.persist_directory = persist_directory
        self.embedding = embedding_model

        bm25_cache_path = os.path.join(self.persist_directory, "bm25_cache.pkl")

        if self.documents:
            self.vectorstore = Chroma.from_documents(
                documents=self.documents,
                collection_name=self.collection_name,
                embedding=self.embedding,
                persist_directory=self.persist_directory,
            )
            self.bm25_retriever = BM25Retriever.from_documents(self.documents)
            with open(bm25_cache_path, "wb") as f:
                pickle.dump(self.bm25_retriever, f)
        else:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding,
                persist_directory=self.persist_directory,
            )
            if os.path.exists(bm25_cache_path):
                try:
                    with open(bm25_cache_path, "rb") as f:
                        self.bm25_retriever = pickle.load(f)
                except Exception:
                    self.bm25_retriever = None
            else:
                try:
                    all_docs_dict = self.vectorstore.get()
                    if all_docs_dict and all_docs_dict.get("documents"):
                        loaded_docs = [
                            Document(page_content=txt, metadata=meta)
                            for txt, meta in zip(
                                all_docs_dict["documents"], all_docs_dict["metadatas"]
                            )
                        ]
                        self.bm25_retriever = BM25Retriever.from_documents(loaded_docs)
                        with open(bm25_cache_path, "wb") as f:
                            pickle.dump(self.bm25_retriever, f)
                    else:
                        self.bm25_retriever = None
                except Exception:
                    self.bm25_retriever = None

        self.reranker_model = reranker_model

        try:
            db_size = self.vectorstore._collection.count()
            target_fetch = max(self.rerank_top_k * 4, int(0.10 * db_size))
            self.fetch_k = min(target_fetch, 5000)
            if self.bm25_retriever:
                self.bm25_retriever.k = self.fetch_k
        except Exception:
            self.fetch_k = fetch_k

    def get_retriever(self) -> HybridRerankingRetriever:
        dense_retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": self.fetch_k,
                "fetch_k": self.fetch_k * 4,
                "lambda_mult": 0.5,
            },
        )
        return HybridRerankingRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=self.bm25_retriever,
            reranker_model=self.reranker_model,
            top_k=self.rerank_top_k,
        )

    def add_documents(self, documents: list[Document]):
        """
        Dynamically adds new documents to the existing Chroma vector store
        and updates the BM25 sparse index cache.
        """
        if not documents:
            return

        # 1. Add documents to the Chroma vector database
        if self.vectorstore:
            self.vectorstore.add_documents(documents)
        else:
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                collection_name=self.collection_name,
                embedding=self.embedding,
                persist_directory=self.persist_directory,
            )

        # 2. Re-build or update BM25 sparse index cache
        bm25_cache_path = os.path.join(self.persist_directory, "bm25_cache.pkl")

        # Combine existing loaded documents with new ones if possible, or re-initialize
        try:
            all_docs_dict = self.vectorstore.get()
            if all_docs_dict and all_docs_dict.get("documents"):
                loaded_docs = [
                    Document(page_content=txt, metadata=meta)
                    for txt, meta in zip(
                        all_docs_dict["documents"], all_docs_dict["metadatas"]
                    )
                ]
                self.bm25_retriever = BM25Retriever.from_documents(loaded_docs)
                with open(bm25_cache_path, "wb") as f:
                    pickle.dump(self.bm25_retriever, f)
        except Exception as e:
            logger.warning(f"Could not update BM25 cache during add_documents: {e}")

        # Re-calibrate fetch_k based on new database size
        try:
            db_size = self.vectorstore._collection.count()
            target_fetch = max(self.rerank_top_k * 4, int(0.10 * db_size))
            self.fetch_k = min(target_fetch, 5000)
            if self.bm25_retriever:
                self.bm25_retriever.k = self.fetch_k
        except Exception:
            pass

        logger.info(
            f"Successfully added {len(documents)} documents to Vector and BM25 stores."
        )
