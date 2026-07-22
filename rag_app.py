import logging
import os
from dotenv import load_dotenv

import agent
import document_loader
import vectorstore_retriever
import workflow
import yaml_reader
from embeddings import LocalSentenceTransformerEmbeddings
from graph_builder import GraphBuilder

YAML_FILE_PATH = "application.yaml"
logger = logging.getLogger(__name__)


class App:
    def __init__(
        self, doc_loader=document_loader.DocumentLoaderSplitter, embedding_model=None
    ):
        load_dotenv()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            force=True,
        )

        self.vector_store_retriever = None
        self.app = None
        self.startup_error = None
        self.doc_loader = doc_loader()

        yaml_config_reader = yaml_reader.YamlConfigReader(YAML_FILE_PATH)

        self.collection_name = yaml_config_reader.get("collection_name") or "rag-chroma"

        yaml_embedding_model = (
            yaml_config_reader.get("embedding_model") or "BAAI/bge-small-en-v1.5"
        )
        # Initialize our unified model memory exactly once
        self.embedding_model = LocalSentenceTransformerEmbeddings(
            model_name=yaml_embedding_model
        )

        self.reranker_model = "cohere"
        self.model_name = yaml_config_reader.get("model") or "llama-3.3-70b-versatile"
        self.retriever_fetch_k = int(yaml_config_reader.get("retriever_fetch_k") or 500)
        self.rerank_top_k = int(yaml_config_reader.get("rerank_top_k") or 10)

        # ---------------------------------------------------------
        # FIX: Passing the variable positionally to prevent the crash
        # ---------------------------------------------------------
        self.agent_helper = agent.AgentHelper(self.model_name)

        try:
            logger.info("Attempting to connect to existing databases...")
            self._initialize_pipeline()
        except Exception as e:
            logger.warning(f"Could not load databases on boot: {e}")
            self.startup_error = str(e)

    def _initialize_pipeline(self):
        try:
            self.vector_store_retriever = vectorstore_retriever.VectorStoreRetriever(
                documents=None,
                collection_name=self.collection_name,
                embedding_model=self.embedding_model,
                reranker_model=self.reranker_model,
                fetch_k=self.retriever_fetch_k,
                rerank_top_k=self.rerank_top_k,
            )
            retriever = self.vector_store_retriever.get_retriever()
            agents = self.agent_helper.get_agents()

            wf = workflow.WorkflowManager(
                retriever=retriever,
                agents=agents,
                max_retries=2,
                embedding_engine=self.embedding_model,
            )
            self.app = wf.build_workflow()
            self.startup_error = None
            logger.info("Dual-Engine Pipeline Successfully Initialized.")
        except Exception as e:
            logger.error(f"Vector Store initialization failed: {e}")
            raise

    def ingest(self, pdf_file_paths=None, urls=None):
        """Processes files to build both the Vector and Knowledge Graph databases."""
        # Restore compatibility with ui.py's expected arguments
        file_paths = pdf_file_paths or []

        if not file_paths and not urls:
            logger.warning("No files or URLs provided for ingestion.")
            return

        logger.info(f"Starting ingestion process for {len(file_paths)} files.")

        # -------------------------------------------------------------------
        # FIX: Provide the file_paths directly to the loader's __init__
        # instead of passing them into the method call.
        # -------------------------------------------------------------------
        loader_instance = document_loader.DocumentLoaderSplitter(
            file_paths=file_paths, urls=urls
        )
        documents = loader_instance.load_and_split()
        # -------------------------------------------------------------------

        # 1. Vector Database Insertion
        if self.vector_store_retriever is None:
            self._initialize_pipeline()
        self.vector_store_retriever.add_documents(documents)
        logger.info("Vector database ingestion complete.")

        # 2. Graph Database Insertion
        try:
            logger.info(
                "Initializing GraphBuilder to autonomously map Knowledge Graph..."
            )
            builder = GraphBuilder(embedding_engine=self.embedding_model)
            builder.build_graph(documents)
            builder.close()
            logger.info("Graph database ingestion complete.")
        except Exception as e:
            logger.error(f"Graph ingestion failed: {e}")

        # Re-initialize pipeline so new data is instantly accessible
        self._initialize_pipeline()

    def invoke(self, query, retries=2):
        if self.startup_error:
            return [
                {
                    "generate": {
                        "generation": f"🚨 SYSTEM CRASHED DURING BOOT:\n\n{self.startup_error}\n\nCheck your terminal for details."
                    }
                }
            ]

        if not self.app:
            return [
                {
                    "generate": {
                        "generation": "Please add a document or URL source first, or load an existing database."
                    }
                }
            ]
        return self.app.stream(
            {"question": query, "retries": retries}, stream_mode="updates"
        )

    def clear(self):
        self.vector_store_retriever = None
        self.app = None
        self.startup_error = None

    def load_existing_databases(self):
        """Called by the UI to manually trigger database connection."""
        try:
            logger.info("UI requested database connection...")
            self._initialize_pipeline()
            return True
        except Exception as e:
            logger.error(f"Failed to load existing databases: {e}")
            self.startup_error = str(e)
            return False
