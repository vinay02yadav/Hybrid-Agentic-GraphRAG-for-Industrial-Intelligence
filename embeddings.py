import logging
import os
import warnings

# --- KILL TRANSFORMERS SPAM ---
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)
# ------------------------------

from langchain_community.embeddings import HuggingFaceBgeEmbeddings

logger = logging.getLogger(__name__)

# ... (keep your class below)

class LocalSentenceTransformerEmbeddings:
    """
    A wrapper class for local HuggingFace embeddings.
    Downloads the model on first run and caches it locally.
    """

    # NO HARDCODED DEFAULTS. It must be passed from the YAML config.
    def __init__(self, model_name: str):
        logger.info(f"Initializing local embeddings model: {model_name}")

        model_kwargs = {"device": "cpu"}
        encode_kwargs = {"normalize_embeddings": True}

        try:
            self.embeddings = HuggingFaceBgeEmbeddings(
                model_name=model_name,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs,
            )
            logger.info("Local embedding model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text)
