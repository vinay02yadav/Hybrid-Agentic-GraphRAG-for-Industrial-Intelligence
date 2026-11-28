PlantOps — Startup Ingestion Models + Persistent Hugging Face Cache
=================================================================

CONTENTS
--------
rag_app.py                App startup preload, persistent HF cache setup,
                          BM25 refresh integration, and safe disconnect.
graph_builder.py          Shared GLiNER loader used by startup and ingestion.
ui.py                     Startup button, preload status, cache status, and
                          disconnect messaging.
vectorstore_retriever.py  Forced BM25 refresh / cache format v2 fix.
workflow.py               Exact purchase-order matching and graph-path filter.
prompts.yaml              Existing PlantOps prompts, included unchanged from
                          the previous consolidated project package.
PATCH_NOTES.md            Detailed change and validation notes.

INSTALLATION
------------
1. Back up your current versions of the five Python files listed above.
2. Copy the five Python files and prompts.yaml from this package into the same
   project directory as your existing PlantOps files, replacing those files.
3. Keep your existing application.yaml, .env, graph_schema.py, graph_vectors.py,
   embeddings.py, bge_reranker.py, agent.py, document_loader.py, telemetry.py,
   yaml_reader.py, and other unchanged project modules.
4. Confirm application.yaml still contains:

       prompts_file: prompts.yaml

5. In Colab, mount Google Drive BEFORE starting the Streamlit UI:

       from google.colab import drive
       drive.mount('/content/drive')

6. Restart the Streamlit process/kernel so Python imports the replacement files.
   Click “Load Models + Existing Database”.

FIRST STARTUP
-------------
The first connection initializes the retrieval models and the ingestion-only
entity extractor before the UI reports startup complete:

- BAAI/bge-m3 embeddings
- BAAI/bge-reranker-v2-m3 cross-encoder
- urchade/gliner_medium-v2.1 entity extraction model
- The transformer backbone required by GLiNER (the DeBERTa files observed in
  the earlier ingestion logs)

GLiNER is no longer first loaded only when the first document is ingested.
The startup progress display includes a “gliner ingestion model load” stage.

PERSISTENT MODEL CACHE
----------------------
When Google Drive is mounted, the default cache directory is:

    /content/drive/MyDrive/PlantOps_Model_Cache

The Hugging Face cache is configured to avoid snapshot symlinks on the Drive
mount. This is intentional: the previous project configuration used
/content/huggingface_cache, which is temporary and is lost when the Colab
runtime is replaced. The new Drive-backed cache keeps the downloaded model
files between disconnects and runtime resets.

Optional override (set before importing rag_app.py):

    PLANTOPS_HF_CACHE_DIR=/content/drive/MyDrive/Your_Model_Cache

The cache is disk storage, not a GPU model session. “Disconnect and Clear Chat”
releases in-memory model objects and GPU memory. The next connection loads the
models again from the existing Drive cache; it should not download unchanged
weights again. Drive must be mounted before the app starts. If Drive is not
mounted, the UI warns that the fallback cache is temporary.

SECURITY
--------
No .env file, API key, password, dataset, Chroma database, Neo4j credential,
or model weight is included in this ZIP. Keep secrets in .env / Colab Secrets.
Do not add the Drive model-cache directory to GitHub.
