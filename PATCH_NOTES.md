# PlantOps startup ingestion-model preload and retrieval correction

## 1. Startup now loads ingestion models

`App.__init__()` already loaded BGE-M3 embeddings and initialized the BGE reranker
through the vector retrieval pipeline. It did not load GLiNER. `GraphBuilder`
loaded GLiNER lazily when `App.ingest()` constructed the builder, which caused
the first ingestion request to pay the model download/load cost.

The GLiNER loading code is now exposed as `load_gliner_model()` in
`graph_builder.py`. `rag_app.App` calls that function during backend startup,
after the BGE-M3 and reranker pipeline has initialized. The app therefore
preloads GLiNER (and its configured transformer backbone) when the user first
clicks **Load Models + Existing Database**. `GraphBuilder` uses the same helper
for any other caller that has not already supplied a loaded model.

If GLiNER preload fails, read-only retrieval can still start, but the UI reports
that ingestion is not ready and `ingest()` raises a clear error before modifying
Chroma or Neo4j.

## 2. Model files persist across disconnects and Colab runtime resets

The previous Colab configuration directed the Hugging Face cache to
`/content/huggingface_cache`. That directory is local to the temporary runtime;
it is not persistent Google Drive storage. Clearing app objects or replacing the
runtime means the model cache may need to be rebuilt.

When `/content/drive/MyDrive` is available, `rag_app.py` now uses:

`/content/drive/MyDrive/PlantOps_Model_Cache`

The `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, and
`TRANSFORMERS_CACHE` variables are pointed at this directory before importing
model modules. Hugging Face's no-symlink cache mode is enabled on Drive to avoid
the symlink-backed snapshot issue documented in the previous project comments.

`App.clear()` still releases in-memory references and empties unused CUDA cache,
but it deliberately does not remove `HF_HOME`. Thus disconnect releases GPU
memory; the downloaded weights remain on Drive for the next connection. Drive
must be mounted before launching the UI. Without Drive, the UI explicitly warns
that the fallback cache is temporary.

## 3. Previous retrieval fixes retained and tightened

- `workflow.py` accepts industrial identifiers with 3–10 digits, so
  `PO-2504406` is extracted rather than falling through to broad retrieval.
- Exact PO evidence selection excludes nonmatching documents such as
  `PO-250406.md`.
- Exact PO lookup now filters graph-derived paths too. Without this second
  filter, an unrelated Neo4j path could still be sent to the supervisor even
  after vector chunks were filtered.
- `vectorstore_retriever.py` supports `refresh_sparse_index(force=True)`, bypasses
  the count-only BM25 cache when a mutation occurs, and writes cache format 2.
  A replacement that changes text but leaves the Chroma record count unchanged
  can no longer reuse stale BM25 text.
- `rag_app.py` forces BM25 refresh after ingestion, updates, and deletions,
  including error paths where synchronization may have partially changed stores.

## 4. Prompt file included

`prompts.yaml` is included from the previous consolidated PlantOps package. It
retains both `relationship_extraction` and `supervisor` prompt templates. Keep
this file beside the Python modules and retain `prompts_file: prompts.yaml` in
`application.yaml`.

## 5. Files in this patch

- `rag_app.py`
- `graph_builder.py`
- `ui.py`
- `vectorstore_retriever.py`
- `workflow.py`
- `prompts.yaml`
- `README.txt`

The existing `application.yaml`, `.env`, `agent.py`, `embeddings.py`,
`bge_reranker.py`, `graph_schema.py`, `graph_vectors.py`, and other unchanged
modules are not replaced by this patch.

## 6. Verification performed

- Python syntax compilation passed for all five shipped Python modules.
- `prompts.yaml` parsed successfully and contains both expected prompt templates.
- The extracted GLiNER loader was exercised with a mocked CUDA model and passed
  its CUDA-placement validation.
- The actual BM25 `refresh_sparse_index(force=True)` method was exercised with a
  mocked Chroma collection whose row count was unchanged; it rebuilt from the
  new active text and wrote cache format 2.
- PO-2504406 parsing was checked; PO-250406 does not match the exact PO token.
- Static checks confirmed exact PO filtering is applied to graph-derived paths,
  as well as vector evidence, and that backend startup invokes the GLiNER preload.

No live Colab, CUDA GPU, Google Drive mount, Neo4j database, Chroma collection,
Groq endpoint, or Gemini endpoint was available for a full integration test.
