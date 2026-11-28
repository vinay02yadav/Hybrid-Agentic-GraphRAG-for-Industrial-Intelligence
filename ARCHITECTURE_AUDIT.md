# Architecture audit and implementation notes

## Scope and baseline

The runnable application is under `colab/`; the repository root has pending deletions from earlier work and orphaned GraphRAG module copies. The application dependency path is `ui.py -> rag_app.py -> workflow.py -> vectorstore_retriever.py / graph_retriever.py -> graph_vectors.py`, while ingestion flows through `document_loader.py -> graph_builder.py -> graph_schema.py -> graph_vectors.py`.

Before this refactor, the available test suite passed 27 tests. Those tests primarily checked incremental synchronization contracts with fake database/vector objects; they did not establish that Neo4j, Chroma, or model weights were available.

## Findings and corrections

| Area | Finding | Implementation |
|---|---|---|
| Models | Config named the small embedding model, while the app hardcoded Cohere reranking. | One configured `BAAI/bge-m3` SentenceTransformers service verifies 1024-dimension normalized output. One local `BAAI/bge-reranker-v2-m3` CrossEncoder scores query/passage pairs. No alternate model fallback. |
| Vector migration | A model-name swap could mix incompatible vectors in one Chroma collection. | New collection `rag-chroma-bge-m3`; migration copies text and metadata and recomputes vectors. Old collection is left intact. Neo4j stores new entity vectors in `embedding_m3`, leaving legacy `embedding` unchanged. |
| Retrieval | RRF grouped candidates by document/source and could discard distinct chunks. | Fusion uses `chunk_version_id`, with stable fallbacks for legacy records, and the standard sum of `1 / (rrf_k + rank)`. |
| Reranking | Cohere calls were credential-dependent and scores/results were described as reranked after errors. | Local cross-encoder; ordinary optional mode reports an explicitly marked unreranked RRF fallback. The Colab GPU configuration eagerly loads the CUDA cross-encoder and propagates CUDA inference failure instead of silently falling back. |
| Sparse retrieval | A pickle was written but never loaded, and the index could be rebuilt during pipeline reinitialization. | Removed unused pickle persistence. BM25 is rebuilt in memory once at startup and once after a changed ingestion operation; the current retriever receives the refreshed index. |
| Graph retrieval | Query code loaded every entity vector into Python and repeated Chroma search through the graph adapter. | Entity semantic lookup uses the Neo4j BGE-M3 vector index. App graph retrieval does not receive the Chroma adapter, so dense retrieval runs once in the vector branch. The unused `vector_sources` argument was removed. |
| Graph writes | Staged chunks, mentions, claims, evidence, and projections caused per-record Neo4j writes. | Staging and inferred-claim updates use parameterized `UNWIND` writes, split into configured batches. Entity resolution uses a per-builder cache and deterministic keys; GLiNER calls and entity resolution remain sequential to protect shared model and identity consistency. |
| Relationship extraction | Independent Groq extraction was sequential and had no bounded concurrency. | Entity extraction/resolution remains sequential around the shared GLiNER model. Independent relationship requests use configured bounded workers and one retry, with failures counted. |
| Revision safety | Staged vector and graph records need to stay hidden until validation, and a crash can interrupt the graph/vector activation sequence. | Pending IDs are persisted before staging. Version/model/dimension metadata is validated; startup recovery inspects incomplete ingestion jobs and either rolls back pending records or completes cleanup for the graph's active revision before the workflow becomes ready. |
| Inference | Each document triggered full recomputation and each inferred candidate opened its own Neo4j session. | Multi-document ingestion recomputes once after the batch; inferred claims are written in bounded `UNWIND` batches. A full candidate scan remains necessary with the current rule design. |
| Workflow | Vector and graph nodes were sequential; query analysis is deterministic; an unused RAG chain caused another LLM instance. | The regex/keyword analyzer is documented accurately. Vector and graph branches fan out after analysis and join before synthesis. A single Groq model instance backs the supervisor and relationship chain; retry reruns synthesis only. |
| Evaluation | Cosine-based Answer Relevancy measured semantic alignment, not coverage of every part in complex multi-part questions. Context Relevance was also passed an unsupported `response` argument. | Genuine RAGAS faithfulness and context relevance remain; Context Relevance receives only its supported `user_input` and `retrieved_contexts`. Answer Relevancy is replaced with RAGAS `DomainSpecificRubrics` Answer Coverage, scored on its honest ordinal 1–5 scale against explicit coverage/relevance criteria. A score below 4/5 can trigger one answer-correction pass. Missing dependencies, contexts, or judge failures remain `N/A`; reference-based correctness metrics are not reported because the app has no ground-truth answers. |
| Loading and telemetry | Files/URLs loaded sequentially and timings were appended as unsynchronized seconds in a `.json` file. | File and URL parsing use separate bounded pools; partial failures are retained safely. Telemetry writes thread-safe JSONL events with UTC timestamps and milliseconds, and allowlists scalar metadata to avoid recording content or credentials. |
| UI/config | A nonempty collection could appear online even if it only held inactive vectors or other dependencies were unavailable. | UI status checks active vectors, embedding service, reranker, Neo4j, workflow, and evaluation separately. Legacy `.doc` is rejected with a conversion message; `.docx` remains supported. YAML paths are module-relative and missing/invalid config fails explicitly. |

## Current flow

```text
Sources -> bounded file/URL parsing -> stable chunks -> change detection
        -> BGE-M3 batch embeddings -> staged inactive Chroma vectors
        -> sequential entity extraction/resolution -> bounded relationship extraction
        -> batched staged Neo4j records -> validate -> activate -> cleanup
        -> one active-corpus BM25 refresh

Question -> deterministic analysis -> [dense + BM25 + chunk RRF + local reranker]
                                  || [Neo4j entity/path/provenance retrieval]
                                  -> evidence-grounded supervisor -> optional RAGAS
```

The RRF fallback is clearly labeled when local reranking cannot load or score. Graph paths and direct source chunks remain separate evidence types. Similarity/reranker scores are not treated as calibrated answer confidence.

## Migration

The configured target is `rag-chroma-bge-m3`; the existing collection is not overwritten. From the `colab/` directory:

```powershell
python .\migrate_embeddings.py
python .\migrate_embeddings.py --apply
python .\migrate_embeddings.py --neo4j
python .\migrate_embeddings.py --neo4j --apply
```

The first and third commands are read-only reports. `--apply` creates or updates the target collection with re-embedded source text; it never changes or deletes the source collection. `--neo4j --apply` recomputes entity vectors into `embedding_m3` and adds the new vector index while preserving the old vector property. Migration is repeatable: target records with the same ID, text, and model are skipped. Migration was not applied to any live database in this task.

## Verification and limits

- The existing baseline passed before changes. Post-change `compileall` and all 35 unit tests passed, including tests for normalized BGE-M3 vector contracts, chunk-level RRF, reranker fallback reporting, RAGAS schema, non-skipping Neo4j migration batches, bounded loading, and parallel branch joining. Both migration CLI help commands passed; application and prompt YAML validation passed.
- Live integration was not run: this environment lacks Neo4j, RAGAS/datasets, Groq LangChain integration, and PyMuPDF dependencies. No live database migration or service request was attempted.
- Migration apply remains guarded: Chroma records are active only when their immutable version ID matches an active chunk in the current Neo4j document revision. Existing target vectors are dimension-checked before reuse; graph migration refuses already-versioned graphs and resolves each legacy chunk by Neo4j `elementId`.
- `evaluation_metrics.py` remains a callable metric library; no labeled retrieval benchmark dataset is present, so no application-level Recall@k/MRR/NDCG score is claimed.
- Real model inference was not claimed unless BGE-M3 weights were available locally. Embedding output shape and normalization are enforced at runtime and covered with mocks.
- No live Neo4j activation, Chroma migration, Groq request, or production ingestion was performed.
- Full graph inference recomputation remains necessary with the current rule design. GLiNER extraction is sequential to protect its shared model instance. Relationship concurrency, worker counts, and batch sizes need measurement against the deployment hardware and service rate limits.
- RAGAS metrics require the configured Groq judge and installed RAGAS dependencies; otherwise the UI reports the evaluator as unavailable and does not fabricate scores. The Colab requirements pin RAGAS 0.4.3; the application reports its no-reference `ContextRelevance` metric instead of reference-based context precision.
- The audit makes no speedup claim. Telemetry now records loading/parsing/chunking, embedding throughput, entity/relationship work, graph stages, BM25 refresh, dense/sparse/RRF/reranking, graph retrieval, generation, evaluation, and end-to-end query timings for future comparable benchmarks.

## Relevant files

`application.yaml`, `embeddings.py`, `bge_reranker.py`, `migrate_embeddings.py`, `document_loader.py`, `graph_builder.py`, `graph_retriever.py`, `graph_schema.py`, `graph_vectors.py`, `vectorstore_retriever.py`, `agent.py`, `workflow.py`, `prompts.yaml`, `ragas_evaluator.py`, `rag_app.py`, `ui.py`, `telemetry.py`, `yaml_reader.py`, `evaluation_metrics.py`, and `requirements.txt`.

## Hosted Colab GPU and AuraDB

The application is configured for GPU-only local model inference. Colab's hosted Linux runtime supplies its own CUDA-enabled PyTorch; `requirements.txt` intentionally does not install or replace `torch`/`torchvision`. Install the project dependencies from the `colab/` directory with:

```python
%pip install -r requirements.txt
```

Provide these values in the uploaded `colab/.env` file or as Colab Secrets; never put secret values in notebook code cells. The runtime loads `.env` automatically when it is present.

- `GROQ_API_KEY`
- `GEMINI_API_KEY` (RAGAS judge; independent from Groq answer-generation quota)
- `GEMINI_MODEL` (optional; defaults to `gemini-3.8-flash`)
- `NEO4J_URI` (Aura URI, normally `neo4j+s://<instance-id>.databases.neo4j.io`)
- `NEO4J_USERNAME`
- `NEO4J_PASSWORD`
- `NEO4J_DATABASE` (optional; defaults to `neo4j`)

`rag_app.py` reads these values automatically in Colab. The project currently contains the dataset at `colab/industrial_intelligence_platform` (243 supported source files); if uploaded under `/content/colab/`, its runtime path is `/content/colab/industrial_intelligence_platform`. Alternatively mount Drive and pass the actual mounted path. With the project working directory set to `/content/colab/`, run `python rag_app.py --check-runtime` before ingestion. This read-only preflight checks configured CUDA mode, verifies that PyTorch sees a GPU, confirms required keys exist, and tests Aura connectivity; it does not download model weights or write to Neo4j. It reports that Groq and Gemini keys are present without sending test API requests. A nonzero exit means fix the reported prerequisite before ingesting. To ingest the bundled dataset, run `python rag_app.py --ingest-dir "/content/colab/industrial_intelligence_platform"`. The scanner recurses through supported PDF, TXT, JSON, MD, DOCX, and CSV files and skips virtual environments, caches, Chroma files, and explicit `nodes.csv`/`edges.csv` graph maps.

The default Chroma vector store is on the Colab VM and is deleted when that runtime is reset. The source documents on Drive and Aura graph survive, but Chroma vectors must be rebuilt unless `CHROMA_PERSIST_DIRECTORY` is set to a persistent location. A Drive-backed Chroma directory preserves vectors across sessions but can be slower; keep one writer per Chroma directory. Hugging Face model weights are cached in the runtime by default and may be downloaded again after a reset.

The Streamlit UI remains available for local use. For hosted Colab, use the notebook/CLI ingestion path: Colab free runtimes have variable GPU availability and lifetime and may terminate sessions that are primarily serving a separate web UI.
