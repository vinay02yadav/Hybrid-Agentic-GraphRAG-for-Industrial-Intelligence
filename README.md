# Hybrid Agentic GraphRAG for Industrial Intelligence

An evidence-driven industrial knowledge intelligence platform combining **Knowledge Graphs, Hybrid Retrieval, Neural Reranking, and LLM-based Generation** to query heterogeneous industrial documents.

PlantOps connects fragmented operational records through Neo4j and ChromaDB, supporting equipment lookup, maintenance intelligence, procurement analysis, relationship discovery, and cross-document reasoning.

## Demo

[Watch Project Demonstration](https://drive.google.com/file/d/1ibWt5KQ641mjloX-BRPmIMZLg9PO41F_/view)

## Features

- **Knowledge Graph Construction:** Extracts industrial entities and relationships into Neo4j using GLiNER, rules, and LLM-based extraction.
- **Hybrid Retrieval:** Combines BGE-M3 dense search, Chroma MMR, and BM25 keyword retrieval.
- **Reciprocal Rank Fusion:** Merges and deduplicates results from dense and sparse retrieval.
- **Neural Reranking:** Uses BGE Reranker v2 M3 cross-encoder for query-passage relevance scoring.
- **Graph Retrieval:** Performs bounded multi-hop traversal and retrieves supporting source passages.
- **Model-Based Query Understanding:** Optional local LLM planning generates independent retrieval queries from the original question.
- **Shared Evidence Pool:** Combines vector and graph candidates into one globally ranked evidence set.
- **Single Answer Generation:** Produces one consolidated answer from the combined evidence, not separate answers per query.
- **Grounding Controls:** Optional deterministic claim validation and semantic evidence review.
- **RAGAS Evaluation:** Evaluates faithfulness, answer coverage, and context relevance asynchronously.
- **Version-Aware Ingestion:** Supports document revision management and chunk activation/deactivation.
- **Performance Telemetry:** Records execution latency and retrieval diagnostics.
- **Streamlit Interface:** Provides document ingestion, conversational querying, and evaluation results.

## Architecture

<p align="center">
  <img src="images/overall.png" alt="PlantOps System Architecture" width="100%">
</p>

**Query execution:** 

Original question → Optional query understanding → Vector and graph retrieval → Shared candidate pool → Global selection and reranking → Single answer generation → Optional grounding validation → Background RAGAS evaluation.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Orchestration | LangGraph |
| Framework | LangChain |
| Knowledge Graph | Neo4j |
| Vector Database | ChromaDB |
| Dense Embeddings | BAAI/bge-m3 |
| Sparse Retrieval | BM25 |
| Candidate Selection | Chroma MMR |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | BAAI/bge-reranker-v2-m3 |
| Entity Extraction | GLiNER, Rules, Regex |
| Answer Generation | GPT-OSS-20B via Groq |
| Query Understanding | Local Transformers model (optional) |
| Evaluation | RAGAS with Gemini |
| Interface | Streamlit |
| Runtime | Google Colab, CUDA |
| Storage | Google Drive |

## Getting Started

**Recommended entry point:** [`Getting_started_optimized.ipynb`](Getting_started_optimized.ipynb)

The notebook automates environment setup, Google Drive mounting, configuration checks, application startup, and external access.

### Requirements

- Google Colab GPU runtime.
- Google Drive access.
- Existing industrial document dataset and Chroma database.
- Neo4j database credentials.
- Groq API key.
- Gemini API key when evaluation is enabled.

### Environment Variables

Create `/content/.env`:

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key

NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j
```

### Storage Locations

| Resource | Google Drive Location |
|---|---|
| Industrial Dataset | `MyDrive/industrial_intelligence_platform` |
| Chroma Database | `MyDrive/CorrectiveRAG/chroma_db` |
| Telemetry | `MyDrive/CorrectiveRAG/latency_metrics.jsonl` |

Run the notebook cells in order. It validates the required files and storage locations, initializes Streamlit, and attempts to provide external access through Cloudflare Quick Tunnel or the Colab proxy.

The application connects to the existing Chroma database; ingestion is performed separately when documents need to be added or replaced.

## Configuration

Runtime parameters are maintained in `application.yaml`, including model selection, retrieval limits, graph traversal, query understanding, answer generation, ingestion, and evaluation.

Query understanding and deterministic grounding validation are independently configurable. Fast mode is the current default; Normal mode enables LLM-based answer synthesis.

## Repository Structure

```text
├── agent.py
├── application.yaml
├── answer_mode_compat.py
├── bge_reranker.py
├── document_loader.py
├── embeddings.py
├── graph_builder.py
├── graph_retriever.py
├── graph_vectors.py
├── grounding.py
├── prompts.yaml
├── query_understanding.py
├── rag_app.py
├── ragas_evaluator.py
├── telemetry.py
├── ui.py
├── vectorstore_retriever.py
├── workflow.py
├── yaml_reader.py
├── requirements.txt
├── Getting_started_optimized.ipynb
├── README.md
└── images/
```

The dataset, persistent vector database, and runtime telemetry are stored separately from the source repository.

## Citation

```text
Vinay Yadav,
Hybrid Agentic GraphRAG for Industrial Intelligence.

GitHub:
https://github.com/vinay02yadav/Hybrid-Agentic-GraphRAG-for-Industrial-Intelligence
```

## Author

**Vinay Yadav** · [GitHub](https://github.com/vinay02yadav)
