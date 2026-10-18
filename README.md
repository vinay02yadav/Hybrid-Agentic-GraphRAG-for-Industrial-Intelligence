# Hybrid Agentic GraphRAG for Industrial Intelligence

An AI-powered Industrial Knowledge Intelligence Platform that combines **Knowledge Graphs**, **Hybrid GraphRAG**, **Agentic Retrieval**, and **Explainable AI** to enable intelligent querying across heterogeneous industrial documents.

The platform transforms fragmented operational knowledge into a unified semantic representation, allowing engineers to perform root cause analysis, maintenance intelligence, equipment lookup, and cross-document reasoning through a conversational interface.

---

## Demo

**Project Demonstration Video**

**Google Drive:**  
https://drive.google.com/file/d/1BqXSkinRgvaMuTrnqJUKvaL5q8ZCK8a8/view?usp=sharing

---

## Features

- Hybrid GraphRAG architecture
- Neo4j Knowledge Graph integration
- ChromaDB Vector Database
- Agentic multi-stage retrieval pipeline
- Hybrid graph + semantic retrieval
- Explainable retrieval using RAGAS evaluation
- Ontology-aware graph construction
- Intelligent graph traversal
- Industrial document ingestion
- Streamlit-based interactive UI

---

## System Architecture

The system consists of the following major modules:

<p align="center">
  <img src="images/overall.png" alt="System Architecture" />
</p>

```text
Industrial Documents
        │
        ▼
Document Loader
        │
        ▼
Entity & Relation Extraction
        │
        ▼
Knowledge Graph Builder (Neo4j)
        │
        ├──────────────┐
        ▼              ▼
Graph Retrieval   Vector Retrieval (ChromaDB)
        │              │
        └──────┬───────┘
               ▼
   Agentic Retrieval Workflow
               ▼
         LLM Generation
               ▼
     Explainability (RAGAS)
```

---

## Tech Stack

| Category | Technology |
|-----------|------------|
| Language | Python |
| Knowledge Graph | Neo4j |
| Vector Database | ChromaDB |
| Framework | LangChain |
| Workflow | LangGraph |
| Embeddings | Sentence Transformers |
| UI | Streamlit |
| Evaluation | RAGAS |
| LLM | Gemini |
| Entity Extraction | GLiNER + Rules + Regex |
| Retrieval | Hybrid Graph + Semantic Retrieval |

---

## Repository Structure

```text
Hybrid-Agentic-GraphRAG-for-Industrial-Intelligence/
│
├── agent.py
├── application.yaml
├── document_loader.py
├── embeddings.py
├── fabricate_daily_operations.py
├── graph_builder.py
├── graph_retriever.py
├── prompts.yaml
├── rag_app.py
├── ragas_evaluator.py
├── telemetry.py
├── ui.py
├── vectorstore_retriever.py
├── workflow.py
├── yaml_reader.py
├── requirements.txt
│
├── images/
│   ├── overall.png
│   ├── graph_builder.png
│   ├── graph_retriever.png
│   ├── workflow.png
│   └── ...
│
└── Hybrid_Multi_Agentic_RAG.pdf
```

---

## Prerequisites

Before running the project, ensure the following are installed.

- Python 3.11+
- Neo4j Desktop or Neo4j Server
- Git
- Streamlit

---

## Neo4j Setup

1. Install Neo4j Desktop

https://neo4j.com/download/

2. Create a new Local DBMS.

3. Start the database.

4. Note the following information:

```text
URI
Username
Password
```

Example:

```text
URI=bolt://localhost:7687

Username=neo4j

Password=your_password
```

Update these credentials wherever your project reads the Neo4j connection.

---

## Installation

Clone the repository.

```bash
git clone https://github.com/vinay02yadav/Hybrid-Agentic-GraphRAG-for-Industrial-Intelligence.git

cd Hybrid-Agentic-GraphRAG-for-Industrial-Intelligence
```

Create a virtual environment.

**Windows**

```bash
python -m venv venv

venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv venv

source venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

## Configure Gemini API

Create a `.env` file (or configure your project as required) with your Gemini API key.

Example:

```text
GEMINI_API_KEY=YOUR_API_KEY
```

---

## Running the Project

Launch the Streamlit application.

```bash
streamlit run ui.py
```

After startup, Streamlit will provide a local URL such as:

```text
http://localhost:8501
```

Open it in your browser.

---

## Future Improvements

- Incremental graph updates
- Real-time industrial event ingestion
- Multi-modal document understanding
- Temporal knowledge graphs
- Multi-user deployment
- Containerized deployment using Docker

---

## License

This project is released under the MIT License.

---

## Citation

If you use this project in your research, please cite this repository.

---

## Author

**Vinay Yadav**
