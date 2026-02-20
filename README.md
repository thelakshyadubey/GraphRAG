# GraphRAG

A Graph Retrieval-Augmented Generation (RAG) pipeline built with LangChain, Neo4j, Qdrant, Groq, and HuggingFace.

Given a paragraph of text, the system automatically extracts a knowledge graph, stores sentence embeddings in a vector database, and answers questions using two independent approaches: vector similarity search and graph traversal.

---

## How it works

**Step 1 - Knowledge Graph**  
LLMGraphTransformer reads the paragraph and extracts entities and relationships. These are stored as nodes and edges in Neo4j.

**Step 2 - Vector Embeddings**  
The paragraph is split into sentences. Each sentence is embedded using `sentence-transformers/all-MiniLM-L6-v2` via the HuggingFace Inference API (384-dimensional vectors) and stored in a Qdrant Cloud collection.

**Step 3 - Vector RAG**  
The question is embedded and compared against stored sentence vectors. The most similar sentences are retrieved and passed to the LLM as context to generate an answer.

**Step 4 - Graph Cypher QA**  
The LLM reads the Neo4j schema, generates a Cypher query, executes it against the graph, and produces an answer from the returned data.

Both answers are printed at the end for comparison.

---

## Tech stack

| Component | Tool |
|---|---|
| LLM | Groq (llama-3.3-70b-versatile) |
| Graph DB | Neo4j AuraDB Free |
| Vector DB | Qdrant Cloud Free |
| Embeddings | HuggingFace Inference API (all-MiniLM-L6-v2) |
| Framework | LangChain + LCEL |

---

## Setup

**Requirements:** Python 3.11

```bash
git clone https://github.com/thelakshyadubey/GraphRAG.git
cd GraphRAG
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1       # Windows
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password
HF_TOKEN=your_huggingface_token
QDRANT_URL=https://your-cluster.aws.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
```

**Where to get each key:**
- Groq: https://console.groq.com
- Neo4j AuraDB (free): https://console.neo4j.io
- HuggingFace token: https://huggingface.co/settings/tokens
- Qdrant Cloud (free): https://cloud.qdrant.io

---

## Run

```bash
python graph_rag.py
```

The script logs every step. On first run, Neo4j AuraDB Free may take 30-90 seconds to wake up from its auto-pause state. The retry logic handles this automatically.

---

## Notes

- Neo4j AuraDB Free auto-pauses after a few minutes of inactivity. The script retries up to 8 times with 15-second gaps.
- HuggingFace embeddings are generated via REST API so no local model download or GPU is required.
- Qdrant collection is recreated on every run (`force_recreate=True`). Remove that flag if you want embeddings to persist across runs.
