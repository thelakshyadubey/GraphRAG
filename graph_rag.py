"""
graph_rag.py
============
Graph RAG pipeline using LangChain + Neo4j + Qdrant:
  - ChatGroq                          – LLM (llama-3.3-70b)
  - LLMGraphTransformer               – auto entity/relationship extraction → Neo4j
  - GraphCypherQAChain                – natural language → Cypher → answer
  - HuggingFaceInferenceAPIEmbeddings – all-MiniLM-L6-v2 via HF API (384-dim, no local DLLs)
  - QdrantVectorStore                 – in-memory vector store
  - LCEL retrieval chain              – retriever + LLM answer generation
"""

import os
import time
import logging
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.embeddings import Embeddings
import requests
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# ─── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
# ─── HuggingFace Direct API Embeddings ──────────────────────────────────────
# Uses the free HF Inference API endpoint directly (no Inference Provider
# permissions needed — works with any basic read token).

class HFDirectEmbeddings(Embeddings):
    """Calls HF Inference API directly via requests. No special token permissions."""
    def __init__(self, token: str, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.url = f"https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"
        self.headers = {"Authorization": f"Bearer {token}"}

    def _call(self, texts: list[str]) -> list[list[float]]:
        resp = requests.post(
            self.url,
            headers=self.headers,
            json={"inputs": texts, "options": {"wait_for_model": True}},
        )
        resp.raise_for_status()
        return resp.json()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._call(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._call([text])[0]


PARAGRAPH = """
Albert Einstein was born in Ulm, worked at Princeton University, and developed the
Theory of Relativity. He also made significant contributions to quantum mechanics and
won the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect.
"""

QUESTION = "What did Albert Einstein develop and where did he work?"

# ─── Setup ───────────────────────────────────────────────────────────────────

log.info("Initializing LLM → ChatGroq (llama-3.3-70b-versatile)")
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0,
)

log.info("Connecting to Neo4j → %s", os.getenv("NEO4J_URI"))
MAX_RETRIES = 8
RETRY_WAIT  = 15   # seconds — AuraDB Bolt port wakes up slower than the HTTP API
for attempt in range(1, MAX_RETRIES + 1):
    try:
        graph = Neo4jGraph(
            url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            username=os.getenv("NEO4J_USER", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", "password"),
            driver_config={"connection_timeout": 30, "max_connection_lifetime": 3600},
        )
        log.info("Neo4j connection established (attempt %d).", attempt)
        break
    except Exception as e:
        log.warning("Neo4j attempt %d/%d failed: %s", attempt, MAX_RETRIES, e)
        if attempt == MAX_RETRIES:
            raise
        log.info("AuraDB Bolt port still waking up — retrying in %ds...", RETRY_WAIT)
        time.sleep(RETRY_WAIT)

log.info("Loading embedding model → all-MiniLM-L6-v2 (HuggingFace direct API, 384-dim)")
embeddings = HFDirectEmbeddings(token=os.getenv("HF_TOKEN"))
log.info("Embedding model ready (calls HuggingFace REST API directly).")

# ─── Step 1: Build Knowledge Graph in Neo4j ──────────────────────────────────

log.info("=" * 55)
log.info("STEP 1 — Building Knowledge Graph in Neo4j")
log.info("=" * 55)

log.info("Clearing existing graph data...")
graph.query("MATCH (n) DETACH DELETE n")

log.info("Running LLMGraphTransformer → extracting entities & relationships...")
docs = [Document(page_content=PARAGRAPH)]
graph_docs = LLMGraphTransformer(llm=llm).convert_to_graph_documents(docs)

log.info("Storing graph documents in Neo4j...")
graph.add_graph_documents(graph_docs, include_source=False)
graph.refresh_schema()
log.info("Schema refreshed → Cypher chain can now see real property keys.")

for doc in graph_docs:
    log.info("  Nodes (%d): %s", len(doc.nodes), [n.id for n in doc.nodes])
    for r in doc.relationships:
        log.info("  Edge: %s --[%s]--> %s", r.source.id, r.type, r.target.id)

# ─── Step 2: Embed Sentences → Qdrant ────────────────────────────────────────

log.info("=" * 55)
log.info("STEP 2 — Embedding Sentences → Qdrant Vector Store")
log.info("=" * 55)

sentences = [
    Document(page_content=s.strip())
    for s in PARAGRAPH.replace("\n", " ").split(".")
    if s.strip()
]
log.info("Paragraph split into %d sentences:", len(sentences))
for i, s in enumerate(sentences):
    log.info("  [%d] %s", i, s.page_content)

QDRANT_URL     = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

log.info("Generating embeddings with all-MiniLM-L6-v2 → storing in Qdrant Cloud (%s)...", QDRANT_URL)
vectorstore = QdrantVectorStore.from_documents(
    documents=sentences,
    embedding=embeddings,
    url=QDRANT_URL,              # Qdrant Cloud cluster URL
    api_key=QDRANT_API_KEY,     # Qdrant Cloud API key
    collection_name="graph_rag",
    force_recreate=True,        # fresh collection each run
)
log.info("Stored %d vectors (384-dim each) in Qdrant Cloud collection 'graph_rag'.", len(sentences))

# ─── Step 3: Vector RAG via LCEL ─────────────────────────────────────────────

log.info("=" * 55)
log.info("STEP 3 — Vector RAG Answer (Qdrant → LLM)")
log.info("=" * 55)
log.info("Question: %s", QUESTION)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

log.info("Querying Qdrant for top-3 semantically similar sentences...")
retrieved = retriever.invoke(QUESTION)
for i, d in enumerate(retrieved):
    log.info("  Retrieved [%d]: %s", i, d.page_content)

prompt = ChatPromptTemplate.from_template(
    "Answer using only the context below.\n\nContext:\n{context}\n\nQuestion: {question}"
)

rag_chain = (
    {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)),
     "question": RunnablePassthrough()}
    | prompt
    | llm
)

log.info("Running LCEL chain: Qdrant Retriever → Prompt → ChatGroq...")
vector_answer = rag_chain.invoke(QUESTION)
log.info("VECTOR RAG ANSWER: %s", vector_answer.content)

# ─── Step 4: Graph Cypher QA ─────────────────────────────────────────────────

log.info("=" * 55)
log.info("STEP 4 — Graph Cypher QA Answer (Neo4j → LLM)")
log.info("=" * 55)
log.info("Question: %s", QUESTION)
log.info("LLM reading Neo4j schema → generating Cypher → querying graph...")

graph_answer = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,                # prints generated Cypher to console
    allow_dangerous_requests=True,
).invoke({"query": QUESTION})
log.info("GRAPH CYPHER ANSWER: %s", graph_answer["result"])

# ─── Summary ─────────────────────────────────────────────────────────────────

log.info("=" * 55)
log.info("FINAL ANSWERS")
log.info("=" * 55)
log.info("Vector RAG : %s", vector_answer.content)
log.info("Graph QA   : %s", graph_answer["result"])
log.info("=" * 55)
