# GraphRAG Compliance Engine
### Graph-Augmented Agentic RAG for Enterprise Compliance

---

## Stack (100% Local — No API Keys Required)

| Component | Technology |
|---|---|
| LLM (Reasoning + Extraction) | **Ollama** — `llama3.1:8b` |
| Embeddings | **Ollama** — `nomic-embed-text` |
| Knowledge Graph | **Neo4j** (Docker) |
| Vector Store | **ChromaDB** (local, no server needed) |
| Orchestration | **LangGraph** |
| Ingestion | **Unstructured** + **pdfplumber** |
| Interface | **Streamlit** |

---

## Quickstart

### 1. Install Ollama & Pull Models
```bash
# Install Ollama from https://ollama.com
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### 2. Start Neo4j (Docker)
```bash
docker run -d \
  --name neo4j-graphrag \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/graphrag123 \
  neo4j:5.15
```

### 3. Install Python Dependencies
```bash
cd graphrag_compliance
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
cp config/.env.example config/.env
# Edit config/.env if needed (defaults work with Docker setup above)
```

### 5. Seed Demo Data
```bash
python scripts/seed_demo_data.py
```

### 6. Launch the UI
```bash
streamlit run ui/app.py
```

Open http://localhost:8501

---

## Project Structure

```
graphrag_compliance/
├── config/
│   ├── .env.example          # Environment variables template
│   └── settings.py           # Central config loader
│
├── ingestion/
│   ├── __init__.py
│   ├── parser.py             # Multi-format document parser
│   ├── chunker.py            # Semantic chunking with metadata
│   └── extractor.py          # Entity-relation extraction (LLM)
│
├── graph/
│   ├── __init__.py
│   ├── neo4j_client.py       # Neo4j connection + Cypher helpers
│   ├── schema.py             # Node/edge type definitions
│   └── builder.py            # Graph construction from extractions
│
├── retrieval/
│   ├── __init__.py
│   ├── vector_store.py       # ChromaDB vector operations
│   ├── hybrid_retriever.py   # Hybrid graph+vector search
│   └── crag.py               # Corrective RAG validation
│
├── agents/
│   ├── __init__.py
│   ├── planner.py            # Query decomposition agent
│   ├── retriever_agent.py    # Retrieval orchestration agent
│   ├── critic.py             # Evidence validation + conflict detection
│   └── graph_agent.py        # LangGraph state machine (main loop)
│
├── ui/
│   ├── app.py                # Streamlit main app
│   ├── components.py         # Reusable UI components
│   └── visualizer.py         # Reasoning path graph renderer
│
├── data/
│   ├── raw/                  # Drop your documents here
│   └── processed/            # Chunked + extracted output
│
├── scripts/
│   ├── ingest.py             # CLI: ingest documents from data/raw/
│   └── seed_demo_data.py     # Seeds Marcus scenario demo data
│
├── tests/
│   ├── test_extractor.py
│   ├── test_retriever.py
│   └── test_critic.py
│
└── requirements.txt
```

---

## Demo Query (The Marcus Scenario)

After seeding demo data, try this query in the UI:

> *"Did the Q3 marketing spend approved by Marcus violate our 2022 Vendor exclusivity clause?"*

Expected output:
- `⚠️ COMPLIANCE CONFLICT DETECTED` (94% confidence)
- 5-hop reasoning path visualised
- Evidence trail with source citations
- Conflict report: Slack approval vs Board Resolution authority matrix

---

## Key Design Decisions

### Why Ollama over OpenAI?
- Zero API costs — runs entirely on local hardware
- No data leaves your network (critical for compliance use cases)
- `llama3.1:8b` performs comparably to GPT-3.5 for structured extraction tasks
- `nomic-embed-text` produces 768-dim embeddings — excellent for legal/compliance text

### Why ChromaDB over Pinecone?
- No cloud dependency, no API key, persists to disk automatically
- Sufficient performance for hackathon-scale datasets (up to ~1M chunks)
- Swap to Pinecone in production by changing one config line

### Why LangGraph over vanilla LangChain?
- Stateful graph-based agent loops (essential for multi-hop reasoning)
- Built-in support for conditional edges (Critic Agent routing)
- Native streaming support for real-time UI updates
