# GraphRAG Project Documentation

## Overview

GraphRAG is an **Agentic RAG (Retrieval-Augmented Generation) system** that combines traditional vector search with knowledge graph capabilities. It uses LangGraph for intelligent agent routing, PostgreSQL with pgvector for semantic search, and Neo4j for knowledge graph storage.

---

## Architecture

### Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **LLM Agent** | LangChain + LangGraph | Intelligent routing & tool selection |
| **Vector DB** | PostgreSQL + pgvector | Semantic similarity search |
| **Knowledge Graph** | Neo4j | Entity-relationship storage |
| **API** | FastAPI | REST endpoints + SSE streaming |
| **Frontend** | Streamlit | Chat interface |
| **LLM Provider** | Ollama (qwen3:latest) | Language model |

---

## Data Flow

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Documents  │────▶│  Ingestion   │────▶│  Databases  │
│  (.md/.txt) │     │   Pipeline   │     │             │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                    ┌──────────────┐            │
                    │   API Server │◀───────────┘
                    │   (FastAPI)  │
                    └──────────────┘
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
     ┌───────────┐   ┌───────────┐   ┌───────────┐
     │  Streamlit│   │    CLI    │   │   REST    │
     │ Frontend  │   │  (cli.py) │   │   Client  │
     └───────────┘   └───────────┘   └───────────┘
```

---

## Stage 1: Document Ingestion Pipeline

The ingestion pipeline processes raw markdown documents and populates both the vector database and knowledge graph.

### Flow:

```
Document File (.md)
       │
       ▼
┌──────────────────┐
│  Read & Parse    │ ← Extract title, content, metadata
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   Chunking       │ ← Split into overlapping chunks
└────────┬─────────┘         (configurable size/overlap)
         │
         ▼
┌──────────────────┐
│ Entity Extraction│ ← LLMGraphTransformer extracts
└────────┬─────────┘    entities & relationships
         │
         ▼
┌──────────────────┐
│  Embedding       │ ← Generate vector embeddings
└────────┬─────────┘    (nomic-embed-text)
         │
    ┌────┴────┐
    ▼         ▼
┌───────┐ ┌───────┐
│Postgres│ │Neo4j  │
│Vector │ │ Graph │
│Store  │ │ Store │
└───────┘ └───────┘
```

### Components:

1. **Chunker** (`ingestion/chunker.py`)
   - Splits documents into semantic chunks
   - Configurable chunk size (default: 800 tokens)
   - Configurable overlap (default: 150 tokens)

2. **Embedder** (`ingestion/embedder.py`)
   - Generates vector embeddings using Ollama
   - Supports batch processing
   - Uses `nomic-embed-text` model (768 dimensions)

3. **Graph Builder** (`ingestion/graph_builder.py`)
   - Uses `LLMGraphTransformer` from LangChain
   - Extracts entities: Companies, People, Technologies, Locations, Products
   - Extracts relationships: WORKS_AT, PARTNERS_WITH, ACQUIRED, DEVELOPS, FOUNDED, COMPETES_WITH, USES

### Running Ingestion:

```bash
# Full ingestion with knowledge graph
python -m ingestion.ingest

# Fast mode (skip knowledge graph)
python -m ingestion.ingest --fast

# Clean and re-ingest
python -m ingestion.ingest --clean
```

---

## Stage 2: LangGraph Agent

The agent uses LangGraph to intelligently route queries to appropriate tools.

### Graph Structure:

```
                    ┌─────────────┐
                    │    START    │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   "agent"   │──── LLM with tools
                    │   (node)    │
                    └──────┬──────┘
                           │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
        ┌──────────┐  ┌───────────┐  ┌──────────┐
        │ tool_1  │  │ tool_2    │  │ tool_N   │
        │ (vector)│  │ (graph)   │  │ (hybrid) │
        └────┬────┘  └─────┬─────┘  └────┬─────┘
             │             │             │
             └─────────────┼─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │ should_     │──── Yes ──▶ "tools"
                    │ continue?   │     No ──▶ END
                    └─────────────┘
```

### Available Tools:

| Tool | Purpose | Best For |
|------|---------|----------|
| `vector_search` | Semantic similarity search | Finding related content |
| `graph_search` | Knowledge graph queries | Facts, relationships, time-based |
| `hybrid_search` | Combined vector + keyword | Comprehensive results |
| `get_entity_relationships` | Graph traversal | Entity connections |

### How Tool Selection Works:

1. User sends a message
2. LLM analyzes the query
3. LLM decides which tool(s) to call based on semantic understanding
4. Tools execute and return results
5. LLM generates final response using tool results

### Agent State:

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    session_id: str
    user_id: Optional[str]
```

---

## Stage 3: API Server

FastAPI server providing REST endpoints and streaming responses.

### Endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/chat` | Non-streaming chat |
| POST | `/chat/stream` | Streaming chat (SSE) |
| POST | `/search/vector` | Vector search only |
| POST | `/search/graph` | Graph search only |
| POST | `/search/hybrid` | Hybrid search |
| GET | `/documents` | List documents |
| GET | `/sessions/{id}` | Get session info |

### Session Management:

- Sessions store conversation history in PostgreSQL
- Each session has an expiration time (default: 60 minutes)
- Messages include role (user/assistant) and content

### Streaming Response Format:

```
data: {"type": "session", "session_id": "..."}
data: {"type": "text", "content": "..."}
data: {"type": "tools", "tools": [...]}
data: {"type": "end"}
```

---

## Stage 4: Frontend (Streamlit)

A simple chat interface that connects to the API.

### Features:
- Real-time streaming responses
- Session management (persists across page refreshes)
- Tools used display
- Clear chat functionality
- API health indicator

### Running:

```bash
streamlit run frontend/app.py
```

---

## Database Schema

### PostgreSQL Tables:

1. **documents** - Stores original documents
2. **chunks** - Document chunks with vector embeddings
3. **sessions** - Chat sessions
4. **messages** - Conversation messages

### Neo4j:

- Stores entities (nodes) and relationships
- Enables graph traversal queries

---

## Environment Configuration

Create `.env` file:

```bash
# Database
DATABASE_URL=postgresql://user:password@localhost:5433/agentic_rag

# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

# LLM (Ollama)
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_CHOICE=qwen3:latest

# Embeddings (Ollama)
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_BASE_URL=http://localhost:11434
```

---

## Project Structure

```
GraphRAG/
├── agent/                    # AI Agent & API
│   ├── agent.py             # LangGraph workflow
│   ├── api.py               # FastAPI endpoints
│   ├── tools.py             # Tool definitions
│   ├── db_utils.py          # PostgreSQL operations
│   ├── graph_utils.py       # Neo4j operations
│   ├── models.py            # Data models
│   ├── prompts.py           # System prompts
│   └── providers.py        # LLM provider config
│
├── ingestion/               # Document processing
│   ├── ingest.py           # Main pipeline
│   ├── chunker.py          # Text chunking
│   ├── embedder.py         # Vector embeddings
│   └── graph_builder.py    # Knowledge graph
│
├── frontend/                # Streamlit UI
│   └── app.py
│
├── sql/                     # Database schema
│   └── schema.sql
│
├── docker-compose.yml       # Database containers
├── requirements.txt         # Python dependencies
└── .env                    # Environment variables
```

---

## Running the System

### 1. Start Databases:
```bash
docker compose up -d
```

### 2. Create Tables:
```bash
docker compose exec -T postgres psql -U user -d agentic_rag < sql/schema.sql
```

### 3. Ingest Documents:
```bash
python -m ingestion.ingest
```

### 4. Start API:
```bash
python -m agent.api
```

### 5. Start Frontend:
```bash
streamlit run frontend/app.py
```

---

## Query Examples

The agent automatically selects the best tools:

| Query | Likely Tools |
|-------|--------------|
| "What are Google's AI projects?" | vector_search |
| "How is Microsoft connected to OpenAI?" | graph_search |
| "Compare AI strategies of FAANG companies" | hybrid_search |
| "Tell me about Nvidia's partnerships" | get_entity_relationships |

---

## Troubleshooting

- **No results from agent**: Run ingestion first
- **Database connection failed**: Check Docker is running
- **LLM errors**: Ensure Ollama is running with correct models
- **Neo4j errors**: Check credentials in .env
