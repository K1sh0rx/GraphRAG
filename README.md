# Agentic RAG with Knowledge Graph

Agentic knowledge retrieval redefined with an AI agent system that combines traditional RAG (vector search) with knowledge graph capabilities to analyze and provide insights about big tech companies and their AI initiatives. The system uses PostgreSQL with pgvector for semantic search and Neo4j for implicit entity-relationship knowledge graphs. The goal is to create Agentic RAG at its finest.

Built with:

- **LangChain & LangGraph** for the AI Agent Framework and Entity Extraction
- **Postgres** with **PGVector** for the Vector Database
- **Neo4j** for the Knowledge Graph Engine
- **FastAPI** for the Agent API

## Overview

This system includes three main components:

1. **Document Ingestion Pipeline**: Processes markdown documents using semantic chunking and builds both vector embeddings and explicit knowledge graph relationships using `LLMGraphTransformer`.
2. **AI Agent Interface**: A conversational agent powered by LangGraph that dynamically routes across vector databases and the knowledge graph to compile cohesive answers.
3. **Streaming API**: A FastAPI backend featuring real-time Server-Sent Events (SSE) streaming and comprehensive hybrid-search capabilities.

## Prerequisites

- Python 3.11 or higher
- Docker and Docker Compose (for local database setups)
- LLM Provider API key (OpenAI, Ollama, OpenRouter, Gemini, etc.)

## Installation

### 1. Enable Virtual Environment

```bash
# Create and activate virtual environment
python -m venv venv       # python3 on Linux
source venv/bin/activate  # On Linux/macOS
# or
venv\Scripts\activate     # On Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Spin up the Databases (Docker)

Start the Neo4j and PostgreSQL databases with `pgvector` locally via Docker:

```bash
docker compose up -d
```

### 4. Create Postgres Tables

Execute the SQL in `sql/schema.sql` to create all necessary tables, indexes, and functions. 
```bash
psql -d "postgresql://user:password@localhost:5433/agentic_rag" -f sql/schema.sql
```
*Note: Make sure your embedding dimensions match your model in `sql/schema.sql`. (e.g. `1536` for OpenAI, `768` for Ollama).*

### 5. Configure environment variables

Create a `.env` file in the project root by copying the example:

```bash
cp .env.example .env
```

By default the system supports `ollama` seamlessly:

```bash
# Database Configuration
DATABASE_URL=postgresql://user:password@localhost:5433/agentic_rag

# Neo4j Configuration  
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

# LLM Provider Configuration
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_API_KEY=ollama
LLM_CHOICE=qwen3:latest

# Embedding Configuration
EMBEDDING_PROVIDER=ollama
EMBEDDING_BASE_URL=http://localhost:11434
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=nomic-embed-text
```

## Quick Start

### 1. Prepare Your Documents

Add your markdown documents to the `documents/` folder. For a comprehensive example with extensive content, you can copy the provided `big_tech_docs` folder:

```bash
mkdir -p documents
cp -r big_tech_docs/* documents/
```

### 2. Run Document Ingestion

The databases must be populated before the agent can query them contextually.

```bash
# Basic ingestion with semantic chunking and Knowledge Graph entity extraction
python -m ingestion.ingest

# Clean existing data and re-ingest everything
python -m ingestion.ingest --clean
```

The ingestion process will:
- Parse and semantically chunk your documents
- Generate embeddings for vector search
- Extract entities and relationships for the knowledge graph via LLMs
- Store everything in PostgreSQL and Neo4j

*Note: Generating full knowledge graphs via LLMs using `LLMGraphTransformer` may be highly computationally expensive and take several minutes depending on hardware.*

### 3. Start the API Server (Terminal 1)

```bash
# Start the FastAPI server
python -m agent.api
```
Server opens at `http://localhost:8058`

### 4. Use the Command Line Interface (Terminal 2)

The CLI provides an interactive way to chat with the agent and see which sub-tools LangGraph executed dynamically.

```bash
# Connects to default API at http://localhost:8058
python cli.py
```

#### Example CLI Session

```
🤖 Agentic RAG with Knowledge Graph CLI
============================================================
Connected to: http://localhost:8058

You: What are Microsoft's AI initiatives?

🤖 Assistant:
Microsoft has several major AI initiatives including its Azure AI platform and CoPilot...

🛠 Tools Used:
  1. vector_search (query='Microsoft AI initiatives', limit=10)
  2. graph_search (query='Microsoft AI projects')
```

## How It Works

This system leverages LangGraph to create an autonomous routing mechanism around multiple index sources:

**Vector Database (PostgreSQL + pgvector)**:
- Semantic similarity search across document chunks
- Excellent for unstructured context retrieval.

**Knowledge Graph (Neo4j)**:
- Deterministic associations between entities (companies, people, technologies)
- Graph traversal for discovering multi-hop insights.

**Intelligent Planner Agent (LangGraph)**:
- LangChain's `bind_tools` allows the model to map conversational queries directly to the relevant toolsets.
- Capable of invoking multiple tools (hybrid approaches) simultaneously based on semantic understanding.

## Development and Testing

```bash
# Run all tests
pytest

# Run with coverage target
pytest --cov=agent --cov=ingestion
```

## Project Structure

```
agentic-rag-knowledge-graph/
├── agent/                  # AI agent (LangGraph) and API endpoints
│   ├── agent.py           # StateGraph workflow agent
│   ├── api.py             # FastAPI streaming endpoints
│   ├── tools.py           # @tool definitions for node search routines
│   ├── db_utils.py        # PostgreSQL routines
│   ├── graph_utils.py     # Neo4j operations
│   └── models.py          # State/data models
├── ingestion/             # Document processing and chunking
│   ├── ingest.py          # Database/graph builder
│   ├── chunker.py         # Semantic chunking
│   └── graph_builder.py   # LLMGraphTransformer pipelines
├── sql/                   # PG schema
├── docker-compose.yml     # Local deployment
└── tests/                 # Full coverage pytest suite
```