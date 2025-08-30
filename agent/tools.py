"""
Tools for the LangGraph agent.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio

from pydantic import BaseModel, Field
from langchain_core.tools import tool

from .db_utils import (
    vector_search,
    hybrid_search,
    get_document,
    list_documents,
    get_document_chunks
)
# We will replace Graphiti logic with direct graph queries, 
# for now we'll import search_knowledge_graph etc if we update graph_utils.py later
from .graph_utils import search_knowledge_graph, get_entity_relationships, graph_client
from .models import ChunkResult, GraphSearchResult, DocumentMetadata
from .providers import get_embedding_client, get_embedding_model

logger = logging.getLogger(__name__)

embedding_client = get_embedding_client()
EMBEDDING_MODEL = get_embedding_model()


async def generate_embedding(text: str) -> List[float]:
    """Generate embedding for text using OpenAI compatible provider."""
    try:
        response = await embedding_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        logger.error(f"Failed to generate embedding: {e}")
        raise


class VectorSearchInput(BaseModel):
    query: str = Field(..., description="Search query")
    limit: int = Field(default=10, description="Maximum number of results")

@tool("vector_search", args_schema=VectorSearchInput)
async def vector_search_tool(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Search for relevant information using semantic similarity.
    Best for finding semantically related content in documents.
    """
    try:
        embedding = await generate_embedding(query)
        results = await vector_search(embedding=embedding, limit=limit)
        return [{"content": r["content"], "score": r["similarity"], "document_title": r["document_title"], "document_source": r["document_source"]} for r in results]
    except Exception as e:
        logger.error(f"Vector search failed: {e}")
        return []


class GraphSearchInput(BaseModel):
    query: str = Field(..., description="Search query")

@tool("graph_search", args_schema=GraphSearchInput)
async def graph_search_tool(query: str) -> List[Dict[str, Any]]:
    """
    Search the knowledge graph for facts and relationships.
    Best for finding specific facts, relationships between companies/people/technologies, and time-based information.
    """
    try:
        results = await search_knowledge_graph(query=query)
        return [{"fact": r["fact"], "uuid": r["uuid"]} for r in results]
    except Exception as e:
        logger.error(f"Graph search failed: {e}")
        return []


class HybridSearchInput(BaseModel):
    query: str = Field(..., description="Search query")
    limit: int = Field(default=10, description="Maximum number of results")
    text_weight: float = Field(default=0.3, description="Weight for text similarity (0-1)")

@tool("hybrid_search", args_schema=HybridSearchInput)
async def hybrid_search_tool(query: str, limit: int = 10, text_weight: float = 0.3) -> List[Dict[str, Any]]:
    """
    Perform both vector and keyword search for comprehensive results.
    """
    try:
        embedding = await generate_embedding(query)
        results = await hybrid_search(embedding=embedding, query_text=query, limit=limit, text_weight=text_weight)
        return [{"content": r["content"], "score": r["combined_score"], "document_title": r["document_title"], "document_source": r["document_source"]} for r in results]
    except Exception as e:
        logger.error(f"Hybrid search failed: {e}")
        return []


class EntityRelationshipInput(BaseModel):
    entity_name: str = Field(..., description="Name of the entity")
    depth: int = Field(default=2, description="Maximum traversal depth")

@tool("get_entity_relationships", args_schema=EntityRelationshipInput)
async def get_entity_relationships_tool(entity_name: str, depth: int = 2) -> Dict[str, Any]:
    """
    Get all relationships for a specific entity in the knowledge graph.
    """
    try:
        return await get_entity_relationships(entity=entity_name, depth=depth)
    except Exception as e:
        logger.error(f"Entity relationship query failed: {e}")
        return {"error": str(e)}

# Export all tools
tools = [
    vector_search_tool,
    graph_search_tool,
    hybrid_search_tool,
    get_entity_relationships_tool
]