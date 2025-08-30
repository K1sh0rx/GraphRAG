"""
Knowledge graph builder for extracting entities and relationships using Langchain LLMGraphTransformer.
"""

import os
import logging
from typing import List, Dict, Any, Optional
import asyncio

from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document as LangchainDocument

from .chunker import DocumentChunk

# Import graph utilities
try:
    from ..agent.graph_utils import graph_client
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agent.graph_utils import graph_client

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Builds knowledge graph from document chunks using LLM extraction."""
    
    def __init__(self):
        self.graph_client = graph_client
        self._initialized = False
        
        # Initialize LLM based on provider
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        
        if provider == "ollama":
            from langchain_ollama import ChatOllama
            self.llm = ChatOllama(
                model=os.getenv("LLM_CHOICE", "qwen3:latest"),
                base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434"),
                temperature=0.0
            )
        else:
            # Use ChatOpenAI for OpenAI and OpenRouter
            api_key = os.getenv("LLM_API_KEY")
            base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
            self.llm = ChatOpenAI(
                model=os.getenv("LLM_CHOICE", "gpt-4o"),
                api_key=api_key,
                base_url=base_url
            )
            
        self.transformer = LLMGraphTransformer(
            llm=self.llm,
            allowed_nodes=["Company", "Person", "Technology", "Location", "Product"],
            allowed_relationships=["WORKS_AT", "PARTNERS_WITH", "ACQUIRED", "DEVELOPS", "FOUNDED", "COMPETES_WITH", "USES"]
        )
    
    async def initialize(self):
        if not self._initialized:
            await self.graph_client.initialize()
            self._initialized = True
            
    async def close(self):
        if self._initialized:
            await self.graph_client.close()
            self._initialized = False
            
    async def add_document_to_graph(
        self,
        chunks: List[DocumentChunk],
        document_title: str,
        document_source: str,
        document_metadata: Optional[Dict[str, Any]] = None,
        batch_size: int = 3
    ) -> Dict[str, Any]:
        """Add chunks via explicit LLM pipeline mapping and explicit cypher traversals via graph documents."""
        if not self._initialized:
            await self.initialize()
            
        if not chunks:
            return {"episodes_created": 0, "errors": []}
            
        logger.info(f"Adding {len(chunks)} chunks to knowledge graph for document: {document_title}")
        
        episodes_created = 0
        errors = []
        
        for i, chunk in enumerate(chunks):
            try:
                # Add source meta
                lc_doc = LangchainDocument(
                    page_content=chunk.content,
                    metadata={"source": document_source, "title": document_title, "chunk_index": chunk.index}
                )
                
                logger.info(f"Extracting nodes and relationships from chunk {chunk.index}...")
                
                # Transform to graph docs using LLM
                graph_docs = self.transformer.convert_to_graph_documents([lc_doc])
                
                if graph_docs and self.graph_client.graph:
                    # Add directly to Neo4j
                    self.graph_client.graph.add_graph_documents(
                        graph_docs,
                        baseEntityLabel=True,
                        include_source=True
                    )
                    episodes_created += 1
                    logger.info(f"✓ Added graph representations for chunk {chunk.index}")
                else:
                    logger.warning(f"No graph representations extracted for chunk {chunk.index}")
                
                # Sleep briefly to mitigate potential rate limiting
                await asyncio.sleep(0.5)
                
            except Exception as e:
                error_msg = f"Failed to process chunk {chunk.index} to graph: {e}"
                logger.error(error_msg)
                errors.append(error_msg)
                
        return {
            "episodes_created": episodes_created,
            "total_chunks": len(chunks),
            "errors": errors
        }
        
    async def extract_entities_from_chunks(
        self,
        chunks: List[DocumentChunk],
        extract_companies: bool = True,
        extract_technologies: bool = True,
        extract_people: bool = True
    ) -> List[DocumentChunk]:
        """
        Since LLMGraphTransformer handles extraction internally and outputs GraphDocuments,
        we just return the chunks unchanged for the ingestion pipeline metadata enrichment sequence.
        """
        return chunks

    async def clear_graph(self):
        if not self._initialized:
            await self.initialize()
            
        await self.graph_client.clear_graph()


def create_graph_builder() -> GraphBuilder:
    return GraphBuilder()
