"""
Graph utilities for Neo4j/LangChain integration.
"""

import os
import logging
from typing import List, Dict, Any, Optional
import asyncio

from langchain_neo4j import Neo4jGraph
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

class GraphClient:
    """Manages knowledge graph operations via LangChain Neo4j Graph."""
    
    def __init__(self):
        self.neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD")
        self.graph: Optional[Neo4jGraph] = None
        self._initialized = False

    async def initialize(self):
        if self._initialized:
            return
        
        try:
            # We initialize synchronously as Neo4jGraph driver connects synchronously by default
            self.graph = Neo4jGraph(
                url=self.neo4j_uri,
                username=self.neo4j_user,
                password=self.neo4j_password,
                enhanced_schema=True
            )
            self._initialized = True
            logger.info("Graph client initialized using Neo4jGraph mapping")
            
        except Exception as e:
            logger.error(f"Failed to initialize Neo4jGraph: {e}")
            raise
    
    async def close(self):
        if self.graph:
            # Refresh schema or nothing needed (the driver is managed by Neo4jGraph internally)
            pass
        self._initialized = False

    async def search(self, query: str) -> List[Dict[str, Any]]:
        """
        Search the knowledge graph using a simple fulltext/substring Cypher approach.
        """
        if not self._initialized:
            await self.initialize()
        
        # Simple substring matching for facts
        cypher = """
        MATCH (n)
        WHERE toLower(n.id) CONTAINS toLower($query) OR any(l in labels(n) WHERE toLower(l) CONTAINS toLower($query))
        MATCH (n)-[r]-(m)
        RETURN n.id AS source, type(r) AS relationship, m.id AS target
        LIMIT 20
        """
        try:
            results = self.graph.query(cypher, {"query": query})
            
            formatted = []
            for r in results:
                fact = f"{r['source']} {r['relationship']} {r['target']}"
                formatted.append({
                    "fact": fact,
                    "uuid": f"{r['source']}-{r['relationship']}-{r['target']}"
                })
            return formatted
        except Exception as e:
            logger.error(f"Graph search query failed: {e}")
            return []

    async def get_related_entities(self, entity_name: str, depth: int = 2) -> Dict[str, Any]:
        """
        Get entities related to a given entity using Cypher graph traversal.
        """
        if not self._initialized:
            await self.initialize()
        
        cypher = f"""
        MATCH p=(n)-[*1..{min(depth, 3)}]-(m)
        WHERE toLower(n.id) CONTAINS toLower($entity) OR coalesce(toLower(n.name), "") CONTAINS toLower($entity)
        RETURN n.id AS central, 
               [x in nodes(p) | x.id] AS related_entities, 
               [r in relationships(p) | type(r)] AS relationships
        LIMIT 50
        """
        try:
            results = self.graph.query(cypher, {"entity": entity_name})
            
            related = set()
            rels = set()
            for r in results:
                for ent in r.get('related_entities', []):
                    if ent: related.add(ent)
                for rel in r.get('relationships', []):
                    if rel: rels.add(rel)
                    
            return {
                "central_entity": entity_name,
                "related_entities": list(related),
                "relationships": list(rels),
                "depth": depth,
                "search_method": "langchain_neo4j_traversal"
            }
        except Exception as e:
            logger.error(f"Failed to get related entities: {e}")
            return {"error": str(e)}
            
    async def get_entity_timeline(self, entity_name: str, start_date=None, end_date=None) -> List[Dict[str, Any]]:
        """
        Basic timeline extraction.
        """
        # Temporal isn't natively supported by standard LLMGraphTransformer without custom properties.
        # Returning standard facts for now.
        return await self.search(entity_name)

    async def clear_graph(self):
        """Clear all data from the graph (USE WITH CAUTION)."""
        if not self._initialized:
            await self.initialize()
        
        try:
            self.graph.query("MATCH (n) DETACH DELETE n")
            logger.warning("Cleared all data from knowledge graph")
        except Exception as e:
            logger.error(f"Failed to clear graph: {e}")

# Global Graph client instance
graph_client = GraphClient()

async def initialize_graph():
    await graph_client.initialize()

async def close_graph():
    await graph_client.close()

async def search_knowledge_graph(query: str) -> List[Dict[str, Any]]:
    return await graph_client.search(query)

async def get_entity_relationships(entity: str, depth: int = 2) -> Dict[str, Any]:
    return await graph_client.get_related_entities(entity, depth=depth)

async def test_graph_connection() -> bool:
    try:
        await graph_client.initialize()
        res = graph_client.graph.query("RETURN 1 as test")
        logger.info(f"Graph connection test successful: {res}")
        return True
    except Exception as e:
        logger.error(f"Graph connection test failed: {e}")
        return False