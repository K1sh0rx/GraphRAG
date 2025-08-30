"""
FastAPI endpoints for the agentic RAG system using LangGraph.
"""

import os
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional
from datetime import datetime
import uuid

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
import uvicorn
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from .agent import rag_agent, AgentState
from .db_utils import (
    initialize_database,
    close_database,
    create_session,
    get_session,
    add_message,
    get_session_messages,
    test_connection,
    list_documents
)
from .graph_utils import initialize_graph, close_graph, test_graph_connection
from .models import (
    ChatRequest,
    ChatResponse,
    SearchRequest,
    SearchResponse,
    ErrorResponse,
    HealthStatus,
    ToolCall
)
from .tools import (
    vector_search_tool,
    graph_search_tool,
    hybrid_search_tool,
    VectorSearchInput,
    GraphSearchInput,
    HybridSearchInput,
)

load_dotenv()
logger = logging.getLogger(__name__)

APP_ENV = os.getenv("APP_ENV", "development")
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", 8000))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
if APP_ENV == "development":
    logger.setLevel(logging.DEBUG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for FastAPI app."""
    logger.info("Starting up agentic RAG API...")
    try:
        await initialize_database()
        logger.info("Database initialized")
        
        await initialize_graph()
        logger.info("Graph database initialized")
        
        db_ok = await test_connection()
        graph_ok = await test_graph_connection()
        
        if not db_ok: logger.error("Database connection failed")
        if not graph_ok: logger.error("Graph database connection failed")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    
    yield
    
    logger.info("Shutting down agentic RAG API...")
    try:
        await close_database()
        await close_graph()
        logger.info("Connections closed")
    except Exception as e:
        logger.error(f"Shutdown error: {e}")


app = FastAPI(
    title="Agentic RAG with Knowledge Graph",
    description="AI agent combining vector search and knowledge graph for tech company analysis",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


async def get_or_create_session(request: ChatRequest) -> str:
    if request.session_id:
        session = await get_session(request.session_id)
        if session:
            return request.session_id
    return await create_session(user_id=request.user_id, metadata=request.metadata)


async def get_conversation_context(session_id: str, max_messages: int = 10) -> List[Any]:
    messages = await get_session_messages(session_id, limit=max_messages)
    lc_messages = []
    for msg in messages:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))
    return lc_messages


def extract_tool_calls(result_messages) -> List[ToolCall]:
    tools_used = []
    for msg in result_messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tools_used.append(ToolCall(
                    tool_name=tc["name"],
                    args=tc["args"],
                    tool_call_id=tc["id"]
                ))
    return tools_used


async def save_conversation_turn(
    session_id: str,
    user_message: str,
    assistant_message: str,
    metadata: Optional[Dict[str, Any]] = None
):
    await add_message(session_id=session_id, role="user", content=user_message, metadata=metadata or {})
    await add_message(session_id=session_id, role="assistant", content=assistant_message, metadata=metadata or {})


async def execute_agent(
    message: str,
    session_id: str,
    user_id: Optional[str] = None
) -> tuple[str, List[ToolCall]]:
    try:
        context = await get_conversation_context(session_id)
        context.append(HumanMessage(content=message))
        
        state_input = {"messages": context, "session_id": session_id, "user_id": user_id}
        
        result_state = await rag_agent.ainvoke(state_input)
        
        final_message = result_state["messages"][-1]
        response = final_message.content if isinstance(final_message, AIMessage) else ""
        
        tools_used = extract_tool_calls(result_state["messages"])
        
        await save_conversation_turn(
            session_id=session_id,
            user_message=message,
            assistant_message=response,
            metadata={"user_id": user_id, "tool_calls": len(tools_used)}
        )
        return response, tools_used
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        return f"Error: {e}", []


@app.get("/health", response_model=HealthStatus)
async def health_check():
    try:
        db_status = await test_connection()
        graph_status = await test_graph_connection()
        status = "healthy" if db_status and graph_status else "unhealthy"
        return HealthStatus(
            status=status,
            database=db_status,
            graph_database=graph_status,
            llm_connection=True,
            version="0.1.0",
            timestamp=datetime.now()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/documents")
async def get_documents(limit: int = 100, offset: int = 0):
    """
    List all ingested documents.

    Args:
        limit: Maximum number of documents to return (default 100).
        offset: Number of documents to skip to paginate results (default 0).

    Returns:
        A dictionary containing the list of documents and total count.
    """
    try:
        docs = await list_documents(limit=limit, offset=offset)
        return {"documents": docs, "total_returned": len(docs)}
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve documents: {str(e)}"
        )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        session_id = await get_or_create_session(request)
        response, tools_used = await execute_agent(
            message=request.message,
            session_id=session_id,
            user_id=request.user_id
        )
        return ChatResponse(
            message=response,
            session_id=session_id,
            tools_used=tools_used,
            metadata={"search_type": str(request.search_type)}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    try:
        session_id = await get_or_create_session(request)
        
        async def generate_stream():
            try:
                yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
                
                context = await get_conversation_context(session_id)
                context.append(HumanMessage(content=request.message))
                state_input = {"messages": context, "session_id": session_id, "user_id": request.user_id}
                
                await add_message(session_id=session_id, role="user", content=request.message, metadata={"user_id": request.user_id})
                
                full_response = ""
                tools_used = []
                
                async for event in rag_agent.astream_events(state_input, version="v1"):
                    kind = event["event"]
                    # Stream tokens
                    if kind == "on_chat_model_stream":
                        chunk = event["data"]["chunk"]
                        if chunk.content:
                            yield f"data: {json.dumps({'type': 'text', 'content': chunk.content})}\n\n"
                            full_response += chunk.content
                    elif kind == "on_tool_start":
                        tool_name = event["name"]
                        args = event["data"].get("input", {})
                        tools_used.append({"tool_name": tool_name, "args": args, "tool_call_id": event.get("run_id")})
                
                if tools_used:
                    yield f"data: {json.dumps({'type': 'tools', 'tools': tools_used})}\n\n"
                    
                await add_message(session_id=session_id, role="assistant", content=full_response, metadata={"streamed": True, "tool_calls": len(tools_used)})
                
                yield f"data: {json.dumps({'type': 'end'})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
                
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}")
    return ErrorResponse(error=str(exc), error_type=type(exc).__name__, request_id=str(uuid.uuid4()))

if __name__ == "__main__":
    uvicorn.run("agent.api:app", host=APP_HOST, port=APP_PORT, reload=APP_ENV == "development", log_level=LOG_LEVEL.lower())