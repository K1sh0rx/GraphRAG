"""
LangGraph agent implementation for RAG and Knowledge Graph.
"""

import os
import json
import logging
from typing import TypedDict, Annotated, Sequence, Any, Optional

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .prompts import SYSTEM_PROMPT
from .tools import tools

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

# State definition
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    session_id: str
    user_id: Optional[str]

def get_llm():
    """Get the LLM provider based on env config."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "openai":
        return ChatOpenAI(
            model=os.getenv("LLM_CHOICE", "gpt-4o"), 
            api_key=os.getenv("LLM_API_KEY"),
            streaming=True
        )
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=os.getenv("LLM_CHOICE", "qwen3:latest"),
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434"),
            temperature=0.0
        )
    return ChatOpenAI(model=os.getenv("LLM_CHOICE", "gpt-4o"), api_key=os.getenv("LLM_API_KEY"))

llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

# Define nodes
async def call_model(state: AgentState):
    messages = state["messages"]
    
    # Ensure system prompt is present
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}

# Define tool routing logic
def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    # If there is no tool call, finish
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return "end"
    
    return "continue"

# Build the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))

# Add edges
workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    }
)
workflow.add_edge("tools", "agent")

# Compile graph
rag_agent = workflow.compile()