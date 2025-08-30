"""
Streamlit frontend for GraphRAG.
"""

import streamlit as st
import requests
import json
import os

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8058")


def check_api_health() -> bool:
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def stream_chat(message: str, session_id: str | None = None):
    """Stream chat response from the API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat/stream",
            json={"message": message, "session_id": session_id},
            stream=True,
            timeout=120
        )
        
        if response.status_code != 200:
            yield f"Error: {response.status_code} - {response.text}"
            return
        
        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data = json.loads(line[6:])
                    
                    if data.get("type") == "session":
                        # Update session_id in session state
                        st.session_state.session_id = data.get("session_id")
                    elif data.get("type") == "text":
                        yield data.get("content", "")
                    elif data.get("type") == "error":
                        yield f"\n\nError: {data.get('content', 'Unknown error')}"
                    elif data.get("type") == "tools":
                        # Store tools for display
                        st.session_state.last_tools = data.get("tools", [])
                    elif data.get("type") == "end":
                        break
                        
    except requests.exceptions.ConnectionError:
        yield "Error: Could not connect to API. Make sure the API server is running."
    except Exception as e:
        yield f"Error: {str(e)}"


def get_session_id() -> str | None:
    """Get or create session ID."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    return st.session_state.session_id


def main():
    st.set_page_config(
        page_title="GraphRAG Assistant",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 GraphRAG Assistant")
    st.markdown("""
    Ask questions about big tech companies and their AI initiatives. 
    This system combines vector search with knowledge graph capabilities.
    """)
    
    api_available = check_api_health()
    
    if not api_available:
        st.error(f"""
        🔴 API is not available at {API_BASE_URL}
        
        Please start the API server first:
        ```
        python -m agent.api
        ```
        """)
        return
    
    st.success(f"🟢 Connected to API at {API_BASE_URL}")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "last_tools" not in st.session_state:
        st.session_state.last_tools = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            content = message["content"]
            
            # Format `<think>` tags for historical messages
            if "<think>" in content and "</think>" in content:
                parts = content.split("</think>")
                for part in parts:
                    if "<think>" in part:
                        pre_think, think_content = part.split("<think>")
                        if pre_think.strip():
                            st.markdown(pre_think)
                        with st.expander("💭 Thinking Process"):
                            st.markdown(f'<div style="color: gray; font-size: 0.9em;">{think_content}</div>', unsafe_allow_html=True)
                    elif part.strip():
                        st.markdown(part)
            else:
                st.markdown(content)
                
            if "tools" in message and message["tools"]:
                with st.expander("🛠 Tools Used"):
                    for tool in message["tools"]:
                        st.code(f"{tool['tool_name']}: {tool['args']}")
    
    if prompt := st.chat_input("Ask a question about tech companies..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            # Setup placeholders for dynamic streaming
            think_placeholder = st.empty()
            message_placeholder = st.empty()
            
            full_response = ""
            thinking_content = ""
            main_content = ""
            is_thinking = False
            
            tools_used = []
            session_id = get_session_id()
            
            try:
                for chunk in stream_chat(prompt, session_id):
                    full_response += chunk
                    
                    # Real-time state toggling
                    if "<think>" in full_response and not "</think>" in full_response:
                        is_thinking = True
                    elif "</think>" in full_response:
                        is_thinking = False
                    
                    # Extract the contents to display based on the accumulated string
                    if "<think>" in full_response:
                        parts = full_response.split("<think>")
                        main_content = parts[0]
                        if "</think>" in parts[1]:
                            think_parts = parts[1].split("</think>")
                            thinking_content = think_parts[0]
                            main_content += think_parts[1]
                        else:
                            thinking_content = parts[1]
                    else:
                        main_content = full_response
                        
                    if is_thinking and thinking_content:
                        with think_placeholder.expander("💭 Thinking Process", expanded=True):
                            st.markdown(f'<div style="color: gray; font-size: 0.9em;">{thinking_content}▌</div>', unsafe_allow_html=True)
                    else:
                        if thinking_content:
                            with think_placeholder.expander("💭 Thinking Process", expanded=False):
                                st.markdown(f'<div style="color: gray; font-size: 0.9em;">{thinking_content}</div>', unsafe_allow_html=True)
                        message_placeholder.markdown(main_content + "▌")
                
                # Final render without cursors
                if thinking_content:
                    with think_placeholder.expander("💭 Thinking Process", expanded=False):
                        st.markdown(f'<div style="color: gray; font-size: 0.9em;">{thinking_content}</div>', unsafe_allow_html=True)
                message_placeholder.markdown(main_content)
                
                # Get tools used from session state
                tools_used = st.session_state.get("last_tools", [])
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_response,
                    "tools": tools_used
                })
                
                # Clear tools for next message
                st.session_state.last_tools = []
                
            except Exception as e:
                message_placeholder.error(f"Error: {str(e)}")
    
    with st.sidebar:
        st.header("Options")
        
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        
        st.subheader("About")
        st.markdown("""
        **GraphRAG** combines:
        - **Vector Search**: Semantic similarity search
        - **Knowledge Graph**: Relationship traversal
        
        Built with LangGraph, FastAPI, 
        PostgreSQL, and Neo4j.
        """)
        
        st.divider()
        
        if st.button("Check API Health"):
            if check_api_health():
                st.success("API is healthy!")
            else:
                st.error("API is not responding")


if __name__ == "__main__":
    main()
