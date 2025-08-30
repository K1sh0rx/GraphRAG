# GraphRAG Streamlit Frontend

Simple chat interface for the GraphRAG system.

## Installation

```bash
pip install streamlit
# or
pip install -r requirements_streamlit.txt
```

## Running the Frontend

1. First, start the API server (in one terminal):
```bash
python -m agent.api
```

2. Then start Streamlit (in another terminal):
```bash
streamlit run frontend/app.py
```

The app will open at http://localhost:8501

## Environment Variables

- `API_BASE_URL` - URL of the API server (default: http://localhost:8058)

## Features

- Chat interface with streaming responses
- Shows tools used by the agent
- Health check indicator
- Clear chat functionality
