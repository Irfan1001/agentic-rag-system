# Multi-Agent RAG System

## Problem Statement

Organizations struggle with efficient document retrieval and summarization from large knowledge bases. Traditional search methods lack context understanding and fail to provide intelligent, conversational access to enterprise documents. This system solves these challenges through specialized AI agents that understand document content and generate contextual responses.

## Solution

A production-ready Retrieval-Augmented Generation (RAG) system that uses specialized LangChain agents to intelligently retrieve and summarize information from document collections. The system employs semantic chunking for better context preservation and provides both web and command-line interfaces.

## Key Features

- **Multi-Agent Architecture**: Separate agents for document retrieval and summarization using ReAct pattern
- **Semantic Chunking**: Intelligent document splitting that preserves section boundaries
- **Vector Database**: ChromaDB with configurable similarity search
- **Flexible LLM Support**: OpenAI GPT integration with extensible provider architecture
- **Caching System**: Query and embedding caching for improved performance
- **Web Interface**: Professional Streamlit dashboard with analytics
- **Configuration-Driven**: JSON-based configuration for all components

## Quick Start

### Web Interface

```bash
# Setup environment
python -m venv venv
source venv/bin/activate  
pip install -r requirements.txt

# Configure API key
export OPENAI_API_KEY="your-openai-api-key"

# Launch web interface
streamlit run streamlit_app.py
```

Open browser to http://localhost:8501

### Command Line Interface

```bash
python main.py
```

## Prerequisites

- Python 3.8+
- OpenAI API key
- 4GB+ RAM for embedding models

## Architecture

```
agentic-rag-system/
├── config.json                 # System configuration
├── streamlit_app.py            # Web interface
├── main.py                     # CLI interface
├── src/
│   ├── core/
│   │   ├── config_manager.py   # Configuration management
│   │   └── rag_orchestrator.py # Main system coordinator
│   ├── agents/
│   │   ├── langchain_retrieval_agent.py  # Document retrieval
│   │   └── langchain_summarizer_agent.py # Content summarization
│   └── services/
│       ├── document_loader.py     # Document processing
│       ├── text_processor.py      # Semantic chunking
│       ├── embedding_service.py   # Vector embeddings
│       ├── vector_store_manager.py # ChromaDB operations
│       ├── llm_service.py         # LLM integration
│       └── cache_service.py       # Caching layer
├── data/                       # Document storage
└── tests/                      # Test suites
```

## Core Components

### Retrieval Agent
Uses LangChain ReAct pattern to intelligently search documents. Makes multiple targeted searches to find the most relevant information for complex queries.

### Summarizer Agent  
Processes retrieved documents to generate concise, contextual summaries that directly answer user questions.

### Semantic Chunking
Splits documents at logical boundaries (headers, sections) rather than arbitrary character limits, preserving context integrity.

### Configuration
All system behavior controlled through `config.json`:
- LLM providers and models
- Embedding model selection  
- Chunking parameters
- Cache settings
- Search parameters
## Usage Examples

### Web Interface
1. Start the application: `streamlit run streamlit_app.py`
2. Enter questions in natural language
3. View performance metrics and source documents
4. Analyze query history and system statistics



## Configuration

The system is configured via `config.json`:

```json
{
  "llm": {
    "provider": "openai",
    "model": "gpt-3.5-turbo"
  },
  "embeddings": {
    "model": "all-MiniLM-L6-v2"
  },
  "text_processing": {
    "chunk_size": 1000,
    "use_semantic_chunking": true
  },
  "retrieval": {
    "similarity_search_k": 4,
    "score_threshold": 1.5
  }
}
```

## Performance

- **Document Processing**: Semantic chunking preserves context
- **Query Response**: Typically 3-10 seconds depending on complexity  
- **Caching**: Reduces repeated query time by 80%+
- **Scalability**: Handles document collections up to 10,000+ files

## Dependencies

Core libraries:
- `langchain`: Agent framework and LLM integration
- `chromadb`: Vector database
- `sentence-transformers`: Embedding models
- `streamlit`: Web interface
- `openai`: LLM provider

## License

MIT License
- **Testing**: `pytest tests/`
- **Coverage**: `pytest --cov=src tests/`

## License

MIT License