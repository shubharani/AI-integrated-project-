# 🚀 AI-Integrated Project

An end-to-end production-ready AI platform built with **FastAPI**, **LangChain**, **Google Gemini**, **OpenAI**, **ChromaDB**, and **Redis**. This repository provides a modular, extensible architecture for Large Language Model (LLM) interaction, Retrieval-Augmented Generation (RAG), tool-calling agents, vector database search, text chunking, and Redis-backed caching.

---

## 📌 Features Overview

- 🤖 **Multi-Provider LLM Support**: Unified interfaces for **Google Gemini** (`gemini-2.5-flash`, `gemini-embedding-001`) and **OpenAI** (`gpt-4o-mini`).
- 📚 **Retrieval-Augmented Generation (RAG)**:
  - **Custom RAG Engine**: Combines vector embeddings, ChromaDB search, and short-term memory to generate context-grounded answers.
  - **LangChain LCEL RAG**: Modular LangChain pipeline using custom embedding adapters, prompt services, retrievers, and output parsers.
- 🛠️ **Agentic Tool Calling**:
  - **Custom Tool Router**: Native LLM-driven JSON router for selecting and calling backend tools (e.g. calculator).
  - **LangChain Tool Agent**: Built on LangChain's `create_agent` framework using clean dependency injection.
- 🔍 **Vector DB & Semantic Search**:
  - **ChromaDB Integration**: Persistent vector storage and document chunk indexing.
  - **Embedding & Similarity**: Cosine similarity calculations and semantic search ranking across document chunks.
- ⚡ **Infrastructure & Utilities**:
  - **Redis Caching Service**: Resilient Redis cache client with TTL support and fallback handling.
  - **Streaming Facade**: Asynchronous token streaming wrapper supporting Gemini, OpenAI, and custom clients.
  - **Text Chunking**: Configurable character chunking service for document preprocessing.
  - **Memory Service**: In-memory message tracking for multi-turn conversations.

---

## 🏗️ Project Architecture & Directory Structure

```
AI-integrated-project/
├── app/
│   ├── main.py                     # FastAPI application entry point & route definitions
│   ├── config.py                   # Pydantic Settings loading from environment (.env)
│   ├── schemas.py                  # Pydantic request/response data models
│   ├── cache/
│   │   └── redis_service.py        # Infrastructure-focused Redis cache client
│   ├── chunking/
│   │   └── chunk_service.py        # Document text chunking service
│   ├── embeddings/
│   │   └── embedding_service.py    # Gemini text embedding generator
│   ├── langchain/
│   │   ├── chat_model_factory.py   # Factory for creating LangChain ChatGoogleGenerativeAI
│   │   ├── document_service.py     # LangChain Document object builders
│   │   ├── embedding_adapter.py    # LangChain Embeddings adapter wrapping EmbeddingService
│   │   ├── langchain_agent_service.py # LangChain tool-calling agent implementation
│   │   ├── langchain_memory_service.py# Conversation memory for LangChain chains
│   │   ├── langchain_rag_service.py  # LangChain LCEL RAG pipeline
│   │   ├── langchain_service.py    # Core LangChain prompt/chain execution service
│   │   ├── parser_service.py       # LangChain StrOutputParser wrapper
│   │   ├── prompt_service.py       # ChatPromptTemplate definitions
│   │   ├── retriever_service.py    # Custom vector retriever using Chroma & Embeddings adapter
│   │   └── tool_service.py         # Registry for LangChain tools (e.g., calculator)
│   ├── llm/
│   │   ├── gemini_client.py        # Google GenAI SDK wrapper client
│   │   └── openai_client.py        # OpenAI API SDK wrapper client
│   ├── memory/
│   │   └── memory_service.py       # Chat history store for tracking turn-based memory
│   ├── rag/
│   │   └── rag_service.py          # Custom RAG engine implementation
│   ├── search/
│   │   └── semantic_search_service.py # Semantic similarity search across text chunks
│   ├── services/
│   │   └── chat_service.py         # Standard LLM chat service facade
│   ├── similarity/
│   │   └── similarity_service.py   # Vector cosine similarity calculator
│   ├── streaming/
│   │   └── streaming_service.py    # Async streaming facade for incremental LLM output
│   ├── tool_calling/
│   │   └── tool_calling_service.py # Native JSON-router based tool calling engine
│   ├── tools/
│   │   └── calculator_tool.py      # Math expression evaluation tool with safety checks
│   └── vector_db/
│       └── chroma_service.py       # ChromaDB client interface for document persistence
├── chroma_data/                    # Local ChromaDB persistent database directory
├── .env                            # Environment variables file
├── requirements.txt                # Python project dependencies
└── README.md                       # Project documentation
```

---

## 📡 API Reference

Below is the complete inventory of all implemented REST API endpoints available in the FastAPI application:

### 🌐 System & Direct Chat
| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/` | `GET` | None | Welcome / Health status message. |
| `/chat` | `POST` | `{"question": "..."}` | Direct LLM question answering using `GeminiClient`. |

### 🔤 Embeddings, Chunking & Similarity
| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/embedding` | `POST` | `{"question": "..."}` | Generates vector embeddings (returns dimension & first 5 components). |
| `/chunk` | `POST` | `{"text": "...", "chunk_size": 100}` | Splits input text into smaller character chunks. |
| `/similarity` | `POST` | `{"vector1": [...], "vector2": [...]}` | Computes cosine similarity score between two float vectors. |
| `/semantic-search`| `POST` | `{"query": "...", "chunks": [...]}` | Evaluates embeddings and finds the single most relevant chunk. |

### 💾 Vector Storage & Retrieval (ChromaDB)
| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/store` | `POST` | `{"chunks": ["...", "..."]}` | Embeds chunks and persists them into ChromaDB collection. |
| `/chunks` | `GET` | None | Retrieves all document chunks stored in ChromaDB. |
| `/search` | `POST` | `{"query": "..."}` | Queries ChromaDB for top-3 matching chunks using query embedding. |

### 🧠 Memory & Retrieval-Augmented Generation (RAG)
| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/memory` | `GET` | None | Fetches full conversation history stored in memory. |
| `/rag` | `POST` | `{"question": "..."}` | Custom RAG endpoint with memory integration and Chroma context retrieval. |
| `/langchain-rag` | `POST` | `{"question": "..."}` | RAG pipeline powered by LangChain LCEL chain architecture. |

### 🛠️ Tool Calling & Agents
| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/calculator` | `POST` | `{"expression": "2 + 3 * 4"}` | Safely evaluates mathematical expressions using `CalculatorTool`. |
| `/tool-chat` | `POST` | `{"question": "..."}` | Native tool-calling chat using JSON decision routing to invoke tools. |
| `/agent-chat` | `POST` | `{"question": "..."}` | LangChain Agent (`create_agent`) that dynamically selects registered tools. |

---

## ⚙️ Configuration & Environment Variables

Configure application settings by populating the `.env` file in the root directory:

```env
# LLM Provider API Keys
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

# Default Models & Paths
MODEL_NAME=gpt-4o-mini
EMBEDDING_MODEL_NAME=gemini-embedding-001
CHROMA_DB_PATH=./chroma_data
TEMPERATURE=0.2

# Redis Cache Settings (Optional / Configurable)
REDIS_URL=
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_PASSWORD=
REDIS_DECODE_RESPONSES=True
REDIS_SOCKET_TIMEOUT=5.0
REDIS_SOCKET_CONNECT_TIMEOUT=5.0
```

---

## 🛠️ Installation & Getting Started

### 1. Prerequisites
- **Python 3.10+** installed.
- (Optional) **Redis Server** running on `localhost:6379` if caching features are enabled.

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 3. Run the Development Server
```bash
uvicorn app.main:app --reload
```

The server will launch at: **`http://127.0.0.1:8000`**

- **Interactive API Documentation (Swagger UI)**: [`http://127.0.0.1:8000/docs`](http://127.0.0.1:8000/docs)
- **ReDoc Documentation**: [`http://127.0.0.1:8000/redoc`](http://127.0.0.1:8000/redoc)

---

## 🧪 Usage Examples

### Store Documents in Vector DB
```bash
curl -X POST "http://127.0.0.1:8000/store" \
     -H "Content-Type: application/json" \
     -d '{"chunks": ["FastAPI is a modern Python web framework.", "Chroma is an open-source embedding database."]}'
```

### Ask Questions via RAG
```bash
curl -X POST "http://127.0.0.1:8000/rag" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is FastAPI?"}'
```

### Execute Tool-Calling Agent
```bash
curl -X POST "http://127.0.0.1:8000/agent-chat" \
     -H "Content-Type: application/json" \
     -d '{"question": "Calculate 45 * 12 + 8"}'
```

---

## 📄 License

This project is licensed under the MIT License.
