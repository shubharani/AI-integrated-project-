from fastapi import FastAPI, HTTPException
from app.chunking.chunk_service import ChunkService
from app.embeddings.embedding_service import EmbeddingService
from app.langchain.embedding_adapter import EmbeddingServiceAdapter
from app.langchain.chat_model_factory import build_gemini_chat_model
from app.langchain.langchain_agent_service import LangChainAgentService
from app.langchain.langchain_memory_service import LangChainMemoryService
from app.langchain.langchain_rag_service import LangChainRAGService
from app.langchain.parser_service import ParserService
from app.langchain.tool_service import LangChainToolService
from app.langchain.prompt_service import PromptService
from app.langchain.retriever_service import RetrieverService
from app.llm.gemini_client import GeminiClient
from app.memory.memory_service import MemoryService
from app.rag.rag_service import RAGService
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    CalculatorRequest,
    CalculatorResponse,
    ChatRequest,
    ChatResponse,
    ChunkRequest,
    SimilarityRequest,
    SimilarityResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
    StoreRequest,
    StoreResponse,
    VectorSearchRequest,
    VectorSearchResponse,
    RagRequest,
    RagResponse,
    ToolChatRequest,
    ToolChatResponse,
)
from app.search.semantic_search_service import SemanticSearchService
from app.similarity.similarity_service import SimilarityService
from app.services.chat_service import ChatService
from app.tool_calling.tool_calling_service import ToolCallingService
from app.tools.calculator_tool import CalculatorTool
from app.vector_db.chroma_service import ChromaService

app = FastAPI()
gemini_client = GeminiClient()
chat_service = ChatService(
    gemini_client
)
embedding_service = EmbeddingService()
chunk_service = ChunkService()
similarity_service = SimilarityService()
semantic_search_service = SemanticSearchService(
    embedding_service,
    similarity_service,
)
chroma_service = ChromaService()
memory_service = MemoryService()
calculator_tool = CalculatorTool()
tool_calling_service = ToolCallingService(
    gemini_client,
    calculator_tool,
)
rag_service = RAGService(
    embedding_service,
    chroma_service,
    gemini_client,
    memory_service,
)
langchain_embedding_adapter = EmbeddingServiceAdapter(embedding_service)
prompt_service = PromptService()
parser_service = ParserService()
retriever_service = RetrieverService(langchain_embedding_adapter)
langchain_memory_service = LangChainMemoryService()
langchain_rag_service = LangChainRAGService(
    retriever_service,
    prompt_service,
    gemini_client,
    parser_service,
    langchain_memory_service,
)
langchain_tool_service = LangChainToolService()
langchain_agent_service = LangChainAgentService(
    build_gemini_chat_model(),
    langchain_tool_service,
)


@app.get("/")
def home():
    return {
        "message": "Welcome to AI Integrated Project"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        answer = chat_service.get_answer(
            request.question
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(
        answer=answer
    )

@app.post("/embedding")
def get_embedding(request: ChatRequest):
    try:
        vector = embedding_service.generate_embedding(
            request.question
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "dimension": len(vector),
        "embedding": vector[:5]
    }


@app.post("/chunk")
def chunk_text(request: ChunkRequest):
    try:
        chunks = chunk_service.chunk_text(
            request.text,
            chunk_size=request.chunk_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "chunks": chunks
    }


@app.post("/similarity")
def similarity(
    request: SimilarityRequest
) -> SimilarityResponse:
    score = similarity_service.cosine_similarity(
        request.vector1,
        request.vector2
    )

    return SimilarityResponse(
        similarity_score=score
    )


@app.post("/semantic-search")
def semantic_search(
    request: SemanticSearchRequest
) -> SemanticSearchResponse:
    try:
        best_chunk = semantic_search_service.find_most_similar_chunk(
            request.query,
            request.chunks,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return SemanticSearchResponse(
        best_chunk=best_chunk
    )


@app.post("/store")
def store_documents(request: StoreRequest) -> StoreResponse:
    try:
        embeddings = [
            embedding_service.generate_embedding(chunk)
            for chunk in request.chunks
        ]
        chroma_service.add_documents(request.chunks, embeddings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return StoreResponse(
        stored_count=len(request.chunks)
    )


@app.get("/chunks")
def get_all_chunks():
    chunks = chroma_service.get_all_chunks()
    return {
        "chunks": chunks,
        "count": len(chunks),
    }


@app.post("/search")
def search_documents(request: VectorSearchRequest) -> VectorSearchResponse:
    try:
        query_embedding = embedding_service.generate_embedding(request.query)
        top_chunks = chroma_service.search(query_embedding)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return VectorSearchResponse(
        top_chunks=top_chunks
    )


@app.post("/rag")
def rag(request: RagRequest) -> RagResponse:
    try:
        answer = rag_service.answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return RagResponse(answer=answer)


@app.post("/langchain-rag")
def langchain_rag(request: RagRequest) -> RagResponse:
    try:
        answer = langchain_rag_service.answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return RagResponse(answer=answer)


@app.get("/memory")
def get_memory():
    messages = memory_service.get_messages()
    return {
        "messages": messages,
        "count": len(messages),
    }


@app.post("/agent-chat")
def agent_chat(request: AgentChatRequest) -> AgentChatResponse:
    try:
        answer = langchain_agent_service.answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AgentChatResponse(answer=answer)


@app.post("/calculator")
def calculator(request: CalculatorRequest) -> CalculatorResponse:
    try:
        result = calculator_tool.calculate(request.expression)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ZeroDivisionError as exc:
        raise HTTPException(status_code=400, detail="Division by zero is not allowed.") from exc

    return CalculatorResponse(result=result)


@app.post("/tool-chat")
def tool_chat(request: ToolChatRequest) -> ToolChatResponse:
    try:
        answer = tool_calling_service.answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ZeroDivisionError as exc:
        raise HTTPException(status_code=400, detail="Division by zero is not allowed.") from exc

    return ToolChatResponse(answer=answer)