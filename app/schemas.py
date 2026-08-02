from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


class ChunkRequest(BaseModel):
    text: str
    chunk_size: int = 100


class SimilarityRequest(BaseModel):
    vector1: list[float]
    vector2: list[float]


class SimilarityResponse(BaseModel):
    similarity_score: float


class SemanticSearchRequest(BaseModel):
    query: str
    chunks: list[str]


class SemanticSearchResponse(BaseModel):
    best_chunk: str


class StoreRequest(BaseModel):
    chunks: list[str]


class StoreResponse(BaseModel):
    stored_count: int


class VectorSearchRequest(BaseModel):
    query: str


class VectorSearchResponse(BaseModel):
    top_chunks: list[str]


class RagRequest(BaseModel):
    question: str


class RagResponse(BaseModel):
    answer: str


class CalculatorRequest(BaseModel):
    expression: str


class CalculatorResponse(BaseModel):
    result: float | int


class ToolChatRequest(BaseModel):
    question: str


class ToolChatResponse(BaseModel):
    answer: str


class AgentChatRequest(BaseModel):
    question: str


class AgentChatResponse(BaseModel):
    answer: str
