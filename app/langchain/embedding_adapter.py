from app.embeddings.embedding_service import EmbeddingService


class EmbeddingServiceAdapter:
    """Adapter that makes EmbeddingService compatible with LangChain embeddings."""

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self.embedding_service = embedding_service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts for vector-store indexing and retrieval."""
        return [self.embedding_service.generate_embedding(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user query string."""
        return self.embedding_service.generate_embedding(text)
