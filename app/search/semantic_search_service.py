from app.embeddings.embedding_service import EmbeddingService
from app.similarity.similarity_service import SimilarityService


class SemanticSearchService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        similarity_service: SimilarityService,
    ) -> None:
        self.embedding_service = embedding_service
        self.similarity_service = similarity_service

    def find_most_similar_chunk(
        self,
        query: str,
        chunks: list[str],
    ) -> str:
        if not chunks:
            raise ValueError("chunks must not be empty")

        query_vector = self.embedding_service.generate_embedding(query)

        best_chunk = chunks[0]
        best_score = float("-inf")

        for chunk in chunks:
            chunk_vector = self.embedding_service.generate_embedding(chunk)
            score = self.similarity_service.cosine_similarity(query_vector, chunk_vector)

            if score > best_score:
                best_score = score
                best_chunk = chunk

        return best_chunk
