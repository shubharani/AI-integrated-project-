import uuid

import chromadb

from app.config import settings


class ChromaService:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self.collection = self.client.get_or_create_collection(
            name="document_chunks"
        )

    def add_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        ids = [str(uuid.uuid4()) for _ in chunks]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
        )

    def search(
        self,
        query_embedding: list[float],
    ) -> list[str]:
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
        )

        documents = result.get("documents", [])
        if not documents:
            return []

        return documents[0]

    def get_all_chunks(self) -> list[str]:
        result = self.collection.get(include=["documents"])
        documents = result.get("documents", [])
        if not documents:
            return []

        return [doc for doc in documents if isinstance(doc, str)]
