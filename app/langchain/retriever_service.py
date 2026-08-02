from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import settings


class RetrieverService:
    """Service responsible for retrieving relevant documents from Chroma."""

    def __init__(
        self,
        embedding_model: Embeddings,
        collection_name: str = "document_chunks",
        k: int = 3,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embedding_model,
            persist_directory=settings.CHROMA_DB_PATH,
        )
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": k},
        )

    def retrieve(self, question: str) -> list[Document]:
        """Retrieve top relevant documents for a question.

        Returns an empty list when the question is empty or no documents are found.
        """
        if not question or not question.strip():
            return []

        documents = self.retriever.invoke(question)
        return documents if documents else []
