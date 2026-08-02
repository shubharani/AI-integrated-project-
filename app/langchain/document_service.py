from langchain_core.documents import Document


class DocumentService:
    """Service responsible for building LangChain documents from raw chunks."""

    def create_documents(self, chunks: list[str]) -> list[Document]:
        """Create LangChain documents from chunk strings.

        Returns an empty list when no chunks are provided.
        """
        if not chunks:
            return []

        return [
            Document(page_content=chunk, metadata={"source": "manual_chunks"})
            for chunk in chunks
        ]
