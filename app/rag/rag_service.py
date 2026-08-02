from app.embeddings.embedding_service import EmbeddingService
from app.llm.gemini_client import GeminiClient
from app.memory.memory_service import MemoryService
from app.vector_db.chroma_service import ChromaService


class RAGService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        chroma_service: ChromaService,
        llm_client: GeminiClient,
        memory_service: MemoryService,
    ) -> None:
        self.embedding_service = embedding_service
        self.chroma_service = chroma_service
        self.llm_client = llm_client
        self.memory_service = memory_service

    def answer(
        self,
        question: str,
    ) -> str:
        history = self.memory_service.get_messages()
        query_embedding = self.embedding_service.generate_embedding(question)
        top_chunks = self.chroma_service.search(query_embedding)

        if not top_chunks:
            answer = "I could not find relevant context in the knowledge base."
            self.memory_service.add_message("user", question)
            self.memory_service.add_message("assistant", answer)
            return answer

        history_lines = []
        for message in history:
            role = message.get("role", "user").strip().lower()
            if role == "assistant":
                label = "Assistant"
            elif role == "user":
                label = "User"
            else:
                label = role.capitalize() if role else "User"

            content = message.get("content", "")
            history_lines.append(f"{label}: {content}")

        history_block = "\n".join(history_lines) if history_lines else "No previous conversation."

        context = "\n".join(f"- {chunk}" for chunk in top_chunks)
        prompt = (
            "Use only the context below to answer the question.\n"
            "Write a short synthesized answer in your own words.\n"
            "Do not copy any context line verbatim unless absolutely necessary.\n"
            "If the answer is not in the context, say you do not know.\n\n"
            f"Previous Conversation:\n{history_block}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

        answer = self.llm_client.generate(
            prompt=prompt,
            system_prompt="You are a helpful RAG assistant.",
        )

        self.memory_service.add_message("user", question)
        self.memory_service.add_message("assistant", answer)

        return answer
