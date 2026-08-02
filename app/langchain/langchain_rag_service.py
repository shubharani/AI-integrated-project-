from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from app.langchain.langchain_memory_service import LangChainMemoryService
from app.langchain.parser_service import ParserService
from app.langchain.prompt_service import PromptService
from app.langchain.retriever_service import RetrieverService
from app.llm.gemini_client import GeminiClient


class LangChainRAGService:
    """Service responsible for LangChain-based RAG orchestration."""

    _TEMPLATE = (
        "Conversation so far:\n"
        "{chat_history}\n\n"
        "Context:\n"
        "{context}\n\n"
        "Question:\n"
        "{question}\n\n"
        "Answer based only on the provided context."
    )

    def __init__(
        self,
        retriever_service: RetrieverService,
        prompt_service: PromptService,
        llm_client: GeminiClient,
        parser_service: ParserService,
        memory_service: LangChainMemoryService,
    ) -> None:
        self.retriever_service = retriever_service
        self.prompt_service = prompt_service
        self.llm_client = llm_client
        self.parser_service = parser_service
        self.memory_service = memory_service

        prompt_template = PromptTemplate(
            input_variables=["chat_history", "context", "question"],
            template=self._TEMPLATE,
        )

        llm_runnable = RunnableLambda(self._invoke_llm)
        self._chain = prompt_template | llm_runnable | StrOutputParser()

    def answer(self, question: str) -> str:
        """Answer a question using retrieval-augmented generation via LCEL.

        Conversation history is read from and written to LangChain memory so
        follow-up questions can build on prior turns.
        """
        if not question or not question.strip():
            return ""

        documents = self.retriever_service.retrieve(question)
        if not documents:
            return "I could not find relevant context in the knowledge base."

        context = "\n".join(document.page_content for document in documents)
        chat_history = self._format_history(self.memory_service.get_chat_history())

        try:
            raw_answer = self._chain.invoke(
                {
                    "chat_history": chat_history,
                    "context": context,
                    "question": question,
                }
            )
            answer = self.parser_service.parse(raw_answer)
        except Exception:
            return "I could not generate an answer at this time."

        self.memory_service.add_user_message(question)
        self.memory_service.add_ai_message(answer)
        return answer

    @staticmethod
    def _format_history(messages: list[BaseMessage]) -> str:
        """Render stored chat messages as a readable transcript for the prompt."""
        if not messages:
            return "(no previous messages)"

        lines = []
        for message in messages:
            role = "Assistant" if isinstance(message, AIMessage) else "User"
            lines.append(f"{role}: {message.content}")
        return "\n".join(lines)

    def _invoke_llm(self, prompt_input: Any) -> str:
        """Invoke Gemini with text extracted from LCEL prompt input."""
        if hasattr(prompt_input, "to_string"):
            prompt_text = prompt_input.to_string()
        else:
            prompt_text = str(prompt_input)

        return self.llm_client.generate(
            prompt=prompt_text,
            system_prompt="You are a helpful RAG assistant.",
        )
