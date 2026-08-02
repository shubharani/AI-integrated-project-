from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class LangChainMemoryService:
    """Service responsible for managing conversational memory in LangChain format."""

    def __init__(self) -> None:
        self._history = InMemoryChatMessageHistory()

    def add_user_message(self, message: str) -> None:
        """Add a user message to conversation memory."""
        if not message or not message.strip():
            return

        self._history.add_message(HumanMessage(content=message))

    def add_ai_message(self, message: str) -> None:
        """Add an AI message to conversation memory."""
        if not message or not message.strip():
            return

        self._history.add_message(AIMessage(content=message))

    def get_chat_history(self) -> list[BaseMessage]:
        """Return chat history in LangChain message format.

        Returns an empty list when no messages have been stored.
        """
        messages = self._history.messages
        return messages if messages else []

    def clear_history(self) -> None:
        """Clear all messages from in-memory chat history."""
        self._history.clear()
