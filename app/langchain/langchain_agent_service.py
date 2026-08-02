import logging
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.langchain.tool_service import LangChainToolService

logger = logging.getLogger(__name__)


class LangChainAgentService:
    """Tool-calling agent built on the LangChain ``create_agent`` API.

    The service depends only on abstractions: a LangChain chat model
    (:class:`BaseChatModel`) and a :class:`LangChainToolService`. It never
    references concrete tools directly, so new tools (Weather, RAG, Search,
    Database, ...) are added purely by registering providers with the tool
    service — the agent logic stays unchanged (Open/Closed Principle).
    """

    _DEFAULT_SYSTEM_PROMPT = (
        "You are a helpful assistant. Decide whether any available tool is "
        "needed to answer the user's question. Use a tool only when it is "
        "appropriate, and base your final answer on any tool results."
    )

    def __init__(
        self,
        chat_model: BaseChatModel,
        tool_service: LangChainToolService,
        system_prompt: str | None = None,
    ) -> None:
        """Initialize the agent with an injected chat model and tool service.

        Args:
            chat_model: A LangChain chat model (e.g. Gemini or OpenAI).
            tool_service: Registry providing the agent's LangChain tools.
            system_prompt: Optional system prompt overriding the default.
        """
        self._chat_model = chat_model
        self._tool_service = tool_service
        self._system_prompt = system_prompt or self._DEFAULT_SYSTEM_PROMPT

        tools = self._tool_service.get_tools()
        self._agent = create_agent(
            self._chat_model,
            tools,
            system_prompt=self._system_prompt,
        )

    def answer(self, question: str) -> str:
        """Answer a natural language question, using tools when appropriate.

        The LLM decides whether to call a tool (e.g. the calculator). Tool
        execution and LLM errors are handled gracefully and surfaced as a
        user-safe message rather than raised.

        Args:
            question: The user's natural language question.

        Returns:
            The agent's final answer, or a safe fallback message on failure.
        """
        if not question or not question.strip():
            return ""

        logger.info("agent.question", extra={"question": question})

        try:
            result = self._agent.invoke(
                {"messages": [{"role": "user", "content": question}]}
            )
        except Exception:
            logger.exception("agent.error", extra={"question": question})
            return "I could not process your request at this time."

        messages: list[BaseMessage] = result.get("messages", [])
        self._log_tool_activity(messages)

        final_answer = self._extract_final_answer(messages)
        logger.info("agent.answer", extra={"final_answer": final_answer})
        return final_answer

    def _log_tool_activity(self, messages: list[BaseMessage]) -> None:
        """Emit structured logs for any tools the agent selected and ran."""
        for message in messages:
            if isinstance(message, AIMessage) and message.tool_calls:
                for tool_call in message.tool_calls:
                    logger.info(
                        "agent.tool_selected",
                        extra={
                            "tool": tool_call.get("name"),
                            "arguments": tool_call.get("args"),
                        },
                    )
            elif isinstance(message, ToolMessage):
                logger.info(
                    "agent.tool_result",
                    extra={
                        "tool": message.name,
                        "result": self._stringify_content(message.content),
                    },
                )

    def _extract_final_answer(self, messages: list[BaseMessage]) -> str:
        """Return the content of the last AI message as the final answer."""
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                return self._stringify_content(message.content)
        return ""

    @staticmethod
    def _stringify_content(content: Any) -> str:
        """Normalize message content (string or content blocks) to text."""
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
            return "".join(parts)

        return str(content)
