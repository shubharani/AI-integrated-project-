import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any, Protocol

from google.genai import types

logger = logging.getLogger(__name__)


class SupportsGenerate(Protocol):
    """Protocol for existing sync LLM clients in this codebase."""

    def generate(self, prompt: str) -> str:
        ...


class StreamingService:
    """Reusable streaming facade for LLM clients.

    The service is independent from route handlers and business logic. It wraps
    provider-specific streaming details (Gemini/OpenAI) behind a single API so
    application services can consume incremental tokens uniformly.
    """

    _DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
    _FALLBACK_ERROR_MESSAGE = "I could not process your request at this time."

    def __init__(self, llm_client: SupportsGenerate) -> None:
        """Initialize with an injected LLM client implementation.

        Args:
            llm_client: Existing Gemini/OpenAI client instance (or compatible
                implementation) used to stream completion tokens.
        """
        self._llm_client = llm_client

    async def stream(self, question: str) -> AsyncIterator[str]:
        """Yield response tokens incrementally for a user question.

        This method prefers provider-native streaming APIs. If a client does
        not expose streaming, it falls back to a single-shot generation.

        Args:
            question: User input prompt.

        Yields:
            Incremental text tokens/chunks.
        """
        if not question or not question.strip():
            return

        logger.info("streaming.question", extra={"question": question})

        try:
            async for token in self._stream_tokens(question):
                yield token
        except GeneratorExit:
            logger.info("streaming.client_disconnected")
        except asyncio.CancelledError:
            logger.info("streaming.request_cancelled")
            raise
        except Exception:
            logger.exception("streaming.error")
            yield self._FALLBACK_ERROR_MESSAGE

    async def _stream_tokens(self, question: str) -> AsyncIterator[str]:
        """Dispatch to the first supported streaming strategy."""
        custom_stream = self._get_custom_stream_method()
        if custom_stream is not None:
            async for token in self._stream_from_custom_method(custom_stream, question):
                yield token
            return

        if self._is_openai_like_client():
            async for token in self._stream_from_openai(question):
                yield token
            return

        if self._is_gemini_like_client():
            async for token in self._stream_from_gemini(question):
                yield token
            return

        # Compatibility fallback for clients without native streaming.
        response = self._llm_client.generate(question)
        if response:
            yield response

    def _get_custom_stream_method(self) -> Any | None:
        method = getattr(self._llm_client, "stream", None)
        return method if callable(method) else None

    async def _stream_from_custom_method(
        self,
        stream_method: Any,
        question: str,
    ) -> AsyncIterator[str]:
        """Consume either sync or async custom stream implementations."""
        stream_result = stream_method(question)

        if hasattr(stream_result, "__aiter__"):
            async for item in stream_result:
                token = self._normalize_token(item)
                if token:
                    yield token
            return

        if hasattr(stream_result, "__iter__"):
            for item in stream_result:
                token = self._normalize_token(item)
                if token:
                    yield token
                await asyncio.sleep(0)
            return

        token = self._normalize_token(stream_result)
        if token:
            yield token

    def _is_openai_like_client(self) -> bool:
        client = getattr(self._llm_client, "client", None)
        chat = getattr(client, "chat", None)
        completions = getattr(chat, "completions", None)
        create = getattr(completions, "create", None)
        return callable(create)

    async def _stream_from_openai(self, question: str) -> AsyncIterator[str]:
        """Stream tokens from an OpenAI-compatible client."""
        client = getattr(self._llm_client, "client")
        model_name = getattr(self._llm_client, "model_name", "gpt-4o-mini")
        temperature = getattr(self._llm_client, "temperature", 0.2)

        response = client.chat.completions.create(
            model=model_name,
            temperature=temperature,
            messages=[
                {"role": "system", "content": self._DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            stream=True,
        )

        for chunk in response:
            content = self._extract_openai_delta(chunk)
            if content:
                yield content
            await asyncio.sleep(0)

    @staticmethod
    def _extract_openai_delta(chunk: Any) -> str:
        """Extract streaming text content from OpenAI chunk payloads."""
        choices = getattr(chunk, "choices", None)
        if not choices:
            return ""

        delta = getattr(choices[0], "delta", None)
        if delta is None:
            return ""

        content = getattr(delta, "content", None)
        return content if isinstance(content, str) else ""

    def _is_gemini_like_client(self) -> bool:
        client = getattr(self._llm_client, "client", None)
        models = getattr(client, "models", None)
        generate_stream = getattr(models, "generate_content_stream", None)
        return callable(generate_stream)

    async def _stream_from_gemini(self, question: str) -> AsyncIterator[str]:
        """Stream tokens from a Gemini-compatible client."""
        client = getattr(self._llm_client, "client")
        model_name = getattr(self._llm_client, "model_name", "gemini-2.5-flash")
        temperature = getattr(self._llm_client, "temperature", 0.2)

        stream = client.models.generate_content_stream(
            model=model_name,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=self._DEFAULT_SYSTEM_PROMPT,
                temperature=temperature,
            ),
        )

        for chunk in stream:
            text = getattr(chunk, "text", None)
            if isinstance(text, str) and text:
                yield text
            await asyncio.sleep(0)

    @staticmethod
    def _normalize_token(value: Any) -> str:
        """Normalize arbitrary stream items to textual chunks."""
        if value is None:
            return ""

        if isinstance(value, str):
            return value

        return str(value)
