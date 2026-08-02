from typing import Any

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from app.langchain.parser_service import ParserService
from app.langchain.prompt_service import PromptService
from app.llm.gemini_client import GeminiClient


class LangChainService:
    """Service responsible for LCEL-based prompt, LLM, and parsing orchestration."""

    def __init__(
        self,
        prompt_service: PromptService,
        llm_client: GeminiClient,
        parser_service: ParserService,
    ) -> None:
        self.prompt_service = prompt_service
        self.llm_client = llm_client
        self.parser_service = parser_service

        # Reuse PromptService output to construct the LCEL PromptTemplate.
        template_text = self.prompt_service.build_prompt("{context}", "{question}")
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template=template_text,
        )

        llm_runnable = RunnableLambda(self._invoke_llm)
        self._chain = prompt_template | llm_runnable | StrOutputParser()

    def generate(self, context: str, question: str) -> str:
        """Generate an answer using LCEL chain composition.

        Returns a user-safe fallback message if generation fails.
        """
        try:
            if not question or not question.strip():
                return ""

            raw_answer = self._chain.invoke(
                {
                    "context": context,
                    "question": question,
                }
            )
            return self.parser_service.parse(raw_answer)
        except Exception:
            return "I could not generate an answer at this time."

    def _invoke_llm(self, prompt_input: Any) -> str:
        """Invoke the Gemini client with text extracted from LCEL prompt input."""
        if hasattr(prompt_input, "to_string"):
            prompt_text = prompt_input.to_string()
        else:
            prompt_text = str(prompt_input)

        return self.llm_client.generate(
            prompt=prompt_text,
            system_prompt="You are a helpful RAG assistant.",
        )
