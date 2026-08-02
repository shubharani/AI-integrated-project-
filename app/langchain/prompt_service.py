from langchain_core.prompts import PromptTemplate


class PromptService:
    """Service responsible for prompt construction."""

    _PROMPT_TEMPLATE = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "Context:\n"
            "{context}\n\n"
            "Question:\n"
            "{question}\n\n"
            "Answer based only on the provided context."
        ),
    )

    def build_prompt(self, context: str, question: str) -> str:
        """Build a formatted prompt using context and question."""
        return self._PROMPT_TEMPLATE.format(context=context, question=question)
