from langchain_core.output_parsers import StrOutputParser


class ParserService:
    """Service responsible for parsing raw LLM responses."""

    def __init__(self) -> None:
        self._parser = StrOutputParser()

    def parse(self, response: str) -> str:
        """Parse a raw response into a normalized string.

        Returns an empty string when the response is empty.
        """
        if not response or not response.strip():
            return ""

        return self._parser.parse(response)
