from abc import ABC, abstractmethod
from typing import Sequence

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.tools.calculator_tool import CalculatorTool


class LangChainToolProvider(ABC):
    """Abstract provider that builds a single LangChain tool.

    Each concrete provider adapts one domain tool (calculator, weather, etc.)
    into a LangChain ``BaseTool``. New tools are added by creating a new
    provider and registering it with :class:`LangChainToolService`; existing
    providers never need to change (Open/Closed Principle).
    """

    @abstractmethod
    def build(self) -> BaseTool:
        """Construct and return the LangChain tool for this provider."""
        raise NotImplementedError


class CalculatorInput(BaseModel):
    """Input schema for the calculator tool."""

    expression: str = Field(
        ...,
        description=(
            "A single arithmetic expression to evaluate, e.g. '2 + 2' or "
            "'(3 * 4) / 2'. Supports +, -, *, /, //, %, and ** operators."
        ),
    )


class CalculatorToolProvider(LangChainToolProvider):
    """Adapts the existing :class:`CalculatorTool` into a LangChain tool."""

    _NAME = "calculator"
    _DESCRIPTION = (
        "Evaluate a basic arithmetic expression and return the numeric "
        "result. Use this for any math calculation. Input must be a single "
        "arithmetic expression string."
    )

    def __init__(self, calculator_tool: CalculatorTool) -> None:
        self._calculator_tool = calculator_tool

    def build(self) -> BaseTool:
        """Expose :class:`CalculatorTool` as a structured LangChain tool."""
        return StructuredTool.from_function(
            func=self._calculate,
            name=self._NAME,
            description=self._DESCRIPTION,
            args_schema=CalculatorInput,
        )

    def _calculate(self, expression: str) -> str:
        """Evaluate ``expression`` and return its result as a string.

        Returns a human-readable error message instead of raising so the
        agent can recover from invalid input gracefully.
        """
        try:
            result = self._calculator_tool.calculate(expression)
        except ZeroDivisionError:
            return "Error: division by zero is not allowed."
        except ValueError as exc:
            return f"Error: {exc}"

        return str(result)


class LangChainToolService:
    """Registry that exposes the application's tools as LangChain tools.

    The service depends only on the :class:`LangChainToolProvider` abstraction,
    so additional tools (e.g. ``WeatherTool``, ``SearchTool``, ``RAGTool``) can
    be supported by registering new providers without modifying existing logic.
    """

    def __init__(
        self,
        providers: Sequence[LangChainToolProvider] | None = None,
    ) -> None:
        """Initialize the service with an optional set of tool providers.

        When no providers are supplied, the calculator is registered with a
        freshly constructed :class:`CalculatorTool` as the default tool.
        """
        if providers is None:
            providers = [CalculatorToolProvider(CalculatorTool())]
        self._providers: list[LangChainToolProvider] = list(providers)

    def get_tools(self) -> list[BaseTool]:
        """Return all registered tools as LangChain ``BaseTool`` instances."""
        return [provider.build() for provider in self._providers]
