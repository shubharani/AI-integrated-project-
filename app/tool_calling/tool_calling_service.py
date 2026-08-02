import json
import re
from typing import Any

from app.llm.gemini_client import GeminiClient
from app.tools.calculator_tool import CalculatorTool


class ToolCallingService:
    def __init__(
        self,
        llm_client: GeminiClient,
        calculator_tool: CalculatorTool,
    ) -> None:
        self.llm_client = llm_client
        self.calculator_tool = calculator_tool

    def answer(self, question: str) -> str:
        tool_decision = self._ask_tool_decision(question)
        tool_name = tool_decision.get("tool")

        if tool_name != "calculator":
            return self.llm_client.generate(
                prompt=question,
                system_prompt="You are a helpful assistant.",
            )

        arguments = tool_decision.get("arguments", {})
        expression = arguments.get("expression")
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("Calculator tool call requires a valid 'expression' string.")

        result = self.calculator_tool.calculate(expression)

        final_prompt = (
            f"User question: {question}\n"
            f"Tool used: calculator\n"
            f"Tool result: {result}\n\n"
            "Return a concise final answer for the user."
        )
        return self.llm_client.generate(
            prompt=final_prompt,
            system_prompt="You are a helpful assistant that uses tool results accurately.",
        )

    def _ask_tool_decision(self, question: str) -> dict[str, Any]:
        decision_prompt = (
            "Decide if the calculator tool is needed for the user's question.\n"
            "If needed, return ONLY JSON in this exact format:\n"
            '{"tool":"calculator","arguments":{"expression":"2+2"}}\n'
            "If no tool is needed, return ONLY JSON:\n"
            '{"tool":"none","arguments":{}}\n\n'
            f"User question: {question}"
        )

        response_text = self.llm_client.generate(
            prompt=decision_prompt,
            system_prompt="You are a strict tool router. Return valid JSON only.",
        )

        json_text = self._extract_json(response_text)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError("Model returned invalid tool decision JSON.") from exc

        if not isinstance(parsed, dict):
            raise ValueError("Model returned invalid tool decision format.")

        return parsed

    def _extract_json(self, response_text: str) -> str:
        cleaned = response_text.strip()

        if cleaned.startswith("```"):
            fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
            if fenced:
                return fenced.group(1).strip()

        return cleaned
