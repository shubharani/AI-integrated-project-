import ast
import operator
from typing import Union


Number = Union[int, float]


class CalculatorTool:
    _BINARY_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    _UNARY_OPERATORS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def calculate(self, expression: str) -> Number:
        try:
            parsed = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ValueError("Invalid expression.") from exc

        return self._eval_node(parsed.body)

    def _eval_node(self, node: ast.AST) -> Number:
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op_type = type(node.op)
            if op_type not in self._BINARY_OPERATORS:
                raise ValueError("Unsupported operator in expression.")
            return self._BINARY_OPERATORS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op_type = type(node.op)
            if op_type not in self._UNARY_OPERATORS:
                raise ValueError("Unsupported unary operator in expression.")
            return self._UNARY_OPERATORS[op_type](operand)

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("Expression contains unsupported values.")
