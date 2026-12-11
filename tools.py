"""Plain-Python tools and OpenAI-compatible tool schemas for the agent."""

from __future__ import annotations

import ast
import json
import math
import operator
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DATA_PATH = Path(__file__).parent / "data" / "products.json"

# Allowed binary and unary operators for the safe AST calculator.
_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_MAX_EXPONENT = 1000


def _eval_ast_node(node: ast.AST) -> float | int:
    """Recursively evaluate a strictly allowlisted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id!r}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINARY_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent too large (max {_MAX_EXPONENT}).")
        return _BINARY_OPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _UNARY_OPS[op_type](_eval_ast_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
            raise ValueError("Only abs, round, and sqrt functions are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_eval_ast_node(arg) for arg in node.args]
        return _SAFE_FUNCTIONS[node.func.id](*args)

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression without using bare eval()."""
    if not expression or not expression.strip():
        return json.dumps({"error": "Expression cannot be empty."})
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast_node(tree)
        return json.dumps({"expression": expression.strip(), "result": result})
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return json.dumps({"expression": expression.strip(), "error": str(exc)})


def _load_products() -> list[dict[str, Any]]:
    """Load the product catalog from the local JSON file."""
    with DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def lookup_product(query: str) -> str:
    """Look up products by exact ID or case-insensitive substring on name/category."""
    products = _load_products()
    cleaned = query.strip().lower()
    if not cleaned:
        return json.dumps({"products": products})

    exact_id = [p for p in products if p["id"].lower() == cleaned]
    if exact_id:
        return json.dumps({"matches": exact_id})

    matches = [
        p
        for p in products
        if cleaned in p["name"].lower()
        or cleaned in p["category"].lower()
        or cleaned in p["id"].lower()
    ]
    if matches:
        return json.dumps({"matches": matches})

    available = [{"id": p["id"], "name": p["name"], "category": p["category"]} for p in products]
    return json.dumps(
        {
            "matches": [],
            "message": f"No product found matching '{query}'.",
            "available_products": available,
        }
    )


def get_current_datetime(timezone_name: str = "local") -> str:
    """Return the current date, time, day of week, and ISO timestamp."""
    tz_input = (timezone_name or "local").strip()
    if tz_input.lower() == "local":
        now = datetime.now().astimezone()
        tz_label = str(now.tzinfo)
    else:
        try:
            tz = ZoneInfo(tz_input)
        except ZoneInfoNotFoundError:
            return json.dumps({"error": f"Unknown IANA timezone: '{tz_input}'."})
        now = datetime.now(tz)
        tz_label = tz_input

    return json.dumps(
        {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "day_of_week": now.strftime("%A"),
            "timezone": tz_label,
            "iso": now.isoformat(timespec="seconds"),
        }
    )


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Safely evaluate a mathematical expression. Supports +, -, *, /, //, %, **, "
                "parentheses, constants (pi, e), and functions (abs, round, sqrt)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate, e.g. '(129.99 * 2) + 49.99'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_product",
            "description": (
                "Look up products in the store catalog by product ID (e.g. 'PROD-101'), "
                "product name, or category (e.g. 'Peripherals'). Pass an empty string to list all."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Product ID, name keyword, or category to search for.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": (
                "Get the current date, time, and day of the week. Defaults to the local timezone, "
                "or accepts an IANA timezone name such as 'UTC' or 'America/New_York'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone_name": {
                        "type": "string",
                        "description": "IANA timezone name (e.g. 'UTC', 'Europe/London') or 'local'.",
                    }
                },
                "required": [],
            },
        },
    },
]

_TOOL_DISPATCH = {
    "calculate": calculate,
    "lookup_product": lookup_product,
    "get_current_datetime": get_current_datetime,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """Execute a registered tool by name with keyword arguments and return JSON."""
    func = _TOOL_DISPATCH.get(name)
    if func is None:
        return json.dumps({"error": f"Unknown tool: '{name}'."})
    try:
        return func(**arguments)
    except TypeError as exc:
        return json.dumps({"error": f"Invalid arguments for '{name}': {exc}"})
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"Tool '{name}' failed: {exc}"})

