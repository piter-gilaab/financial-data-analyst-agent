"""Tool-calling loop for the Financial Data Analyst Agent."""

import json
import os
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from src.financial_tools import (
    get_expenses_for_category,
    get_expenses_for_department,
    get_expenses_grouped_by_category,
    get_expenses_grouped_by_department,
    get_monthly_expenses,
    get_monthly_revenue,
    get_net_result,
    get_revenue_grouped_by_category,
    get_top_expenses,
    get_top_suppliers,
    get_total_expenses,
    get_total_revenue,
    get_transactions_by_period,
)
from src.prompts import SYSTEM_PROMPT


DEFAULT_MODEL = "Qwen/Qwen3-32B"
MAX_TOOL_ROUNDS = 4

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "get_total_expenses": get_total_expenses,
    "get_total_revenue": get_total_revenue,
    "get_net_result": get_net_result,
    "get_expenses_grouped_by_category": get_expenses_grouped_by_category,
    "get_expenses_for_category": get_expenses_for_category,
    "get_expenses_grouped_by_department": get_expenses_grouped_by_department,
    "get_expenses_for_department": get_expenses_for_department,
    "get_revenue_grouped_by_category": get_revenue_grouped_by_category,
    "get_top_expenses": get_top_expenses,
    "get_top_suppliers": get_top_suppliers,
    "get_monthly_expenses": get_monthly_expenses,
    "get_monthly_revenue": get_monthly_revenue,
    "get_transactions_by_period": get_transactions_by_period,
}

NO_PARAMETERS = {"type": "object", "properties": {}, "additionalProperties": False}

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "get_total_expenses", "description": "Calculate total expenses across the entire dataset.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_total_revenue", "description": "Calculate total revenue across the entire dataset.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_net_result", "description": "Calculate revenue, expenses, and net result (revenue minus expenses) for the complete dataset.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_expenses_grouped_by_category", "description": "Group all expenses by category and rank categories by total amount. Use for comparisons or to find the highest expense category.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_expenses_for_category", "description": "Calculate expense total and transaction count for one specific category.", "parameters": {"type": "object", "properties": {"category": {"type": "string", "description": "Expense category name, such as Software, Payroll, or Travel."}}, "required": ["category"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_expenses_grouped_by_department", "description": "Group all expenses by department and rank departments by total amount. Use for comparisons between departments.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_expenses_for_department", "description": "Calculate expense total and transaction count for one specific department.", "parameters": {"type": "object", "properties": {"department": {"type": "string", "description": "Department name, such as Finance, Technology, or Sales."}}, "required": ["department"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_revenue_grouped_by_category", "description": "Group all revenue by category and rank categories by total amount.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_top_expenses", "description": "Return the largest individual expense transactions, ordered by amount.", "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 5, "description": "Number of expense transactions to return."}}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_top_suppliers", "description": "Rank suppliers by their aggregated expense amount.", "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 5, "description": "Number of suppliers to return."}}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_monthly_expenses", "description": "Calculate expense totals for every calendar month to analyze expense trends over time.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_monthly_revenue", "description": "Calculate revenue totals for every calendar month to analyze revenue trends over time.", "parameters": NO_PARAMETERS}},
    {"type": "function", "function": {"name": "get_transactions_by_period", "description": "Calculate expense, revenue, net result, and transaction count within an inclusive date range.", "parameters": {"type": "object", "properties": {"start_date": {"type": "string", "description": "Inclusive start date in YYYY-MM-DD format."}, "end_date": {"type": "string", "description": "Inclusive end date in YYYY-MM-DD format."}}, "required": ["start_date", "end_date"], "additionalProperties": False}}},
]


def _execute_tool(name: str, arguments: str | dict[str, Any] | None) -> dict[str, Any]:
    """Safely execute a registered tool and return a result envelope."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"ok": False, "error": f"Unknown tool: {name}"}
    try:
        parsed_arguments = json.loads(arguments or "{}") if isinstance(arguments, str) else (arguments or {})
        if not isinstance(parsed_arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        return {"ok": True, "result": function(**parsed_arguments)}
    except (TypeError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc)}


def ask_agent(question: str) -> str:
    """Answer a natural-language financial question through the tool-calling loop."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not configured. Copy .env.example to .env and add your token.")

    client = InferenceClient(api_key=token)
    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            response = client.chat_completion(
                model=DEFAULT_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=700,
                temperature=0.1,
            )
            message = response.choices[0].message
            tool_calls = message.tool_calls or []
            if not tool_calls:
                if message.content:
                    return message.content.strip()
                raise RuntimeError("The model returned neither text nor a tool call.")

            messages.append(message)
            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                tool_result = _execute_tool(tool_name, tool_call.function.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )
        raise RuntimeError("The model exceeded the maximum number of tool-calling rounds.")
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Hugging Face Inference API error: {exc}") from exc
