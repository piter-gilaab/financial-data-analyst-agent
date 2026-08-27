"""Deterministic Pandas tools for the financial dataset."""

from pathlib import Path
from typing import Any

import pandas as pd


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "financial_data.csv"
VALID_TRANSACTION_TYPES = {"Expense", "Revenue"}


def load_financial_data() -> pd.DataFrame:
    """Load the project dataset and parse its date column."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run notebooks/generate_dataset.ipynb first."
        )
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


def _transactions(transaction_type: str) -> pd.DataFrame:
    """Return a copy containing one validated transaction type."""
    if transaction_type not in VALID_TRANSACTION_TYPES:
        raise ValueError(f"transaction_type must be one of {sorted(VALID_TRANSACTION_TYPES)}")
    data = load_financial_data()
    return data.loc[data["transaction_type"] == transaction_type].copy()


def _money(value: float) -> float:
    """Round a numeric value to cents for JSON serialization."""
    return round(float(value), 2)


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer between 1 and 100")


def _group_amount(transaction_type: str, column: str) -> list[dict[str, Any]]:
    data = _transactions(transaction_type)
    grouped = (
        data.groupby(column, as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )
    grouped["amount"] = grouped["amount"].round(2)
    grouped["currency"] = "USD"
    return grouped.to_dict(orient="records")


def _filter_exact(data: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{column} must be a non-empty string")
    matches = data[column].str.casefold() == value.strip().casefold()
    if not matches.any():
        available = sorted(data[column].dropna().unique().tolist())
        raise ValueError(f"Unknown {column}: {value!r}. Available values: {available}")
    return data.loc[matches].copy()


def get_total_expenses() -> dict[str, Any]:
    """Return the total amount of all expense transactions."""
    return {"transaction_type": "Expense", "total": _money(_transactions("Expense")["amount"].sum()), "currency": "USD"}


def get_total_revenue() -> dict[str, Any]:
    """Return the total amount of all revenue transactions."""
    return {"transaction_type": "Revenue", "total": _money(_transactions("Revenue")["amount"].sum()), "currency": "USD"}


def get_net_result() -> dict[str, Any]:
    """Return revenue minus expenses for the complete dataset."""
    revenue = _transactions("Revenue")["amount"].sum()
    expenses = _transactions("Expense")["amount"].sum()
    return {"revenue": _money(revenue), "expenses": _money(expenses), "net_result": _money(revenue - expenses), "currency": "USD"}


def get_expenses_grouped_by_category() -> list[dict[str, Any]]:
    """Return total expenses for every category, highest first."""
    return _group_amount("Expense", "category")


def get_expenses_for_category(category: str) -> dict[str, Any]:
    """Return total expenses for a single category (case-insensitive)."""
    data = _filter_exact(_transactions("Expense"), "category", category)
    return {"category": str(data["category"].iloc[0]), "total_expenses": _money(data["amount"].sum()), "transaction_count": int(len(data)), "currency": "USD"}


def get_expenses_grouped_by_department() -> list[dict[str, Any]]:
    """Return total expenses for every department, highest first."""
    return _group_amount("Expense", "department")


def get_expenses_for_department(department: str) -> dict[str, Any]:
    """Return total expenses for a single department (case-insensitive)."""
    data = _filter_exact(_transactions("Expense"), "department", department)
    return {"department": str(data["department"].iloc[0]), "total_expenses": _money(data["amount"].sum()), "transaction_count": int(len(data)), "currency": "USD"}


def get_revenue_grouped_by_category() -> list[dict[str, Any]]:
    """Return total revenue for every category, highest first."""
    return _group_amount("Revenue", "category")


def get_top_expenses(limit: int = 5) -> list[dict[str, Any]]:
    """Return the largest individual expense transactions."""
    _validate_limit(limit)
    columns = ["transaction_id", "date", "description", "category", "department", "supplier", "amount", "status"]
    result = _transactions("Expense").nlargest(limit, "amount")[columns].copy()
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result["currency"] = "USD"
    return result.to_dict(orient="records")


def get_top_suppliers(limit: int = 5) -> list[dict[str, Any]]:
    """Return suppliers ranked by their total expense amount."""
    _validate_limit(limit)
    expenses = _transactions("Expense")
    result = (
        expenses.groupby("supplier", as_index=False)
        .agg(total_expenses=("amount", "sum"), transaction_count=("transaction_id", "count"))
        .sort_values("total_expenses", ascending=False)
        .head(limit)
    )
    result["total_expenses"] = result["total_expenses"].round(2)
    result["currency"] = "USD"
    return result.to_dict(orient="records")


def get_monthly_expenses() -> list[dict[str, Any]]:
    """Return expense totals by calendar month in chronological order."""
    return _monthly_amount("Expense")


def get_monthly_revenue() -> list[dict[str, Any]]:
    """Return revenue totals by calendar month in chronological order."""
    return _monthly_amount("Revenue")


def _monthly_amount(transaction_type: str) -> list[dict[str, Any]]:
    data = _transactions(transaction_type)
    data["month"] = data["date"].dt.to_period("M").astype(str)
    result = data.groupby("month", as_index=False)["amount"].sum().sort_values("month")
    result["amount"] = result["amount"].round(2)
    result["currency"] = "USD"
    return result.to_dict(orient="records")


def get_transactions_by_period(start_date: str, end_date: str) -> dict[str, Any]:
    """Return transactions and financial totals in an inclusive date range."""
    try:
        start = pd.to_datetime(start_date, format="%Y-%m-%d", errors="raise")
        end = pd.to_datetime(end_date, format="%Y-%m-%d", errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Dates must use the YYYY-MM-DD format") from exc
    if start > end:
        raise ValueError("start_date must be before or equal to end_date")

    data = load_financial_data()
    period = data.loc[data["date"].between(start, end)].copy()
    expenses = period.loc[period["transaction_type"] == "Expense", "amount"].sum()
    revenue = period.loc[period["transaction_type"] == "Revenue", "amount"].sum()
    return {"start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d"), "transaction_count": int(len(period)), "total_expenses": _money(expenses), "total_revenue": _money(revenue), "net_result": _money(revenue - expenses), "currency": "USD"}
