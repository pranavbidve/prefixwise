"""Totals by month and by category."""

from collections import defaultdict
from datetime import date
from decimal import Decimal

from .parser import Transaction
from .rules import DEFAULT


def month_key(d: date) -> str:
    """'YYYY-MM', so keys sort in time order."""
    return f"{d.year}-{d.month}"


def monthly_totals(transactions: list[Transaction]) -> dict[str, Decimal]:
    """Net amount per month: money received minus money spent."""
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for t in transactions:
        totals[month_key(t.date)] += t.amount
    return dict(totals)


def category_totals(transactions: list[Transaction], month: str | None = None) -> dict[str, Decimal]:
    """Money spent per category, as positive amounts. Money received is not spending."""
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for t in transactions:
        if t.amount < 0 and (month is None or month_key(t.date) == month):
            totals[t.category or DEFAULT] += -t.amount
    return dict(totals)


def top_categories(transactions: list[Transaction], n: int = 3,
                   month: str | None = None) -> list[tuple[str, Decimal]]:
    """The n categories with the most spending, most first; a tie goes in name order."""
    totals = category_totals(transactions, month)
    return sorted(totals.items(), key=lambda kv: kv[1])[:n]
