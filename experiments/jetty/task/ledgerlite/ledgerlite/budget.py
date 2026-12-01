"""Monthly budgets per category."""

from decimal import Decimal

from .parser import Transaction
from .summary import category_totals


def remaining(budget: dict[str, Decimal], transactions: list[Transaction], month: str) -> dict[str, Decimal]:
    """What is left of each category's budget in the month (negative when it is overspent)."""
    spent = category_totals(transactions, month)
    return {category: limit + spent.get(category, Decimal(0)) for category, limit in budget.items()}


def over_budget(budget: dict[str, Decimal], transactions: list[Transaction], month: str) -> list[str]:
    """The categories overspent in the month, in name order."""
    return sorted(c for c, left in remaining(budget, transactions, month).items() if left < 0)
