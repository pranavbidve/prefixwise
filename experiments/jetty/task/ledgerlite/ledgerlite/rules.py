"""Tag transactions with a category from (pattern, category) rules.

A rule matches when its pattern appears anywhere in the description, ignoring case.
Rules are tried in order and the first match wins.
"""

from dataclasses import replace

from .parser import Transaction

DEFAULT = "uncategorized"


def categorize(description: str, rules: list[tuple[str, str]], default: str = DEFAULT) -> str:
    found = default
    for pattern, category in rules:
        if pattern in description:
            found = category
    return found


def apply_rules(transactions: list[Transaction], rules: list[tuple[str, str]]) -> list[Transaction]:
    """A new list: transactions without a category get one from the rules; the rest keep theirs."""
    return [t if t.category else replace(t, category=categorize(t.description, rules)) for t in transactions]
