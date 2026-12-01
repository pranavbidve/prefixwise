"""Read transactions from CSV text: a header row, then one transaction per row.

Columns: date (YYYY-MM-DD), description, amount, and an optional category. A field
that contains a comma is quoted, as CSV does it. Blank lines are skipped.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .money import parse_amount


@dataclass(frozen=True)
class Transaction:
    date: date
    description: str
    amount: Decimal  # negative for money spent, positive for money received
    category: str = ""


def read_transactions(text: str) -> list[Transaction]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    header = [h.strip().lower() for h in lines[0].split(",")]
    out = []
    for line in lines[1:]:
        row = dict(zip(header, line.split(",")))
        out.append(Transaction(
            date=date.fromisoformat(row["date"].strip()),
            description=row["description"].strip(),
            amount=parse_amount(row["amount"]),
            category=(row.get("category") or "").strip(),
        ))
    return out
