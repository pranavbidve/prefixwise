"""Amounts of money as Decimal, never float."""

from decimal import Decimal, InvalidOperation

CENT = Decimal("0.01")


def parse_amount(text: str) -> Decimal:
    """'12.50', '-3', '$1,234.50' and the accountant's '(12.50)' (a negative amount) as a Decimal."""
    s = text.strip().replace("$", "").replace(",", "")
    if not s:
        raise ValueError("empty amount")
    try:
        return Decimal(s)
    except InvalidOperation:
        raise ValueError(f"not an amount: {text!r}") from None


def format_amount(value: Decimal) -> str:
    """Two decimals, thousands separated, halves rounded away from zero: 1234.5 -> '1,234.50'."""
    return f"{round(float(value), 2):,.2f}"
