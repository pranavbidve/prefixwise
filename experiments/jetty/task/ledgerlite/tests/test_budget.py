import unittest
from datetime import date
from decimal import Decimal

from ledgerlite.budget import over_budget, remaining
from ledgerlite.parser import Transaction

TXNS = [
    Transaction(date(2026, 3, 2), "Grocer", Decimal("-120.00"), "food"),
    Transaction(date(2026, 3, 9), "Cinema", Decimal("-30.00"), "fun"),
    Transaction(date(2026, 3, 15), "Refund", Decimal("15.00"), "fun"),
    Transaction(date(2026, 4, 1), "Grocer", Decimal("-500.00"), "food"),
]
BUDGET = {"food": Decimal("100"), "fun": Decimal("50"), "travel": Decimal("200")}


class Budget(unittest.TestCase):
    def test_remaining_subtracts_spending(self):
        self.assertEqual(remaining(BUDGET, TXNS, "2026-03"),
                         {"food": Decimal("-20.00"), "fun": Decimal("20.00"), "travel": Decimal("200")})

    def test_over_budget(self):
        self.assertEqual(over_budget(BUDGET, TXNS, "2026-03"), ["food"])
        self.assertEqual(over_budget(BUDGET, TXNS, "2026-04"), ["food"])
        self.assertEqual(over_budget(BUDGET, TXNS, "2026-05"), [])


if __name__ == "__main__":
    unittest.main()
