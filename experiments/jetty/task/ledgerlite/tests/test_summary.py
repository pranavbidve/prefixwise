import unittest
from datetime import date
from decimal import Decimal

from ledgerlite.parser import Transaction
from ledgerlite.summary import category_totals, month_key, monthly_totals, top_categories


def t(day, amount, category="", month=3):
    return Transaction(date(2026, month, day), "x", Decimal(amount), category)


TXNS = [
    t(1, "3000", "income"), t(2, "-50", "food"), t(3, "-20", "coffee"), t(4, "-30", "food"),
    t(5, "-80", "fun"), t(6, "-80", "books"), t(7, "-5"),
    t(2, "-100", "food", month=4), t(3, "500", "income", month=4),
]


class Summary(unittest.TestCase):
    def test_month_key_is_zero_padded(self):
        self.assertEqual(month_key(date(2026, 3, 9)), "2026-03")
        self.assertEqual(month_key(date(2026, 11, 1)), "2026-11")

    def test_monthly_totals_are_net(self):
        self.assertEqual(monthly_totals(TXNS), {"2026-03": Decimal("2735"), "2026-04": Decimal("400")})

    def test_category_totals_count_only_spending(self):
        march = category_totals(TXNS, "2026-03")
        self.assertEqual(march["food"], Decimal("80"))
        self.assertEqual(march["uncategorized"], Decimal("5"))
        self.assertNotIn("income", march)

    def test_category_totals_for_all_months(self):
        self.assertEqual(category_totals(TXNS)["food"], Decimal("180"))

    def test_top_categories_most_first_ties_by_name(self):
        self.assertEqual(top_categories(TXNS, 3, "2026-03"),
                         [("books", Decimal("80")), ("food", Decimal("80")), ("fun", Decimal("80"))])
        self.assertEqual(top_categories(TXNS, 1), [("food", Decimal("180"))])


if __name__ == "__main__":
    unittest.main()
