import unittest
from datetime import date
from decimal import Decimal

from ledgerlite.parser import Transaction
from ledgerlite.rules import apply_rules, categorize

RULES = [("uber eats", "food"), ("uber", "transport"), ("starbucks", "coffee")]


class Categorize(unittest.TestCase):
    def test_ignores_case(self):
        self.assertEqual(categorize("STARBUCKS #1234", RULES), "coffee")

    def test_first_matching_rule_wins(self):
        self.assertEqual(categorize("Uber Eats order 55", RULES), "food")
        self.assertEqual(categorize("Uber trip", RULES), "transport")

    def test_default_when_nothing_matches(self):
        self.assertEqual(categorize("Hardware store", RULES), "uncategorized")
        self.assertEqual(categorize("Hardware store", RULES, default="other"), "other")


class ApplyRules(unittest.TestCase):
    def test_keeps_an_existing_category(self):
        t = [Transaction(date(2026, 3, 1), "Uber trip", Decimal("-9.00"), "work"),
             Transaction(date(2026, 3, 2), "uber trip", Decimal("-7.00"))]
        out = apply_rules(t, RULES)
        self.assertEqual([x.category for x in out], ["work", "transport"])
        self.assertEqual(t[1].category, "")  # the input list is not changed


if __name__ == "__main__":
    unittest.main()
