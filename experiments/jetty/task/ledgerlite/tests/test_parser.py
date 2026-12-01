import unittest
from datetime import date
from decimal import Decimal

from ledgerlite.parser import Transaction, read_transactions

CSV = """date,description,amount,category
2026-03-01,Salary,3000.00,income

2026-03-02,Corner Grocer,-54.20,
2026-03-05,"Coffee, large",-4.50,coffee
2026-03-09,Rent,"(1,200.00)",housing
"""


class ReadTransactions(unittest.TestCase):
    def test_reads_every_row_and_skips_blank_lines(self):
        rows = read_transactions(CSV)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], Transaction(date(2026, 3, 1), "Salary", Decimal("3000.00"), "income"))

    def test_missing_category_is_empty(self):
        self.assertEqual(read_transactions(CSV)[1].category, "")

    def test_quoted_field_keeps_its_comma(self):
        coffee = read_transactions(CSV)[2]
        self.assertEqual(coffee.description, "Coffee, large")
        self.assertEqual(coffee.amount, Decimal("-4.50"))

    def test_quoted_amount_in_parentheses(self):
        self.assertEqual(read_transactions(CSV)[3].amount, Decimal("-1200.00"))

    def test_header_case_and_column_order(self):
        rows = read_transactions("Amount,Date,Description\n-1.00,2026-01-31,Gum\n")
        self.assertEqual(rows, [Transaction(date(2026, 1, 31), "Gum", Decimal("-1.00"), "")])

    def test_empty_text(self):
        self.assertEqual(read_transactions(""), [])


if __name__ == "__main__":
    unittest.main()
