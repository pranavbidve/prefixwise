import unittest
from decimal import Decimal

from ledgerlite.money import format_amount, parse_amount


class ParseAmount(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(parse_amount("12.50"), Decimal("12.50"))
        self.assertEqual(parse_amount(" -3 "), Decimal("-3"))

    def test_symbol_and_thousands(self):
        self.assertEqual(parse_amount("$1,234.50"), Decimal("1234.50"))

    def test_parentheses_mean_negative(self):
        self.assertEqual(parse_amount("(12.50)"), Decimal("-12.50"))
        self.assertEqual(parse_amount("($1,000.00)"), Decimal("-1000.00"))

    def test_rejects_text(self):
        with self.assertRaises(ValueError):
            parse_amount("twelve")
        with self.assertRaises(ValueError):
            parse_amount("  ")


class FormatAmount(unittest.TestCase):
    def test_thousands_and_two_decimals(self):
        self.assertEqual(format_amount(Decimal("1234.5")), "1,234.50")
        self.assertEqual(format_amount(Decimal("-1234.5")), "-1,234.50")
        self.assertEqual(format_amount(Decimal("1000000")), "1,000,000.00")

    def test_halves_round_away_from_zero(self):
        self.assertEqual(format_amount(Decimal("2.675")), "2.68")
        self.assertEqual(format_amount(Decimal("0.125")), "0.13")
        self.assertEqual(format_amount(Decimal("-0.125")), "-0.13")


if __name__ == "__main__":
    unittest.main()
