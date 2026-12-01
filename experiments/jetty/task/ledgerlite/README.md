# ledgerlite

A tiny personal ledger: read a CSV of transactions, tag them with categories, and total
them by month, by category and against a monthly budget. Standard library only.

- `ledgerlite/money.py`: amounts as `Decimal`, parsing and formatting
- `ledgerlite/parser.py`: CSV text to `Transaction` rows
- `ledgerlite/rules.py`: categories from `(pattern, category)` rules
- `ledgerlite/summary.py`: totals by month and category
- `ledgerlite/budget.py`: what is left of each budget

The docstrings say what each function should do, and the tests in `tests/` pin it down.

Run the tests from this folder with either runner:

```bash
python3 -m unittest discover -s tests -t .
python3 -m pytest -q
```
