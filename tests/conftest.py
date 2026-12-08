"""Keeps tests/ importable from any working directory (tests share helpers, e.g. test_details)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import os

import pytest

# No setting of the developer's shell reaches the tests: a PREFIXWISE_HMAC_KEY would key every hash
# they compare with bare ones, a PREFIXWISE_PRICES file would change every dollar. Tests that want a
# setting pass it or set the variable themselves.
# (PREFIXWISE_TEST_* are the suite's own: CI points the record-log tests at its Redis with one.)
for _name in [n for n in os.environ if n.startswith("PREFIXWISE_") and not n.startswith("PREFIXWISE_TEST_")]:
    del os.environ[_name]


def pytest_collection_modifyitems(config, items):
    """Soak tests (marker `soak`, about a minute each) run only when asked for: `-m soak`, or
    PREFIXWISE_TEST_SOAK=1. The default suite skips them."""
    if os.environ.get("PREFIXWISE_TEST_SOAK") or "soak" in (config.getoption("markexpr") or "").replace("not soak", ""):
        return
    skip = pytest.mark.skip(reason="soak test: opt in with -m soak or PREFIXWISE_TEST_SOAK=1")
    for item in items:
        if "soak" in item.keywords:
            item.add_marker(skip)
