"""A dollar line that is always there, and a result one can paste.

A Claude id the table does not list is priced at the nearest version of its family and the report
says so; a model no rule prices is named as unpriced instead of a silent dash. `report --share`
prints a short block of counts and dollars, with no prompt text to leak."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from prefixwise.findings import findings, render, render_share
from prefixwise.pricing import PriceTable
from test_details import a_usage, body, proxy


def test_a_claude_point_release_is_priced_at_the_nearest_known_version():
    t = PriceTable.load(None)
    assert t.resolve("claude-opus-4-8") == ("claude-opus-4-8", t.models["claude-opus-4-8"], False)
    key, rates, approx = t.resolve("claude-opus-4-9")  # not listed: the newest opus at or below 4.9
    assert (key, approx) == ("claude-opus-4-8", True) and rates["input"] == 5.0
    assert t.resolve("claude-sonnet-5-2")[0] == "claude-sonnet-5"
    assert t.resolve("claude-haiku-6")[0] == "claude-haiku-5-5"  # nothing at or below: the nearest above
    assert t.resolve("claude-haiku-4-5")[2] is False  # listed exactly now
    assert t.resolve("us.anthropic.claude-opus-4-8-v1:0") == ("claude-opus-4-8", t.models["claude-opus-4-8"], False)
    assert t.resolve("gpt-5.6") == (None, None, False)  # no family rule for OpenAI ids: unpriced, said so
    assert t.resolve("some-llama")[1] is None
    # a dated snapshot on a major-only id is not a minor version: Opus 4 (20250514) is its own row now
    key, rates, approx = t.resolve("claude-opus-4-20250514")
    assert (key, approx) == ("claude-opus-4", False) and rates["input"] == 15.0
    assert t.resolve("claude-opus-4-9-fast")[1] is None
    # every current Claude model on the pricing page is in the table
    for m in ("claude-opus-5", "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-5",
              "claude-sonnet-5", "claude-sonnet-4-5", "claude-haiku-4-5", "claude-fable-5", "claude-mythos-5-1"):
        assert m in t.models, m


def test_the_report_names_approximate_and_unpriced_models():
    p = proxy([a_usage(write5=8_000), a_usage(write5=8_000)])
    p.handle("anthropic", body([{"role": "user", "content": "hi"}], model="claude-opus-4-9"), {"x-prefixwise-session-id": "a"})
    p.handle("anthropic", body([{"role": "user", "content": "hi"}], model="claude-newthing-7"), {"x-prefixwise-session-id": "b"})
    f = findings(p.ledger)
    assert f["approximate_prices"] == [("claude-opus-4-9", "claude-opus-4-8")]
    assert f["unpriced_models"] == ["claude-newthing-7"]
    text = render(f)
    assert "Priced at a related model's rate: claude-opus-4-9 as claude-opus-4-8" in text
    assert "Not priced: claude-newthing-7" in text and "1 of 2 requests priced" in text
    share = render_share(f)
    assert "pricing: 1 of 2 requests priced; priced at a related model's rate: claude-opus-4-9 as claude-opus-4-8; not priced: claude-newthing-7" in share


def test_the_report_lists_the_expired_price_rows_used(tmp_path, capsys):
    """A dash in the cost column with the reason beside it: the row, the date it ended and the fix."""
    from datetime import date

    from prefixwise.cli import main
    from prefixwise.ledger import Ledger, LedgerEntry

    path = tmp_path / "l.db"
    led = Ledger(str(path))
    row = dict(session_id="s", agent_id="a", provider="openai", cause="none", prompt_tokens=1000, cached_tokens=0,
               avoidable_tokens=0)
    led.record(LedgerEntry(**row, model="expiry-test-report", cost=None, avoidable_cost=None, request_id="r1"))
    led.record(LedgerEntry(**row, model="expiry-test-later", cost=None, avoidable_cost=None, request_id="r2"))
    led.record(LedgerEntry(**row, model="gpt-5.6-luna", cost=0.001, avoidable_cost=0.0, request_id="r3"))
    prices = tmp_path / "p.json"
    rate = {"input": 1.0, "cache_read": 0.1, "output": 2.0}
    prices.write_text(json.dumps({"models": {"expiry-test-report": {**rate, "valid_until": "2020-01-01"},
                                             "expiry-test-later": {**rate, "valid_until": "2026-12-31"}}}))
    table = PriceTable.load(str(prices))
    table.today = date(2026, 12, 7)
    f = findings(led, prices=table)
    assert f["expired_prices"] == [("expiry-test-report", "2020-01-01")]  # not the one that has not ended
    assert ("Price ended: expiry-test-report on 2020-01-01 (its requests since are not priced: update prefixwise "
            "or pass --prices FILE).") in render(f)
    assert main(["report", "--ledger", str(path), "--prices", str(prices)]) == 0
    assert "Price ended: expiry-test-report on 2020-01-01" in capsys.readouterr().out



def test_an_ended_row_is_listed_only_when_a_request_used_it_after_it_ended(tmp_path):
    """Found by review: "Price ended" names the rows a request in the window was recorded on after their
    end date (not every model whose row has ended since), says so once (not also "Not priced ... the
    price table now has a row for it"), and the share block carries it too."""
    from datetime import date, datetime, timezone

    from prefixwise.ledger import Ledger, LedgerEntry

    def at(day):
        return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()

    led = Ledger(str(tmp_path / "l.db"))
    row = dict(session_id="s", agent_id="a", provider="openai", cause="none", prompt_tokens=1000, cached_tokens=0,
               avoidable_tokens=0)
    led.record(LedgerEntry(**row, model="ended-used", cost=None, avoidable_cost=None, request_id="r1"),
               at=at("2026-12-05T12:00:00"))  # after its row ended: not priced
    led.record(LedgerEntry(**row, model="ended-unused", cost=0.001, avoidable_cost=0.0, request_id="r2"),
               at=at("2026-11-20T12:00:00"))  # only before its row ended: priced, nothing to say
    led.record(LedgerEntry(**row, model="ended-unused", cost=0.001, avoidable_cost=0.0, request_id="r3"),
               at=at("2026-11-30T23:00:00"))  # its last day still had the rate
    prices = tmp_path / "p.json"
    rate = {"input": 1.0, "cache_read": 0.1, "output": 2.0, "valid_until": "2026-11-30"}
    prices.write_text(json.dumps({"models": {"ended-used": rate, "ended-unused": rate}}))
    table = PriceTable.load(str(prices))
    table.today = date(2026, 12, 7)
    f = findings(led, prices=table)
    assert f["expired_prices"] == [("ended-used", "2026-11-30")]
    text = render(f)
    assert "Price ended: ended-used on 2026-11-30" in text
    assert "Not priced: ended-used" not in text and "ended-unused" not in text
    share = render_share(f)
    assert "price ended: ended-used on 2026-11-30" in share and "not priced: ended-used" not in share

@pytest.fixture
def local_zone(monkeypatch):
    """Set the host's time zone (TZ) for the test, and put it back after."""
    import time

    def set_zone(zone):
        monkeypatch.setenv("TZ", zone)
        time.tzset()
    yield set_zone
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("zone,instant,after_the_switch", [
    ("America/Los_Angeles", "2027-01-01T07:30:00", True),  # 2026-12-31 23:30 local: already 1 January in UTC
    ("Pacific/Kiritimati", "2026-12-31T23:30:00", False),  # 2027-01-01 13:30 local: still 31 December in UTC
])
def test_rates_switch_at_midnight_utc_in_pricing_and_in_the_report(tmp_path, local_zone, zone, instant,
                                                                   after_the_switch):
    """valid_until and next are UTC dates, as the report reads them: a request priced at the old rate is never
    reported as recorded after the row ended, nor an unpriced one as before, whatever the host's time zone."""
    from datetime import datetime, timezone

    from prefixwise.ledger import Ledger, LedgerEntry

    local_zone(zone)
    at = datetime.fromisoformat(instant).replace(tzinfo=timezone.utc).timestamp()
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"models": {"ends-at-2026": {"input": 1.0, "cache_read": 0.1, "output": 2.0,
                                                              "valid_until": "2026-12-31"}}}))
    table = PriceTable.load(str(prices))
    table.clock = lambda: at
    # Gemini 3.8 Flash: 10,000 prompt tokens, 6,000 read, 1,000 output: 14,400 per 1M at the 2027 rates, 7,200 before
    gemini = {"promptTokenCount": 10_000, "cachedContentTokenCount": 6_000, "candidatesTokenCount": 1_000}
    assert table.request_cost("gemini-3.8-flash", "gemini", gemini) == pytest.approx(
        0.0144 if after_the_switch else 0.0072)
    cost = table.request_cost("ends-at-2026", "openai", {"prompt_tokens": 1000, "completion_tokens": 10})
    assert (cost is None) is after_the_switch
    led = Ledger(str(tmp_path / "l.db"))
    led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", cause="none", prompt_tokens=1000,
                           cached_tokens=0, avoidable_tokens=0, model="ends-at-2026", cost=cost,
                           avoidable_cost=None if cost is None else 0.0, request_id="r1"), at=at)
    reported = ("ends-at-2026", "2026-12-31") in findings(led, prices=table)["expired_prices"]
    assert reported is after_the_switch


def test_share_block_has_the_numbers_and_no_text():
    # Each turn that misses writes its prefix again, as Anthropic does for a marked prompt. (A marked
    # turn that reports 0 written and 0 read is one whose markers were not honoured: the turn after
    # it is then `unknown`, which is another line of the block; tests/test_classifier_verdicts.py.)
    p = proxy([a_usage(write5=8_000), a_usage(write5=8_000), a_usage(write5=8_000)])
    secret = "zqx-never-shown"
    msgs = [{"role": "user", "content": f"please {secret}"}]
    p.handle("anthropic", body(msgs, model="claude-opus-4-8"), {"x-prefixwise-session-id": "s"})
    for i in range(2):  # tool order drifts: waste
        b = body(msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": f"t{i}"}], model="claude-opus-4-8")
        b["tools"] = list(reversed(b["tools"])) if i == 0 else b["tools"]
        p.handle("anthropic", b, {"x-prefixwise-session-id": "s"})
    out = render_share(findings(p.ledger), "7d")
    assert out.startswith("prefixwise (7d)") and "3 requests" in out and "$" in out
    assert "top cause:" in out and "fix:" in out and "pip install prefixwise" in out
    assert secret not in out and "please" not in out
    assert len(out.splitlines()) <= 8


def test_cli_report_share(tmp_path):
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PATH": "/usr/bin:/bin"}
    ledger = tmp_path / "l.db"
    agent = tmp_path / "agent.py"
    agent.write_text("import json, os, urllib.request\n"
                     "base = os.environ['OPENAI_BASE_URL']\n"
                     "for i in range(2):\n"
                     "    body = {'model': 'gpt-5.6-luna', 'messages': [{'role': 'system', 'content': 'x ' * 50}, {'role': 'user', 'content': 'hi'}]}\n"
                     "    req = urllib.request.Request(base + '/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', 'Authorization': 'Bearer u'})\n"
                     "    urllib.request.urlopen(req).read()\n")
    run = subprocess.run([sys.executable, "-m", "prefixwise", "run", "--mock", "--ledger", str(ledger), "--", sys.executable, str(agent)],
                         capture_output=True, text=True, env=env, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    share = subprocess.run([sys.executable, "-m", "prefixwise", "report", "--ledger", str(ledger), "--share"],
                           capture_output=True, text=True, env=env, cwd=tmp_path)
    assert share.returncode == 0, share.stderr
    assert share.stdout.startswith("prefixwise\n2 requests") and "github.com/tejachavali/prefixwise" in share.stdout
