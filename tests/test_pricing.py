"""Dollar costs: arithmetic pinned to hand-computed values; unknown rates stay None."""

import json

import pytest

from prefixwise.cli import main
from prefixwise.findings import findings, render
from prefixwise.pricing import PriceTable, breakdown
from prefixwise.proxy import PrefixwiseProxy

T = PriceTable.load()


def test_builtin_table_is_dated_and_sourced():
    assert T.as_of == "2026-12-07"
    official = {"anthropic": "platform.claude.com", "openai": "developers.openai.com", "gemini": "ai.google.dev"}
    # Vertex AI's rows for models the Gemini API has no price for: Google Cloud's page only
    vertex_only = {"publishers/google/models/gemini-3.7-flash", "publishers/google/models/gemini-3.5-flash"}
    for name, r in T.models.items():
        page = "cloud.google.com/vertex-ai" if name in vertex_only else official[r["provider"]]
        assert page in r["source"], name  # official pages only
        assert all(isinstance(r[k], (int, float)) for k in ("input", "output", "cache_read")), name


def test_anthropic_request_cost_by_hand():
    usage = {"input_tokens": 50, "cache_read_input_tokens": 1900, "cache_creation_input_tokens": 50,
             "cache_creation": {"ephemeral_5m_input_tokens": 50, "ephemeral_1h_input_tokens": 0},
             "output_tokens": 16}
    # Haiku 5.5: 50 x 0.10 + 1900 x 0.01 + 50 x 0.125 + 16 x 0.50 = 38.25 per 1M
    assert T.request_cost("claude-haiku-5-5", "anthropic", usage) == pytest.approx(38.25e-6)


def test_one_hour_writes_and_long_prompt_tier():
    usage = {"input_tokens": 10_000, "cache_read_input_tokens": 110_000, "cache_creation_input_tokens": 1_000,
             "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1_000},
             "output_tokens": 100}
    # 121,000-token prompt > 100,000: whole request at the long-prompt rates.
    expected = (10_000 * 0.50 + 110_000 * 0.05 + 1_000 * 1.00 + 100 * 2.50) / 1e6
    assert T.request_cost("claude-haiku-5-5", "anthropic", usage) == pytest.approx(expected)


def test_model_ids_match_snapshots_and_cloud_prefixes_but_not_other_models():
    assert T.rates_for("claude-haiku-5-5-20261007") is T.models["claude-haiku-5-5"]
    assert T.rates_for("global.anthropic.claude-sonnet-5-5-v1:0") is T.models["claude-sonnet-5-5"]
    assert T.rates_for("claude-sonnet-4-5@20250929") is T.models["claude-sonnet-4-5"]  # Google Cloud's id
    # a Claude id the table does not list is priced at the nearest version of its family, and said so
    assert T.resolve("claude-haiku-5")[0] == "claude-haiku-4-5" and T.resolve("claude-haiku-5")[2] is True
    assert T.rates_for("gpt-5.6") is None  # no family rule for OpenAI ids


def test_unknown_is_none_never_zero(tmp_path):
    assert T.request_cost("gpt-5.6", "openai", {"input_tokens": 100, "output_tokens": 1}) is None
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {"my-model": {"input": 1.0, "cache_read": 0.1, "output": 2.0}}}))
    t = PriceTable.load(str(path))
    usage = {"prompt_tokens": 1000, "completion_tokens": 10,
             "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 400}}
    assert t.request_cost("my-model", "openai", usage) is None  # writes present, no write rate
    path.write_text(json.dumps({"models": {"my-model": {"input": 1.0, "cache_read": 0.1, "output": 2.0,
                                                        "cache_write": "input"}}}))
    t = PriceTable.load(str(path))
    assert t.request_cost("my-model", "openai", usage) == pytest.approx((400 * 1.0 + 600 * 0.1 + 10 * 2.0) / 1e6)


def test_user_file_overrides_and_validates(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {"claude-haiku-5-5": {"input": 0.05, "cache_read": 0.005, "output": 0.25}}}))
    assert PriceTable.load(str(path)).rates_for("claude-haiku-5-5")["input"] == 0.05
    path.write_text(json.dumps({"models": {"x": {"input": -1}}}))
    with pytest.raises(ValueError):
        PriceTable.load(str(path))


def test_avoidable_cost_is_the_cache_discount_forgone():
    # Sonnet 5.5: 10,000 avoidable tokens x (2.00 - 0.10) = $0.019
    assert T.avoidable_cost("claude-sonnet-5-5", 10_000, 12_000) == pytest.approx(0.019)
    assert T.avoidable_cost("unknown-model", 10_000, 12_000) is None


def test_openai_breakdown_reads_responses_and_chat_shapes():
    b = breakdown("openai", {"input_tokens": 5881, "input_tokens_details": {"cache_write_tokens": 24,
                                                                           "cached_tokens": 5854},
                             "output_tokens": 16})  # live gpt-5.6-luna usage, 2026-11-06
    assert (b.uncached_input, b.cache_read, b.cache_write, b.output) == (3, 5854, 24, 16)


def test_proxy_records_cost_and_report_shows_dollars(tmp_path, capsys):
    path = str(tmp_path / "l.db")
    proxy = PrefixwiseProxy(ledger_path=path, mock=True)
    body = {"model": "claude-haiku-5-5", "session_id": "s", "messages": [{"role": "user", "content": "hi"}],
            "system": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}
    proxy.handle("anthropic", dict(body))
    _, entry = proxy.handle("anthropic", dict(body))
    assert entry.cost is not None and entry.cost > 0 and entry.price_as_of == T.as_of
    proxy.handle("openai", {"model": "gpt-5.6", "session_id": "o", "messages": []})  # unpriced
    main(["report", "--ledger", path])
    out = capsys.readouterr().out
    assert "Cost" in out and "2 of 3 requests priced" in out
    main(["report", "--ledger", path, "--json"])
    s = json.loads(capsys.readouterr().out)["summary"]
    assert s["priced_requests"] == 2 and s["cost_per_successful_task"] is None


def test_prices_command(capsys):
    assert main(["prices"]) == 0
    out = capsys.readouterr().out
    assert "claude-haiku-5-5" in out
    # a row with rates from the day after its end says so
    flash = next(line for line in out.splitlines() if line.startswith("gemini-3.8-flash "))
    assert "2026-12-31, then 1.5 / 0.15 / 7.5" in flash


def test_openai_prices_from_official_page():
    # Live gpt-5.6-luna usage (2026-11-06): 5881 input, 5854 cached, 24 written, 16 output.
    usage = {"input_tokens": 5881, "input_tokens_details": {"cache_write_tokens": 24, "cached_tokens": 5854},
             "output_tokens": 16}
    expected = (3 * 0.20 + 5854 * 0.02 + 24 * 0.25 + 16 * 1.20) / 1e6
    assert T.request_cost("gpt-5.6-luna", "openai", usage) == pytest.approx(expected)
    assert T.rates_for("gpt-5.6") is None  # no plain gpt-5.6 row on the page


def _dated(day) -> PriceTable:
    """The built-in table, priced as on `day`."""
    table = PriceTable.load("")
    table.today = day
    return table


# 10,000 prompt tokens, 6,000 of them read from the cache, and 1,000 output tokens
GEMINI_USAGE = {"promptTokenCount": 10_000, "cachedContentTokenCount": 6_000, "candidatesTokenCount": 1_000}


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-3.6-flash"])
def test_gemini_3_8_and_3_6_flash_are_priced_at_their_2027_rates_from_1_january(model):
    from datetime import date

    # Gemini API pricing page (read 2026-12-07), both models: $1.50 input, $0.15 cache read, $7.50 output from
    # 2027-01-01.
    # 4,000 x 1.50 + 6,000 x 0.15 + 1,000 x 7.50 = 14,400 per 1M
    table = _dated(date(2027, 1, 2))
    assert table.request_cost(model, "gemini", GEMINI_USAGE) == pytest.approx(0.0144)
    assert table.ended(model) is None and table.ended_rows() == {}


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-3.6-flash"])
def test_gemini_3_8_and_3_6_flash_keep_their_introductory_rates_through_2026_and_are_not_warned_of(capsys, model):
    from datetime import date

    # $0.75 input, $0.075 cache read, $3.75 output through 2026-12-31: 4,000 x 0.75 + 6,000 x 0.075 + 1,000 x 3.75
    # = 7,200 per 1M. Its rates go on from 1 January, so the end of the introductory price is not warned of.
    table = _dated(date(2026, 12, 30))
    assert table.request_cost(model, "gemini", GEMINI_USAGE) == pytest.approx(0.0072)
    assert table.expiring == {} and table.expired == {}
    assert model not in capsys.readouterr().err


def test_a_price_file_can_give_a_row_its_next_rates_and_a_bad_one_is_refused(tmp_path):
    from datetime import date

    path = tmp_path / "p.json"
    row = {"input": 1.0, "cache_read": 0.1, "output": 2.0, "valid_until": "2026-12-31"}
    path.write_text(json.dumps({"models": {"m": {**row, "next": {"valid_from": "2027-01-01", "input": 3.0,
                                                                 "cache_read": 0.3, "output": 6.0}}}}))
    table = PriceTable.load(str(path))
    assert table.rates_for("m", date(2026, 12, 31))["input"] == 1.0
    assert table.rates_for("m", date(2027, 1, 1))["input"] == 3.0
    for bad in ({"valid_from": "2027-01-02", "input": 3.0, "cache_read": 0.3, "output": 6.0},  # a gap
                {"input": 3.0, "cache_read": 0.3, "output": 6.0},  # no start
                {"valid_from": "20270101", "input": 3.0, "cache_read": 0.3, "output": 6.0},  # dashes, as priced_since
                {"valid_from": "2027-01-01", "input": -3.0, "cache_read": 0.3, "output": 6.0},
                "2027-01-01"):
        path.write_text(json.dumps({"models": {"m": {**row, "next": bad}}}))
        with pytest.raises(ValueError, match="m.next"):
            PriceTable.load(str(path))
    no_end = {k: v for k, v in row.items() if k != "valid_until"}
    path.write_text(json.dumps({"models": {"m": {**no_end, "next": {"valid_from": "2027-01-01", "input": 3.0,
                                                                    "cache_read": 0.3, "output": 6.0}}}}))
    with pytest.raises(ValueError, match="m.next"):
        PriceTable.load(str(path))
    # only rates (and their source and note) change at the switch: the row's own fields, and a second period,
    # are refused rather than silently replacing the row's provider, premiums, flags or start date
    start = {"valid_from": "2027-01-01", "input": 3.0, "cache_read": 0.3, "output": 6.0}
    for field_name, value in (("provider", "openai"), ("vertex_premium", 1.5), ("audio_input_unpriced", True),
                              ("priced_since", "2027-01-01"), ("valid_until", "2027-06-30"),
                              ("next", {**start, "valid_from": "2027-07-01"})):
        path.write_text(json.dumps({"models": {"m": {**row, "vertex_premium": 1.1,
                                                     "next": {**start, field_name: value}}}}))
        with pytest.raises(ValueError, match=f"m.next.*{field_name}"):
            PriceTable.load(str(path))
    # the built-in table passes the same checks
    from pathlib import Path

    import prefixwise
    PriceTable.load(str(Path(prefixwise.__file__).parent / "prices.json"))


def test_vertex_ai_prices_gemini_3_5_and_3_7_flash():
    from datetime import date

    # Vertex AI pricing page (read 2026-12-07), Standard tab. Gemini 3.5 Flash: $1.50 input, $0.15 cache read,
    # $9.00 output on the Global endpoint, 1.1x Non-global. 4,000 x 1.50 + 6,000 x 0.15 + 1,000 x 9.00 = 15,900 per 1M
    table = _dated(date(2027, 1, 2))
    flash_3_5 = "locations/global/publishers/google/models/gemini-3.5-flash"
    assert table.resolve(flash_3_5) == ("publishers/google/models/gemini-3.5-flash",
                                        table.models["publishers/google/models/gemini-3.5-flash"], False)
    assert table.request_cost(flash_3_5, "gemini", GEMINI_USAGE) == pytest.approx(0.0159)
    assert table.request_cost("locations/us-central1/publishers/google/models/gemini-3.5-flash", "gemini",
                              GEMINI_USAGE) == pytest.approx(0.01749)
    # Gemini 3.7 Flash: $0.75 / $0.075 / $3.75 through 2026-12-31, then $1.50 / $0.15 / $7.50
    flash_3_7 = "locations/global/publishers/google/models/gemini-3.7-flash"
    assert table.resolve(flash_3_7)[0] == "publishers/google/models/gemini-3.7-flash"
    assert table.request_cost(flash_3_7, "gemini", GEMINI_USAGE) == pytest.approx(0.0144)
    assert table.request_cost("locations/eu/publishers/google/models/gemini-3.7-flash", "gemini",
                              GEMINI_USAGE) == pytest.approx(0.01584)
    assert _dated(date(2026, 12, 30)).request_cost(flash_3_7, "gemini", GEMINI_USAGE) == pytest.approx(0.0072)
    # the Gemini API routes both to another model: its ids for them stay unpriced
    assert table.rates_for("gemini-3.5-flash") is None and table.rates_for("models/gemini-3.7-flash") is None


def test_gpt_5_6_sol_is_back_at_its_launch_price():
    """The promotion ended on 2026-11-30: from 2026-12-01 the row is the launch price, with no end date."""
    from datetime import date

    row = T.models["gpt-5.6-sol"]
    assert "valid_until" not in row
    assert (row["input"], row["output"], row["cache_read"]) == (5.0, 30.0, 0.5)
    assert T.rates_for("gpt-5.6-sol", today=date(2026, 12, 3)) is row


def test_matching_does_not_borrow_another_models_price():
    assert T.rates_for("gpt-5.6-sol-pro") is None
    assert T.rates_for("claude-sonnet-5-5-fast") is None
    assert T.rates_for("claude-sonnet-5-5-20261001") is T.models["claude-sonnet-5-5"]
    assert T.resolve("anthropic.claude-sonnet-4-6-v1:0")[0] == "claude-sonnet-4-6"  # (in-region on Bedrock: +10%)


def test_dated_snapshots_are_priced_as_their_model():
    """Anthropic's dated id is the model itself. OpenAI answers an alias under a dated snapshot id; snapshots
    of one alias have had different prices, so it is priced at the alias's rate and said to be approximate."""
    assert T.resolve("claude-haiku-4-5-20251001") == ("claude-haiku-4-5", T.models["claude-haiku-4-5"], False)
    assert T.resolve("gpt-5.6-terra-2026-10-15") == ("gpt-5.6-terra", T.models["gpt-5.6-terra"], True)
    assert T.resolve("openai/gpt-5.6-terra-2026-10-15")[0] == "gpt-5.6-terra"
    for other in ("gpt-5.6-terra-pro-2026-10-15",   # another model, still not borrowed
                  "gpt-5.6-terra-2026-10", "gpt-5.6-terra-0000-00-00", "gpt-5.6-terra-2026-13-01",  # not dates
                  "gpt-5.6-terra-latest"):
        assert T.rates_for(other) is None, other


def test_a_response_with_no_usage_has_no_cost():
    for provider, model, usage in (("openai", "gpt-5.6-terra", {}), ("anthropic", "claude-opus-5-5", {}),
                                   ("openai", "gpt-5.6-terra", {"prompt_tokens": 0, "completion_tokens": 0}),
                                   # no request has an empty prompt: output alone is not a usage report
                                   ("openai", "gpt-5.6-terra", {"prompt_tokens": 0, "completion_tokens": 7})):
        assert T.request_cost(model, provider, usage) is None, usage
    assert T.cost_fields("claude-opus-5-5", "anthropic", {})["cost"] is None
    # a prompt with no output (max_tokens 0, to warm a cache) is a real request
    assert T.request_cost("claude-opus-5-5", "anthropic", {"input_tokens": 1000, "output_tokens": 0}) == pytest.approx(0.004)


def _proxy_answering(model: str, usage: dict, path: str = ":memory:"):
    from prefixwise.proxy import PrefixwiseProxy

    proxy = PrefixwiseProxy(ledger_path=path, upstream_url="http://unused.invalid", api_key="k")
    reply = {"id": "chatcmpl-1", "usage": usage, **({"model": model} if model else {})}
    proxy._forward = lambda *a, **k: (200, dict(reply))
    return proxy


USAGE = {"prompt_tokens": 3000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 0}}
ASK = {"model": "gpt-5.6-luna", "messages": [{"role": "user", "content": "hi"}]}
SESSION = {"x-prefixwise-session-id": "s"}


def test_the_model_that_answered_is_priced_never_the_one_asked_for():
    """Behind a gateway's fallback routing another model can answer, at another price."""
    for answered in ("gpt-5.6-sol-pro", "llama-3.3-70b"):
        entry = _proxy_answering(answered, USAGE).handle("openai", dict(ASK), SESSION)[1]
        assert entry.cost is None and entry.avoidable_cost is None, answered
    entry = _proxy_answering("gpt-5.6-terra", USAGE).handle("openai", dict(ASK), SESSION)[1]
    assert entry.cost == pytest.approx(T.request_cost("gpt-5.6-terra", "openai", USAGE))   # Terra's rate, not Luna's


def test_no_usage_is_reported_as_no_usage_not_as_a_missing_price(tmp_path, capsys):
    path = str(tmp_path / "l.db")
    proxy = _proxy_answering("gpt-5.6-terra", {}, path)
    for _ in range(3):
        entry = proxy.handle("openai", {**ASK, "model": "gpt-5.6-terra"}, SESSION)[1]
    assert entry.cost is None and entry.avoidable_cost is None
    found = findings(proxy.ledger)
    assert found["unpriced_models"] == [] and found["no_usage_requests"] == 3
    text = render(found)
    assert "No cost for 3 requests whose responses reported no usage." in text and "Not priced" not in text
    assert main(["report", "--ledger", path, "--by", "model"]) == 0
    out = capsys.readouterr().out
    assert "no response reported usage" in out and "price table" not in out
    # mixed: the same model with one response that did report usage
    proxy._forward = lambda *a, **k: (200, {"id": "chatcmpl-2", "model": "gpt-5.6-terra", "usage": USAGE})
    assert proxy.handle("openai", {**ASK, "model": "gpt-5.6-terra"}, {"x-prefixwise-session-id": "t"})[1].cost > 0
    found = findings(proxy.ledger)
    assert found["no_usage_requests"] == 3 and found["unpriced_models"] == []
    assert "No cost for 3 requests" in render(found)


def test_price_file_dates_are_checked(tmp_path):
    path = tmp_path / "p.json"
    for bad in (20261126, "yesterday", ["2026-11-26"], "20261126"):
        path.write_text(json.dumps({"models": {"m": {"input": 1.0, "cache_read": 0.1, "output": 2.0,
                                                     "priced_since": bad}}}))
        with pytest.raises(ValueError, match="priced_since must be a date"):
            PriceTable.load(str(path))
    path.write_text(json.dumps({"models": {"m": {"input": 1.0, "cache_read": 0.1, "output": 2.0,
                                                 "priced_since": "2026-11-26"}}}))
    assert PriceTable.load(str(path)).rates_for("m")["priced_since"] == "2026-11-26"


def test_rows_priced_before_a_model_had_its_own_rates_are_named(tmp_path):
    """0.12.7 priced Fable 5.2 as Fable 5.1, 25% high, and said so. Those rows keep their stored cost;
    with 5.2's own row in the table the report must still say how they were priced."""
    from prefixwise.ledger import Ledger, LedgerEntry

    led = Ledger(str(tmp_path / "l.db"))
    row = dict(session_id="s", agent_id="a", provider="anthropic", model="claude-fable-5-2", cause="none",
               prompt_tokens=1_000_000, cached_tokens=0, avoidable_tokens=0, avoidable_cost=0.0)
    led.record(LedgerEntry(**row, cost=15.0, price_as_of="2026-11-09", request_id="old"))
    led.record(LedgerEntry(**row, cost=12.0, price_as_of="2026-11-26", request_id="new"))
    found = findings(led)
    assert found["priced_at_an_earlier_rate"] == [("claude-fable-5-2", 1, "2026-11-26")]
    assert "1 request on claude-fable-5-2 (recorded before the table of 2026-11-26)" in render(found)


def test_fable_and_mythos_5_2_have_their_own_rows():
    """Read from Anthropic's pricing page on 2026-11-26: $8 in, $40 out, reads at 0.025x input."""
    for model in ("claude-fable-5-2", "claude-mythos-5-2"):
        key, rates, approximate = T.resolve(model)
        assert key == model and approximate is False
        assert (rates["input"], rates["cache_write_5m"], rates["cache_write_1h"], rates["cache_read"],
                rates["output"]) == (8.0, 10.0, 16.0, 0.2, 40.0)
    usage = {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 100_000,
             "cache_creation_input_tokens": 2000, "cache_creation": {"ephemeral_1h_input_tokens": 2000}}
    assert T.request_cost("claude-fable-5-2", "anthropic", usage) == pytest.approx(
        (1000 * 8 + 100_000 * 0.2 + 2000 * 16 + 100 * 40) / 1e6)


def test_google_cloud_ids_are_priced():
    """Google Cloud names Claude claude-sonnet-4-5@20250929 (or @default): the date after an @."""
    for model, row in (("claude-sonnet-4-5@20250929", "claude-sonnet-4-5"), ("claude-opus-4-1@20250805", "claude-opus-4-1"),
                       ("claude-haiku-5-5@default", "claude-haiku-5-5"),
                       ("publishers/anthropic/models/claude-opus-5-5@default", "claude-opus-5-5")):
        assert T.resolve(model)[:2] == (row, T.models[row]) and T.resolve(model)[2] is False, model
    assert T.resolve("claude-sonnet-4-9@20270101")[0] == "claude-sonnet-4-6"  # an unlisted version: nearest in family
    assert T.rates_for("claude-sonnet-4-5@beta") is None  # not a date: not matched


def test_bedrock_regional_endpoints_cost_ten_percent_more_from_claude_4_5():
    """AWS price list (2026-11-23): a geographic profile or an in-region call is 1.1x the global
    endpoint for Claude 4.5 and later, on every rate; older models have one price."""
    from prefixwise.pricing import bedrock_regional
    base = T.models["claude-sonnet-4-5"]
    for model in ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
                  "jp.anthropic.claude-sonnet-4-5-20250929-v1:0", "anthropic.claude-sonnet-4-5-20250929-v1:0",
                  "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-5-20250929-v1:0",
                  "arn:aws:bedrock:us-east-1:111122223333:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                  "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"):
        r = T.rates_for(model)
        assert bedrock_regional(model), model
        for k in ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h"):
            assert r[k] == pytest.approx(base[k] * 1.1), (model, k)
    for model in ("global.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5", "claude-sonnet-4-5@20250929",
                  "arn:aws:bedrock:us-east-1:111122223333:inference-profile/global.anthropic.claude-sonnet-4-5-20250929-v1:0"):
        assert T.rates_for(model) is base, model
    # no premium before 4.5
    assert T.rates_for("us.anthropic.claude-opus-4-1-20250805-v1:0") is T.models["claude-opus-4-1"]
    # the long-prompt tier is scaled too, and the table's own row is untouched
    haiku = T.rates_for("us.anthropic.claude-haiku-5-5")
    assert haiku["long_prompt"]["input"] == pytest.approx(T.models["claude-haiku-5-5"]["long_prompt"]["input"] * 1.1)
    assert T.models["claude-haiku-5-5"]["input"] == 0.1
    # and the cost of a request
    usage = {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    assert T.request_cost("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "anthropic", usage) == pytest.approx(
        T.request_cost("claude-sonnet-4-5", "anthropic", usage) * 1.1)


def test_a_price_file_can_set_or_clear_the_premium_and_a_bad_one_is_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {"claude-sonnet-4-5": {**T.models["claude-sonnet-4-5"], "regional_premium": None}}}))
    t = PriceTable.load(str(path))
    assert t.rates_for("us.anthropic.claude-sonnet-4-5-20250929-v1:0")["input"] == T.models["claude-sonnet-4-5"]["input"]
    for bad in (0.5, True, "1.1"):
        path.write_text(json.dumps({"models": {"m": {"input": 1, "output": 2, "regional_premium": bad}}}))
        with pytest.raises(ValueError, match="regional_premium"):
            PriceTable.load(str(path))


# -- what an independent review found ---------------------------------------------------------------

PREMIUM = {"claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5", "claude-opus-4-6", "claude-sonnet-4-6",
           "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-fable-5-1",
           "claude-fable-5-2", "claude-mythos-5", "claude-mythos-5-1", "claude-mythos-5-2", "claude-opus-5-5",
           "claude-sonnet-5-5", "claude-haiku-5-5"}


def test_exactly_the_rows_aws_prices_higher_off_the_global_endpoint_carry_the_premiums():
    """From the AWS price list (2026-11-23): every Claude 4.5-and-later model is 1.1x regional and
    1.2x GovCloud; Opus 4.1, Opus 4 and Sonnet 4 have one price."""
    have = {k for k, r in T.models.items() if r.get("regional_premium")}
    assert have == PREMIUM
    assert all(T.models[k]["regional_premium"] == 1.1 and T.models[k]["govcloud_premium"] == 1.2 for k in PREMIUM)
    for k in ("claude-opus-4-1", "claude-opus-4", "claude-sonnet-4"):
        assert not T.models[k].get("regional_premium") and not T.models[k].get("govcloud_premium"), k


def test_an_older_model_priced_at_a_newer_row_does_not_take_its_premium():
    # Sonnet 4 has its own row now: one price everywhere
    assert T.rates_for("us.anthropic.claude-sonnet-4-20250514-v1:0")["input"] == 3.0
    # an unlisted older version priced at a newer row keeps that row's own price
    newer = PriceTable(models={"claude-haiku-5-5": T.models["claude-haiku-5-5"]}, as_of="x", sources=["t"])
    assert newer.resolve("us.anthropic.claude-haiku-4-5")[0] == "claude-haiku-5-5"
    assert newer.rates_for("us.anthropic.claude-haiku-4-5")["input"] == T.models["claude-haiku-5-5"]["input"]
    # an unlisted newer version priced at an older row with the premium takes it
    assert T.rates_for("us.anthropic.claude-sonnet-4-9")["input"] == pytest.approx(T.models["claude-sonnet-4-6"]["input"] * 1.1)


def test_govcloud_and_unknown_prefixes():
    from prefixwise.pricing import bedrock_endpoint
    base = T.models["claude-sonnet-4-5"]["input"]
    for model in ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0",
                  "arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/anthropic.claude-sonnet-4-5-20250929-v1:0"):
        assert bedrock_endpoint(model) == "govcloud" and T.rates_for(model)["input"] == pytest.approx(base * 1.2), model
    assert bedrock_endpoint("my.anthropic.claude-sonnet-4-5") is None
    assert T.rates_for("my.anthropic.claude-sonnet-4-5")["input"] == base
    for prefix in ("us", "eu", "apac", "jp", "au", "ca"):
        assert bedrock_endpoint(f"{prefix}.anthropic.claude-sonnet-4-5") == "regional", prefix
    # Google Cloud's @ form is for Claude ids only
    assert T.rates_for("gpt-5.6-sol@20261107") is None


def test_a_bedrock_answer_is_priced_on_the_endpoint_that_was_called():
    """invoke_model's answer names the model only (claude-sonnet-4-5-20250929): the price must still
    be the regional one when a regional endpoint was called."""
    from prefixwise.pricing import priced_as
    assert priced_as("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929") == \
        "us.anthropic.claude-sonnet-4-5-20250929"
    assert priced_as("global.anthropic.claude-opus-5-5", "claude-opus-5-5") == "global.anthropic.claude-opus-5-5"
    assert priced_as("claude-opus-5-5", "claude-opus-5-5-20261001") == "claude-opus-5-5-20261001"  # Anthropic's API
    assert priced_as("gpt-5.6-sol", "gpt-5.6-sol-2026-11-07") == "gpt-5.6-sol-2026-11-07"
    assert priced_as("us.anthropic.claude-sonnet-4-5", None) == "us.anthropic.claude-sonnet-4-5"
    assert priced_as("us.anthropic.claude-sonnet-4-5", "us.anthropic.claude-haiku-4-5") == "us.anthropic.claude-haiku-4-5"
    gov = priced_as("arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/anthropic.claude-haiku-4-5", "claude-haiku-4-5")
    assert T.rates_for(gov)["input"] == pytest.approx(T.models["claude-haiku-4-5"]["input"] * 1.2)


def test_a_regional_invoke_model_call_is_stored_at_the_regional_price():
    boto3 = pytest.importorskip("boto3")
    import io

    from botocore.response import StreamingBody
    from botocore.stub import Stubber

    import prefixwise
    from prefixwise.sdk import Recorder

    answer = {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929", "content": [],
              "stop_reason": "end_turn", "usage": {"input_tokens": 1000, "output_tokens": 100}}
    request = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    costs = {}
    for model in ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "global.anthropic.claude-sonnet-4-5-20250929-v1:0"):
        rec = Recorder(":memory:")
        c = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b")
        data = json.dumps(answer).encode()
        with Stubber(c) as stub:
            stub.add_response("invoke_model", {"body": StreamingBody(io.BytesIO(data), len(data)),
                                               "contentType": "application/json"})
            prefixwise.wrap(c, recorder=rec)
            c.invoke_model(modelId=model, body=json.dumps(request))
        with rec.ledger.reader() as conn:
            costs[model.split(".")[0]] = conn.execute("SELECT cost FROM entries").fetchone()[0]
    assert costs["us"] == pytest.approx(costs["global"] * 1.1)


def test_openai_gpt6_family_and_the_long_context_tier():
    """OpenAI's pricing page (read 2026-11-29), standard speed: short context up to 272K input
    tokens, long context above, every rate higher there."""
    want = {"gpt-6.2-astra": (8.0, 40.0, 0.40, 10.0), "gpt-6.2-sol": (2.0, 10.0, 0.10, 2.5),
            "gpt-6-astra": (10.0, 50.0, 1.0, 12.5), "gpt-6.1-sol": (2.0, 10.0, 0.10, 2.5),
            "gpt-6.1-terra": (1.0, 5.0, 0.05, 1.25), "gpt-6-luna": (0.10, 0.50, 0.01, 0.125),
            "gpt-6-sol": (2.0, 10.0, 0.20, 2.5)}
    for model, (inp, out, read, write) in want.items():
        r = T.rates_for(model)
        assert (r["input"], r["output"], r["cache_read"], r["cache_write"]) == (inp, out, read, write), model
        assert r["provider"] == "openai" and "developers.openai.com" in r["source"]
    # the long-context tier: above 272,000 prompt tokens, every rate changes
    usage = {"prompt_tokens": 300_000, "completion_tokens": 1_000, "prompt_tokens_details": {"cached_tokens": 200_000}}
    expected = (100_000 * 4.0 + 200_000 * 0.20 + 1_000 * 15.0) / 1e6
    assert T.request_cost("gpt-6.2-sol", "openai", usage) == pytest.approx(expected)
    short = {"prompt_tokens": 272_000, "completion_tokens": 1_000, "prompt_tokens_details": {"cached_tokens": 200_000}}
    assert T.request_cost("gpt-6.2-sol", "openai", short) == pytest.approx((72_000 * 2.0 + 200_000 * 0.10 + 1_000 * 10.0) / 1e6)
    # GPT-5.6 has the tier too now (it was priced at the short-context rate above 272K)
    assert T.models["gpt-5.6-terra"]["long_prompt"] == {"above_prompt_tokens": 272000, "input": 4.0, "cache_read": 0.4,
                                                        "cache_write": 5.0, "cache_write_12h": 10.0, "output": 18.0}
    # one model is not another's dated snapshot: gpt-6-sol and gpt-6.1-sol are separate rows
    assert T.resolve("gpt-6-sol")[0] == "gpt-6-sol" and T.resolve("gpt-6.1-sol")[0] == "gpt-6.1-sol"


# OpenAI's Standard table (developers.openai.com/api/docs/pricing, read 2026-11-29): short context
# input, output, cached input, 30m write, 12h write; then the same five for long context (>272K).
OPENAI_STANDARD = {
    "gpt-6.2-astra": (8.0, 40.0, 0.4, 10.0, 20.0, 16.0, 60.0, 0.8, 20.0, 40.0),
    "gpt-6.2-sol": (2.0, 10.0, 0.1, 2.5, 5.0, 4.0, 15.0, 0.2, 5.0, 10.0),
    "gpt-6-astra": (10.0, 50.0, 1.0, 12.5, 25.0, 20.0, 75.0, 2.0, 25.0, 50.0),
    "gpt-6.1-sol": (2.0, 10.0, 0.1, 2.5, 5.0, 4.0, 15.0, 0.2, 5.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0, 0.05, 1.25, 2.5, 2.0, 7.5, 0.1, 2.5, 5.0),
    "gpt-6-luna": (0.1, 0.5, 0.01, 0.125, 0.25, 0.2, 0.75, 0.02, 0.25, 0.5),
    "gpt-6-sol": (2.0, 10.0, 0.2, 2.5, 5.0, 4.0, 15.0, 0.4, 5.0, 10.0),
    "gpt-5.6-sol": (5.0, 30.0, 0.5, 6.25, 12.5, 10.0, 45.0, 1.0, 12.5, 25.0),
    "gpt-5.6-terra": (2.0, 12.0, 0.2, 2.5, 5.0, 4.0, 18.0, 0.4, 5.0, 10.0),
    "gpt-5.6-luna": (0.2, 1.2, 0.02, 0.25, 0.5, 0.4, 1.8, 0.04, 0.5, 1.0),
}


@pytest.mark.parametrize("model", sorted(OPENAI_STANDARD))
def test_every_openai_rate_is_the_page_s(model):
    si, so, sc, s30, s12, li, lo, lc, l30, l12 = OPENAI_STANDARD[model]
    r = T.models[model]
    assert (r["input"], r["output"], r["cache_read"], r["cache_write"], r["cache_write_12h"]) == (si, so, sc, s30, s12)
    lp = r["long_prompt"]
    assert lp["above_prompt_tokens"] == 272000
    assert (lp["input"], lp["output"], lp["cache_read"], lp["cache_write"], lp["cache_write_12h"]) == (li, lo, lc, l30, l12)


def test_claude_through_an_openai_compatible_gateway_prices_its_writes_at_the_5_minute_rate():
    # #244: OpenRouter reports a Claude request's cache writes as one count (prompt_tokens_details.
    # cache_write_tokens), without their TTL. Claude's row has no single write rate: the count is priced at
    # cache_write_5m, Anthropic's default TTL, instead of leaving the request unpriced. Usage from a live
    # Jetty run (opencode on anthropic/claude-haiku-5.5 through OpenRouter), turn 3.
    usage = {"prompt_tokens": 54221, "completion_tokens": 158,
             "prompt_tokens_details": {"cached_tokens": 53607, "cache_write_tokens": 612}}
    r = T.models["claude-haiku-5-5"]
    by_hand = (2 * r["input"] + 53607 * r["cache_read"] + 612 * r["cache_write_5m"] + 158 * r["output"]) / 1e6
    assert T.request_cost("claude-haiku-5-5", "openai", usage) == pytest.approx(by_hand)
    parts = T.request_cost_parts("claude-haiku-5-5", "openai", usage)
    assert parts["cache_write"] == pytest.approx(612 * r["cache_write_5m"] / 1e6)
    # above 100K prompt tokens, the long-prompt tier's 5-minute write rate
    long = {"prompt_tokens": 117000, "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 116787, "cache_write_tokens": 211}}
    lp = r["long_prompt"]
    assert T.request_cost("claude-haiku-5-5", "openai", long) == pytest.approx(
        (2 * lp["input"] + 116787 * lp["cache_read"] + 211 * lp["cache_write_5m"] + 10 * lp["output"]) / 1e6)
    # the write surcharge and the paid rate behind an avoidable cost use the same rate
    assert T.write_surcharge("claude-haiku-5-5", 54221, cache_write=612) == pytest.approx(
        612 * (r["cache_write_5m"] - r["input"]) / 1e6)
    # avoidable cost: at the rate this request paid for what it did not read (2 uncached, 612 written at 5m)
    paid = (2 * r["input"] + 612 * r["cache_write_5m"]) / 614
    assert T.avoidable_cost("claude-haiku-5-5", 612, 54221, provider="openai", usage=usage) == pytest.approx(
        round(612 * (paid - r["cache_read"]) / 1e6, 8))
    # an expiry's cost: the written tokens at the 5-minute write rate, the rest at input, each above a read
    assert T.missed_cost("claude-haiku-5-5", 1000, 54221, provider="openai", usage=usage) == pytest.approx(
        round((612 * (r["cache_write_5m"] - r["cache_read"]) + 388 * (r["input"] - r["cache_read"])) / 1e6, 8))


def test_a_single_write_rate_wins_over_the_5_minute_fallback(tmp_path):
    path = tmp_path / "p.json"
    usage = {"prompt_tokens": 1000, "completion_tokens": 0,
             "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 400}}
    path.write_text(json.dumps({"models": {"m": {"input": 1.0, "cache_read": 0.1, "output": 2.0,
                                                 "cache_write": 3.0, "cache_write_5m": 9.0}}}))
    assert PriceTable.load(str(path)).request_cost("m", "openai", usage) == pytest.approx((400 * 3.0 + 600 * 0.1) / 1e6)
    path.write_text(json.dumps({"models": {"m": {"input": 1.0, "cache_read": 0.1, "output": 2.0,
                                                 "cache_write_5m": 9.0}}}))
    assert PriceTable.load(str(path)).request_cost("m", "openai", usage) == pytest.approx((400 * 9.0 + 600 * 0.1) / 1e6)


# -- OpenRouter's dotted Claude ids (#248) -----------------------------------------------------------


@pytest.mark.parametrize("dotted,row", [("anthropic/claude-haiku-5.5", "claude-haiku-5-5"),
                                        ("anthropic/claude-opus-5.5", "claude-opus-5-5"),
                                        ("anthropic/claude-sonnet-4.5", "claude-sonnet-4-5"),
                                        ("anthropic/claude-opus-4.1", "claude-opus-4-1")])
def test_openrouter_dotted_claude_id_is_its_dashed_row(dotted, row):
    assert T.resolve(dotted) == (row, T.models[row], False)
    assert T.row_of(dotted)[0] == row
    usage = {"prompt_tokens": 3000, "completion_tokens": 20,
             "prompt_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 500}}
    assert T.request_cost(dotted, "openai", usage) == pytest.approx(T.request_cost(row, "openai", usage))
    assert T.request_cost(dotted, "openai", usage) is not None


@pytest.mark.parametrize("model", ["google/claude-haiku-5.5", "claude-haiku-5.5", "anthropic/claude-haiku-5.5:beta",
                                   "anthropic/claude-haiku-9.9", "openrouter/anthropic/claude-haiku-5.5"])
def test_other_dotted_ids_are_not_read_as_claude_rows(model):
    """Only the anthropic/ prefix with a version the table has: no family approximation either."""
    assert T.resolve(model)[0] is None and T.row_of(model)[0] is None


def test_an_azure_claude_answer_named_the_openrouter_way_keeps_its_zone_premium():
    """A Foundry deployment declared as claude-haiku-5-5@us whose response names anthropic/claude-haiku-5.5:
    priced as that row, with the US Data Zone premium (review of #267)."""
    from prefixwise.pricing import priced_as
    priced = priced_as("d", "anthropic/claude-haiku-5.5", azure_zone_of="us", azure_model="claude-haiku-5-5",
                       prices=T, provider="anthropic")
    assert T.rates_for(priced) == T.rates_for("azure/us/claude-haiku-5-5")
    assert T.rates_for(priced)["input"] == pytest.approx(T.models["claude-haiku-5-5"]["input"] * 1.1)


def _table_with(tmp_path, rows: dict, today=None) -> PriceTable:
    """The built-in table plus `rows` (a price file), its date pinned to `today`."""
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": rows}))
    table = PriceTable.load(str(path))
    table.today = today
    return table


def _row(until: str) -> dict:
    return {"input": 1.0, "cache_read": 0.1, "output": 2.0, "valid_until": until}


def test_an_ended_rate_is_warned_of_once_per_model_per_process(tmp_path, capsys):
    """A row past its valid_until still leaves the cost a dash, and says why, once per model per process:
    the model, the end date and the fix."""
    from datetime import date

    usage = {"prompt_tokens": 1000, "completion_tokens": 10}
    table = _table_with(tmp_path, {"expiry-test-ended": _row("2026-11-30")}, today=date(2026, 12, 1))
    for _ in range(3):
        assert table.request_cost("expiry-test-ended", "openai", usage) is None
    assert table.expired == {"expiry-test-ended": "2026-11-30"}
    err = capsys.readouterr().err
    assert err.count("expiry-test-ended") == 1
    assert "2026-11-30" in err and "update prefixwise or pass --prices" in err
    # another table in the same process: recorded there too, not warned of again
    again = _table_with(tmp_path, {"expiry-test-ended": _row("2026-11-30")}, today=date(2026, 12, 1))
    assert again.rates_for("expiry-test-ended") is None and again.expired == {"expiry-test-ended": "2026-11-30"}
    assert capsys.readouterr().err == ""
    # nothing is said of an end more than 14 days away
    far = _table_with(tmp_path, {"expiry-test-far": _row("2026-12-31")}, today=date(2026, 12, 16))
    assert far.rates_for("expiry-test-far") is not None
    assert far.expired == {} and far.expiring == {} and capsys.readouterr().err == ""


def test_a_rate_ending_within_14_days_is_still_priced_and_warned_of_early(tmp_path, capsys):
    from datetime import date

    usage = {"prompt_tokens": 1000, "completion_tokens": 10}
    rows = {"expiry-test-soon": _row("2026-12-31")}
    for today in (date(2026, 12, 17), date(2026, 12, 31)):  # 14 days before its end, and its last day
        table = _table_with(tmp_path, rows, today=today)
        # 1000 x 1.0 + 10 x 2.0 per 1M
        assert table.request_cost("expiry-test-soon", "openai", usage) == pytest.approx(1020e-6)
        assert table.expiring == {"expiry-test-soon": "2026-12-31"} and table.expired == {}
    err = capsys.readouterr().err
    assert err.count("expiry-test-soon") == 1  # once per process
    assert "2026-12-31" in err and "update prefixwise or pass --prices" in err
    # once it has ended, that is a warning of its own
    ended = _table_with(tmp_path, rows, today=date(2027, 1, 1))
    assert ended.rates_for("expiry-test-soon") is None and ended.expired == {"expiry-test-soon": "2026-12-31"}
    assert capsys.readouterr().err.count("expiry-test-soon") == 1


def test_looking_up_a_row_on_another_date_records_nothing(tmp_path, capsys):
    """row_of and an explicit date ask about the table, not about a request priced now."""
    from datetime import date

    table = _table_with(tmp_path, {"expiry-test-lookup": _row("2026-11-30")}, today=date(2026, 12, 1))
    assert table.row_of("expiry-test-lookup")[0] == "expiry-test-lookup"
    assert table.rates_for("expiry-test-lookup", today=date(2027, 1, 1)) is None
    assert table.expired == {} and capsys.readouterr().err == ""
