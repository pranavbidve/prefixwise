"""OpenAI cache writes (#205): the LiteLLM callback kept them, and a 12-hour write is priced at its rate.

Two examples from the issue, recomputed here from prices.json (USD per 1M tokens, the >272K tier):

1. gpt-6.2-sol, >272K: input 4.00, cached input 0.20, 30-minute write 5.00, output 15.00. A 300,000-token
   prompt: 100,000 read, 50,000 written, 150,000 uncached; 1,000 out.
     right: 150,000 x 4.00 + 100,000 x 0.20 + 50,000 x 5.00 + 1,000 x 15.00
          = 0.600 + 0.020 + 0.250 + 0.015 = $0.885
     the LiteLLM callback dropped the write count, so the 50,000 were uncached input:
            200,000 x 4.00 + 100,000 x 0.20 + 1,000 x 15.00 = 0.800 + 0.020 + 0.015 = $0.835

2. gpt-6-sol, >272K: input 4.00, cached input 0.40, 30-minute write 5.00, 12-hour write 10.00, output
   15.00. A 300,000-token prompt: 140,000 read, 50,000 written (30,000 for 12 hours, 20,000 for 30
   minutes), 110,000 uncached; 1,800 out.
     right: 110,000 x 4.00 + 140,000 x 0.40 + 20,000 x 5.00 + 30,000 x 10.00 + 1,800 x 15.00
          = 0.440 + 0.056 + 0.100 + 0.300 + 0.027 = $0.923
     all 50,000 at the 30-minute rate:
            0.440 + 0.056 + 50,000 x 5.00 (0.250) + 0.027 = $0.773

Where the 12-hour split is: OpenAI's Responses API usage, input_tokens_details.cache_write_tokens_details
.ttl_12h_tokens (and .ttl_30m_tokens), as the openai SDK (3.46) types it. Its Chat Completions usage has
prompt_tokens_details.cache_write_tokens and no split. LiteLLM (1.108 and 1.111) puts the write count in
prompt_tokens_details.cache_write_tokens (and its mirror cache_creation_tokens) on both routes, and keeps a
chat completion's cache_write_tokens_details if one is sent. When it converts the Responses API's usage to
its own, 1.108 drops the split, and 1.111 passes it on as prompt_tokens_details.cache_creation_token_details
(ephemeral_30m_input_tokens, ephemeral_12h_input_tokens).
"""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prefixwise.collector import Collector
from prefixwise.gateway_import import read_log, replay
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable, breakdown
from prefixwise.proxy import PrefixwiseHTTPServer, PrefixwiseProxy, make_handler
from prefixwise.records import TurnRecord

T = PriceTable.load("")
SYSTEM = "You are careful. " * 300

# Example 1: gpt-6.2-sol, 300,000 prompt tokens, 100,000 read, 50,000 written, 1,000 out.
WRITES_MODEL = "gpt-6.2-sol"
WRITES_RIGHT = (150_000 * 4.00 + 100_000 * 0.20 + 50_000 * 5.00 + 1_000 * 15.00) / 1e6
WRITES_WRONG = (200_000 * 4.00 + 100_000 * 0.20 + 1_000 * 15.00) / 1e6
CHAT_WRITES = {"prompt_tokens": 300_000, "completion_tokens": 1_000, "total_tokens": 301_000,
               "prompt_tokens_details": {"cached_tokens": 100_000, "cache_write_tokens": 50_000}}
RESP_WRITES = {"input_tokens": 300_000, "output_tokens": 1_000, "total_tokens": 301_000,
               "input_tokens_details": {"cached_tokens": 100_000, "cache_write_tokens": 50_000},
               "output_tokens_details": {"reasoning_tokens": 0}}

# Example 2: gpt-6-sol, 300,000 prompt tokens, 140,000 read, 50,000 written (30,000 for 12 hours), 1,800 out.
TTL_MODEL = "gpt-6-sol"
TTL_RIGHT = (110_000 * 4.00 + 140_000 * 0.40 + 20_000 * 5.00 + 30_000 * 10.00 + 1_800 * 15.00) / 1e6
TTL_WRONG = (110_000 * 4.00 + 140_000 * 0.40 + 50_000 * 5.00 + 1_800 * 15.00) / 1e6
SPLIT = {"ttl_30m_tokens": 20_000, "ttl_12h_tokens": 30_000}
RESP_12H = {"input_tokens": 300_000, "output_tokens": 1_800, "total_tokens": 301_800,
            "input_tokens_details": {"cached_tokens": 140_000, "cache_write_tokens": 50_000,
                                     "cache_write_tokens_details": SPLIT},
            "output_tokens_details": {"reasoning_tokens": 0}}
CHAT_12H = {"prompt_tokens": 300_000, "completion_tokens": 1_800, "total_tokens": 301_800,
            "prompt_tokens_details": {"cached_tokens": 140_000, "cache_write_tokens": 50_000,
                                      "cache_write_tokens_details": SPLIT}}


def test_the_examples_are_the_issue_s_figures():
    assert (round(WRITES_RIGHT, 3), round(WRITES_WRONG, 3)) == (0.885, 0.835)
    assert (round(TTL_RIGHT, 3), round(TTL_WRONG, 3)) == (0.923, 0.773)
    # and the rates they use are the table's
    lp = T.models[WRITES_MODEL]["long_prompt"]
    assert (lp["above_prompt_tokens"], lp["input"], lp["cache_read"], lp["cache_write"], lp["output"]) == \
        (272_000, 4.0, 0.2, 5.0, 15.0)
    lp = T.models[TTL_MODEL]["long_prompt"]
    assert (lp["input"], lp["cache_read"], lp["cache_write"], lp["cache_write_12h"], lp["output"]) == \
        (4.0, 0.4, 5.0, 10.0, 15.0)


# -- pricing -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("usage", [RESP_12H, CHAT_12H], ids=["responses", "chat"])
def test_a_12_hour_write_is_priced_at_the_12_hour_rate(usage):
    b = breakdown("openai", usage)
    assert (b.uncached_input, b.cache_read, b.cache_write, b.cache_write_12h, b.output) == \
        (110_000, 140_000, 20_000, 30_000, 1_800)
    assert b.prompt == 300_000
    assert T.request_cost(TTL_MODEL, "openai", usage) == pytest.approx(TTL_RIGHT)
    fields = T.cost_fields(TTL_MODEL, "openai", usage)
    # the report's parts: the write part is 20,000 x 5.00 + 30,000 x 10.00
    assert fields["cost_cache_write"] == pytest.approx((20_000 * 5.00 + 30_000 * 10.00) / 1e6)
    assert fields["cost_input"] == pytest.approx(110_000 * 4.00 / 1e6)
    assert fields["cost_cache_read"] == pytest.approx(140_000 * 0.40 / 1e6)
    assert fields["cost_output"] == pytest.approx(1_800 * 15.00 / 1e6)
    assert fields["cost"] == pytest.approx(TTL_RIGHT)


def test_below_272k_the_short_context_12_hour_rate_applies():
    # gpt-6-sol, short context: input 2.00, cached 0.20, 30-minute write 2.50, 12-hour write 5.00, output 10.00
    usage = {"input_tokens": 100_000, "output_tokens": 500,
             "input_tokens_details": {"cached_tokens": 40_000, "cache_write_tokens": 50_000,
                                      "cache_write_tokens_details": SPLIT}}
    expected = (10_000 * 2.00 + 40_000 * 0.20 + 20_000 * 2.50 + 30_000 * 5.00 + 500 * 10.00) / 1e6
    assert T.request_cost(TTL_MODEL, "openai", usage) == pytest.approx(expected)


def test_without_a_12_hour_split_writes_are_priced_as_before():
    # no cache_write_tokens_details: all 50,000 at the 30-minute rate, as before
    plain = {"input_tokens": 300_000, "output_tokens": 1_800,
             "input_tokens_details": {"cached_tokens": 140_000, "cache_write_tokens": 50_000}}
    assert T.request_cost(TTL_MODEL, "openai", plain) == pytest.approx(TTL_WRONG)
    b = breakdown("openai", plain)
    assert (b.cache_write, b.cache_write_12h) == (50_000, 0)
    # a split that wrote nothing for 12 hours: the same
    zero = json.loads(json.dumps(plain))
    zero["input_tokens_details"]["cache_write_tokens_details"] = {"ttl_30m_tokens": 50_000, "ttl_12h_tokens": 0}
    assert T.request_cost(TTL_MODEL, "openai", zero) == pytest.approx(TTL_WRONG)
    # a null split (the SDK's Optional field, dumped): the same
    null = json.loads(json.dumps(plain))
    null["input_tokens_details"]["cache_write_tokens_details"] = None
    assert T.request_cost(TTL_MODEL, "openai", null) == pytest.approx(TTL_WRONG)
    # Anthropic's usage is untouched
    claude = {"input_tokens": 1000, "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 2000,
              "output_tokens": 100}
    assert breakdown("anthropic", claude).cache_write_12h == 0


def test_a_12_hour_count_above_the_writes_reported_is_capped_at_them():
    # a split that does not add up: never more 12-hour writes than writes, and never a negative 30-minute count
    odd = json.loads(json.dumps(RESP_12H))
    odd["input_tokens_details"]["cache_write_tokens_details"] = {"ttl_30m_tokens": 0, "ttl_12h_tokens": 80_000}
    b = breakdown("openai", odd)
    assert (b.cache_write, b.cache_write_12h, b.writes, b.prompt) == (0, 50_000, 50_000, 300_000)
    assert T.request_cost(TTL_MODEL, "openai", odd) == \
        pytest.approx((110_000 * 4.00 + 140_000 * 0.40 + 50_000 * 10.00 + 1_800 * 15.00) / 1e6)


def test_a_price_row_without_a_12_hour_rate_prices_12_hour_writes_at_the_30_minute_rate(tmp_path):
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"my-gpt": {"provider": "openai", "input": 2.0, "cache_read": 0.2,
                                                        "cache_write": 2.5, "output": 10.0}}}))
    table = PriceTable.load(str(prices))
    usage = {"input_tokens": 100_000, "output_tokens": 500,
             "input_tokens_details": {"cached_tokens": 40_000, "cache_write_tokens": 50_000,
                                      "cache_write_tokens_details": SPLIT}}
    expected = (10_000 * 2.00 + 40_000 * 0.20 + 50_000 * 2.50 + 500 * 10.00) / 1e6
    assert table.request_cost("my-gpt", "openai", usage) == pytest.approx(expected)


def test_a_price_file_s_12_hour_rate_is_checked_like_the_others(tmp_path):
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"my-gpt": {"input": 2.0, "cache_read": 0.2, "cache_write": 2.5,
                                                        "cache_write_12h": -1, "output": 10.0}}}))
    with pytest.raises(ValueError, match="cache_write_12h must be a non-negative number"):
        PriceTable.load(str(prices))
    # and inside the long-prompt tier, with every other rate there
    for field, bad in (("cache_write_12h", "oops"), ("cache_write", -2), ("input", "4.0")):
        prices.write_text(json.dumps({"models": {"my-gpt": {
            "input": 2.0, "cache_read": 0.2, "cache_write": 2.5, "output": 10.0,
            "long_prompt": {"above_prompt_tokens": 272_000, "input": 4.0, "cache_read": 0.4, "cache_write": 5.0,
                            "output": 15.0, field: bad}}}}))
        with pytest.raises(ValueError, match=rf"my-gpt\.long_prompt\.{field} must be a non-negative number"):
            PriceTable.load(str(prices))


def test_a_12_hour_rate_of_input_is_accepted_as_the_30_minute_one_is(tmp_path):
    # "input": writes billed at the input rate, an explicit choice, on either write rate and in either tier
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"my-gpt": {
        "input": 2.0, "cache_read": 0.2, "cache_write": "input", "cache_write_12h": "input", "output": 10.0,
        "long_prompt": {"above_prompt_tokens": 272_000, "input": 4.0, "cache_read": 0.4, "cache_write": "input",
                        "cache_write_12h": "input", "output": 15.0}}}}))
    table = PriceTable.load(str(prices))
    short = {"input_tokens": 100_000, "output_tokens": 500,
             "input_tokens_details": {"cached_tokens": 40_000, "cache_write_tokens": 50_000,
                                      "cache_write_tokens_details": SPLIT}}
    # every write at the input rate: 60,000 x 2.00 + 40,000 x 0.20 + 500 x 10.00
    assert table.request_cost("my-gpt", "openai", short) == pytest.approx((60_000 * 2.00 + 40_000 * 0.20 + 500 * 10.00) / 1e6)
    assert table.request_cost("my-gpt", "openai", RESP_12H) == \
        pytest.approx((160_000 * 4.00 + 140_000 * 0.40 + 1_800 * 15.00) / 1e6)


def test_input_is_accepted_for_every_write_rate_in_either_tier(tmp_path):
    # A price file that loaded before this change (a long tier with an Anthropic write rate of "input") still loads,
    # and "input" prices those writes as a number equal to the input rate would.
    def load(write):
        prices = tmp_path / "prices.json"
        prices.write_text(json.dumps({"models": {"my-claude": {
            "input": 3.0, "cache_read": 0.3, "cache_write_5m": write(3.0), "cache_write_1h": write(3.0), "output": 15.0,
            "long_prompt": {"above_prompt_tokens": 200_000, "input": 6.0, "cache_read": 0.6,
                            "cache_write_5m": write(6.0), "cache_write_1h": write(6.0), "output": 22.5}}}}))
        return PriceTable.load(str(prices))
    usage = {"input_tokens": 1_000, "cache_read_input_tokens": 2_000, "cache_creation_input_tokens": 3_000,
             "cache_creation": {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 2_000},
             "output_tokens": 100}
    as_input, as_number = load(lambda r: "input"), load(lambda r: r)
    assert as_input.request_cost("my-claude", "anthropic", usage) == \
        pytest.approx(as_number.request_cost("my-claude", "anthropic", usage))
    assert as_input.request_cost("my-claude", "anthropic", usage) is not None
    # and only a write rate may be "input"
    for field in ("input", "output", "cache_read"):
        for tier in (False, True):
            row = {"input": 3.0, "cache_read": 0.3, "cache_write_5m": 3.75, "output": 15.0,
                   "long_prompt": {"above_prompt_tokens": 200_000, "input": 6.0, "cache_read": 0.6, "output": 22.5}}
            (row["long_prompt"] if tier else row)[field] = "input"
            prices = tmp_path / "bad.json"
            prices.write_text(json.dumps({"models": {"my-claude": row}}))
            with pytest.raises(ValueError, match=rf"{field} must be a non-negative number"):
                PriceTable.load(str(prices))


def test_a_negative_12_hour_count_is_taken_as_none():
    odd = json.loads(json.dumps(RESP_12H))
    odd["input_tokens_details"]["cache_write_tokens_details"] = {"ttl_30m_tokens": 50_000, "ttl_12h_tokens": -30_000}
    b = breakdown("openai", odd)
    assert (b.cache_write, b.cache_write_12h, b.writes) == (50_000, 0, 50_000)
    assert T.request_cost(TTL_MODEL, "openai", odd) == pytest.approx(TTL_WRONG)  # all 50,000 at the 30-minute rate


def test_in_an_azure_data_zone_the_12_hour_write_is_scaled_too():
    # gpt-6-sol in the EU Data Zone: every >272K rate x 1.2: 4.80, 0.48, 6.00, 12.00 (12-hour), 18.00
    expected = (110_000 * 4.80 + 140_000 * 0.48 + 20_000 * 6.00 + 30_000 * 12.00 + 1_800 * 18.00) / 1e6
    assert T.request_cost(f"azure/eu/{TTL_MODEL}", "openai", RESP_12H) == pytest.approx(expected)
    assert expected == pytest.approx(TTL_RIGHT * 1.2)
    # and through the collector, as a declared deployment's record is priced
    c = Collector(Ledger(":memory:"), T)
    rec = TurnRecord(provider="openai", api="responses", model="my-gpt", session_id="s", agent_id="a",
                     request_id="r1", usage=RESP_12H, response_model=TTL_MODEL, azure_zone="eu")
    _, entry = c.ingest(TurnRecord.from_dict(rec.to_dict()))
    assert entry.cost == pytest.approx(expected)
    assert entry.cost_cache_write == pytest.approx((20_000 * 6.00 + 30_000 * 12.00) / 1e6)


def test_avoidable_and_missed_costs_read_the_12_hour_rate():
    # paid for the prompt tokens not read: (110,000 x 4.00 + 20,000 x 5.00 + 30,000 x 10.00) / 160,000 = 5.25
    paid = (110_000 * 4.00 + 20_000 * 5.00 + 30_000 * 10.00) / 160_000
    assert T.avoidable_cost(TTL_MODEL, 1_000, 300_000, "openai", RESP_12H) == pytest.approx(1_000 * (paid - 0.40) / 1e6)
    # an expiry that sent 40,000 again: the 12-hour write first, then the 30-minute one
    assert T.missed_cost(TTL_MODEL, 40_000, 300_000, "openai", RESP_12H) == \
        pytest.approx((30_000 * (10.00 - 0.40) + 10_000 * (5.00 - 0.40)) / 1e6)


def test_the_write_surcharge_prices_a_12_hour_write_at_the_12_hour_rate():
    # gpt-6-sol below 272K: input 2.00, 30-minute write 2.50, 12-hour write 5.00: 0.50 and 3.00 over input
    assert T.write_surcharge(TTL_MODEL, 100_000, write_12h=10_000) == pytest.approx(10_000 * 3.00 / 1e6)
    assert T.write_surcharge(TTL_MODEL, 100_000, cache_write=10_000) == pytest.approx(10_000 * 0.50 / 1e6)
    assert T.write_surcharge(TTL_MODEL, 100_000, cache_write=4_000, write_12h=6_000) == \
        pytest.approx((4_000 * 0.50 + 6_000 * 3.00) / 1e6)
    # above 272K, the long-prompt tier's: 5.00 and 10.00 over 4.00
    assert T.write_surcharge(TTL_MODEL, 300_000, cache_write=20_000, write_12h=30_000) == \
        pytest.approx((20_000 * 1.00 + 30_000 * 6.00) / 1e6)
    # Anthropic's 5-minute and 1-hour writes as before (claude-sonnet-5-5: input 2.00, 2.50 and 4.00)
    assert T.write_surcharge("claude-sonnet-5-5", 10_000, write_5m=10_000, write_1h=10_000) == \
        pytest.approx(10_000 * (0.50 + 2.00) / 1e6)


# -- a scripted upstream: OpenAI's chat and responses paths, streamed or not -------------------------------

def _events(*pairs):
    return [((f"event: {name}\n" if name else "") + f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n")
            .encode() for name, data in pairs]


def _chat_reply(model, usage):
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": usage}


def _chat_sse(model, usage):
    base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model}
    return _events((None, {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"},
                                                "finish_reason": None}]}),
                   (None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
                   (None, {**base, "choices": [], "usage": usage}), (None, "[DONE]"))


def _responses_reply(model, usage):
    return {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": model,
            "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
            "usage": usage, "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}


def _responses_sse(model, usage):
    done = _responses_reply(model, usage)
    item = done["output"][0]
    part = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
    return _events(
        ("response.created", {"type": "response.created", "sequence_number": 0,
                              "response": {**done, "status": "in_progress", "output": [], "usage": None}}),
        ("response.output_item.added", {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
                                        "item": {**item, "status": "in_progress", "content": []}}),
        ("response.content_part.added", {"type": "response.content_part.added", "sequence_number": 2, **part,
                                         "part": {"type": "output_text", "text": "", "annotations": []}}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "sequence_number": 3, **part,
                                        "delta": "ok"}),
        ("response.output_text.done", {"type": "response.output_text.done", "sequence_number": 4, **part,
                                       "text": "ok"}),
        ("response.output_item.done", {"type": "response.output_item.done", "sequence_number": 5,
                                       "output_index": 0, "item": item}),
        ("response.completed", {"type": "response.completed", "sequence_number": 6, "response": done}))


class Upstream:
    """Answers /chat/completions with `chat` usage and /responses with `responses` usage, as the model asked for."""

    def __init__(self, chat=None, responses=None):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                model = body.get("model")
                if self.path.endswith("/responses"):
                    reply, lines = _responses_reply(model, responses), _responses_sse(model, responses)
                else:
                    reply, lines = _chat_reply(model, chat), _chat_sse(model, chat)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in lines:
                        self.wfile.write(line)
                        self.wfile.flush()
                    return
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


def _costs(ledger, n, timeout=10.0):
    """(cost, cost_cache_write, cache_write_tokens) of the first n rows, once there are n (a streamed or
    callback-recorded row can lag the response)."""
    deadline = time.monotonic() + timeout
    while True:
        with ledger.reader() as c:
            got = c.execute("SELECT cost, cost_cache_write, cache_write_tokens FROM entries ORDER BY id").fetchall()
        if len(got) >= n or time.monotonic() > deadline:
            return [tuple(r) for r in got]
        time.sleep(0.02)


# -- the proxy ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_through_the_proxy(stream):
    import urllib.request
    up = Upstream(chat=CHAT_WRITES, responses=RESP_12H)
    proxy = PrefixwiseProxy(upstream_url=up.url, mock=False, ledger_path=":memory:")
    server = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def post(path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST",
                                     data=json.dumps({**body, "stream": stream}).encode(),
                                     headers={"Content-Type": "application/json", "X-Prefixwise-Session-Id": path})
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
    try:
        post("/v1/responses", {"model": TTL_MODEL, "instructions": SYSTEM, "input": "hi"})
        post("/v1/chat/completions", {"model": WRITES_MODEL, "messages": [{"role": "system", "content": SYSTEM},
                                                                          {"role": "user", "content": "hi"}]})
        rows = _costs(proxy.ledger, 2)
    finally:
        server.shutdown()
        up.server.shutdown()
    # the Responses API's split: 0.923, its write part 0.40 (20,000 x 5.00 + 30,000 x 10.00)
    assert rows[0] == (pytest.approx(TTL_RIGHT), pytest.approx(0.40), 50_000)
    # a chat completion's writes (no split on Chat Completions): 0.885, its write part 50,000 x 5.00
    assert rows[1] == (pytest.approx(WRITES_RIGHT), pytest.approx(0.25), 50_000)


def test_a_turn_s_12_hour_writes_count_in_what_it_left_in_the_cache():
    """What a turn wrote is every write, 12-hour ones included: 50,000, not the 20,000 kept 30 minutes.
    The next turn edits an earlier message and reads nothing. Its avoidable tokens are capped at what the
    first turn left (140,000 read + 50,000 written: the collector's snapshot, `cache_written`), and the
    first turn's write it left unread is all 50,000 (the proxy's facts, `cache_write`)."""
    entries = _then_an_edit_that_reads_nothing(CHAT_12H)
    assert [e.cause for e in entries] == ["first_write", "history_edit"]
    assert entries[0].cache_write_tokens == 50_000
    assert entries[1].avoidable_tokens == 140_000 + 50_000
    assert entries[1].unread_write_tokens == 50_000
    # each part at its own surcharge (>272K, over input 4.00): 30-minute 5.00, 12-hour 10.00
    assert entries[1].unread_write_cost == pytest.approx((20_000 * (5.00 - 4.00) + 30_000 * (10.00 - 4.00)) / 1e6)


def _then_an_edit_that_reads_nothing(first_usage, prompt_tokens=300_000):
    """Two turns through the proxy: the first answered with `first_usage`, the next edits an earlier
    message and reads nothing from the cache, leaving the first turn's write unread."""
    p = PrefixwiseProxy(mock=False, upstream_url="http://unused.invalid", ledger_path=":memory:", engine="",
                        kv_events="", fixes=(), otel="", collector_url="")
    replies = [_chat_reply(TTL_MODEL, first_usage),
               _chat_reply(TTL_MODEL, {"prompt_tokens": prompt_tokens, "completion_tokens": 10,
                                       "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}})]
    p._forward = lambda *a, **k: (200, replies.pop(0))
    history = [{"role": "user", "content": "first question " * 50}, {"role": "assistant", "content": "answer " * 50},
               {"role": "user", "content": "second " * 50}, {"role": "assistant", "content": "more " * 50},
               {"role": "user", "content": "third " * 50}]
    edited = history[:2] + [{"role": "user", "content": "second, edited " * 50}] + history[3:]
    entries = [p.handle("openai", {"model": TTL_MODEL, "messages": [{"role": "system", "content": SYSTEM}] + h},
                        {"x-prefixwise-session-id": "held"})[1] for h in (history, edited)]
    p.close()
    return entries


@pytest.mark.parametrize("split, surcharge", [
    ({"ttl_12h_tokens": 10_000}, 3.00),  # gpt-6-sol below 272K: a 12-hour write 5.00 over input 2.00
    ({"ttl_30m_tokens": 10_000}, 0.50),  # a 30-minute write 2.50: as before
    (None, 0.50),  # no split: every write a 30-minute one, as before
], ids=["12h", "30m", "unsplit"])
def test_a_write_left_unread_is_priced_at_its_own_lifetime_s_rate(split, surcharge):
    details = {"cached_tokens": 0, "cache_write_tokens": 10_000}
    if split is not None:
        details["cache_write_tokens_details"] = split
    first = {"prompt_tokens": 100_000, "completion_tokens": 10, "prompt_tokens_details": details}
    entries = _then_an_edit_that_reads_nothing(first, prompt_tokens=100_000)
    assert entries[1].cause == "history_edit" and entries[1].unread_write_tokens == 10_000
    assert entries[1].unread_write_cost == pytest.approx(10_000 * surcharge / 1e6)


def test_explain_counts_a_turn_s_12_hour_writes_as_written():
    from prefixwise.explain import Turn, _snapshot
    from prefixwise.fingerprint import Fingerprinter
    body = {"model": TTL_MODEL, "instructions": SYSTEM, "input": "hi"}
    assert _snapshot(Turn(body=body, usage=RESP_12H), "openai", Fingerprinter()).cache_written == 50_000


def test_an_imported_gateway_log_prices_the_12_hour_write(tmp_path):
    log = tmp_path / "gateway.jsonl"
    log.write_text(json.dumps({"start_time": 1_762_900_000, "end_time": 1_762_900_002,
                               "request": {"model": TTL_MODEL, "instructions": SYSTEM, "input": "hi"},
                               "response": _responses_reply(TTL_MODEL, RESP_12H)}) + "\n")
    entries, bad = read_log(log)
    assert bad == 0
    replay(entries, str(tmp_path / "import.db"), prices="")
    assert _costs(Ledger(str(tmp_path / "import.db")), 1) == [(pytest.approx(TTL_RIGHT), pytest.approx(0.40), 50_000)]


# -- prefixwise.wrap ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_through_wrap(stream):
    openai = pytest.importorskip("openai")
    import prefixwise
    from prefixwise.sdk import Recorder
    up = Upstream(chat=CHAT_12H, responses=RESP_12H)
    rec = Recorder(":memory:")
    try:
        client = prefixwise.wrap(openai.OpenAI(base_url=up.url + "/v1", api_key="sk-test"), recorder=rec)
        with prefixwise.session("w"):
            r = client.responses.create(model=TTL_MODEL, instructions=SYSTEM, input="hi", stream=stream)
            if stream:
                list(r)
            r = client.chat.completions.create(model=TTL_MODEL, messages=[{"role": "system", "content": SYSTEM},
                                                                          {"role": "user", "content": "hi"}],
                                               stream=stream)
            if stream:
                list(r)
        rows = _costs(rec.ledger, 2)
    finally:
        up.server.shutdown()
    # the Responses API's split; and the same split on a chat completion's usage, were one to carry it
    assert rows == [(pytest.approx(TTL_RIGHT), pytest.approx(0.40), 50_000)] * 2


# -- the LiteLLM callback -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def litellm_cb():
    litellm = pytest.importorskip("litellm")
    from prefixwise.litellm_callback import PrefixwiseCallback
    from prefixwise.sdk import Recorder
    # LiteLLM copies `callbacks` into its own lists on first use, one logger per class: a callback another
    # test module registered is the one LiteLLM calls, so reuse it (its recorder is swapped per test and
    # put back); one registered here is taken out of those lists again, so the next module's is called.
    lists = ("success_callback", "_async_success_callback", "failure_callback", "_async_failure_callback",
             "input_callback")
    registered = [c for name in lists for c in getattr(litellm, name, []) if isinstance(c, PrefixwiseCallback)]
    saved = litellm.callbacks
    if registered:
        c = registered[0]
        kept = (c.recorder, c._warned)
        litellm.callbacks = [c]
        yield litellm, c
        c.recorder, c._warned = kept
    else:
        c = PrefixwiseCallback(recorder=Recorder(":memory:"))
        litellm.callbacks = [c]
        yield litellm, c
        for name in lists:
            got = getattr(litellm, name, None)
            if isinstance(got, list) and c in got:
                got.remove(c)
    litellm.callbacks = saved


async def _settled(ledger, timeout=10.0):
    """LiteLLM logs an async call from a task on the caller's loop: wait for its row before the loop closes."""
    deadline = time.monotonic() + timeout
    while not _costs(ledger, 1, timeout=0) and time.monotonic() < deadline:
        await asyncio.sleep(0.02)


def _skip_without_litellm_proxy_package():
    # From LiteLLM 1.111, a streamed Messages API call to the Responses API goes through LiteLLM's proxy
    # package (responses_adapters/streaming_iterator.py imports pass_through_endpoints/success_handler),
    # which needs fastapi and orjson, dependencies of neither litellm nor `.[dev]`. Without them LiteLLM's
    # own call fails before anything reaches the callback. Importing that module checks the whole chain.
    pytest.importorskip("litellm.proxy.pass_through_endpoints.success_handler")


def _fresh(cb):
    from prefixwise.sdk import Recorder
    cb.recorder = Recorder(":memory:")
    cb._warned = False
    return cb.recorder


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_litellm_chat_completion_keeps_openai_s_cache_writes(litellm_cb, stream):
    litellm, cb = litellm_cb
    rec = _fresh(cb)
    up = Upstream(chat=CHAT_WRITES)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    try:
        kw = {"stream": True, "stream_options": {"include_usage": True}} if stream else {}
        r = litellm.completion(model=f"openai/{WRITES_MODEL}", api_base=up.url + "/v1", api_key="sk-test",
                               messages=msgs, metadata={"session_id": "lc"}, **kw)
        if stream:
            list(r)
        rows = _costs(rec.ledger, 1)
    finally:
        up.server.shutdown()
    # 0.885, not 0.835: the 50,000 written are priced as writes (50,000 x 5.00), not as uncached input
    assert rows == [(pytest.approx(WRITES_RIGHT), pytest.approx(0.25), 50_000)]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_litellm_chat_completion_keeps_a_12_hour_split_when_one_is_sent(litellm_cb, stream):
    # OpenAI's Chat Completions usage has no split (above); an OpenAI-compatible server that sends one
    # gets it priced, since LiteLLM keeps it.
    litellm, cb = litellm_cb
    rec = _fresh(cb)
    up = Upstream(chat=CHAT_12H)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    try:
        kw = {"stream": True, "stream_options": {"include_usage": True}} if stream else {}
        r = litellm.completion(model=f"openai/{TTL_MODEL}", api_base=up.url + "/v1", api_key="sk-test",
                               messages=msgs, metadata={"session_id": "lc12"}, **kw)
        if stream:
            list(r)
        rows = _costs(rec.ledger, 1)
    finally:
        up.server.shutdown()
    assert rows == [(pytest.approx(TTL_RIGHT), pytest.approx(0.40), 50_000)]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_litellm_messages_api_to_the_responses_api_keeps_openai_s_cache_writes(litellm_cb, stream):
    if stream:
        _skip_without_litellm_proxy_package()
    litellm, cb = litellm_cb
    rec = _fresh(cb)
    up = Upstream(responses=RESP_WRITES)

    async def go():
        r = await litellm.anthropic_messages(model=f"openai/{WRITES_MODEL}", api_base=up.url + "/v1",
                                             api_key="sk-test", system=SYSTEM, max_tokens=20, stream=stream,
                                             messages=[{"role": "user", "content": "hi"}],
                                             metadata={"user_id": "lm"})
        if stream:
            async for _ in r:
                pass
        await _settled(rec.ledger)
    try:
        asyncio.run(go())
        rows = _costs(rec.ledger, 1)
    finally:
        up.server.shutdown()
    assert up.requests and up.requests[0][0] == "/v1/responses"
    assert rows == [(pytest.approx(WRITES_RIGHT), pytest.approx(0.25), 50_000)]


def _litellm_passes_the_responses_split() -> bool:
    """Whether the installed LiteLLM keeps the Responses API's 12-hour split when it converts that usage
    to its own, in either shape the callback reads (1.111 does, as cache_creation_token_details; 1.108
    drops it)."""
    from litellm.responses.utils import ResponseAPILoggingUtils
    usage = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(json.loads(json.dumps(RESP_12H)))
    details = usage.model_dump().get("prompt_tokens_details") or {}
    return bool((details.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens")
                or (details.get("cache_creation_token_details") or {}).get("ephemeral_12h_input_tokens"))


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_litellm_messages_api_to_the_responses_api_prices_the_split_where_litellm_passes_it(litellm_cb, stream):
    if stream:
        _skip_without_litellm_proxy_package()
    litellm, cb = litellm_cb
    rec = _fresh(cb)
    up = Upstream(responses=RESP_12H)

    async def go():
        r = await litellm.anthropic_messages(model=f"openai/{TTL_MODEL}", api_base=up.url + "/v1",
                                             api_key="sk-test", system=SYSTEM, max_tokens=20, stream=stream,
                                             messages=[{"role": "user", "content": "hi"}],
                                             metadata={"user_id": "lm12"})
        if stream:
            async for _ in r:
                pass
        await _settled(rec.ledger)
    try:
        asyncio.run(go())
        rows = _costs(rec.ledger, 1)
    finally:
        up.server.shutdown()
    if _litellm_passes_the_responses_split():
        # LiteLLM 1.111 on: the split reaches the callback, and the 30,000 kept 12 hours are priced at 10.00
        assert rows == [(pytest.approx(TTL_RIGHT), pytest.approx(0.40), 50_000)]
    else:
        # LiteLLM 1.108 drops the split: the callback sees 50,000 written and no split, so all of them are
        # priced at the 30-minute rate (0.773, not 0.923)
        assert rows == [(pytest.approx(TTL_WRONG), pytest.approx(0.25), 50_000)]


def test_another_provider_s_write_count_is_kept_and_a_row_without_a_write_rate_leaves_it_unpriced(tmp_path):
    # Every provider on LiteLLM's chat route, not only OpenAI: a Moonshot (kimi-k2) usage with writes, as
    # LiteLLM reports it. Its writes are recorded; a price row with no cache_write rate cannot price them,
    # so the call is unpriced (it was priced with the writes charged as input).
    from prefixwise.litellm_callback import _openai_details
    details = {"cached_tokens": 1_000, "cache_write_tokens": 2_000, "cache_creation_tokens": 2_000}
    shaped = {"prompt_tokens": 5_000, "completion_tokens": 10, "prompt_tokens_details": _openai_details(details, {})}
    assert shaped["prompt_tokens_details"] == {"cached_tokens": 1_000, "cache_write_tokens": 2_000}
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"kimi-k2": {"input": 0.6, "cache_read": 0.15, "output": 2.5}}}))
    table = PriceTable.load(str(prices))
    assert table.request_cost("kimi-k2", "openai", shaped) is None
    old = {"prompt_tokens": 5_000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 1_000}}
    assert table.request_cost("kimi-k2", "openai", old) == pytest.approx((4_000 * 0.6 + 1_000 * 0.15 + 10 * 2.5) / 1e6)


def test_both_shapes_litellm_gives_the_split_in_are_recorded_as_openai_s():
    from prefixwise.litellm_callback import _openai_details
    want = {"cached_tokens": 140_000, "cache_write_tokens": 50_000,
            "cache_write_tokens_details": {"ttl_30m_tokens": 20_000, "ttl_12h_tokens": 30_000}}
    # a chat completion's own split, kept by LiteLLM as sent
    chat = {"cached_tokens": 140_000, "cache_write_tokens": 50_000, "cache_creation_tokens": 50_000,
            "cache_write_tokens_details": {"ttl_30m_tokens": 20_000, "ttl_12h_tokens": 30_000}}
    assert _openai_details(chat, {}) == want
    # LiteLLM 1.111's conversion of the Responses API's split (its 5m and 1h keys null)
    converted = {"cached_tokens": 140_000, "cache_write_tokens": 50_000, "cache_creation_tokens": 50_000,
                 "cache_creation_token_details": {"ephemeral_5m_input_tokens": None, "ephemeral_30m_input_tokens": 20_000,
                                                  "ephemeral_1h_input_tokens": None, "ephemeral_12h_input_tokens": 30_000}}
    assert _openai_details(converted, {}) == want
    # both present: OpenAI's own wins
    both = {**converted, "cache_write_tokens_details": {"ttl_30m_tokens": 50_000, "ttl_12h_tokens": 0}}
    assert _openai_details(both, {})["cache_write_tokens_details"] == {"ttl_30m_tokens": 50_000, "ttl_12h_tokens": 0}
    # Anthropic's lifetimes in that object are not OpenAI's: no split recorded
    anthropic = {"cached_tokens": 0, "cache_write_tokens": 50_000,
                 "cache_creation_token_details": {"ephemeral_5m_input_tokens": 50_000, "ephemeral_1h_input_tokens": 0}}
    assert _openai_details(anthropic, {}) == {"cached_tokens": 0, "cache_write_tokens": 50_000}
    # LiteLLM 1.108's conversion: the count, no split
    assert _openai_details({"cached_tokens": 140_000, "cache_write_tokens": 50_000}, {}) == \
        {"cached_tokens": 140_000, "cache_write_tokens": 50_000}
    # and what the callback records is priced at 0.923
    assert T.request_cost(TTL_MODEL, "openai", {"input_tokens": 300_000, "output_tokens": 1_800,
                                                "input_tokens_details": _openai_details(converted, {})}) == \
        pytest.approx(TTL_RIGHT)
