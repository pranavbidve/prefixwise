"""Claude on Google Cloud: priced on the endpoint each request was sent to, recorded from the
anthropic SDK's Vertex client and through `prefixwise serve`.

No request reaches Google or Anthropic: the SDK is pointed at a local server with a dummy access
token, and the proxy at a scripted upstream."""

import json
import time
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import prefixwise
from prefixwise import nofollow
from prefixwise.pricing import PriceTable, priced_as, vertex_endpoint
from prefixwise.proxy import PrefixwiseProxy, google_route
from prefixwise.records import RecordError, TurnRecord
from prefixwise.sdk import Recorder
from test_proxy import FakeUpstream, post, run_proxy

anthropic = pytest.importorskip("anthropic")

T = PriceTable.load()
MODEL = "claude-sonnet-4-5@20250929"  # as Google Cloud names it, and as the client sends it
ANSWERED = "claude-sonnet-4-5-20250929"
USAGE = {"input_tokens": 1000, "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 2000,
         "output_tokens": 100}
REPLY = {"id": "msg_vrtx_1", "type": "message", "role": "assistant", "model": ANSWERED,
         "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
         "usage": USAGE}
BASE_COST = T.request_cost("claude-sonnet-4-5", "anthropic", USAGE)


def sse(usage=USAGE):
    events = [("message_start", {"type": "message_start", "message": {
                  **{k: v for k, v in REPLY.items() if k != "usage"}, "content": [], "stop_reason": None,
                  "usage": {**usage, "output_tokens": 1}}}),
              ("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "text", "text": ""}}),
              ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                       "delta": {"type": "text_delta", "text": "ok"}}),
              ("content_block_stop", {"type": "content_block_stop", "index": 0}),
              ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                 "usage": {"output_tokens": usage["output_tokens"]}}),
              ("message_stop", {"type": "message_stop"})]
    return [f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events]


class Vertex:
    """Stands in for Vertex AI: answers rawPredict with a message and streamRawPredict with its events,
    and keeps what each request carried."""

    def __init__(self):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})
                if self.path.endswith(":streamRawPredict"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in sse():
                        self.wfile.write(chunk)
                    return
                data = json.dumps(REPLY).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"


@pytest.fixture
def vertex():
    v = Vertex()
    yield v
    v.server.shutdown()


def rows(ledger):
    with ledger.reader() as c:
        return c.execute("SELECT model, cost, cause, error FROM entries ORDER BY id").fetchall()


def rows_when(ledger, n=1, timeout=5.0):
    """The rows once there are `n`. The proxy ends a stream for the client first and records it right
    after (the client never waits on classification), so a streamed row can lag the client's read."""
    deadline = time.monotonic() + timeout
    while True:
        got = rows(ledger)
        if len(got) >= n or time.monotonic() > deadline:
            return got
        time.sleep(0.02)


def client(vertex, region, cls=None):
    cls = cls or anthropic.AnthropicVertex
    return cls(region=region, project_id="my-project", access_token="dummy-token", base_url=vertex.url,
               max_retries=0)


MESSAGES = [{"role": "user", "content": "hi"}]


# -- prices --------------------------------------------------------------------------------------------

# The Claude rows Google's partner-model price page lists (read 2026-11-29): each is 1.1x the Global
# tab on every multi-region and regional tab that lists it, on every field.
VERTEX_PREMIUM = {"claude-fable-5-2", "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5",
                  "claude-sonnet-5", "claude-fable-5-1", "claude-fable-5", "claude-opus-4-8", "claude-opus-4-7",
                  "claude-opus-4-6", "claude-opus-4-5", "claude-sonnet-4-6", "claude-sonnet-4-5", "claude-haiku-4-5",
                  "claude-mythos-5", "claude-mythos-5-1", "claude-mythos-5-2"}  # Anthropic's pricing page, not Google's
# The Gemini rows whose "Non-global" price on Google's Model Garden page (read 2026-11-30) is 1.1x Global.
VERTEX_PREMIUM |= {"gemini-4-carbon", "gemini-4-argon", "gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash",
                   "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}
# Vertex AI's own rows for Gemini 3.7 Flash and 3.5 Flash (same page, read 2026-12-07): Non-global 1.1x Global.
VERTEX_PREMIUM |= {"publishers/google/models/gemini-3.7-flash", "publishers/google/models/gemini-3.5-flash"}


def test_exactly_the_rows_google_prices_higher_off_the_global_endpoint_carry_the_premium():
    have = {k for k, r in T.models.items() if r.get("vertex_premium")}
    assert have == VERTEX_PREMIUM
    assert all(T.models[k]["vertex_premium"] == 1.1 for k in VERTEX_PREMIUM)
    # older than 4.5: one price on every endpoint
    for k in ("claude-opus-4-1", "claude-opus-4", "claude-sonnet-4"):
        assert not T.models[k].get("vertex_premium"), k


@pytest.mark.parametrize("location,where", [("global", "global"), ("us", "multi_region"), ("eu", "multi_region"),
                                            ("us-east5", "regional"), ("europe-west1", "regional"),
                                            ("asia-southeast1", "regional"), ("asia-east1", "regional")])
def test_the_location_sets_the_price(location, where):
    model = priced_as(MODEL, ANSWERED, location)
    assert model == f"locations/{location}/publishers/anthropic/models/{ANSWERED}"
    assert vertex_endpoint(model) == where
    factor = 1.0 if where == "global" else 1.1
    base = T.models["claude-sonnet-4-5"]
    r = T.rates_for(model)
    for k in ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h"):
        assert r[k] == pytest.approx(base[k] * factor), (location, k)
    assert T.request_cost(model, "anthropic", USAGE) == pytest.approx(BASE_COST * factor)


def test_google_s_own_numbers_by_hand():
    """Rates as Google's page prints them (2026-11-29), field by field."""
    def at(location, model):
        return T.rates_for(f"locations/{location}/publishers/anthropic/models/{model}")
    s = at("us-east5", "claude-sonnet-4-5@20250929")
    assert (s["input"], s["output"], s["cache_write_1h"], s["cache_read"]) == pytest.approx((3.30, 16.50, 6.60, 0.33))
    assert s["cache_write_5m"] == pytest.approx(4.125)  # Google prints $4.13: it rounds to the cent
    o = at("us", "claude-opus-5-5")
    assert (o["input"], o["output"], o["cache_write_5m"], o["cache_write_1h"], o["cache_read"]) == \
        pytest.approx((4.40, 22.00, 5.50, 8.80, 0.22))
    f = at("eu", "claude-fable-5-2")
    assert (f["input"], f["output"], f["cache_write_5m"], f["cache_write_1h"], f["cache_read"]) == \
        pytest.approx((8.80, 44.00, 11.00, 17.60, 0.22))
    h = at("europe-west1", "claude-haiku-5-5")  # its >100K tier too
    assert (h["input"], h["long_prompt"]["input"], h["long_prompt"]["output"], h["long_prompt"]["cache_read"]) == \
        pytest.approx((0.11, 0.55, 2.75, 0.055))
    assert at("asia-east1", "claude-haiku-4-5@20251001")["input"] == pytest.approx(1.10)
    g = at("global", "claude-opus-5-5")
    assert g is T.models["claude-opus-5-5"]


def test_no_location_and_no_premium_stay_at_the_table_s_rate():
    assert T.rates_for(MODEL) is T.models["claude-sonnet-4-5"]  # the id alone names no endpoint
    assert priced_as(MODEL, ANSWERED) == ANSWERED and priced_as(MODEL, ANSWERED, None) == ANSWERED
    assert priced_as(MODEL, ANSWERED, "not a location!") == ANSWERED  # nothing a Google URL could carry
    # one price on every endpoint before 4.5: the table's rate
    for model in ("claude-opus-4-1@20250805", "claude-sonnet-4@20250514"):
        priced = priced_as(model, None, "us-east5")
        assert T.rates_for(priced) is T.resolve(model)[1], model
    # the model that answered is priced, on the endpoint that was called
    assert priced_as(MODEL, None, "eu") == f"locations/eu/publishers/anthropic/models/{MODEL}"
    assert priced_as(MODEL, "gpt-5.6-sol", "eu") == "gpt-5.6-sol"  # a gateway's fallback to another model
    assert priced_as("us.anthropic.claude-sonnet-4-5", ANSWERED) == f"us.anthropic.{ANSWERED}"  # Bedrock as before
    # an unlisted older version priced at a newer row does not take that row's premium
    newer = PriceTable(models={"claude-haiku-5-5": T.models["claude-haiku-5-5"]}, as_of="x", sources=["t"])
    assert newer.rates_for(priced_as("claude-haiku-4-5@20251001", None, "us"))["input"] == 0.1


def test_a_price_file_can_set_or_clear_the_vertex_premium_and_a_bad_one_is_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {"claude-sonnet-4-5": {**T.models["claude-sonnet-4-5"], "vertex_premium": None}}}))
    t = PriceTable.load(str(path))
    assert t.rates_for(priced_as(MODEL, None, "us-east5"))["input"] == 3.0
    for bad in (0.5, True, "1.1"):
        path.write_text(json.dumps({"models": {"m": {"input": 1, "output": 2, "vertex_premium": bad}}}))
        with pytest.raises(ValueError, match="vertex_premium"):
            PriceTable.load(str(path))


def test_the_record_carries_the_location_and_an_older_collector_still_reads_the_rest():
    rec = TurnRecord(provider="anthropic", api="chat", model=MODEL, session_id="s", agent_id="a", request_id="r")
    assert "vertex_location" not in rec.to_dict()  # left out when None: an older collector reads it
    rec.vertex_location = "us-east5"
    d = rec.to_dict()
    assert d["vertex_location"] == "us-east5" and TurnRecord.from_dict(d).vertex_location == "us-east5"
    with pytest.raises(RecordError, match="vertex_location"):
        TurnRecord.from_dict({**d, "vertex_location": 5})


# -- prefixwise.wrap(AnthropicVertex(...)) ----------------------------------------------------------------

@pytest.mark.parametrize("region,factor", [("global", 1.0), ("us", 1.1), ("eu", 1.1), ("us-east5", 1.1)])
def test_wrap_records_the_vertex_client_priced_in_its_region(vertex, region, factor):
    rec = Recorder(":memory:")
    c = prefixwise.wrap(client(vertex, region), recorder=rec)
    out = c.messages.create(model=MODEL, max_tokens=64, messages=MESSAGES)
    assert out.id == "msg_vrtx_1"
    sent = vertex.requests[0]
    path = urllib.parse.unquote(sent["path"])
    assert path == f"/v1/projects/my-project/locations/{region}/publishers/anthropic/models/{MODEL}:rawPredict"
    assert sent["headers"]["authorization"] == "Bearer dummy-token"
    assert "model" not in sent["body"] and sent["body"]["anthropic_version"]  # the SDK's Vertex body
    [(model, cost, cause, error)] = rows(rec.ledger)
    assert model == MODEL and error is None and cause
    assert cost == pytest.approx(BASE_COST * factor)


def test_wrap_records_vertex_streams_in_their_region(vertex):
    rec = Recorder(":memory:")
    c = prefixwise.wrap(client(vertex, "us-east5"), recorder=rec)
    with c.messages.stream(model=MODEL, max_tokens=64, messages=MESSAGES) as s:
        assert s.get_final_message().stop_reason == "end_turn"
    for _ in c.messages.create(model=MODEL, max_tokens=64, messages=MESSAGES, stream=True):
        pass
    for _ in c.beta.messages.create(model=MODEL, max_tokens=64, messages=MESSAGES, stream=True):
        pass
    assert all(r["path"].endswith(":streamRawPredict") for r in vertex.requests) and len(vertex.requests) == 3
    got = rows(rec.ledger)
    assert len(got) == 3
    for model, cost, _, error in got:
        assert model == MODEL and error is None and cost == pytest.approx(BASE_COST * 1.1)


def test_wrap_records_the_async_vertex_client_in_its_region(vertex):
    import asyncio

    rec = Recorder(":memory:")
    c = prefixwise.wrap(client(vertex, "eu", anthropic.AsyncAnthropicVertex), recorder=rec)

    async def go():
        await c.messages.create(model=MODEL, max_tokens=64, messages=MESSAGES)
        async with c.messages.stream(model=MODEL, max_tokens=64, messages=MESSAGES) as s:
            await s.get_final_message()

    asyncio.run(go())
    got = rows(rec.ledger)
    assert [m for m, *_ in got] == [MODEL, MODEL]
    assert all(cost == pytest.approx(BASE_COST * 1.1) for _, cost, _, _ in got)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # the SDK's notice for the model named
def test_wrap_of_anthropic_s_own_client_is_priced_as_before(vertex):
    rec = Recorder(":memory:")
    c = prefixwise.wrap(anthropic.Anthropic(api_key="dummy", base_url=vertex.url.removesuffix("/v1"), max_retries=0),
                        recorder=rec)
    vertex.requests.clear()
    c.messages.create(model="claude-sonnet-4-5", max_tokens=64, messages=MESSAGES)
    assert rows(rec.ledger)[0][1] == pytest.approx(BASE_COST)


# -- prefixwise serve in front of Google Cloud ------------------------------------------------------------

VERTEX_BODY = {"anthropic_version": "vertex-2023-10-16", "max_tokens": 64,
               "system": [{"type": "text", "text": "You are careful. " * 200, "cache_control": {"type": "ephemeral"}}],
               "messages": MESSAGES}
GOOGLE_TOKEN = {"Authorization": "Bearer ya29.dummy-google-token"}


def vertex_path(location, method="rawPredict", model=MODEL):
    return f"/v1/projects/my-project/locations/{location}/publishers/anthropic/models/{model}:{method}"


@pytest.mark.parametrize("location,factor", [("global", 1.0), ("us", 1.1), ("us-east5", 1.1), ("europe-west1", 1.1)])
def test_serve_records_rawpredict_and_forwards_it_unchanged(location, factor):
    up = FakeUpstream(payload=REPLY)
    proxy, server, port = run_proxy(upstream_url=up.url, api_key="sk-ant-not-for-google")
    try:
        status, resp, headers = post(port, vertex_path(location), VERTEX_BODY, GOOGLE_TOKEN)
        assert status == 200 and resp == REPLY
        assert headers["X-Prefixwise-Cause"]
        [sent] = up.requests
        assert sent["path"] == vertex_path(location)  # the same path, model in the URL
        assert sent["body"] == VERTEX_BODY  # as received: no model, no stream, no field of Prefixwise's
        assert sent["headers"]["authorization"] == GOOGLE_TOKEN["Authorization"]  # the client's own token
        assert "x-api-key" not in sent["headers"] and "anthropic-version" not in sent["headers"]
        [(model, cost, cause, error)] = rows(proxy.ledger)
        assert model == MODEL and error is None
        assert cost == pytest.approx(BASE_COST * factor)
    finally:
        server.shutdown()
        up.server.shutdown()


def test_serve_records_streamrawpredict_by_its_path():
    up = FakeUpstream(stream_lines=sse())
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        import urllib.request
        req = urllib.request.Request(f"http://127.0.0.1:{port}{vertex_path('eu', 'streamRawPredict')}", method="POST",
                                     data=json.dumps(VERTEX_BODY).encode(),
                                     headers={"Content-Type": "application/json", **GOOGLE_TOKEN})
        with urllib.request.urlopen(req, timeout=10) as r:
            text = r.read().decode()
        assert "message_stop" in text
        [sent] = up.requests
        assert sent["path"] == vertex_path("eu", "streamRawPredict") and sent["body"] == VERTEX_BODY
        [(model, cost, _, error)] = rows_when(proxy.ledger)
        assert model == MODEL and error is None and cost == pytest.approx(BASE_COST * 1.1)
    finally:
        server.shutdown()
        up.server.shutdown()


def test_serve_keeps_a_body_s_own_model_and_stream_fields():
    up = FakeUpstream(payload=REPLY)
    proxy, server, port = run_proxy(upstream_url=up.url)
    try:
        body = {**VERTEX_BODY, "model": "whatever-the-client-sent", "stream": False}
        post(port, vertex_path("us-east5"), body, GOOGLE_TOKEN)
        assert up.requests[0]["body"] == body
        assert rows(proxy.ledger)[0][0] == MODEL  # recorded as the model the URL names
    finally:
        server.shutdown()
        up.server.shutdown()


def test_serve_mock_answers_a_vertex_path_as_its_model():
    proxy, server, port = run_proxy()
    try:
        status, resp, _ = post(port, vertex_path("us-east5"), VERTEX_BODY)
        assert status == 200 and resp["model"] == MODEL
        [(model, cost, _, _)] = rows(proxy.ledger)
        assert model == MODEL and cost is not None
    finally:
        server.shutdown()


def test_count_tokens_and_other_google_paths_pass_through_unrecorded():
    up = FakeUpstream(payload={"input_tokens": 12})
    proxy, server, port = run_proxy(upstream_url=up.url, api_key="sk-ant-not-for-google")
    try:
        path = "/v1/projects/my-project/locations/us-east5/publishers/anthropic/models/count-tokens:rawPredict"
        status, resp, _ = post(port, path, {**VERTEX_BODY, "model": MODEL}, GOOGLE_TOKEN)
        assert status == 200 and resp == {"input_tokens": 12}
        sent = up.requests[0]
        assert sent["path"] == path and sent["headers"]["authorization"] == GOOGLE_TOKEN["Authorization"]
        assert "x-api-key" not in sent["headers"] and "anthropic-version" not in sent["headers"]
        assert rows(proxy.ledger) == []
    finally:
        server.shutdown()
        up.server.shutdown()


def test_google_route():
    assert google_route(vertex_path("us-east5")) == {"kind": "vertex", "path": vertex_path("us-east5"),
                                                     "location": "us-east5", "model": MODEL, "stream": False}
    assert google_route(vertex_path("eu", "streamRawPredict").replace("@", "%40"))["model"] == MODEL
    assert google_route(vertex_path("eu", "streamRawPredict"))["stream"] is True
    assert google_route(vertex_path("eu", "predict")) is None
    assert google_route("/v1/projects/p/locations/us/publishers/google/models/gemini:rawPredict") is None
    managed = "/v1/projects/p/locations/global/workspaces/wrkspc_1/invoke/v1/messages"
    assert google_route(managed) == {"kind": "managed", "path": managed}
    assert google_route(managed + "/count_tokens") is None and google_route("/v1/messages") is None


# Anthropic's own endpoint on Google Cloud: the Claude API, at claude.googleapis.com
MANAGED = "/v1/projects/my-project/locations/global/workspaces/wrkspc_01/invoke/v1/messages"
MANAGED_BODY = {"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": MESSAGES}


def test_serve_records_anthropic_s_google_cloud_endpoint_by_its_path():
    up = FakeUpstream(payload={**REPLY, "model": "claude-sonnet-4-5"})
    proxy, server, port = run_proxy(upstream_url=up.url, api_key="sk-ant-not-for-google")
    try:
        status, _, _ = post(port, MANAGED, MANAGED_BODY, {**GOOGLE_TOKEN, "anthropic-version": "2026-10-21"})
        assert status == 200
        [sent] = up.requests
        assert sent["path"] == MANAGED
        assert sent["headers"]["authorization"] == GOOGLE_TOKEN["Authorization"] and "x-api-key" not in sent["headers"]
        assert sent["headers"]["anthropic-version"] == "2026-10-21"
        [(model, cost, _, error)] = rows(proxy.ledger)
        assert model == "claude-sonnet-4-5" and error is None
        assert cost == pytest.approx(BASE_COST)  # the Claude API's price, not Vertex AI's
    finally:
        server.shutdown()
        up.server.shutdown()


def test_an_upstream_with_the_workspace_path_takes_v1_messages():
    """`--upstream https://claude.googleapis.com/v1/projects/P/locations/global/workspaces/W/invoke`: the
    client sends /v1/messages, as to Anthropic's API, and the proxy appends it to that base."""
    up = FakeUpstream(payload={**REPLY, "model": "claude-sonnet-4-5"})
    base = MANAGED.removesuffix("/v1/messages")
    proxy, server, port = run_proxy(upstream_url=up.url + base)
    try:
        status, _, _ = post(port, "/v1/messages", MANAGED_BODY, GOOGLE_TOKEN)
        assert status == 200 and up.requests[0]["path"] == MANAGED
        assert rows(proxy.ledger)[0][1] == pytest.approx(BASE_COST)
    finally:
        server.shutdown()
        up.server.shutdown()


def test_no_anthropic_key_is_sent_to_a_google_upstream():
    proxy = PrefixwiseProxy(upstream_url="https://claude.googleapis.com" + MANAGED.removesuffix("/v1/messages"),
                            api_key="sk-ant-not-for-google", mock=False)
    req = proxy._upstream_request("anthropic", MANAGED_BODY, "rid", "s", {"authorization": "Bearer g"})
    assert req.full_url == "https://claude.googleapis.com" + MANAGED
    assert req.get_header("Authorization") == "Bearer g" and req.get_header("X-api-key") is None
    # Anthropic's own API still gets the key
    plain = PrefixwiseProxy(upstream_url="https://api.anthropic.com", api_key="sk-ant-key", mock=False)
    req = plain._upstream_request("anthropic", MANAGED_BODY, "rid", "s", {"authorization": "Bearer g"})
    assert req.get_header("X-api-key") == "sk-ant-key" and req.get_header("Authorization") is None


def test_a_client_s_google_headers_reach_google_and_its_anthropic_key_does_not():
    proxy = PrefixwiseProxy(upstream_url="https://us-east5-aiplatform.googleapis.com", mock=False)
    client_headers = {"authorization": "Bearer g", "x-api-key": "sk-ant-client-own",
                      "x-goog-user-project": "billing-project", "x-goog-request-params": "a=b",
                      "x-other": "dropped"}
    req = proxy._upstream_request("anthropic", VERTEX_BODY, "rid", "s", client_headers,
                                  route=google_route(vertex_path("us-east5")))
    sent = {k.lower(): v for k, v in req.header_items()}
    assert sent["x-goog-user-project"] == "billing-project" and sent["x-goog-request-params"] == "a=b"
    assert "x-api-key" not in sent and "x-other" not in sent and sent["authorization"] == "Bearer g"
    # Anthropic's own API: no x-goog-* header, the client's own key still goes
    plain = PrefixwiseProxy(upstream_url="https://api.anthropic.com", mock=False)
    req = plain._upstream_request("anthropic", MANAGED_BODY, "rid", "s", client_headers)
    sent = {k.lower(): v for k, v in req.header_items()}
    assert sent["x-api-key"] == "sk-ant-client-own" and not any(k.startswith("x-goog-") for k in sent)


@pytest.mark.parametrize("url", ["https://us-east5-aiplatform.googleapis.com/v1",
                                 "https://aiplatform.googleapis.com",
                                 "https://claude.googleapis.com/v1/projects/p/locations/global/workspaces/w/invoke"])
def test_the_engine_probe_never_contacts_google_with_the_key(monkeypatch, url):
    from prefixwise import engines
    asked = []

    def urlopen(req, timeout=None):
        asked.append(req.full_url)
        raise OSError("no network in tests")

    monkeypatch.setattr(nofollow, "urlopen", urlopen)
    info = engines.probe_upstream(url, api_key="sk-ant-not-for-google")
    assert asked == [] and info["engine"] is None
    engines.probe_upstream("http://127.0.0.1:9/v1", api_key="k")  # the control: a local upstream is asked
    assert asked


def test_vertex_requests_get_no_fix_and_no_field_of_prefixwise_s_under_optimize():
    up = FakeUpstream(payload=REPLY)
    tools = [{"name": "zeta", "input_schema": {"type": "object", "properties": {"b": {}, "a": {}}}, "description": "z"},
             {"description": "a", "name": "alpha", "input_schema": {"type": "object"}}]
    body = {**VERTEX_BODY, "system": [{"type": "text", "text": "You are careful. " * 600}], "tools": tools}
    proxy, server, port = run_proxy(upstream_url=up.url, mock=False, fixes="optimize")
    try:
        for _ in range(3):  # auto_breakpoints marks only a prefix it has seen before
            status, _, _ = post(port, vertex_path("us-east5"), body, GOOGLE_TOKEN)
            assert status == 200
        assert [r["body"] for r in up.requests] == [body] * 3  # byte for byte what the client sent
        assert len(rows_when(proxy.ledger, 3)) == 3
    finally:
        server.shutdown()
        up.server.shutdown()


def test_the_mythos_models_take_the_google_cloud_premium_off_the_global_endpoint():
    for model in ("claude-mythos-5", "claude-mythos-5-1", "claude-mythos-5-2"):
        base = T.request_cost(model, "anthropic", USAGE)
        assert T.request_cost(priced_as(model, model, "us-east5"), "anthropic", USAGE) == pytest.approx(base * 1.1)
        assert T.request_cost(priced_as(model, model, "global"), "anthropic", USAGE) == pytest.approx(base)


@pytest.mark.parametrize("upstream,path,method", [
    ("", vertex_path("us-east5", "rawPredict", "count-tokens"), "POST"),
    ("", "/v1/projects/my-project/locations/global/publishers/google/models/gemini-3-pro:generateContent", "POST"),
    ("", MANAGED + "/count_tokens", "POST"),
    ("claude", "/v1/messages/count_tokens", "POST"),  # (a GET takes the same _passthrough)
])
def test_pass_through_to_google_keeps_the_header_rules(upstream, path, method):
    up = FakeUpstream(payload={"input_tokens": 10})
    url = up.url + ("/v1/projects/my-project/locations/global/workspaces/w/invoke" if upstream else "")
    proxy, server, port = run_proxy(upstream_url=url, api_key="sk-ant-proxy-own", mock=False)
    proxy._google_upstream = lambda provider: bool(upstream)  # the fake stands in for claude.googleapis.com
    try:
        import urllib.request
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                     data=json.dumps(VERTEX_BODY).encode() if method == "POST" else None,
                                     headers={"Content-Type": "application/json", **GOOGLE_TOKEN,
                                              "x-api-key": "sk-ant-client-own", "x-goog-user-project": "quota"})
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 200
        [sent] = up.requests
        assert "x-api-key" not in sent["headers"], path
        assert sent["headers"]["x-goog-user-project"] == "quota", path
        assert sent["headers"]["authorization"] == GOOGLE_TOKEN["Authorization"], path
    finally:
        server.shutdown()
        up.server.shutdown()


def test_an_openai_shaped_request_to_google_carries_the_client_s_token_not_the_key():
    proxy = PrefixwiseProxy(upstream_url="https://generativelanguage.googleapis.com/v1beta/openai",
                            api_key="sk-ant-not-for-google", mock=False)
    body = {"model": "gemini-3-pro", "messages": [{"role": "user", "content": "hi"}]}
    req = proxy._upstream_request("openai", body, "rid", "s", {"authorization": "Bearer g"})
    assert req.get_header("Authorization") == "Bearer g"


def test_engine_endpoints_never_get_the_key_on_a_google_upstream(monkeypatch):
    proxy = PrefixwiseProxy(upstream_url="https://us-east5-aiplatform.googleapis.com/v1", api_key="sk-ant-x", mock=False)
    assert proxy._engine_auth() == {}
    sent = []

    def urlopen(req, timeout=None):
        sent.append(dict(req.header_items()))
        raise OSError("no network in tests")

    monkeypatch.setattr(nofollow, "urlopen", urlopen)
    for read in (proxy._discover_vllm, proxy._check_sglang, proxy._check_sglang_cache):
        try:
            read()
        except Exception:
            pass
    assert sent and not any("Authorization" in h for h in sent)
    local = PrefixwiseProxy(upstream_url="http://127.0.0.1:9/v1", api_key="sk-ant-x", mock=False)
    assert local._engine_auth() == {"Authorization": "Bearer sk-ant-x"}
