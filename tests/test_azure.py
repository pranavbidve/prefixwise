"""Azure: Azure OpenAI and Claude in Microsoft Foundry, recorded through `prefixwise serve` and
`prefixwise.wrap`, and priced in the zone each deployment is declared in (PREFIXWISE_AZURE_DEPLOYMENTS).

No request reaches Azure, OpenAI or Anthropic: the SDKs and the proxy are pointed at a local server
with dummy keys, and the tests of what is sent to an Azure host capture the requests instead of
sending them."""

import email.message
import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import prefixwise
from prefixwise.collector import Collector
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable, azure_endpoint, parse_azure_deployments, priced_as
from prefixwise.proxy import PrefixwiseProxy, azure_route
from prefixwise.records import RecordError, TurnRecord
from prefixwise.sdk import Recorder, _azure_client
from test_proxy import post, run_proxy

T = PriceTable.load()
SETTING = "PREFIXWISE_AZURE_DEPLOYMENTS"
PROXY_KEY = "sk-proxy-own-not-for-azure"  # PREFIXWISE_API_KEY: never sent to Azure
CLIENT_KEY = "azure-client-own-key"  # a dummy Azure key, the client's own
ENTRA = "Bearer dummy-entra-token"
MESSAGES = [{"role": "user", "content": "hi"}]
SYSTEM = "You are careful. " * 300

CHAT_USAGE = {"prompt_tokens": 5000, "completion_tokens": 100, "total_tokens": 5100,
              "prompt_tokens_details": {"cached_tokens": 4000}}
RESP_USAGE = {"input_tokens": 5000, "input_tokens_details": {"cached_tokens": 4000}, "output_tokens": 100,
              "total_tokens": 5100}
CLAUDE_USAGE = {"input_tokens": 1000, "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 2000,
                "output_tokens": 100}
GPT = "gpt-6-sol"
CLAUDE = "claude-opus-5-5"
GPT_COST = T.request_cost(GPT, "openai", CHAT_USAGE)
CLAUDE_COST = T.request_cost(CLAUDE, "anthropic", CLAUDE_USAGE)


def chat_reply(model):
    return {"id": "chatcmpl-az1", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": CHAT_USAGE}


def responses_reply(model, rid="resp_az1"):
    return {"id": rid, "object": "response", "created_at": 1, "status": "completed", "model": model,
            "output": [{"type": "message", "id": "msg_az1", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
            "usage": RESP_USAGE}


def claude_reply(model):
    return {"id": "msg_az1", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": CLAUDE_USAGE}


def events(*pairs):
    out = []
    for name, data in pairs:
        out.append((f"event: {name}\n" if name else "") + f"data: {json.dumps(data) if not isinstance(data, str) else data}\n\n")
    return [e.encode() for e in out]


def chat_sse(model, usage):
    base = {"id": "chatcmpl-az1", "object": "chat.completion.chunk", "created": 1, "model": model}
    out = [(None, {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]}),
           (None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})]
    if usage:
        out.append((None, {**base, "choices": [], "usage": CHAT_USAGE}))
    return events(*out, (None, "[DONE]"))


def responses_sse(model):
    done = responses_reply(model)
    return events(("response.created", {"type": "response.created", "sequence_number": 0,
                                        "response": {**done, "status": "in_progress", "output": [], "usage": None}}),
                  ("response.completed", {"type": "response.completed", "sequence_number": 1, "response": done}))


def claude_sse(model):
    reply = claude_reply(model)
    return events(("message_start", {"type": "message_start", "message": {
                      **{k: v for k, v in reply.items() if k != "usage"}, "content": [], "stop_reason": None,
                      "usage": {**CLAUDE_USAGE, "output_tokens": 1}}}),
                  ("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": ""}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "text_delta", "text": "ok"}}),
                  ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                  ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                     "usage": {"output_tokens": CLAUDE_USAGE["output_tokens"]}}),
                  ("message_stop", {"type": "message_stop"}))


class Azure:
    """Stands in for an Azure resource: Azure OpenAI's chat and responses paths and Claude in Foundry's
    messages path, streamed or not, and any other path (count_tokens, embeddings), keeping what each
    request carried. `answer`: the model the response names. `refuse`: a 400 with this message to a
    request whose body carries stream_options."""

    def __init__(self, answer=None, refuse=None):
        self.requests, self.answer, self.refuse = [], answer, refuse
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, status, data, ctype="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.requests.append({"method": "GET", "path": self.path, "body": None,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})
                self.send(200, b'{"data": []}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"method": "POST", "path": self.path, "body": body,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})
                path = self.path.partition("?")[0]
                if outer.refuse and "stream_options" in body:
                    return self.send(400, json.dumps({"error": {"code": "BadRequest", "message": outer.refuse}}).encode())
                anthropic = path.startswith("/anthropic/")
                model = outer.answer or (CLAUDE if anthropic else GPT)
                if path.endswith("/messages") and anthropic:
                    reply, lines = claude_reply(model), claude_sse(model)
                elif path.endswith("/responses"):
                    reply, lines = responses_reply(model), responses_sse(model)
                elif path.endswith("/chat/completions"):
                    reply = chat_reply(model)
                    lines = chat_sse(model, (body.get("stream_options") or {}).get("include_usage"))
                else:  # count_tokens, embeddings, ...
                    return self.send(200, b'{"input_tokens": 12}')
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in lines:
                        self.wfile.write(line)
                        self.wfile.flush()
                    return
                self.send(200, json.dumps(reply).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def azure():
    a = Azure()
    yield a
    a.server.shutdown()


@pytest.fixture
def proxied(azure):
    """A proxy in front of the fake Azure resource, with a key of its own (never to be sent there)."""
    made = []

    def make(**kw):
        proxy, server, port = run_proxy(upstream_url=azure.url, api_key=PROXY_KEY, mock=False, **kw)
        made.append(server)
        return proxy, port
    yield make
    for server in made:
        server.shutdown()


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


def send(port, path, body, headers=None):
    """POST, streamed or not: (status, raw body text, response headers)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


# -- the paths -------------------------------------------------------------------------------------------

DEPLOYMENT = "/openai/deployments/my-gpt/chat/completions"
PATHS = {  # path the client sends -> (body, provider)
    "/openai/v1/chat/completions": {"model": "my-gpt", "messages": MESSAGES},
    "/openai/v1/responses": {"model": "my-gpt", "input": "hi"},
    "/openai/responses": {"model": "my-gpt", "input": "hi"},  # AzureOpenAI's Responses path
    DEPLOYMENT: {"model": "my-gpt", "messages": MESSAGES},
    "/anthropic/v1/messages": {"model": "my-claude", "max_tokens": 64, "system": SYSTEM, "messages": MESSAGES},
}
QUERY = "?api-version=2024-10-21"


def test_azure_route():
    assert azure_route("/openai/v1/chat/completions") == {"kind": "azure", "path": "/openai/v1/chat/completions",
                                                          "provider": "openai", "api": "chat", "deployment": None}
    assert azure_route("/openai/v1/responses")["api"] == "responses"
    assert azure_route("/openai/responses")["api"] == "responses"
    assert azure_route(DEPLOYMENT) == {"kind": "azure", "path": DEPLOYMENT, "provider": "openai", "api": "chat",
                                       "deployment": "my-gpt"}
    assert azure_route("/openai/deployments/my%20gpt/chat/completions")["deployment"] == "my gpt"
    assert azure_route("/anthropic/v1/messages") == {"kind": "azure", "path": "/anthropic/v1/messages",
                                                     "provider": "anthropic", "api": "chat", "deployment": None}
    for other in ("/anthropic/v1/messages/count_tokens", "/openai/deployments/my-gpt/embeddings",
                  "/openai/deployments/my-gpt/responses", "/openai/v1/embeddings", "/openai/v1/models",
                  "/openai/deployments//chat/completions", "/v1/chat/completions", "/v1/messages"):
        assert azure_route(other) is None, other


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
@pytest.mark.parametrize("path", list(PATHS))
def test_serve_records_every_azure_path_and_forwards_it_to_the_same_path(proxied, azure, path, stream):
    proxy, port = proxied()
    body = {**PATHS[path], "stream": True} if stream else PATHS[path]
    status, text, headers = send(port, path + QUERY, body, {"api-key": CLIENT_KEY})
    assert status == 200
    [sent] = azure.requests
    assert sent["path"] == path + QUERY  # the same path, its query string with it
    chat = path.endswith("/chat/completions")
    if stream and chat:  # the one field Prefixwise adds on Azure: usage on a Chat Completions stream
        assert sent["body"] == {**body, "stream_options": {"include_usage": True}}
        assert '"usage"' not in text and "[DONE]" in text  # the client gets the stream it asked for
    else:
        assert sent["body"] == body
    if stream:
        assert ("message_stop" if "anthropic" in path else "response.completed" if "responses" in path
                else "[DONE]") in text
    else:
        assert json.loads(text)["model"] == (CLAUDE if "anthropic" in path else GPT)
        assert headers["X-Prefixwise-Cause"]
    [(model, cost, cause, error)] = rows_when(proxy.ledger)
    assert model == body["model"] and error is None and cause  # the model column keeps the id as sent
    want = CLAUDE_COST if "anthropic" in path else (
        GPT_COST if chat else T.request_cost(GPT, "openai", RESP_USAGE))
    assert cost == pytest.approx(want)  # undeclared: the Global rate


def test_the_deployment_path_names_the_model_when_the_body_does_not(proxied, azure, monkeypatch):
    monkeypatch.setenv(SETTING, "my-gpt=eu")
    proxy, port = proxied()
    body = {"messages": MESSAGES}  # curl to a deployment: no model in the body
    status, _, _ = send(port, DEPLOYMENT + QUERY, body)
    assert status == 200 and azure.requests[0]["body"] == body  # still none upstream
    [(model, cost, _, error)] = rows(proxy.ledger)
    assert model == "my-gpt" and error is None
    assert cost == pytest.approx(GPT_COST * 1.2)  # GPT-6 Sol, EU Data Zone


def test_the_deployment_on_the_path_prices_the_request_not_the_body_model(proxied, monkeypatch):
    monkeypatch.setenv(SETTING, "my-gpt=us,whatever=eu")
    proxy, port = proxied()
    send(port, DEPLOYMENT + QUERY, {"model": "whatever", "messages": MESSAGES})
    [(model, cost, _, _)] = rows(proxy.ledger)
    assert model == "whatever" and cost == pytest.approx(GPT_COST * 1.1)  # my-gpt's zone, not whatever's


def test_mock_answers_an_azure_path():
    proxy, server, port = run_proxy()
    try:
        status, resp, _ = post(port, DEPLOYMENT + QUERY, {"messages": MESSAGES})
        assert status == 200 and resp["model"] == "my-gpt"
        status, resp, _ = post(port, "/anthropic/v1/messages", {**PATHS["/anthropic/v1/messages"]})
        assert status == 200 and resp["model"] == "my-claude"
        assert [m for m, *_ in rows(proxy.ledger)] == ["my-gpt", "my-claude"]
    finally:
        server.shutdown()


def test_count_tokens_and_other_azure_paths_pass_through_unrecorded(proxied, azure):
    proxy, port = proxied()
    proxy._azure_upstream = lambda provider: True  # the fake stands in for an Azure host
    for path in ("/anthropic/v1/messages/count_tokens", "/openai/deployments/my-gpt/embeddings" + QUERY,
                 "/openai/v1/embeddings"):
        status, text, _ = send(port, path, {"model": "m", "input": "hi"}, {"api-key": CLIENT_KEY})
        assert status == 200 and json.loads(text) == {"input_tokens": 12}
    assert [r["path"] for r in azure.requests] == ["/anthropic/v1/messages/count_tokens",
                                                   "/openai/deployments/my-gpt/embeddings" + QUERY,
                                                   "/openai/v1/embeddings"]
    assert rows(proxy.ledger) == []


# -- headers ---------------------------------------------------------------------------------------------

AUTH = {"api-key": CLIENT_KEY, "x-api-key": CLIENT_KEY, "Authorization": ENTRA}


@pytest.mark.parametrize("path", ["/openai/v1/chat/completions", DEPLOYMENT + QUERY, "/anthropic/v1/messages",
                                  "/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_an_azure_upstream_gets_the_client_s_own_keys_and_never_the_proxy_s(proxied, azure, path, stream):
    proxy, port = proxied()
    proxy._azure_upstream = lambda provider: True  # the fake stands in for <resource>.openai.azure.com
    body = PATHS.get(path.partition("?")[0], PATHS["/anthropic/v1/messages" if "messages" in path
                                                  else "/openai/v1/chat/completions"])
    status, _, _ = send(port, path, {**body, "stream": stream}, AUTH)
    assert status == 200
    [sent] = azure.requests
    h = sent["headers"]
    assert (h["api-key"], h["x-api-key"], h["authorization"]) == (CLIENT_KEY, CLIENT_KEY, ENTRA)
    assert PROXY_KEY not in json.dumps(h)
    assert len(rows_when(proxy.ledger)) == 1


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"])
def test_a_non_azure_upstream_never_gets_the_api_key_header(azure, path):
    """The control: another upstream still gets the proxy's own key, and never a client's api-key."""
    proxy, server, port = run_proxy(upstream_url=azure.url, api_key=PROXY_KEY, mock=False)
    proxy.pass_headers = {"api-key"}  # not even when PREFIXWISE_PASS_HEADERS names it
    try:
        body = PATHS["/anthropic/v1/messages"] if "messages" in path else PATHS["/openai/v1/chat/completions"]
        status, _, _ = send(port, path, body, {"api-key": CLIENT_KEY, "Authorization": ENTRA})
        assert status == 200
        h = azure.requests[0]["headers"]
        assert "api-key" not in h
        assert (h.get("x-api-key") if "messages" in path else h["authorization"]) in (PROXY_KEY, f"Bearer {PROXY_KEY}")
    finally:
        server.shutdown()


def test_an_azure_path_to_another_upstream_gets_neither_the_api_key_nor_the_proxy_s_key(proxied, azure):
    proxy, port = proxied()  # a local upstream: not an Azure host
    for path in ("/openai/v1/chat/completions", "/anthropic/v1/messages", "/anthropic/v1/messages/count_tokens"):
        body = PATHS["/anthropic/v1/messages"] if "anthropic" in path else PATHS[path]
        send(port, path, body, {"api-key": CLIENT_KEY, "Authorization": ENTRA})
    for sent in azure.requests:
        h = sent["headers"]
        assert "api-key" not in h and PROXY_KEY not in json.dumps(h), sent["path"]
        assert h["authorization"] == ENTRA, sent["path"]


def test_pass_through_to_an_azure_upstream_keeps_the_header_rules(proxied, azure):
    proxy, port = proxied()
    proxy._azure_upstream = lambda provider: True
    req = urllib.request.Request(f"http://127.0.0.1:{port}/openai/v1/models", headers=AUTH)
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200
    send(port, "/anthropic/v1/messages/count_tokens", {"model": "m", "messages": MESSAGES}, AUTH)
    send(port, "/openai/deployments/d/embeddings" + QUERY, {"input": "x"}, AUTH)
    assert len(azure.requests) == 3
    for sent in azure.requests:
        h = sent["headers"]
        assert (h["api-key"], h["x-api-key"], h["authorization"]) == (CLIENT_KEY, CLIENT_KEY, ENTRA), sent["path"]
        assert PROXY_KEY not in json.dumps(h), sent["path"]


def test_two_azure_keys_are_two_caches():
    """Azure shares no prompt cache between subscriptions: a request's prefix is keyed by its api-key too."""
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    body = {"model": "my-gpt", "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES]}
    keys = [proxy.prepare_route("openai", dict(body), {"api-key": k}, azure=azure_route("/openai/v1/chat/completions"))
            ["facts"].prefix_key for k in ("key-of-one-subscription", "key-of-another", "key-of-another")]
    assert keys[0] != keys[1] and keys[1] == keys[2]


# -- no key of the proxy's to Azure, on every outbound path -----------------------------------------------

class Captured:
    """urllib.request.urlopen, replaced: keeps every request and answers it (or refuses the first
    `refuse` with a 400), so nothing leaves the machine."""

    def __init__(self, refuse=0):
        self.requests, self.refuse = [], refuse

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        hdrs = email.message.Message()
        path = urllib.parse.urlsplit(req.full_url).path
        body = json.loads(req.data) if req.data else {}
        if self.refuse:
            self.refuse -= 1
            hdrs["Content-Type"] = "application/json"
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", hdrs,
                                         io.BytesIO(b'{"error": {"message": "Bad request."}}'))
        anthropic = "messages" in path
        if body.get("stream"):
            hdrs["Content-Type"] = "text/event-stream"
            data = b"".join(claude_sse(CLAUDE) if anthropic else chat_sse(GPT, True))
        else:
            hdrs["Content-Type"] = "application/json"
            data = json.dumps(claude_reply(CLAUDE) if anthropic else chat_reply(GPT)).encode()
        resp = io.BytesIO(data)
        resp.status, resp.headers = 200, hdrs
        return resp

    def headers(self):
        return [{k.lower(): v for k, v in r.header_items()} for r in self.requests]


@pytest.mark.parametrize("upstream", ["https://my-resource.openai.azure.com", "https://my-resource.services.ai.azure.com",
                                      "https://my-resource.cognitiveservices.azure.com",
                                      "https://MY-RESOURCE.OPENAI.AZURE.COM."])
def test_no_key_of_the_proxy_s_reaches_azure_on_any_path(monkeypatch, upstream):
    sent = Captured()
    monkeypatch.setattr(urllib.request, "urlopen", sent)
    proxy = PrefixwiseProxy(upstream_url=upstream, api_key=PROXY_KEY, mock=False, ledger_path=":memory:")
    client = {"api-key": CLIENT_KEY}
    gpt, claude = PATHS["/openai/v1/chat/completions"], PATHS["/anthropic/v1/messages"]
    # recorded, by an Azure path and by the client's own path to the Azure host; both providers
    for provider, body, route in (("openai", gpt, azure_route("/openai/v1/chat/completions")),
                                  ("openai", gpt, None), ("anthropic", claude, azure_route("/anthropic/v1/messages")),
                                  ("anthropic", claude, None)):
        result, _ = proxy.handle(provider, dict(body), dict(client), azure=route)
        assert result["status"] == 200
    # streamed, and resent after a 400 (the stream_options Prefixwise added, taken back)
    for refuse in (0, 1):
        sent.refuse = refuse
        for provider, body in (("openai", gpt), ("anthropic", claude)):
            ctx = proxy.prepare_route(provider, {**body, "stream": True}, dict(client))
            status, lines, _, err = proxy.open_stream(ctx)
            assert status == 200 and lines is not None, err
            list(lines)
    # pass-through, both kinds
    assert proxy.passthrough("POST", "/anthropic/v1/messages/count_tokens", b"{}", dict(client))[0] == 200
    assert proxy.passthrough("GET", "/openai/v1/models", None, dict(client))[0] == 200
    # the engine endpoint readers (an engine named for an Azure URL)
    assert proxy._engine_auth() == {}
    for read in (proxy._discover_vllm, proxy._check_sglang, proxy._check_sglang_cache):
        try:
            read()
        except Exception:  # noqa: BLE001 - the canned answers are not an engine's
            pass
    assert len(sent.requests) >= 12
    for h in sent.headers():
        assert PROXY_KEY not in json.dumps(h)
    for h, req in zip(sent.headers(), sent.requests):  # each request carries the client's own key instead
        if "/kv_event_sources" not in req.full_url and "server_info" not in req.full_url:
            assert h["api-key"] == CLIENT_KEY, req.full_url
    assert any(json.loads(r.data or b"{}").get("stream_options") for r in sent.requests)  # the resend was exercised


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_request_built_for_an_azure_upstream_with_no_route_carries_no_key_of_the_proxy_s(provider):
    proxy = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com/openai/v1", api_key=PROXY_KEY,
                            mock=False, ledger_path=":memory:")
    req = proxy._upstream_request(provider, {"model": "m"}, "rid", "s", {"api-key": CLIENT_KEY, "authorization": ENTRA})
    sent = {k.lower(): v for k, v in req.header_items()}
    assert PROXY_KEY not in json.dumps(sent)
    assert sent["api-key"] == CLIENT_KEY and sent["authorization"] == ENTRA


def test_pass_through_on_a_foundry_path_is_anthropic_s(proxied, azure):
    """count_tokens on /anthropic/...: Anthropic's API, so it gets anthropic-version when the client sent none."""
    proxy, port = proxied()
    send(port, "/anthropic/v1/messages/count_tokens", {"model": "m", "messages": MESSAGES}, {"api-key": CLIENT_KEY})
    assert azure.requests[0]["headers"]["anthropic-version"]


def test_a_non_azure_upstream_still_gets_the_proxy_s_key(monkeypatch):
    """The control for the test above: the same calls to another hosted API carry the proxy's key."""
    sent = Captured()
    monkeypatch.setattr(urllib.request, "urlopen", sent)
    proxy = PrefixwiseProxy(upstream_url="https://api.example.com", api_key=PROXY_KEY, mock=False,
                            ledger_path=":memory:")
    client = {"api-key": CLIENT_KEY}
    proxy.handle("openai", dict(PATHS["/openai/v1/chat/completions"]), dict(client))
    proxy.handle("anthropic", dict(PATHS["/anthropic/v1/messages"]), dict(client))
    ctx = proxy.prepare_route("openai", {**PATHS["/openai/v1/chat/completions"], "stream": True}, dict(client))
    list(proxy.open_stream(ctx)[1])
    proxy.passthrough("POST", "/v1/messages/count_tokens", b"{}", dict(client))
    assert proxy._engine_auth() == {"Authorization": f"Bearer {PROXY_KEY}"}
    hs = sent.headers()
    assert len(hs) == 4
    assert all(PROXY_KEY in json.dumps(h) and "api-key" not in h for h in hs)


@pytest.mark.parametrize("url", ["https://my-resource.openai.azure.com/openai/v1", "https://r.services.ai.azure.com/anthropic",
                                 "https://r.cognitiveservices.azure.com", "https://R.OpenAI.Azure.com."])
def test_the_engine_probe_never_contacts_azure_with_the_key(monkeypatch, url):
    from prefixwise import engines
    asked = []

    def urlopen(req, timeout=None):
        asked.append(req.full_url)
        raise OSError("no network in tests")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    info = engines.probe_upstream(url, api_key=PROXY_KEY)
    assert asked == [] and info["engine"] is None
    engines.probe_upstream("http://127.0.0.1:9/v1", api_key="k")  # the control: a local upstream is asked
    assert asked


# -- bodies as received ------------------------------------------------------------------------------------

def test_azure_bodies_are_forwarded_as_received_under_optimize(proxied, azure):
    tools_openai = [{"type": "function", "function": {"name": "zeta", "parameters": {"type": "object",
                                                                                    "properties": {"b": {}, "a": {}}}}},
                    {"function": {"name": "alpha", "parameters": {"type": "object"}}, "type": "function"}]
    tools_claude = [{"name": "zeta", "input_schema": {"type": "object", "properties": {"b": {}, "a": {}}}},
                    {"input_schema": {"type": "object"}, "name": "alpha"}]
    bodies = {
        "/openai/v1/chat/completions": {"model": GPT, "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES],
                                        "tools": tools_openai},
        DEPLOYMENT + QUERY: {"model": GPT, "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES],
                             "tools": tools_openai},
        "/openai/v1/responses": {"model": GPT, "instructions": SYSTEM, "input": "hi", "tools": [
            {"type": "function", "name": "zeta", "parameters": {"type": "object", "properties": {"b": {}, "a": {}}}},
            {"name": "alpha", "type": "function", "parameters": {"type": "object"}}]},
        "/anthropic/v1/messages": {"model": CLAUDE, "max_tokens": 64, "system": SYSTEM, "messages": MESSAGES,
                                   "tools": tools_claude},
    }
    proxy, port = proxied(fixes="optimize,cache_key")
    session = {"X-Prefixwise-Session-Id": "s1"}
    for path, body in bodies.items():
        for _ in range(3):  # auto_breakpoints and the comparison id need a prefix seen before
            status, _, _ = send(port, path, body, session)
            assert status == 200
        assert [r["body"] for r in azure.requests[-3:]] == [body] * 3, path  # nothing added, no fix
    assert len(rows_when(proxy.ledger, 12)) == 12


def test_the_same_bodies_elsewhere_are_changed_under_optimize(azure):
    """The control: to another upstream, by its own paths, the fixes and fields do apply."""
    proxy, server, port = run_proxy(upstream_url=azure.url, mock=False, fixes="optimize,cache_key")
    try:
        body = {"model": CLAUDE, "max_tokens": 64, "system": SYSTEM, "messages": MESSAGES,
                "tools": [{"name": "zeta", "input_schema": {"type": "object"}}, {"name": "alpha", "input_schema": {}}]}
        send(port, "/v1/messages", body)
        assert azure.requests[0]["body"] != body and "diagnostics" in azure.requests[0]["body"]
    finally:
        server.shutdown()


def test_a_refusal_of_stream_options_is_resent_as_the_client_sent_it(proxied, azure):
    """Azure's wording of the error is not known: whatever it says, the stream is resent without the field."""
    azure.refuse = "Bad request."  # names no field
    proxy, port = proxied()
    body = {"model": GPT, "messages": MESSAGES, "stream": True}
    status, text, _ = send(port, "/openai/v1/chat/completions", body)
    assert status == 200 and "[DONE]" in text
    assert [r["body"] for r in azure.requests] == [{**body, "stream_options": {"include_usage": True}}, body]
    [(_, cost, _, error)] = rows_when(proxy.ledger)
    assert error is None and cost is None  # no usage was streamed: no cost, never a guess
    # asked again next time: an error that did not name the field does not count against it
    send(port, "/openai/v1/chat/completions", body)
    assert azure.requests[2]["body"].get("stream_options") == {"include_usage": True}
    # one that names it twice stops it being asked for
    azure.refuse = "Unrecognized request argument supplied: stream_options"
    for _ in range(2):
        send(port, "/openai/v1/chat/completions", body)
    assert ("openai", "stream_options") in proxy.rejected_fields
    azure.requests.clear()
    send(port, "/openai/v1/chat/completions", body)
    assert [r["body"] for r in azure.requests] == [body]


def test_a_client_that_asks_for_usage_gets_it(proxied, azure):
    proxy, port = proxied()
    body = {"model": GPT, "messages": MESSAGES, "stream": True, "stream_options": {"include_usage": True}}
    _, text, _ = send(port, "/openai/v1/chat/completions", body)
    assert azure.requests[0]["body"] == body and '"usage"' in text
    [(_, cost, _, _)] = rows_when(proxy.ledger)
    assert cost == pytest.approx(GPT_COST)


# -- the setting -------------------------------------------------------------------------------------------

def test_the_setting_is_parsed():
    assert parse_azure_deployments(None) == {} and parse_azure_deployments("") == {}
    assert parse_azure_deployments(" my-gpt = eu , my-claude=claude-opus-5-5@US,*=global,mini=gpt-6-luna@apac ") == {
        "my-gpt": ("eu", None), "my-claude": ("us", "claude-opus-5-5"), "*": ("global", None),
        "mini": ("apac", "gpt-6-luna")}


@pytest.mark.parametrize("bad", ["my-gpt", "my-gpt=", "=eu", "my-gpt=mars", "my-gpt=regional", "my-gpt=@eu",
                                 "my-gpt=gpt-6-sol@", "my-gpt=gpt 6@eu", "my gpt=eu", "my-gpt=a/b@eu",
                                 "a=eu,a=us", "my-gpt=eu=us", "my-gpt=gpt-6-sol@eu@us"])
def test_a_malformed_setting_is_refused_at_startup(monkeypatch, bad):
    with pytest.raises(ValueError, match=SETTING):
        parse_azure_deployments(bad)
    monkeypatch.setenv(SETTING, bad)
    with pytest.raises(ValueError, match=SETTING):
        PrefixwiseProxy(mock=True, ledger_path=":memory:")
    with pytest.raises(ValueError, match=SETTING):
        Recorder(":memory:")


def test_a_gateway_log_replay_reads_no_setting_of_a_live_deployment(monkeypatch, tmp_path):
    from prefixwise.gateway_import import replay
    monkeypatch.setenv(SETTING, "not a setting")
    entry = {"start": 1.0, "end": 2.0, "provider": "openai", "api": "chat", "status": 200, "headers": {},
             "body": {"model": GPT, "messages": MESSAGES}, "response": chat_reply(GPT)}
    assert replay([entry], str(tmp_path / "g.db"))["imported"] == 1


def test_serve_refuses_a_malformed_setting_before_it_starts(monkeypatch, tmp_path, capsys):
    from prefixwise import cli
    monkeypatch.setenv(SETTING, "my-gpt=mars")
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--port", "0", "--ledger", str(tmp_path / "l.db"), "--upstream",
                  "https://my-resource.openai.azure.com"])
    assert SETTING in str(exc.value) and "'my-gpt=mars'" in str(exc.value)
    # before anything is contacted: the engine probe of a non-Azure upstream is not sent
    from prefixwise import engines
    probed = []
    monkeypatch.setattr(engines, "probe_upstream", lambda *a, **k: probed.append(a) or {
        "engine": None, "version": None, "publishes_events": None, "cache_report": None, "notes": []})
    with pytest.raises(SystemExit):
        cli.main(["serve", "--port", "0", "--ledger", str(tmp_path / "l.db"), "--upstream", "http://127.0.0.1:9"])
    assert probed == []


# -- prices ------------------------------------------------------------------------------------------------

GPT6_APAC = {"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra"}  # the GPT-6 rows with an APAC Data Zone meter
GPT6 = {"gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-6-sol"}
GPT56 = {"gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"}
ON_AZURE_46 = {"claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-sonnet-5-5", "claude-sonnet-5",
               "claude-haiku-5-5"}


def test_exactly_the_rows_azure_prices_higher_in_a_data_zone_carry_the_premium():
    """As read 2026-11-29: Azure's retail price list (GPT-6.x, GPT-5.6; APAC Data Zone meters exist for three
    GPT-6 rows only) and Anthropic's pricing page (Claude 4.6 and later hosted on Azure: the US Data Zone only)."""
    have = {k: r["azure_premium"] for k, r in T.models.items() if r.get("azure_premium")}
    assert have == {**{k: {"us": 1.1, "eu": 1.2, "apac": 1.2} for k in GPT6_APAC},
                    **{k: {"us": 1.1, "eu": 1.2} for k in GPT6},
                    **{k: {"us": 1.1, "eu": 1.1} for k in GPT56},
                    **{k: {"us": 1.1} for k in ON_AZURE_46}}
    assert not T.models["claude-haiku-4-5"].get("azure_premium")  # before 4.6: standard pricing everywhere


def at(zone, model):
    return T.rates_for(f"azure/{zone}/{model}")


def test_gpt_6_by_hand():
    """GPT-6 Sol, Global 2.00 / 0.20 / 2.50 / 10.00, >272K 4.00 / 0.40 / 5.00 / 15.00 (the table's row, which
    equals Azure's Global Standard meters); Data Zone US 1.1x, EU 1.2x, and no APAC Data Zone. GPT-6.2 Sol,
    Global 2.00 / 0.10 / 2.50 / 10.00, >272K 4.00 / 0.20 / 5.00 / 15.00: APAC 1.2x."""
    def four(r):
        return r["input"], r["cache_read"], r["cache_write"], r["output"]
    def long_four(r):
        lp = r["long_prompt"]
        return lp["input"], lp["cache_read"], lp["cache_write"], lp["output"]
    assert four(at("global", "gpt-6-sol")) == pytest.approx((2.00, 0.20, 2.50, 10.00))
    assert four(at("us", "gpt-6-sol")) == pytest.approx((2.20, 0.22, 2.75, 11.00))
    assert four(at("eu", "gpt-6-sol")) == pytest.approx((2.40, 0.24, 3.00, 12.00))
    assert at("apac", "gpt-6-sol") is T.models["gpt-6-sol"]  # no APAC Data Zone listed: the row's rate
    assert long_four(at("eu", "gpt-6-sol")) == pytest.approx((4.80, 0.48, 6.00, 18.00))
    assert long_four(at("us", "gpt-6-sol")) == pytest.approx((4.40, 0.44, 5.50, 16.50))
    assert four(at("apac", "gpt-6.2-sol")) == pytest.approx((2.40, 0.12, 3.00, 12.00))
    assert long_four(at("apac", "gpt-6.2-sol")) == pytest.approx((4.80, 0.24, 6.00, 18.00))
    # one long request, by hand: 200,000 uncached at 4.80, 100,000 read at 0.48, 1,000 out at 18.00 (EU)
    usage = {"prompt_tokens": 300_000, "completion_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 100_000}}
    assert T.request_cost("azure/eu/gpt-6-sol", "openai", usage) == pytest.approx(0.96 + 0.048 + 0.018)
    assert T.request_cost("azure/global/gpt-6-sol", "openai", usage) == pytest.approx(0.80 + 0.04 + 0.015)


def test_gpt_5_6_by_hand():
    """GPT-5.6 Terra, Global 2.00 / 0.20 / 2.50 / 12.00, >272K 4.00 / 0.40 / 5.00 / 18.00; US and EU 1.1x;
    no APAC Data Zone meter was listed, so APAC is the row's rate."""
    t = at("eu", "gpt-5.6-terra")
    assert (t["input"], t["cache_read"], t["cache_write"], t["output"]) == pytest.approx((2.20, 0.22, 2.75, 13.20))
    lp = at("us", "gpt-5.6-terra")["long_prompt"]
    assert (lp["input"], lp["cache_read"], lp["cache_write"], lp["output"]) == pytest.approx((4.40, 0.44, 5.50, 19.80))
    assert at("apac", "gpt-5.6-terra") is T.models["gpt-5.6-terra"]


def test_claude_by_hand():
    """Claude in Foundry: the Claude API's rates on Global; the US Data Zone 1.1x for Claude 4.6 and later
    hosted on Azure; no other zone; nothing for Haiku 4.5."""
    o = at("us", "claude-opus-5-5")
    assert (o["input"], o["cache_write_5m"], o["cache_write_1h"], o["cache_read"], o["output"]) == \
        pytest.approx((4.40, 5.50, 8.80, 0.22, 22.00))
    h = at("us", "claude-haiku-5-5")  # its >100K tier too
    assert (h["input"], h["long_prompt"]["input"], h["long_prompt"]["cache_write_5m"], h["long_prompt"]["output"]) == \
        pytest.approx((0.11, 0.55, 0.6875, 2.75))
    assert at("eu", "claude-opus-5-5") is T.models["claude-opus-5-5"]  # a zone the row has no premium for
    assert at("global", "claude-opus-5-5") is T.models["claude-opus-5-5"]
    assert at("us", "claude-haiku-4-5-20251001") is T.models["claude-haiku-4-5"]
    assert T.request_cost("azure/us/claude-opus-5-5", "anthropic", CLAUDE_USAGE) == pytest.approx(CLAUDE_COST * 1.1)


def test_priced_as_on_azure():
    assert priced_as("my-gpt", GPT, azure_zone_of="eu") == f"azure/eu/{GPT}"
    assert priced_as("my-gpt", None, azure_zone_of="US") == "azure/us/my-gpt"  # no answer: the request's
    assert priced_as("my-gpt", GPT) == GPT  # undeclared: as anywhere else, the Global rate
    assert priced_as("my-gpt", GPT, azure_zone_of="mars") == GPT
    assert azure_endpoint("azure/apac/gpt-6-sol") == "apac" and azure_endpoint("azure/gpt-6-sol") is None
    assert azure_endpoint("azure/us/a/b") is None
    assert T.rates_for("azure/gpt-6-sol") is T.models[GPT]  # LiteLLM's azure/<deployment>: as before
    # an older version priced at a newer row does not take that row's premium
    newer = PriceTable(models={"claude-opus-5-5": T.models["claude-opus-5-5"]}, as_of="x", sources=["t"])
    assert newer.rates_for("azure/us/claude-opus-5")["input"] == 4.0


def test_the_declared_model_stands_in_for_an_answer_the_table_does_not_price():
    # the response names the deployment (or a model not in the table): the declared model is priced
    assert priced_as("my-gpt", "my-gpt", azure_zone_of="eu", azure_model=GPT, prices=T) == f"azure/eu/{GPT}"
    assert priced_as("my-gpt", "gpt-4o-2024-08-06", azure_zone_of="us", azure_model=GPT, prices=T) == f"azure/us/{GPT}"
    # an answer the table prices is priced as itself
    assert priced_as("my-gpt", "gpt-6-luna", azure_zone_of="eu", azure_model=GPT, prices=T) == "azure/eu/gpt-6-luna"
    assert priced_as("my-gpt", "gpt-6-sol-2026-10-15", azure_zone_of="eu", azure_model="gpt-6-luna",
                     prices=T) == "azure/eu/gpt-6-sol-2026-10-15"  # an approximated snapshot still resolves
    assert priced_as(None, None, azure_zone_of="eu", azure_model=GPT, prices=T) == f"azure/eu/{GPT}"


def test_the_declared_model_through_the_proxy(azure, proxied, monkeypatch):
    monkeypatch.setenv(SETTING, f"my-gpt={GPT}@eu,*=us")
    azure.answer = "my-gpt"  # Azure answering with the deployment name (not confirmed either way)
    proxy, port = proxied()
    send(port, "/openai/v1/chat/completions", PATHS["/openai/v1/chat/completions"])
    send(port, "/openai/v1/chat/completions", {"model": "other", "messages": MESSAGES})
    [(m1, c1, _, _), (m2, c2, _, _)] = rows(proxy.ledger)
    assert (m1, m2) == ("my-gpt", "other")
    assert c1 == pytest.approx(GPT_COST * 1.2)  # priced as GPT-6 Sol in the EU zone
    assert c2 is None  # `*` gives a zone and no model: "my-gpt" (the answer) is in no table


def test_undeclared_and_default_deployments(azure, proxied, monkeypatch):
    monkeypatch.setenv(SETTING, "my-claude=us,*=eu")
    proxy, port = proxied()
    send(port, "/anthropic/v1/messages", PATHS["/anthropic/v1/messages"])  # declared: US
    send(port, "/openai/v1/chat/completions", PATHS["/openai/v1/chat/completions"])  # the default: EU
    monkeypatch.delenv(SETTING)
    plain, plain_port = proxied()
    send(plain_port, "/openai/v1/chat/completions", PATHS["/openai/v1/chat/completions"])  # undeclared: Global
    [(_, c1, _, _), (_, c2, _, _)] = rows(proxy.ledger)
    assert c1 == pytest.approx(CLAUDE_COST * 1.1) and c2 == pytest.approx(GPT_COST * 1.2)
    assert rows(plain.ledger)[0][1] == pytest.approx(GPT_COST)


def test_a_price_file_can_set_or_clear_the_azure_premium_and_a_bad_one_is_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {
        GPT: {**T.models[GPT], "azure_premium": None},
        "claude-opus-5-5": {**T.models["claude-opus-5-5"], "azure_premium": {"us": 1.25, "eu": None}},
        "my-model": {"input": 1.0, "output": 2.0, "cache_read": 0.1, "azure_premium": {"eu": 1.5}}}}))
    t = PriceTable.load(str(path))
    assert t.rates_for(f"azure/eu/{GPT}")["input"] == 2.0  # cleared
    assert t.rates_for("azure/us/claude-opus-5-5")["input"] == pytest.approx(5.0)
    assert t.rates_for("azure/eu/claude-opus-5-5")["input"] == 4.0
    assert t.rates_for("azure/eu/my-model")["output"] == pytest.approx(3.0)
    for bad in (1.1, "1.1", [1.1], {"us": 0.9}, {"us": True}, {"us": "1.1"}, {"mars": 1.1}, {"global": 1.1}):
        path.write_text(json.dumps({"models": {"m": {"input": 1, "output": 2, "azure_premium": bad}}}))
        with pytest.raises(ValueError, match="azure_premium"):
            PriceTable.load(str(path))


# -- the record --------------------------------------------------------------------------------------------

def test_the_record_carries_the_zone_and_an_older_collector_still_reads_the_rest():
    rec = TurnRecord(provider="openai", api="chat", model="my-gpt", session_id="s", agent_id="a", request_id="r")
    d = rec.to_dict()
    assert "azure_zone" not in d and "azure_model" not in d  # left out when None: an older collector reads it
    rec.azure_zone, rec.azure_model = "eu", GPT
    d = rec.to_dict()
    back = TurnRecord.from_dict(json.loads(json.dumps(d)))
    assert (back.azure_zone, back.azure_model) == ("eu", GPT)
    rec.azure_model = None
    assert "azure_model" not in rec.to_dict() and rec.to_dict()["azure_zone"] == "eu"
    for name in ("azure_zone", "azure_model"):
        with pytest.raises(RecordError, match=name):
            TurnRecord.from_dict({**d, name: 5})


def test_a_remote_collector_prices_the_zone_the_edge_declared(monkeypatch):
    """The edge knows the setting, the collector does not: the record carries the zone and the model."""
    from test_transport import collector_server, wait_for
    monkeypatch.delenv(SETTING, raising=False)
    coll, srv, url = collector_server()
    try:
        monkeypatch.setenv(SETTING, f"my-gpt={GPT}@eu")
        edge = PrefixwiseProxy(upstream_url="http://unused", api_key="k", collector_url=url)
        edge._forward = lambda *a, **k: (200, chat_reply("my-gpt"))  # the answer names the deployment
        result, _ = edge.handle("openai", dict(PATHS["/openai/v1/chat/completions"]), {},
                                azure=azure_route("/openai/v1/chat/completions"))
        assert result["queued"]
        wait_for(lambda: coll.collector.stats["records"] == 1)
        edge.close()
        [(model, cost, _, error)] = rows(coll.ledger)
        assert model == "my-gpt" and error is None and cost == pytest.approx(GPT_COST * 1.2)
    finally:
        srv.shutdown()


def test_a_collector_prices_a_record_by_its_zone():
    c = Collector(Ledger(":memory:"), T)
    rec = TurnRecord(provider="anthropic", api="chat", model="my-claude", session_id="s", agent_id="a",
                     request_id="r1", usage=CLAUDE_USAGE, response_model=CLAUDE, azure_zone="us")
    _, entry = c.ingest(TurnRecord.from_dict(rec.to_dict()))
    assert entry.model == "my-claude" and entry.cost == pytest.approx(CLAUDE_COST * 1.1)


# -- prefixwise.wrap ----------------------------------------------------------------------------------------

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")


def recorder(monkeypatch, setting):
    monkeypatch.setenv(SETTING, setting)
    return Recorder(":memory:")


def test_wrap_records_azure_openai_priced_in_the_deployment_s_zone(azure, monkeypatch):
    rec = recorder(monkeypatch, "my-gpt=eu,fixed=us")
    c = prefixwise.wrap(openai.AzureOpenAI(azure_endpoint=azure.url, api_key=CLIENT_KEY, api_version="2024-10-21",
                                           max_retries=0), recorder=rec)
    out = c.chat.completions.create(model="my-gpt", messages=MESSAGES)
    assert out.model == GPT
    for _ in c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True):
        pass
    c.responses.create(model="my-gpt", input="hi")
    assert [r["path"] for r in azure.requests] == ["/openai/deployments/my-gpt/chat/completions?api-version=2024-10-21"] * 2 \
        + ["/openai/responses?api-version=2024-10-21"]
    got = rows(rec.ledger)
    assert [m for m, *_ in got] == ["my-gpt"] * 3
    assert [c for _, c, _, _ in got] == pytest.approx([GPT_COST * 1.2, GPT_COST * 1.2,
                                                        T.request_cost(GPT, "openai", RESP_USAGE) * 1.2])


def test_wrap_takes_the_client_s_azure_deployment_on_chat_completions(azure, monkeypatch):
    rec = recorder(monkeypatch, "fixed=us,ignored=eu")
    c = prefixwise.wrap(openai.AzureOpenAI(azure_endpoint=azure.url, azure_deployment="fixed", api_key=CLIENT_KEY,
                                           api_version="2024-10-21", max_retries=0), recorder=rec)
    c.chat.completions.create(model="ignored", messages=MESSAGES)
    c.responses.create(model="ignored", input="hi")  # AzureOpenAI sends Responses by the body's model
    assert azure.requests[0]["path"].startswith("/openai/deployments/fixed/chat/completions")
    assert azure.requests[1]["path"].startswith("/openai/responses") and azure.requests[1]["body"]["model"] == "ignored"
    [(m1, c1, _, _), (m2, c2, _, _)] = rows(rec.ledger)
    assert (m1, m2) == ("ignored", "ignored")
    assert c1 == pytest.approx(GPT_COST * 1.1)  # the deployment the URL names: US
    assert c2 == pytest.approx(T.request_cost(GPT, "openai", RESP_USAGE) * 1.2)  # the body's: EU


def test_wrap_records_the_async_azure_openai_client(azure, monkeypatch):
    import asyncio
    rec = recorder(monkeypatch, "*=us")
    c = prefixwise.wrap(openai.AsyncAzureOpenAI(azure_endpoint=azure.url, api_key=CLIENT_KEY, api_version="2024-10-21",
                                                max_retries=0), recorder=rec)

    async def go():
        await c.chat.completions.create(model="my-gpt", messages=MESSAGES)
        async for _ in await c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True):
            pass

    asyncio.run(go())
    got = rows(rec.ledger)
    assert len(got) == 2 and all(cost == pytest.approx(GPT_COST * 1.1) for _, cost, _, _ in got)


def test_wrap_retries_an_azure_stream_without_stream_options_on_any_400(azure, monkeypatch):
    azure.refuse = "Bad request."
    rec = recorder(monkeypatch, "")
    c = prefixwise.wrap(openai.AzureOpenAI(azure_endpoint=azure.url, api_key=CLIENT_KEY, api_version="2024-10-21",
                                           max_retries=0), recorder=rec)
    chunks = list(c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True))
    assert chunks and [("stream_options" in r["body"]) for r in azure.requests] == [True, False]
    c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True)
    assert "stream_options" in azure.requests[2]["body"]  # asked again: that error did not name the field


def test_wrap_records_anthropic_foundry_priced_in_the_deployment_s_zone(azure, monkeypatch):
    rec = recorder(monkeypatch, "my-claude=us")
    c = prefixwise.wrap(anthropic.AnthropicFoundry(base_url=azure.url + "/anthropic/", api_key=CLIENT_KEY,
                                                   max_retries=0), recorder=rec)
    c.messages.create(model="my-claude", max_tokens=64, messages=MESSAGES)
    with c.messages.stream(model="my-claude", max_tokens=64, messages=MESSAGES) as s:
        s.get_final_message()
    for _ in c.beta.messages.create(model="my-claude", max_tokens=64, messages=MESSAGES, stream=True):
        pass
    c.messages.create(model="other", max_tokens=64, messages=MESSAGES)  # undeclared: Global
    assert all(r["path"].startswith("/anthropic/v1/messages") for r in azure.requests)
    assert azure.requests[0]["headers"]["api-key"] == CLIENT_KEY  # (what the SDK sends)
    got = rows(rec.ledger)
    assert [m for m, *_ in got] == ["my-claude"] * 3 + ["other"]
    assert [c for _, c, _, _ in got] == pytest.approx([CLAUDE_COST * 1.1] * 3 + [CLAUDE_COST])


def test_wrap_records_the_async_anthropic_foundry_client(azure, monkeypatch):
    import asyncio
    rec = recorder(monkeypatch, f"my-claude={CLAUDE}@us")
    azure.answer = "my-claude"  # the answer names the deployment: the declared model is priced
    c = prefixwise.wrap(anthropic.AsyncAnthropicFoundry(base_url=azure.url + "/anthropic/", api_key=CLIENT_KEY,
                                                        max_retries=0), recorder=rec)

    async def go():
        await c.messages.create(model="my-claude", max_tokens=64, messages=MESSAGES)
        async with c.messages.stream(model="my-claude", max_tokens=64, messages=MESSAGES) as s:
            await s.get_final_message()

    asyncio.run(go())
    got = rows(rec.ledger)
    assert [m for m, *_ in got] == ["my-claude"] * 2
    assert all(cost == pytest.approx(CLAUDE_COST * 1.1) for _, cost, _, _ in got)


def test_which_clients_are_azure_s():
    assert _azure_client(openai.AzureOpenAI(azure_endpoint="https://r.openai.azure.com", api_key="k",
                                            api_version="2024-10-21")) == {"deployment": None}
    assert _azure_client(openai.AzureOpenAI(azure_endpoint="https://r.openai.azure.com", azure_deployment="d",
                                            api_key="k", api_version="2024-10-21")) == {"deployment": "d"}
    assert _azure_client(anthropic.AnthropicFoundry(resource="r", api_key="k")) == {"deployment": None}
    # the v1 API with the plain OpenAI client, by its base URL
    assert _azure_client(openai.OpenAI(base_url="https://r.openai.azure.com/openai/v1/", api_key="k")) == \
        {"deployment": None}
    assert _azure_client(openai.OpenAI(api_key="k")) is None
    assert _azure_client(anthropic.Anthropic(api_key="k")) is None
    assert _azure_client(openai.OpenAI(base_url="https://openai.azure.com.example.org/v1", api_key="k")) is None


def test_wrap_of_a_plain_client_is_priced_as_before(azure, monkeypatch):
    rec = recorder(monkeypatch, "*=eu")
    c = prefixwise.wrap(openai.OpenAI(base_url=azure.url + "/openai/v1/", api_key="k", max_retries=0), recorder=rec)
    c.chat.completions.create(model=GPT, messages=MESSAGES)  # a local server: not an Azure host
    assert rows(rec.ledger)[0][1] == pytest.approx(GPT_COST)
