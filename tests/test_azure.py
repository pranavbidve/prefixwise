"""Azure: Azure OpenAI and Claude in Microsoft Foundry, recorded through `prefixwise serve` and
`prefixwise.wrap`, and priced in the zone each deployment is declared in (PREFIXWISE_AZURE_DEPLOYMENTS).

A request is Azure's only when the upstream for its provider is an Azure host; an /openai/... or
/anthropic/... path to any other upstream is handled as it always was.

No request reaches Azure, OpenAI or Anthropic: the SDKs and the proxy are pointed at a local server
with dummy keys (the proxy told that server is an Azure host where the test says so), and the tests of
what is sent to a real Azure host name capture the requests instead of sending them."""

import email.message
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import prefixwise
from prefixwise import nofollow
from prefixwise.collector import Collector
from prefixwise.engines import azure_host, url_host
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable, azure_endpoint, parse_azure_deployments, priced_as
from prefixwise.proxy import PrefixwiseProxy, azure_documents_usage, azure_route, azure_version_has_usage
from prefixwise.records import RecordError, TurnRecord
from prefixwise.sdk import Recorder, _azure_client
from test_proxy import post, run_proxy

T = PriceTable.load()
SETTING = "PREFIXWISE_AZURE_DEPLOYMENTS"
PROXY_KEY = "sk-proxy-own-dummy"  # PREFIXWISE_API_KEY (on Azure: the user's Azure key)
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
AZURE_HOSTS = ["https://my-resource.openai.azure.com", "https://my-resource.services.ai.azure.com",
               "https://my-resource.cognitiveservices.azure.com", "https://MY-RESOURCE.OPENAI.AZURE.COM.",
               "https://my-resource.openai.azure.us", "https://my-resource.services.ai.azure.us",
               "https://my-resource.cognitiveservices.azure.cn", "https://my-resource.openai.azure.cn",
               "https://my-resource.openai.azure。com", "https://my-resource.openai.azure．com"]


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
                anthropic = path.startswith(("/anthropic/", "/v1/messages"))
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
    """A proxy in front of the fake resource. on_azure: the proxy takes it for an Azure host (it is
    127.0.0.1; host recognition itself is tested against real names below)."""
    made = []

    def make(on_azure=True, **kw):
        kw.setdefault("mock", False)
        proxy, server, port = run_proxy(upstream_url=azure.url, **kw)
        if on_azure:
            proxy._azure_upstream = lambda provider: True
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


def send(port, path, body, headers=None, method="POST"):
    """A request, streamed or not: (status, raw body text, response headers)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def low(headers):
    return {k.lower(): v for k, v in headers.items()}


# -- the hosts ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", AZURE_HOSTS)
def test_azure_s_hosts_are_recognised_in_every_spelling(url):
    assert azure_host(url) and azure_host(url + "/openai/v1")


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "https://api.groq.com", "https://gw.azure-api.net",
                                 "http://litellm:4000", "https://openai.azure.com.example.org",
                                 "https://evil.com/x.openai.azure.com", "https://notopenai.azure.com", ""])
def test_other_hosts_are_not_azure_s(url):
    assert not azure_host(url)


def test_url_host_normalises_as_the_network_does():
    assert url_host("https://R.OpenAI.Azure.com./x") == "r.openai.azure.com"
    assert url_host("https://r.openai.azure。com") == "r.openai.azure.com"
    assert url_host("not a url") == ""


# -- the paths ---------------------------------------------------------------------------------------------

DEPLOYMENT = "/openai/deployments/my-gpt/chat/completions"
PATHS = {
    "/openai/v1/chat/completions": {"model": "my-gpt", "messages": MESSAGES},
    "/openai/v1/responses": {"model": "my-gpt", "input": "hi"},
    "/openai/responses": {"model": "my-gpt", "input": "hi"},  # AzureOpenAI's Responses path
    DEPLOYMENT: {"model": "my-gpt", "messages": MESSAGES},
    "/anthropic/v1/messages": {"model": "my-claude", "max_tokens": 64, "system": SYSTEM, "messages": MESSAGES},
}
GA = "?api-version=2024-10-21"
PREVIEW = "?api-version=2024-09-01-preview"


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


def test_an_azure_path_is_azure_s_only_when_the_upstream_is():
    azure = PrefixwiseProxy(upstream_url="https://r.openai.azure.com", mock=False, ledger_path=":memory:")
    assert azure.azure_route(DEPLOYMENT)["deployment"] == "my-gpt"
    assert azure.azure_route("/anthropic/v1/messages") is not None
    for other in ("https://api.groq.com", "https://api.deepseek.com", "https://gw.azure-api.net", "http://litellm:4000"):
        proxy = PrefixwiseProxy(upstream_url=other, mock=False, ledger_path=":memory:")
        assert proxy.azure_route("/openai/v1/chat/completions") is None and \
            proxy.azure_route("/anthropic/v1/messages") is None, other
    # one provider's upstream on Azure, the other's not (prefixwise run): each path by its own provider's
    mixed = PrefixwiseProxy(upstreams={"openai": "https://r.openai.azure.com/openai/v1",
                                       "anthropic": "https://api.anthropic.com"}, mock=False, ledger_path=":memory:")
    assert mixed.azure_route(DEPLOYMENT) is not None and mixed.azure_route("/anthropic/v1/messages") is None


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
@pytest.mark.parametrize("path", list(PATHS))
def test_serve_records_every_azure_path_and_forwards_it_to_the_same_path(proxied, azure, path, stream):
    proxy, port = proxied()
    body = {**PATHS[path], "stream": True} if stream else PATHS[path]
    query = GA if path == DEPLOYMENT else ""
    status, text, headers = send(port, path + query, body, {"api-key": CLIENT_KEY})
    assert status == 200
    [sent] = azure.requests
    assert sent["path"] == path + query  # the same path, its query string with it
    v1_chat = path == "/openai/v1/chat/completions"
    if stream and v1_chat:  # the one field added on Azure, where Azure documents it
        assert sent["body"] == {**body, "stream_options": {"include_usage": True}}
        assert '"usage"' not in text and "[DONE]" in text  # the client gets the stream it asked for
    else:
        assert sent["body"] == body  # as received (the GA deployment path's stream too)
    if stream:
        assert ("message_stop" if "anthropic" in path else "response.completed" if "responses" in path
                else "[DONE]") in text
    else:
        assert json.loads(text)["model"] == (CLAUDE if "anthropic" in path else GPT)
        assert headers["X-Prefixwise-Cause"]
    [(model, cost, cause, error)] = rows_when(proxy.ledger)
    assert model == body["model"] and error is None and cause  # the model column keeps the id as sent
    if stream and path == DEPLOYMENT:
        assert cost is None  # usage not asked for, none streamed: no cost, never a guess
        return
    want = CLAUDE_COST if "anthropic" in path else (
        GPT_COST if path.endswith("chat/completions") else T.request_cost(GPT, "openai", RESP_USAGE))
    assert cost == pytest.approx(want)  # undeclared: the Global rate


def test_the_deployment_path_names_the_model_when_the_body_does_not(proxied, azure, monkeypatch):
    monkeypatch.setenv(SETTING, "my-gpt=eu")
    proxy, port = proxied()
    body = {"messages": MESSAGES}  # curl to a deployment: no model in the body
    status, _, _ = send(port, DEPLOYMENT + GA, body)
    assert status == 200 and azure.requests[0]["body"] == body  # still none upstream
    [(model, cost, _, error)] = rows(proxy.ledger)
    assert model == "my-gpt" and error is None
    assert cost == pytest.approx(GPT_COST * 1.2)  # GPT-6 Sol, EU Data Zone


def test_the_deployment_on_the_path_prices_the_request_not_the_body_model(proxied, monkeypatch):
    monkeypatch.setenv(SETTING, "my-gpt=us,whatever=eu")
    proxy, port = proxied()
    send(port, DEPLOYMENT + GA, {"model": "whatever", "messages": MESSAGES})
    [(model, cost, _, _)] = rows(proxy.ledger)
    assert model == "whatever" and cost == pytest.approx(GPT_COST * 1.1)  # my-gpt's zone, not whatever's


def test_mock_answers_an_azure_path_of_an_azure_upstream():
    proxy, server, port = run_proxy(upstream_url="https://my-resource.openai.azure.com", mock=True)
    try:
        status, resp, _ = post(port, DEPLOYMENT + GA, {"messages": MESSAGES})
        assert status == 200 and resp["model"] == "my-gpt"
        status, resp, _ = post(port, "/anthropic/v1/messages", {**PATHS["/anthropic/v1/messages"]})
        assert status == 200 and resp["model"] == "my-claude"
        assert [m for m, *_ in rows(proxy.ledger)] == ["my-gpt", "my-claude"]
    finally:
        server.shutdown()


def test_count_tokens_and_other_azure_paths_pass_through_unrecorded(proxied, azure):
    proxy, port = proxied()
    for path in ("/anthropic/v1/messages/count_tokens", "/openai/deployments/my-gpt/embeddings" + GA,
                 "/openai/v1/embeddings"):
        status, text, _ = send(port, path, {"model": "m", "input": "hi"}, {"api-key": CLIENT_KEY})
        assert status == 200 and json.loads(text) == {"input_tokens": 12}
    assert [r["path"] for r in azure.requests] == ["/anthropic/v1/messages/count_tokens",
                                                   "/openai/deployments/my-gpt/embeddings" + GA,
                                                   "/openai/v1/embeddings"]
    assert rows(proxy.ledger) == []


def test_pass_through_on_a_foundry_path_is_anthropic_s(proxied, azure):
    """count_tokens on /anthropic/... to an Azure host: Anthropic's API, so it gets anthropic-version."""
    proxy, port = proxied()
    send(port, "/anthropic/v1/messages/count_tokens", {"model": "m", "messages": MESSAGES}, {"api-key": CLIENT_KEY})
    assert azure.requests[0]["headers"]["anthropic-version"]


# -- the same paths to another upstream: as on main ------------------------------------------------------

FOUNDRY_SDK = {"api-key": CLIENT_KEY, "x-api-key": CLIENT_KEY}  # what AnthropicFoundry sends


@pytest.mark.parametrize("path,headers", [
    ("/openai/v1/chat/completions", {"Authorization": ENTRA}),  # Groq serves this path
    (DEPLOYMENT + GA, {"Authorization": ENTRA}),
    ("/anthropic/v1/messages", FOUNDRY_SDK),  # DeepSeek, Moonshot and MiniMax serve this one
    ("/anthropic/v1/messages/count_tokens", FOUNDRY_SDK)])
def test_an_azure_shaped_path_to_another_upstream_is_handled_as_on_main(proxied, azure, path, headers):
    """Passed through unrecorded, with the proxy's key in place of the client's credentials: no Azure
    key or Entra token reaches another provider."""
    proxy, port = proxied(on_azure=False, api_key=PROXY_KEY)
    body = PATHS["/anthropic/v1/messages"] if "anthropic" in path else PATHS["/openai/v1/chat/completions"]
    status, _, _ = send(port, path, {**body, "stream": False}, headers)
    assert status == 200
    [sent] = azure.requests
    h = sent["headers"]
    assert sent["path"] == path and sent["body"] == {**body, "stream": False}
    assert CLIENT_KEY not in json.dumps(h) and "dummy-entra-token" not in json.dumps(h)
    if "anthropic" in path:
        assert h["x-api-key"] == PROXY_KEY and "authorization" not in h
    else:
        assert h["authorization"] == f"Bearer {PROXY_KEY}"
    assert "api-key" not in h
    assert rows(proxy.ledger) == []  # not recorded, as on main


def test_without_a_proxy_key_another_upstream_gets_the_client_s_headers_as_on_main(proxied, azure):
    proxy, port = proxied(on_azure=False)
    send(port, "/openai/v1/chat/completions", PATHS["/openai/v1/chat/completions"], {"Authorization": ENTRA,
                                                                                    "api-key": CLIENT_KEY})
    h = azure.requests[0]["headers"]
    assert h["authorization"] == ENTRA and "api-key" not in h  # api-key is not a header main passes


@pytest.mark.parametrize("path", ["/v1/chat/completions", DEPLOYMENT + GA, "/v1/messages/count_tokens"])
def test_pass_headers_api_key_is_honoured_for_any_upstream(proxied, azure, path, monkeypatch):
    """PREFIXWISE_PASS_HEADERS=api-key (a gateway that reads it: API Management, LiteLLM), as on main."""
    monkeypatch.setenv("PREFIXWISE_PASS_HEADERS", "api-key")
    proxy, port = proxied(on_azure=False, api_key=PROXY_KEY)
    body = PATHS["/anthropic/v1/messages"] if "messages" in path else PATHS["/openai/v1/chat/completions"]
    send(port, path, body, {"api-key": CLIENT_KEY})
    assert azure.requests[0]["headers"]["api-key"] == CLIENT_KEY


# -- credentials to an Azure upstream --------------------------------------------------------------------

AUTH = {"api-key": CLIENT_KEY, "x-api-key": CLIENT_KEY, "Authorization": ENTRA}


@pytest.mark.parametrize("path", ["/openai/v1/chat/completions", DEPLOYMENT + PREVIEW, "/anthropic/v1/messages",
                                  "/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_with_no_proxy_key_an_azure_upstream_gets_the_client_s_own_credentials(proxied, azure, path, stream):
    proxy, port = proxied()
    body = PATHS.get(path.partition("?")[0], PATHS["/anthropic/v1/messages" if "messages" in path
                                                  else "/openai/v1/chat/completions"])
    status, _, _ = send(port, path, {**body, "stream": stream}, AUTH)
    assert status == 200
    h = azure.requests[0]["headers"]
    assert (h["api-key"], h["x-api-key"], h["authorization"]) == (CLIENT_KEY, CLIENT_KEY, ENTRA)
    assert len(rows_when(proxy.ledger)) == 1


@pytest.mark.parametrize("path", ["/openai/v1/chat/completions", DEPLOYMENT + PREVIEW, "/anthropic/v1/messages",
                                  "/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_the_proxy_key_replaces_the_client_s_credentials_on_azure(proxied, azure, path, stream):
    """PREFIXWISE_API_KEY on an Azure upstream is the user's Azure key: sent as api-key, alone."""
    proxy, port = proxied(api_key=PROXY_KEY)
    body = PATHS.get(path.partition("?")[0], PATHS["/anthropic/v1/messages" if "messages" in path
                                                  else "/openai/v1/chat/completions"])
    status, _, _ = send(port, path, {**body, "stream": stream}, AUTH)
    assert status == 200
    h = azure.requests[0]["headers"]
    assert h["api-key"] == PROXY_KEY and "authorization" not in h and "x-api-key" not in h
    assert CLIENT_KEY not in json.dumps(h)


def test_two_azure_keys_are_two_caches():
    """Azure shares no prompt cache between subscriptions: a request's prefix is keyed by its api-key too."""
    proxy = PrefixwiseProxy(upstream_url="https://r.openai.azure.com", mock=True, ledger_path=":memory:")
    body = {"model": "my-gpt", "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES]}
    keys = [proxy.prepare_route("openai", dict(body), {"api-key": k}, azure=azure_route("/openai/v1/chat/completions"))
            ["facts"].prefix_key for k in ("key-of-one-subscription", "key-of-another", "key-of-another")]
    assert keys[0] != keys[1] and keys[1] == keys[2]


class Captured:
    """urllib.request.urlopen, replaced: keeps every request and answers it (or refuses the first
    `refuse` with a 400 carrying `message`), so nothing leaves the machine."""

    def __init__(self, refuse=0, message="Bad request."):
        self.requests, self.refuse, self.message = [], refuse, message

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        hdrs = email.message.Message()
        path = urllib.parse.urlsplit(req.full_url).path
        body = json.loads(req.data) if req.data else {}
        if self.refuse:
            self.refuse -= 1
            hdrs["Content-Type"] = "application/json"
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", hdrs,
                                         io.BytesIO(json.dumps({"error": {"message": self.message}}).encode()))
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
        return [low(dict(r.header_items())) for r in self.requests]


NAMED = "Unrecognized request argument supplied: stream_options"


@pytest.mark.parametrize("upstream", AZURE_HOSTS)
def test_the_proxy_key_goes_to_azure_as_api_key_alone_on_every_path(monkeypatch, upstream):
    sent = Captured()
    monkeypatch.setattr(nofollow, "urlopen", sent)
    proxy = PrefixwiseProxy(upstream_url=upstream, api_key=PROXY_KEY, mock=False, ledger_path=":memory:")
    client = AUTH
    gpt, claude = PATHS["/openai/v1/chat/completions"], PATHS["/anthropic/v1/messages"]
    # recorded, by an Azure path and by the client's own path; both providers
    for provider, body, route in (("openai", gpt, azure_route("/openai/v1/chat/completions")),
                                  ("openai", gpt, None), ("anthropic", claude, azure_route("/anthropic/v1/messages")),
                                  ("anthropic", claude, None)):
        result, _ = proxy.handle(provider, dict(body), low(client), azure=route)
        assert result["status"] == 200
    # streamed, and resent after a 400 that names the field Prefixwise added
    for refuse in (0, 1):
        sent.refuse, sent.message = refuse, NAMED
        for provider, body, path in (("openai", gpt, "/openai/v1/chat/completions"),
                                     ("anthropic", claude, "/anthropic/v1/messages")):
            ctx = proxy.prepare_route(provider, {**body, "stream": True}, low(client), azure=azure_route(path))
            status, lines, _, err = proxy.open_stream(ctx)
            assert status == 200 and lines is not None, err
            list(lines)
    # pass-through: an Azure path, and the usual paths (GET /v1/models, count_tokens) to the Azure host
    for method, path, body in (("POST", "/anthropic/v1/messages/count_tokens", b"{}"), ("GET", "/openai/v1/models", None),
                               ("GET", "/v1/models", None), ("POST", "/v1/messages/count_tokens", b"{}")):
        assert proxy.passthrough(method, path, body, low(client))[0] == 200
    assert len(sent.requests) == 13
    assert any(json.loads(r.data or b"{}").get("stream_options") for r in sent.requests)  # the resend was exercised
    for h, req in zip(sent.headers(), sent.requests):
        assert h["api-key"] == PROXY_KEY, req.full_url
        assert "authorization" not in h and "x-api-key" not in h and CLIENT_KEY not in json.dumps(h), req.full_url


@pytest.mark.parametrize("upstream,path,provider,url", [
    ("https://r.openai.azure.com/openai/v1", "/v1/chat/completions", "openai",
     "https://r.openai.azure.com/openai/v1/chat/completions"),
    ("https://r.services.ai.azure.com/anthropic", "/v1/messages", "anthropic",
     "https://r.services.ai.azure.com/anthropic/v1/messages")])
def test_the_key_in_the_environment_still_authenticates_an_azure_upstream(monkeypatch, upstream, path, provider, url):
    """Setups that worked on main: the resource as the upstream, the Azure key in PREFIXWISE_API_KEY,
    clients sending no key."""
    sent = Captured()
    monkeypatch.setattr(nofollow, "urlopen", sent)
    monkeypatch.setenv("PREFIXWISE_API_KEY", PROXY_KEY)
    proxy = PrefixwiseProxy(upstream_url=upstream, mock=False, ledger_path=":memory:")
    body = PATHS["/anthropic/v1/messages"] if provider == "anthropic" else PATHS["/openai/v1/chat/completions"]
    assert proxy.handle(provider, dict(body), {})[0]["status"] == 200
    ctx = proxy.prepare_route(provider, {**body, "stream": True}, {})
    list(proxy.open_stream(ctx)[1])
    assert [r.full_url for r in sent.requests] == [url, url]
    for h in sent.headers():
        assert h["api-key"] == PROXY_KEY and "authorization" not in h and "x-api-key" not in h
        assert (h.get("anthropic-version") is not None) == (provider == "anthropic")


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_request_built_for_an_azure_upstream_with_no_route_takes_its_rules(provider):
    proxy = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com/openai/v1", api_key=PROXY_KEY,
                            mock=False, ledger_path=":memory:")
    req = proxy._upstream_request(provider, {"model": "m"}, "rid", "s", low(AUTH))
    sent = low(dict(req.header_items()))
    assert sent["api-key"] == PROXY_KEY and "authorization" not in sent and "x-api-key" not in sent
    bare = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com/openai/v1", mock=False,
                           ledger_path=":memory:")
    sent = low(dict(bare._upstream_request(provider, {"model": "m"}, "rid", "s", low(AUTH)).header_items()))
    assert (sent["api-key"], sent["x-api-key"], sent["authorization"]) == (CLIENT_KEY, CLIENT_KEY, ENTRA)


def test_a_mixed_setup_sends_the_foundry_headers_to_the_other_provider_as_on_main(monkeypatch):
    """prefixwise run style: the OpenAI upstream on Azure, the Anthropic one Anthropic's. A Foundry client's
    request to the Anthropic one is Anthropic's, as on main: the proxy's key replaces the client's."""
    sent = Captured()
    monkeypatch.setattr(nofollow, "urlopen", sent)
    proxy = PrefixwiseProxy(upstreams={"openai": "https://r.openai.azure.com/openai/v1",
                                       "anthropic": "https://api.anthropic.com"}, api_key=PROXY_KEY, mock=False,
                            ledger_path=":memory:")
    proxy.passthrough("POST", "/anthropic/v1/messages/count_tokens", b"{}", low(FOUNDRY_SDK))
    proxy.handle("anthropic", dict(PATHS["/anthropic/v1/messages"]), low(FOUNDRY_SDK))
    for h, req in zip(sent.headers(), sent.requests):
        assert req.full_url.startswith("https://api.anthropic.com/")
        assert h["x-api-key"] == PROXY_KEY and "api-key" not in h and CLIENT_KEY not in json.dumps(h)


def test_a_non_azure_upstream_still_gets_the_proxy_s_key_as_before(monkeypatch):
    sent = Captured()
    monkeypatch.setattr(nofollow, "urlopen", sent)
    proxy = PrefixwiseProxy(upstream_url="https://api.example.com", api_key=PROXY_KEY, mock=False,
                            ledger_path=":memory:")
    proxy.handle("openai", dict(PATHS["/openai/v1/chat/completions"]), {"api-key": CLIENT_KEY})
    proxy.handle("anthropic", dict(PATHS["/anthropic/v1/messages"]), {"api-key": CLIENT_KEY})
    hs = sent.headers()
    assert hs[0]["authorization"] == f"Bearer {PROXY_KEY}" and hs[1]["x-api-key"] == PROXY_KEY
    assert all("api-key" not in h for h in hs)
    assert proxy._engine_auth() == {"Authorization": f"Bearer {PROXY_KEY}"}


@pytest.mark.parametrize("url", [u + "/openai/v1" for u in AZURE_HOSTS])
def test_the_engine_probe_and_readers_never_contact_azure(monkeypatch, url):
    from prefixwise import engines
    asked = []

    def urlopen(req, timeout=None):
        asked.append(req.full_url if hasattr(req, "full_url") else req)
        raise OSError("no network in tests")

    monkeypatch.setattr(nofollow, "urlopen", urlopen)
    info = engines.probe_upstream(url, api_key=PROXY_KEY)
    assert asked == [] and info["engine"] is None
    proxy = PrefixwiseProxy(upstream_url=url, api_key=PROXY_KEY, mock=False, ledger_path=":memory:")
    assert proxy._engine_auth() == {}
    engines.probe_upstream("http://127.0.0.1:9/v1", api_key="k")  # the control: a local upstream is asked
    assert asked


@pytest.mark.parametrize("url", ["https://us-east5-aiplatform.googleapis.com.", "https://AIPLATFORM.GOOGLEAPIS.COM",
                                 "https://claude.googleapis。com/v1/projects/p/locations/global/workspaces/w/invoke"])
def test_google_s_hosts_are_normalised_the_same_way(url):
    proxy = PrefixwiseProxy(upstream_url=url, api_key=PROXY_KEY, mock=False, ledger_path=":memory:")
    assert proxy._google_upstream("anthropic") and proxy._engine_auth() == {}
    req = proxy._upstream_request("anthropic", {"model": "m"}, "rid", "s", {"authorization": "Bearer g"})
    assert req.get_header("X-api-key") is None and req.get_header("Authorization") == "Bearer g"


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
        DEPLOYMENT + GA: {"model": GPT, "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES],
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


def test_the_same_bodies_elsewhere_are_changed_under_optimize(proxied, azure):
    """The control: to another upstream, by its own paths, the fixes and fields do apply."""
    proxy, port = proxied(on_azure=False, fixes="optimize,cache_key")
    body = {"model": CLAUDE, "max_tokens": 64, "system": SYSTEM, "messages": MESSAGES,
            "tools": [{"name": "zeta", "input_schema": {"type": "object"}}, {"name": "alpha", "input_schema": {}}]}
    send(port, "/v1/messages", body)
    assert azure.requests[0]["body"] != body and "diagnostics" in azure.requests[0]["body"]


# -- usage on a Chat Completions stream ----------------------------------------------------------------------

@pytest.mark.parametrize("path,asked", [
    ("/openai/v1/chat/completions", True),
    ("/openai/v1/chat/completions?api-version=preview", True),
    (DEPLOYMENT + "?api-version=2024-09-01-preview", True),
    (DEPLOYMENT + "?api-version=2025-04-01-preview", True),
    (DEPLOYMENT + "?api-version=2024-08-01-preview", False),
    (DEPLOYMENT + GA, False),
    (DEPLOYMENT + "?api-version=2024-06-01", False),
    (DEPLOYMENT, False)])
def test_usage_is_asked_for_only_where_azure_documents_stream_options(proxied, azure, path, asked):
    proxy, port = proxied()
    body = {"model": GPT, "messages": MESSAGES, "stream": True}
    status, text, _ = send(port, path, body)
    assert status == 200 and '"usage"' not in text  # the client's own stream either way
    assert ("stream_options" in azure.requests[0]["body"]) is asked
    [(_, cost, _, _)] = rows_when(proxy.ledger)
    assert (cost is not None) is asked


def test_where_azure_documents_usage():
    assert azure_documents_usage("/openai/v1/chat/completions")
    assert azure_documents_usage("/some/base/openai/v1/chat/completions")
    assert azure_documents_usage(DEPLOYMENT, "api-version=2024-09-01-preview")
    assert azure_documents_usage(DEPLOYMENT, "api-version=2026-01-01-preview")
    for query in ("api-version=2024-10-21", "api-version=2024-08-01-preview", "", "api-version=preview"):
        assert not azure_documents_usage(DEPLOYMENT, query), query
    assert not azure_documents_usage("/openai/v1/responses") and not azure_documents_usage("/openai/responses")
    assert azure_version_has_usage("2024-09-01-preview") and not azure_version_has_usage("2024-10-21")
    # the client's usual path to a v1 upstream is the v1 API's
    proxy = PrefixwiseProxy(upstream_url="https://r.openai.azure.com/openai/v1", mock=False, ledger_path=":memory:")
    ctx = proxy.prepare_route("openai", {"model": GPT, "messages": MESSAGES, "stream": True}, {})
    assert proxy._azure_usage_documented(ctx)


def test_an_error_that_does_not_name_stream_options_is_returned_and_sent_once(proxied, azure):
    azure.refuse = "Bad request."
    proxy, port = proxied()
    body = {"model": GPT, "messages": MESSAGES, "stream": True}
    status, text, _ = send(port, "/openai/v1/chat/completions", body)
    assert status == 400 and "Bad request." in text  # Azure's own error, as Azure sent it
    assert len(azure.requests) == 1


def test_an_error_that_names_stream_options_is_resent_as_the_client_sent_it(proxied, azure):
    azure.refuse = NAMED
    proxy, port = proxied()
    body = {"model": GPT, "messages": MESSAGES, "stream": True}
    status, text, _ = send(port, "/openai/v1/chat/completions", body)
    assert status == 200 and "[DONE]" in text
    assert [r["body"] for r in azure.requests] == [{**body, "stream_options": {"include_usage": True}}, body]
    send(port, "/openai/v1/chat/completions", body)  # the second time, it is no longer added
    azure.requests.clear()
    send(port, "/openai/v1/chat/completions", body)
    assert [r["body"] for r in azure.requests] == [body]


def test_a_client_that_asks_for_usage_gets_it(proxied, azure):
    proxy, port = proxied()
    body = {"model": GPT, "messages": MESSAGES, "stream": True, "stream_options": {"include_usage": True}}
    _, text, _ = send(port, DEPLOYMENT + GA, body)
    assert azure.requests[0]["body"] == body and '"usage"' in text
    [(_, cost, _, _)] = rows_when(proxy.ledger)
    assert cost == pytest.approx(GPT_COST)


# -- the setting -------------------------------------------------------------------------------------------

def test_the_setting_is_parsed():
    assert parse_azure_deployments(None) == {} and parse_azure_deployments("") == {}
    assert parse_azure_deployments(" my-gpt = eu , my-claude=claude-opus-5-5@US,*=global,mini=gpt-6.2-sol@apac ",
                                   prices=T) == {
        "my-gpt": ("eu", None), "my-claude": ("us", "claude-opus-5-5"), "*": ("global", None),
        "mini": ("apac", "gpt-6.2-sol")}


@pytest.mark.parametrize("bad", ["my-gpt", "my-gpt=", "=eu", "my-gpt=mars", "my-gpt=regional", "my-gpt=@eu",
                                 "my-gpt=gpt-6-sol@", "my-gpt=gpt 6@eu", "my gpt=eu", "my-gpt=a/b@eu",
                                 "a=eu,a=us", "my-gpt=eu=us", "my-gpt=gpt-6-sol@eu@us",
                                 "x=gpt-6.2-sool@apac", "*=gpt-4o@us"])
def test_a_malformed_setting_is_refused_at_startup(monkeypatch, bad):
    with pytest.raises(ValueError, match=SETTING):
        parse_azure_deployments(bad, prices=T)
    monkeypatch.setenv(SETTING, bad)
    with pytest.raises(ValueError, match=SETTING):
        PrefixwiseProxy(mock=True, ledger_path=":memory:")
    with pytest.raises(ValueError, match=SETTING):
        Recorder(":memory:")


def test_a_declared_model_is_checked_against_the_table_with_the_user_s_rows(monkeypatch, tmp_path):
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"models": {"gpt-4o": {"provider": "openai", "input": 2.5, "output": 10,
                                                        "cache_read": 1.25}}}))
    monkeypatch.setenv(SETTING, "old=gpt-4o@us")
    assert PrefixwiseProxy(mock=True, ledger_path=":memory:", prices=str(prices)).azure_deployments == \
        {"old": ("us", "gpt-4o")}


def test_a_gateway_log_replay_reads_no_setting_of_a_live_deployment(monkeypatch, tmp_path):
    from prefixwise.gateway_import import replay
    monkeypatch.setenv(SETTING, "not a setting")
    entry = {"start": 1.0, "end": 2.0, "provider": "openai", "api": "chat", "status": 200, "headers": {},
             "body": {"model": GPT, "messages": MESSAGES}, "response": chat_reply(GPT)}
    assert replay([entry], str(tmp_path / "g.db"))["imported"] == 1


def test_serve_refuses_a_malformed_setting_before_it_starts(monkeypatch, tmp_path):
    from prefixwise import cli, engines
    monkeypatch.setenv(SETTING, "my-gpt=mars")
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--port", "0", "--ledger", str(tmp_path / "l.db"), "--upstream",
                  "https://my-resource.openai.azure.com"])
    assert SETTING in str(exc.value) and "'my-gpt=mars'" in str(exc.value)
    # before anything is contacted: the engine probe of a non-Azure upstream is not sent
    probed = []
    monkeypatch.setattr(engines, "probe_upstream", lambda *a, **k: probed.append(a) or {
        "engine": None, "version": None, "publishes_events": None, "cache_report": None, "notes": []})
    with pytest.raises(SystemExit):
        cli.main(["serve", "--port", "0", "--ledger", str(tmp_path / "l.db"), "--upstream", "http://127.0.0.1:9"])
    assert probed == []
    monkeypatch.setenv(SETTING, "my-gpt=gpt-6.2-sool@eu")  # a declared model the table does not have
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--port", "0", "--ledger", str(tmp_path / "l.db"), "--upstream", "http://127.0.0.1:9"])
    assert "gpt-6.2-sool" in str(exc.value) and probed == []


class _Started(Exception):
    pass


def test_collect_starts_whatever_the_azure_setting(monkeypatch, tmp_path):
    """A collector prices by the zone each record carries: an edge's setting is not its to refuse."""
    from prefixwise.proxy import serve
    monkeypatch.setenv(SETTING, "not a setting")

    def ready(port):
        raise _Started

    with pytest.raises(_Started):
        serve(port=0, ledger_path=str(tmp_path / "c.db"), collect_only=True, quiet=True, ready=ready)


def test_check_starts_whatever_the_azure_setting(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFIXWISE_")}
    env.update({SETTING: "not a setting", "PYTHONPATH": str(Path(prefixwise.__file__).resolve().parents[1])})
    out = subprocess.run([sys.executable, "-m", "prefixwise", "check", "--allow-empty", "--", sys.executable, "-c",
                          "pass"], capture_output=True, text=True, cwd=tmp_path, env=env, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr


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
    """GPT-6 Sol, Global 2.00 / 0.20 / 2.50 / 10.00 (12-hour write 5.00), >272K 4.00 / 0.40 / 5.00 / 15.00
    (12-hour 10.00): the table's row, which equals Azure's Global Standard meters; Data Zone US 1.1x, EU 1.2x,
    no APAC Data Zone. GPT-6.2 Sol, Global 2.00 / 0.10 / 2.50 / 10.00, >272K 4.00 / 0.20 / 5.00 / 15.00:
    APAC 1.2x."""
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
    # the 12-hour write is scaled with the rest
    assert at("us", "gpt-6-sol")["cache_write_12h"] == pytest.approx(5.5)
    assert at("eu", "gpt-6-sol")["long_prompt"]["cache_write_12h"] == pytest.approx(12.0)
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
    # a model id with a "/" of its own keeps its zone
    assert azure_endpoint("azure/us/openai/gpt-6-sol") == "us"
    assert T.rates_for("azure/us/openai/gpt-6-sol")["input"] == pytest.approx(2.2)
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


def test_a_declared_model_of_another_provider_is_never_priced():
    assert priced_as("d", "gpt-4o-2024-08-06", azure_zone_of="us", azure_model=CLAUDE, prices=T,
                     provider="openai") == "azure/us/gpt-4o-2024-08-06"  # unpriced, not Claude's rates
    assert priced_as("d", "my-claude", azure_zone_of="us", azure_model=GPT, prices=T,
                     provider="anthropic") == "azure/us/my-claude"
    assert priced_as("d", "my-claude", azure_zone_of="us", azure_model=CLAUDE, prices=T,
                     provider="anthropic") == f"azure/us/{CLAUDE}"
    # and the edge does not carry one onto the record
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:", azure_deployments=f"*={CLAUDE}@us")
    assert proxy.azure_pricing("d", "openai") == {"azure_zone": "us"}
    assert proxy.azure_pricing("d", "anthropic") == {"azure_zone": "us", "azure_model": CLAUDE}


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


def test_a_global_deployment_with_no_model_puts_nothing_on_the_record():
    """It changes no price, so the record stays one an older collector reads."""
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:", azure_deployments=f"*=global,g={GPT}@global,u=us")
    assert proxy.azure_pricing("any", "openai") == {}
    assert proxy.azure_pricing("g", "openai") == {"azure_zone": "global", "azure_model": GPT}
    assert proxy.azure_pricing("u", "openai") == {"azure_zone": "us"}


def test_a_remote_collector_prices_the_zone_the_edge_declared(monkeypatch):
    """The edge knows the setting, the collector does not: the record carries the zone and the model."""
    from test_transport import collector_server, wait_for
    monkeypatch.delenv(SETTING, raising=False)
    coll, srv, url = collector_server()
    try:
        monkeypatch.setenv(SETTING, f"my-gpt={GPT}@eu")
        edge = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com", api_key="k", collector_url=url)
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


def test_a_fallback_s_declined_attempts_are_priced_in_the_zone_too():
    declined = {"type": "message", "model": "claude-opus-5", "input_tokens": 1000, "output_tokens": 50}
    usage = {**CLAUDE_USAGE, "iterations": [declined]}
    costs = []
    for zone in (None, "us"):
        c = Collector(Ledger(":memory:"), T)
        rec = TurnRecord(provider="anthropic", api="chat", model=CLAUDE, session_id="s", agent_id="a",
                         request_id="r1", usage=usage, response_model=CLAUDE, fallback_from="claude-opus-5",
                         azure_zone=zone)
        costs.append(c.ingest(rec)[1].cost)
    attempt = T.request_cost("claude-opus-5", "anthropic", declined)
    assert costs[0] == pytest.approx(CLAUDE_COST + attempt)
    assert costs[1] == pytest.approx((CLAUDE_COST + attempt) * 1.1)


# -- prefixwise.wrap ----------------------------------------------------------------------------------------

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")


def recorder(monkeypatch, setting):
    monkeypatch.setenv(SETTING, setting)
    return Recorder(":memory:")


def azure_openai(azure, cls=None, version="2024-09-01-preview", **kw):
    return (cls or openai.AzureOpenAI)(azure_endpoint=azure.url, api_key=CLIENT_KEY, api_version=version,
                                       max_retries=0, **kw)


def test_wrap_records_azure_openai_priced_in_the_deployment_s_zone(azure, monkeypatch):
    rec = recorder(monkeypatch, "my-gpt=eu,fixed=us")
    c = prefixwise.wrap(azure_openai(azure), recorder=rec)
    out = c.chat.completions.create(model="my-gpt", messages=MESSAGES)
    assert out.model == GPT
    for _ in c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True):
        pass
    c.responses.create(model="my-gpt", input="hi")
    q = "?api-version=2024-09-01-preview"
    assert [r["path"] for r in azure.requests] == [f"/openai/deployments/my-gpt/chat/completions{q}"] * 2 \
        + [f"/openai/responses{q}"]
    assert azure.requests[1]["body"]["stream_options"] == {"include_usage": True}  # a version that documents it
    got = rows(rec.ledger)
    assert [m for m, *_ in got] == ["my-gpt"] * 3
    assert [c for _, c, _, _ in got] == pytest.approx([GPT_COST * 1.2, GPT_COST * 1.2,
                                                        T.request_cost(GPT, "openai", RESP_USAGE) * 1.2])


@pytest.mark.parametrize("version", ["2024-10-21", "2024-06-01"])
def test_wrap_asks_azure_for_usage_on_every_version_as_it_always_has(azure, monkeypatch, version):
    """Unlike the proxy: wrap asks whatever the api-version, and a refusal that names the field costs no call."""
    rec = recorder(monkeypatch, "my-gpt=eu")
    c = prefixwise.wrap(azure_openai(azure, version=version), recorder=rec)
    chunks = list(c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True))
    assert azure.requests[0]["body"]["stream_options"] == {"include_usage": True}
    assert all(not getattr(ch, "usage", None) for ch in chunks)  # the caller's stream is the one it asked for
    assert rows(rec.ledger)[0][1] == pytest.approx(GPT_COST * 1.2)  # priced, in its zone
    # a server that refuses the field by name: the call is made again without it, and not asked again
    azure.refuse = NAMED
    azure.requests.clear()
    list(c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True))
    list(c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True))
    assert [("stream_options" in r["body"]) for r in azure.requests] == [True, False, False]
    assert all(r["path"].endswith(f"?api-version={version}") for r in azure.requests)


def test_wrap_takes_the_client_s_azure_deployment_on_chat_completions(azure, monkeypatch):
    rec = recorder(monkeypatch, "fixed=us,ignored=eu")
    c = prefixwise.wrap(azure_openai(azure, azure_deployment="fixed"), recorder=rec)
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
    c = prefixwise.wrap(azure_openai(azure, openai.AsyncAzureOpenAI), recorder=rec)

    async def go():
        await c.chat.completions.create(model="my-gpt", messages=MESSAGES)
        async for _ in await c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True):
            pass

    asyncio.run(go())
    got = rows(rec.ledger)
    assert len(got) == 2 and all(cost == pytest.approx(GPT_COST * 1.1) for _, cost, _, _ in got)


def test_wrap_raises_an_azure_400_that_does_not_name_stream_options_after_one_send(azure, monkeypatch):
    azure.refuse = "Bad request."
    rec = recorder(monkeypatch, "")
    c = prefixwise.wrap(azure_openai(azure), recorder=rec)
    with pytest.raises(openai.BadRequestError):
        c.chat.completions.create(model="my-gpt", messages=MESSAGES, stream=True)
    assert len(azure.requests) == 1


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
    def client(**kw):
        return openai.AzureOpenAI(azure_endpoint="https://r.openai.azure.com", api_key="k", **kw)
    assert _azure_client(client(api_version="2024-10-21")) == {"deployment": None}
    assert _azure_client(client(api_version="2024-09-01-preview", azure_deployment="d")) == {"deployment": "d"}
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


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_the_usual_paths_to_an_azure_upstream_are_azure_s(proxied, azure, path, monkeypatch):
    """A client of the usual paths (OpenAI's or Anthropic's base URL) to an Azure upstream: the body as
    received under --optimize, and the request priced in its deployment's declared zone."""
    monkeypatch.setenv(SETTING, "*=us")
    proxy, port = proxied(fixes="optimize,cache_key")
    anthropic = "messages" in path
    tools = ([{"name": "zeta", "input_schema": {"type": "object"}}, {"name": "alpha", "input_schema": {}}] if anthropic
             else [{"type": "function", "function": {"name": "zeta", "parameters": {}}},
                   {"type": "function", "function": {"name": "alpha", "parameters": {}}}])
    body = ({"model": CLAUDE, "max_tokens": 64, "system": SYSTEM, "messages": MESSAGES, "tools": tools} if anthropic
            else {"model": GPT, "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES], "tools": tools})
    for _ in range(3):
        assert send(port, path, body, {"X-Prefixwise-Session-Id": "s1"})[0] == 200
    assert [r["body"] for r in azure.requests] == [body] * 3
    costs = [c for _, c, _, _ in rows_when(proxy.ledger, 3)]
    assert costs == pytest.approx([(CLAUDE_COST if anthropic else GPT_COST) * 1.1] * 3)


def test_an_azure_route_handed_to_a_proxy_whose_upstream_is_not_azure_is_ignored(monkeypatch):
    sent = Captured()
    monkeypatch.setattr(nofollow, "urlopen", sent)
    proxy = PrefixwiseProxy(upstream_url="https://api.example.com", api_key=PROXY_KEY, mock=False,
                            ledger_path=":memory:", azure_deployments="*=eu")
    result, _ = proxy.handle("openai", dict(PATHS[DEPLOYMENT]), {}, azure=azure_route(DEPLOYMENT))
    assert result["status"] == 200
    [req] = sent.requests
    assert req.full_url == "https://api.example.com/v1/chat/completions"  # the provider's own path
    assert req.get_header("Authorization") == f"Bearer {PROXY_KEY}"
    assert rows(proxy.ledger)[0][1] == pytest.approx(GPT_COST)  # no zone: another upstream's price


def test_a_foundry_path_to_another_upstream_is_not_taken_for_anthropic_s(proxied, azure):
    """As on main: /anthropic/... is Anthropic's only by its headers there (no anthropic-version is added)."""
    proxy, port = proxied(on_azure=False, api_key=PROXY_KEY)
    send(port, "/anthropic/v1/messages/count_tokens", {"model": "m", "messages": MESSAGES}, {"api-key": CLIENT_KEY})
    h = azure.requests[0]["headers"]
    assert "anthropic-version" not in h and h["authorization"] == f"Bearer {PROXY_KEY}" and "x-api-key" not in h


def test_a_collector_never_prices_a_record_s_declared_model_of_another_provider():
    c = Collector(Ledger(":memory:"), T)
    rec = TurnRecord(provider="openai", api="chat", model="d", session_id="s", agent_id="a", request_id="r1",
                     usage=CHAT_USAGE, response_model="gpt-4o-2024-08-06", azure_zone="us", azure_model=CLAUDE)
    _, entry = c.ingest(TurnRecord.from_dict(rec.to_dict()))
    assert entry.cost is None  # the answer is not in the table, and Claude's rates are not an OpenAI request's


def test_a_declared_model_may_be_any_id_the_table_resolves_to_a_row():
    assert parse_azure_deployments("d=gpt-6-sol-2026-11-01@us,c=claude-haiku-4-5-20251001@us", prices=T) == {
        "d": ("us", "gpt-6-sol-2026-11-01"), "c": ("us", "claude-haiku-4-5-20251001")}
    for unknown in ("d=gpt-6-sool@us", "d=gpt-6-sol-pro@us", "d=my-deployment@us"):
        with pytest.raises(ValueError, match="not a model in the price table"):
            parse_azure_deployments(unknown, prices=T)
    # priced as its row, in the zone; and the provider check reads the row it resolves to
    assert T.rates_for(priced_as("d", "d", azure_zone_of="us", azure_model="gpt-6-sol-2026-11-01", prices=T,
                                 provider="openai"))["input"] == pytest.approx(2.2)
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:", azure_deployments="*=claude-haiku-4-5-20251001@us")
    assert proxy.azure_pricing("d", "anthropic") == {"azure_zone": "us", "azure_model": "claude-haiku-4-5-20251001"}
    assert proxy.azure_pricing("d", "openai") == {"azure_zone": "us"}
    assert priced_as("d", "gpt-4o", azure_zone_of="us", azure_model="claude-haiku-4-5-20251001", prices=T,
                     provider="openai") == "azure/us/gpt-4o"


def test_a_declared_model_of_the_other_provider_is_warned_of_once_per_deployment(capsys):
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:", azure_deployments=f"*={CLAUDE}@us")
    for deployment in ("d1", "d1", "d2", "d1", "d2"):
        assert proxy.azure_pricing(deployment, "openai") == {"azure_zone": "us"}
    proxy.azure_pricing("d3", "anthropic")  # its own provider's: no warning
    err = capsys.readouterr().err
    assert err.count(f"prefixwise: {SETTING}:") == 2
    assert "'d1'" in err and "'d2'" in err and "'d3'" not in err and CLAUDE in err


def test_the_api_version_is_matched_whatever_its_case():
    assert azure_version_has_usage("2024-10-01-Preview") and azure_version_has_usage("2024-10-01-PREVIEW")
    assert azure_documents_usage(DEPLOYMENT, "api-version=2024-10-01-Preview")
    assert not azure_version_has_usage("2024-08-01-Preview")


def test_a_declared_model_whose_price_has_lapsed_still_starts(tmp_path):
    """Validity dates (a promotional price) make a request unpriced, not the setting malformed."""
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"models": {"promo-model": {"provider": "openai", "input": 1, "output": 2,
                                                             "cache_read": 0.1, "valid_until": "2020-01-01"}}}))
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:", prices=str(prices), azure_deployments="d=promo-model@us")
    assert proxy.azure_deployments == {"d": ("us", "promo-model")}


@pytest.mark.parametrize("model", ["claude-haiku-3", "claude-opus-1", "claude-opus-9-9", "claude-opus-5-6",
                                   "claude-haiku-5"])
def test_a_declared_model_is_never_the_nearest_of_its_family(monkeypatch, model):
    """A model of a listed family that has no row of its own is refused, not priced as a neighbour."""
    entry = f"mini={model}@us"
    with pytest.raises(ValueError, match=SETTING) as exc:
        parse_azure_deployments(entry, prices=T)
    assert repr(entry) in str(exc.value)
    monkeypatch.setenv(SETTING, entry)
    with pytest.raises(ValueError, match=SETTING):
        PrefixwiseProxy(mock=True, ledger_path=":memory:")
    assert T.row_of(model) == (None, None) and T.resolve(model)[2]  # (the report's approximation is untouched)


@pytest.mark.parametrize("model,row", [("gpt-6-sol-2026-11-01", "gpt-6-sol"),
                                       ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
                                       ("us.anthropic.claude-opus-5-5-v1:0", "claude-opus-5-5"),
                                       ("gpt-6-sol", "gpt-6-sol")])
def test_exact_dated_and_cloud_ids_are_accepted_as_their_row(model, row):
    assert parse_azure_deployments(f"d={model}@us", prices=T) == {"d": ("us", model)}
    assert T.row_of(model)[0] == row


class _After(__import__("datetime").date):
    """2026-12-01: the day after a promotional price that ended on 2026-11-30."""

    @classmethod
    def today(cls):
        return __import__("datetime").date(2026, 12, 1)


def test_an_answer_whose_row_has_no_rate_today_stays_unpriced(monkeypatch):
    """The declared model stands in only for an answer the table has no row for, not one whose price ended."""
    import prefixwise.pricing as pricing
    # GPT-5.6 Sol as it was until 2026-11-30, with its promotion's end date (the built-in row has none now)
    P = PriceTable(models={**T.models, "gpt-5.6-sol": {**T.models["gpt-5.6-sol"], "valid_until": "2026-11-30"}},
                   as_of=T.as_of, sources=T.sources)
    monkeypatch.setattr(pricing, "date", _After)
    assert P.rates_for("gpt-5.6-sol") is None and P.rates_for("gpt-5.6-terra") is not None
    assert parse_azure_deployments("d=gpt-5.6-terra@us", prices=P) == {"d": ("us", "gpt-5.6-terra")}
    priced = priced_as("d", "gpt-5.6-sol", azure_zone_of="us", azure_model="gpt-5.6-terra", prices=P,
                       provider="openai")
    assert priced == "azure/us/gpt-5.6-sol" and P.request_cost(priced, "openai", CHAT_USAGE) is None
    c = Collector(Ledger(":memory:"), P)
    rec = TurnRecord(provider="openai", api="chat", model="d", session_id="s", agent_id="a", request_id="r1",
                     usage=CHAT_USAGE, response_model="gpt-5.6-sol", azure_zone="us", azure_model="gpt-5.6-terra")
    assert c.ingest(rec)[1].cost is None
    # an answer the table has no row for at all is priced as the declared model, as before
    rec.request_id, rec.response_model = "r2", "my-deployment-name"
    assert c.ingest(rec)[1].cost == pytest.approx(P.request_cost("azure/us/gpt-5.6-terra", "openai", CHAT_USAGE))


def test_the_warned_deployments_are_capped(monkeypatch, capsys):
    """The cap bounds memory, not the warnings: each new deployment is warned of."""
    import prefixwise.pricing as pricing_mod
    monkeypatch.setattr(pricing_mod, "AZURE_WARNED_MAX", 5)
    proxy = PrefixwiseProxy(mock=True, ledger_path=":memory:", azure_deployments=f"*={CLAUDE}@us")
    for i in range(8):
        proxy.azure_pricing(f"d{i}", "openai")
    assert len(proxy._azure_warned) == 5
    assert capsys.readouterr().err.count(f"prefixwise: {SETTING}:") == 8
    proxy.azure_pricing("d7", "openai")  # the newest: still remembered, no second warning
    assert capsys.readouterr().err.count(f"prefixwise: {SETTING}:") == 0
    proxy.azure_pricing("d0", "openai")  # the oldest, forgotten: warned of again
    assert capsys.readouterr().err.count(f"prefixwise: {SETTING}:") == 1


def test_the_report_names_an_approximation_on_azure_rows_by_the_model_priced(tmp_path):
    """On Azure the model column is the deployment: the note reads the id the row was priced by."""
    from prefixwise.findings import findings
    usage = {"input_tokens": 1000, "output_tokens": 10, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    ledger = Ledger(str(tmp_path / "r.db"))
    c = Collector(ledger, T)
    for i, (model, answered, zone, declared) in enumerate([
            ("claude-opus-5-6", "claude-opus-5-6", None, None),  # not Azure's: as before
            ("dep2", "claude-opus-5-6", "us", None),  # Azure, answered by a model priced by approximation
            ("dep3", CLAUDE, "us", None),  # Azure, exact
            ("claude-opus-5-7", CLAUDE, "us", None),  # a deployment named like a model, answered exactly
            ("claude-opus-5-8", "claude-opus-5-8", "us", CLAUDE)]):  # one that echoes its name, declared exact
        rec = TurnRecord(provider="anthropic", api="chat", model=model, session_id=f"s{i}", agent_id="a",
                         request_id=f"r{i}", usage=usage, response_model=answered, azure_zone=zone, azure_model=declared)
        c.ingest(TurnRecord.from_dict(rec.to_dict()))
    with ledger.reader() as conn:
        assert conn.execute("SELECT model, priced_model FROM entries ORDER BY id").fetchall() == [
            ("claude-opus-5-6", None), ("dep2", "azure/us/claude-opus-5-6"), ("dep3", f"azure/us/{CLAUDE}"),
            ("claude-opus-5-7", f"azure/us/{CLAUDE}"), ("claude-opus-5-8", f"azure/us/{CLAUDE}")]
    assert findings(ledger, prices=T)["approximate_prices"] == [("claude-opus-5-6", "claude-opus-5-5"),
                                                                ("dep2 (claude-opus-5-6)", "claude-opus-5-5")]


def test_the_report_reads_a_ledger_from_before_the_priced_model_column():
    import contextlib
    import sqlite3
    from prefixwise.findings import _priced_by

    class Old:
        @contextlib.contextmanager
        def reader(self):
            conn = sqlite3.connect(":memory:")
            conn.execute("CREATE TABLE entries (model TEXT, cost REAL, recorded_at REAL)")
            yield conn

    assert _priced_by(Old(), None, None) == {}


FOUNDRY_USAGE = {"input_tokens": 1000, "output_tokens": 10, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0}


def _foundry(c, i, deployment, answered, declared):
    rec = TurnRecord(provider="anthropic", api="chat", model=deployment, session_id=f"s{i}", agent_id="a",
                     request_id=f"r{i}", usage=FOUNDRY_USAGE, response_model=answered, azure_zone="us",
                     azure_model=declared)
    return c.ingest(TurnRecord.from_dict(rec.to_dict()))[1]


def test_a_response_the_table_places_is_priced_as_itself_never_as_the_declared_model(tmp_path):
    """The response first: a model of a listed family is priced as that family's row (and the report says
    so), not as another model declared behind the deployment; the declared one stands in only for an
    answer the table cannot place at all."""
    from prefixwise.findings import findings
    ledger = Ledger(str(tmp_path / "r.db"))
    c = Collector(ledger, T)
    opus = _foundry(c, 0, "depB", "claude-opus-5-6", "claude-sonnet-5")  # an Opus answered: not Sonnet's price
    assert opus.cost == pytest.approx(T.request_cost("azure/us/claude-opus-5-5", "anthropic", FOUNDRY_USAGE))
    assert opus.cost != pytest.approx(T.request_cost("azure/us/claude-sonnet-5", "anthropic", FOUNDRY_USAGE))
    named = _foundry(c, 1, "depD", "depD", "claude-sonnet-5")  # the response names the deployment
    assert named.cost == pytest.approx(T.request_cost("azure/us/claude-sonnet-5", "anthropic", FOUNDRY_USAGE))
    exact = _foundry(c, 2, "depE", CLAUDE, "claude-sonnet-5")  # an exact answer: as itself
    assert exact.cost == pytest.approx(T.request_cost(f"azure/us/{CLAUDE}", "anthropic", FOUNDRY_USAGE))
    with ledger.reader() as conn:
        assert [p for (p,) in conn.execute("SELECT priced_model FROM entries ORDER BY id")] == [
            "azure/us/claude-opus-5-6", "azure/us/claude-sonnet-5", f"azure/us/{CLAUDE}"]
    assert findings(ledger, prices=T)["approximate_prices"] == [("depB (claude-opus-5-6)", "claude-opus-5-5")]


def test_a_collector_ignores_a_declared_model_its_table_does_not_name(capsys):
    c = Collector(Ledger(":memory:"), T)
    for i, deployment in enumerate(("mini", "mini", "other")):
        entry = _foundry(c, i, deployment, deployment, "claude-haiku-3")  # from an edge that did not check
        assert entry.cost is None  # not priced as Haiku 4.5 by family: the deployment's name is unpriced
    err = capsys.readouterr().err
    assert err.count("declares 'claude-haiku-3'") == 2 and "'mini'" in err and "'other'" in err
    # the zone still applies, and a model the table names is used
    entry = _foundry(c, 9, "mini", "mini", "claude-haiku-4-5-20251001")
    assert entry.cost == pytest.approx(T.request_cost("claude-haiku-4-5", "anthropic", FOUNDRY_USAGE))


def test_priced_model_reaches_a_sink_only_on_the_rows_that_have_one(tmp_path):
    from prefixwise.ledger import LedgerEntry
    from prefixwise.sinks import JSONLSink, row_dict
    plain = LedgerEntry(session_id="s", agent_id="a", provider="openai", model=GPT, cause="none", prompt_tokens=1,
                        cached_tokens=0, avoidable_tokens=0, avoidable_cost=None)
    azure = LedgerEntry(session_id="s", agent_id="a", provider="openai", model="dep", cause="none", prompt_tokens=1,
                        cached_tokens=0, avoidable_tokens=0, avoidable_cost=None, priced_model=f"azure/eu/{GPT}")
    assert "priced_model" not in row_dict(plain) and row_dict(azure)["priced_model"] == f"azure/eu/{GPT}"
    assert row_dict(plain)["missed_cost"] is None  # (JSONL keeps schema 9's keys; see test_sinks)
    sink = JSONLSink(str(tmp_path / "rows.jsonl"))
    sink.record(plain)
    sink.record(azure)
    sink.close()
    lines = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert "priced_model" not in lines[0] and lines[1]["priced_model"] == f"azure/eu/{GPT}"


def test_new_rows_are_stamped_with_the_schema_and_carry_the_column(tmp_path):
    from prefixwise.ledger import SCHEMA_VERSION
    assert SCHEMA_VERSION == 15  # (11: divergence_offset/_span; 12: instructions_uncached_tokens/_cost; 13: rebuild; 14: waited_on;
    # 15: team, org, project, edge)
    ledger = Ledger(str(tmp_path / "s.db"))
    _foundry(Collector(ledger, T), 0, "dep", CLAUDE, None)
    with ledger.reader() as conn:
        assert "priced_model" in {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        assert conn.execute("SELECT schema_version, priced_model FROM entries").fetchall() == [
            (SCHEMA_VERSION, f"azure/us/{CLAUDE}")]


def test_a_google_cloud_id_with_at_cannot_be_declared_and_the_error_says_what_to_write():
    with pytest.raises(ValueError, match=SETTING) as exc:
        parse_azure_deployments("d=claude-opus-5-5@20261001@us", prices=T)
    assert "'claude-opus-5-5-20261001'" in str(exc.value)
    assert parse_azure_deployments("d=claude-opus-5-5-20261001@us", prices=T) == {"d": ("us", "claude-opus-5-5-20261001")}


@pytest.mark.parametrize("deployment,declared,provider,answered", [
    ("claude-haiku-5", "claude-haiku-5-5", "anthropic", "claude-haiku-5"),  # a family name: would be Haiku 4.5
    ("claude-haiku-4-5", "claude-haiku-5-5", "anthropic", "claude-haiku-4-5"),  # an exact row: would be Haiku 4.5
    ("claude-opus-5", "claude-opus-5-5", "anthropic", "claude-opus-5"),
    ("gpt-5.6-sol", "gpt-6-sol", "openai", "gpt-5.6-sol"),
    ("Claude-Opus-5", "claude-opus-5-5", "anthropic", "claude-opus-5"),  # any case
    ("claude-opus-5 ", "claude-opus-5-5", "anthropic", "claude-opus-5")])  # trimmed
def test_a_response_that_echoes_the_deployment_is_priced_as_the_declared_model(deployment, declared, provider,
                                                                                 answered, capsys):
    usage = FOUNDRY_USAGE if provider == "anthropic" else CHAT_USAGE
    c = Collector(Ledger(":memory:"), T)
    rec = TurnRecord(provider=provider, api="chat", model=deployment, session_id="s", agent_id="a", request_id="r",
                     usage=usage, response_model=answered, azure_zone="us", azure_model=declared)
    entry = c.ingest(TurnRecord.from_dict(rec.to_dict()))[1]
    assert entry.cost == pytest.approx(T.request_cost(f"azure/us/{declared}", provider, usage))
    assert entry.priced_model == f"azure/us/{declared}"
    assert "is declared" not in capsys.readouterr().err  # an echo is no passed-over declaration


def test_the_edge_tells_an_echo_by_the_deployment_in_the_url():
    """The deployment path names the deployment in the URL and the body another model: a response that
    echoes the URL's deployment names no model either."""
    proxy = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com", mock=False, ledger_path=":memory:",
                            azure_deployments="claude-haiku-4-5=gpt-6-sol@us")
    proxy._forward = lambda *a, **k: (200, chat_reply("claude-haiku-4-5"))  # (a deployment named oddly, echoed)
    body = {"model": "something-else", "messages": MESSAGES}
    _, entry = proxy.handle("openai", body, {}, azure=azure_route("/openai/deployments/claude-haiku-4-5/chat/completions"))
    assert entry.model == "something-else" and entry.priced_model == "azure/us/gpt-6-sol"
    assert entry.cost == pytest.approx(GPT_COST * 1.1)
    rec = TurnRecord(provider="openai", api="chat", model="m", session_id="s", agent_id="a", request_id="r")
    assert "azure_deployment" not in rec.to_dict()  # left out when None, as the other Azure fields
    rec.azure_zone, rec.azure_deployment = "us", "d"
    assert TurnRecord.from_dict(rec.to_dict()).azure_deployment == "d"
    with pytest.raises(RecordError, match="azure_deployment"):
        TurnRecord.from_dict({**rec.to_dict(), "azure_deployment": 5})


def test_a_declared_model_passed_over_for_another_answer_is_warned_of_once_per_deployment(capsys):
    c = Collector(Ledger(":memory:"), T)
    for i, deployment in enumerate(("depB", "depB", "depC")):
        entry = _foundry(c, i, deployment, "claude-opus-5-6", "claude-sonnet-5")
        assert entry.priced_model == "azure/us/claude-opus-5-6"  # the answer, by family (and flagged)
    _foundry(c, 7, "depE", "claude-sonnet-5-20261001", "claude-sonnet-5")  # the declared row itself: no warning
    err = capsys.readouterr().err
    assert err.count("is declared 'claude-sonnet-5', but its response names 'claude-opus-5-6'") == 2
    assert "'depB'" in err and "'depC'" in err and "'depE'" not in err


def test_an_edge_with_a_remote_collector_warns_of_a_passed_over_declaration_too(capsys):
    from prefixwise.transport import RemoteCollector, Sender
    edge = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                           azure_deployments="depB=claude-sonnet-5@us", collector_url="")
    edge.collector = RemoteCollector(Sender("http://127.0.0.1:1", queue_size=5, max_attempts=1, timeout=0.2), T)
    edge._forward = lambda *a, **k: (200, claude_reply("claude-opus-5-6"))
    body = {"model": "depB", "max_tokens": 8, "messages": MESSAGES}
    for _ in range(2):
        edge.handle("anthropic", dict(body), {}, azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    err = capsys.readouterr().err
    assert err.count("deployment 'depB' is declared 'claude-sonnet-5', but its response names 'claude-opus-5-6'") == 1
    # one process with its own collector warns once, not twice
    local = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                            azure_deployments="depB=claude-sonnet-5@us", collector_url="")
    local._forward = edge._forward
    local.handle("anthropic", dict(body), {}, azure=azure_route("/anthropic/v1/messages"))
    assert capsys.readouterr().err.count("is declared 'claude-sonnet-5'") == 1


def test_the_collector_s_warned_deployments_are_capped_as_the_edge_s(monkeypatch, capsys):
    import prefixwise.pricing as pricing_mod
    monkeypatch.setattr(pricing_mod, "AZURE_WARNED_MAX", 3)
    c = Collector(Ledger(":memory:"), T)
    for i in range(5):
        _foundry(c, i, f"d{i}", f"d{i}", "claude-haiku-3")  # a declared model the table does not name
    assert len(c._azure_warned) == 3
    assert capsys.readouterr().err.count("declares 'claude-haiku-3'") == 5
    _foundry(c, 5, "d4", "d4", "claude-haiku-3")  # the newest: still remembered
    assert capsys.readouterr().err.count("declares 'claude-haiku-3'") == 0
    _foundry(c, 6, "d0", "d0", "claude-haiku-3")  # the oldest, forgotten: warned of again
    assert capsys.readouterr().err.count("declares 'claude-haiku-3'") == 1


def test_wrap_tells_an_echo_by_the_client_s_azure_deployment(azure, monkeypatch):
    """AzureOpenAI(azure_deployment=...) sends its deployment in the URL and the caller's model in the body:
    a response that echoes the deployment is priced as the model declared behind it."""
    rec = recorder(monkeypatch, "claude-haiku-4-5=gpt-6-sol@us")
    azure.answer = "claude-haiku-4-5"  # (an oddly named deployment, echoed)
    c = prefixwise.wrap(azure_openai(azure, azure_deployment="claude-haiku-4-5"), recorder=rec)
    c.chat.completions.create(model="ignored", messages=MESSAGES)
    [(model, cost, _, _)] = rows(rec.ledger)
    assert model == "ignored" and cost == pytest.approx(GPT_COST * 1.1)


# -- #210: a response of the declared model's family that the table has no row for ------------------------

HAIKU = "claude-haiku-5-5"
SUBSTITUTED = "which the price table has no row for; priced as the declared model"


def test_a_response_of_the_declared_model_s_family_is_priced_as_the_declared_model(capsys):
    """claude-haiku-5 has no row; the family approximation alone would price it as Haiku 4.5, ten times
    Haiku 5.5's rates. Declared Haiku 5.5, of the same family, it is priced as Haiku 5.5 in its zone;
    the declaration was not passed over, and the substitution is warned of once per deployment."""
    assert T.row_of("claude-haiku-5") == (None, None) and T.resolve("claude-haiku-5")[0] == "claude-haiku-4-5"
    assert priced_as("depH", "claude-haiku-5", azure_zone_of="us", azure_model=HAIKU, prices=T,
                     provider="anthropic", deployment="depH") == f"azure/us/{HAIKU}"
    c = Collector(Ledger(":memory:"), T)
    for i in range(2):
        entry = _foundry(c, i, "depH", "claude-haiku-5", HAIKU)  # through to_dict/from_dict, as a remote one gets it
        assert entry.priced_model == f"azure/us/{HAIKU}"
        assert entry.cost == pytest.approx(T.request_cost(f"azure/us/{HAIKU}", "anthropic", FOUNDRY_USAGE))
        assert entry.cost == pytest.approx(T.request_cost(HAIKU, "anthropic", FOUNDRY_USAGE) * 1.1)  # the US zone
    old = T.request_cost("azure/us/claude-haiku-5", "anthropic", FOUNDRY_USAGE)  # what it was priced at before
    assert old == pytest.approx(entry.cost * 10 / 1.1)
    # any id the table reads as that family: dated, cloud-prefixed, Google Cloud's @default; and a declared
    # id that is a dated one
    for answered in ("claude-haiku-5-20261001", "us.anthropic.claude-haiku-5-v1:0", "claude-haiku-5@default"):
        assert priced_as("d", answered, azure_zone_of="us", azure_model=HAIKU, prices=T) == f"azure/us/{HAIKU}"
    assert priced_as("d", "claude-haiku-4-9", azure_zone_of="eu", azure_model="claude-haiku-5-5-20261001",
                     prices=T) == "azure/eu/claude-haiku-5-5-20261001"
    # a declared model older than the response is not substituted (see the version-direction test)
    assert priced_as("d", "claude-haiku-5", azure_zone_of="eu", azure_model="claude-haiku-4-5-20251001",
                     prices=T) == "azure/eu/claude-haiku-5"
    err = capsys.readouterr().err
    assert "is declared" not in err
    assert err.count(SUBSTITUTED) == 1
    assert (f"prefixwise: {SETTING}: deployment 'depH': the response names 'claude-haiku-5', which the price "
            f"table has no row for; priced as the declared model '{HAIKU}', of the same family") in err


def test_the_report_does_not_list_a_family_response_priced_as_the_declared_model(tmp_path):
    """A known limitation: the id priced is the declared model's exact row, and the ledger does not keep
    the model the response named, so the related-rate note cannot list the row (the warning names it)."""
    from prefixwise.findings import findings
    ledger = Ledger(str(tmp_path / "r.db"))
    c = Collector(ledger, T)
    _foundry(c, 0, "depH", "claude-haiku-5", HAIKU)
    _foundry(c, 1, "depB", "claude-opus-5-6", "claude-sonnet-5")  # another family: flagged, as before
    assert findings(ledger, prices=T)["approximate_prices"] == [("depB (claude-opus-5-6)", "claude-opus-5-5")]


def test_the_other_cases_on_a_deployment_declared_in_a_family_are_unchanged(capsys):
    c = Collector(Ledger(":memory:"), T)
    # an echo of the deployment: the declared model
    assert _foundry(c, 0, "claude-haiku-5", "claude-haiku-5", HAIKU).priced_model == f"azure/us/{HAIKU}"
    # a row of its own, even of the same family: that row, and the declaration is passed over
    assert _foundry(c, 1, "depS", "claude-haiku-4-5", HAIKU).priced_model == "azure/us/claude-haiku-4-5"
    # nothing the table can place: the declared model
    assert _foundry(c, 2, "depN", "my-own-name", HAIKU).priced_model == f"azure/us/{HAIKU}"
    # another family that the table lists: that family's nearest row, as before (an Opus is not a Sonnet)
    opus = _foundry(c, 3, "depB", "claude-opus-5-6", "claude-sonnet-5")
    assert opus.priced_model == "azure/us/claude-opus-5-6"
    assert opus.cost == pytest.approx(T.request_cost("azure/us/claude-opus-5-5", "anthropic", FOUNDRY_USAGE))
    # a variant (-fast) is no bare family id: the table cannot place it, so the declared model (step 4)
    assert T.resolve("claude-haiku-5-fast")[0] is None
    assert _foundry(c, 4, "depV", "claude-haiku-5-fast", HAIKU).priced_model == f"azure/us/{HAIKU}"
    err = capsys.readouterr().err
    assert "'depS' is declared 'claude-haiku-5-5', but its response names 'claude-haiku-4-5'" in err
    assert "'depB' is declared 'claude-sonnet-5', but its response names 'claude-opus-5-6'" in err
    assert err.count("is declared") == 2
    assert SUBSTITUTED not in err  # none of these is a substitution


def test_the_family_is_the_table_s_family_approximation():
    """`in_family_of` reads the rows the family approximation picks from: Claude's families only."""
    assert T.in_family_of("claude-haiku-5", HAIKU) and T.in_family_of("claude-haiku-5", "claude-haiku-4-5")
    assert not T.in_family_of("claude-haiku-5", "claude-sonnet-5")
    assert not T.in_family_of("claude-haiku-5-fast", HAIKU)  # not a bare id: no family
    assert not T.in_family_of("claude-haiku-5", None)
    # Google Cloud's @default names the family's model too (and a version suffix, behind a cloud prefix)
    assert T.resolve("claude-opus-5-6@default") == ("claude-opus-5-5", T.models["claude-opus-5-5"], True)
    assert T.in_family_of("claude-opus-5-6@default", "claude-opus-5-5")
    assert T.covers_in_family("claude-opus-5-2@default", "claude-opus-5-5")
    assert T.resolve("us.anthropic.claude-opus-5-6-v1:0")[0] == "claude-opus-5-5"
    # the version direction: the row at the response's version or newer
    assert T.covers_in_family("claude-haiku-5", HAIKU) and T.covers_in_family("claude-haiku-5-05", HAIKU)
    assert not T.covers_in_family("claude-haiku-6", "claude-haiku-4-5")
    assert not T.covers_in_family("claude-haiku-5", "claude-sonnet-5") and not T.covers_in_family("x", HAIKU)
    # a dated row (a price file's claude-opus-4-20250514) is the version it dates, not minor 20250514:
    # it does not cover a newer response such as claude-opus-4-9, and is not the "newest" 4.x
    dated = PriceTable(models={"claude-opus-4-20250514": T.models["claude-opus-4"],
                               "claude-opus-4-8": T.models["claude-opus-4-8"]}, as_of="x", sources=["t"])
    assert dated._family_rows("opus") == {"claude-opus-4-20250514": (4, 0), "claude-opus-4-8": (4, 8)}
    assert not dated.covers_in_family("claude-opus-4-9", "claude-opus-4-20250514")
    assert dated.covers_in_family("claude-opus-4", "claude-opus-4-20250514")
    assert dated.resolve("claude-opus-4-9")[0] == "claude-opus-4-8"
    # OpenAI's ids have no family approximation: GPT-6's rows are not grouped, so an unknown GPT-6 id is
    # placed by nothing and priced as the declared model (step 4), as before, with no warning
    assert T.resolve("gpt-6-nova") == (None, None, False) and not T.in_family_of("gpt-6-nova", "gpt-6-sol")
    assert priced_as("d", "gpt-6-nova", azure_zone_of="eu", azure_model="gpt-6-sol", prices=T,
                     provider="openai") == "azure/eu/gpt-6-sol"
    # and an OpenAI id the table has a row for is priced as itself, never as the declared model
    assert priced_as("d", "gpt-6-luna", azure_zone_of="eu", azure_model="gpt-6-sol", prices=T,
                     provider="openai") == "azure/eu/gpt-6-luna"


def test_the_edge_and_a_remote_collector_price_a_family_response_the_same_way(monkeypatch, capsys):
    """The edge warns from its own table; the collector prices from its own: both read `azure_priced_as`."""
    from test_transport import collector_server, wait_for
    monkeypatch.delenv(SETTING, raising=False)
    coll, srv, url = collector_server()
    body = {"model": "depH", "max_tokens": 8, "messages": MESSAGES}
    try:
        edge = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", api_key="k", collector_url=url,
                               azure_deployments=f"depH={HAIKU}@us")
        edge._forward = lambda *a, **k: (200, claude_reply("claude-haiku-5"))
        result, _ = edge.handle("anthropic", dict(body), {}, azure=azure_route("/anthropic/v1/messages"))
        assert result["queued"]
        wait_for(lambda: coll.collector.stats["records"] == 1)
        edge.close()
        local = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                                azure_deployments=f"depH={HAIKU}@us", collector_url="")
        local._forward = edge._forward
        _, entry = local.handle("anthropic", dict(body), {}, azure=azure_route("/anthropic/v1/messages"))
        [(model, cost, _, error)] = rows(coll.ledger)
        expected = T.request_cost(f"azure/us/{HAIKU}", "anthropic", CLAUDE_USAGE)
        assert model == "depH" and error is None and cost == pytest.approx(expected)
        assert entry.cost == pytest.approx(expected) and entry.priced_model == f"azure/us/{HAIKU}"
    finally:
        srv.shutdown()
    err = capsys.readouterr().err
    assert "is declared" not in err  # neither the edge nor either collector says it was passed over
    assert "deployment 'depH': the response names 'claude-haiku-5'" in err


def test_the_substitution_is_warned_of_once_per_deployment_wherever_it_is_priced(capsys):
    """The collector warns as it prices; the edge warns only when its collector is remote (a local one
    warns itself), so one process says it once per deployment."""
    from prefixwise.transport import RemoteCollector, Sender
    setting = f"depH={HAIKU}@us,depK={HAIKU}@us"
    order = ("depH", "depH", "depK", "depH", "depK")

    def send_all(proxy):
        proxy._forward = lambda *a, **k: (200, claude_reply("claude-haiku-5"))
        for deployment in order:
            proxy.handle("anthropic", {"model": deployment, "max_tokens": 8, "messages": MESSAGES}, {},
                         azure=azure_route("/anthropic/v1/messages"))

    def warned():
        err = capsys.readouterr().err
        return err.count(SUBSTITUTED), err.count("deployment 'depH':"), err.count("deployment 'depK':")

    local = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                            azure_deployments=setting, collector_url="")
    send_all(local)  # the edge with its own collector: the collector warns, the edge does not
    assert warned() == (2, 1, 1)
    remote = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                             azure_deployments=setting, collector_url="")
    remote.collector = RemoteCollector(Sender("http://127.0.0.1:1", queue_size=5, max_attempts=1, timeout=0.2), T)
    send_all(remote)  # the edge with a remote collector: the edge warns (the collector, elsewhere, too)
    remote.close(timeout=1)
    assert warned() == (2, 1, 1)
    c = Collector(Ledger(":memory:"), T)  # the collector, given the records as a remote one receives them
    for i, deployment in enumerate(order):
        _foundry(c, i, deployment, "claude-haiku-5", HAIKU)
    assert warned() == (2, 1, 1)


def test_the_substitution_warning_is_its_own_kind_of_warning(capsys):
    """A deployment already warned of as passed over is still warned of a substitution, and the reverse."""
    from prefixwise.transport import RemoteCollector, Sender
    c = Collector(Ledger(":memory:"), T)
    for i, answered in enumerate(("claude-haiku-4-5", "claude-haiku-5", "claude-haiku-4-5", "claude-haiku-5")):
        _foundry(c, i, "depH", answered, HAIKU)
    err = capsys.readouterr().err
    assert err.count("is declared") == 1 and err.count(SUBSTITUTED) == 1
    edge = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                           azure_deployments=f"depH={HAIKU}@us", collector_url="")
    edge.collector = RemoteCollector(Sender("http://127.0.0.1:1", queue_size=5, max_attempts=1, timeout=0.2), T)
    for answered in ("claude-haiku-5", "claude-haiku-4-5", "claude-haiku-5"):
        edge._forward = lambda *a, _m=answered, **k: (200, claude_reply(_m))
        edge.handle("anthropic", {"model": "depH", "max_tokens": 8, "messages": MESSAGES}, {},
                    azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    err = capsys.readouterr().err
    assert err.count("is declared") == 1 and err.count(SUBSTITUTED) == 1


# The review's cases (#217): a response older than the declared model, or the same version written another
# way, is taken as the declared model; one newer than it keeps the family's nearest row and the passed-over
# warning (unless that row is the declared one), since it is likely a newer model than the deployment was
# declared with, one the table does not list yet.
SUB, NEAREST = "declared", "nearest"


@pytest.mark.parametrize("answered,declared,how,row,warns", [
    ("claude-haiku-5", "claude-haiku-5-5", SUB, "claude-haiku-5-5", False),  # older
    ("claude-opus-5-2", "claude-opus-5-5", SUB, "claude-opus-5-5", False),
    ("claude-sonnet-4-9", "claude-sonnet-5", SUB, "claude-sonnet-5", False),
    ("claude-opus-4-9", "claude-opus-5-5", SUB, "claude-opus-5-5", False),
    ("claude-haiku-5-05", "claude-haiku-5-5", SUB, "claude-haiku-5-5", False),  # the same version, spelled
    ("claude-opus-5-0", "claude-opus-5", SUB, "claude-opus-5", False),
    ("claude-opus-5-9", "claude-opus-5-5", NEAREST, "claude-opus-5-5", False),  # newer: its nearest is declared
    ("claude-haiku-6", "claude-haiku-4-5", NEAREST, "claude-haiku-5-5", True),  # newer
    ("claude-opus-6", "claude-opus-4", NEAREST, "claude-opus-5-5", True),
    ("claude-opus-5-6", "claude-opus-4-1", NEAREST, "claude-opus-5-5", True),
    ("claude-opus-5-6", "claude-opus-4", NEAREST, "claude-opus-5-5", True),
    ("claude-sonnet-5-9", "claude-sonnet-4-5", NEAREST, "claude-sonnet-5-5", True),
    ("claude-fable-5-3", "claude-fable-5", NEAREST, "claude-fable-5-2", True),
])
def test_only_a_declared_model_at_the_response_s_version_or_newer_is_substituted(answered, declared, how, row,
                                                                                  warns, capsys):
    c = Collector(Ledger(":memory:"), T)
    for i in range(2):
        entry = _foundry(c, i, "dep", answered, declared)
    expected = f"azure/us/{declared}" if how == SUB else f"azure/us/{answered}"
    assert entry.priced_model == expected and T.resolve(expected)[0] == row
    assert T.resolve(expected)[2] is (how == NEAREST)  # the report flags the nearest row, not the substitution
    assert entry.cost == pytest.approx(T.request_cost(f"azure/us/{row}", "anthropic", FOUNDRY_USAGE))
    err = capsys.readouterr().err
    assert err.count(SUBSTITUTED) == (how == SUB)
    assert err.count(f"is declared '{declared}', but its response names '{answered}'") == warns


def test_a_newer_response_under_a_default_declaration_is_priced_and_flagged_as_before(tmp_path, capsys):
    """`*=claude-haiku-4-5@us` and a deployment answering a newer Haiku the table does not list (it cannot be
    declared): the family's nearest row, flagged in the report, and the declaration passed over."""
    from prefixwise.findings import findings
    proxy = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False,
                            ledger_path=str(tmp_path / "l.db"), azure_deployments="*=claude-haiku-4-5@us",
                            collector_url="")
    proxy._forward = lambda *a, **k: (200, claude_reply("claude-haiku-6"))
    _, entry = proxy.handle("anthropic", {"model": "my-haiku6", "max_tokens": 8, "messages": MESSAGES}, {},
                            azure=azure_route("/anthropic/v1/messages"))
    assert entry.priced_model == "azure/us/claude-haiku-6"
    assert entry.cost == pytest.approx(T.request_cost(f"azure/us/{HAIKU}", "anthropic", CLAUDE_USAGE))
    assert findings(proxy.ledger, prices=T)["approximate_prices"] == [("my-haiku6 (claude-haiku-6)", HAIKU)]
    err = capsys.readouterr().err
    assert "deployment 'my-haiku6' is declared 'claude-haiku-4-5', but its response names 'claude-haiku-6'" in err
    assert SUBSTITUTED not in err


def _remote_edge(setting, prices=None):
    from prefixwise.transport import RemoteCollector, Sender
    edge = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                           azure_deployments=setting, collector_url="", **({"prices": prices} if prices else {}))
    edge.collector = RemoteCollector(Sender("http://127.0.0.1:1", queue_size=5, max_attempts=1, timeout=0.2),
                                     edge.collector.prices)
    return edge


def _setting_lines(capsys):
    """The warnings about the Azure setting (not the sender's, about the collector it cannot reach)."""
    return [line for line in capsys.readouterr().err.splitlines() if line.startswith(f"prefixwise: {SETTING}:")]


def test_the_edge_s_warning_names_the_deployment_the_response_and_the_declared_model_in_order(capsys):
    """An edge alone (its collector remote, no collector in this process): the whole text."""
    edge = _remote_edge(f"depH={HAIKU}@us")
    edge._forward = lambda *a, **k: (200, claude_reply("claude-haiku-5"))
    edge.handle("anthropic", {"model": "depH", "max_tokens": 8, "messages": MESSAGES}, {},
                azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    assert _setting_lines(capsys) == [
        f"prefixwise: {SETTING}: deployment 'depH': the response names 'claude-haiku-5', which the price table has "
        f"no row for; priced as the declared model '{HAIKU}', of the same family"]


def test_a_declared_row_with_no_rate_today_leaves_the_request_unpriced_and_the_warning_says_so(tmp_path, capsys):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {HAIKU: {**T.models[HAIKU], "valid_until": "2020-01-01"}}}))
    table = PriceTable.load(str(path))
    lapsed = (f"prefixwise: {SETTING}: deployment 'depH': the response names 'claude-haiku-5', which the price "
              f"table has no row for; taken as the declared model '{HAIKU}', of the same family, which has no "
              "rate today: not priced")
    entry = _foundry(Collector(Ledger(":memory:"), table), 0, "depH", "claude-haiku-5", HAIKU)
    assert entry.priced_model == f"azure/us/{HAIKU}" and entry.cost is None  # as a lapsed declaration in 1 and 4
    assert _setting_lines(capsys) == [lapsed]
    edge = _remote_edge(f"depH={HAIKU}@us", prices=str(path))
    edge._forward = lambda *a, **k: (200, claude_reply("claude-haiku-5"))
    edge.handle("anthropic", {"model": "depH", "max_tokens": 8, "messages": MESSAGES}, {},
                azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    assert _setting_lines(capsys) == [lapsed]


# #209: a deployment named exactly like one model of the table, but declared as another. A response that
# echoes the name is still priced as declared (step 1); the likely mistake is warned of once per deployment.
NAMED_LIKE = "is named like the model"
GPT62 = "gpt-6.2-sol"


def _misnamed(deployment, named, declared, how="is priced as declared"):
    return (f"prefixwise: {SETTING}: deployment '{deployment}' is named like the model '{named}' but declared as "
            f"'{declared}'; a response that echoes the name, or names no model, {how}. If the deployment runs "
            f"'{named}', correct the declaration.")


def _gpt(c, i, deployment, answered, declared):
    rec = TurnRecord(provider="openai", api="chat", model=deployment, session_id=f"s{i}", agent_id="a",
                     request_id=f"r{i}", usage=CHAT_USAGE, response_model=answered, azure_zone="us",
                     azure_model=declared)
    return c.ingest(TurnRecord.from_dict(rec.to_dict()))[1]


def test_a_deployment_named_like_another_model_is_priced_as_declared_and_warned_of(capsys):
    """The issue's two cases: priced as the declared model, as before, with one warning naming the
    deployment, the row its name matches and the declared model."""
    c = Collector(Ledger(":memory:"), T)
    entry = _gpt(c, 0, GPT, GPT, GPT62)
    assert entry.priced_model == f"azure/us/{GPT62}"
    assert entry.cost == pytest.approx(T.request_cost(f"azure/us/{GPT62}", "openai", CHAT_USAGE))
    entry = _foundry(c, 1, CLAUDE, CLAUDE, "claude-opus-5")
    assert entry.priced_model == "azure/us/claude-opus-5"
    opus5 = T.request_cost("azure/us/claude-opus-5", "anthropic", FOUNDRY_USAGE)
    assert entry.cost == pytest.approx(opus5)
    assert opus5 == pytest.approx(1.25 * T.request_cost(f"azure/us/{CLAUDE}", "anthropic", FOUNDRY_USAGE))
    assert _setting_lines(capsys) == [_misnamed(GPT, GPT, GPT62), _misnamed(CLAUDE, CLAUDE, "claude-opus-5")]
    # the price itself is the declared one wherever it is worked out
    assert priced_as(GPT, GPT, azure_zone_of="us", azure_model=GPT62, prices=T, provider="openai",
                     deployment=GPT) == f"azure/us/{GPT62}"


def test_the_name_is_compared_trimmed_and_in_any_case_as_the_echo_is(capsys):
    c = Collector(Ledger(":memory:"), T)
    entry = _gpt(c, 0, " GPT-6-Sol ", "gpt-6-sol", GPT62)
    assert entry.priced_model == f"azure/us/{GPT62}"
    entry = _foundry(c, 1, "Claude-Opus-5-5", " CLAUDE-OPUS-5-5", "claude-opus-5")  # the response's own spelling
    assert entry.priced_model == "azure/us/claude-opus-5"
    assert _setting_lines(capsys) == [_misnamed(" GPT-6-Sol ", GPT, GPT62),
                                      _misnamed("Claude-Opus-5-5", CLAUDE, "claude-opus-5")]


@pytest.mark.parametrize("provider,deployment,answered,declared", [
    ("openai", GPT, GPT, GPT),  # named like the declared model
    ("openai", "gpt-6-sol-2026-11-01", "gpt-6-sol-2026-11-01", GPT),  # a dated spelling of the declared row
    ("anthropic", CLAUDE, CLAUDE, "claude-opus-5-5-20261001"),  # declared by a dated spelling
    ("anthropic", "us.anthropic.claude-opus-5-5-v1:0", "us.anthropic.claude-opus-5-5-v1:0", CLAUDE),  # cloud id
    ("openai", "my-gpt", "my-gpt", GPT62),  # a name that is no row
    ("anthropic", "claude-haiku-5", "claude-haiku-5", HAIKU),  # only a family's: no row of its own
    ("openai", GPT, GPT62, GPT62),  # no echo: the response names the declared model
])
def test_no_warning_when_the_name_is_the_declared_row_or_no_row(provider, deployment, answered, declared, capsys):
    c = Collector(Ledger(":memory:"), T)
    entry = (_gpt if provider == "openai" else _foundry)(c, 0, deployment, answered, declared)
    assert T.row_of(entry.priced_model)[0] == T.row_of(declared)[0]
    assert NAMED_LIKE not in capsys.readouterr().err


def test_no_warning_when_the_declared_model_is_not_used(capsys):
    """A declared model of the other provider's is dropped, and one the collector's table does not name is
    ignored: the echo is then priced by its own row, which is what the name says."""
    proxy = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com", mock=False, ledger_path=":memory:",
                            azure_deployments=f"{GPT}={CLAUDE}@us", collector_url="")
    proxy._forward = lambda *a, **k: (200, chat_reply(GPT))
    _, entry = proxy.handle("openai", {"model": GPT, "messages": MESSAGES}, {},
                            azure=azure_route("/openai/v1/chat/completions"))
    assert entry.priced_model == f"azure/us/{GPT}"
    c = Collector(Ledger(":memory:"), T)
    assert _gpt(c, 0, GPT, GPT, "gpt-4.1").priced_model == f"azure/us/{GPT}"
    assert NAMED_LIKE not in capsys.readouterr().err


def test_a_deployment_named_like_another_model_is_warned_of_once_per_deployment_wherever_it_is_priced(capsys):
    """The collector warns as it prices; the edge only when its collector is remote, so one process says
    it once per deployment."""
    from prefixwise.transport import RemoteCollector, Sender
    declared = {CLAUDE: "claude-opus-5", "claude-sonnet-5-5": "claude-sonnet-5"}
    setting = ",".join(f"{d}={m}@us" for d, m in declared.items())
    order = (CLAUDE, CLAUDE, "claude-sonnet-5-5", CLAUDE, "claude-sonnet-5-5")

    def send_all(proxy):
        for deployment in order:
            proxy._forward = lambda *a, _m=deployment, **k: (200, claude_reply(_m))  # each echoes its name
            proxy.handle("anthropic", {"model": deployment, "max_tokens": 8, "messages": MESSAGES}, {},
                         azure=azure_route("/anthropic/v1/messages"))

    expected = [_misnamed(d, d, m) for d, m in declared.items()]
    local = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                            azure_deployments=setting, collector_url="")
    send_all(local)  # the edge with its own collector: the collector warns, the edge does not
    assert _setting_lines(capsys) == expected
    remote = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                             azure_deployments=setting, collector_url="")
    remote.collector = RemoteCollector(Sender("http://127.0.0.1:1", queue_size=5, max_attempts=1, timeout=0.2), T)
    send_all(remote)  # the edge with a remote collector: the edge warns (the collector, elsewhere, too)
    remote.close(timeout=1)
    assert _setting_lines(capsys) == expected
    c = Collector(Ledger(":memory:"), T)  # the collector, given the records as a remote one receives them
    for i, deployment in enumerate(order):
        _foundry(c, i, deployment, deployment, declared[deployment])
    assert _setting_lines(capsys) == expected


def test_a_default_declaration_is_checked_per_request_as_each_deployment_arrives(capsys):
    """`*=` declares every deployment not named: only a request names one, so the check is made as the
    request is priced, once per deployment, by a local collector or by an edge whose collector is remote."""
    for remote in (False, True):
        edge = (_remote_edge("*=claude-opus-5@us") if remote else
                PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                                azure_deployments="*=claude-opus-5@us", collector_url=""))
        for deployment in (CLAUDE, "my-opus", CLAUDE, "claude-sonnet-5-5"):
            edge._forward = lambda *a, _m=deployment, **k: (200, claude_reply(_m))
            _, entry = edge.handle("anthropic", {"model": deployment, "max_tokens": 8, "messages": MESSAGES}, {},
                                   azure=azure_route("/anthropic/v1/messages"))
            assert remote or entry.priced_model == "azure/us/claude-opus-5"
        edge.close(timeout=1)
        assert _setting_lines(capsys) == [_misnamed(CLAUDE, CLAUDE, "claude-opus-5"),
                                          _misnamed("claude-sonnet-5-5", "claude-sonnet-5-5", "claude-opus-5")]


def test_the_named_like_warning_is_its_own_kind_of_warning(capsys):
    """One deployment, three Azure warnings: named like another model (an echo), passed over (another row
    answers) and substituted (a family-only answer). Each is its own kind, warned of once."""
    answers = (CLAUDE, "claude-sonnet-5", "claude-opus-5-0", CLAUDE, "claude-sonnet-5", "claude-opus-5-0")

    def counts(err):
        return err.count(NAMED_LIKE), err.count("is declared 'claude-opus-5'"), err.count(SUBSTITUTED)

    c = Collector(Ledger(":memory:"), T)
    for i, answered in enumerate(answers):
        _foundry(c, i, CLAUDE, answered, "claude-opus-5")
    assert counts(capsys.readouterr().err) == (1, 1, 1)
    assert ("named like", CLAUDE) in c._azure_warned._seen and len(c._azure_warned) == 3
    edge = _remote_edge(f"{CLAUDE}=claude-opus-5@us")
    for answered in answers:
        edge._forward = lambda *a, _m=answered, **k: (200, claude_reply(_m))
        edge.handle("anthropic", {"model": CLAUDE, "max_tokens": 8, "messages": MESSAGES}, {},
                    azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    assert counts(capsys.readouterr().err) == (1, 1, 1)
    assert ("named like", CLAUDE) in edge._azure_warned._seen and len(edge._azure_warned) == 3


def test_a_named_like_deployment_whose_declared_row_has_no_rate_today_says_it_is_not_priced(tmp_path, capsys):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {"claude-opus-5": {**T.models["claude-opus-5"],
                                                             "valid_until": "2020-01-01"}}}))
    table = PriceTable.load(str(path))
    lapsed = _misnamed(CLAUDE, CLAUDE, "claude-opus-5", "is taken as declared, which has no rate today: not priced")
    entry = _foundry(Collector(Ledger(":memory:"), table), 0, CLAUDE, CLAUDE, "claude-opus-5")
    assert entry.priced_model == "azure/us/claude-opus-5" and entry.cost is None
    assert _setting_lines(capsys) == [lapsed]
    edge = _remote_edge(f"{CLAUDE}=claude-opus-5@us", prices=str(path))
    edge._forward = lambda *a, **k: (200, claude_reply(CLAUDE))
    edge.handle("anthropic", {"model": CLAUDE, "max_tokens": 8, "messages": MESSAGES}, {},
                azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    assert _setting_lines(capsys) == [lapsed]


def test_a_named_row_with_no_rate_today_is_said_to_leave_the_corrected_requests_unpriced(tmp_path, capsys):
    """The model the name matches has no rate today (a promotion that ended): correcting the declaration
    would leave its echoed requests unpriced, and the advice says so. Each side reads its own table."""
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {CLAUDE: {**T.models[CLAUDE], "valid_until": "2020-01-01"}}}))
    table = PriceTable.load(str(path))
    assert table.rates_for(CLAUDE) is None and table.rates_for("claude-opus-5") is not None
    plain = _misnamed(CLAUDE, CLAUDE, "claude-opus-5")
    lapsed = plain[:-1] + f" ('{CLAUDE}' has no rate today, so its requests would then be unpriced)."
    entry = _foundry(Collector(Ledger(":memory:"), table), 0, CLAUDE, CLAUDE, "claude-opus-5")
    assert entry.priced_model == "azure/us/claude-opus-5" and entry.cost is not None  # the declared price
    assert _setting_lines(capsys) == [lapsed]
    for prices, expected in ((str(path), lapsed), (None, plain)):  # an edge with the lapsed table, then the built-in
        edge = _remote_edge(f"{CLAUDE}=claude-opus-5@us", prices=prices)
        edge._forward = lambda *a, **k: (200, claude_reply(CLAUDE))
        edge.handle("anthropic", {"model": CLAUDE, "max_tokens": 8, "messages": MESSAGES}, {},
                    azure=azure_route("/anthropic/v1/messages"))
        edge.close(timeout=1)
        assert _setting_lines(capsys) == [expected]


def test_a_named_row_looked_up_only_for_the_misnaming_advice_is_not_reported_as_an_ended_price(tmp_path, capsys,
                                                                                               monkeypatch):
    """The row a deployment's name matches is looked up only to word the advice: no request was priced by
    it, so its ended rate is neither warned of on stderr nor listed in /health's expired_prices."""
    import prefixwise.pricing as pricing

    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {CLAUDE: {**T.models[CLAUDE], "valid_until": "2020-01-01"}}}))
    table = PriceTable.load(str(path))
    monkeypatch.setattr(pricing, "_EXPIRY_WARNED", pricing.WarnOnce())  # once per process: not other tests' warnings
    entry = _foundry(Collector(Ledger(":memory:"), table), 0, CLAUDE, CLAUDE, "claude-opus-5")
    assert entry.priced_model == "azure/us/claude-opus-5"
    assert table.ended_rows() == {}
    assert f"the {CLAUDE} rate ended" not in capsys.readouterr().err
    edge = _remote_edge(f"{CLAUDE}=claude-opus-5@us", prices=str(path))
    edge._forward = lambda *a, **k: (200, claude_reply(CLAUDE))
    edge.handle("anthropic", {"model": CLAUDE, "max_tokens": 8, "messages": MESSAGES}, {},
                azure=azure_route("/anthropic/v1/messages"))
    edge.close(timeout=1)
    assert edge.prices.ended_rows() == {}
    assert f"the {CLAUDE} rate ended" not in capsys.readouterr().err


def test_a_name_of_the_other_provider_s_model_is_not_warned_of(capsys):
    """A declared model must be the provider's own (`azure_pricing`): an Azure OpenAI deployment named like a
    Claude row, or a Foundry one named like a GPT row, could not be declared as that model, so the advice to
    correct the declaration does not apply. The price stays the declared one."""
    openai_path = "/openai/deployments/claude-haiku-4-5/chat/completions"
    proxy = PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com", mock=False, ledger_path=":memory:",
                            azure_deployments=f"claude-haiku-4-5={GPT}@us", collector_url="")
    proxy._forward = lambda *a, **k: (200, chat_reply("claude-haiku-4-5"))
    _, entry = proxy.handle("openai", {"messages": MESSAGES}, {}, azure=azure_route(openai_path))
    assert entry.priced_model == f"azure/us/{GPT}"
    foundry = PrefixwiseProxy(upstream_url="https://r.services.ai.azure.com", mock=False, ledger_path=":memory:",
                              azure_deployments=f"{GPT}={CLAUDE}@us", collector_url="")
    foundry._forward = lambda *a, **k: (200, claude_reply(GPT))
    _, entry = foundry.handle("anthropic", {"model": GPT, "max_tokens": 8, "messages": MESSAGES}, {},
                              azure=azure_route("/anthropic/v1/messages"))
    assert entry.priced_model == f"azure/us/{CLAUDE}"
    for edge, args in ((_remote_edge(f"claude-haiku-4-5={GPT}@us"), ("openai", {"messages": MESSAGES}, {})),
                       (_remote_edge(f"{GPT}={CLAUDE}@us"),
                        ("anthropic", {"model": GPT, "max_tokens": 8, "messages": MESSAGES}, {}))):
        edge._forward = proxy._forward if args[0] == "openai" else foundry._forward
        edge.handle(*args, azure=azure_route(openai_path if args[0] == "openai" else "/anthropic/v1/messages"))
        edge.close(timeout=1)
    c = Collector(Ledger(":memory:"), T)
    assert _gpt(c, 0, "claude-haiku-4-5", "claude-haiku-4-5", GPT).priced_model == f"azure/us/{GPT}"
    assert _foundry(c, 1, GPT, GPT, CLAUDE).priced_model == f"azure/us/{CLAUDE}"
    assert _setting_lines(capsys) == []
    # the same deployment path, named like a row of its own provider's: warned of, on the edge and the collector
    same = f"/openai/deployments/{GPT}/chat/completions"
    for edge in (PrefixwiseProxy(upstream_url="https://my-resource.openai.azure.com", mock=False,
                                 ledger_path=":memory:", azure_deployments=f"{GPT}={GPT62}@us", collector_url=""),
                 _remote_edge(f"{GPT}={GPT62}@us")):
        edge._forward = lambda *a, **k: (200, chat_reply(GPT))
        _, entry = edge.handle("openai", {"messages": MESSAGES}, {}, azure=azure_route(same))
        edge.close(timeout=1)
        assert _setting_lines(capsys) == [_misnamed(GPT, GPT, GPT62)]


def test_a_row_of_no_provider_s_is_warned_of_as_the_provider_s(tmp_path, capsys):
    """A row of a price file of your own that names no provider may be declared on either, so a deployment
    named like it is warned of as one named like a row of its provider's."""
    path = tmp_path / "p.json"
    row = {k: v for k, v in T.models[GPT].items() if k != "provider"}
    path.write_text(json.dumps({"models": {"my-model": row}}))
    table = PriceTable.load(str(path))
    assert table.row_of("my-model")[1].get("provider") is None
    _gpt(Collector(Ledger(":memory:"), table), 0, "my-model", "my-model", GPT)
    assert _setting_lines(capsys) == [_misnamed("my-model", "my-model", GPT)]
    # and with no provider to check against, as for the declared model, any row's name is told
    from prefixwise.pricing import azure_priced_as
    assert azure_priced_as(GPT, GPT, "us", GPT62, T, None, GPT) == (f"azure/us/{GPT62}", False, False, GPT)
    assert azure_priced_as(CLAUDE, CLAUDE, "us", GPT, T, "openai", CLAUDE)[3] is None


def test_a_response_that_names_no_model_is_warned_of_as_an_echo(capsys):
    """With no response model the request's stands in, and on Azure that is the deployment's name: priced as
    declared, and warned of as an echo is."""
    c = Collector(Ledger(":memory:"), T)
    for i, answered in enumerate((None, "")):
        entry = _gpt(c, i, f"{GPT}", answered, GPT62)
        assert entry.priced_model == f"azure/us/{GPT62}"
    edge = _remote_edge(f"{GPT}={GPT62}@us")
    edge._forward = lambda *a, **k: (200, {**chat_reply(GPT), "model": None})
    edge.handle("openai", {"model": GPT, "messages": MESSAGES}, {}, azure=azure_route("/openai/v1/chat/completions"))
    edge.close(timeout=1)
    assert _setting_lines(capsys) == [_misnamed(GPT, GPT, GPT62)] * 2
