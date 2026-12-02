"""Gemini through `prefixwise serve` (#173, step 2): the Gemini API's and Vertex AI's generateContent and
streamGenerateContent recorded, forwarded as received with the client's own credentials, and never sent
Prefixwise's own key.

No request reaches Google. The proxy's upstream is a real Google host name; its requests to that host are
answered by a local server (`Google`, below) that serves the response shapes of Google's REST reference:

- the Gemini API (https://ai.google.dev/api/generate-content, now
  https://aistudio.google.com/api-reference/generate-content, the page tests/test_gemini.py cites, read
  2026-11-30): `GenerateContentResponse` {candidates [{content {role "model", parts}, finishReason, index}],
  usageMetadata {promptTokenCount, cachedContentTokenCount, candidatesTokenCount, thoughtsTokenCount,
  totalTokenCount, promptTokensDetails}, modelVersion, responseId}. A zero count is left out (proto3 JSON).
  `models.streamGenerateContent` with `alt=sse` answers `data: <GenerateContentResponse>` events, each
  carrying the usage so far, the last one the turn's, with its finishReason; without `alt=sse`, the same
  chunks as one JSON array;
- Vertex AI (https://cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/projects.locations.publishers.models/generateContent
  and .../streamGenerateContent; GenerateContentResponse at
  https://cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/GenerateContentResponse): the same
  fields plus createTime, candidates' avgLogprobs and usageMetadata's trafficType and candidatesTokensDetails;
  a stream's earlier chunks may carry no usageMetadata;
- errors: google.rpc.Status as JSON, {"error": {"code", "message", "status"}}
  (https://cloud.google.com/apis/design/errors).

The google-genai SDK tests run when the SDK is installed (pip install google-genai), pointed at the proxy
with a dummy key or token, as tests/test_google_cloud.py points AnthropicVertex at a fake.
"""

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prefixwise import nofollow
from prefixwise.engines import gemini_host
from prefixwise.fixes import AVAILABLE_FIXES
from prefixwise.pricing import PriceTable, priced_as
from prefixwise.proxy import PrefixwiseHTTPServer, StreamAccumulator, gemini_route, scrub_url_keys
from test_proxy import run_proxy

T = PriceTable.load()
MODEL = "gemini-4-neon"  # implicit caching only; minimum 4,096 tokens (Google's caching page)
API = "https://generativelanguage.googleapis.com"
VERTEX = "https://us-central1-aiplatform.googleapis.com"
CLIENT_KEY = "dummy-gemini-client-key-0f3a"  # a test value: no real key is used anywhere here
PROXY_KEY = "dummy-prefixwise-proxy-key-9c2e"
TOKEN = "ya29.dummy-google-access-token"


def api_path(model=MODEL, method="generateContent", version="v1beta"):
    return f"/{version}/models/{model}:{method}"


def vertex_path(location="us-central1", model=MODEL, method="generateContent", version="v1"):
    return f"/{version}/projects/my-project/locations/{location}/publishers/google/models/{model}:{method}"


# -- request bodies (GenerateContentRequest) -------------------------------------------------------------

SYSTEM = {"parts": [{"text": "You are a careful coding agent working in a large repository. " * 40}]}
WEATHER = {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "OBJECT", "properties": {"unit": {"type": "STRING"}, "location": {"type": "STRING"}},
                          "required": ["unit", "location"]}}
TOOLS = [{"functionDeclarations": [WEATHER]}, {"googleSearch": {}}]


def user(text):
    return {"role": "user", "parts": [{"text": text}]}


def model_says(text):
    return {"role": "model", "parts": [{"text": text}]}


HISTORY = [user("What's the weather in Paris?"),
           {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"location": "Paris", "unit": "c"}}}]},
           {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 12}}}]},
           model_says("12 degrees and cloudy."), user("Should I take an umbrella?")]


def request(contents=None, *, system=SYSTEM, tools=TOOLS, **extra):
    body = {"contents": list(HISTORY if contents is None else contents),
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256}}
    if system is not None:
        body["systemInstruction"] = system
    if tools is not None:
        body["tools"] = tools
    body.update(extra)
    return body


# -- response shapes (GenerateContentResponse) -------------------------------------------------------------

def usage(prompt, cached=0, out=40, thoughts=0, vertex=False):
    u = {"promptTokenCount": prompt, "candidatesTokenCount": out, "totalTokenCount": prompt + out + thoughts,
         "promptTokensDetails": [{"modality": "TEXT", "tokenCount": prompt}]}
    if cached:
        u["cachedContentTokenCount"] = cached
        u["cacheTokensDetails"] = [{"modality": "TEXT", "tokenCount": cached}]
    if thoughts:
        u["thoughtsTokenCount"] = thoughts
    if vertex:
        u["trafficType"] = "ON_DEMAND"
        u["candidatesTokensDetails"] = [{"modality": "TEXT", "tokenCount": out}]
    return u


def reply(model, meta, vertex=False, text="Yes, take an umbrella.", finish="STOP"):
    cand = {"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}
    if finish:
        cand["finishReason"] = finish
    out = {"candidates": [cand], "usageMetadata": meta, "responseId": "mR8vafqLBdW5nvgP2Ka1oAo"}
    if model:  # (an empty name: a response that names no model)
        out["modelVersion"] = model
    if vertex:
        cand["avgLogprobs"] = -0.21
        out["createTime"] = "2026-11-30T10:15:02.123456Z"
    return out


def chunks(model, meta, vertex=False):
    """A stream's GenerateContentResponse chunks: the first carries the prompt count so far (the Gemini
    API; nothing on Vertex AI), the last the turn's usage and its finishReason."""
    first = reply(model, {"promptTokenCount": meta["promptTokenCount"], "totalTokenCount": meta["promptTokenCount"],
                          "promptTokensDetails": meta["promptTokensDetails"]}, vertex, text="Yes, ", finish=None)
    if vertex:
        first.pop("usageMetadata")
    return [first, reply(model, meta, vertex, text="take an umbrella.")]


def sse(events):
    return [b"data: " + json.dumps(e).encode() + b"\r\n\r\n" for e in events]


class Google:
    """Stands in for generativelanguage.googleapis.com and *-aiplatform.googleapis.com: answers
    generateContent with a response, streamGenerateContent with SSE (alt=sse) or one JSON array, and any
    other path (countTokens, cachedContents, embedContent, ...) with a small JSON body, keeping what each
    request carried. `script`: the usageMetadata of the next responses (else `default`); `answer`: the
    modelVersion they name (None: the path's model; "": none); `status`, `error`: an error to answer with."""

    def __init__(self):
        self.requests, self.script, self.answer = [], [], None
        self.default = usage(8_000)
        self.status, self.lines, self.error_status = 200, None, "INVALID_ARGUMENT"
        self.raw = None  # (status, content type, body, declared length): an answer that is not Google's JSON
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

            def keep(self, method):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.requests.append({"method": method, "path": self.path, "raw": raw,
                                       "body": json.loads(raw) if raw else None,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})

            def do_GET(self):
                self.keep("GET")
                self.send(200, b'{"cachedContents": []}')

            def do_DELETE(self):
                self.keep("DELETE")
                self.send(200, b"{}")

            def do_POST(self):
                self.keep("POST")
                path, _, query = self.path.partition("?")
                if outer.raw is not None:
                    status, ctype, data, length = outer.raw
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    self.wfile.write(data)  # (fewer bytes than declared: cut off; the connection then closes)
                    self.close_connection = True
                    return
                if outer.status != 200:
                    error = {"code": outer.status, "message": "API key not valid. Please pass a valid API key.",
                             "status": outer.error_status}
                    if not outer.error_status:
                        error.pop("status")
                    return self.send(outer.status, json.dumps({"error": error}).encode())
                found = gemini_route(path)
                if found is None:  # countTokens, embedContent, cachedContents, ...
                    return self.send(200, b'{"totalTokens": 12}')
                model = found["model"] if outer.answer is None else outer.answer
                meta = outer.script.pop(0) if outer.script else outer.default
                vertex = found["location"] is not None
                if not found["stream"]:
                    return self.send(200, json.dumps(reply(model, meta, vertex)).encode())
                self.send_response(200)
                if "alt=sse" in query:
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in outer.lines or sse(chunks(model, meta, vertex)):
                        self.wfile.write(line)
                        self.wfile.flush()
                    return
                self.send_header("Content-Type", "application/json; charset=UTF-8")
                self.end_headers()
                parts = [json.dumps(c, indent=2) for c in chunks(model, meta, vertex)]
                self.wfile.write(("[" + ",\r\n".join(parts) + "]").encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def google(monkeypatch):
    """The fake Google, and urllib's requests to any Google host routed to it (the proxy's upstream keeps
    its real name, so the host check it makes is the real one). `targets`: the URLs the proxy called."""
    g = Google()
    g.targets = []
    real = urllib.request.urlopen

    def routed(req, *a, **kw):
        if isinstance(req, urllib.request.Request) and gemini_host(req.full_url):
            g.targets.append(req.full_url)
            parts = urllib.parse.urlsplit(req.full_url)
            req.full_url = g.url + parts.path + (f"?{parts.query}" if parts.query else "")
        return real(req, *a, **kw)
    monkeypatch.setattr(nofollow, "urlopen", routed)
    yield g
    g.server.shutdown()


@pytest.fixture
def serve():
    """`prefixwise serve` in front of an upstream; each record it ingests kept in `proxy.records`."""
    made = []

    def make(upstream=API, **kw):
        kw.setdefault("mock", False)
        proxy, server, port = run_proxy(upstream_url=upstream, **kw)
        proxy.records = []
        for name in ("ingest", "ingest_failure"):
            original = getattr(proxy.collector, name)

            def keep(rec, original=original):
                proxy.records.append(rec)
                return original(rec)
            setattr(proxy.collector, name, keep)
        made.append(server)
        return proxy, port
    yield make
    for server in made:
        server.shutdown()


def send(port, path, body, headers=None, method="POST"):
    """(status, raw body, response headers); never raises on 4xx/5xx."""
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=data,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def rows(ledger, n=None, timeout=5.0):
    """The ledger's rows (once there are `n`: a stream is recorded right after it ends for the client)."""
    deadline = time.monotonic() + timeout
    while True:
        with ledger.reader() as c:
            got = c.execute("SELECT model, cost, cause, error, prompt_tokens, cached_tokens, stream, api "
                            "FROM entries ORDER BY id").fetchall()
        if n is None or len(got) >= n or time.monotonic() > deadline:
            return got
        time.sleep(0.02)


def cost_of(model, meta, location=None, answered=None):
    return T.request_cost(priced_as(model, answered or model, location), "gemini", meta)


def dump(sent) -> str:
    """Everything a request carried to the fake Google, as text: its path, headers and body."""
    return json.dumps({"path": sent["path"], "headers": sent["headers"], "raw": sent["raw"].decode()})


KEY = {"x-goog-api-key": CLIENT_KEY}
BEARER = {"Authorization": f"Bearer {TOKEN}"}


# -- which upstream, which path ------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [API, "https://GenerativeLanguage.GoogleAPIs.com.", "https://generativelanguage.googleapis。com",
                                 VERTEX, "https://aiplatform.googleapis.com", "https://europe-west4-aiplatform.googleapis.com/",
                                 "https://aiplatform.us.rep.googleapis.com", "https://US-EAST5-AIPLATFORM.googleapis.com."])
def test_google_s_gemini_hosts_in_every_spelling(url):
    assert gemini_host(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "https://api.openai.com", "https://openrouter.ai/api",
                                 "https://claude.googleapis.com", "https://generativelanguage.googleapis.com.evil.example",
                                 "https://evil.example/generativelanguage.googleapis.com", "https://notaiplatform.googleapis.com",
                                 "https://aiplatform.googleapis.com.example.org", "https://storage.googleapis.com", ""])
def test_other_hosts_are_not_gemini_s(url):
    assert not gemini_host(url)


def test_the_paths_recorded():
    assert gemini_route(api_path()) == {"kind": "gemini", "path": api_path(), "model": MODEL, "location": None,
                                        "stream": False}
    assert gemini_route(api_path(method="streamGenerateContent"))["stream"] is True
    assert gemini_route(api_path(version="v1"))["model"] == MODEL
    v = gemini_route(vertex_path("europe-west4", method="streamGenerateContent", version="v1beta1"))
    assert (v["model"], v["location"], v["stream"]) == (MODEL, "europe-west4", True)
    for version in ("v1beta", "v1alpha", "v1beta2", "v2", "v1x"):  # Vertex AI's versions are v1 and v1beta1
        assert gemini_route(vertex_path(version=version)) is None, version
    for side in ("/v1beta/models/gemini-4-neon:countTokens", "/v1beta/models/gemini-4-neon:embedContent",
                 "/v1beta/models/gemini-4-neon:batchEmbedContents", "/v1beta/models/gemini-4-neon:batchGenerateContent",
                 "/v1beta/cachedContents", "/v1beta/cachedContents/abc", "/upload/v1beta/files", "/v1beta/files",
                 "/v1beta/models", "/v1beta/openai/chat/completions", "/v1beta/tunedModels/t1:generateContent",
                 vertex_path(method="countTokens"),
                 "/v1/projects/p/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5:rawPredict",
                 "/v1/chat/completions"):
        assert gemini_route(side) is None, side


# -- the Gemini API ------------------------------------------------------------------------------------------

def test_generate_content_is_recorded_and_forwarded_as_received(google, serve):
    proxy, port = serve(api_key=PROXY_KEY)
    body = request()
    status, raw, headers = send(port, api_path(), body, {**KEY, "x-goog-api-client": "genai-py/1.0",
                                                          "X-Prefixwise-Session-Id": "s1"})
    assert status == 200 and json.loads(raw) == reply(MODEL, google.default)  # the response, unchanged
    assert headers["X-Prefixwise-Cause"] == "first_write" and headers["X-Prefixwise-Request-Id"]
    [sent] = google.requests
    assert google.targets == [API + api_path()]  # the same path, to the Google host
    assert sent["body"] == body  # nothing added, nothing removed, nothing reordered
    assert sent["headers"]["x-goog-api-key"] == CLIENT_KEY  # the client's own key
    assert sent["headers"]["x-goog-api-client"] == "genai-py/1.0"  # x-goog-* headers pass through
    assert "authorization" not in sent["headers"] and "x-api-key" not in sent["headers"]
    [(model, cost, cause, error, prompt, cached, stream, api)] = rows(proxy.ledger)
    assert (model, cause, error, prompt, cached, stream, api) == (MODEL, "first_write", None, 8_000, 0, 0,
                                                                   "generate_content")
    assert cost == pytest.approx(cost_of(MODEL, google.default))
    [rec] = proxy.records
    assert rec.provider == "gemini" and rec.session_id == "s1" and rec.response_model == MODEL
    assert rec.vertex_location is None and not rec.has_breakpoint and rec.engine is None


def test_the_v1_path_and_the_query_string_are_forwarded(google, serve):
    proxy, port = serve()
    send(port, api_path(version="v1") + "?key=" + CLIENT_KEY + "&$alt=json", request())
    assert google.targets == [f"{API}/v1/models/{MODEL}:generateContent?key={CLIENT_KEY}&$alt=json"]
    assert rows(proxy.ledger)[0][2] == "first_write"


def test_a_stream_is_relayed_unchanged_and_its_usage_read_from_the_last_chunk(google, serve):
    proxy, port = serve()
    meta = usage(9_000, cached=8_192, out=55, thoughts=20)
    google.script = [meta]
    status, raw, _ = send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    assert status == 200 and raw == b"".join(sse(chunks(MODEL, meta)))  # byte for byte
    sent = google.requests[0]
    assert sent["path"].endswith(":streamGenerateContent?alt=sse") and sent["body"] == request()
    [(model, cost, cause, error, prompt, cached, stream, _)] = rows(proxy.ledger, 1)
    # the first chunk said 9,000 prompt tokens and no read; the last, 8,192 read: the last is the turn's
    assert (model, error, prompt, cached, stream) == (MODEL, None, 9_000, 8_192, 1)
    assert cost == pytest.approx(cost_of(MODEL, meta))
    assert proxy.records[0].usage == meta


def test_a_stream_without_alt_sse_is_one_json_array_and_is_read_too(google, serve):
    proxy, port = serve()
    meta = usage(9_000, cached=4_096)
    google.script = [meta]
    status, raw, _ = send(port, api_path(method="streamGenerateContent"), request(), KEY)
    assert status == 200 and json.loads(raw) == chunks(MODEL, meta)
    [(_, cost, _, error, prompt, cached, stream, _)] = rows(proxy.ledger, 1)
    assert (error, prompt, cached, stream) == (None, 9_000, 4_096, 1)
    assert cost == pytest.approx(cost_of(MODEL, meta))


def test_a_stream_cut_before_its_last_chunk_is_a_failure_row(google, serve):
    proxy, port = serve()
    google.lines = sse(chunks(MODEL, usage(9_000))[:1])  # no finishReason: the answer did not end
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    [(_, cost, cause, error, *_)] = rows(proxy.ledger, 1)
    assert (cost, cause, error) == (None, None, "upstream_dropped")


def test_an_error_event_in_a_stream_is_a_failure_row(google, serve):
    proxy, port = serve()
    google.lines = sse([chunks(MODEL, usage(9_000))[0],
                        {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}])
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    assert rows(proxy.ledger, 1)[0][3] == "UNAVAILABLE"


def test_google_s_error_is_relayed_and_is_a_failure_row_labelled_as_on_a_stream(google, serve):
    proxy, port = serve()
    google.status = 400
    status, raw, _ = send(port, api_path(), request(), KEY)
    assert status == 400 and json.loads(raw)["error"]["status"] == "INVALID_ARGUMENT"
    google.status = 403
    send(port, vertex_path(method="streamGenerateContent") + "?alt=sse", request(), BEARER)  # refused at the start
    google.error_status = None  # an error body with no status: its HTTP status
    status, _, _ = send(port, api_path(), request(), KEY)
    assert status == 403
    google.status, google.error_status = 200, "UNAVAILABLE"
    google.lines = sse([{"error": {"code": 503, "message": "The model is overloaded."}}])  # mid-stream, no status
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    got = rows(proxy.ledger, 4)
    # Google's own status where its error body has one, else http_<status>: the same label, streamed or not
    assert [(r[2], r[3]) for r in got] == [(None, "INVALID_ARGUMENT"), (None, "INVALID_ARGUMENT"),
                                           (None, "http_403"), (None, "http_503")]


def test_an_answer_prefixwise_could_not_use_keeps_its_own_label(google, serve, otel_spans):
    # Prefixwise's own error body (an upstream not reached, a body cut off, a reply that is not JSON) has a numeric
    # `status`: it is not Google's, and the row keeps the label it has on every provider, which the report explains.
    from prefixwise.findings import findings, render

    proxy, port = serve(otel="genai")
    html = b"<!DOCTYPE html><html><body><p>404. That's an error.</p></body></html>"
    google.raw = (404, "text/html; charset=UTF-8", html, len(html))  # Google's own HTML 404 page
    assert send(port, api_path(), request(), KEY)[0] == 404
    assert send(port, vertex_path(method="streamGenerateContent") + "?alt=sse", request(), BEARER)[0] == 404
    reply_json = json.dumps(reply(MODEL, usage(9_000))).encode()
    google.raw = (200, "application/json", reply_json[:40], len(reply_json))  # cut off mid-body
    assert send(port, api_path(), request(), KEY)[0] == 502
    google.raw = None
    google.server.shutdown()
    google.server.server_close()  # nothing listens now: the upstream cannot be reached
    assert send(port, api_path(), request(), KEY)[0] == 502
    assert send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)[0] == 502
    got = rows(proxy.ledger, 5)
    assert [r[3] for r in got] == ["prefixwise_proxy_error"] * 5
    spans = _spans_when(otel_spans, 5)
    assert [span["error.type"] for span in spans] == ["prefixwise_proxy_error"] * 5
    text = render(findings(proxy.ledger))
    assert "5 x prefixwise_proxy_error" in text and "Prefixwise got no usable answer from the upstream" in text


def test_an_error_sent_as_raw_json_inside_a_stream_is_read_as_google_s(google, serve):
    # The google-genai SDK reads an error in an SSE stream line by line, with no `data:` (its _api_client.py:
    # "When API returns an error message, it comes line by line"); the proxy reads it the same way.
    proxy, port = serve()
    error = json.dumps({"error": {"code": 503, "message": "The model is overloaded. Please try again later.",
                                  "status": "UNAVAILABLE"}}, indent=2)
    lines = sse(chunks(MODEL, usage(9_000))[:1]) + [line.encode() + b"\n" for line in error.split("\n")]
    google.lines = lines
    status, raw, _ = send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    assert status == 200 and raw == b"".join(lines)  # relayed as received
    assert rows(proxy.ledger, 1)[0][2:4] == (None, "UNAVAILABLE")


# -- Vertex AI -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("location,factor", [("global", 1.0), ("us-central1", 1.1), ("europe-west4", 1.1)])
def test_vertex_generate_content_is_priced_in_its_location(google, serve, location, factor):
    upstream = "https://aiplatform.googleapis.com" if location == "global" else f"https://{location}-aiplatform.googleapis.com"
    proxy, port = serve(upstream, api_key=PROXY_KEY)
    meta = usage(10_000, cached=6_000, vertex=True)
    google.script = [meta]
    headers = {**BEARER, "x-goog-user-project": "my-billing-project"}
    status, raw, _ = send(port, vertex_path(location), request(), headers)
    assert status == 200 and json.loads(raw)["createTime"]
    [sent] = google.requests
    assert google.targets == [upstream + vertex_path(location)]
    assert sent["body"] == request()
    assert sent["headers"]["authorization"] == f"Bearer {TOKEN}"  # the client's own Google token
    assert sent["headers"]["x-goog-user-project"] == "my-billing-project"
    [(model, cost, _, error, *_)] = rows(proxy.ledger)
    assert model == MODEL and error is None
    assert cost == pytest.approx(cost_of(MODEL, meta) * factor)
    assert cost == pytest.approx(cost_of(MODEL, meta, location))
    assert proxy.records[0].vertex_location == location


def test_vertex_streams_by_its_path_and_its_usage_is_the_last_chunk_s(google, serve):
    proxy, port = serve(VERTEX)
    meta = usage(10_000, cached=8_000, vertex=True)
    google.script = [meta]
    status, raw, _ = send(port, vertex_path(method="streamGenerateContent", version="v1beta1") + "?alt=sse",
                          request(), BEARER)
    assert status == 200 and raw == b"".join(sse(chunks(MODEL, meta, vertex=True)))
    [(_, cost, _, error, prompt, cached, stream, _)] = rows(proxy.ledger, 1)
    assert (error, prompt, cached, stream) == (None, 10_000, 8_000, 1)
    assert cost == pytest.approx(cost_of(MODEL, meta, "us-central1"))


# -- auth ------------------------------------------------------------------------------------------------------

def _every_gemini_request(port):
    """Generate, stream and side paths, on both APIs, with each kind of client auth, and with none."""
    send(port, api_path(), request(), KEY)
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    send(port, api_path() + f"?key={CLIENT_KEY}", request())
    send(port, api_path(), request())  # no auth at all: Google refuses it, Prefixwise adds none
    send(port, vertex_path(), request(), BEARER)
    send(port, vertex_path(method="streamGenerateContent") + "?alt=sse", request(), BEARER)
    send(port, "/v1beta/models/gemini-4-neon:countTokens", {"contents": HISTORY}, KEY)
    send(port, "/v1beta/cachedContents", {"model": f"models/{MODEL}", "contents": HISTORY}, KEY)
    send(port, "/v1beta/cachedContents?pageSize=10", None, KEY, method="GET")
    send(port, vertex_path(method="countTokens"), {"contents": HISTORY}, BEARER)
    send(port, "/v1beta/openai/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
         {"Authorization": f"Bearer {CLIENT_KEY}"})


@pytest.mark.parametrize("upstream", [API, VERTEX])
def test_the_proxy_key_never_reaches_google(google, serve, upstream, monkeypatch):
    monkeypatch.setenv("PREFIXWISE_API_KEY", PROXY_KEY)
    proxy, port = serve(upstream)
    assert proxy.api_key == PROXY_KEY
    _every_gemini_request(port)
    assert len(google.requests) == 11
    for sent in google.requests:
        assert PROXY_KEY not in dump(sent), sent["path"]
        assert "x-api-key" not in sent["headers"]
    by_path = {r["path"]: r["headers"] for r in google.requests}
    assert by_path[api_path() + f"?key={CLIENT_KEY}"].get("authorization") is None  # the key in the URL alone
    assert by_path[vertex_path()]["authorization"] == f"Bearer {TOKEN}"
    assert by_path["/v1beta/openai/chat/completions"]["authorization"] == f"Bearer {CLIENT_KEY}"
    assert all(r["headers"].get("x-goog-api-key") in (None, CLIENT_KEY) for r in google.requests)
    # the engine endpoints' auth (an engine named for a Google URL) carries no key either
    assert proxy._engine_auth() == {}


def test_a_key_in_the_url_never_reaches_the_ledger_logs_records_or_errors(google, serve, tmp_path, capsys):
    ledger = tmp_path / "ledger.db"
    proxy, port = serve(ledger_path=str(ledger))
    query = f"?key={CLIENT_KEY}"
    send(port, api_path() + query, request(), {"X-Prefixwise-Session-Id": "s1"})
    send(port, api_path(method="streamGenerateContent") + f"?alt=sse&key={CLIENT_KEY}", request())
    send(port, vertex_path() + query, request())
    google.status = 400
    status, raw, _ = send(port, api_path() + query, request())  # Google's error, relayed
    assert status == 400
    google.status = 200
    rows(proxy.ledger, 4)
    # an error of Prefixwise's own: the path it names has no query
    proxy.handle = lambda *a, **kw: 1 / 0
    status, raw, _ = send(port, api_path() + query, request())
    assert status == 500 and CLIENT_KEY not in raw.decode()
    # an upstream that cannot be reached
    google.server.shutdown()
    google.server.server_close()
    status, raw, _ = send(port, api_path(method="streamGenerateContent") + query, request())
    assert status == 502 and CLIENT_KEY not in raw.decode()
    status, raw, _ = send(port, "/v1beta/models/gemini-4-neon:countTokens" + query, {"contents": []})
    assert status == 502 and CLIENT_KEY not in raw.decode()
    assert len(proxy.records) >= 5
    for rec in proxy.records:
        assert CLIENT_KEY not in json.dumps(rec.to_dict())
    for path in ["/ledger"] + [f"/requests/{r.request_id}" for r in proxy.records]:
        assert CLIENT_KEY not in send(port, path, None, method="GET")[1].decode()
    proxy.ledger.close_sinks(1)
    for f in tmp_path.iterdir():  # the database, and its journal or WAL
        assert CLIENT_KEY.encode() not in f.read_bytes(), f.name
    out = capsys.readouterr()
    assert "internal error on /v1beta/models/gemini-4-neon:generateContent" in out.err
    assert CLIENT_KEY not in out.out + out.err


def test_a_key_in_the_url_is_not_echoed_in_mock_mode(serve, capsys):
    proxy, port = serve(upstream="", mock=True)
    status, raw, _ = send(port, api_path() + f"?alt=sse&key={CLIENT_KEY}", request())
    assert status == 404 and CLIENT_KEY not in raw.decode() and "key=..." in raw.decode()
    assert rows(proxy.ledger) == []
    assert CLIENT_KEY not in capsys.readouterr().err


def test_a_mock_proxy_records_no_gemini_even_with_a_google_upstream(serve):
    # PREFIXWISE_MOCK_UPSTREAM=1 with a Google upstream: a Gemini path is a 404, never a mock answer in OpenAI's
    # shape recorded as Gemini's
    proxy, port = serve(API, mock=True)
    assert proxy.mock and proxy._gemini_upstream()
    assert proxy.gemini_route(api_path()) is None and proxy.gemini_route(vertex_path()) is None
    for path in (api_path(), api_path(method="streamGenerateContent") + "?alt=sse", vertex_path()):
        status, raw, _ = send(port, path, request(), KEY)
        assert status == 404 and b"not available in mock mode" in raw
    assert rows(proxy.ledger) == [] and proxy.records == []


def test_the_server_s_last_resort_error_line_scrubs_a_key(capsys):
    server = PrefixwiseHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        try:
            raise ValueError(f"URL can't contain control characters. '/v1beta/models/m:generateContent?key={CLIENT_KEY}\x01'")
        except ValueError:
            server.handle_error(None, ("127.0.0.1", 1))
    finally:
        server.server_close()
    err = capsys.readouterr().err
    assert "ValueError" in err and CLIENT_KEY not in err
    assert scrub_url_keys(f"/p?alt=sse&key={CLIENT_KEY}&x=1") == "/p?alt=sse&key=...&x=1"
    assert scrub_url_keys(f"/p?KEY={CLIENT_KEY}") == "/p?KEY=..."


def test_the_credential_in_the_prefix_key_is_the_client_s_and_not_the_proxy_s(google, serve):
    proxy, port = serve(api_key=PROXY_KEY)
    send(port, api_path(), request(), {"x-goog-api-key": "dummy-key-a"})
    send(port, api_path() + "?key=dummy-key-a", request())
    send(port, api_path(), request(), {"x-goog-api-key": "dummy-key-b"})
    a, a_in_url, b = (r.facts.prefix_key for r in proxy.records)
    assert a == a_in_url != b  # the same key, wherever the client put it, is the same workspace


# -- nothing added -----------------------------------------------------------------------------------------------

def test_nothing_is_added_and_no_fix_applies_even_with_every_fix_on(google, serve):
    proxy, port = serve(fixes=[*AVAILABLE_FIXES, "optimize"])
    body = request(tools=[{"functionDeclarations": [WEATHER, {"name": "a_tool", "description": "Another."}]}])
    # canonical_tools would sort the tools' keys and the schema's `required`: not on a Gemini request
    send(port, api_path(), {**body, "session_id": "s-in-body"}, KEY)
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", body, KEY)
    send(port, vertex_path(method="streamGenerateContent"), body, BEARER)
    for sent in google.requests:
        assert sent["body"] == body  # Prefixwise's own field removed, and nothing else changed
        assert json.dumps(sent["body"]) == json.dumps(body)  # in its order too
        assert "stream_options" not in sent["body"] and "model" not in sent["body"]
    assert len(rows(proxy.ledger, 3)) == 3  # a stream is recorded just after it ends for the client
    assert [r.fixes_applied for r in proxy.records] == [[], [], []]
    assert proxy.records[0].session_id == "s-in-body"


def test_gemini_s_own_parameters_are_recorded_and_no_engine_is_assumed(google, serve):
    proxy, port = serve(engine="vllm")  # an engine named for a Google upstream is a mistake: not Gemini's engine
    body = request(toolConfig={"functionCallingConfig": {"mode": "ANY"}},
                   generationConfig={"temperature": 0.2, "thinkingConfig": {"thinkingBudget": 1024}})
    send(port, api_path(), body, KEY)
    assert google.requests[0]["body"] == body
    [rec] = proxy.records
    assert set(rec.params) == {"toolConfig", "generationConfig.thinkingConfig"}  # sampling settings are not
    assert rec.engine is None and rec.engine_verdict is None


def test_a_body_s_own_model_field_is_kept(google, serve):
    proxy, port = serve()
    send(port, api_path(), {**request(), "model": "models/other"}, KEY)
    assert google.requests[0]["body"]["model"] == "models/other"
    assert proxy.records[0].model == MODEL  # recorded as the URL's model, which is the one called


# -- other upstreams and other paths ----------------------------------------------------------------------------

def test_a_gemini_path_to_another_upstream_passes_through_as_on_main(serve):
    up = Google()  # an OpenAI-compatible gateway, a mock server: anything that is not Google
    try:
        proxy, port = serve(up.url, api_key=PROXY_KEY)
        raw = json.dumps({**request(), "session_id": "kept"}).encode()
        send(port, api_path() + "?alt=json", raw, KEY)
        send(port, vertex_path(method="streamGenerateContent") + "?alt=sse", raw, BEARER)
        assert rows(proxy.ledger) == [] and proxy.records == []
        api_req, vertex_req = up.requests
        assert api_req["path"] == api_path() + "?alt=json" and api_req["raw"] == raw  # byte for byte
        assert vertex_req["raw"] == raw
        # as on main: to an upstream that is not Google, the proxy's key stands in for the client's on the
        # Gemini API's path; a Google Cloud path (/v1/projects/...) gets none
        assert api_req["headers"]["authorization"] == f"Bearer {PROXY_KEY}"
        assert vertex_req["headers"]["authorization"] == f"Bearer {TOKEN}"
        assert proxy.gemini_route(api_path()) is None
    finally:
        up.server.shutdown()


@pytest.mark.parametrize("path,method,body", [
    ("/v1beta/models/gemini-4-neon:countTokens", "POST", {"contents": HISTORY}),
    ("/v1beta/models/gemini-embedding-001:embedContent", "POST", {"content": {"parts": [{"text": "hi"}]}}),
    ("/v1beta/models/gemini-embedding-001:batchEmbedContents", "POST", {"requests": []}),
    ("/v1beta/cachedContents", "POST", {"model": f"models/{MODEL}", "contents": HISTORY, "ttl": "300s"}),
    ("/v1beta/cachedContents?pageSize=5", "GET", None),
    ("/v1beta/cachedContents/abc123", "DELETE", None),
    ("/upload/v1beta/files", "POST", {"file": {"display_name": "notes.txt"}}),
    ("/v1beta/openai/chat/completions", "POST", {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
    (vertex_path(method="countTokens"), "POST", {"contents": HISTORY}),
])
def test_gemini_s_other_paths_pass_through_unrecorded(google, serve, path, method, body):
    proxy, port = serve(api_key=PROXY_KEY)
    status, _, _ = send(port, path, body, KEY, method=method)
    assert status == 200
    [sent] = google.requests
    assert sent["path"] == path and sent["method"] == method and sent["body"] == body
    assert sent["headers"]["x-goog-api-key"] == CLIENT_KEY and PROXY_KEY not in dump(sent)
    assert rows(proxy.ledger) == [] and proxy.records == []


# -- the model that answered, and the causes over a conversation ----------------------------------------------------

def test_the_model_that_answered_is_recorded_priced_and_judged(google, serve):
    proxy, port = serve()
    google.answer = "gemini-3.8-flash"  # gemini-2.5-pro, rerouted (Google's deprecations page)
    meta = usage(10_000, out=1_000)
    google.script = [meta]
    path = api_path("gemini-2.5-pro")
    send(port, path, request(), KEY)
    rec = proxy.records[0]
    assert (rec.model, rec.response_model) == ("gemini-2.5-pro", "gemini-3.8-flash")
    assert rows(proxy.ledger)[0][1] == pytest.approx(T.request_cost("gemini-3.8-flash", "gemini", meta))
    # 3,000 then 3,300 tokens, nothing read: below gemini-3.8-flash's minimum (4,096), not gemini-2.5-pro's (2,048)
    google.script = [usage(3_000), usage(3_300)]
    for contents in (HISTORY[:3], HISTORY):
        send(port, path, request(contents, system=None, tools=None), {**KEY, "X-Prefixwise-Session-Id": "min"})
    assert rows(proxy.ledger)[-1][2] == "below_min_prefix"
    # a response that names no model: judged by the model requested, whose minimum the prompt is above
    google.answer = ""
    google.script = [usage(3_000), usage(3_300)]
    for contents in (HISTORY[:3], HISTORY):
        send(port, path, request(contents, system=None, tools=None), {**KEY, "X-Prefixwise-Session-Id": "none"})
    assert proxy.records[-1].response_model is None
    assert rows(proxy.ledger)[-1][2] == "routing_miss"


def test_the_causes_over_a_multi_turn_conversation(google, serve):
    proxy, port = serve(VERTEX)
    conv = {**BEARER, "X-Prefixwise-Session-Id": "conv-1"}
    history = list(HISTORY)
    turns = [  # (body, usage, streamed)
        (request(history[:3]), usage(6_000), False),
        (request(history), usage(6_400, cached=6_000), True),  # appended to, and read: a hit
        (request(history + [model_says("Probably not."), user("Thanks.")],
                 tools=TOOLS + [{"codeExecution": {}}]), usage(6_800), False),  # a tool added
        (request(history + [model_says("Probably not."), user("Thanks."), model_says("Welcome."), user("More?")],
                 tools=TOOLS + [{"codeExecution": {}}], system={"parts": [{"text": "You are terse."}]}),
         usage(7_200), True),  # the system instruction rewritten
        (request(history + [model_says("Probably not."), user("Thanks."), model_says("Welcome."), user("More?"),
                            model_says("Nothing more."), user("Bye.")],
                 tools=TOOLS + [{"codeExecution": {}}], system={"parts": [{"text": "You are terse."}]}),
         usage(7_600, cached=7_168), False),  # unchanged again, and read
    ]
    google.script = [meta for _, meta, _ in turns]
    for i, (body, _, streamed) in enumerate(turns):
        method = "streamGenerateContent" if streamed else "generateContent"
        status, _, _ = send(port, vertex_path(method=method) + ("?alt=sse" if streamed else ""), body, conv)
        assert status == 200
        rows(proxy.ledger, i + 1)  # (a stream is recorded right after it ends for the client)
    got = rows(proxy.ledger, len(turns))
    assert [r[2] for r in got] == ["first_write", "none", "tool_catalog_change", "system_edit", "none"]
    assert [r[6] for r in got] == [0, 1, 0, 1, 0]
    for (body, meta, _), row in zip(turns, got):
        assert row[1] == pytest.approx(cost_of(MODEL, meta, "us-central1"))


# -- the stream reader ---------------------------------------------------------------------------------------------

def test_the_last_chunk_that_carries_usage_is_the_turn_s():
    acc = StreamAccumulator("gemini")
    first, last = chunks(MODEL, usage(9_000, cached=4_096))
    trailing = {"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "index": 0}]}  # no usage
    for line in sse([first, last, trailing]):
        assert acc.feed(line) is True  # every line goes to the client
    assert acc.complete and not acc.error
    assert acc.payload == {"usageMetadata": last["usageMetadata"], "modelVersion": MODEL,
                           "responseId": last["responseId"], "candidates": [{"index": 0, "finishReason": "STOP"}]}
    blocked = StreamAccumulator("gemini")  # a prompt blocked outright: no candidates, and the answer ended
    blocked.feed_event({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": usage(100, out=0)})
    assert blocked.complete
    for err, label in (({"code": 503, "status": "UNAVAILABLE"}, "UNAVAILABLE"), ({"code": 500}, "http_500"),
                       ({"code": 500, "status": 500}, "http_500"), ({"status": ""}, "upstream_error")):
        failed = StreamAccumulator("gemini")  # Google's status when it is one (a non-empty string), else the code
        failed.feed_event({"error": err})
        assert failed.error == label, err


# -- the google-genai SDK ---------------------------------------------------------------------------------------------

def _genai():
    return pytest.importorskip("google.genai")


def test_the_genai_sdk_s_gemini_api_client_is_recorded(google, serve):
    genai = _genai()
    proxy, port = serve(api_key=PROXY_KEY)
    client = genai.Client(api_key=CLIENT_KEY, http_options={"base_url": f"http://127.0.0.1:{port}"})
    google.script = [usage(6_000), usage(6_400, cached=6_000)]
    out = client.models.generate_content(
        model=MODEL, contents="What's the weather in Paris?",
        config={"system_instruction": SYSTEM["parts"][0]["text"], "temperature": 0.2})
    assert out.text == "Yes, take an umbrella." and out.model_version == MODEL
    streamed = "".join(c.text or "" for c in client.models.generate_content_stream(
        model=MODEL, contents="What's the weather in Paris?",
        config={"system_instruction": SYSTEM["parts"][0]["text"], "temperature": 0.2}))
    assert streamed == "Yes, take an umbrella."
    first, second = google.requests
    version = first["path"].split("/")[1]  # the SDK's default: v1 in google-genai 3.x, v1beta before
    assert version in ("v1", "v1beta")
    assert first["path"] == f"/{version}/models/{MODEL}:generateContent"
    assert second["path"] == f"/{version}/models/{MODEL}:streamGenerateContent?alt=sse"
    for sent in (first, second):
        assert sent["headers"]["x-goog-api-key"] == CLIENT_KEY and "x-goog-api-client" in sent["headers"]
        assert PROXY_KEY not in dump(sent)
    got = rows(proxy.ledger, 2)
    assert [(r[0], r[3], r[5], r[6]) for r in got] == [(MODEL, None, 0, 0), (MODEL, None, 6_000, 1)]
    assert got[0][2] == "first_write"
    assert got[1][1] == pytest.approx(cost_of(MODEL, usage(6_400, cached=6_000)))


def test_the_genai_sdk_s_vertex_client_is_recorded_in_its_location(google, serve):
    genai = _genai()
    from google.oauth2.credentials import Credentials

    proxy, port = serve(VERTEX, api_key=PROXY_KEY)
    client = genai.Client(vertexai=True, project="my-project", location="us-central1",
                          credentials=Credentials(token=TOKEN), http_options={"base_url": f"http://127.0.0.1:{port}"})
    meta = usage(10_000, cached=8_000, vertex=True)
    google.script = [meta, meta]
    out = client.models.generate_content(model=MODEL, contents="Should I take an umbrella?")
    assert out.text == "Yes, take an umbrella."
    "".join(c.text or "" for c in client.models.generate_content_stream(model=MODEL, contents="And tomorrow?"))
    first, second = google.requests
    assert first["path"] == vertex_path(version="v1beta1")
    assert second["path"] == vertex_path(method="streamGenerateContent", version="v1beta1") + "?alt=sse"
    for sent in (first, second):
        assert sent["headers"]["authorization"] == f"Bearer {TOKEN}" and PROXY_KEY not in dump(sent)
    got = rows(proxy.ledger, 2)
    assert [(r[0], r[3], r[6]) for r in got] == [(MODEL, None, 0), (MODEL, None, 1)]
    for row in got:
        assert row[1] == pytest.approx(cost_of(MODEL, meta, "us-central1"))
        assert row[1] == pytest.approx(cost_of(MODEL, meta) * 1.1)


# -- OpenTelemetry ------------------------------------------------------------------------------------------------

@pytest.fixture
def otel_spans():
    """Spans from the proxy, in memory: added to the process's tracer provider (one per process, which
    tests/test_otel.py may have set already)."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        trace.set_tracer_provider(TracerProvider())
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    yield exporter
    exporter.shutdown()  # (it keeps nothing more once shut down)


def _spans_when(exporter, n, timeout=5.0):
    deadline = time.monotonic() + timeout
    while len(exporter.get_finished_spans()) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    return [dict(s.attributes, _name=s.name) for s in exporter.get_finished_spans()]


@pytest.mark.parametrize("upstream,path,provider_name,location", [
    (API, api_path, "gcp.gemini", None),
    (VERTEX, vertex_path, "gcp.vertex_ai", "us-central1"),
])
def test_spans_follow_the_genai_conventions_for_gemini(google, serve, otel_spans, upstream, path, provider_name,
                                                       location):
    proxy, port = serve(upstream, otel="genai")
    google.answer = "gemini-3.8-flash"  # the model that answered, named by modelVersion
    meta = usage(9_000, cached=8_192, out=55, thoughts=20)
    google.script = [meta, meta]
    body = request(generationConfig={"maxOutputTokens": 256, "seed": 7, "candidateCount": 2, "temperature": 0.2})
    auth = KEY if location is None else BEARER
    send(port, path(), body, {**auth, "X-Prefixwise-Session-Id": "conv-otel"})
    send(port, path(method="streamGenerateContent") + "?alt=sse", body, {**auth, "X-Prefixwise-Session-Id": "conv-otel"})
    plain, streamed = _spans_when(otel_spans, 2)
    for span in (plain, streamed):
        assert span["_name"] == f"generate_content {MODEL}"
        assert span["gen_ai.operation.name"] == "generate_content"  # the GenAI registry's operation for it
        assert span["gen_ai.provider.name"] == provider_name
        assert span["gen_ai.request.model"] == MODEL and span["gen_ai.response.model"] == "gemini-3.8-flash"
        assert span["gen_ai.response.id"] == "mR8vafqLBdW5nvgP2Ka1oAo"
        assert tuple(span["gen_ai.response.finish_reasons"]) == ("STOP",)
        # usageMetadata: the prompt with its cached part, and output with thoughts (as the ledger counts them)
        assert span["gen_ai.usage.input_tokens"] == 9_000
        assert span["gen_ai.usage.cache_read.input_tokens"] == 8_192
        assert span["gen_ai.usage.output_tokens"] == 75
        assert span["gen_ai.usage.reasoning.output_tokens"] == 20  # thoughtsTokenCount, inside output_tokens
        assert "gen_ai.usage.cache_write.input_tokens" not in span  # Gemini reports no write
        assert (span["gen_ai.request.max_tokens"], span["gen_ai.request.seed"],
                span["gen_ai.request.choice.count"]) == (256, 7, 2)
        assert span["gen_ai.conversation.id"] == "conv-otel"
        assert span["prefixwise.cache.cause"] and span["prefixwise.cost_usd"] > 0
        assert "openai.api.type" not in span
    assert "gen_ai.request.stream" not in plain and streamed["gen_ai.request.stream"] is True


def test_a_failed_gemini_call_is_an_error_span_with_google_s_status(google, serve, otel_spans):
    proxy, port = serve(otel="genai")
    google.status = 429
    google.error_status = "RESOURCE_EXHAUSTED"
    send(port, api_path(), request(), KEY)
    [span] = _spans_when(otel_spans, 1)
    assert span["error.type"] == "RESOURCE_EXHAUSTED" and span["gen_ai.provider.name"] == "gcp.gemini"
    assert not any(k.startswith("gen_ai.usage.") for k in span)


def test_a_span_s_input_adds_the_tool_use_prompt_and_the_ledger_does_not(google, serve, otel_spans):
    # toolUsePromptTokenCount (a built-in tool's results: Google Search, code execution) is reported apart from
    # promptTokenCount: the span's input is the whole input, as the GenAI registry's reference google-genai
    # instrumentation computes it; the ledger keeps the prompt, which is what the cache is judged on.
    proxy, port = serve(otel="genai")
    meta = {**usage(9_000, cached=4_096, out=40), "toolUsePromptTokenCount": 300}
    meta["totalTokenCount"] += 300
    google.script = [meta, meta]
    send(port, api_path(), request(), KEY)
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", request(), KEY)
    for span in _spans_when(otel_spans, 2):
        assert span["gen_ai.usage.input_tokens"] == 9_300
        assert span["gen_ai.usage.cache_read.input_tokens"] == 4_096 and span["gen_ai.usage.output_tokens"] == 40
        assert "gen_ai.usage.reasoning.output_tokens" not in span  # no thoughtsTokenCount: none reported
    assert [r[4] for r in rows(proxy.ledger, 2)] == [9_000, 9_000]
    # (and the tool-use prompt is still billed, at the input rate)
    assert rows(proxy.ledger)[0][1] == pytest.approx(cost_of(MODEL, meta))


def test_a_stream_s_finish_reasons_are_in_candidate_order(google, serve, otel_spans):
    # candidateCount 2: candidate 1 ends first (MAX_TOKENS), candidate 0 in the last chunk (STOP); the span lists
    # them in the order of the candidates, as a response that is not streamed does
    proxy, port = serve(otel="genai")

    def cand(i, text, finish=None):
        c = {"content": {"role": "model", "parts": [{"text": text}]}, "index": i}
        return {**c, "finishReason": finish} if finish else c
    meta = usage(9_000, out=80)
    events = [{"candidates": [cand(0, "Yes, "), cand(1, "No.", "MAX_TOKENS")], "modelVersion": MODEL,
               "responseId": "r-2", "usageMetadata": {"promptTokenCount": 9_000, "totalTokenCount": 9_000}},
              {"candidates": [cand(0, "take an umbrella.", "STOP")], "modelVersion": MODEL, "responseId": "r-2",
               "usageMetadata": meta}]
    google.lines = sse(events)
    body = request(generationConfig={"candidateCount": 2})
    send(port, api_path(method="streamGenerateContent") + "?alt=sse", body, KEY)
    [span] = _spans_when(otel_spans, 1)
    assert tuple(span["gen_ai.response.finish_reasons"]) == ("STOP", "MAX_TOKENS")
    assert span["gen_ai.request.choice.count"] == 2
    acc = StreamAccumulator("gemini")
    for line in sse(events):
        acc.feed(line)
    assert acc.payload["candidates"] == [{"index": 0, "finishReason": "STOP"}, {"index": 1, "finishReason": "MAX_TOKENS"}]
