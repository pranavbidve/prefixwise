"""Prefixwise never follows a redirect: Python's default opener would send the client's credentials
(Authorization, x-api-key, api-key) to whatever address the redirect names."""

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prefixwise import nofollow
from prefixwise.engines import probe_upstream
from prefixwise.proxy import PrefixwiseHTTPServer, PrefixwiseProxy, make_handler
from prefixwise.sinks import ClickHouseBackend
from prefixwise.transport import Reject

MSG = {"model": "claude-sonnet-5-5", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
CHAT = {"model": "gpt-5.6-luna", "messages": [{"role": "user", "content": "hi"}]}


class Server:
    """Answers every request with `status` (a redirect to `location` for a 3xx) and keeps what it saw."""

    def __init__(self, status=200, location=None):
        self.seen = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _any(self):
                n = int(self.headers.get("Content-Length", 0) or 0)
                if n:
                    self.rfile.read(n)
                outer.seen.append({"method": self.command, "path": self.path,
                                   "headers": {k.lower(): v for k, v in self.headers.items()}})
                body = b"<html>moved</html>" if location else b"{}"
                self.send_response(status)
                if location:
                    self.send_header("Location", location + self.path)
                self.send_header("Content-Type", "text/html" if location else "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            do_GET = do_POST = do_HEAD = _any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def elsewhere():
    s = Server()
    yield s
    s.close()


def start(proxy):
    server = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def call(url, body=None, headers=None, method="POST"):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_python_s_default_opener_would_send_the_key_on():
    """Why this matters: the behaviour nofollow avoids, shown on the stdlib itself."""
    target = Server()
    redirect = Server(302, target.url)
    try:
        req = urllib.request.Request(redirect.url + "/v1/messages", data=b"{}", method="POST",
                                     headers={"x-api-key": "secret"})
        with urllib.request.urlopen(req, timeout=10):
            pass
        assert target.seen and target.seen[0]["headers"].get("x-api-key") == "secret"
    finally:
        target.close()
        redirect.close()


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_nofollow_raises_on_every_redirect(code, elsewhere):
    redirect = Server(code, elsewhere.url)
    try:
        req = urllib.request.Request(redirect.url + "/x", headers={"Authorization": "Bearer secret"})
        with pytest.raises(urllib.error.HTTPError) as info:
            nofollow.urlopen(req, timeout=10)
        assert info.value.code == code
        assert elsewhere.seen == []
        assert elsewhere.url in nofollow.redirect_note(info.value)
    finally:
        redirect.close()


@pytest.mark.parametrize("code", [300, 304, 305, 404])
def test_a_status_urllib_does_not_follow_is_not_called_a_redirect(code):
    redirect = Server(code, "http://127.0.0.1:1")
    try:
        with pytest.raises(urllib.error.HTTPError) as info:
            nofollow.urlopen(urllib.request.Request(redirect.url + "/x"), timeout=10)
        assert info.value.code == code
        assert nofollow.redirect_note(info.value) is None
    finally:
        redirect.close()


ANTHROPIC = {"x-api-key": "client-secret", "anthropic-version": "2023-06-01"}
OPENAI = {"Authorization": "Bearer client-secret"}


# 302: what Python's default opener follows on a POST (as a GET, headers and all); 307: what it does not.
# GET /v1/models (passed through): every redirect code was followed there.
@pytest.mark.parametrize("code", [302, 307])
@pytest.mark.parametrize("method, path, body, headers", [
    ("POST", "/v1/messages", MSG, ANTHROPIC),
    ("POST", "/v1/chat/completions", CHAT, OPENAI),
    ("POST", "/v1/chat/completions", {**CHAT, "stream": True}, OPENAI),
    ("POST", "/v1/messages/count_tokens", MSG, ANTHROPIC),
    ("GET", "/v1/models", None, OPENAI),
])
def test_the_proxy_does_not_follow_an_upstream_redirect(code, method, path, body, headers, elsewhere):
    redirect = Server(code, elsewhere.url)
    proxy = PrefixwiseProxy(upstream_url=redirect.url, api_key="proxy-secret")
    server, base = start(proxy)
    try:
        status, raw, got = call(base + path, body, headers, method)
        assert status == 502
        assert got.get("x-should-retry") == "false"  # a retry would be redirected again
        message = json.loads(raw)["error"]["message"]
        assert "redirect" in message and elsewhere.url in message
        assert len(redirect.seen) == 1  # the upstream was asked once
        assert elsewhere.seen == []      # and nothing, key or body, went on
    finally:
        server.shutdown()
        server.server_close()
        redirect.close()


def test_the_engine_probe_does_not_follow_a_redirect(elsewhere):
    redirect = Server(302, elsewhere.url)
    try:
        probe_upstream(redirect.url + "/v1", api_key="engine-secret")
        assert redirect.seen  # it asked
        assert elsewhere.seen == []
    finally:
        redirect.close()


@pytest.mark.parametrize("code", [302, 307])  # Python's default opener follows a POST's 302 as a GET
def test_the_clickhouse_sink_does_not_follow_a_redirect(code, elsewhere):
    redirect = Server(code, elsewhere.url)
    try:
        backend = ClickHouseBackend(redirect.url, "t", user="u", password="ch-secret")
        with pytest.raises(Reject, match=f"HTTP {code}"):  # it would never succeed: the batch is dropped
            backend.deliver([{"a": 1}])
        assert elsewhere.seen == []
    finally:
        redirect.close()
