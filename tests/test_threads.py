"""Anthropic message threads, server-side fallback and inline tools, through the three ways in.

A thread's continue request carries only the messages since the previous response, and leaves the
system prompt and tools out: the API rebuilds the conversation from the thread. Prefixwise judges
that conversation, and forwards the request unchanged. The requests and
responses here follow the shapes of Anthropic's message-threads, refusals-and-fallback and
inline-tools pages (read 2026-11-28); the upstream is a scripted server on localhost."""

import http.client
import importlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import prefixwise.threads as threads_mod
from prefixwise.classifier import UNSEEN_THREAD
from prefixwise.litellm_callback import PrefixwiseCallback
from prefixwise.pricing import PriceTable
from prefixwise.proxy import PrefixwiseHTTPServer, PrefixwiseProxy, extract_blocks, make_handler
from prefixwise.sdk import Recorder
from prefixwise.threads import ThreadStore
from test_classifier_verdicts import claude, idle

OPUS = "claude-opus-5-5"
FALLBACK = "claude-opus-5"
SYS = "You are a careful coding agent working in a Python repository. " * 160
TOOLS = [{"name": "read_file", "description": "Read a file from the workspace",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
BETA = {"anthropic-beta": "message-threads-2026-08-12"}
S = {"x-prefixwise-session-id": "s", **BETA}
TOP = {"type": "ephemeral"}  # the top-level cache_control: a fixed field of the thread

U1 = {"role": "user", "content": "Read setup.py and tell me what it does."}
TR = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "from setuptools import setup"}]}
U3 = {"role": "user", "content": "And what do the tests cover?"}
U4 = {"role": "user", "content": "Thanks. Summarise both in one line."}
TURNS = [[U1], [TR], [U3], [U4]]  # what each turn adds


def text(rid, words, model=OPUS):
    return {"id": rid, "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": words}], "stop_reason": "end_turn"}


REPLIES = [{"id": "msg_t1", "type": "message", "role": "assistant", "model": OPUS, "stop_reason": "tool_use",
            "content": [{"type": "text", "text": "Reading it."},
                        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "setup.py"}}]},
           text("msg_t2", "It packages the project."), text("msg_t3", "They cover the CLI."),
           text("msg_t4", "A package and its CLI tests.")]


def fallback_iterations(model=FALLBACK):
    """usage.iterations after a server-side fallback: the declined attempt, then the one that answered."""
    return [{"type": "message", "model": OPUS, "input_tokens": 0, "output_tokens": 0},
            {"type": "fallback_message", "model": model, "input_tokens": 10, "output_tokens": 5}]


def sse(message: dict) -> list[dict]:
    """A message as the stream Anthropic sends: the id and model in message_start, each block in
    pieces, and usage.iterations (a fallback's entry among them) in the final message_delta."""
    usage = dict(message["usage"])
    iterations = usage.pop("iterations", None)
    start = message.get("_start_usage") or usage  # (after a mid-output decline: the declined attempt's)
    out = [{"type": "message_start", "message": {**{k: v for k, v in message.items() if k not in ("content", "_start_usage")},
                                                  "content": [], "stop_reason": None,
                                                  "usage": {**start, "output_tokens": 1}}}]
    for i, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            out.append({"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}})
            raw = json.dumps(block["input"])
            for piece in (raw[:5], raw[5:]):
                out.append({"type": "content_block_delta", "index": i,
                            "delta": {"type": "input_json_delta", "partial_json": piece}})
        else:
            out.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            for piece in (block["text"][:4], block["text"][4:]):
                out.append({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": piece}})
        out.append({"type": "content_block_stop", "index": i})
    final = {"output_tokens": usage.get("output_tokens", 5)}
    if iterations is not None:
        final["iterations"] = iterations
    out.append({"type": "message_delta", "delta": {"stop_reason": message["stop_reason"]}, "usage": final})
    out.append({"type": "message_stop"})
    return out


class Upstream:
    """A scripted Anthropic API on localhost: each POST gets the next answer (a message, sent as JSON
    or, when the request streams, as its events), and the bytes of every request are kept."""

    def __init__(self):
        self.answers: list[dict] = []
        self.sent: list[bytes] = []
        up = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                up.sent.append(data)
                answer = up.answers.pop(0)
                if "_status" in answer:  # an error, as the API sends it (a 404 thread_not_found)
                    raw = json.dumps({k: v for k, v in answer.items() if k != "_status"}).encode()
                    self.send_response(answer["_status"])
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if json.loads(data).get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for ev in sse(answer):
                        self.wfile.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())
                    return
                raw = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def script(self, replies, usages):
        self.answers += [{**r, "usage": u} for r, u in zip(replies, usages)]


@pytest.fixture
def upstream():
    made = []

    def make():
        made.append(Upstream())
        return made[-1]
    yield make
    for u in made:
        u.server.shutdown()


def proxy_for(up, **kw):
    return PrefixwiseProxy(upstream_url=up.url, api_key="k", **kw)


def rows(proxy):
    with proxy.ledger.reader() as c:
        c.row_factory = None
        return c.execute("SELECT cause, legit, prompt_tokens, cached_tokens, avoidable_tokens, avoidable_cost, "
                         "missed_tokens, missed_cost, detail, secondary_causes, divergence_role, divergence_index, "
                         "model, cost, evidence FROM entries ORDER BY id").fetchall()


def figures(proxy):
    """Every figure of every row, the evidence with its numbers masked (timings differ by milliseconds)."""
    return [tuple(r[:-1]) + (re.sub(r"\d+(\.\d+)?", "N", r[-1] or ""),) for r in rows(proxy)]


def head(marked=True):
    body = {"model": OPUS, "max_tokens": 1024, "tools": TOOLS,
            "system": [{"type": "text", "text": SYS, **({"cache_control": TOP} if marked else {})}]}
    if marked:
        body["cache_control"] = TOP
    return body


def full_requests(proxy, replies, marked=True, gaps=(0, 0, 0, 0), session=S):
    """The conversation sent the usual way: the whole of it every turn."""
    msgs, out = [], []
    for i, added in enumerate(TURNS[:len(replies)]):
        if gaps[i]:
            idle(proxy, gaps[i], session="s")
        msgs = msgs + added
        result, _ = proxy.handle("anthropic", {**head(marked), "messages": msgs}, session)
        out.append(result["response"])
        msgs = msgs + [{"role": "assistant", "content": result["response"]["content"]}]
    return out


def thread_requests(proxy, replies, marked=True, gaps=(0, 0, 0, 0), session=S, sent=None):
    """The same conversation as a message thread: a create request, then continue requests that carry
    only what each turn adds, with the fixed fields and without the system prompt and tools."""
    out, previous = [], None
    for i, added in enumerate(TURNS[:len(replies)]):
        if gaps[i]:
            idle(proxy, gaps[i], session="s")
        if previous is None:
            body = {**head(marked), "messages": added, "thread": {"type": "create"}}
        else:
            body = {"model": OPUS, "max_tokens": 1024, **({"cache_control": TOP} if marked else {}),
                    "messages": added, "thread": {"type": "continue", "previous_message_id": previous}}
        if sent is not None:
            sent.append(body)
        result, _ = proxy.handle("anthropic", body, session)
        out.append(result["response"])
        previous = result["response"]["id"]
    return out


MARKED = [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10), claude(read=2490, write=60, fresh=10),
          claude(read=0, write=2600, fresh=10)]


@pytest.mark.parametrize("case", ["hits, then an expiry", "hits, then a routing miss", "no markers: waste"])
def test_a_thread_gets_what_the_same_conversation_sent_in_full_gets(upstream, case):
    """Create, then three continues, against the same conversation sent as full requests: the same
    causes, cached tokens, avoidable and missed figures and evidence on every row."""
    marked, gaps, usages = True, (0, 0, 0, 0), MARKED
    if case == "hits, then an expiry":
        gaps = (0, 0, 0, 400)
    if case == "no markers: waste":
        marked, usages = False, [claude(fresh=2400), claude(fresh=2500), claude(fresh=2560), claude(fresh=2620)]
    got = {}
    for way, run in (("full", full_requests), ("thread", thread_requests)):
        up = upstream()
        up.script(REPLIES, usages)
        proxy = proxy_for(up)
        run(proxy, REPLIES, marked=marked, gaps=gaps)
        got[way] = figures(proxy)
    assert got["thread"] == got["full"]
    causes = [r[0] for r in got["thread"]]
    expected = {"hits, then an expiry": ["first_write", "none", "none", "ttl_expired"],
                "hits, then a routing miss": ["first_write", "none", "none", "routing_miss"],
                "no markers: waste": ["first_write", "breakpoint_misplaced", "breakpoint_misplaced",
                                      "breakpoint_misplaced"]}[case]
    assert causes == expected
    if case == "no markers: waste":
        assert all(r[4] > 0 for r in got["thread"][1:])  # avoidable tokens, the same as sent in full
    if case == "hits, then an expiry":
        assert got["thread"][3][6] == 2550  # what the expiry sent again: what the previous turn left


def test_a_continue_request_is_judged_as_the_conversation_it_stands_for(upstream):
    up = upstream()
    up.script(REPLIES, MARKED)
    proxy = proxy_for(up)
    thread_requests(proxy, REPLIES[:3])
    full, rebuilt = proxy.threads.expand("msg_t3", {"model": OPUS, "messages": [U4]})
    assert rebuilt == {1, 3, 5}  # the replies, rebuilt from the responses: compared by content
    assert full["system"] == head()["system"] and full["tools"] == TOOLS and full["cache_control"] == TOP
    assert full["messages"] == [U1, {"role": "assistant", "content": REPLIES[0]["content"]}, TR,
                                {"role": "assistant", "content": REPLIES[1]["content"]}, U3,
                                {"role": "assistant", "content": REPLIES[2]["content"]}, U4]
    assert "thread" not in full
    # One lane, one conversation: the continue requests were filed under the thread's opening message.
    lane = proxy.lane_threads[("s", OPUS)]
    assert len(lane.threads) == 1


def test_a_change_inside_a_thread_is_still_named(upstream):
    """A thread cannot rewrite its history, and a fixed field sent with another value is refused. A
    change takes a new thread: a create request with the full conversation and the new value. It is
    compared with the thread's last turn like any request."""
    up = upstream()
    up.script(REPLIES[:2] + [text("msg_n1", "Edited."), text("msg_n2", "Effort.")],
              [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10), claude(write=2600, fresh=10),
               claude(read=0, write=2700, fresh=10)])
    proxy = proxy_for(up)
    replies = thread_requests(proxy, REPLIES[:2])
    conversation = [U1, {"role": "assistant", "content": replies[0]["content"]}, TR,
                    {"role": "assistant", "content": replies[1]["content"]}, U3]
    edited = {**head(), "system": [{"type": "text", "text": SYS + "Never use tabs.", "cache_control": TOP}],
              "messages": conversation, "thread": {"type": "create"}}
    _, entry = proxy.handle("anthropic", edited, S)
    assert (entry.cause, entry.legit) == ("system_edit", None) and entry.divergence_role == "system"
    # And a continue request whose fixed field differs (the API refuses it; were it answered, the value
    # the request carried is the one judged): the change is named, not hidden by the thread's value.
    effort = {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "output_config": {"effort": "low"},
              "messages": [U4], "thread": {"type": "continue", "previous_message_id": "msg_n1"}}
    _, entry = proxy.handle("anthropic", effort, S)
    assert (entry.cause, entry.legit) == ("param_rendered", None), entry.evidence


def test_a_continue_after_a_long_idle_is_an_expiry(upstream):
    up = upstream()
    up.script(REPLIES[:3], [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10),
                            claude(read=0, write=2500, fresh=10)])
    proxy = proxy_for(up)
    thread_requests(proxy, REPLIES[:3], gaps=(0, 0, 700))
    assert [r[0] for r in rows(proxy)] == ["first_write", "none", "ttl_expired"]


def test_a_fixed_field_a_continue_request_leaves_out_stands_at_the_threads_value(upstream):
    """The parameters compared are the thread's: `thinking` set on the create request and not sent
    again is still in force, so a miss soon after is not a changed parameter."""
    up = upstream()
    up.script(REPLIES[:2], [claude(write=2400, fresh=10), claude(read=0, write=2490, fresh=10)])
    proxy = proxy_for(up)
    proxy.handle("anthropic", {**head(), "thinking": {"type": "adaptive"}, "messages": [U1],
                               "thread": {"type": "create"}}, S)
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
                                          "thread": {"type": "continue", "previous_message_id": "msg_t1"}}, S)
    assert entry.cause == "routing_miss" and "param_rendered" not in (entry.secondary_causes or "")


def test_a_continue_whose_thread_was_never_seen_is_unknown_and_nothing_else(upstream):
    """After a restart, or a thread another process saw: the request carries two messages of a
    conversation whose start is not known. Nothing about its history is judged: no change cause, no
    detail, no first changed block, no figure from another turn, and no state left behind."""
    up = upstream()
    up.script([text("msg_x1", "a"), text("msg_x2", "b")], [claude(read=0, write=40, fresh=10)] * 2)
    proxy = proxy_for(up)
    body = {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3],
            "thread": {"type": "continue", "previous_message_id": "msg_from_before_the_restart"}}
    _, first = proxy.handle("anthropic", body, S)
    # its own response is no better known: the conversation before it is still missing
    _, second = proxy.handle("anthropic", {**body, "messages": [U4],
                                           "thread": {"type": "continue", "previous_message_id": "msg_x1"}}, S)
    for entry in (first, second):
        assert (entry.cause, entry.legit, entry.evidence) == ("unknown", None, UNSEEN_THREAD)
        assert (entry.avoidable_tokens, entry.missed_tokens, entry.detail, entry.secondary_causes,
                entry.divergence_role, entry.gap_seconds, entry.cache_age_seconds,
                entry.unread_write_tokens) == (0, None, None, None, None, None, None, None)
    assert ("s", OPUS) not in proxy.lane_threads and len(proxy.threads) == 0


def test_an_unseen_thread_does_not_disturb_a_known_one_in_the_same_session(upstream):
    up = upstream()
    up.script(REPLIES[:2] + [text("msg_x", "x")] + REPLIES[2:3],
              [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10), claude(fresh=30),
               claude(read=2490, write=60, fresh=10)])
    proxy = proxy_for(up)
    thread_requests(proxy, REPLIES[:2])
    proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "cache_control": TOP, "messages": [U4],
                               "thread": {"type": "continue", "previous_message_id": "msg_elsewhere"}}, S)
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3],
                                          "thread": {"type": "continue", "previous_message_id": "msg_t2"}}, S)
    assert [r[0] for r in rows(proxy)] == ["first_write", "none", "unknown", "none"]
    assert entry.cached_tokens == 2490 and entry.divergence_index == 5  # appended from A2 on: tools, system, U1, A1, TR before


def test_the_thread_store_is_an_lru_with_a_byte_budget():
    store = ThreadStore(limit=2)
    for n in range(3):
        store.remember(f"msg_c{n}", None, {**head(), "messages": [U1]}, {"role": "assistant", "content": "ok"})
    assert len(store) == 2 and "msg_c0" not in store and store.expand("msg_c0", {"messages": [U3]}) is None
    store.remember("msg_c1b", "msg_c1", {"messages": [U3]}, None)  # continuing c1 makes it the most recent
    store.remember("msg_c3", None, {**head(), "messages": [U1]}, None)
    assert "msg_c1b" in store and "msg_c2" not in store and store.expand("msg_c1b", {"messages": []})[0]["messages"][-1] == U3
    small = ThreadStore(limit=100, max_bytes=len(json.dumps(head(), separators=(",", ":"))) * 3)
    for n in range(5):
        small.remember(f"msg_b{n}", None, {**head(), "messages": [U1]}, None)
    assert 1 <= len(small) < 5 and "msg_b4" in small and small.bytes <= small.max_bytes
    huge = ThreadStore(limit=100, max_bytes=10)
    huge.remember("msg_h", None, {**head(), "messages": [U1]}, None)
    assert "msg_h" not in huge and huge.bytes == 0  # larger than the whole budget by itself: not kept
    for rid in list(store.root_of):
        assert store.root_of[rid] in store.threads  # nothing left pointing at a dropped thread


def test_the_cap_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("PREFIXWISE_THREADS", "3")
    monkeypatch.setenv("PREFIXWISE_THREAD_BYTES", "1000000")
    monkeypatch.setenv("PREFIXWISE_THREAD_SECONDS", "120")
    try:
        importlib.reload(threads_mod)
        assert (threads_mod.THREADS, threads_mod.THREAD_BYTES, threads_mod.THREAD_SECONDS) == (3, 1_000_000, 120)
        store = PrefixwiseProxy(mock=True).threads
        assert (store.limit, store.max_bytes, store.ttl) == (3, 1_000_000, 120)
    finally:
        for name in ("PREFIXWISE_THREADS", "PREFIXWISE_THREAD_BYTES", "PREFIXWISE_THREAD_SECONDS"):
            monkeypatch.delenv(name)
        importlib.reload(threads_mod)
    assert (threads_mod.THREADS, threads_mod.THREAD_BYTES, threads_mod.THREAD_SECONDS) == (256, 256 * 1024 * 1024, 3600)


def test_an_evicted_thread_is_unknown_on_its_next_turn(upstream):
    up = upstream()
    up.script([text(f"msg_e{n}", "ok") for n in range(4)], [claude(write=2400, fresh=10)] * 3 + [claude(fresh=30)])
    proxy = proxy_for(up)
    proxy.threads = ThreadStore(limit=2)
    for n in range(3):  # three threads, three sessions: the first is dropped
        proxy.handle("anthropic", {**head(), "messages": [{"role": "user", "content": f"task {n}"}],
                                   "thread": {"type": "create"}}, {"x-prefixwise-session-id": f"e{n}"})
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "cache_control": TOP, "messages": [U3],
                                          "thread": {"type": "continue", "previous_message_id": "msg_e0"}},
                            {"x-prefixwise-session-id": "e0"})
    assert (entry.cause, entry.evidence) == ("unknown", UNSEEN_THREAD)


# -- server-side fallback ------------------------------------------------------------------------

def test_a_response_from_a_fallback_model_is_that_models_turn(upstream):
    """A continue answered by a fallback model: recorded and priced as that model, a model change the
    provider made (expected), never stored as continuable. The client then sends the full conversation
    in a new create request: answered by the requested model it reads that model's cache; answered
    again by the fallback model (sticky routing), it reads the fallback model's own."""
    up = upstream()
    fb_usage = {**claude(write=2500, fresh=10), "iterations": fallback_iterations()}
    sticky_usage = {**claude(read=2500, write=60, fresh=10), "iterations": fallback_iterations()}
    up.script([REPLIES[0], text("msg_fb", "From the fallback.", model=FALLBACK), text("msg_back", "Back."),
               text("msg_sticky", "Sticky.", model=FALLBACK)],
              [claude(write=2400, fresh=10), fb_usage, claude(read=2400, write=200, fresh=10), sticky_usage])
    proxy = proxy_for(up)
    first = thread_requests(proxy, REPLIES[:1])[0]
    cont = {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
            "thread": {"type": "continue", "previous_message_id": first["id"]}}
    result, entry = proxy.handle("anthropic", cont, S)
    assert (entry.model, entry.cause, entry.legit) == (FALLBACK, "model_switch", True)
    assert f"the provider fell back from {OPUS} to {FALLBACK}" in entry.evidence
    assert entry.cost == PriceTable.load().cost_fields(FALLBACK, "anthropic", fb_usage)["cost"]
    assert entry.cost != PriceTable.load().cost_fields(OPUS, "anthropic", fb_usage)["cost"]
    assert "msg_fb" not in proxy.threads  # the API keeps no turn a fallback model wrote
    conversation = [U1, {"role": "assistant", "content": first["content"]}, TR,
                    {"role": "assistant", "content": result["response"]["content"]}, U3]
    create = {**head(), "messages": conversation, "thread": {"type": "create"}}
    _, back = proxy.handle("anthropic", create, S)
    assert (back.model, back.cause, back.cached_tokens) == (OPUS, "none", 2400)
    _, sticky = proxy.handle("anthropic", {**create, "messages": conversation + [
        {"role": "assistant", "content": [{"type": "text", "text": "Back."}]}, U4]}, S)
    assert (sticky.model, sticky.cause, sticky.cached_tokens) == (FALLBACK, "none", 2500)


def test_a_fallback_without_a_thread_is_named_too(upstream):
    up = upstream()
    up.script([text("msg_1", "ok"), text("msg_2", "ok", model=FALLBACK)],
              [claude(write=2400, fresh=10), {**claude(write=2450, fresh=10), "iterations": fallback_iterations()}])
    proxy = proxy_for(up)
    msgs = [U1]
    proxy.handle("anthropic", {**head(), "messages": msgs}, S)
    _, entry = proxy.handle("anthropic", {**head(), "messages": msgs + [{"role": "assistant", "content": "ok"}, U3]}, S)
    assert (entry.model, entry.cause, entry.legit, entry.avoidable_tokens) == (FALLBACK, "model_switch", True, 0)


def post(base, body, headers=None):
    host, port = base.split("//")[1].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    raw = json.dumps(body).encode()
    conn.request("POST", "/v1/messages", body=raw, headers={"content-type": "application/json", **(headers or S)})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return raw, data


def wait_rows(proxy, n):
    deadline = time.monotonic() + 10
    while len(rows(proxy)) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    return rows(proxy)


def events(data: bytes) -> list[dict]:
    return [json.loads(line[5:]) for line in data.split(b"\n") if line.startswith(b"data:")]


@pytest.fixture
def served(upstream):
    servers = []

    def make(**kw):
        up = upstream()
        proxy = proxy_for(up, **kw)
        srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(proxy))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return up, proxy, f"http://127.0.0.1:{srv.server_address[1]}"
    yield make
    for s in servers:
        s.shutdown()


def test_a_streamed_thread_and_a_streamed_fallback(served):
    """The response id arrives in message_start, the reply in content events, the fallback entry in
    the final message_delta. The streamed create's reply (a tool call, its input in pieces) is part
    of the conversation the next continue is judged as."""
    up, proxy, base = served()
    up.script([REPLIES[0], REPLIES[1], text("msg_fb", "Fallback.", model=FALLBACK)],
              [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10),
               {**claude(write=2550, fresh=10), "iterations": fallback_iterations()}])
    _, data = post(base, {**head(), "messages": [U1], "thread": {"type": "create"}, "stream": True})
    assert events(data)[0]["message"]["id"] == "msg_t1"
    wait_rows(proxy, 1)
    full, _ = proxy.threads.expand("msg_t1", {"messages": [TR]})
    assert full["messages"][1] == {"role": "assistant", "content": REPLIES[0]["content"]}  # rebuilt as sent whole
    post(base, {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR], "stream": True,
                "thread": {"type": "continue", "previous_message_id": "msg_t1"}})
    post(base, {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3], "stream": True,
                "thread": {"type": "continue", "previous_message_id": "msg_t2"}})
    got = wait_rows(proxy, 3)
    assert [(r[0], r[3], r[12]) for r in got] == [("first_write", 0, OPUS), ("none", 2400, OPUS),
                                                  ("model_switch", 0, FALLBACK)]
    assert "fell back" in got[2][-1] and "msg_fb" not in proxy.threads


def test_the_forwarded_body_is_the_clients_unchanged(served):
    """With every fix on, a thread request goes upstream unchanged: no fix (canonical_tools,
    auto_breakpoints), no diagnostics field, never rewritten into a full request. The proxy sends the
    JSON it parsed again, as it does every request: the same content, and here, from a client that
    serializes as Python does, the same bytes. Ordinary requests on the same proxy get the fixes and
    the field, so the comparison would see them."""
    up, _, base = served(fixes="optimize")
    unsorted = [{"name": "write_file", "input_schema": {"type": "object"}, "description": "Write a file"}, *TOOLS]
    up.script([text(f"msg_{c}", "ok") for c in "abcdefg"], [claude(write=2400, fresh=10)] + [claude(read=2400, fresh=10)] * 6)
    plain = {"model": OPUS, "max_tokens": 64, "system": SYS, "tools": TOOLS, "messages": [U1]}
    post(base, plain)  # the same tools and system prompt seen once: auto_breakpoints marks the next one
    sent = [post(base, {**plain, "thread": {"type": "create"}})[0]]
    cont = {"model": OPUS, "max_tokens": 64, "messages": [U3],
            "thread": {"type": "continue", "previous_message_id": "msg_b"}}
    sent.append(post(base, cont)[0])
    sent.append(post(base, {**cont, "stream": True, "thread": {"type": "continue", "previous_message_id": "msg_c"}})[0])
    sent.append(post(base, {**plain, "tools": unsorted, "thread": {"type": "create"}})[0])
    assert up.sent[1:5] == sent and [json.loads(b) for b in up.sent[1:5]] == [json.loads(b) for b in sent]
    post(base, plain)
    marked_again = json.loads(up.sent[-1])
    assert "diagnostics" in marked_again and "cache_control" in json.dumps(marked_again)  # auto_breakpoints
    post(base, {**plain, "tools": unsorted})
    assert json.loads(up.sent[-1])["tools"] != unsorted  # canonical_tools


# -- inline tools ----------------------------------------------------------------------------------

ADDITION = {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
    "name": "run_tests", "description": "Run the test suite", "input_schema": {"type": "object", "properties": {}}}}}]}


def test_a_tool_added_in_a_system_message_is_appended_content():
    """A tool_addition block in a mid-conversation system message adds a tool without editing `tools`:
    it is a message where it was sent, never the tool catalog or the system prompt."""
    body = {**head(), "messages": [U1, {"role": "assistant", "content": "ok"}, U3, ADDITION]}
    roles = [role for role, _ in extract_blocks(body, "anthropic")]
    assert roles == ["tools", "system", "messages", "messages", "messages", "messages"]


@pytest.mark.parametrize("read, cause", [(2400, "none"), (0, "routing_miss")])
def test_an_inline_tool_is_never_a_catalog_change_or_a_system_edit(upstream, read, cause):
    up = upstream()
    up.script([text("msg_1", "ok"), text("msg_2", "ok")], [claude(write=2400, fresh=10), claude(read=read, write=2440 - read, fresh=10)])
    proxy = proxy_for(up)
    msgs = [U1]
    proxy.handle("anthropic", {**head(), "messages": msgs}, S)
    _, entry = proxy.handle("anthropic", {**head(), "messages": msgs + [{"role": "assistant", "content": "ok"},
                                                                       U3, ADDITION]}, S)
    # the first block that differs is the first one appended (the previous turn had tools, system, U1)
    assert (entry.cause, entry.divergence_role, entry.divergence_index) == (cause, "messages", 3)
    assert not set((entry.secondary_causes or "").split(",")) & {"tool_catalog_change", "system_edit"}


def test_an_inline_tool_in_a_thread(upstream):
    up = upstream()
    up.script([text("msg_1", "ok"), text("msg_2", "ok")], [claude(write=2400, fresh=10), claude(read=2400, fresh=40)])
    proxy = proxy_for(up)
    proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, S)
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP,
                                          "messages": [U3, ADDITION],
                                          "thread": {"type": "continue", "previous_message_id": "msg_1"}}, S)
    assert entry.cause == "none"


# -- prefixwise.wrap and the LiteLLM callback ----------------------------------------------------

def test_through_wrap_a_thread_is_judged_as_its_conversation():
    """The real Anthropic SDK, wrapped, against a mock server: create, a continue, a streamed continue,
    and a continue from a response the recorder never saw."""
    anthropic = pytest.importorskip("anthropic")
    import prefixwise
    srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(PrefixwiseProxy(mock=True)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rec = Recorder(":memory:")
        client = prefixwise.wrap(anthropic.Anthropic(base_url=f"http://127.0.0.1:{srv.server_address[1]}",
                                                     api_key="sk-ant-test"), recorder=rec)
        system = [{"type": "text", "text": SYS + "wrap", "cache_control": TOP}]
        betas = ["message-threads-2026-08-12"]
        with prefixwise.session("w1"):
            r1 = client.beta.messages.create(model=OPUS, max_tokens=16, system=system, tools=TOOLS,
                                             messages=[U1], thread={"type": "create"}, betas=betas)
            r2 = client.beta.messages.create(model=OPUS, max_tokens=16, messages=[U3], betas=betas,
                                             thread={"type": "continue", "previous_message_id": r1.id})
            stream = client.beta.messages.create(model=OPUS, max_tokens=16, messages=[U4], betas=betas, stream=True,
                                                 thread={"type": "continue", "previous_message_id": r2.id})
            r3_id = [e for e in stream][0].message.id
            client.beta.messages.create(model=OPUS, max_tokens=16, messages=[U3], betas=betas,
                                        thread={"type": "continue", "previous_message_id": "msg_never_seen"})
        with rec.ledger.reader() as c:
            got = c.execute("SELECT cause, cached_tokens, evidence FROM entries ORDER BY id").fetchall()
        assert [tuple(r[:2]) for r in got] == [("first_write", 0), ("none", 2000), ("none", 2000), ("unknown", 0)]
        assert got[3][2] == UNSEEN_THREAD
        assert rec.proxy.threads.expand(r3_id, {"messages": []})[0]["messages"][-1]["role"] == "assistant"
    finally:
        srv.shutdown()


def test_through_the_litellm_callback_a_thread_and_a_fallback():
    """LiteLLM's Messages API: the body it sent (complete_input_dict) and the response it got."""
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    sent = [{**head(), "messages": [U1], "thread": {"type": "create"}},
            {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
             "thread": {"type": "continue", "previous_message_id": "msg_t1"}},
            {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3],
             "thread": {"type": "continue", "previous_message_id": "msg_t2"}}]
    usages = [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10),
              {**claude(write=2550, fresh=10), "iterations": fallback_iterations()}]
    responses = [REPLIES[0], REPLIES[1], text("msg_fb", "fallback", model=FALLBACK)]
    for i, (body, reply, usage) in enumerate(zip(sent, responses, usages)):
        kw = {"litellm_call_id": f"c{i}", "call_type": "anthropic_messages", "model": OPUS,
              "messages": body["messages"],
              "litellm_params": {"custom_llm_provider": "anthropic", "metadata": {}, "litellm_session_id": "lt"},
              "additional_args": {"complete_input_dict": body}}
        c._record(kw, {**reply, "usage": usage}, None, None)
    with c.recorder.ledger.reader() as conn:
        got = conn.execute("SELECT cause, cached_tokens, model, legit FROM entries ORDER BY id").fetchall()
    assert [tuple(r) for r in got] == [("first_write", 0, OPUS, 1), ("none", 2400, OPUS, None),
                                       ("model_switch", 0, FALLBACK, 1)]
    # the replies LiteLLM handed over are part of the thread's conversation
    full, _ = c.recorder.proxy.threads.expand("msg_t2", {"messages": []})
    assert full["messages"][-1] == {"role": "assistant", "content": REPLIES[1]["content"]}


# -- a replay create: the client's own copy of the replies ---------------------------------------

THINKING = {"id": "msg_t1", "type": "message", "role": "assistant", "model": OPUS, "stop_reason": "tool_use",
            "content": [{"type": "thinking", "thinking": "Read it first.", "signature": "sig-abc"},
                        {"type": "text", "text": "Reading it."},
                        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "setup.py", "mode": "r"}}]}
NOT_FOUND = {"_status": 404, "type": "error", "error": {"type": "not_found_error", "message": "thread not found",
                                                         "details": {"error_code": "thread_not_found"}}}


def reordered(content):
    """A client's own copy of a reply: the same blocks, each with its keys in another order (an SDK
    serializes a block its own way, never as the API's JSON came)."""
    return [dict(reversed(list(b.items()))) if isinstance(b, dict) else b for b in content]


@pytest.mark.parametrize("gap, cause", [(0, "routing_miss"), (400, "ttl_expired")])
def test_a_replay_create_after_a_404_gets_what_the_full_conversation_gets(upstream, gap, cause):
    """After a 404 (thread_not_found: a thread idle past 5 minutes, a fallback), the client sends the
    whole conversation from its own copy in a new create request. The replies in it are the client's
    serialization, in another key order than the API's JSON the edge rebuilt them from: the same
    content, so the same prompt, never an edit of history."""
    replies = [THINKING] + REPLIES[1:]
    usages = MARKED
    up = upstream()
    up.script(replies, usages)
    full_proxy = proxy_for(up)
    msgs = []
    for i, added in enumerate(TURNS):
        if i == 3 and gap:
            idle(full_proxy, gap, session="s")
        msgs = msgs + added
        result, _ = full_proxy.handle("anthropic", {**head(), "messages": msgs}, S)
        msgs = msgs + [{"role": "assistant", "content": reordered(result["response"]["content"])}]
    up = upstream()
    up.script(replies[:3], usages[:3])
    up.answers.append(NOT_FOUND)
    up.script(replies[3:], usages[3:])
    proxy = proxy_for(up)
    history, previous = [], None
    for i, added in enumerate(TURNS):
        if i == 3 and gap:
            idle(proxy, gap, session="s")
        if previous is None:
            body = {**head(), "messages": added, "thread": {"type": "create"}}
        else:
            body = {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": added,
                    "thread": {"type": "continue", "previous_message_id": previous}}
        result, _ = proxy.handle("anthropic", body, S)
        if result["status"] == 404:  # replay: the whole conversation, from the client's own copy
            result, _ = proxy.handle("anthropic", {**head(), "messages": history + added,
                                                   "thread": {"type": "create"}}, S)
        history = history + added + [{"role": "assistant", "content": reordered(result["response"]["content"])}]
        previous = result["response"]["id"]
    got = [r for r in figures(proxy) if r[0] is not None]  # (the 404 is a failure row)
    assert got == figures(full_proxy)
    assert (got[3][0], got[3][4], got[3][9]) == (cause, 0, None)  # no waste, no history_edit beside it
    if cause == "ttl_expired":
        assert got[3][6] == 2550


@pytest.mark.parametrize("mode", ["404", "fallback"])
def test_the_sdk_thread_helpers_replay_is_judged_as_the_same_conversation_sent_in_full(served, mode):
    """The real Anthropic SDK's thread helper (client.beta.messages.thread): after a 404 it replays the
    conversation once in a new create request; after a fallback model's answer it sends the next turn
    as a create request. Against the SDK sending the whole conversation every turn: the same rows."""
    anthropic = pytest.importorskip("anthropic")
    if not hasattr(anthropic.Anthropic(api_key="x").beta.messages, "thread"):
        pytest.skip("this anthropic SDK has no thread helper")
    replies = [THINKING] + REPLIES[1:]
    usages = list(MARKED)
    if mode == "fallback":
        replies[2] = text("msg_t3", "From the fallback.", model=FALLBACK)
        usages[2] = {**claude(write=2550, fresh=10), "iterations": [
            {"type": "message", "model": OPUS, "input_tokens": 2500, "output_tokens": 0},
            {"type": "fallback_message", "model": FALLBACK, "input_tokens": 10, "output_tokens": 5,
             "cache_creation_input_tokens": 2550}]}
    params = dict(model=OPUS, max_tokens=1024, system=[{"type": "text", "text": SYS, "cache_control": TOP}],
                  tools=TOOLS, cache_control=TOP, thinking={"type": "adaptive"})
    hdrs = {"x-prefixwise-session-id": "s"}
    adds = [U1, TR, U3, U4]

    up, thread_proxy, base = served()
    client = anthropic.Anthropic(base_url=base, api_key="sk-ant-test", max_retries=0)
    helper = client.beta.messages.thread(**params, extra_headers=hdrs)
    for i, m in enumerate(adds):
        if i == 3 and mode == "404":
            up.answers.append(NOT_FOUND)
        up.script([replies[i]], [usages[i]])
        helper.send(m)
    kinds = [json.loads(d).get("thread", {}).get("type") for d in up.sent]
    assert kinds == ["create", "continue", "continue", "continue", "create"] if mode == "404" else \
        kinds == ["create", "continue", "continue", "create"]
    up, full_proxy, base = served()
    client = anthropic.Anthropic(base_url=base, api_key="sk-ant-test", max_retries=0)
    msgs = []
    for i, m in enumerate(adds):
        up.script([replies[i]], [usages[i]])
        msgs = msgs + [m]
        r = client.beta.messages.create(**params, messages=msgs, extra_headers=hdrs)
        msgs = msgs + [{"role": "assistant", "content": r.content}]
    thread_rows = [r for r in figures(thread_proxy) if r[0] is not None]
    assert thread_rows == figures(full_proxy)
    assert thread_rows[3][0] == "routing_miss" and thread_rows[3][4] == 0


def test_a_rebuilt_block_is_compared_by_content_and_carried_by_the_record():
    from prefixwise.classifier import first_divergence, same_block
    from prefixwise.fingerprint import Fingerprinter
    from prefixwise.records import TurnRecord
    fp = Fingerprinter()
    api = fp.fingerprint_block("messages", 0, {"role": "assistant", "content": THINKING["content"]})
    client = fp.fingerprint_block("messages", 0, {"role": "assistant", "content": reordered(THINKING["content"])})
    edited = fp.fingerprint_block("messages", 0, {"role": "assistant", "content": [{"type": "text", "text": "No."}]})
    assert api.raw != client.raw and api.canonical == client.canonical and not same_block(api, client)
    api.rebuilt = True
    assert same_block(api, client) and same_block(client, api) and not same_block(api, edited)
    assert first_divergence([api], [client, edited])["kind"].startswith("appended")
    rec = TurnRecord(provider="anthropic", api="chat", model=OPUS, session_id="s", agent_id="a", request_id="r",
                     blocks=[api, client])
    d = rec.to_dict()
    assert d["blocks"][0]["rebuilt"] is True and "rebuilt" not in d["blocks"][1]
    assert "thread_start_unseen" not in d and "fallback_from" not in d  # what an older collector reads
    back = TurnRecord.from_dict(d)
    assert [b.rebuilt for b in back.blocks] == [True, False]
    unseen = TurnRecord(provider="anthropic", api="chat", model=OPUS, session_id="s", agent_id="a", request_id="r",
                        thread_start_unseen=True, fallback_from=OPUS)
    assert TurnRecord.from_dict(unseen.to_dict()).thread_start_unseen is True


# -- what is kept, and for how long ----------------------------------------------------------------

def held(store) -> str:
    """Everything a store holds, as text."""
    return json.dumps([[t.fixed, list(t.turns.values())] for t in store.threads.values()]
                      + [list(store.orphans.values())])


def test_mcp_tokens_and_the_container_are_not_kept(upstream):
    up = upstream()
    up.script([text("msg_m", "ok")], [claude(write=2400, fresh=10)])
    proxy = proxy_for(up)
    mcp = [{"type": "url", "url": "https://mcp.example.invalid/sse", "name": "docs",
            "authorization_token": "token-that-must-not-stay"}]
    proxy.handle("anthropic", {**head(), "mcp_servers": mcp, "container": {"id": "container-xyz"},
                               "messages": [U1], "thread": {"type": "create"}}, S)
    assert "msg_m" in proxy.threads
    text_held = held(proxy.threads)
    assert "token-that-must-not-stay" not in text_held and "container-xyz" not in text_held
    assert SYS[:40] in text_held  # (what is kept is the conversation itself)


def test_a_thread_is_dropped_an_hour_after_its_last_use():
    now = [1000.0]
    store = ThreadStore(ttl=3600, clock=lambda: now[0])
    store.remember("msg_1", None, {**head(), "messages": [U1]}, {"role": "assistant", "content": "ok"})
    now[0] += 3500
    assert store.expand("msg_1", {"messages": [U3]}) is not None  # used: its hour starts again
    store.remember("msg_2", "msg_1", {"messages": [U3]}, None)
    now[0] += 3599
    assert "msg_2" in store
    now[0] += 2
    store.prune()
    assert "msg_2" not in store and len(store) == 0 and store.bytes == 0
    store.close()


def test_a_quiet_edge_drops_its_threads_on_time():
    """No request needs to come: a background sweep drops what is past its time."""
    store = ThreadStore(ttl=0.2)
    store.remember("msg_q", None, {**head(), "messages": [U1]}, None)
    store.remember("msg_o", "msg_unknown", {"messages": [U3]}, None)  # an orphan, too
    deadline = time.monotonic() + 5
    while (len(store) or store.orphans) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(store) == 0 and not store.orphans and store.bytes == 0
    store.close()


def test_the_budget_counts_what_is_held():
    """Held as compact JSON: the bytes counted are the text kept (plus a few objects per turn), and a
    thread is never allowed past the budget by being the one just used."""
    store = ThreadStore(limit=100, max_bytes=1_000_000)
    store.remember("msg_1", None, {**head(), "messages": [U1]}, None)
    store.remember("msg_2", "msg_1", {"messages": [U3]}, {"role": "assistant", "content": "ok"})
    thread = store.threads["msg_1"]
    assert isinstance(thread.fixed, str) and all(isinstance(t[1], str) for t in thread.turns.values())
    assert store.bytes == len(thread.fixed) + sum(len(t[1]) + len(t[2] or "") for t in thread.turns.values())
    big = ThreadStore(limit=100, max_bytes=len(SYS) * 3)
    big.remember("msg_a", None, {**head(), "messages": [U1]}, None)
    previous = "msg_a"
    for n in range(10):  # one thread grows past the budget: it is dropped, not kept past it
        big.remember(f"msg_a{n}", previous, {"messages": [{"role": "user", "content": SYS}]}, None)
        previous = f"msg_a{n}"
        assert big.bytes <= big.max_bytes
    assert len(big) == 0


def test_expanding_a_thread_makes_it_the_most_recent():
    store = ThreadStore(limit=2)
    store.remember("msg_a", None, {**head(), "messages": [U1]}, None)
    store.remember("msg_b", None, {**head(), "messages": [U1]}, None)
    assert store.expand("msg_a", {"messages": [U3]}) is not None  # A's continue is in flight
    store.remember("msg_c", None, {**head(), "messages": [U1]}, None)
    assert "msg_a" in store and "msg_b" not in store


def test_a_thread_dropped_while_its_continue_was_in_flight_starts_again_from_it(upstream):
    """More threads at once than the store keeps: A's continue was judged, then B's create dropped A
    before A's answer came. The conversation A's continue was judged as is in hand: A starts again
    from it, and its next turn is judged."""
    up = upstream()
    up.script([text("msg_a1", "ok"), text("msg_b1", "ok"), text("msg_a3", "ok")],
              [claude(write=2400, fresh=10), claude(write=2400, fresh=10), claude(read=2490, write=40, fresh=10)])
    proxy = proxy_for(up)
    proxy.threads = ThreadStore(limit=1)
    proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, S)
    ctx = proxy.prepare("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3],
                                      "thread": {"type": "continue", "previous_message_id": "msg_a1"}}, S)
    proxy.handle("anthropic", {**head(), "messages": [U4], "thread": {"type": "create"}}, {"x-prefixwise-session-id": "b"})
    assert "msg_a1" not in proxy.threads
    proxy.finalize(ctx, 200, {**text("msg_a2", "ok"), "usage": claude(read=2400, write=90, fresh=10)})
    assert "msg_a2" in proxy.threads
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U4],
                                          "thread": {"type": "continue", "previous_message_id": "msg_a2"}}, S)
    assert entry.cause == "none" and entry.cached_tokens == 2490
    full, rebuilt = proxy.threads.expand("msg_a3", {"messages": []})
    assert rebuilt == {1, 3, 5} and [m["role"] for m in full["messages"]] == ["user", "assistant"] * 3


# -- waiting for the previous response, and only for it ------------------------------------------

def test_a_continue_waits_for_its_previous_streamed_response_to_be_recorded(served):
    """The client has the whole stream (message_stop) and sends the continue at once, while the
    streamed turn is still being recorded: the continue waits for that record, so it is judged."""
    up, proxy, base = served()
    up.script(REPLIES[:2], MARKED[:2])
    slow = proxy.collector.ingest

    def ingest(rec):
        if rec.response_id == "msg_t1":
            time.sleep(0.6)
        return slow(rec)
    proxy.collector.ingest = ingest
    post(base, {**head(), "messages": [U1], "thread": {"type": "create"}, "stream": True})
    post(base, {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
                "thread": {"type": "continue", "previous_message_id": "msg_t1"}})
    assert [r[0] for r in wait_rows(proxy, 2)] == ["first_write", "none"]


def test_an_unseen_continue_does_not_wait_for_other_conversations(upstream):
    up = upstream()
    up.script([text("msg_x", "x")], [claude(fresh=30)])
    proxy = proxy_for(up)
    lane = ("s", OPUS)
    proxy._recording[(lane, "another conversation")] = threading.Event()  # never set
    proxy._announced["msg_another_thread"] = threading.Event()  # never set
    t0 = time.perf_counter()
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "messages": [U4],
                                          "thread": {"type": "continue", "previous_message_id": "msg_unknown"}}, S)
    assert time.perf_counter() - t0 < 2 and entry.cause == "unknown"


def test_an_unseen_continue_gets_no_detail(upstream):
    """A detail (here `markers_ignored`: a long prompt, its last block marked, nothing read or written)
    would explain a cause; an unjudged turn has none to explain."""
    up = upstream()
    up.script([text("msg_x", "x")], [claude(fresh=9000)])
    proxy = proxy_for(up)
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "cache_control": TOP, "messages": [U4],
                                          "thread": {"type": "continue", "previous_message_id": "msg_unknown"}}, S)
    assert (entry.cause, entry.detail, entry.evidence) == ("unknown", None, UNSEEN_THREAD)


def test_the_cache_lifetime_is_the_threads(upstream):
    """A 1-hour marker on the create request's system prompt applies to every continue request, which
    carries no marker of its own: a miss 10 minutes later is not an expiry."""
    write_1h = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 2400,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2400}}
    up = upstream()
    up.script(REPLIES[:2], [write_1h, {**write_1h, "cache_creation_input_tokens": 2490,
                                       "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2490}}])
    proxy = proxy_for(up)
    create = {"model": OPUS, "max_tokens": 1024, "tools": TOOLS, "messages": [U1], "thread": {"type": "create"},
              "system": [{"type": "text", "text": SYS, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}
    proxy.handle("anthropic", create, S)
    idle(proxy, 600, session="s")
    _, entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "messages": [TR],
                                          "thread": {"type": "continue", "previous_message_id": "msg_t1"}}, S)
    assert entry.cache_ttl_seconds == 3600 and entry.cause != "ttl_expired", entry.evidence


# -- the fallback attempt that declined, and the one that answered -------------------------------

def test_a_declined_attempt_that_produced_output_is_priced_too(upstream):
    """refusals-and-fallback: every attempt that produced output is billed, each at its model's rates;
    usage.iterations is the record of them. One that declined before any output adds nothing here."""
    prices = PriceTable.load()
    declined = {"type": "message", "model": OPUS, "input_tokens": 2450, "output_tokens": 300}
    answered = {"type": "fallback_message", "model": FALLBACK, "input_tokens": 10, "output_tokens": 5,
                "cache_creation_input_tokens": 2440}
    costs = []
    for first in (declined, {**declined, "output_tokens": 0}):
        up = upstream()
        usage = {**claude(write=2440, fresh=10), "iterations": [first, answered]}
        up.script([text("msg_1", "ok"), text("msg_2", "fb", model=FALLBACK)], [claude(write=2400, fresh=10), usage])
        proxy = proxy_for(up)
        proxy.handle("anthropic", {**head(), "messages": [U1]}, S)
        _, entry = proxy.handle("anthropic", {**head(), "messages": [U1, {"role": "assistant", "content": "ok"}, U3]}, S)
        costs.append((entry.cost, prices.cost_fields(FALLBACK, "anthropic", {**usage, **answered})["cost"],
                      prices.cost_fields(OPUS, "anthropic", first)["cost"]))
    (billed, fb, attempt), (unbilled, fb2, _) = costs
    assert billed == pytest.approx(fb + attempt) and attempt > 0
    assert unbilled == pytest.approx(fb2)


def test_a_streamed_fallback_is_counted_from_the_answering_attempt(served):
    """After a decline mid-output, message_start carries the declined attempt's counts; the answering
    attempt's are in its fallback_message entry, in the final message_delta."""
    up, proxy, base = served()
    entry = {"type": "fallback_message", "model": FALLBACK, "input_tokens": 10, "output_tokens": 5,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 2550}
    fb = {**text("msg_fb", "Fallback.", model=FALLBACK),
          "_start_usage": claude(read=2400, write=90, fresh=10)}  # what the declined attempt had read
    up.script([REPLIES[0], fb], [claude(write=2400, fresh=10),
                                 {"output_tokens": 5, "iterations": [
                                     {"type": "message", "model": OPUS, "input_tokens": 10, "output_tokens": 0,
                                      "cache_read_input_tokens": 2400}, entry]}])
    post(base, {**head(), "messages": [U1], "thread": {"type": "create"}, "stream": True})
    wait_rows(proxy, 1)
    post(base, {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR], "stream": True,
                "thread": {"type": "continue", "previous_message_id": "msg_t1"}})
    got = wait_rows(proxy, 2)
    assert (got[1][0], got[1][2], got[1][3], got[1][12]) == ("model_switch", 2560, 0, FALLBACK)


def test_the_answering_model_is_the_one_its_entry_names(upstream):
    """A gateway may echo the requested model at the top level: the fallback_message entry names the
    model that answered."""
    up = upstream()
    up.script([text("msg_1", "ok"), text("msg_2", "fb", model=OPUS)],
              [claude(write=2400, fresh=10), {**claude(write=2450, fresh=10), "iterations": fallback_iterations()}])
    proxy = proxy_for(up)
    proxy.handle("anthropic", {**head(), "messages": [U1]}, S)
    _, entry = proxy.handle("anthropic", {**head(), "messages": [U1, {"role": "assistant", "content": "ok"}, U3]}, S)
    assert (entry.model, entry.cause) == (FALLBACK, "model_switch")


def test_a_fallback_billed_as_cache_reads_says_so(upstream):
    up = upstream()
    up.script([text("msg_1", "ok"), text("msg_2", "fb", model=FALLBACK)],
              [claude(write=2400, fresh=10), {**claude(read=2400, write=40, fresh=10), "iterations": fallback_iterations()}])
    proxy = proxy_for(up)
    proxy.handle("anthropic", {**head(), "messages": [U1]}, S)
    _, entry = proxy.handle("anthropic", {**head(), "messages": [U1, {"role": "assistant", "content": "ok"}, U3]}, S)
    assert entry.cause == "model_switch" and "billed as cache reads" in entry.evidence
    assert "its own cache" not in entry.evidence


# -- the LiteLLM callback, out of order; the vLLM middleware ---------------------------------------

LITELLM_SENT = [{**head(), "messages": [U1], "thread": {"type": "create"}}] + [
    {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": added,
     "thread": {"type": "continue", "previous_message_id": f"msg_t{n}"}} for n, added in ((1, [TR]), (2, [U3]), (3, [U4]))]
LITELLM_USAGES = [claude(write=2400, fresh=10), claude(read=2400, write=90, fresh=10),
                  claude(read=2490, write=60, fresh=10), claude(read=2550, write=40, fresh=10)]


def litellm_kw(i):
    return {"litellm_call_id": f"c{i}", "call_type": "anthropic_messages", "model": OPUS,
            "messages": LITELLM_SENT[i]["messages"],
            "litellm_params": {"custom_llm_provider": "anthropic", "metadata": {}, "litellm_session_id": "lt"},
            "additional_args": {"complete_input_dict": LITELLM_SENT[i]}}


def litellm_rows(c):
    with c.recorder.ledger.reader() as conn:
        return [r[0] for r in conn.execute("SELECT cause FROM entries ORDER BY id").fetchall()]


def test_litellm_recording_a_thread_out_of_order_loses_one_turn_at_most():
    """A turn recorded before the one it continues is unjudged, but the thread goes on: it is joined
    to its thread when that turn is recorded, and the next turn is judged."""
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    for i in (0, 2, 1, 3):
        c._record(litellm_kw(i), {**REPLIES[i], "usage": LITELLM_USAGES[i]}, None, None)
    assert litellm_rows(c) == ["first_write", "unknown", "none", "none"]


def test_litellm_never_holds_a_threads_callback_for_another_call():
    """LiteLLM runs success callbacks on a pool. A thread's continue waits for no other call: which call
    wrote the response it continues is not known until that call is recorded. Delivered before the turn
    it continues, it is unjudged, and its thread goes on from it; a parallel thread's create, in the same
    session, waits for nothing either (a long call of another thread is still in flight)."""
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    other = {**head(), "messages": [{"role": "user", "content": "a long subagent task"}], "thread": {"type": "create"}}
    other_kw = {**litellm_kw(0), "litellm_call_id": "other", "messages": other["messages"],
                "additional_args": {"complete_input_dict": other}}
    c.log_pre_api_call(OPUS, other["messages"], other_kw)  # in flight the whole time
    c.log_pre_api_call(OPUS, LITELLM_SENT[0]["messages"], litellm_kw(0))
    started = time.perf_counter()
    c.log_success_event(litellm_kw(0), {**REPLIES[0], "usage": LITELLM_USAGES[0]}, None, None)
    c.log_pre_api_call(OPUS, LITELLM_SENT[1]["messages"], litellm_kw(1))
    c.log_pre_api_call(OPUS, LITELLM_SENT[2]["messages"], litellm_kw(2))
    c.log_success_event(litellm_kw(2), {**REPLIES[2], "usage": LITELLM_USAGES[2]}, None, None)  # before turn 2
    c.log_success_event(litellm_kw(1), {**REPLIES[1], "usage": LITELLM_USAGES[1]}, None, None)
    c.log_pre_api_call(OPUS, LITELLM_SENT[3]["messages"], litellm_kw(3))
    c.log_success_event(litellm_kw(3), {**REPLIES[3], "usage": LITELLM_USAGES[3]}, None, None)
    assert time.perf_counter() - started < 1.0
    assert litellm_rows(c) == ["first_write", "unknown", "none", "none"]


def test_the_vllm_middleware_keeps_a_streamed_threads_reply():
    from test_asgi import FakeEngine, call, middleware

    def ev(obj):
        return f"event: {obj['type']}\ndata: {json.dumps(obj)}\n\n".encode()
    stream = b"".join(ev(e) for e in sse({**REPLIES[0], "usage": claude(write=2400, fresh=10)}))
    eng = FakeEngine([("sse", [stream[:50], stream[50:]])])
    mw = middleware(eng)
    call(mw, "POST", "/v1/messages", {**head(), "messages": [U1], "thread": {"type": "create"}, "stream": True},
         {"x-prefixwise-session-id": "m"})
    full, _ = mw.proxy.threads.expand("msg_t1", {"messages": [TR]})
    assert full["messages"][1] == {"role": "assistant", "content": REPLIES[0]["content"]}


def stripped(content):
    """The client's copy with its thinking blocks left out (and in its own key order)."""
    return reordered([b for b in content if b.get("type") not in ("thinking", "redacted_thinking")])


def test_a_replay_create_that_drops_thinking_is_named_as_in_full(upstream):
    """A replay create whose copy of a reply leaves its thinking out: on a model that keeps thinking in
    context that is an edit, and its detail is `thinking_stripped`, as for the conversation sent in full.
    The details compare message digests made by content, whatever the key order."""
    replies = [THINKING, REPLIES[1], text("msg_t3", "ok")]
    usages = [MARKED[0], MARKED[1], claude(read=0, write=2600, fresh=10)]
    up = upstream()
    up.script(replies, usages)
    full_proxy = proxy_for(up)
    turn1 = full_proxy.handle("anthropic", {**head(), "messages": [U1]}, S)[0]["response"]
    msgs = [U1, {"role": "assistant", "content": reordered(turn1["content"])}, TR]
    turn2 = full_proxy.handle("anthropic", {**head(), "messages": msgs}, S)[0]["response"]
    full_proxy.handle("anthropic", {**head(), "messages": [
        U1, {"role": "assistant", "content": stripped(turn1["content"])}, TR,
        {"role": "assistant", "content": reordered(turn2["content"])}, U3]}, S)
    up = upstream()
    up.script(replies, usages)
    proxy = proxy_for(up)
    first = proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, S)[0]["response"]
    second = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
                                        "thread": {"type": "continue", "previous_message_id": first["id"]}},
                          S)[0]["response"]
    proxy.handle("anthropic", {**head(), "thread": {"type": "create"}, "messages": [
        U1, {"role": "assistant", "content": stripped(first["content"])}, TR,
        {"role": "assistant", "content": reordered(second["content"])}, U3]}, S)
    assert figures(proxy) == figures(full_proxy)
    assert (rows(proxy)[2][0], rows(proxy)[2][8]) == ("history_edit", "thinking_stripped")


def test_a_replay_of_an_earlier_point_is_judged_by_its_own_read(upstream):
    """A create request with the conversation up to an earlier turn (a client that rewinds), its reply in
    the client's own key order: an earlier point of the thread, not a rewritten history."""
    up = upstream()
    up.script(REPLIES[:3] + [text("msg_r", "again")], MARKED[:3] + [claude(read=2400, write=0, fresh=10)])
    proxy = proxy_for(up)
    replies = thread_requests(proxy, REPLIES[:3])
    _, entry = proxy.handle("anthropic", {**head(), "thread": {"type": "create"}, "messages": [
        U1, {"role": "assistant", "content": reordered(replies[0]["content"])}, TR]}, S)
    assert entry.cause == "none" and "an earlier point of this conversation" in entry.evidence


def test_a_replay_create_past_the_lookback_is_named_as_in_full(upstream):
    """`lookback_exceeded` asks whether the conversation was only appended to, by the message digests
    the facts carry: made by content, they see the client's copy of a rebuilt reply as the same."""
    many = {"role": "user", "content": [{"type": "text", "text": f"note {n}"} for n in range(30)]}
    replies = [REPLIES[0], REPLIES[1], text("msg_t3", "ok")]
    usages = [MARKED[0], MARKED[1], claude(read=0, write=2700, fresh=10)]
    up = upstream()
    up.script(replies, usages)
    full_proxy = proxy_for(up)
    turn1 = full_proxy.handle("anthropic", {**head(), "messages": [U1]}, S)[0]["response"]
    msgs = [U1, {"role": "assistant", "content": reordered(turn1["content"])}, TR]
    turn2 = full_proxy.handle("anthropic", {**head(), "messages": msgs}, S)[0]["response"]
    full_proxy.handle("anthropic", {**head(), "messages": msgs + [
        {"role": "assistant", "content": reordered(turn2["content"])}, many]}, S)
    up = upstream()
    up.script(replies, usages)
    proxy = proxy_for(up)
    first = proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, S)[0]["response"]
    second = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
                                        "thread": {"type": "continue", "previous_message_id": first["id"]}},
                          S)[0]["response"]
    proxy.handle("anthropic", {**head(), "thread": {"type": "create"}, "messages": [
        U1, {"role": "assistant", "content": reordered(first["content"])}, TR,
        {"role": "assistant", "content": reordered(second["content"])}, many]}, S)
    assert figures(proxy) == figures(full_proxy)
    assert (rows(proxy)[2][0], rows(proxy)[2][8]) == ("breakpoint_misplaced", "lookback_exceeded")


# -- a rebuilt reply hides no real change: a tool call's input as written ---------------------------

def input_reordered(content):
    """A client that keeps a tool call's input as a map and sends it back with its keys in another
    order (Go, Swift): Anthropic's caching page says this breaks the cache."""
    return [{**b, "input": dict(reversed(list(b["input"].items())))} if b.get("type") == "tool_use" else b
            for b in content]


def input_edited(content):
    return [{**b, "input": {**b["input"], "path": "setup.cfg"}} if b.get("type") == "tool_use" else b
            for b in content]


@pytest.mark.parametrize("change", [input_reordered, input_edited])
@pytest.mark.parametrize("replay", [{"thread": {"type": "create"}}, {}], ids=["create", "unthreaded"])
def test_a_replay_create_is_judged_as_the_same_change_in_full_requests(upstream, change, replay):
    """The client's copy of a rebuilt reply with its block fields in its own order is the same reply
    (the replay tests above). A tool call's input sent back with its keys reordered, or a value edited,
    is a change, named as it is when the conversation is sent in full: the input is compared as
    written. Also when the replay is sent without a thread (the SDK helper's continue_unthreaded): the
    conversation uses a thread, so its replies are hashed as rendered too."""
    cause = "history_edit"
    replies = [THINKING, REPLIES[1], text("msg_t3", "c")]
    usages = [MARKED[0], MARKED[1], claude(read=0, write=2600, fresh=10)]
    up = upstream()
    up.script(replies, usages)
    full_proxy = proxy_for(up)
    turn1 = full_proxy.handle("anthropic", {**head(), "messages": [U1]}, S)[0]["response"]
    msgs = [U1, {"role": "assistant", "content": turn1["content"]}, TR]  # first sent back as the API wrote it
    turn2 = full_proxy.handle("anthropic", {**head(), "messages": msgs}, S)[0]["response"]
    full_proxy.handle("anthropic", {**head(), "messages": [
        U1, {"role": "assistant", "content": change(turn1["content"])}, TR,
        {"role": "assistant", "content": turn2["content"]}, U3]}, S)
    up = upstream()
    up.script(replies, usages)
    proxy = proxy_for(up)
    first = proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, S)[0]["response"]
    second = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR],
                                        "thread": {"type": "continue", "previous_message_id": first["id"]}},
                          S)[0]["response"]
    proxy.handle("anthropic", {**head(), **replay, "messages": [
        U1, {"role": "assistant", "content": change(first["content"])}, TR,
        {"role": "assistant", "content": second["content"]}, U3]}, S)
    thread_row, full_row = rows(proxy)[2], rows(full_proxy)[2]
    assert thread_row[0] == full_row[0] == cause
    assert thread_row[4] == full_row[4] and thread_row[10:12] == full_row[10:12]  # avoidable, first change
    assert thread_row[4] > 0 and thread_row[11] == 3  # waste, at the reply with the changed input


def test_a_rendered_hash_keeps_a_tool_inputs_order_and_every_value():
    from prefixwise.fingerprint import rendered_bytes
    reply = {"role": "assistant", "content": THINKING["content"]}
    sdk = {"content": reordered(THINKING["content"]), "role": "assistant"}
    assert rendered_bytes(reply) == rendered_bytes(sdk)
    assert rendered_bytes(reply) != rendered_bytes({**reply, "content": input_reordered(reply["content"])})
    nfd = {"role": "assistant", "content": [{"type": "text", "text": "café"}]}
    assert rendered_bytes(nfd) != rendered_bytes({**nfd, "content": [{"type": "text", "text": "café"}]})


def test_requests_outside_a_threads_session_carry_what_they_did_before():
    """No rendered hash on a request of a session and model that use no thread: its record, and the
    message digests its facts carry, are what an edge before message threads sent."""
    up_proxy = PrefixwiseProxy(mock=True)
    ctx = up_proxy.prepare("anthropic", {**head(), "messages": [U1, {"role": "assistant", "content": REPLIES[0]["content"]},
                                                                 TR]}, {"x-prefixwise-session-id": "plain"})
    rec = up_proxy._record(ctx, 200, up_proxy.fingerprinter.fingerprint_blocks(extract_blocks(ctx["forward_body"], "anthropic")))
    assert all("rendered" not in b and "rebuilt" not in b for b in rec.to_dict()["blocks"])
    import hashlib
    assistant = {"role": "assistant", "content": REPLIES[0]["content"]}
    assert ctx["facts"].msgs[1] == hashlib.sha256(json.dumps(assistant).encode()).hexdigest()[:16]
    threaded = up_proxy.prepare("anthropic", {**head(), "messages": [U1, assistant, TR], "thread": {"type": "create"}},
                                {"x-prefixwise-session-id": "plain"})
    assert threaded["thread_lane"] and threaded["facts"].msgs[1] != ctx["facts"].msgs[1]


# -- orphans: short-lived, a small share, never at a live thread's expense -------------------------

def test_orphans_go_before_a_live_thread():
    big = lambda n: {"messages": [{"role": "user", "content": "x" * n}]}  # noqa: E731
    store = ThreadStore(limit=100, max_bytes=160_000)
    store.remember("msg_a", None, big(10_000), None)  # a live thread
    for i in range(3):  # continues of threads this edge never saw (after a restart)
        store.remember(f"msg_o{i}", f"msg_unknown{i}", big(3_000), None)
    assert len(store.orphans) == 3
    store.remember("msg_b", None, big(145_000), None)  # a new thread: orphans go as needed, thread A stays
    assert "msg_a" in store and "msg_b" in store and len(store.orphans) < 3
    assert store.bytes <= store.max_bytes


def test_orphans_take_a_small_share_for_a_short_time():
    now = [0.0]
    store = ThreadStore(limit=100, max_bytes=16_000, clock=lambda: now[0])
    store.remember("msg_o", "msg_unknown", {"messages": [U3]}, None)
    store.remember("msg_big", "msg_unknown2", {"messages": [{"role": "user", "content": "x" * 2_000}]}, None)
    assert list(store.orphans) == ["msg_unknown"]  # larger than a sixteenth of the budget: not kept, and
    # it pushed no other orphan out
    store.remember("msg_a", None, {"model": OPUS, "messages": [U1]}, None)
    assert store.orphans and store.orphan_ttl == 120.0
    now[0] += 121
    assert store.prune() is False and not store.orphans and "msg_a" in store  # the thread keeps its hour
    store.close()


def test_one_sweep_for_every_store_and_a_store_no_one_holds_is_let_go():
    import gc
    import weakref
    stores = [ThreadStore(ttl=600) for _ in range(5)]
    for n, store in enumerate(stores):
        store.remember(f"msg_{n}", None, {**head(), "messages": [U1]}, None)
    assert sum(t.name == "prefixwise-threads" for t in threading.enumerate()) == 1
    gone = weakref.ref(stores[0])
    del stores, store
    gc.collect()
    assert gone() is None  # what it held went with it, though its hour is not over


# -- review round 3 -------------------------------------------------------------------------------

def test_at_the_thread_count_limit_orphans_stay():
    """Orphans do not count among the threads: at the count limit a thread goes, the orphans stay, and a
    parent recorded late is still joined."""
    m = lambda t: {"messages": [{"role": "user", "content": t}]}  # noqa: E731
    store = ThreadStore(limit=3)
    for i in range(3):
        store.remember(f"msg_c{i}", None, m(f"task {i}"), None)
    store.remember("msg_x2", "msg_x1", m("continue of x1, recorded before x1"), None)
    store.remember("msg_c9", None, m("another thread starts"), None)  # at the limit: one thread goes
    assert len(store.orphans) == 1 and "msg_c0" not in store and len(store) == 3
    store.remember("msg_x1", None, m("x1's create, recorded late"), None)
    assert "msg_x2" in store and store.expand("msg_x2", {"messages": []}) is not None


def test_another_conversation_of_the_session_is_hashed_as_before_when_a_thread_starts():
    """The rendered hashes are per conversation: a thread started by another conversation of the session
    and model changes nothing for this one (here `lookback_exceeded`, which compares message digests)."""
    from test_classifier_verdicts import scripted, shift
    hour = lambda write: {**claude(write=write), "cache_creation": {"ephemeral_1h_input_tokens": write}}  # noqa: E731
    cc = {"type": "ephemeral", "ttl": "1h"}

    def run(between):
        proxy = scripted([hour(3000)] + ([hour(1000)] if between else []) + [hour(3600)])
        opening = {"role": "user", "content": [{"type": "text", "text": "start", "cache_control": cc}]}
        first = [opening, {"role": "assistant", "content": "step 0"}, {"role": "user", "content": "go 0"},
                 {"role": "assistant", "content": "step 1"}, {"role": "user", "content": "go 1"}]
        proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "system": SYS, "messages": first}, S)
        if between:
            side = {"model": OPUS, "max_tokens": 9, "system": SYS, "messages": [{"role": "user", "content": "side task"}]}
            if between == "thread":
                side["thread"] = {"type": "create"}
            proxy.handle("anthropic", side, S)
        shift(proxy, sent=60, done=55)
        later = [{"role": "user", "content": [{"type": "text", "text": "start"}]}]
        for i in range(17):
            later += [{"role": "assistant", "content": f"step {i}"}, {"role": "user", "content": f"go {i}"}]
        later[-1] = {"role": "user", "content": [{"type": "text", "text": "go 16", "cache_control": cc}]}
        entry = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 9, "system": SYS, "messages": later}, S)[1]
        return entry.cause, entry.detail
    alone = run(None)
    assert alone == ("breakpoint_misplaced", "lookback_exceeded")
    assert run("full") == alone and run("thread") == alone


def test_a_conversation_is_hashed_as_rendered_only_while_its_thread_is_kept():
    proxy = PrefixwiseProxy(mock=True)
    headers = {"x-prefixwise-session-id": "c"}
    proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, headers)
    plain = {**head(), "messages": [U1, {"role": "assistant", "content": REPLIES[0]["content"]}, TR]}
    assert proxy.prepare("anthropic", plain, headers)["thread_lane"]
    other = {**head(), "messages": [{"role": "user", "content": "another conversation"}]}
    assert not proxy.prepare("anthropic", other, headers)["thread_lane"]
    for key in list(proxy._thread_conversations):  # an hour and a second later
        proxy._thread_conversations[key] -= proxy.threads.ttl + 1
    assert not proxy.prepare("anthropic", plain, headers)["thread_lane"]


def test_a_reply_sent_back_in_another_unicode_normalization_is_a_change(upstream):
    """The cache needs identical text: a reply whose text comes back NFD where the API wrote NFC is not
    the same reply, though canonical hashes (NFC) would call it so."""
    nfc = text("msg_t1", "Café is open.")
    up = upstream()
    up.script([nfc, REPLIES[1], text("msg_t3", "c")], [MARKED[0], MARKED[1], claude(read=0, write=2600, fresh=10)])
    proxy = proxy_for(up)
    first = proxy.handle("anthropic", {**head(), "messages": [U1], "thread": {"type": "create"}}, S)[0]["response"]
    second = proxy.handle("anthropic", {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3],
                                        "thread": {"type": "continue", "previous_message_id": first["id"]}},
                          S)[0]["response"]
    nfd = [{"type": "text", "text": "Café is open."}]
    _, entry = proxy.handle("anthropic", {**head(), "thread": {"type": "create"}, "messages": [
        U1, {"role": "assistant", "content": nfd}, U3, {"role": "assistant", "content": second["content"]}, U4]}, S)
    assert (entry.cause, entry.divergence_index) == ("history_edit", 3)


def test_litellm_does_not_order_two_threads_continues_by_their_new_messages():
    """Two threads' continues that start with the same message ("continue") are not one conversation:
    one does not wait for the other's callback."""
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    go_on = [{"role": "user", "content": "continue"}]

    def kw(call, prev):
        body = {"model": OPUS, "max_tokens": 9, "cache_control": TOP, "messages": go_on,
                "thread": {"type": "continue", "previous_message_id": prev}}
        return {**litellm_kw(1), "litellm_call_id": call, "messages": go_on, "additional_args": {"complete_input_dict": body}}
    c.log_pre_api_call(OPUS, go_on, kw("a", "msg_thread_a"))  # thread A's continue, still in flight
    c.log_pre_api_call(OPUS, go_on, kw("b", "msg_thread_b"))
    started = time.perf_counter()
    c.log_success_event(kw("b", "msg_thread_b"), {**text("msg_b2", "ok"), "usage": claude(fresh=30)}, None, None)
    assert time.perf_counter() - started < 1.0


def test_a_record_with_a_malformed_rendered_hash_is_refused():
    from prefixwise.fingerprint import Fingerprinter
    from prefixwise.records import RecordError, TurnRecord
    block = Fingerprinter().fingerprint_block("messages", 0, {"role": "assistant", "content": "ok"})
    d = TurnRecord(provider="anthropic", api="chat", model=OPUS, session_id="s", agent_id="a", request_id="r",
                   blocks=[block]).to_dict()
    for bad in ({"rendered": 123}, {"rendered": "short"}, {"rebuilt": "yes"}):
        with pytest.raises(RecordError):
            TurnRecord.from_dict({**d, "blocks": [{**d["blocks"][0], **bad}]})
