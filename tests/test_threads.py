"""Anthropic message threads, server-side fallback and inline tools, through the three ways in.

A thread's continue request carries only the messages since the previous response, and leaves the
system prompt and tools out: the API rebuilds the conversation from the thread. Prefixwise judges
that conversation, and forwards the request exactly as the client sent it. The requests and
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
    out = [{"type": "message_start", "message": {**{k: v for k, v in message.items() if k != "content"},
                                                  "content": [], "stop_reason": None,
                                                  "usage": {**usage, "output_tokens": 1}}}]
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
    full = proxy.threads.expand("msg_t3", {"model": OPUS, "messages": [U4]})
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
    assert "msg_c1b" in store and "msg_c2" not in store and store.expand("msg_c1b", {"messages": []})["messages"][-1] == U3
    small = ThreadStore(limit=100, max_bytes=len(json.dumps(head())) * 3)
    for n in range(5):
        small.remember(f"msg_b{n}", None, {**head(), "messages": [U1]}, None)
    assert 1 <= len(small) < 5 and "msg_b4" in small and small.bytes <= small.max_bytes
    huge = ThreadStore(limit=100, max_bytes=10)
    huge.remember("msg_h", None, {**head(), "messages": [U1]}, None)
    assert "msg_h" in huge  # never the thread just used, whatever its size
    for rid in list(store.root_of):
        assert store.root_of[rid] in store.threads  # nothing left pointing at a dropped thread


def test_the_cap_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("PREFIXWISE_THREADS", "3")
    monkeypatch.setenv("PREFIXWISE_THREAD_BYTES", "1000000")
    try:
        importlib.reload(threads_mod)
        assert (threads_mod.THREADS, threads_mod.THREAD_BYTES) == (3, 1_000_000)
        assert (PrefixwiseProxy(mock=True).threads.limit, PrefixwiseProxy(mock=True).threads.max_bytes) == (3, 1_000_000)
    finally:
        monkeypatch.delenv("PREFIXWISE_THREADS")
        monkeypatch.delenv("PREFIXWISE_THREAD_BYTES")
        importlib.reload(threads_mod)
    assert threads_mod.THREADS == 256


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
    full = proxy.threads.expand("msg_t1", {"messages": [TR]})
    assert full["messages"][1] == {"role": "assistant", "content": REPLIES[0]["content"]}  # rebuilt as sent whole
    post(base, {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [TR], "stream": True,
                "thread": {"type": "continue", "previous_message_id": "msg_t1"}})
    post(base, {"model": OPUS, "max_tokens": 1024, "cache_control": TOP, "messages": [U3], "stream": True,
                "thread": {"type": "continue", "previous_message_id": "msg_t2"}})
    got = wait_rows(proxy, 3)
    assert [(r[0], r[3], r[12]) for r in got] == [("first_write", 0, OPUS), ("none", 2400, OPUS),
                                                  ("model_switch", 0, FALLBACK)]
    assert "fell back" in got[2][-1] and "msg_fb" not in proxy.threads


def test_the_forwarded_body_is_byte_for_byte_what_the_client_sent(served):
    """With every fix on, a thread request still goes upstream as the client sent it: no fix, no
    diagnostics field, never rewritten into a full request. (An ordinary request on the same proxy
    gets both: the comparison would see them.)"""
    up, _, base = served(fixes="optimize")
    unsorted = [{"name": "write_file", "input_schema": {"type": "object"}, "description": "Write a file"}, *TOOLS]
    up.script([text("msg_a", "ok"), text("msg_b", "ok"), text("msg_c", "ok"), text("msg_d", "ok")],
              [claude(write=2400, fresh=10), claude(read=2400, fresh=10), claude(read=2400, fresh=10),
               claude(read=2400, fresh=10)])
    create = {"model": OPUS, "max_tokens": 64, "system": SYS, "tools": unsorted, "messages": [U1],
              "thread": {"type": "create"}}
    sent = [post(base, create)[0]]
    cont = {"model": OPUS, "max_tokens": 64, "messages": [U3],
            "thread": {"type": "continue", "previous_message_id": "msg_a"}}
    sent.append(post(base, cont)[0])
    sent.append(post(base, {**cont, "stream": True, "thread": {"type": "continue", "previous_message_id": "msg_b"}})[0])
    assert up.sent == sent
    post(base, {"model": OPUS, "max_tokens": 64, "system": SYS, "tools": unsorted, "messages": [U1]})
    ordinary = json.loads(up.sent[-1])
    assert "diagnostics" in ordinary and ordinary["tools"] != unsorted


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
        assert rec.proxy.threads.expand(r3_id, {"messages": []})["messages"][-1]["role"] == "assistant"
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
