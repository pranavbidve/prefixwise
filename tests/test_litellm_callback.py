"""PrefixwiseCallback: real LiteLLM calls to a mock server; the ledger shows what was recorded."""

import asyncio
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

litellm = pytest.importorskip("litellm")

from prefixwise.litellm_callback import PrefixwiseCallback
from prefixwise.pricing import PriceTable, priced_as
from prefixwise.proxy import PrefixwiseHTTPServer, PrefixwiseProxy, gemini_route, make_handler
from prefixwise.sdk import Recorder
from test_gemini_proxy import chunks as g_chunks, reply as g_reply, sse as g_sse, usage as g_usage

SYSTEM = "You are careful. " * 300
PRICES = PriceTable.load()


@pytest.fixture(scope="module")
def base():
    srv = PrefixwiseHTTPServer(("127.0.0.1", 0), make_handler(PrefixwiseProxy(mock=True)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def _registered():
    # LiteLLM copies `callbacks` into its own lists on first use: register once, swap the ledger per test.
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    saved = litellm.callbacks
    litellm.callbacks = [c]
    yield c
    litellm.callbacks = saved


@pytest.fixture
def cb(_registered):
    _registered.recorder = Recorder(":memory:", agent_id="litellm")
    _registered._warned = False
    return _registered


def rows(cb, n, timeout=10.0):
    """LiteLLM runs success callbacks off the calling thread: wait for n rows."""
    deadline = time.monotonic() + timeout
    while True:
        with cb.recorder.ledger.reader() as c:
            out = c.execute("SELECT provider, session_id, agent_id, task_id, cause, prompt_tokens, cached_tokens "
                            "FROM entries ORDER BY id").fetchall()
        if len(out) >= n or time.monotonic() > deadline:
            return out
        time.sleep(0.05)


def call(base, model, messages, **kw):
    api_base = base if model.startswith("anthropic/") else base + "/v1"
    return litellm.completion(model=model, api_base=api_base, api_key="sk-test", messages=messages, **kw)


def test_anthropic_through_litellm(base, cb):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "hi"}]
    meta = {"task_id": "t1", "agent_id": "coder"}
    call(base, "anthropic/claude-haiku-5-5", msgs, litellm_session_id="s1", metadata=meta)
    call(base, "anthropic/claude-haiku-5-5", msgs + [{"role": "assistant", "content": "ok"},
                                                    {"role": "user", "content": "go"}],
         litellm_session_id="s1", metadata=meta)
    out = rows(cb, 2)
    assert [r[:5] for r in out] == [("anthropic", "s1", "coder", "t1", "first_write"),
                                    ("anthropic", "s1", "coder", "t1", "none")]
    assert out[1][5:7] == (2000, 2000)  # LiteLLM's prompt_tokens includes cache reads: not counted twice


def test_openai_through_litellm_session_from_metadata(base, cb):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    call(base, "openai/gpt-5.6", msgs, metadata={"session_id": "m1"})
    call(base, "openai/gpt-5.6", msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}],
         metadata={"session_id": "m1"})
    out = rows(cb, 2)
    assert [(r[0], r[1], r[2], r[4]) for r in out] == [("openai", "m1", "litellm", "first_write"),
                                                       ("openai", "m1", "litellm", "none")]


def test_session_falls_back_to_user(base, cb):
    call(base, "openai/gpt-5.6", [{"role": "user", "content": "hi"}], user="u-7")
    assert rows(cb, 1)[0][1] == "u-7"


def test_async_path(base, cb):
    async def go():
        await litellm.acompletion(model="openai/gpt-5.6", api_base=base + "/v1", api_key="sk-test",
                                  messages=[{"role": "user", "content": "hi"}], litellm_session_id="as")
        await asyncio.sleep(1)  # LiteLLM logs in a background task; a real app keeps its loop running
    asyncio.run(go())
    assert [r[1] for r in rows(cb, 1)] == ["as"]


def _stream(base, model, messages, **kw):
    """Read a LiteLLM stream to its end, sync, as an agent does."""
    return list(call(base, model, messages, stream=True, **kw))


async def _astream(base, model, messages, **kw):
    api_base = base if model.startswith("anthropic/") else base + "/v1"
    r = await litellm.acompletion(model=model, api_base=api_base, api_key="sk-test", messages=messages,
                                  stream=True, **kw)
    return [c async for c in r]


def _released(cb, timeout=5.0):
    """The kept body is let go just after the row is written (the callback's `finally`)."""
    deadline = time.monotonic() + timeout
    while cb._stream_bodies and time.monotonic() < deadline:
        time.sleep(0.02)
    return not cb._stream_bodies


def test_an_openai_stream_with_usage_is_recorded_like_a_call(base, cb):
    msgs = [{"role": "system", "content": SYSTEM + "stream"}, {"role": "user", "content": "hi"}]
    usage = {"stream_options": {"include_usage": True}}
    assert _stream(base, "openai/gpt-5.6", msgs, litellm_session_id="st", **usage)
    assert _stream(base, "openai/gpt-5.6", msgs + [{"role": "assistant", "content": "ok"},
                                                   {"role": "user", "content": "more"}],
                   litellm_session_id="st", **usage)
    got = rows(cb, 2)
    assert [r[4] for r in got] == ["first_write", "none"] and got[1][6] > 0  # the second read the cache


def test_an_async_openai_stream_is_recorded(base, cb):
    msgs = [{"role": "system", "content": SYSTEM + "astream"}, {"role": "user", "content": "hi"}]
    asyncio.run(_astream(base, "openai/gpt-5.6", msgs, litellm_session_id="ast",
                         stream_options={"include_usage": True}))
    assert causes(cb, 1) == ["first_write"]


def test_a_stream_without_usage_is_not_recorded_and_says_why(base, cb, capsys):
    """OpenAI-format streams carry usage only when asked: zero prompt tokens is not a miss."""
    cb._warned_stream_usage = False
    for _ in range(2):
        assert _stream(base, "openai/gpt-5.6", [{"role": "user", "content": "hi"}], litellm_session_id="nu")
    time.sleep(0.5)
    assert rows(cb, 1, timeout=0.5) == []
    assert capsys.readouterr().err.count('stream_options={"include_usage": True}') == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_claude_stream_is_recorded_with_the_body_litellm_sent(base, cb, asynchronous):
    """Claude streams carry usage. The body LiteLLM sent is classified: on a sync stream it is the one
    logged before the call (the success callback has none), on an async one the JSON LiteLLM sent."""
    bodies = []
    record = cb.recorder.record
    cb.recorder.record = lambda provider, body, *a, **k: (bodies.append(body), record(provider, body, *a, **k))[1]
    msgs = [{"role": "system", "content": SYSTEM + f"claude stream {asynchronous}"}, {"role": "user", "content": "hi"}]
    kw = dict(litellm_session_id=f"cs{asynchronous}",
              cache_control_injection_points=[{"location": "message", "role": "system"}])
    if asynchronous:
        asyncio.run(_astream(base, "anthropic/claude-haiku-5-5", msgs, **kw))
    else:
        _stream(base, "anthropic/claude-haiku-5-5", msgs, **kw)
    assert causes(cb, 1) == ["first_write"]
    assert bodies[0]["system"][-1]["cache_control"] == {"type": "ephemeral"}  # the injected breakpoint
    assert _released(cb)  # nothing kept once recorded


def test_recording_never_breaks_litellm(base, cb, capsys):
    cb.recorder.record = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk on fire"))
    for _ in range(2):
        r = call(base, "openai/gpt-5.6", [{"role": "user", "content": "hi"}])
        assert r.usage.prompt_tokens == 2000
    time.sleep(0.5)
    assert capsys.readouterr().err.count("LiteLLM call not recorded") == 1


def test_proxy_server_config_loads_one_shared_callback(tmp_path, monkeypatch):
    """config.yaml `callbacks: prefixwise.litellm_callback.prefixwise_callback`, loaded the way the
    LiteLLM proxy server loads it."""
    get_instance_fn = pytest.importorskip("litellm.proxy.types_utils.utils").get_instance_fn
    import prefixwise.litellm_callback as mod
    monkeypatch.setenv("PREFIXWISE_LEDGER_PATH", str(tmp_path / "ledger.db"))
    vars(mod).pop("prefixwise_callback", None)  # not delattr: hasattr would create it here
    first = get_instance_fn("prefixwise.litellm_callback.prefixwise_callback")
    assert isinstance(first, PrefixwiseCallback) and first.recorder.agent_id == "litellm"
    assert get_instance_fn("prefixwise.litellm_callback.prefixwise_callback") is first
    assert (tmp_path / "ledger.db").exists()


def causes(cb, n):
    return [r[4] for r in rows(cb, n)]


def test_answers_from_litellms_own_cache_are_not_recorded(base, cb):
    from litellm.caching.caching import Cache
    saved = litellm.cache
    litellm.cache = Cache(type="local")
    try:
        msgs = [{"role": "user", "content": "cache me " + SYSTEM}]
        for _ in range(3):
            call(base, "anthropic/claude-haiku-5-5", msgs, caching=True, litellm_session_id="lc")
    except ImportError as exc:  # LiteLLM's response cache needs its proxy-server extras
        pytest.skip(f"LiteLLM's response cache is not installed here ({exc.name}); "
                    "test_a_cache_hit_is_never_recorded covers the callback")
    finally:
        litellm.cache = saved
    time.sleep(0.5)
    assert causes(cb, 1) == ["first_write"]  # one call reached the provider, not three


def test_parameters_and_injected_breakpoints_reach_the_classifier(base, cb):
    """With real LiteLLM: the recorded body is the one it sent, `thinking` and the breakpoint
    it injected (cache_control_injection_points) included."""
    bodies = []
    record = cb.recorder.record
    cb.recorder.record = lambda provider, body, *a, **k: (bodies.append(body), record(provider, body, *a, **k))[1]
    call(base, "anthropic/claude-haiku-5-5", [{"role": "system", "content": SYSTEM + "params"},
                                              {"role": "user", "content": "hi"}],
         thinking={"type": "enabled", "budget_tokens": 2048},
         cache_control_injection_points=[{"location": "message", "role": "system"}])
    deadline = time.monotonic() + 10
    while not bodies and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "thinking" in bodies[0]
    assert bodies[0]["system"][-1]["cache_control"] == {"type": "ephemeral"}


def test_a_changed_tool_result_is_named_as_such(base, cb):
    tool_turn = [{"role": "assistant", "content": None, "tool_calls": [
                     {"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": "t1", "content": "file contents " * 200}]
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]
    head = [{"role": "system", "content": [{"type": "text", "text": SYSTEM + "tools",
                                            "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "read it"}]
    call(base, "anthropic/claude-haiku-5-5", head + tool_turn, tools=tools, litellm_session_id="tr")
    edited = [tool_turn[0], {**tool_turn[1], "content": "[cleared]"}]
    call(base, "anthropic/claude-haiku-5-5", head + edited + [{"role": "user", "content": "next"}],
         tools=tools, litellm_session_id="tr")
    assert causes(cb, 2)[1] == "tool_result_mutation"


class _Spy:
    def __init__(self):
        self.calls = []

    def record(self, provider, body, response, **kw):
        self.calls.append((provider, body, response, kw))


def _kwargs(**over):
    kw = {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}],
          "litellm_params": {"custom_llm_provider": "anthropic", "metadata": {}}, "call_type": "completion"}
    kw.update(over)
    return kw


def _response(usage, model="claude-haiku-5-5"):
    return {"id": "r1", "model": model, "usage": usage}


def test_the_body_litellm_sent_is_what_is_classified():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    sent = {"model": "claude-haiku-5-5", "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "thinking": {"type": "adaptive"}}
    c._record(_kwargs(additional_args={"complete_input_dict": sent}),
              _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    provider, body, _, _ = spy.calls[0]
    assert provider == "anthropic" and body == sent  # injected breakpoints and every parameter included


def test_markers_in_the_body_litellm_sent_and_none_in_the_callers_request_are_litellms():
    """LiteLLM's cache_control_injection_points place markers after the caller's request: the body it sent
    has them, the caller's messages have none. Then the record says LiteLLM placed them; markers the caller
    placed (or a body without any) say nothing."""
    sent = {"model": "claude-haiku-5-5", "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    plain = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    own = [{"role": "system", "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]},
           {"role": "user", "content": "hi"}]
    hook = {"prompt_integration": "AnthropicCacheControlHook"}  # (LiteLLM names its hook, and hands on marked messages)
    got = []
    for messages, body, extra in ((plain, sent, {}), (own, sent, {}),
                                  (plain, {**sent, "system": [{"type": "text", "text": "s"}]}, {}), (own, sent, hook)):
        spy = _Spy()
        PrefixwiseCallback(recorder=spy)._record(_kwargs(messages=messages, additional_args={"complete_input_dict": body},
                                                         **extra),
                                                 _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
        got.append(spy.calls[0][3].get("cache_markers_from"))
    assert got == ["litellm", None, None, "litellm"]


def test_litellms_injected_breakpoints_are_named_on_the_row(base, cb):
    """With real LiteLLM and its cache_control_injection_points: the row records who placed the markers."""
    call(base, "anthropic/claude-haiku-5-5", [{"role": "system", "content": SYSTEM + "injected"},
                                              {"role": "user", "content": "hi"}],
         cache_control_injection_points=[{"location": "message", "role": "system"}], litellm_session_id="inj")
    call(base, "anthropic/claude-haiku-5-5",
         [{"role": "system", "content": [{"type": "text", "text": SYSTEM + "own", "cache_control": {"type": "ephemeral"}}]},
          {"role": "user", "content": "hi"}], litellm_session_id="own")
    rows(cb, 2)
    with cb.recorder.ledger.reader() as c:
        got = dict(c.execute("SELECT session_id, cache_markers_from FROM entries").fetchall())
    assert got == {"inj": "litellm", "own": None}


def test_claude_on_bedrock_is_classified_by_anthropics_rules():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"prompt_tokens": 3010, "completion_tokens": 5, "cache_creation_input_tokens": 3000,
             "cache_read_input_tokens": 0,
             "prompt_tokens_details": {"cache_creation_token_details": {"ephemeral_5m_input_tokens": 0,
                                                                        "ephemeral_1h_input_tokens": 3000}}}
    c._record(_kwargs(model="bedrock/anthropic.claude-haiku-5-5",
                      litellm_params={"custom_llm_provider": "bedrock", "metadata": {"session_id": "b1"}}),
              _response(usage, "anthropic.claude-haiku-5-5"), None, None)
    provider, body, response, kw = spy.calls[0]
    assert provider == "anthropic" and body["model"] == "anthropic.claude-haiku-5-5"
    assert response["usage"] == {"input_tokens": 10, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 3000,
                                 "output_tokens": 5, "cache_creation": {"ephemeral_5m_input_tokens": 0,
                                                                        "ephemeral_1h_input_tokens": 3000}}
    assert kw["genai_provider"] == "aws.bedrock" and kw["session_id"] == "b1" and not kw["session_is_user"]


def test_redacted_messages_without_a_body_are_not_recorded(capsys):
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    for _ in range(2):
        c._record(_kwargs(messages=[{"role": "user", "content": "redacted-by-litellm"}]),
                  _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    assert spy.calls == [] and capsys.readouterr().err.count("redacted") == 1


def test_a_user_id_is_a_session_but_not_a_conversation():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(model="gpt-5.6", user="alice", litellm_params={"custom_llm_provider": "groq", "metadata": {}}),
              _response({"prompt_tokens": 10, "completion_tokens": 1}, "gpt-5.6"), None, None)
    provider, _, _, kw = spy.calls[0]
    assert provider == "openai" and kw["session_id"] == "alice" and kw["session_is_user"]
    assert kw["genai_provider"] == "groq"


def test_a_cache_hit_is_never_recorded():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(cache_hit=True), _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    c._record(_kwargs(cache_hit=None), _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    assert len(spy.calls) == 1


# LiteLLM runs sync success callbacks on a thread pool: a session's turns can arrive out of order
# (seen in CI on Python 3.10: turn 1, compared with turn 2, read as rewritten history).

def _kw(call, messages):
    return {"litellm_call_id": call, "call_type": "completion", "model": "gpt-5.6", "messages": messages,
            "litellm_params": {"litellm_session_id": "race", "custom_llm_provider": "openai"}}


def _resp(prompt, cached):
    return {"id": "r", "model": "gpt-5.6", "usage": {"prompt_tokens": prompt, "completion_tokens": 1,
                                                    "prompt_tokens_details": {"cached_tokens": cached}}}


def test_turns_are_recorded_in_send_order_when_callbacks_race():
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    second = first + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}]
    c.log_pre_api_call("gpt-5.6", first, _kw("c1", first))
    c.log_pre_api_call("gpt-5.6", second, _kw("c2", second))
    late = threading.Thread(target=c.log_success_event, args=(_kw("c2", second), _resp(2000, 1800), None, None))
    late.start()  # turn 2's callback first: it must wait for turn 1's
    time.sleep(0.2)
    assert rows(c, 0) == []
    c.log_success_event(_kw("c1", first), _resp(1800, 0), None, None)
    late.join(5)
    assert [r[4] for r in rows(c, 2)] == ["first_write", "none"]


def test_a_failed_or_lost_call_does_not_hold_the_session():
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    c.log_pre_api_call("gpt-5.6", msgs, _kw("failed", msgs))
    c.log_pre_api_call("gpt-5.6", msgs, _kw("ok", msgs))
    c.log_failure_event(_kw("failed", msgs), None, None, None)
    t0 = time.monotonic()
    c.log_success_event(_kw("ok", msgs), _resp(1800, 0), None, None)
    assert time.monotonic() - t0 < 1 and [r[4] for r in rows(c, 1)] == ["first_write"]
    assert c._turns == {} and not c._key  # nothing left behind


def test_other_conversations_never_hold_a_turn():
    # Parallel subagents need no order.
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    other = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "another task"}]
    c.log_pre_api_call("gpt-5.6", other, _kw("subagent", other))  # in flight, never completes here
    c.log_pre_api_call("gpt-5.6", msgs, _kw("turn", msgs))
    t0 = time.monotonic()
    c.log_success_event(_kw("turn", msgs), _resp(1800, 0), None, None)
    assert time.monotonic() - t0 < 0.5 and len(rows(c, 1)) == 1


def test_a_stream_abandoned_unread_holds_the_next_turn_briefly_and_is_let_go():
    """A stream the client stops reading may never send a callback: like any lost call, the next turn
    of its conversation waits at most ORDER_WAIT_SECONDS, and the stream's kept body goes with it."""
    import prefixwise.litellm_callback as mod
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    c.log_pre_api_call("gpt-5.6", msgs, {**_kw("stream", msgs), "stream": True,
                                         "additional_args": {"complete_input_dict": {"model": "gpt-5.6",
                                                                                     "messages": msgs}}})
    assert "stream" in c._stream_bodies
    c.log_pre_api_call("gpt-5.6", msgs, _kw("turn", msgs))
    t0 = time.monotonic()
    c.log_success_event(_kw("turn", msgs), _resp(1800, 0), None, None)
    assert time.monotonic() - t0 < mod.ORDER_WAIT_SECONDS + 0.5 and len(rows(c, 1)) == 1
    c.log_pre_api_call("gpt-5.6", msgs, _kw("later", msgs))  # long after: the lost stream is forgotten
    with c._order:
        c._sweep(time.monotonic() + mod.ORDER_FORGET_SECONDS + 1)
    assert "stream" not in c._stream_bodies


def test_abandoned_calls_are_forgotten_and_tracking_is_capped(monkeypatch):
    import prefixwise.litellm_callback as mod

    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    msgs = [{"role": "user", "content": "hi"}]
    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    for i in range(50):  # one-call sessions whose callback never came
        c.log_pre_api_call("gpt-5.6", msgs, {**_kw(f"lost{i}", msgs),
                                             "litellm_params": {"litellm_session_id": f"s{i}"}})
    clock[0] += mod.ORDER_FORGET_SECONDS + 1
    c.log_pre_api_call("gpt-5.6", msgs, _kw("fresh", msgs))
    assert list(c._key) == ["fresh"] and len(c._turns) == 1
    monkeypatch.setattr(mod, "ORDER_MAX_CALLS", 10)
    for i in range(30):
        c.log_pre_api_call("gpt-5.6", msgs, {**_kw(f"x{i}", msgs), "litellm_params": {"litellm_session_id": f"y{i}"}})
    assert len(c._key) <= 10


def test_a_long_generation_keeps_its_place(monkeypatch):
    # A turn that generates for a minute is still waited for: it becomes due only when the next
    # turn of its conversation is sent, and is forgotten only if its callback is late after that.
    import prefixwise.litellm_callback as mod

    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    msgs = [{"role": "user", "content": "hi"}]
    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    c.log_pre_api_call("gpt-5.6", msgs, _kw("long", msgs))
    clock[0] += 60
    c.log_pre_api_call("gpt-5.6", msgs, {**_kw("noise", msgs), "litellm_params": {"litellm_session_id": "other"}})
    c.log_pre_api_call("gpt-5.6", msgs, _kw("next", msgs))
    with c._order:
        assert not c._first(_kw("next", msgs))  # still behind the long turn
    clock[0] += 2 * mod.ORDER_WAIT_SECONDS + 1
    c.log_pre_api_call("gpt-5.6", msgs, _kw("third", msgs))  # the long turn's callback never came
    assert "long" not in c._key


def test_a_cancelled_async_callback_releases_its_turn():
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    msgs = [{"role": "user", "content": "hi"}]
    c.log_pre_api_call("gpt-5.6", msgs, _kw("a", msgs))
    c.log_pre_api_call("gpt-5.6", msgs, _kw("b", msgs))

    async def go():
        waiting = asyncio.ensure_future(c.async_log_success_event(_kw("b", msgs), _resp(1800, 0), None, None))
        await asyncio.sleep(0.05)  # b waits for a
        waiting.cancel()  # LiteLLM's logging worker cancels slow callbacks
        with pytest.raises(asyncio.CancelledError):
            await waiting
    asyncio.run(go())
    assert "b" not in c._key and "a" in c._key


def test_conversation_key_survives_moved_markers_and_content_shape():
    # Review: clients put cache_control on the last message, which on turn 1 is the opening one;
    # and content can be a string one turn and text blocks the next.
    from prefixwise.litellm_callback import _conversation

    kw = _kw("x", [])
    marked = [{"role": "user", "content": [{"type": "text", "text": "fix the bug",
                                            "cache_control": {"type": "ephemeral"}}]}]
    plain = [{"role": "user", "content": "fix the bug"},
             {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}]
    blocks = [{"role": "user", "content": [{"type": "text", "text": "fix the bug"}]}]
    assert _conversation("m", marked, kw) == _conversation("m", plain, kw) == _conversation("m", blocks, kw)
    assert _conversation("m", [{"role": "user", "content": "another"}], kw) != _conversation("m", plain, kw)


# Review of the stream support: LiteLLM's own estimate is not usage, and every stream keeps its body.

def _stream_kw(**over):
    kw = {"litellm_call_id": "s1", "call_type": "completion", "model": "gpt-5.6", "stream": True,
          "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}],
          "litellm_params": {"litellm_session_id": "est", "custom_llm_provider": "openai"}}
    kw.update(over)
    return kw


def _estimate(kw):
    return litellm.token_counter(model=kw["model"], messages=kw["messages"])


def test_a_stream_whose_usage_was_not_asked_for_is_not_recorded(capsys):
    """No usage in the stream: LiteLLM fills in its tokenizer's estimate, which would read as a miss."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    kw = _stream_kw()  # no stream_options
    c._record(kw, {"id": "r", "model": "gpt-5.6", "usage": {"prompt_tokens": _estimate(kw), "completion_tokens": 3}},
              None, None)
    assert spy.calls == [] and "LiteLLM estimated it" in capsys.readouterr().err


def test_a_stream_asked_for_usage_that_got_litellms_estimate_is_not_recorded():
    """Asked for usage, but the server ignored stream_options: the count is LiteLLM's estimate."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    kw = _stream_kw(stream_options={"include_usage": True})
    c._record(kw, {"id": "r", "model": "gpt-5.6", "usage": {"prompt_tokens": _estimate(kw), "completion_tokens": 3}},
              None, None)
    assert spy.calls == []
    c._record(kw, {"id": "r", "model": "gpt-5.6", "usage": {"prompt_tokens": _estimate(kw) + 7, "completion_tokens": 3}},
              None, None)  # the provider's own count differs from LiteLLM's tokenizer
    c._record(kw, {"id": "r", "model": "gpt-5.6", "usage": {"prompt_tokens": _estimate(kw), "completion_tokens": 3,
                                                            "prompt_tokens_details": {"cached_tokens": 64}}},
              None, None)  # an estimate never reports cached tokens
    assert len(spy.calls) == 2


def test_openais_own_count_is_believed_even_when_it_equals_litellms_tokenizer():
    """OpenAI's prompt count can equal LiteLLM's tiktoken estimate exactly; its usage carries
    prompt_tokens_details even with nothing cached, which the estimate never does. A first turn or
    a real miss must not be skipped."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    kw = _stream_kw(stream_options={"include_usage": True})
    c._record(kw, {"id": "r", "model": "gpt-5.6", "usage": {"prompt_tokens": _estimate(kw), "completion_tokens": 3,
                                                            "prompt_tokens_details": {"cached_tokens": 0}}},
              None, None)
    assert len(spy.calls) == 1


def test_a_claude_stream_with_its_cache_fields_is_believed():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(stream=True), _response({"prompt_tokens": 9, "completion_tokens": 1,
                                               "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}),
              None, None)
    assert len(spy.calls) == 1


def test_a_sessionless_sync_claude_stream_keeps_the_body_litellm_sent(base, cb):
    """Review: a sync stream's success callback has no body; without a session the body logged before
    the call was not kept, the injected breakpoint was lost, and the miss could be blamed on it."""
    bodies = []
    record = cb.recorder.record
    cb.recorder.record = lambda provider, body, *a, **k: (bodies.append(body), record(provider, body, *a, **k))[1]
    msgs = [{"role": "system", "content": SYSTEM + "sessionless"}, {"role": "user", "content": "hi"}]
    _stream(base, "anthropic/claude-haiku-5-5", msgs,
            cache_control_injection_points=[{"location": "message", "role": "system"}])
    deadline = time.monotonic() + 10
    while not bodies and time.monotonic() < deadline:
        time.sleep(0.05)
    assert bodies and bodies[0]["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert _released(cb)


def test_the_json_litellm_sent_on_an_anthropic_stream_is_read():
    """An async Anthropic stream carries the body it sent as a JSON string."""
    import json
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    sent = {"model": "claude-haiku-5-5", "stream": True,
            "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    c._record(_kwargs(stream=True, additional_args={"complete_input_dict": json.dumps(sent)}),
              _response({"prompt_tokens": 900, "completion_tokens": 1, "cache_read_input_tokens": 0,
                         "cache_creation_input_tokens": 0}), None, None)
    assert spy.calls and spy.calls[0][1] == sent


def test_kept_stream_bodies_are_let_go_after_the_forget_time():
    import prefixwise.litellm_callback as mod
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    body = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]}
    c.log_pre_api_call("gpt-5.6", body["messages"], {"litellm_call_id": "old", "stream": True, "call_type": "completion",
                                                     "additional_args": {"complete_input_dict": body}})
    assert "old" in c._stream_bodies  # kept although the call has no session
    _, _, size = c._stream_bodies["old"]
    c._stream_bodies["old"] = (body, time.monotonic() - mod.ORDER_FORGET_SECONDS - 1, size)
    c.log_pre_api_call("gpt-5.6", body["messages"], {"litellm_call_id": "new", "stream": True, "call_type": "completion",
                                                     "additional_args": {"complete_input_dict": body}})
    assert list(c._stream_bodies) == ["new"]
    c._stream_bodies["new"] = (body, time.monotonic() - mod.ORDER_FORGET_SECONDS - 1, c._stream_bodies["new"][2])
    c.log_pre_api_call("gpt-5.6", body["messages"], {"litellm_call_id": "plain", "call_type": "completion",
                                                     "additional_args": {"complete_input_dict": body}})
    assert not c._stream_bodies  # any later call lets it go, streamed or not


def test_the_estimate_check_never_reaches_the_network(monkeypatch):
    """Review: token_counter fetches high-detail image URLs to size them and downloads Hugging Face
    tokenizers (llama-3 and others), inside LiteLLM's logging and on the event loop for async calls.
    Neither happens: such an image prompt is not counted (and not recorded), such a model's count is
    taken as reported."""
    import litellm.utils as lu
    seen = []

    def counter(**kw):
        seen.append(kw)
        return 10

    monkeypatch.setattr(litellm, "token_counter", counter)
    images = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/c.png",
                                                                            "detail": "high"}}]}]
    assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": 99}, "gpt-5.6", images, 99, {}) is False
    llama = "meta-llama/Llama-3.1-8B-Instruct"
    assert lu.huggingface_tokenizer_kind(llama) is not None
    hi = [{"role": "user", "content": "hi"}]
    # Review: not counted, so believed only when usage was asked for (unasked, a server sends none
    # and what is there is LiteLLM's estimate).
    assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": 10}, llama, hi, 10, {}, {}) is False
    assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": 10}, llama, hi, 10, {},
                                                     {"stream_options": {"include_usage": True}}) is True
    assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": 10}, llama, hi, 10, {},
                                                     {"optional_params": {"stream_options": {"include_usage": True}}}) is True
    assert seen == []  # never counted: no image fetched, no tokenizer downloaded


def test_an_image_counted_locally_is_compared_as_litellm_counts_it():
    """Review: counting images at a default size differed from LiteLLM's own estimate, so an estimate
    with an image passed as real usage. Auto-detail and base64 images are counted as LiteLLM does."""
    import base64
    png = "data:image/png;base64," + base64.b64encode(
        bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                      "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")).decode()
    for url in (png, "https://example.com/c.png"):  # auto detail: no fetch
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this"},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
        estimate = litellm.token_counter(model="gpt-5.6", messages=msgs)
        assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": estimate}, "gpt-5.6", msgs, estimate, {}) \
            is False
        assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": estimate + 3}, "gpt-5.6", msgs,
                                                         estimate + 3, {}) is True


def test_a_high_detail_image_inside_a_tool_result_is_not_fetched(monkeypatch):
    """Review: the counter walks a tool_result's own content list, so a nested image must count too."""
    seen = []
    monkeypatch.setattr(litellm, "token_counter", lambda **kw: seen.append(kw) or 10)
    nested = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/c.png", "detail": "high"}}]}]}]
    assert PrefixwiseCallback._stream_usage_reported({"prompt_tokens": 800}, "gpt-4o", nested, 800, {}) is False
    assert seen == []


# LiteLLM's agent_eval labels each model call of an evaluation run (agent_eval_run, agent_eval_task,
# agent_eval_target). Without them every run fell into one session, and each new task or trial was
# compared with the last call of the one before and named history_edit (checked with a real
# agent_eval run on LiteLLM 1.112.0.dev2: 5 of 12 calls).

def _eval_kw(where, run, task="task0", target="tool_loop:openai/gpt-5.6", call="c1", msgs=None):
    labels = {"agent_eval_suite": "s", "agent_eval_run": run, "agent_eval_task": task,
              "agent_eval_target": target, "agent_eval_trial": 0}
    meta = labels if where == "metadata" else {"spend_logs_metadata": labels}
    return {"litellm_call_id": call, "call_type": "acompletion", "model": "gpt-5.6",
            "messages": msgs or [{"role": "user", "content": "Task 0: read the note"}],
            "litellm_params": {"custom_llm_provider": "openai", "metadata": meta}}


@pytest.mark.parametrize("where", ["metadata", "spend_logs_metadata"])
def test_an_agent_eval_run_is_its_session_with_its_task_and_target(where):
    """Direct (the call's metadata) and through the LiteLLM proxy server (spend_logs_metadata)."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_eval_kw(where, "run-a"), _resp(1800, 0), None, None)
    _, _, _, kw = spy.calls[0]
    assert kw["session_id"] == "run-a" and kw["task_id"] == "task0"
    assert kw["agent_id"] == "tool_loop:openai/gpt-5.6" and kw["session_is_user"] is False


def test_two_trials_of_one_task_are_two_conversations_not_an_edit():
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    first = [{"role": "user", "content": "Task 0: read the note"}]
    longer = first + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "go on"}]
    for run, call, msgs, cached in (("run-a", "a1", first, 0), ("run-a", "a2", longer, 1800),
                                    ("run-b", "b1", first, 0)):
        kw = _eval_kw("spend_logs_metadata", run, call=call, msgs=msgs)
        c.log_pre_api_call("gpt-5.6", msgs, kw)
        c.log_success_event(kw, _resp(1800, cached), None, None)
    assert [r[4] for r in rows(c, 3)] == ["first_write", "none", "first_write"]


def test_a_session_the_caller_named_wins_over_the_evaluation_run():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    kw = _eval_kw("metadata", "run-a")
    kw["litellm_params"]["litellm_session_id"] = "mine"
    c._record(kw, _resp(1800, 0), None, None)
    assert spy.calls[0][3]["session_id"] == "mine"


def test_the_eval_judge_is_recorded_apart_from_the_agent():
    """Review: agent_eval's judge (checks.py, agent_eval_stage "judge") carries the run's labels; its
    call is not the target agent's turn and must not join the agent's conversation."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    kw = _eval_kw("metadata", "run-a")
    kw["litellm_params"]["metadata"]["agent_eval_stage"] = "judge"
    c._record(kw, _resp(1800, 0), None, None)
    _, _, _, rec = spy.calls[0]
    assert rec["session_id"] == "run-a:judge" and rec["agent_id"] == "agent_eval_judge"
    assert rec["task_id"] == "task0"


# LiteLLM's Anthropic Messages API: litellm.anthropic.messages, and the proxy server's /v1/messages
# (Claude Code's route). The body LiteLLM sent is logged before the call and is gone by the success
# callback, streamed or not.

def _messages_kw(call="m1", sent=None, **over):
    kw = {"litellm_call_id": call, "call_type": "anthropic_messages", "model": "claude-haiku-5-5",
          "messages": [{"role": "user", "content": "hi"}],
          "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
          "litellm_params": {"custom_llm_provider": "anthropic", "metadata": {}, "litellm_session_id": "cc1"},
          "additional_args": {"complete_input_dict": sent if sent is not None else {}}}
    kw.update(over)
    return kw


def test_a_messages_api_call_is_classified_with_the_body_logged_before_it():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    sent = {"model": "claude-haiku-5-5", "max_tokens": 50, "system": [{"type": "text", "text": "s"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi",
                                                      "cache_control": {"type": "ephemeral"}}]}]}
    c.log_pre_api_call("claude-haiku-5-5", [], _messages_kw(sent=sent))
    assert "m1" in c._stream_bodies  # kept although not streamed
    usage = {"prompt_tokens": 1716, "completion_tokens": 5, "cache_read_input_tokens": 1708,
             "cache_creation_input_tokens": 0, "prompt_tokens_details": {"cached_tokens": 1708}}
    c.log_success_event(_messages_kw(), _response(usage), None, None)  # complete_input_dict cleared by then
    provider, body, response, kw = spy.calls[0]
    assert provider == "anthropic" and body == sent and kw["session_id"] == "cc1"
    assert response["usage"]["cache_read_input_tokens"] == 1708 and response["usage"]["input_tokens"] == 8
    assert not c._stream_bodies  # let go once recorded


# The bodies LiteLLM 1.112.0.dev2 sent for one Messages API request (a system prompt and the last
# message marked, a tool call and its result), captured before sending.
_CONVERSE = {"messages": [{"role": "user", "content": [{"text": "q1"}]},
                          {"role": "assistant", "content": [{"toolUse": {"input": {"cmd": "ls"}, "name": "bash", "toolUseId": "t1"}}]},
                          {"role": "user", "content": [{"toolResult": {"content": [{"text": "a.py"}], "toolUseId": "t1"}},
                                                       {"text": "next"}, {"cachePoint": {"type": "default"}}]}],
             "inferenceConfig": {"maxTokens": 20},
             "system": [{"text": "SYSTEM PROMPT"}, {"cachePoint": {"type": "default"}}],
             "toolConfig": {"tools": [{"toolSpec": {"inputSchema": {"json": {"type": "object"}}, "name": "bash",
                                                    "description": "run"}}]}}
_OPENROUTER = {"model": "anthropic/claude-sonnet-4.5",
               "messages": [{"role": "system", "content": [{"type": "text", "text": "SYSTEM PROMPT",
                                                            "cache_control": {"type": "ephemeral"}}]},
                            {"role": "user", "content": "q1"},
                            {"role": "assistant", "tool_calls": [{"id": "t1", "type": "function",
                                                                  "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}]},
                            {"role": "tool", "tool_call_id": "t1", "content": "a.py"},
                            {"role": "user", "content": [{"type": "text", "text": "next", "cache_control": {"type": "ephemeral"}}]}],
               "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}, "description": "run"}}]}
_RESPONSES = {"model": "gpt-4o",
              "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "SYSTEM PROMPT"}]},
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q1"}]},
                        {"type": "function_call", "call_id": "t1", "name": "bash", "arguments": "{\"cmd\": \"ls\"}"},
                        {"type": "function_call_output", "call_id": "t1", "output": "a.py"}],
              "max_output_tokens": 20, "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object"}}]}


def _marks(body):
    """Where the body carries cache_control: (part, index) pairs."""
    out = [("system", i) for i, b in enumerate(body.get("system") or []) if "cache_control" in b]
    out += [("tools", i) for i, t in enumerate(body.get("tools") or []) if "cache_control" in t]
    for n, m in enumerate(body["messages"]):
        content = m.get("content")
        out += [(f"messages[{n}]", i) for i, b in enumerate(content if isinstance(content, list) else [])
                if isinstance(b, dict) and "cache_control" in b]
    return out


def test_claude_on_bedrock_converse_is_classified_from_the_converse_body():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"prompt_tokens": 10, "completion_tokens": 1, "cache_read_input_tokens": 0}
    c._record(_messages_kw(sent=_CONVERSE, model="converse/anthropic.claude-sonnet-4-5", system=None,
                           litellm_params={"custom_llm_provider": "bedrock", "metadata": {}}),
              _response(usage), None, None)
    provider, body, _, _ = spy.calls[0]
    assert provider == "anthropic"
    assert body["system"] == [{"type": "text", "text": "SYSTEM PROMPT", "cache_control": {"type": "ephemeral"}}]
    assert body["tools"] == [{"name": "bash", "description": "run", "input_schema": {"type": "object"}}]
    assert [b["type"] for m in body["messages"] for b in m["content"]] == ["text", "tool_use", "tool_result", "text"]
    assert _marks(body) == [("system", 0), ("messages[2]", 1)]  # each cachePoint on the block before it


def test_claude_sent_as_a_chat_completion_keeps_its_breakpoints():
    # OpenRouter: LiteLLM translated the call to a chat completion, cache_control markers included.
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"prompt_tokens": 10, "completion_tokens": 1,
             "prompt_tokens_details": {"cached_tokens": 4, "cache_creation_tokens": 6}}
    c._record(_messages_kw(sent=_OPENROUTER, model="anthropic/claude-sonnet-4.5", system=None,
                           litellm_params={"custom_llm_provider": "openrouter", "metadata": {}}),
              _response(usage), None, None)
    provider, body, response, _ = spy.calls[0]
    assert provider == "anthropic" and response["usage"]["cache_creation_input_tokens"] == 6
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert _marks(body)[-1][0] == f"messages[{len(body['messages']) - 1}]"  # the last message's breakpoint
    # Bedrock invoke under an inference-profile ARN: no "claude" in the name, but Anthropic's body.
    invoke = {"anthropic_version": "bedrock-2023-05-31", "system": [{"type": "text", "text": "s"}],
              "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    arn = "arn:aws:bedrock:us-east-1:111122223333:application-inference-profile/abc"
    c._record(_messages_kw(sent=invoke, model=arn, litellm_params={"custom_llm_provider": "bedrock", "metadata": {}}),
              _response(usage), None, None)
    assert spy.calls[1][:2] == ("anthropic", {**invoke, "model": arn})


def test_an_openai_model_through_the_messages_api_is_classified_as_a_responses_call():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"prompt_tokens": 1300, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 1024}}
    c._record(_messages_kw(sent=_RESPONSES, model="gpt-4o", litellm_params={"custom_llm_provider": "openai", "metadata": {}}),
              _response(usage, "gpt-4o"), None, None)
    provider, body, response, kw = spy.calls[0]
    assert (provider, kw["api"], body) == ("openai", "responses", _RESPONSES)
    assert response["usage"] == {"input_tokens": 1300, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 1024}}


def test_a_system_prompt_sent_as_the_opening_developer_item_is_the_system_prompt():
    # LiteLLM 1.112 sends a Messages API system prompt to the Responses API as the first input item.
    rec = Recorder(":memory:")
    def turn(system, items, cached):
        body = {**_RESPONSES, "input": [{**_RESPONSES["input"][0], "content": [{"type": "input_text", "text": system}]}] + items}
        rec.record("openai", body, {"id": "r", "model": "gpt-4o", "usage": {
            "input_tokens": 3000, "output_tokens": 5, "input_tokens_details": {"cached_tokens": cached}}},
            api="responses", session_id="dev")
    history = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q " * 400}]}]
    turn("You are careful. " * 200, history, 0)
    turn("You are careful. " * 200, history + history, 2900)
    turn("You are concise. " * 200, history + history + history, 0)
    with rec.ledger.reader() as cur:
        causes = [r[0] for r in cur.execute("SELECT cause FROM entries ORDER BY id")]
    assert causes == ["first_write", "none", "system_edit"]


def test_another_model_through_the_messages_api_is_recorded_only_as_a_chat_completion():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"prompt_tokens": 1216, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0},
             "cache_creation_input_tokens": 0}
    chat = {"model": "qwen3", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]}
    vllm = {"custom_llm_provider": "hosted_vllm", "metadata": {}, "litellm_session_id": "v1"}
    c._record(_messages_kw(sent=chat, model="qwen3", litellm_params=vllm), _response(usage, "qwen3"), None, None)
    assert [(p, b) for p, b, _, _ in spy.calls] == [("openai", chat)]
    # The provider's own Messages API (MiniMax's): Anthropic's format, cache rules not known to be
    # Anthropic's or automatic, with or without a system prompt (LiteLLM says which route it took).
    minimax = {"custom_llm_provider": "minimax", "metadata": {}, "litellm_session_id": "x1"}
    for native in ({"model": "MiniMax-M2", "system": "s", "messages": [{"role": "user", "content": "hi"}]},
                   {"model": "MiniMax-M2", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}):
        c._record(_messages_kw(sent=native, model="MiniMax-M2", litellm_params=minimax),
                  _response(usage, "MiniMax-M2"), None, None)
    # No body at all (its kept copy let go): nothing to classify faithfully.
    c._record(_messages_kw(), _response(usage), None, None)
    assert len(spy.calls) == 1


_DS_TURN = {"model": "deepseek-flash", "max_tokens": 16,
            "system": [{"type": "text", "text": "You are careful.", "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "read", "description": "read a file",
                       "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "Fix calc.py."},
                         {"role": "assistant", "content": [
                             {"type": "thinking", "thinking": "look first", "signature": "s1"},
                             {"type": "text", "text": "Reading it."},
                             {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "calc.py"}}]},
                         {"role": "user", "content": [
                             {"type": "tool_result", "tool_use_id": "t1", "content": "def add(a, b): return a - b"},
                             {"type": "text", "text": "Go on.", "cache_control": {"type": "ephemeral"}}]}]}


def test_deepseeks_own_messages_api_is_judged_as_the_automatic_cache_it_is():
    # DeepSeek's Anthropic-compatible API caches automatically, ignores markers and reports no writes
    # (probe, 2026-11-23): recorded as the OpenAI-compatible API it caches like, its reads as cached tokens.
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    # The usage LiteLLM 1.110.2 hands the callback for a DeepSeek anthropic_messages call: its ModelResponse.
    usage = {"prompt_tokens": 1500, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 1280},
             "cache_read_input_tokens": 1280, "cache_creation_input_tokens": 0}
    deepseek = {"custom_llm_provider": "deepseek", "metadata": {}, "litellm_session_id": "d1"}
    c._record(_messages_kw(sent=_DS_TURN, model="deepseek/deepseek-flash", litellm_params=deepseek),
              _response(usage, "deepseek-flash"), None, None)
    provider, body, response, kw = spy.calls[0]
    assert provider == "openai" and kw.get("api", "chat") == "chat" and kw["session_id"] == "d1"
    assert response["usage"] == {"prompt_tokens": 1500, "completion_tokens": 16,
                                 "prompt_tokens_details": {"cached_tokens": 1280}}
    assert body["model"] == "deepseek-flash"
    assert body["messages"][0] == {"role": "system", "content": [{"type": "text", "text": "You are careful."}]}
    assert body["messages"][1] == {"role": "user", "content": [{"type": "text", "text": "Fix calc.py."}]}
    assistant = body["messages"][2]
    assert assistant["tool_calls"] == [{"id": "t1", "type": "function",
                                        "function": {"name": "read", "arguments": '{"path": "calc.py"}'}}]
    assert json.loads(assistant["content"][0]["text"])["thinking"] == "look first"  # thinking kept, as its JSON
    assert assistant["content"][1] == {"type": "text", "text": "Reading it."}
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "t1",
                                   "content": [{"type": "text", "text": "def add(a, b): return a - b"}]}
    assert body["messages"][4] == {"role": "user", "content": [{"type": "text", "text": "Go on."}]}
    assert body["tools"][0]["function"]["parameters"] == _DS_TURN["tools"][0]["input_schema"]
    assert "cache_control" not in json.dumps(body)
    # Usage in Anthropic's own shape (another LiteLLM version): the reads are the cached tokens, and with
    # no cache field at all the provider reported no count, which is not taken as 0.
    c._record(_messages_kw(sent=_DS_TURN, model="deepseek/deepseek-flash", litellm_params=deepseek),
              _response({"input_tokens": 220, "cache_read_input_tokens": 1280, "cache_creation_input_tokens": 0,
                         "output_tokens": 16}, "deepseek-flash"), None, None)
    assert spy.calls[1][2]["usage"]["prompt_tokens_details"] == {"cached_tokens": 1280}
    c._record(_messages_kw(sent=_DS_TURN, model="deepseek/deepseek-flash", litellm_params=deepseek),
              _response({"input_tokens": 1500, "output_tokens": 16}, "deepseek-flash"), None, None)
    assert "prompt_tokens_details" not in spy.calls[2][2]["usage"]


def test_deepseek_conversations_convert_append_only_and_name_their_changes():
    from prefixwise.litellm_callback import _openai_from_anthropic
    turn2 = json.loads(json.dumps(_DS_TURN))
    turn2["messages"] += [{"role": "assistant", "content": [{"type": "text", "text": "Fixed."}]},
                          {"role": "user", "content": "Thanks."}]
    one, two = _openai_from_anthropic(_DS_TURN, "m"), _openai_from_anthropic(turn2, "m")
    assert two["messages"][:len(one["messages"])] == one["messages"] and one["tools"] == two["tools"]
    # Through the classifier, with DeepSeek's real reads (about 200 short of the previous prompt): an
    # appended turn is a hit, a system edit is named.
    rec = Recorder(":memory:")
    def turn(body, prompt, cached):
        rec.record("openai", _openai_from_anthropic(body, "deepseek-flash"), {"id": "r", "model": "deepseek-flash",
                   "usage": {"prompt_tokens": prompt, "completion_tokens": 5,
                             "prompt_tokens_details": {"cached_tokens": cached}}}, session_id="ds")
    long = json.loads(json.dumps(_DS_TURN))
    long["system"][0]["text"] = "You are careful. " * 300
    turn(long, 1500, 0)
    more = json.loads(json.dumps(long))
    more["messages"].append({"role": "assistant", "content": [{"type": "text", "text": "Fixed."}]})
    more["messages"].append({"role": "user", "content": "Thanks."})
    turn(more, 1540, 1280)
    edited = json.loads(json.dumps(more))
    edited["system"][0]["text"] = "You are concise. " * 300
    edited["messages"].append({"role": "user", "content": "And now?"})
    turn(edited, 1560, 0)
    with rec.ledger.reader() as cur:
        causes = [r[0] for r in cur.execute("SELECT cause FROM entries ORDER BY id")]
    assert causes == ["first_write", "none", "system_edit"]


def test_deepseek_text_as_a_string_or_as_blocks_is_one_prompt():
    # A client puts a message in list form while it carries the moving cache marker, then sends it as a
    # string again; Anthropic reads both as one text block, and so must the comparison (review finding).
    from prefixwise.litellm_callback import _openai_from_anthropic
    marked = {"model": "m", "system": [{"type": "text", "text": "You are careful.", "cache_control": {"type": "ephemeral"}}],
              "messages": [{"role": "user", "content": [{"type": "text", "text": "Thanks",
                                                         "cache_control": {"type": "ephemeral"}}]}]}
    plain = {"model": "m", "system": "You are careful.", "messages": [{"role": "user", "content": "Thanks"}]}
    assert _openai_from_anthropic(marked, "m") == _openai_from_anthropic(plain, "m")
    rec = Recorder(":memory:")
    long_sys = "You are careful. " * 300
    def turn(messages, system, prompt, cached):
        rec.record("openai", _openai_from_anthropic({"system": system, "messages": messages}, "deepseek-flash"),
                   {"id": "r", "model": "deepseek-flash", "usage": {"prompt_tokens": prompt, "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": cached}}}, session_id="sl")
    m1 = [{"role": "user", "content": [{"type": "text", "text": "Thanks", "cache_control": {"type": "ephemeral"}}]}]
    m2 = [{"role": "user", "content": "Thanks"}, {"role": "assistant", "content": "Sure."},
          {"role": "user", "content": [{"type": "text", "text": "More", "cache_control": {"type": "ephemeral"}}]}]
    turn(m1, [{"type": "text", "text": long_sys, "cache_control": {"type": "ephemeral"}}], 1485, 0)
    turn(m2, long_sys, 1500, 1280)  # DeepSeek's real read: ~200 short of the previous prompt
    with rec.ledger.reader() as cur:
        causes = [r[0] for r in cur.execute("SELECT cause FROM entries ORDER BY id")]
    assert causes == ["first_write", "none"]


def test_deepseek_a_moving_marker_on_a_tool_result_is_not_a_change():
    # Claude Code-style clients put the marker on the last block, often a tool result, and move it each
    # turn; with list content (or an error) the block must not carry the marker into what is compared.
    from prefixwise.litellm_callback import _openai_from_anthropic
    def result(marked, form):
        content = "r" if form == "str" else [{"type": "text", "text": "r"}]
        b = {"type": "tool_result", "tool_use_id": "t1", "content": content}
        if marked:
            b["cache_control"] = {"type": "ephemeral"}
        return {"model": "m", "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
            {"role": "user", "content": [b]}]}
    forms = [_openai_from_anthropic(result(m, f), "m") for m in (True, False) for f in ("str", "list")]
    assert all(x == forms[0] for x in forms)  # marked or not, string or text blocks: one prompt
    cited = {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "citations": None}]}]}
    assert _openai_from_anthropic(cited, "m") == _openai_from_anthropic(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "m")


def test_deepseek_conversion_keeps_what_would_change_the_prompt():
    from prefixwise.litellm_callback import _openai_from_anthropic
    base = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "t", "description": "d", "strict": True,
                       "input_schema": {"type": "object", "properties": {"cache_control": {"type": "string"}}}}]}
    out = _openai_from_anthropic(base, "m")
    fn = out["tools"][0]["function"]
    assert fn["strict"] is True and "cache_control" in fn["parameters"]["properties"]  # a property, not a marker
    def differs(change):
        other = json.loads(json.dumps(base))
        change(other)
        return _openai_from_anthropic(other, "m") != out
    assert differs(lambda b: b.update(output_format={"type": "json_schema"}))
    assert differs(lambda b: b["messages"].__setitem__(0, {"role": "user", "content": [
        {"type": "text", "text": "hi", "citations": [{"cited_text": "x"}]}]}))
    assert differs(lambda b: b["messages"].append({"role": "assistant", "content": []}))
    a = {"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f1"}}]}]}
    b = json.loads(json.dumps(a))
    b["messages"][0]["content"][0]["source"]["file_id"] = "f2"
    assert _openai_from_anthropic(a, "m") != _openai_from_anthropic(b, "m")
    err = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True}]}]}
    lookalike = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "[error] boom"}]}]}
    assert _openai_from_anthropic(err, "m") != _openai_from_anthropic(lookalike, "m")


def test_anthropics_metadata_user_id_is_the_session_when_nothing_else_names_one():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    user = "user_ab12_account_cd34_session_0f9e"  # Claude Code's: it names the session
    c._record(_messages_kw(sent={"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}]},
                           litellm_params={"custom_llm_provider": "anthropic", "metadata": {"user_id": user}}),
              _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    _, _, _, kw = spy.calls[0]
    assert kw["session_id"] == user and kw["session_is_user"]
    # A chat completion's metadata is LiteLLM's own: a user_id there is not taken as a session.
    c._record(_kwargs(model="gpt-5.6", litellm_params={"custom_llm_provider": "openai", "metadata": {"user_id": "alice"}}),
              _response({"prompt_tokens": 10, "completion_tokens": 1}, "gpt-5.6"), None, None)
    assert spy.calls[1][3]["session_id"] is None


def test_usage_in_anthropics_own_shape_is_read():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"input_tokens": 8, "cache_read_input_tokens": 1708, "cache_creation_input_tokens": 20, "output_tokens": 5}
    c._record(_messages_kw(sent={"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}]}),
              _response(usage), None, None)
    _, _, response, _ = spy.calls[0]
    assert response["usage"] == {"input_tokens": 8, "cache_read_input_tokens": 1708,
                                 "cache_creation_input_tokens": 20, "output_tokens": 5}


def test_a_failed_messages_api_call_lets_its_body_go():
    c = PrefixwiseCallback(recorder=_Spy())
    c.log_pre_api_call("claude-haiku-5-5", [], _messages_kw(sent={"model": "m", "messages": []}))
    c.log_failure_event(_messages_kw(), None, None, None)
    assert not c._stream_bodies and not c._key


def _kept_stream_kw(call, sent=None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    return {**_kw(call, msgs), "stream": True, "additional_args": {"complete_input_dict": sent or {}}}


@pytest.mark.parametrize("hook", ["log_success_event", "async_log_success_event",
                                  "log_failure_event", "async_log_failure_event"])
@pytest.mark.parametrize("kw", [_kept_stream_kw, _messages_kw], ids=["stream", "messages_api"])
def test_no_request_body_is_kept_once_its_call_is_recorded_or_fails(kw, hook):
    """SECURITY.md: the body LiteLLM sent is held until LiteLLM reports the call finished, not after."""
    c = PrefixwiseCallback(recorder=_Spy())
    sent = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "secret prompt text"}]}
    c.log_pre_api_call("gpt-5.6", sent["messages"], kw("c1", sent=sent))
    assert "c1" in c._stream_bodies
    result = getattr(c, hook)(kw("c1"), _resp(1800, 0), None, None)
    if asyncio.iscoroutine(result):
        asyncio.run(result)
    assert not c._stream_bodies and not c._key


def test_kept_bodies_are_capped_in_bytes_oldest_first(monkeypatch):
    """A few huge requests in flight cannot take unbounded memory: past the byte cap the oldest kept
    body is let go, and a body larger than the cap by itself is not kept."""
    import prefixwise.litellm_callback as mod
    body = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "x" * 1000}]}
    monkeypatch.setattr(mod, "STREAM_BODIES_BYTES", 2500)  # room for two of these bodies, not three
    c = PrefixwiseCallback(recorder=_Spy())
    for call in ("b1", "b2", "b3"):
        c.log_pre_api_call("gpt-5.6", body["messages"], _kept_stream_kw(call, sent=body))
    assert list(c._stream_bodies) == ["b2", "b3"]
    huge = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "x" * 3000}]}
    c.log_pre_api_call("gpt-5.6", huge["messages"], _kept_stream_kw("huge", sent=huge))
    assert list(c._stream_bodies) == ["b2", "b3"]
    c.log_failure_event(_kept_stream_kw("b2"), None, None, None)
    for call in ("b4", "b5"):  # the bytes let go are counted as free again
        c.log_pre_api_call("gpt-5.6", body["messages"], _kept_stream_kw(call, sent=body))
    assert list(c._stream_bodies) == ["b4", "b5"]


def test_the_body_byte_cap_comes_from_the_environment():
    # Read in a fresh interpreter: reloading the module here would redefine PrefixwiseCallback, and the
    # instance LiteLLM already holds (old class) would then go unrecognised by other modules' fixtures.
    import os
    import subprocess
    import sys

    import prefixwise.litellm_callback as mod
    assert mod.STREAM_BODIES_BYTES == 256 * 1024 * 1024
    src = os.path.dirname(os.path.dirname(mod.__file__))
    env = {**os.environ, "PREFIXWISE_LITELLM_BODY_BYTES": "1000000",
           "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    read = ("import sys; sys.modules['litellm'] = None; import prefixwise.litellm_callback as m; "
            "print(m.STREAM_BODIES_BYTES)")  # litellm blocked: the constant is all this needs
    out = subprocess.run([sys.executable, "-c", read], env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "1000000", out.stderr


async def _messages(base, session, turns, stream=False, model="anthropic/claude-haiku-5-5"):
    system = [{"type": "text", "text": SYSTEM + "messages api", "cache_control": {"type": "ephemeral"}}]
    msgs = [{"role": "user", "content": "hi"}]
    api_base = base if model.startswith("anthropic/") else base + "/v1"
    for i in range(turns):
        r = await litellm.anthropic.messages.acreate(model=model, max_tokens=20, system=system, messages=msgs,
                                                     api_base=api_base, api_key="sk-test", stream=stream,
                                                     litellm_session_id=session,
                                                     cache_control_injection_points=[{"location": "message", "index": -1}])
        if stream:
            async for _ in r:
                pass
        msgs = msgs + [{"role": "assistant", "content": [{"type": "text", "text": f"ok {i}"}]},
                       {"role": "user", "content": f"go {i}"}]
    await asyncio.sleep(1)  # LiteLLM logs in a background task


@pytest.fixture
def bodies(cb, monkeypatch):
    """The bodies the callback hands the recorder."""
    seen, record = [], cb.recorder.record

    def keep(provider, body, response, **kw):
        seen.append(body)
        return record(provider, body, response, **kw)

    monkeypatch.setattr(cb.recorder, "record", keep)
    return seen


def _marked_last(body):
    content = body["messages"][-1]["content"]
    return isinstance(content, list) and "cache_control" in content[-1]


def test_litellms_messages_api_is_recorded(base, cb, bodies):
    asyncio.run(_messages(base, "msgs", 2))
    out = rows(cb, 2)
    assert [(r[0], r[1], r[4]) for r in out] == [("anthropic", "msgs", "first_write"), ("anthropic", "msgs", "none")]
    assert all(_marked_last(b) for b in bodies)  # the body LiteLLM sent: with the breakpoint it injected
    assert _released(cb)


def test_another_model_through_litellms_messages_api_is_recorded_as_sent(base, cb, bodies):
    asyncio.run(_messages(base, "msgs-chat", 2, model="hosted_vllm/qwen3"))
    out = rows(cb, 2)
    assert [(r[0], r[1], r[4]) for r in out] == [("openai", "msgs-chat", "first_write"), ("openai", "msgs-chat", "none")]
    assert bodies[0]["messages"][0]["role"] == "system"  # the chat completion LiteLLM translated it to
    assert _released(cb)


def test_a_streamed_messages_api_call_is_recorded(base, cb, bodies):
    # LiteLLM's Messages API streams through its proxy package: backoff, and from LiteLLM 1.111 fastapi and
    # orjson too (pass_through_endpoints/success_handler imports the proxy's auth utilities), none of them a
    # dependency of litellm or of `.[dev]`. Importing that module checks the whole chain.
    pytest.importorskip("backoff")
    pytest.importorskip("litellm.proxy.pass_through_endpoints.success_handler")
    asyncio.run(_messages(base, "msgs-stream", 2, stream=True))
    out = rows(cb, 2)
    assert [(r[0], r[1], r[4]) for r in out] == [("anthropic", "msgs-stream", "first_write"),
                                                 ("anthropic", "msgs-stream", "none")]
    assert all(_marked_last(b) for b in bodies)
    assert _released(cb)


def _stitched_causes(developer: bool):
    """Prefixwise's own path: a Responses turn opened by a developer item, then one continuing it."""
    rec = Recorder(":memory:")
    opening = [{"type": "message", "role": "developer", "content": "Sandbox: read-only. " * 50}] if developer else []
    first = {"model": "gpt-5.6", "instructions": "You are a coding agent. " * 100,
             "input": opening + [{"type": "message", "role": "user", "content": "fix it " * 300}]}
    rec.record("openai", first, {"id": "resp_1", "model": "gpt-5.6", "usage": {
        "input_tokens": 3000, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 0}}},
        api="responses", session_id="st")
    nxt = {"model": "gpt-5.6", "instructions": first["instructions"], "previous_response_id": "resp_1",
           "input": [{"type": "message", "role": "user", "content": "go on"}]}
    rec.record("openai", nxt, {"id": "resp_2", "model": "gpt-5.6", "usage": {
        "input_tokens": 3010, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 0}}},
        api="responses", session_id="st")
    with rec.ledger.reader() as cur:
        return [r[0] for r in cur.execute("SELECT cause FROM entries ORDER BY id")]


def test_a_continued_responses_turn_keeps_the_developer_items_its_input_opened_with():
    with_dev, without = _stitched_causes(True), _stitched_causes(False)
    assert with_dev == without and "system_edit" not in with_dev


def test_claude_in_anthropics_format_is_classified_as_sent_whatever_the_route():
    # A /v1/messages passthrough deployment: Anthropic's body, though LiteLLM has no native config for it.
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    sent = {"model": "claude-sonnet-4-5", "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]},
                         {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]}
    c._record(_messages_kw(sent=sent, model="claude-sonnet-4-5", litellm_params={"custom_llm_provider": "openai", "metadata": {}}),
              _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    assert spy.calls[0][:2] == ("anthropic", sent)


def test_openrouter_claude_keeps_its_parameters_its_name_and_its_one_hour_writes():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    sent = {**_OPENROUTER, "thinking": {"type": "enabled", "budget_tokens": 1024}, "tool_choice": "auto",
            "messages": [{**m, "content": [{**b, "cache_control": {"type": "ephemeral", "ttl": "1h"}} for b in m["content"]]}
                         if isinstance(m.get("content"), list) else m for m in _OPENROUTER["messages"]]}
    usage = {"prompt_tokens": 10, "completion_tokens": 1,
             "prompt_tokens_details": {"cached_tokens": 4, "cache_creation_tokens": 6}}
    c._record(_messages_kw(sent=sent, model="anthropic/claude-sonnet-4.5", system=None,
                           litellm_params={"custom_llm_provider": "openrouter", "metadata": {}}),
              _response(usage, "anthropic/claude-sonnet-4.5"), None, None)
    _, body, response, _ = spy.calls[0]
    assert body["thinking"] == sent["thinking"] and body["tool_choice"] == "auto"
    assert body["model"] == "claude-sonnet-4-5" and response["model"] == "claude-sonnet-4-5"
    assert response["usage"]["cache_creation"] == {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6}


def test_the_converse_body_keeps_reasoning_system_tools_and_every_breakpoint():
    from prefixwise.litellm_callback import _anthropic_from_converse
    body = _anthropic_from_converse({
        "messages": [{"role": "user", "content": [{"text": "a"}]},
                     {"role": "assistant", "content": [{"cachePoint": {"type": "default"}},
                                                       {"reasoningContent": {"reasoningText": {"text": "t", "signature": "s"}}},
                                                       {"reasoningContent": {"redactedContent": "eA=="}}, {"text": "x"}]}],
        "toolConfig": {"tools": [{"toolSpec": {"name": "a", "inputSchema": {"json": {}}}}, {"systemTool": {"name": "web"}},
                                 {"cachePoint": {"type": "default", "ttl": "1h"}}]},
        "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 2048}}}, "claude-sonnet-4-5")
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}  # a cachePoint opening the next message
    assert [b["type"] for b in body["messages"][1]["content"]] == ["thinking", "redacted_thinking", "text"]
    assert body["messages"][1]["content"][0] == {"type": "thinking", "thinking": "t", "signature": "s"}
    assert body["tools"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}  # on the system tool before it
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}


def test_another_model_in_converse_or_anthropics_format_is_not_recorded():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
    c._record(_messages_kw(sent=_CONVERSE, model="converse/amazon.nova-pro-v1:0",
                           litellm_params={"custom_llm_provider": "bedrock", "metadata": {}}), _response(usage, "nova"), None, None)
    anthropic_body = {"model": "glm-4.6", "system": "s", "messages": [{"role": "user", "content": "hi"}]}
    c._record(_messages_kw(sent=anthropic_body, model="glm-4.6", litellm_params={"custom_llm_provider": "openai", "metadata": {}}),
              _response(usage, "glm-4.6"), None, None)
    assert spy.calls == []


def test_claude_codes_metadata_names_the_conversation_and_its_device_and_account_ids_are_dropped():
    """Claude Code sends metadata.user_id as JSON (device_id, account_uuid, session_id). With no
    litellm_session_id (the SDK route), the callback keys on session_id alone, as a conversation."""
    import json as _json
    uid = _json.dumps({"device_id": "dev-abc123", "account_uuid": "acct-9f8e", "session_id": "sess-42"})
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    sent = {"model": "claude-haiku-5-5", "max_tokens": 50, "system": [{"type": "text", "text": "s"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi",
                                                      "cache_control": {"type": "ephemeral"}}]}],
            "metadata": {"user_id": uid}}
    params = {"custom_llm_provider": "anthropic", "metadata": {"user_id": uid}}
    usage = {"prompt_tokens": 1716, "completion_tokens": 5, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0}
    c.log_pre_api_call("claude-haiku-5-5", [], _messages_kw(sent=sent, litellm_params=params))
    c.log_success_event(_messages_kw(litellm_params=params), _response(usage), None, None)
    _, _, _, kw = spy.calls[0]
    assert kw["session_id"] == "sess-42" and kw["session_is_user"] is False
    plain = {"custom_llm_provider": "anthropic", "metadata": {"user_id": "person-1"}}
    c.log_pre_api_call("claude-haiku-5-5", [], _messages_kw(call="m2", sent=sent, litellm_params=plain))
    c.log_success_event(_messages_kw(call="m2", litellm_params=plain), _response(usage), None, None)
    _, _, _, kw = spy.calls[1]
    assert kw["session_id"] == "person-1" and kw["session_is_user"] is True


# -- Gemini (#173, step 3) -----------------------------------------------------------------------------------------
# LiteLLM's gemini/ (Google AI Studio) and vertex_ai/ Gemini models, sent to a local server that answers with the
# REST shapes of Google's reference (tests/test_gemini_proxy.py's helpers, which cite it): the body LiteLLM sent
# (complete_input_dict) and its usage mapping are LiteLLM's own. Vertex AI's Google token is a dummy (LiteLLM's
# token fetch is replaced); nothing reaches Google.

GEMINI = "gemini-4-neon"  # implicit caching; minimum 4,096 tokens; 1.1x off Vertex AI's global endpoint
# For the explicit caches LiteLLM makes from cache_control (cachedContents): from 1.113.0 LiteLLM makes them only for
# models its catalog says take them (supports_explicit_context_caching), and not for Gemini 4, which "caches
# implicitly and rejects cachedContents" (litellm/llms/vertex_ai/context_caching); it then sends the request as
# it is. A model that takes them, priced today and with a minimum of 1,024 tokens (GSYSTEM is under the 4,096 of
# Gemini 3.6 and 3.8 Flash), keeps these tests about the explicit cache on any LiteLLM.
GEMINI_EXPLICIT = "gemini-3.5-flash-lite"
GSYSTEM = "You are a careful coding agent working in a large repository. " * 120
GKEY = "dummy-gemini-key-not-a-secret"
COUNTS = ("promptTokenCount", "cachedContentTokenCount", "candidatesTokenCount", "thoughtsTokenCount",
          "toolUsePromptTokenCount", "totalTokenCount")


class _Google:
    """Google AI Studio's and Vertex AI's generateContent and streamGenerateContent (alt=sse), cachedContents,
    and on Vertex AI the paths LiteLLM sends Claude (rawPredict) and Model-as-a-Service models (an OpenAI-
    compatible chat/completions) to. `script`: the usageMetadata of the next generateContent answers (else
    `default`); `answer`: the modelVersion they name (None: the path's model); `stream_usage`: False for a
    stream that carries none; `hops`: how many answers end with finishReason CONTINUATION first (long decode);
    `grounding`: the groundingMetadata of the answer's candidate (its last chunk's, streamed); `tier`: the
    x-gemini-service-tier header it answers with; `chunker`: the chunks of a stream, from (model, usage); `rid`:
    False for answers without a responseId."""

    def __init__(self):
        self.requests, self.script, self.answer, self.cache_tokens = [], [], None, 0
        self.default, self.stream_usage, self.hops, self.grounding, self.tier = gmeta(8_000), True, 0, None, None
        self.chunker, self.rid = None, True
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if outer.tier:
                    self.send_header("x-gemini-service-tier", outer.tier)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.requests.append(("GET", self.path, None))
                self.send({"cachedContents": []})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else None
                outer.requests.append(("POST", self.path, body))
                path = self.path.partition("?")[0]
                if path.endswith("cachedContents"):  # cachedContents.create
                    return self.send({"name": "cachedContents/c-1", "model": body.get("model"),
                                      "usageMetadata": {"totalTokenCount": outer.cache_tokens}})
                if path.endswith(":rawPredict"):  # Claude on Vertex AI
                    return self.send({"id": "msg_v1", "type": "message", "role": "assistant", "model": "claude",
                                      "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                      "usage": {"input_tokens": 50, "cache_read_input_tokens": 0,
                                                "cache_creation_input_tokens": 2_500, "output_tokens": 5}})
                if path.endswith("/chat/completions"):  # a Model-as-a-Service model on Vertex AI
                    return self.send({"id": "chatcmpl-v1", "object": "chat.completion", "created": 0,
                                      "model": body.get("model"), "choices": [
                                          {"index": 0, "message": {"role": "assistant", "content": "ok"},
                                           "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 3_000, "completion_tokens": 5, "total_tokens": 3_005}})
                found = gemini_route(path)
                assert found is not None, path
                model = found["model"] if outer.answer is None else outer.answer
                meta = outer.script.pop(0) if outer.script else outer.default
                hop = outer.hops > 0  # an answer cut off where it can be continued
                outer.hops -= hop
                if not found["stream"]:
                    out = g_reply(model, meta, text="Part one. " if hop else "Yes, take an umbrella.",
                                  finish="CONTINUATION" if hop else "STOP")
                    if hop:
                        out["candidates"][0]["continuationToken"] = "continue-1"
                    if outer.grounding:
                        out["candidates"][0]["groundingMetadata"] = outer.grounding
                    if not outer.rid:
                        out.pop("responseId")
                    return self.send(out)
                events = (outer.chunker or g_chunks)(model, meta)
                if hop:
                    events[-1]["candidates"][0].update(finishReason="CONTINUATION", continuationToken="continue-1")
                if outer.grounding and outer.chunker is None:
                    events[-1]["candidates"][0]["groundingMetadata"] = outer.grounding
                for e in events if not outer.rid else ():
                    e.pop("responseId", None)
                if not outer.stream_usage:
                    for e in events:
                        e.pop("usageMetadata")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if outer.tier:
                    self.send_header("x-gemini-service-tier", outer.tier)
                self.end_headers()
                for line in g_sse(events):
                    self.wfile.write(line)
                    self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def sent(self):
        """The generateContent bodies LiteLLM sent, in order."""
        return [b for m, p, b in self.requests if m == "POST" and "enerateContent" in p]


@pytest.fixture
def google(monkeypatch):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    def token(self, credentials, project_id, *a, **kw):
        return "ya29.dummy-google-token", project_id or "my-project"

    async def token_async(self, credentials, project_id, *a, **kw):
        return token(self, credentials, project_id)
    monkeypatch.setattr(VertexBase, "get_access_token", token)
    monkeypatch.setattr(VertexBase, "get_access_token_async", token_async)
    g = _Google()
    yield g
    g.server.shutdown()


@pytest.fixture
def recorded(cb, monkeypatch):
    """What the callback hands the recorder: (provider, body, response, keyword arguments) per call."""
    seen, record = [], cb.recorder.record

    def keep(provider, body, response, **kw):
        seen.append((provider, body, response, kw))
        return record(provider, body, response, **kw)

    monkeypatch.setattr(cb.recorder, "record", keep)
    cb._warned_gemini = set()
    return seen


def grows(cb, n, timeout=10.0):
    """The ledger's rows (once there are n), with what a Gemini row is judged and priced by."""
    deadline = time.monotonic() + timeout
    while True:
        with cb.recorder.ledger.reader() as c:
            out = c.execute("SELECT provider, api, model, session_id, cause, prompt_tokens, cached_tokens, "
                            "completion_tokens, cost, stream FROM entries ORDER BY id").fetchall()
        if len(out) >= n or time.monotonic() > deadline:
            return out
        time.sleep(0.05)


def gconv(turns: int, system: str = GSYSTEM) -> list:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "What changed in the parser?"}]
    for i in range(turns - 1):
        msgs += [{"role": "assistant", "content": f"Answer {i}."}, {"role": "user", "content": f"And then {i}?"}]
    return msgs


def gcall(google, model, messages, stream=False, asynchronous=False, **kw):
    """One LiteLLM call to the fake Google, read to its end (a stream too)."""
    if model.startswith("gemini/"):
        kw = {"api_base": google.url + "/v1beta", "api_key": GKEY, **kw}
    else:
        kw = {"api_base": google.url, "vertex_project": "my-project", **kw}

    async def go():
        r = await litellm.acompletion(model=model, messages=messages, stream=stream, **kw)
        if stream:
            [c async for c in r]
        await asyncio.sleep(0.5)  # LiteLLM logs in a background task
        return r
    if asynchronous:
        return asyncio.run(go())
    r = litellm.completion(model=model, messages=messages, stream=stream, **kw)
    return list(r) if stream else r


def gmeta(prompt, cached=0, out=40, thoughts=0, tool_use=0):
    """A usageMetadata as Google sends it (tests/test_gemini_proxy.py's), with a tools' prompt if asked."""
    meta = g_usage(prompt, cached=cached, out=out, thoughts=thoughts)
    if tool_use:
        meta["toolUsePromptTokenCount"] = tool_use
        meta["totalTokenCount"] += tool_use
    return meta


def test_a_gemini_api_call_is_recorded_by_geminis_rules_from_the_body_litellm_sent(google, cb, recorded):
    metas = [gmeta(8_000), gmeta(8_400, cached=8_000), gmeta(8_800)]
    google.script = list(metas)
    for turns, system in ((1, GSYSTEM), (2, GSYSTEM), (3, "You are terse. " * 300)):
        gcall(google, f"gemini/{GEMINI}", gconv(turns, system), litellm_session_id="g1",
              metadata={"task_id": "t-g", "agent_id": "coder"})
    got = grows(cb, 3)
    assert [r[:5] for r in got] == [("gemini", "generate_content", GEMINI, "g1", "first_write"),
                                    ("gemini", "generate_content", GEMINI, "g1", "none"),
                                    ("gemini", "generate_content", GEMINI, "g1", "system_edit")]
    assert [r[5:7] for r in got] == [(8_000, 0), (8_400, 8_000), (8_800, 0)]
    for row, meta in zip(got, metas):  # the Gemini API's own rates: it has no location
        assert row[8] == pytest.approx(PRICES.request_cost(GEMINI, "gemini", meta)) and row[8] > 0
    for (provider, body, response, kw), sent, meta in zip(recorded, google.sent(), metas):
        assert provider == "gemini" and body == {**sent, "model": GEMINI}  # as sent, with the model of its URL
        assert response["usageMetadata"] == meta  # Google's own, as LiteLLM received it
        assert (response["modelVersion"], response["responseId"]) == (GEMINI, "mR8vafqLBdW5nvgP2Ka1oAo")
        assert response["candidates"] == [{"index": 0, "finishReason": "STOP"}]  # never the text
        assert (kw["api"], kw["stream"], kw["vertex_location"], kw["genai_provider"]) == (
            "generate_content", False, None, "gcp.gemini")
        assert (kw["session_id"], kw["task_id"], kw["agent_id"]) == ("g1", "t-g", "coder")
        assert kw["latency_ms"] > 0 and kw["ended_at"] <= time.time()
    with cb.recorder.ledger.reader() as c:
        assert set(c.execute("SELECT agent_id, task_id FROM entries")) == {("coder", "t-g")}


def test_thoughts_and_a_tools_prompt_are_counted_as_google_reports_them(google, cb, recorded):
    meta = gmeta(9_000, cached=8_192, out=55, thoughts=20, tool_use=300)
    google.script = [meta]
    r = gcall(google, f"gemini/{GEMINI}", gconv(1), litellm_session_id="g-thoughts")
    # LiteLLM's own usage adds the tools' prompt to prompt_tokens and the thoughts to completion_tokens
    assert (r.usage.prompt_tokens, r.usage.completion_tokens) == (9_300, 75)
    [row] = grows(cb, 1)
    assert row[5:8] == (9_000, 8_192, 75)  # the prompt is promptTokenCount; output, candidates and thoughts
    assert recorded[0][2]["usageMetadata"] == meta
    assert row[8] == pytest.approx(PRICES.request_cost(GEMINI, "gemini", meta))  # the tools' prompt priced too


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_gemini_stream_is_recorded_with_googles_usage(google, cb, recorded, asynchronous):
    metas = [gmeta(8_000), gmeta(8_400, cached=8_000, out=55, thoughts=20, tool_use=300)]
    google.script = list(metas)
    session = f"gs{asynchronous}"
    gcall(google, f"gemini/{GEMINI}", gconv(1), litellm_session_id=session)
    gcall(google, f"gemini/{GEMINI}", gconv(2), stream=True, asynchronous=asynchronous, litellm_session_id=session)
    got = grows(cb, 2)
    assert [(r[4], r[9]) for r in got] == [("first_write", 0), ("none", 1)]
    assert got[1][5:8] == (8_400, 8_000, 75)
    _, body, response, kw = recorded[1]
    assert body == {**google.sent()[1], "model": GEMINI} and kw["stream"] is True
    assert {k: response["usageMetadata"].get(k) for k in COUNTS} == {k: metas[1].get(k) for k in COUNTS}
    assert (response["modelVersion"], response["responseId"]) == (GEMINI, "mR8vafqLBdW5nvgP2Ka1oAo")
    assert got[1][8] == pytest.approx(PRICES.request_cost(GEMINI, "gemini", metas[1]))
    assert _released(cb)


SEARCH = {"webSearchQueries": ["weather in paris"], "groundingChunks": [{"web": {"uri": "https://example.com"}}]}
MAPS = {"groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "title": "Cafe"}}]}
SEARCH_TOOL = [{"googleSearch": {}}]


@pytest.mark.parametrize("grounding", ["search", "maps"])
def test_a_grounded_answer_not_streamed_keeps_its_tools_prompt_apart(google, cb, recorded, grounding):
    """Grounded with Google Search or Maps, LiteLLM leaves toolUsePromptTokenCount out of prompt_tokens (Google bills
    the grounding apart); otherwise it adds it. A call not streamed is recorded from Google's own response."""
    google.grounding = SEARCH if grounding == "search" else MAPS
    meta = gmeta(9_000, cached=8_192, out=55, tool_use=300)
    google.script = [meta]
    r = gcall(google, f"gemini/{GEMINI}", gconv(1), tools=SEARCH_TOOL, litellm_session_id=f"g-grounded-{grounding}")
    assert r.usage.prompt_tokens == 9_000  # LiteLLM's own count leaves the tools' prompt out
    [row] = grows(cb, 1)
    assert row[5:8] == (9_000, 8_192, 55)
    assert recorded[0][2]["usageMetadata"] == meta


def _layout(*chunks, meta_only_last=False, grounding=None):
    """A stream's chunks: (usage, grounding, finishReason) per chunk; with `meta_only_last`, one more chunk with
    the usage and a candidate that carries only its groundingMetadata (no content, no finishReason)."""
    def make(model, meta):
        out = []
        for i, (with_usage, grounded, finish) in enumerate(chunks):
            c = g_reply(model, dict(meta), text=f"Part {i}. ", finish="STOP" if finish else None)
            if not with_usage:
                c.pop("usageMetadata")
            if grounded:
                c["candidates"][0]["groundingMetadata"] = grounding or SEARCH
            out.append(c)
        if meta_only_last:
            out.append({"candidates": [{"index": 0, "groundingMetadata": SEARCH}], "usageMetadata": dict(meta),
                        "modelVersion": model, "responseId": "mR8vafqLBdW5nvgP2Ka1oAo"})
        return out
    return make


LAYOUTS = {  # each a layout seen to make LiteLLM's prompt_tokens 9,000, 9,300 or 8,700 for the same usage
    "grounded_last": _layout((True, False, False), (True, True, True)),  # LiteLLM leaves the 300 out
    "grounded_first": _layout((True, True, False), (True, False, True)),  # adds them
    "grounded_mid_then_usage": _layout((False, False, False), (True, True, True), (True, False, False)),  # adds
    "metadata_only_last": _layout((True, False, True), meta_only_last=True),  # leaves out, counts no grounding
    "maps_grounded_first": _layout((True, True, False), (True, False, True), grounding=MAPS),  # adds
}


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_a_stream_that_may_be_grounded_with_a_tools_prompt_is_not_recorded(google, cb, recorded, capsys, layout):
    """LiteLLM adds toolUsePromptTokenCount to a stream's prompt_tokens or not chunk by chunk, from each chunk's own
    candidates, and nothing in the stream it assembles says which: its prompt is not known, so it is not recorded.
    The same streams with no tools' prompt are exact, and recorded."""
    google.chunker = LAYOUTS[layout]
    google.script = [gmeta(9_000, cached=8_192, out=55, tool_use=300), gmeta(9_000, cached=8_192, out=55)]
    gcall(google, f"gemini/{GEMINI}", gconv(1), stream=True, tools=SEARCH_TOOL, litellm_session_id=f"g-{layout}")
    gcall(google, f"gemini/{GEMINI}", gconv(1), stream=True, tools=SEARCH_TOOL, litellm_session_id=f"g-{layout}-0")
    assert any(t == {"googleSearch": {}} for t in google.sent()[0]["tools"])  # the tool LiteLLM sent
    [row] = grows(cb, 1)
    time.sleep(0.5)
    assert len(grows(cb, 2, timeout=0.5)) == 1 and row[3] == f"g-{layout}-0"
    assert row[5:8] == (9_000, 8_192, 55)
    assert capsys.readouterr().err.count("may have been grounded") == 1


FUNCTION_TOOL = {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}


@pytest.mark.parametrize("tools,sent", [([FUNCTION_TOOL, {"codeExecution": {}}], {"functionDeclarations", "codeExecution"}),
                                        ([{"urlContext": {}}, {"codeExecution": {}}], {"urlContext", "codeExecution"})])
def test_a_stream_with_a_tools_prompt_and_no_tool_that_can_ground_is_recorded(google, cb, recorded, tools, sent):
    """Function declarations, code execution and URL context do not ground with Search or Maps: LiteLLM always adds
    the tools' prompt, and it is taken back out exactly. (LiteLLM drops URL context next to function tools, so
    the two are offered apart.)"""
    meta = gmeta(9_000, cached=8_192, out=55, tool_use=300)
    google.script = [meta]
    gcall(google, f"gemini/{GEMINI}", gconv(1), stream=True, tools=tools, litellm_session_id="g-fn")
    keys = {re.sub(r"_(\w)", lambda m: m.group(1).upper(), k) for t in google.sent()[0]["tools"] for k in t}
    assert keys == sent  # the tools LiteLLM sent
    [row] = grows(cb, 1)
    assert row[5:8] == (9_000, 8_192, 55)
    assert {k: recorded[0][2]["usageMetadata"].get(k) for k in COUNTS} == {k: meta.get(k) for k in COUNTS}


@pytest.mark.parametrize("tool_use", [300, 0])
def test_a_stream_through_an_explicit_cache_with_a_tools_prompt_is_not_recorded(google, cb, recorded, capsys,
                                                                                tool_use):
    """With cache_control, LiteLLM moves the request's tools (here Google Search) into the cache it creates, so the
    request it sends names the cache and carries no tools: a stream that reports a tools' prompt may have been
    grounded, and is left out (grounding on a last chunk with no content made LiteLLM's count 8,700). With no
    tools' prompt, the same stream is exact, and recorded."""
    google.chunker = LAYOUTS["metadata_only_last"]
    google.cache_tokens = 6_000
    google.script = [gmeta(9_000, cached=6_000, out=55, tool_use=tool_use)]
    msgs = [{"role": "system", "content": [{"type": "text", "text": GSYSTEM, "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "What is the weather in Paris?"}]
    gcall(google, f"gemini/{GEMINI_EXPLICIT}", msgs, stream=True, tools=SEARCH_TOOL, litellm_session_id=f"g-cached{tool_use}")
    [sent] = google.sent()
    assert sent.get("cachedContent") and not ({"tools"} & set(sent))  # the tools went into the cache
    if tool_use:
        time.sleep(0.5)
        assert grows(cb, 1, timeout=0.5) == [] and recorded == []
        assert capsys.readouterr().err.count("may have been grounded") == 1
    else:
        [row] = grows(cb, 1)
        assert row[5:8] == (9_000, 6_000, 55)


def test_a_call_not_streamed_rebuilds_a_grounded_tools_prompt_exactly():
    """Not streamed, LiteLLM reads one response for both its grounding and its prompt count, so usage rebuilt from it
    (when Google's own response is not in hand) is exact, grounded or not: it is recorded."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    grounded = {"prompt_tokens": 9_000, "completion_tokens": 55, "total_tokens": 9_055,
                "prompt_tokens_details": {"cached_tokens": 8_192, "tool_use_tokens": 300, "web_search_requests": 1}}
    c.log_success_event(_gkw(sent={"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "tools": SEARCH_TOOL}),
                        _GeminiResponse(grounded), None, None)
    [(_, _, response, kw)] = spy.calls
    assert kw["stream"] is False and response["usageMetadata"]["promptTokenCount"] == 9_000
    assert response["usageMetadata"]["toolUsePromptTokenCount"] == 300


@pytest.mark.parametrize("stream", [False, True])
def test_a_response_without_googles_id_records_none(google, cb, recorded, stream):
    """Without a responseId, LiteLLM makes up an id of its own (chatcmpl-...): it is not Google's."""
    google.rid = False
    gcall(google, f"gemini/{GEMINI}", gconv(1), stream=stream, litellm_session_id=f"g-noid{stream}")
    grows(cb, 1)
    response = recorded[0][2]
    assert "responseId" not in response and response["usageMetadata"]["promptTokenCount"] == 8_000


def test_a_gemini_call_is_priced_as_the_model_that_answered(google, cb, recorded):
    google.answer = "gemini-3.8-flash"  # gemini-2.5-pro, served as another model (Google's deprecations page)
    meta = gmeta(10_000, out=1_000)
    google.script = [meta, meta]
    gcall(google, "gemini/gemini-2.5-pro", gconv(1), stream=True, litellm_session_id="g-served")
    gcall(google, "gemini/gemini-2.5-pro", gconv(1), litellm_session_id="g-served-plain")
    got = grows(cb, 2)
    assert [r[2] for r in got] == ["gemini-2.5-pro"] * 2  # the row keeps the model asked for
    assert PRICES.request_cost("gemini-3.8-flash", "gemini", meta) != PRICES.request_cost("gemini-2.5-pro", "gemini",
                                                                                              meta)
    for row, (_, _, response, _) in zip(got, recorded):
        assert response["modelVersion"] == "gemini-3.8-flash"
        assert row[8] == pytest.approx(PRICES.request_cost("gemini-3.8-flash", "gemini", meta))


def test_a_gemini_stream_without_googles_usage_is_not_recorded(google, cb, recorded, capsys):
    """With no usageMetadata in the stream, LiteLLM 1.108 leaves its usage at 0 and 1.111 counts the prompt
    with its own tokenizer: neither is Google's, and neither is recorded."""
    google.stream_usage = False
    for _ in range(2):
        gcall(google, f"gemini/{GEMINI}", gconv(1), stream=True, litellm_session_id="g-nousage")
    time.sleep(0.5)
    assert grows(cb, 1, timeout=0.5) == [] and recorded == []
    assert capsys.readouterr().err.count("without Google's usage") == 1


@pytest.mark.parametrize("given,env,location,factor,stream", [
    ("global", None, "global", 1.0, False),
    ("us-east5", None, "us-east5", 1.1, False),
    (None, None, "us-central1", 1.1, False),  # LiteLLM's default, named only in the URL it called
    (None, "eu", "eu", 1.1, True),  # VERTEXAI_LOCATION, a multi-region
])
def test_a_vertex_ai_gemini_call_is_priced_in_the_location_litellm_called(google, cb, recorded, monkeypatch,
                                                                          given, env, location, factor, stream):
    if env:
        monkeypatch.setenv("VERTEXAI_LOCATION", env)
    else:
        monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    meta = gmeta(10_000, cached=6_000)
    google.script = [meta]
    kw = {"vertex_location": given} if given else {}
    gcall(google, f"vertex_ai/{GEMINI}", gconv(1), stream=stream, litellm_session_id="v1", **kw)
    [row] = grows(cb, 1)
    assert row[:5] == ("gemini", "generate_content", GEMINI, "v1", "none") and row[9] == int(stream)  # (read most: a hit)
    assert f"/locations/{location}/publishers/google/models/{GEMINI}:" in google.requests[-1][1]
    _, body, _, kw = recorded[0]
    assert (kw["vertex_location"], kw["genai_provider"]) == (location, "gcp.vertex_ai")
    assert body == {**google.sent()[0], "model": GEMINI}
    assert row[8] == pytest.approx(PRICES.request_cost(priced_as(GEMINI, GEMINI, location), "gemini", meta))
    assert row[8] == pytest.approx(PRICES.request_cost(GEMINI, "gemini", meta) * factor)


@pytest.mark.parametrize("stream", [False, True])
def test_an_explicit_cache_litellm_creates_is_judged_from_the_request_that_reads_it(google, cb, recorded, stream):
    """cache_control on a Gemini call: LiteLLM creates a cachedContents (a request of its own, logged before the
    call but never as a success) and sends cachedContent with the contents left. LiteLLM adds the cache's tokens
    to its prompt_tokens; the usage recorded is Google's, which does not count them."""
    google.cache_tokens = 6_000
    meta = gmeta(8_000, cached=6_000)
    google.script = [meta]
    msgs = [{"role": "system", "content": [{"type": "text", "text": GSYSTEM, "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "What changed in the parser?"}]
    gcall(google, f"gemini/{GEMINI_EXPLICIT}", msgs, stream=stream, litellm_session_id=f"g-explicit{stream}")
    creates = [b for m, p, b in google.requests if m == "POST" and p.split("?")[0].endswith("cachedContents")]
    assert len(creates) == 1  # LiteLLM created the cache
    [sent] = google.sent()
    assert sent["cachedContent"] == "cachedContents/c-1"
    assert not {"systemInstruction", "system_instruction"} & set(sent)  # it is in the cache
    time.sleep(0.5)
    [row] = grows(cb, 1)  # the cache's creation is no row of its own
    assert row[4:7] == ("none", 8_000, 6_000)  # (a first request that read 6,000 of 8,000 is a hit)
    _, body, response, _ = recorded[0]
    assert body == {**sent, "model": GEMINI_EXPLICIT}
    assert {k: response["usageMetadata"].get(k) for k in COUNTS} == {k: meta.get(k) for k in COUNTS}
    assert row[8] == pytest.approx(PRICES.request_cost(GEMINI_EXPLICIT, "gemini", meta))


def test_gemma_sent_natively_is_judged_by_geminis_rules(google, cb):
    google.script = [gmeta(8_000), gmeta(8_400)]
    for turns in (1, 2):
        gcall(google, "gemini/gemma-3-27b-it", gconv(turns), litellm_session_id="gemma")
    got = grows(cb, 2)
    assert [(r[0], r[2], r[4]) for r in got] == [("gemini", "gemma-3-27b-it", "unknown")] * 2
    with cb.recorder.ledger.reader() as c:  # no implicit cache, so a read of 0 is no miss (gemini.caches_implicitly)
        assert all("does not cache implicitly" in e for (e,) in c.execute("SELECT evidence FROM entries"))


@pytest.mark.parametrize("stream", [False, True])
def test_a_gemini_answer_litellm_continued_over_several_requests_is_not_recorded(google, cb, recorded, capsys, stream):
    """LiteLLM's long decode: an answer Google ends with finishReason CONTINUATION is continued with its
    continuationToken, and LiteLLM reports the requests' usage summed. That is no one request's: not recorded."""
    google.hops = 1
    google.script = [gmeta(8_000, out=100), gmeta(8_000, out=40)]
    r = gcall(google, f"gemini/{GEMINI}", gconv(1), stream=stream, max_tokens=500, litellm_session_id=f"g-hops{stream}")
    if len(google.sent()) == 1:
        pytest.skip("this LiteLLM does not continue Gemini answers")
    assert google.sent()[1]["continuationToken"] == "continue-1"
    if not stream:
        assert r.usage.prompt_tokens == 16_000  # summed
    time.sleep(0.5)
    assert grows(cb, 1, timeout=0.5) == [] and recorded == []
    assert "several requests" in capsys.readouterr().err


@pytest.mark.parametrize("stream", [False, True])
def test_gemini_through_litellms_messages_api_is_recorded(google, cb, recorded, stream):
    """Claude Code through LiteLLM to a Gemini model: a Messages API call LiteLLM sends on as generateContent."""
    if stream:
        pytest.importorskip("backoff")
        pytest.importorskip("litellm.proxy.pass_through_endpoints.success_handler")
    google.script = [gmeta(8_000), gmeta(8_400, cached=8_000)]
    session = f"g-msgs{stream}"

    async def go():
        msgs = [{"role": "user", "content": "What changed in the parser?"}]
        for i in range(2):
            r = await litellm.anthropic.messages.acreate(
                model=f"gemini/{GEMINI}", max_tokens=50, system=GSYSTEM, messages=msgs, stream=stream,
                api_base=google.url + "/v1beta", api_key=GKEY, litellm_session_id=session)
            if stream:
                async for _ in r:
                    pass
            msgs = msgs + [{"role": "assistant", "content": [{"type": "text", "text": f"ok {i}"}]},
                           {"role": "user", "content": f"go {i}"}]
        await asyncio.sleep(1)
    asyncio.run(go())
    got = grows(cb, 2)
    assert [r[:5] for r in got] == [("gemini", "generate_content", GEMINI, session, "first_write"),
                                    ("gemini", "generate_content", GEMINI, session, "none")]
    assert [r[9] for r in got] == [int(stream)] * 2
    assert [b for _, b, _, _ in recorded] == [{**s, "model": GEMINI} for s in google.sent()]
    assert _released(cb)


def test_claude_and_maas_models_on_vertex_ai_are_recorded_as_before(google, cb, recorded):
    """Not Gemini's body, not Gemini's rules: Claude on Vertex AI (Anthropic's body, by rawPredict) and a
    Model-as-a-Service model (Llama: an OpenAI-compatible chat completion)."""
    gcall(google, "vertex_ai/claude-sonnet-4-5@20250929", gconv(1), vertex_location="us-east5",
          litellm_session_id="v-claude")
    gcall(google, "vertex_ai/meta/llama-4-maverick-17b-128e-instruct-maas", gconv(1), vertex_location="us-east5",
          litellm_session_id="v-llama")
    got = grows(cb, 2)
    assert sorted((r[0], r[3]) for r in got) == [("anthropic", "v-claude"), ("openai", "v-llama")]
    by = {kw["session_id"]: body for _, body, _, kw in recorded}
    assert "anthropic_version" in by["v-claude"] and isinstance(by["v-claude"]["messages"], list)
    assert by["v-llama"]["messages"][0]["role"] == "system"
    assert all("contents" not in body for _, body, _, _ in recorded)


def test_a_gemini_calls_span_is_the_proxys(google, cb, recorded):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from prefixwise.proxy import _spans

    exporter = InMemorySpanExporter()
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        trace.set_tracer_provider(TracerProvider())
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    cb.recorder.proxy.spans = _spans("genai")
    google.answer = "gemini-3.8-flash"
    meta = gmeta(9_000, cached=8_192, out=55, thoughts=20)
    google.script = [meta, meta]
    for stream in (False, True):
        gcall(google, f"vertex_ai/{GEMINI}", gconv(1), stream=stream, litellm_session_id="g-otel",
              max_tokens=256, seed=7)
    grows(cb, 2)
    deadline = time.monotonic() + 5
    while len(exporter.get_finished_spans()) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    plain, streamed = [dict(s.attributes, _name=s.name) for s in exporter.get_finished_spans()]
    exporter.shutdown()
    for span in (plain, streamed):
        assert span["_name"] == f"generate_content {GEMINI}"
        assert span["gen_ai.operation.name"] == "generate_content"
        assert span["gen_ai.provider.name"] == "gcp.vertex_ai"
        assert span["gen_ai.request.model"] == GEMINI and span["gen_ai.response.model"] == "gemini-3.8-flash"
        assert span["gen_ai.response.id"] == "mR8vafqLBdW5nvgP2Ka1oAo"
        assert span["gen_ai.usage.input_tokens"] == 9_000
        assert span["gen_ai.usage.cache_read.input_tokens"] == 8_192
        assert span["gen_ai.usage.output_tokens"] == 75 and span["gen_ai.usage.reasoning.output_tokens"] == 20
        assert (span["gen_ai.request.max_tokens"], span["gen_ai.request.seed"]) == (256, 7)
        assert span["gen_ai.conversation.id"] == "g-otel"
    assert tuple(plain["gen_ai.response.finish_reasons"]) == ("STOP",)  # Google's own, from its response
    assert "gen_ai.request.stream" not in plain and streamed["gen_ai.request.stream"] is True


def _litellm_usage(meta, candidates=None, created=0):
    """LiteLLM's own usage for a Gemini response, as a callback sees it: its usage mapping, and the grounding
    counts it adds (VertexGeminiConfig._calculate_usage and _set_grounding_usage_counters)."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
    candidates = candidates or [{"content": {"role": "model", "parts": []}, "finishReason": "STOP"}]
    usage = VertexGeminiConfig._calculate_usage({"usageMetadata": meta, "candidates": candidates},
                                                cache_creation_tokens=created)
    VertexGeminiConfig._set_grounding_usage_counters(usage, [c["groundingMetadata"] for c in candidates
                                                             if "groundingMetadata" in c])
    return usage.model_dump()


@pytest.mark.parametrize("case", ["plain", "cached", "zero_read", "thoughts_and_tools", "grounded", "maps", "audio",
                                  "image", "created"])
def test_googles_usage_is_rebuilt_exactly_from_litellms(case):
    from prefixwise.litellm_callback import _gemini_usage
    from prefixwise.pricing import breakdown
    meta, candidates, created = gmeta(8_000), None, 0
    if case == "cached":
        meta = gmeta(8_000, cached=6_000)
    elif case == "thoughts_and_tools":
        meta = gmeta(8_000, cached=4_096, out=55, thoughts=20, tool_use=300)
    elif case == "zero_read":  # a read of 0 Google states (it usually leaves a zero out): kept as stated
        meta = gmeta(8_000)
        meta["cachedContentTokenCount"] = 0
    elif case in ("grounded", "maps"):  # Search or Maps grounding: LiteLLM leaves the tools' prompt out
        meta = gmeta(8_000, tool_use=300)
        candidates = [{"content": {"role": "model", "parts": []}, "finishReason": "STOP",
                       "groundingMetadata": SEARCH if case == "grounded" else MAPS}]
    elif case == "image":
        meta = gmeta(8_000, cached=2_000)
        meta["promptTokensDetails"] = [{"modality": "TEXT", "tokenCount": 6_000},
                                       {"modality": "IMAGE", "tokenCount": 2_000}]
        meta["cacheTokensDetails"] = [{"modality": "IMAGE", "tokenCount": 2_000}]
    elif case == "audio":
        meta = gmeta(8_000, cached=2_000)
        meta["promptTokensDetails"] = [{"modality": "TEXT", "tokenCount": 7_000},
                                       {"modality": "AUDIO", "tokenCount": 1_000}]
        meta["cacheTokensDetails"] = [{"modality": "AUDIO", "tokenCount": 500},
                                      {"modality": "TEXT", "tokenCount": 1_500}]
    elif case == "created":  # an explicit cache LiteLLM created for this call: added to its prompt_tokens
        meta, created = gmeta(8_000, cached=6_000), 6_000
    rebuilt = _gemini_usage(_litellm_usage(meta, candidates, created))
    assert {k: rebuilt.get(k) for k in COUNTS} == {k: meta.get(k) for k in COUNTS}
    assert breakdown("gemini", rebuilt) == breakdown("gemini", meta)
    if case == "audio":  # what prices an audio prompt apart: the audio counts, as Google sent them
        assert rebuilt["promptTokensDetails"] == [{"modality": "AUDIO", "tokenCount": 1_000}]
        assert rebuilt["cacheTokensDetails"] == [{"modality": "AUDIO", "tokenCount": 500}]
    if case == "image":
        assert rebuilt["promptTokensDetails"] == rebuilt["cacheTokensDetails"] == [{"modality": "IMAGE",
                                                                                   "tokenCount": 2_000}]
    if case == "zero_read":
        assert rebuilt["cachedContentTokenCount"] == 0
    if case == "maps":
        assert _litellm_usage(meta, candidates)["prompt_tokens_details"]["google_maps_grounding_requests"] == 1


def test_where_googles_total_leaves_the_thoughts_out_the_rebuilt_output_is_the_candidates():
    """Google documents totalTokenCount as prompt + candidates + tool-use prompt + thoughts. A response whose total
    leaves the thoughts out is read by LiteLLM as candidates that include them (is_candidate_token_count_inclusive),
    so a stream's output is then Google's candidatesTokenCount alone, where the proxy and a call not streamed
    count candidates plus thoughts as documented. Which one Google bills there is not known: pinned, not judged."""
    from prefixwise.litellm_callback import _gemini_usage
    from prefixwise.pricing import breakdown
    meta = gmeta(8_000, out=540, thoughts=500)
    meta["totalTokenCount"] = 8_000 + 540  # the thoughts left out of the total
    rebuilt = _gemini_usage(_litellm_usage(meta))
    assert (rebuilt["candidatesTokenCount"], rebuilt["thoughtsTokenCount"]) == (40, 500)
    assert breakdown("gemini", rebuilt).output == 540 and breakdown("gemini", meta).output == 1_040


def test_usage_without_googles_details_is_not_googles():
    from prefixwise.litellm_callback import _gemini_usage
    # details present but no prompt left once LiteLLM's additions are taken out: no usage of Google's
    assert _gemini_usage({"prompt_tokens": 0, "completion_tokens": 3, "prompt_tokens_details": {"text_tokens": 0}}) is None
    assert _gemini_usage({"prompt_tokens": 6_000, "completion_tokens": 3, "cache_creation_input_tokens": 6_000,
                          "prompt_tokens_details": {"cache_creation_tokens": 6_000}}) is None
    assert _gemini_usage({"prompt_tokens": 1_217, "completion_tokens": 3, "total_tokens": 1_220,
                          "prompt_tokens_details": None}) is None  # LiteLLM 1.111's estimate
    assert _gemini_usage({"prompt_tokens": 0, "completion_tokens": 0, "prompt_tokens_details": None}) is None


def test_the_model_and_location_are_read_from_the_url_litellm_called():
    from prefixwise.litellm_callback import _gemini_url
    assert _gemini_url("https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/"
                       "google/models/gemini-2.5-flash:streamGenerateContent?alt=sse") == ("gemini-2.5-flash",
                                                                                         "us-east5")
    assert _gemini_url("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
                       "?key=*****abcd") == ("gemini-2.5-flash", None)
    assert _gemini_url("https://gateway.example/vertex:generateContent") == (None, None)  # an api_base with a path
    assert _gemini_url("https://x/v1/projects/p/locations/us/endpoints/123:generateContent") == (None, None)
    assert _gemini_url(None) == (None, None)


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_served_on_another_tier_than_standard_is_not_priced(google, cb, recorded, stream):
    """Google's x-gemini-service-tier header, as LiteLLM reads it (service_tier): flex and priority have rates of
    their own, which the price table does not hold, so their cost is unknown rather than wrong."""
    google.tier = "flex"
    meta = gmeta(8_000)
    google.script = [meta, meta]
    r = gcall(google, f"gemini/{GEMINI}", gconv(1), stream=stream, litellm_session_id=f"g-flex{stream}")
    [row] = grows(cb, 1)
    if stream and not any(getattr(c, "service_tier", None) == "flex" for c in r):
        pytest.skip("this LiteLLM keeps no service tier on a stream")
    assert recorded[0][2]["usageMetadata"]["serviceTier"] == "flex"
    assert row[5] == 8_000 and row[8] is None
    google.tier = "standard"
    gcall(google, f"gemini/{GEMINI}", gconv(1), stream=stream, litellm_session_id=f"g-std{stream}")
    assert grows(cb, 2)[1][8] == pytest.approx(PRICES.request_cost(GEMINI, "gemini", meta))


class _GeminiResponse:
    """A response object as LiteLLM hands it to a callback: its dump, and its _hidden_params."""

    def __init__(self, usage, model=GEMINI, id="r-litellm", hidden=None):
        self.data, self._hidden_params = {"id": id, "model": model, "usage": usage}, hidden or {}

    def model_dump(self):
        return self.data


def _gkw(call="gm1", stream=False, provider="gemini", url=None, sent=None, original=None, **over):
    sent = sent if sent is not None else {"contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                                          "system_instruction": {"parts": [{"text": GSYSTEM}]}}
    url = url or f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI}:generateContent"
    kw = {"model": GEMINI, "messages": [{"role": "user", "content": "hi"}], "litellm_call_id": call,
          "call_type": "completion", "stream": stream, "additional_args": {"complete_input_dict": sent},
          "litellm_params": {"custom_llm_provider": provider, "metadata": {"session_id": "s"}, "api_base": url},
          "original_response": original}
    kw.update(over)
    return kw


GUSAGE = {"prompt_tokens": 8_000, "completion_tokens": 40, "total_tokens": 8_040,
          "prompt_tokens_details": {"cached_tokens": 6_000, "text_tokens": 2_000}}


def test_a_sync_gemini_stream_takes_the_body_logged_before_it():
    """A sync stream's success callback may carry no body: the one logged before the call stands in."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c.log_pre_api_call(GEMINI, [], _gkw(stream=True))
    c.log_success_event(_gkw(stream=True, additional_args={}),
                        _GeminiResponse(GUSAGE, hidden={"provider_response_model": "gemini-4-neon-001",
                                                        "received_model_id": "rid-9"}), None, None)
    [(provider, body, response, kw)] = spy.calls
    assert provider == "gemini" and body["contents"] and body["model"] == GEMINI and kw["stream"] is True
    assert response == {"usageMetadata": {"promptTokenCount": 8_000, "candidatesTokenCount": 40,
                                          "cachedContentTokenCount": 6_000, "totalTokenCount": 8_040},
                        "modelVersion": "gemini-4-neon-001", "responseId": "rid-9"}
    assert not c._stream_bodies


def test_the_model_is_the_one_in_the_url_and_only_vertex_ai_has_a_location():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    vertex = f"https://x/v1/projects/p/locations/us-east5/publishers/google/models/{GEMINI}:generateContent"
    for call, provider in (("a", "vertex_ai"), ("b", "vertex_ai_beta"), ("c", "gemini")):
        c.log_success_event(_gkw(call=call, provider=provider, url=vertex, model="my-gemini-alias"),
                            _GeminiResponse(GUSAGE), None, None)
    got = [(body["model"], kw["vertex_location"], kw["genai_provider"]) for _, body, _, kw in spy.calls]
    assert got == [(GEMINI, "us-east5", "gcp.vertex_ai"), (GEMINI, "us-east5", "gcp.vertex_ai"),
                   (GEMINI, None, "gcp.gemini")]  # the Gemini API has no location, whatever its URL
    c.log_success_event(_gkw(call="d", provider="vertex_ai", url="https://gw.example/vertex:generateContent"),
                        _GeminiResponse(GUSAGE), None, None)
    assert spy.calls[-1][1]["model"] == GEMINI and spy.calls[-1][3]["vertex_location"] is None  # not named: global


def test_googles_own_response_is_used_only_when_it_is_this_calls():
    """A call not streamed: Google's response as LiteLLM logged it, when its responseId is the one LiteLLM
    returned. Otherwise the usage is rebuilt from LiteLLM's, and the model that answered is not claimed when
    LiteLLM names only the model asked for."""
    meta = gmeta(8_000, cached=6_000)
    raw = json.dumps({"usageMetadata": meta, "modelVersion": "gemini-4-neon-001", "responseId": "r-google",
                      "candidates": [{"content": {"parts": [{"text": "secret answer"}]}, "finishReason": "STOP"}]})
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c.log_success_event(_gkw(call="a", original=raw), _GeminiResponse(GUSAGE, id="r-google"), None, None)
    c.log_success_event(_gkw(call="b", original=raw), _GeminiResponse(GUSAGE, id="r-other"), None, None)
    c.log_success_event(_gkw(call="c", original="not json"),
                        _GeminiResponse(GUSAGE, hidden={"provider_response_model": GEMINI}), None, None)
    anonymous = json.dumps({"usageMetadata": meta, "modelVersion": "gemini-4-neon-001"})
    c.log_success_event(_gkw(call="d", original=anonymous), _GeminiResponse(GUSAGE, id="chatcmpl-x"), None, None)
    own, other, unread, without_id = (response for _, _, response, _ in spy.calls)
    assert without_id == {"usageMetadata": meta, "modelVersion": "gemini-4-neon-001"}  # Google's, with no id to match
    assert own == {"usageMetadata": meta, "modelVersion": "gemini-4-neon-001", "responseId": "r-google",
                   "candidates": [{"finishReason": "STOP"}]}  # never the text
    assert other["usageMetadata"]["promptTokenCount"] == 8_000 and "promptTokensDetails" not in other["usageMetadata"]
    assert "modelVersion" not in unread


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider,model,recorded_as", [
    ("gemini", "gemini-2.5-flash", None), ("vertex_ai", "gemini-2.5-flash", None), ("vertex_ai_beta", "gemma-3-27b-it", None),
    ("vertex_ai", "claude-sonnet-4-5@20250929", "anthropic"),  # not Gemini: as before
])
def test_a_gemini_call_whose_body_litellm_passed_on_to_no_one_is_not_recorded(capsys, stream, provider, model,
                                                                             recorded_as):
    """With no body sent in hand, a Gemini call is not judged by another format's rules (LiteLLM's usage for it
    carries cache_creation_input_tokens, which reads as Claude's)."""
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    usage = {**GUSAGE, "cache_read_input_tokens": None, "cache_creation_input_tokens": None}
    c.log_success_event(_gkw(stream=stream, provider=provider, model=model, additional_args={}),
                        _GeminiResponse(usage, model=model), None, None)
    assert [p for p, *_ in spy.calls] == ([recorded_as] if recorded_as else [])
    if not recorded_as:
        assert "no request body for a Gemini call" in capsys.readouterr().err


def test_a_stream_whose_usage_counts_grounding_and_a_tools_prompt_is_not_recorded_whatever_its_tools():
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    grounded = {**GUSAGE, "prompt_tokens_details": {**GUSAGE["prompt_tokens_details"], "tool_use_tokens": 300,
                                                    "web_search_requests": 1}}
    c.log_success_event(_gkw(stream=True), _GeminiResponse(grounded), None, None)  # (a body with no tools)
    plain = {**GUSAGE, "prompt_tokens_details": {**GUSAGE["prompt_tokens_details"], "web_search_requests": 1}}
    c.log_success_event(_gkw(call="b", stream=True), _GeminiResponse(plain), None, None)  # no tools' prompt: exact
    assert [r["usageMetadata"]["promptTokenCount"] for _, _, r, _ in spy.calls] == [8_000]


def test_each_reason_a_gemini_call_goes_unrecorded_is_warned_of_once(capsys):
    c = PrefixwiseCallback(recorder=_Spy())
    hop = {**GUSAGE, "prompt_tokens_details": {**GUSAGE["prompt_tokens_details"], "initial_prompt_tokens": 8_000}}
    for call in ("a", "b"):
        c.log_success_event(_gkw(call=call), _GeminiResponse(hop), None, None)
        c.log_success_event(_gkw(call=call + "2", additional_args={}), _GeminiResponse(GUSAGE), None, None)
    err = capsys.readouterr().err
    assert err.count("several requests") == 1 and err.count("no request body") == 1


def test_a_re_indented_tool_result_gets_the_whitespace_only_detail(base, cb):
    """#236 through the LiteLLM callback: the same blocks as the proxy, so the same detail."""
    tool_turn = [{"role": "assistant", "content": None, "tool_calls": [
                     {"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": "t1", "content": '{"a": 1}'}]
    head = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "read it"}]
    call(base, "gpt-5.6", head + tool_turn, litellm_session_id="ws")
    edited = [tool_turn[0], {**tool_turn[1], "content": '{\n  "a": 1\n}'}]
    call(base, "gpt-5.6", head + edited + [{"role": "user", "content": "next"}], litellm_session_id="ws")
    rows(cb, 2)
    with cb.recorder.ledger.reader() as c:
        got = c.execute("SELECT cause, detail FROM entries ORDER BY id").fetchall()
    assert got == [("first_write", None), ("tool_result_mutation", "whitespace_only")]


# -- #227: Claude decided by name or body, never by a usage key ---------------------------------------


def _converse_usage(**fields):
    """Usage as LiteLLM builds it: Bedrock Converse always passes cache_creation_input_tokens, None or not."""
    from litellm.types.utils import Usage
    return Usage(prompt_tokens=120, completion_tokens=4, total_tokens=124, **fields).model_dump()


@pytest.mark.parametrize("model", ["bedrock/amazon.nova-pro-v1:0", "bedrock/us.meta.llama3-3-70b-instruct-v1:0",
                                   "bedrock/mistral.mistral-large-2407-v1:0",
                                   "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"])
def test_a_bedrock_model_other_than_claude_is_not_recorded_as_anthropic(model, capsys):
    usage = _converse_usage(cache_creation_input_tokens=None, cache_read_input_tokens=None)
    assert "cache_creation_input_tokens" in usage  # the key LiteLLM always passes on Bedrock Converse
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    for call in ("a", "b"):
        c._record(_kwargs(model=model, litellm_call_id=call, additional_args={"complete_input_dict": _CONVERSE},
                          litellm_params={"custom_llm_provider": "bedrock", "metadata": {}}),
                  _response(usage, model.split("/", 1)[1]), None, None)
    assert spy.calls == []
    assert capsys.readouterr().err.count("a Bedrock model other than Claude") == 1  # warned once


def test_claude_on_bedrock_is_still_anthropic_by_its_name_or_its_body():
    usage = _converse_usage(cache_creation_input_tokens=0, cache_read_input_tokens=100)
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(model="bedrock/us.anthropic.claude-haiku-5-5-v1:0", additional_args={"complete_input_dict": _CONVERSE},
                      litellm_params={"custom_llm_provider": "bedrock", "metadata": {}}),
              _response(usage, "us.anthropic.claude-haiku-5-5-v1:0"), None, None)
    # an inference profile's ARN names no model, but Anthropic's own body (Bedrock's invoke route) does
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"
    invoke = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 10,
              "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    c._record(_kwargs(model=f"bedrock/{arn}", additional_args={"complete_input_dict": invoke},
                      litellm_params={"custom_llm_provider": "bedrock", "metadata": {}}), _response(usage, arn), None, None)
    assert [p for p, *_ in spy.calls] == ["anthropic", "anthropic"]


def test_another_provider_passing_the_key_as_none_is_recorded_as_openai_compatible():
    """The usage key alone no longer makes a call Claude's, on any provider."""
    usage = _converse_usage(cache_creation_input_tokens=None)
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(model="hosted_vllm/Qwen/Qwen3-8B", litellm_params={"custom_llm_provider": "hosted_vllm", "metadata": {}}),
              _response(usage, "Qwen/Qwen3-8B"), None, None)
    assert [p for p, *_ in spy.calls] == ["openai"]


def test_claude_behind_another_gateway_under_an_alias_is_still_anthropic():
    """Review of #268: litellm_proxy/sonnet names no model, but its usage is Claude's, with a write count."""
    usage = _converse_usage(cache_creation_input_tokens=150, cache_read_input_tokens=1000)
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(model="litellm_proxy/sonnet", litellm_params={"custom_llm_provider": "litellm_proxy", "metadata": {}}),
              _response(usage, "sonnet"), None, None)
    assert [p for p, *_ in spy.calls] == ["anthropic"]
    assert spy.calls[0][2]["usage"]["cache_creation_input_tokens"] == 150


def test_an_inference_profile_whose_base_model_is_claude_is_recorded_on_converse():
    """LiteLLM's model_info.base_model, which its docs set for an ARN deployment, names the model."""
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"
    usage = _converse_usage(cache_creation_input_tokens=0, cache_read_input_tokens=100)
    spy = _Spy()
    c = PrefixwiseCallback(recorder=spy)
    c._record(_kwargs(model=f"bedrock/{arn}", additional_args={"complete_input_dict": _CONVERSE},
                      litellm_params={"custom_llm_provider": "bedrock", "metadata": {},
                                      "base_model": "bedrock/us.anthropic.claude-haiku-5-5-v1:0"}),
              _response(usage, arn), None, None)
    c._record(_kwargs(model=f"bedrock/{arn}", litellm_call_id="n", additional_args={"complete_input_dict": _CONVERSE},
                      litellm_params={"custom_llm_provider": "bedrock", "metadata": {}, "base_model": "amazon.nova-pro-v1:0"}),
              _response(usage, arn), None, None)
    assert [p for p, *_ in spy.calls] == ["anthropic"]  # the Nova profile stays unrecorded


# LiteLLM before 1.114 (fixed by BerriAI/litellm#56544, first in 1.114.0rc1): on Vertex AI's Claude through the
# Messages API it sent `messages` ahead of `system` and `tools`, and each follow-up turn wrote the cache again.
_VERTEX_SYSTEM = [{"type": "text", "text": "SYSTEM PROMPT", "cache_control": {"type": "ephemeral"}}]


def _vertex_turns(provider="vertex_ai", call_type="anthropic_messages"):
    """Two turns of one conversation, the second repeating the first's prompt. Made up, not captured: shaped
    like the body LiteLLM 1.113 builds for Vertex AI's Claude (`messages` first, `anthropic_version`, no model;
    VertexAIPartnerModelsAnthropicMessagesConfig before BerriAI/litellm#56544)."""
    first = [{"role": "user", "content": [{"type": "text", "text": "q1"}]}]
    second = first + [{"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
                      {"role": "user", "content": [{"type": "text", "text": "q2"}]}]
    out = []
    for n, messages in enumerate((first, second), 1):
        sent = {"messages": messages, "max_tokens": 50, "system": _VERTEX_SYSTEM,
                "anthropic_version": "vertex-2023-10-16"}
        kw = _messages_kw(call=f"v{n}", sent=sent, call_type=call_type, model="claude-haiku-5-5",
                          messages=messages, system=_VERTEX_SYSTEM,
                          litellm_params={"custom_llm_provider": provider, "metadata": {},
                                          "litellm_session_id": "vertex"})
        out.append(kw)
    return out


def _litellm_is(monkeypatch, version):
    import importlib.metadata
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version if name == "litellm" else real(name))


def _two_turns(c, turns, second_read=0):
    usages = ({"prompt_tokens": 5010, "completion_tokens": 5, "cache_creation_input_tokens": 5000,
               "cache_read_input_tokens": 0},
              {"prompt_tokens": 5030, "completion_tokens": 5, "cache_creation_input_tokens": 5020 - second_read,
               "cache_read_input_tokens": second_read})
    for kw, usage in zip(turns, usages):
        c.log_pre_api_call(kw["model"], kw["messages"], kw)
        c.log_success_event({**kw, "additional_args": {}}, _response(usage), None, None)


def test_old_litellm_on_vertex_claude_messages_says_to_upgrade_litellm(monkeypatch, capsys):
    """An unchanged prompt written again on the next turn, through LiteLLM 1.113 on Vertex AI's Claude by the
    Messages API: the verdict stands, its row's evidence says LiteLLM before 1.114 may have done this and to
    upgrade it, and so does one line on stderr. A turn the classifier did not judge as an unchanged prompt (the
    opening sent again: judged by its own read) gets no note."""
    _litellm_is(monkeypatch, "1.113.2")
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    _two_turns(c, _vertex_turns())
    _two_turns(c, _vertex_turns())  # (once per callback on stderr; on every such row)
    with c.recorder.ledger.reader() as conn:
        got = conn.execute("SELECT cause, evidence FROM entries ORDER BY id").fetchall()
    assert [cause for cause, _ in got] == ["first_write", "routing_miss", "unknown", "routing_miss"]
    noted = ["upgrade LiteLLM (1.114.0rc1 or later)" in evidence for _, evidence in got]
    assert noted == [False, True, False, True]
    assert got[1][1].startswith("inferred: blocks and params equal")  # the classifier's own evidence comes first
    err = capsys.readouterr().err
    assert err.count("LiteLLM before 1.114 wrote the cache again on every turn") == 1
    assert "upgrade LiteLLM" in err


@pytest.mark.parametrize("version, noted", [("1.112.0", True), ("1.113.2", True), ("1.114.0.dev2", True),
                                            ("1.114.0a1", True), ("1.114.0b2", True), ("1.114.0rc1", False),
                                            ("1.114.0rc2", False), ("1.114.0", False), ("1.115.0.dev1", False),
                                            ("2.0.0", False), ("not a version", False)])
def test_the_upgrade_note_names_only_litellm_releases_without_the_fix(monkeypatch, capsys, version, noted):
    """The fix is first in 1.114.0rc1; 1.114.0's dev, alpha and beta releases come before it. A version that
    cannot be read claims nothing."""
    _litellm_is(monkeypatch, version)
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    _two_turns(c, _vertex_turns())
    with c.recorder.ledger.reader() as conn:
        evidence = conn.execute("SELECT evidence FROM entries ORDER BY id").fetchall()[-1][0]
    assert ("upgrade LiteLLM" in capsys.readouterr().err) is noted
    assert ("upgrade LiteLLM" in evidence) is noted


@pytest.mark.parametrize("provider, call_type, read", [("anthropic", "anthropic_messages", 0),
                                                        ("vertex_ai", "completion", 0),
                                                        ("vertex_ai", "anthropic_messages", 5000)])
def test_no_upgrade_note_off_that_route_or_on_a_turn_that_read_its_prompt(monkeypatch, capsys, provider, call_type,
                                                                          read):
    """Anthropic's own API, and Vertex AI by chat completions, were not affected; a turn that read the
    previous prompt was not written again."""
    _litellm_is(monkeypatch, "1.113.2")
    c = PrefixwiseCallback(recorder=Recorder(":memory:"))
    _two_turns(c, _vertex_turns(provider, call_type), second_read=read)
    with c.recorder.ledger.reader() as conn:
        evidence = [r[0] for r in conn.execute("SELECT evidence FROM entries ORDER BY id").fetchall()]
    assert len(evidence) == 2 and not any("upgrade LiteLLM" in e for e in evidence)
    assert "upgrade LiteLLM" not in capsys.readouterr().err


# -- the owner: a LiteLLM proxy's team, organization and project ---------------------------------------------------

KEY_HASH = "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b"  # stands in for the redacted hash


def _proxy_metadata():
    """What a real LiteLLM 1.113.2 proxy put in a call's metadata for a virtual key of a team, an organization and a
    project (tests/fixtures/litellm/proxy_metadata.json, captured 2026-12-11), the redacted key and hash stood in for."""
    import pathlib
    meta = json.loads((pathlib.Path(__file__).parent / "fixtures" / "litellm" / "proxy_metadata.json").read_text())
    return {**meta["metadata"], "user_api_key_hash": KEY_HASH, "user_api_key": "sk-virtual-key-of-alice"}


def _owner_rows(cb, n):
    rows(cb, n)
    with cb.recorder.ledger.reader() as c:
        return [tuple(r) for r in c.execute("SELECT team, org, project FROM entries ORDER BY id")]


def test_a_litellm_proxy_keys_team_and_organization_are_the_rows_owner(base, cb):
    """Through the LiteLLM proxy, a virtual key's team and organization arrive in the call's metadata (here as the
    proxy passes them on: metadata=..., which LiteLLM keeps in litellm_params.metadata). The alias is the label."""
    meta = _proxy_metadata()
    call(base, "openai/gpt-5.6", [{"role": "user", "content": "hi"}], litellm_session_id="s1", metadata=meta)
    assert _owner_rows(cb, 1) == [("ml-platform", "acme-research", "chatbot-v2")]


def test_a_litellm_key_or_its_hash_or_its_alias_is_never_stored(base, cb):
    meta = _proxy_metadata()
    call(base, "openai/gpt-5.6", [{"role": "user", "content": "hi"}], litellm_session_id="s1", metadata=meta)
    rows(cb, 1)
    with cb.recorder.ledger.reader() as c:
        stored = json.dumps([list(r) for r in c.execute("SELECT * FROM entries").fetchall()], default=str)
    for secret in (KEY_HASH, "sk-virtual-key-of-alice", meta["user_api_key_alias"], "sk-test"):
        assert secret not in stored


@pytest.mark.parametrize("where", ["metadata", "litellm_metadata", "kwargs"])
def test_the_owner_is_read_from_each_place_litellm_keeps_metadata(where):
    meta = {"user_api_key_team_alias": "ml-platform", "user_api_key_team_id": "team-1",
            "user_api_key_org_id": "org-1", "user_api_key_project_id": "proj-1"}
    kw = _kwargs()
    if where == "kwargs":
        kw["metadata"] = meta
    else:
        kw["litellm_params"][where] = meta
    spy = _Spy()
    PrefixwiseCallback(recorder=spy)._record(kw, _response({"prompt_tokens": 10, "completion_tokens": 1}), None, None)
    assert spy.calls[0][3]["owner"] == {"team": "ml-platform", "org": "org-1", "project": "proj-1"}


def test_an_alias_that_is_not_a_plain_label_falls_back_to_the_id_and_no_owner_is_none():
    got = []
    for meta in ({"user_api_key_team_alias": "ML Platform", "user_api_key_team_id": "team-1",
                  "user_api_key_org_alias": "Acme Inc.", "user_api_key_org_id": "org-1"},
                 {"user_api_key_team_alias": None, "user_api_key_team_id": None}, {}):
        spy = _Spy()
        kw = _kwargs()
        kw["litellm_params"]["metadata"] = meta
        PrefixwiseCallback(recorder=spy)._record(kw, _response({"prompt_tokens": 10, "completion_tokens": 1}),
                                                 None, None)
        got.append(spy.calls[0][3]["owner"])
    assert got == [{"team": "team-1", "org": "org-1", "project": None}, {"team": None, "org": None, "project": None},
                   {"team": None, "org": None, "project": None}]


def test_the_row_names_litellm_and_its_installed_version_as_its_edge(base, cb):
    from importlib.metadata import version
    call(base, "openai/gpt-5.6", [{"role": "user", "content": "hi"}], litellm_session_id="s1")
    rows(cb, 1)
    with cb.recorder.ledger.reader() as c:
        assert [r[0] for r in c.execute("SELECT edge FROM entries")] == [f"litellm/{version('litellm')}"]
