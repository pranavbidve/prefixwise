"""Sub-reasons (prefixwise.details), end to end through the proxy with scripted usage.

Each detail has a positive case and the false-positive scenarios found in review, which
must produce no claim.
"""

import copy

from prefixwise.proxy import PrefixwiseProxy

TOOLS = [{"name": f"t{i}", "description": "d", "input_schema": {"type": "object"}} for i in range(3)]
SYSTEM = [{"type": "text", "text": "You are a careful agent. " * 200}]
MODEL = "claude-haiku-5-5"


def proxy(usages):
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k")
    queue = list(usages)

    def fake(provider, body, request_id, session_id, client_headers, api="chat"):
        rid = ("msg_" if provider == "anthropic" else "chatcmpl-") + request_id[:8]
        return 200, {"id": rid, "usage": queue.pop(0)}
    p._forward = fake
    return p


def a_usage(read=0, write5=0, write1h=0, fresh=200):
    return {"input_tokens": fresh, "output_tokens": 5, "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write5 + write1h,
            "cache_creation": {"ephemeral_5m_input_tokens": write5, "ephemeral_1h_input_tokens": write1h}}


def body(messages, ttl=None, model=MODEL, system_marker=True, last_marker=False):
    cc = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
    sys_ = copy.deepcopy(SYSTEM)
    if system_marker:
        sys_[-1]["cache_control"] = cc
    messages = copy.deepcopy(messages)
    if last_marker:
        last = messages[-1]
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"]}]
        last["content"][-1]["cache_control"] = cc
    return {"model": model, "max_tokens": 64, "tools": TOOLS, "system": sys_, "messages": messages}


def turn(p, b, session="s"):
    return p.handle("anthropic", b, {"x-prefixwise-session-id": session})[1]


def idle(p, seconds, session="s", model=MODEL):
    """Pretend the previous response came `seconds` earlier."""
    lane = p.lane_threads[(session, model)]
    snap, done, facts, rid = lane.threads[lane.latest]
    lane.threads[lane.latest] = (snap, done - seconds, facts, rid)
    facts.done_at -= seconds
    if snap.sent_at:
        snap.sent_at -= seconds  # the cache entry's age counts from when the request was sent
    p.last_seen[session] -= seconds


USER = {"role": "user", "content": "start"}
MORE = [USER, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}]


# -- ttl_shortened -------------------------------------------------------------------

def test_ttl_shortened():
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    turn(p, body([USER], ttl="1h"))
    idle(p, 600)  # within the hour asked for, past the 5 minutes granted
    e = turn(p, body(MORE, ttl="1h"))
    assert e.cause == "ttl_expired" and e.detail == "ttl_shortened" and e.legit
    assert "asked for a 1-hour cache on every breakpoint" in e.evidence and "classifier: routing_miss" in e.evidence


def test_ttl_shortened_false_positives():
    # The hour was granted.
    p = proxy([a_usage(write1h=6000), a_usage(write1h=6100)])
    turn(p, body([USER], ttl="1h"))
    idle(p, 600)
    assert turn(p, body(MORE, ttl="1h")).detail is None
    # The previous request asked for 5 minutes; only this one asks for an hour.
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    turn(p, body([USER]))
    idle(p, 600)
    assert turn(p, body(MORE, ttl="1h")).detail is None
    # Mixed TTLs: a 1-hour system block and a 5-minute tail. The 5-minute write was asked for.
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    mixed = body([USER], ttl="1h")
    mixed["messages"] = [{"role": "user", "content": [{"type": "text", "text": "start",
                                                       "cache_control": {"type": "ephemeral"}}]}]
    turn(p, mixed)
    idle(p, 600)
    assert turn(p, body(MORE, ttl="1h")).detail is None
    # "ttl": "1h" inside a tool input is not a cache setting.
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    tricky = [USER, {"role": "assistant", "content": [{"type": "tool_use", "id": "x", "name": "t0",
                                                        "input": {"ttl": "1h"}}]}]
    turn(p, body(tricky))
    idle(p, 600)
    nxt = tricky + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "r"}]}]
    assert turn(p, body(nxt)).detail is None


# -- lookback_exceeded ---------------------------------------------------------------

def text_blocks(n, marker_last=True):
    out = [{"type": "text", "text": f"output {i}"} for i in range(n)]
    if marker_last:
        out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


GO = {"role": "user", "content": [{"type": "text", "text": "go"}]}
FIRST = [{"role": "user", "content": [{"type": "text", "text": "go", "cache_control": {"type": "ephemeral"}}]}]


def second_turn(blocks):
    return [GO, {"role": "assistant", "content": "working"}, {"role": "user", "content": blocks}]


def lookback_body(messages, model=MODEL):
    return {"model": model, "max_tokens": 64, "tools": TOOLS, "system": SYSTEM, "messages": messages}


def test_lookback_exceeded():
    p = proxy([a_usage(write5=6000), a_usage(write5=6500)])
    turn(p, lookback_body(FIRST))
    e = turn(p, lookback_body(second_turn(text_blocks(30))))
    assert e.cause == "breakpoint_misplaced" and e.detail == "lookback_exceeded" and e.legit is False


def test_lookback_false_positives():
    # A real expiry (1 hour idle) is not a misplaced breakpoint.
    p = proxy([a_usage(write5=6000), a_usage(write5=6500)])
    turn(p, lookback_body(FIRST))
    idle(p, 3600)
    e = turn(p, lookback_body(second_turn(text_blocks(30))))
    assert e.detail is None and e.cause != "breakpoint_misplaced"
    # Parallel tool calls: a run of tool_use (or tool_result) blocks is one position.
    p = proxy([a_usage(write5=6000), a_usage(write5=6500)])
    turn(p, lookback_body(FIRST))
    calls = [{"type": "tool_use", "id": f"c{i}", "name": "t0", "input": {}} for i in range(15)]
    results = [{"type": "tool_result", "tool_use_id": f"c{i}", "content": "r"} for i in range(15)]
    results[-1]["cache_control"] = {"type": "ephemeral"}
    msgs = [GO, {"role": "assistant", "content": calls}, {"role": "user", "content": results}]
    assert turn(p, lookback_body(msgs)).detail is None
    # The conversation was replaced, not extended: the prefix is not "unchanged".
    p = proxy([a_usage(write5=6000), a_usage(write5=6500)])
    turn(p, lookback_body([{"role": "user", "content": [{"type": "text", "text": "title this",
                                                         "cache_control": {"type": "ephemeral"}}]}]))
    assert turn(p, lookback_body(second_turn(text_blocks(30)))).detail != "lookback_exceeded"
    # Nothing was written before (markers stripped upstream): no entry to be out of reach of.
    p = proxy([a_usage(fresh=6000), a_usage(fresh=6500)])
    turn(p, lookback_body(FIRST))
    assert turn(p, lookback_body(second_turn(text_blocks(30)))).detail != "lookback_exceeded"


# -- markers_ignored -----------------------------------------------------------------

def test_markers_ignored():
    p = proxy([a_usage(fresh=9000)])
    e = turn(p, body([USER], system_marker=False, last_marker=True))
    assert e.cause == "first_write" and e.detail == "markers_ignored"


def test_markers_ignored_false_positives():
    p = proxy([a_usage(write5=9000)])  # written: the markers worked
    assert turn(p, body([USER], system_marker=False, last_marker=True)).detail is None
    p = proxy([a_usage(fresh=6000)])  # below 8,192 tokens: may be under a model's minimum
    assert turn(p, body([USER], system_marker=False, last_marker=True)).detail is None
    p = proxy([a_usage(fresh=60000)])  # breakpoint not on the last block: the prefix may be short
    assert turn(p, body(MORE)).detail is None


# -- fan-out and shared prefix -------------------------------------------------------

def test_sent_before_cache_written():
    p = proxy([a_usage(write5=6000), a_usage(write5=6000)])
    ctx_a = p.prepare("anthropic", body([USER]), {"x-prefixwise-session-id": "A"})  # still waiting
    e = turn(p, body([USER]), session="B")
    assert e.cause == "first_write" and e.detail == "sent_before_cache_written"
    p.finalize_safely(ctx_a, 200, {"id": "msg_a", "usage": a_usage(write5=6000)})


def test_fanout_false_positives():
    # Another model in flight: separate cache.
    p = proxy([a_usage(write5=6000)])
    p.prepare("anthropic", body([USER], model="claude-sonnet-5-5"), {"x-prefixwise-session-id": "A"})
    assert turn(p, body([USER]), session="B").detail is None
    # A mid-session miss is not a fan-out first request.
    p = proxy([a_usage(write5=6000), a_usage(fresh=6500)])
    turn(p, body([USER]))
    p.prepare("anthropic", body([USER]), {"x-prefixwise-session-id": "other"})
    assert turn(p, body(MORE)).detail != "sent_before_cache_written"
    # The other request had already started answering.
    p = proxy([a_usage(write5=6000)])
    ctx = p.prepare("anthropic", body([USER]), {"x-prefixwise-session-id": "A"})
    p.response_started(ctx)
    assert turn(p, body([USER]), session="B").detail is None
    # More than a second later: its prefill may be done.
    p = proxy([a_usage(write5=6000)])
    ctx = p.prepare("anthropic", body([USER]), {"x-prefixwise-session-id": "A"})
    p.prefix_inflight[ctx["facts"].prefix_key][ctx["request_id"]] -= 5
    assert turn(p, body([USER]), session="B").detail is None


def test_shared_prefix_not_reused():
    p = proxy([a_usage(write5=6000), a_usage(fresh=6200)])
    turn(p, body([USER]), session="A")  # wrote an entry ending at the system prompt
    e = turn(p, body([USER]), session="C")
    assert e.detail == "shared_prefix_not_reused"


def test_shared_prefix_false_positives():
    # The other session's only breakpoint was at the end of its messages: no entry for tools+system.
    p = proxy([a_usage(write5=6000), a_usage(fresh=6200)])
    turn(p, body([USER], system_marker=False, last_marker=True), session="A")
    assert turn(p, body([USER]), session="C").detail is None
    # It wrote nothing.
    p = proxy([a_usage(fresh=6000), a_usage(fresh=6200)])
    turn(p, body([USER]), session="A")
    assert turn(p, body([USER]), session="C").detail != "shared_prefix_not_reused"
    # Another model.
    p = proxy([a_usage(write5=6000), a_usage(fresh=6200)])
    turn(p, body([USER], model="claude-sonnet-5-5"), session="A")
    assert turn(p, body([USER]), session="C").detail is None


# -- thinking_stripped ---------------------------------------------------------------

THINK = {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "x"},
                                          {"type": "text", "text": "answer"}]}
STRIPPED = {"role": "assistant", "content": [{"type": "text", "text": "answer"}]}
NEXT = {"role": "user", "content": "next"}


def test_thinking_stripped():
    p = proxy([a_usage(write5=6000), a_usage(write5=6500)])
    turn(p, body([USER, THINK, NEXT]))
    e = turn(p, body([USER, STRIPPED, NEXT, {"role": "assistant", "content": "a"},
                      {"role": "user", "content": "more"}]))
    assert e.cause == "history_edit" and e.detail == "thinking_stripped"


def test_thinking_stripped_false_positives():
    # A model that strips earlier thinking itself: removing it is no cause.
    p = proxy([a_usage(write5=6000), a_usage(write5=6500)])
    turn(p, body([USER, THINK, NEXT], model="claude-haiku-4-5"))
    assert turn(p, body([USER, STRIPPED, NEXT], model="claude-haiku-4-5")).detail is None
    # The cache served it.
    p = proxy([a_usage(write5=6000), a_usage(read=6000, write5=500)])
    turn(p, body([USER, THINK, NEXT]))
    assert turn(p, body([USER, STRIPPED, NEXT])).detail is None


# -- cache_key_changed, report, API, leaks -------------------------------------------

def test_openai_cache_key_changed():
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k")
    q = [{"prompt_tokens": 5000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}] * 2
    p._forward = lambda *a, **k: (200, {"id": "chatcmpl-x", "usage": q.pop(0)})
    msgs = [{"role": "system", "content": "Be careful. " * 400}, {"role": "user", "content": "hi"}]
    p.handle("openai", {"model": "gpt-5.6", "messages": msgs, "prompt_cache_key": "a"}, {"x-prefixwise-session-id": "s"})
    _, e = p.handle("openai", {"model": "gpt-5.6", "messages": msgs + [{"role": "assistant", "content": "x"},
                                                                       {"role": "user", "content": "y"}],
                               "prompt_cache_key": "b"}, {"x-prefixwise-session-id": "s"})
    assert e.cause == "routing_miss" and e.detail == "cache_key_changed"


def test_an_ordinary_hit_has_no_detail():
    p = proxy([a_usage(write5=6000), a_usage(read=6000, write5=100)])
    turn(p, body([USER]))
    e = turn(p, body(MORE))
    assert e.cause == "none" and e.detail is None


def test_details_reach_the_report_and_the_api():
    from prefixwise import api, findings
    p = proxy([a_usage(fresh=9000), a_usage(fresh=9000)])
    turn(p, body([USER], system_marker=False, last_marker=True), session="x")
    turn(p, body([USER], system_marker=False, last_marker=True), session="y")
    f = findings.findings(p.ledger)
    first = next(e for e in f["expected"] if e["cause"] == "first_write")
    assert first["details"][0]["detail"] == "markers_ignored" and first["details"][0]["requests"] == 2
    assert "gateway" in findings.render(f)
    status, out = api.get(p, "/api/v1/breakdown", "by=detail")
    assert status == 200 and any(r["detail"] == "markers_ignored" for r in out["rows"])
    status, out = api.get(p, "/api/v1/requests", "detail=markers_ignored")
    assert status == 200 and len(out["requests"]) == 2


def test_a_rejected_stream_body_releases_its_prefix():
    p = proxy([])
    p.handle("anthropic", body([USER]) | {"stream": True}, {"x-prefixwise-session-id": "A"})
    assert all(not flying for flying in p.prefix_inflight.values())


def test_dropping_thinking_on_a_model_that_drops_it_itself_is_no_edit():
    # Haiku 4.5 keeps only the turn in progress: the API strips earlier thinking either way.
    p = proxy([a_usage(write5=6000), a_usage(read=6000, write5=300)])
    turn(p, body([USER, THINK, NEXT], model="claude-haiku-4-5"))
    e = turn(p, body([USER, STRIPPED, NEXT, {"role": "assistant", "content": "a"},
                      {"role": "user", "content": "more"}], model="claude-haiku-4-5"))
    assert e.cause == "none" and e.avoidable_tokens == 0


def test_output_rerendered_names_the_previous_output_a_prompt_only_read_left_behind():
    """Live (E-template, vLLM and SGLang, Qwen3-4B): the read stops at the previous prompt and the
    previous output, 573 tokens, is prefilled again in the form the template renders it."""
    from prefixwise.details import Facts, detail_for
    prev = Facts(provider="openai", model="m", prompt_tokens=403, completion_tokens=573, msgs=["s", "u1"])
    curr = Facts(provider="openai", model="m", prompt_tokens=510, msgs=["s", "u1", "a1", "u2"])
    hit = dict(prompt_tokens=510, cached_tokens=400, engine=True, prompt_served=True)
    new, detail, why = detail_for("none", prev, curr, **hit)
    assert new is None and detail == "output_rerendered" and "573-token output was not reused" in why
    # the output was read back (a template that keeps history as generated): no claim
    assert detail_for("none", prev, curr, prompt_tokens=976 + 107, cached_tokens=960, engine=True,
                      prompt_served=True)[1] is None
    # the read did not cover the previous prompt (an eviction tail, judged a hit by the half rule): no claim
    assert detail_for("none", prev, curr, prompt_tokens=510, cached_tokens=240, engine=True,
                      prompt_served=False)[1] is None
    # a hosted API: its output count includes reasoning it never returns, and it may not cache output
    assert detail_for("none", prev, curr, prompt_tokens=510, cached_tokens=400, engine=False,
                      prompt_served=True)[1] is None
    # too short an output: the rounding of reads could hide a reused one
    short = Facts(provider="openai", model="m", prompt_tokens=403, completion_tokens=60, msgs=["s", "u1"])
    assert detail_for("none", short, curr, **{**hit, "prompt_tokens": 470})[1] is None
    # the earlier messages changed (a different conversation shape): not this detail
    edited = Facts(provider="openai", model="m", prompt_tokens=510, msgs=["s", "u1x", "a1", "u2"])
    assert detail_for("none", prev, edited, **hit)[1] is None
    # a miss is not this detail either
    assert detail_for("evicted", prev, curr, prompt_tokens=510, cached_tokens=0, engine=True)[1] is None


def test_usage_facts_keep_the_turn_token_counts():
    from prefixwise.details import Facts, usage_facts
    f = usage_facts(Facts(provider="openai"), {"prompt_tokens": 510, "completion_tokens": 348,
                                               "prompt_tokens_details": {"cached_tokens": 400}}, 0)
    assert (f.prompt_tokens, f.completion_tokens) == (510, 348)
    g = usage_facts(Facts(provider="anthropic"), a_usage(read=300, fresh=100), 0)
    assert (g.prompt_tokens, g.completion_tokens) == (400, 5)


def test_the_engine_is_scoped_to_the_providers_it_serves():
    """`prefixwise run` behind vLLM with Anthropic traffic going to Anthropic: only the OpenAI
    requests are the engine's."""
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k", engine="vllm")
    assert p.engine_for("openai") == "vllm" and p.engine_for("anthropic") == "vllm"
    p.engine_providers = {"openai"}
    assert p.engine_for("openai") == "vllm" and p.engine_for("anthropic") is None


def test_a_restart_with_a_fresh_timestamp_is_named_on_any_provider():
    """Reddit (Character_Fix_5317): a session restarted with a session-start timestamp in the system
    prompt misses completely with nothing else changed. The restart's first request is `first_write`
    (nothing in this session to reuse), with the detail `volatile_prefix_at_start`: another session
    completed the same prefix moments earlier except for the timestamp."""
    import json as _json
    # OpenAI-compatible (an engine or the hosted API): the other request's prefix is cached implicitly
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k")
    usages = [{"prompt_tokens": 3000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}}] * 4

    def fake(provider, body, request_id, session_id, client_headers, api="chat"):
        return 200, {"id": "chatcmpl-" + request_id[:8], "usage": usages.pop(0)}
    p._forward = fake

    def req(session, stamp, extra=""):
        body = {"model": "gpt-5.6-luna", "tools": TOOLS,
                "messages": [{"role": "system", "content": f"Current time: {stamp}. You are careful.{extra} " * 20},
                             {"role": "user", "content": "hi"}]}
        res, entry = p.handle("openai", body, {"x-prefixwise-session-id": session})
        return res["cause"], entry.detail
    assert req("s1", "2026-11-09 07:15:00") == ("first_write", None)
    cause, detail = req("s2", "2026-11-09 07:15:30")  # the restart, 30 s later, a fresh timestamp
    assert (cause, detail) == ("first_write", "volatile_prefix_at_start")
    with p.ledger.reader() as c:
        ev = c.execute("SELECT evidence FROM entries ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert "except for a date or time in the system prompt" in ev and "set the timestamp once per day" in ev
    # a different wording is a different prompt, not a restart
    assert req("s3", "2026-11-09 07:16:00", " Be brief.")[1] is None
    # the same session again is not a first request
    assert req("s2", "2026-11-09 07:15:30")[1] is None

    # Anthropic: the other session must have written a cache entry for the prefix to be shareable
    q = proxy([a_usage(write5=8_000), a_usage(fresh=8_000), a_usage(fresh=8_000), a_usage(fresh=8_000)])

    def areq(session, stamp, marker=True):
        b = body([{"role": "user", "content": "hi"}], system_marker=marker)
        b["system"][0]["text"] = f"Now: {stamp}. " + b["system"][0]["text"]
        res, entry = q.handle("anthropic", b, {"x-prefixwise-session-id": session})
        return res["cause"], entry.detail
    assert areq("a1", "2026-11-09T07:15:00Z") == ("first_write", None)
    assert areq("a2", "2026-11-09T07:15:30Z") == ("first_write", "volatile_prefix_at_start")
    assert areq("a3", "2026-11-09T07:16:00Z", marker=False) == ("first_write", None)  # a2 wrote no entry
    assert areq("a4", "2026-11-09T07:16:30Z")[1] is None  # nor did a3: nothing was shareable


def test_the_report_prints_the_fix_for_a_restart_miss():
    from prefixwise.findings import findings, render
    p = PrefixwiseProxy(upstream_url="http://unused", api_key="k")
    usages = [{"prompt_tokens": 3000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}}] * 2

    def fake(provider, body, request_id, session_id, client_headers, api="chat"):
        return 200, {"id": "chatcmpl-" + request_id[:8], "usage": usages.pop(0)}
    p._forward = fake
    for session, stamp in (("s1", "07:15:00"), ("s2", "07:15:30")):
        p.handle("openai", {"model": "m", "messages": [{"role": "system", "content": f"Time {stamp}. " * 30},
                                                      {"role": "user", "content": "hi"}]},
                 {"x-prefixwise-session-id": session})
    text = render(findings(p.ledger))
    assert "except for a date, time or id" in text and "Fix: Move the value that changes per session" in text


def test_restart_detail_names_what_differed_and_ignores_what_is_not_volatile():
    """Review scenarios: a per-user id names "an id"; a number names the mixed kind; a changed tool version
    is a catalog change, not this; tools in another key order are the same prefix, not this."""
    def fresh():
        p = PrefixwiseProxy(upstream_url="http://unused", api_key="k")
        usages = [{"prompt_tokens": 3000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}}] * 6

        def fake(provider, body, request_id, session_id, client_headers, api="chat"):
            return 200, {"id": "chatcmpl-" + request_id[:8], "usage": usages.pop(0)}
        p._forward = fake
        return p

    def run(p, session, system, tools):
        body = {"model": "m", "tools": tools, "messages": [{"role": "system", "content": system * 20},
                                                           {"role": "user", "content": "hi"}]}
        res, entry = p.handle("openai", body, {"x-prefixwise-session-id": session})
        with p.ledger.reader() as c:
            ev = c.execute("SELECT evidence FROM entries ORDER BY id DESC LIMIT 1").fetchone()[0]
        return entry.detail, ev

    tool = lambda name: {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    tools = [tool("read_file"), tool("write_file")]
    # a per-user id in the template: another user of the same prompt
    p = fresh()
    run(p, "u1", "User alice42, be careful. ", tools)
    detail, ev = run(p, "u2", "User bob77, be careful. ", tools)
    assert detail == "volatile_prefix_at_start" and "except for an id" in ev and "another user of the same prompt" in ev
    # a number: the mixed wording, no false "id" or "date"
    p = fresh()
    run(p, "n1", "You have 50 credits. ", tools)
    detail, ev = run(p, "n2", "You have 49 credits. ", tools)
    assert detail == "volatile_prefix_at_start" and "volatile values (dates, ids or numbers)" in ev
    # a tool whose name changed version: a different catalog, nothing shareable
    p = fresh()
    run(p, "v1", "Be careful. ", [tool("read_v2")])
    assert run(p, "v2", "Be careful. ", [tool("read_v3")])[0] is None
    # the same tools with keys in another order: the same prefix, not a volatile difference
    p = fresh()
    run(p, "k1", "Be careful. ", [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}])
    assert run(p, "k2", "Be careful. ", [{"function": {"parameters": {"type": "object"}, "name": "a"}, "type": "function"}])[0] is None


def test_restart_detail_on_anthropic_needs_a_write_inside_the_prefix_and_yields_to_an_exact_match():
    """Review scenarios: a write at the last user message only is not a shareable prefix; a session whose
    prompt equals an earlier session's exactly (a third one with a fresh stamp in between) is the exact
    match, shared_prefix_not_reused, not this."""
    q = proxy([a_usage(write5=8_000), a_usage(fresh=8_000), a_usage(write5=8_000), a_usage(fresh=8_000),
               a_usage(fresh=8_000)])

    def areq(session, stamp, system_marker=True, last_marker=False):
        b = body([{"role": "user", "content": "hi"}], system_marker=system_marker, last_marker=last_marker)
        b["system"][0]["text"] = f"Now: {stamp}. " + b["system"][0]["text"]
        res, entry = q.handle("anthropic", b, {"x-prefixwise-session-id": session})
        return entry.detail
    # b1 writes, but only at its last user message: nothing an other session's system prompt could read
    assert areq("b1", "2026-11-09T07:00:00Z", system_marker=False, last_marker=True) is None
    assert areq("b2", "2026-11-09T07:00:30Z") is None
    # a1 writes at the system breakpoint; a2 restarts with a fresh stamp; a3 comes back with a1's exact prompt
    assert areq("a1", "2026-11-09T07:15:00Z") is None
    assert areq("a2", "2026-11-09T07:15:30Z") == "volatile_prefix_at_start"
    assert areq("a3", "2026-11-09T07:15:00Z") == "shared_prefix_not_reused"


# -- async tools: wait_tool_added, wait_outlasted_cache -------------------------------
# The wait tool's entry and a wait call as Anthropic's async tools docs show them (make-tool-calls-async,
# read 2026-12-11): {"type": "wait_20261101", "name": "wait"}; a custom tool named `wait` is not it.

WAIT_TOOL = {"type": "wait_20261101", "name": "wait", "max_wait_seconds": 600}


def with_tools(b, extra):
    return {**b, "tools": TOOLS + extra}


def test_adding_the_wait_tool_partway_says_to_declare_it_on_the_first_request():
    from prefixwise.findings import findings, render
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    turn(p, body([USER]))
    e = turn(p, with_tools(body(MORE), [WAIT_TOOL]))
    assert e.cause == "tool_catalog_change" and e.detail == "wait_tool_added" and e.legit
    text = render(findings(p.ledger))
    assert "the async tools wait tool was added to tools partway through the conversation" in text
    assert "Fix: Declare the wait tool on the first request of the conversation" in text


def test_wait_tool_added_false_positives():
    # A custom tool named `wait` is not the wait tool.
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    turn(p, body([USER]))
    custom = {"name": "wait", "description": "d", "input_schema": {"type": "object"}}
    e = turn(p, with_tools(body(MORE), [custom]))
    assert e.cause == "tool_catalog_change" and e.detail is None
    # The wait tool was there from the first request; another tool was added.
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    turn(p, with_tools(body([USER]), [WAIT_TOOL]))
    extra = {"name": "t9", "description": "d", "input_schema": {"type": "object"}}
    e = turn(p, with_tools(body(MORE), [WAIT_TOOL, extra]))
    assert e.cause == "tool_catalog_change" and e.detail is None


RUN = {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "run_tests", "input": {}}]}
RUNNING = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "status": "running",
                                        "content": "Started job 12. The tests are still running."}]}
WAIT_CALL = {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_02", "name": "wait", "input": {}}]}
ARRIVED = {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "toolu_02", "content": "A result arrived."},
    {"type": "tool_result", "tool_use_id": "toolu_01", "content": "227 passed, 1 failed: test_login"}]}


def async_session(tools, last):
    p = proxy([a_usage(write5=6000), a_usage(write5=6100), a_usage(write5=6200)])
    turn(p, with_tools(body([USER]), tools))
    turn(p, with_tools(body([USER, RUN, RUNNING]), tools))
    idle(p, 600)  # the application held the wait call past the 5-minute cache
    return p, turn(p, with_tools(body([USER, RUN, RUNNING] + last), tools))


def test_a_wait_that_outlasted_the_cache_says_to_keep_it_warm_with_max_tokens_0():
    from prefixwise.findings import findings, render
    p, e = async_session([WAIT_TOOL], [WAIT_CALL, ARRIVED])
    assert e.cause == "ttl_expired" and e.detail == "wait_outlasted_cache" and e.legit
    text = render(findings(p.ledger))
    assert "the cache expired before Claude's wait call (async tools) was answered" in text
    assert ("Fix: To keep the cache during a long wait, send the request that Claude answered with the wait call "
            "again with max_tokens: 0 before the cache expires") in text
    # A pre-warm must use the same thinking setting as the next request, and max_tokens: 0 refuses thinking type
    # "enabled", so that conversation cannot keep its cache this way; the prompt-caching docs' alternative.
    assert 'with thinking type "enabled" cannot keep its cache this way' in text
    assert "use the 1-hour cache" in text


def test_wait_outlasted_cache_false_positives():
    # A custom tool named `wait`: no wait tool declared.
    custom = {"name": "wait", "description": "d", "input_schema": {"type": "object"}}
    _, e = async_session([custom], [WAIT_CALL, ARRIVED])
    assert e.cause == "ttl_expired" and e.detail is None
    # The wait tool is declared, but Claude ended its turn and the late result came on its own: no wait call.
    late = {"role": "user", "content": [ARRIVED["content"][1]]}
    _, e = async_session([WAIT_TOOL], [{"role": "assistant", "content": "The tests are running."}, late])
    assert e.cause == "ttl_expired" and e.detail is None


def test_the_wait_tool_facts_travel_where_an_older_collector_ignores_them():
    import json

    import pytest

    from prefixwise.fingerprint import fingerprint_blocks
    from prefixwise.records import RecordError, TurnRecord

    def record(wait_tool=None):
        rec = TurnRecord(provider="anthropic", api="messages", model=MODEL, session_id="s", agent_id="a",
                         request_id="r", blocks=fingerprint_blocks([("tools", "t"), ("system", "s"), ("user", "u")]))
        rec.facts.wait_tool = wait_tool
        return rec

    for value in ("declared", "answered"):
        d = record(value).to_dict()
        assert "wait_tool" not in d["facts"]  # a collector up to 0.15 refuses a facts key it does not know
        assert d["blocks"][0]["volatile"][-1] == "wait-tool:" + value
        back = TurnRecord.from_dict(json.loads(json.dumps(d)))
        assert back.facts.wait_tool == value
        assert not any(k.startswith("wait-tool:") for b in back.blocks for k in b.volatile)
    assert not any(k.startswith("wait-tool:") for b in record().to_dict()["blocks"] for k in b["volatile"])
    assert TurnRecord.from_dict(record().to_dict()).facts.wait_tool is None
    refused = (
        (record("declared"), lambda d: d["blocks"][0]["volatile"].append("wait-tool:declared")),  # twice
        (record(), lambda d: d["blocks"][1]["volatile"].append("wait-tool:declared")),  # not on the first block
        (record(), lambda d: d["blocks"][0]["volatile"].append("wait-tool:held")))  # not a value it can have
    for rec, spoil in refused:
        d = rec.to_dict()
        spoil(d)
        with pytest.raises(RecordError):
            TurnRecord.from_dict(d)
