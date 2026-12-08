"""A first request that read the cache is a hit; avoidable tokens on a provider with no write count are an
upper bound, and the report says so.

Seen live on 2026-12-08 (an OpenAI-compatible API through OpenRouter, nvidia/nemotron-3.5-lightning:free): an
agent that reordered its tools and put the time in its system prompt read 6,336 cached tokens on every turn,
and so did the same agent without those bugs. The reorders were called waste, 2,527 tokens across 4 turns,
"90.6% to 97.7% if fixed"; the run without the bugs showed 91%. And each run's first request read 6,336 of
its 6,848 tokens (a cache warmed by earlier calls) yet was called a first write. The usage numbers below are
that run's; the bodies are its shape (a long system prompt, three tools, tool calls and results), not its text.

That a reorder the cache read past cost nothing on that provider is not decided here: the same evidence (a
read past the change, as long as the previous turn's) comes from a provider that renders tools first when
both tool orders are warm from other sessions, where the reorder does cost the history. Only the run without
the bug told the two apart, and Prefixwise does not have it. So the verdict stands, and the report says that
the tokens it counts are at most what was lost.
"""

from test_classifier_verdicts import Edge, collector

from prefixwise.check import baseline_from_ledger, judge
from prefixwise.findings import findings, render, render_share
from prefixwise.ledger import Ledger, LedgerEntry

MODEL = "nvidia/nemotron-3.5-lightning:free"
H = {"x-prefixwise-session-id": "s"}
GUIDE = "\n".join(f"Rule {i}: functions in module m{i % 17} keep their inputs immutable and return early on an "
                  f"empty batch; tests for it live in tests/test_m{i % 17}.py." for i in range(1, 121))
TOOLS = [{"type": "function", "function": {"name": n, "description": f"{n} tool.",
                                           "parameters": {"type": "object", "properties": {}}}}
         for n in ("read_file", "run_tests", "edit_file")]
SHUFFLED = [TOOLS[2], TOOLS[0], TOOLS[1]]


def body(turn, tools=TOOLS):
    msgs = [{"role": "system", "content": "You are a coding agent.\n" + GUIDE},
            {"role": "user", "content": "Fix the failing test."}]
    for i in range(1, turn):
        msgs += [{"role": "assistant", "content": None, "tool_calls": [
                     {"id": f"c{i}", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"}]
    return {"model": MODEL, "messages": msgs, "tools": tools}


def usage(prompt, cached):
    return {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5,
            "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0}}


def run(turns, headers=H):
    edge, col = Edge(), collector()
    t = 1_800_000_000.0
    for b, prompt, cached in turns:
        col.ingest(edge.record("openai", b, headers, sent=t, done=t + 1, usage=usage(prompt, cached)))
        t += 5
    col.ledger.flush()
    return col.ledger


def causes(ledger):
    with ledger.reader() as c:
        return [tuple(r) for r in c.execute("SELECT cause, evidence, gap_seconds FROM entries ORDER BY id")]


# -- the first request ----------------------------------------------------------------------------


def test_a_first_request_that_read_most_of_its_prompt_from_the_cache_is_a_hit():
    (cause, evidence, gap), = causes(run([(body(1), 6848, 6336)]))
    assert cause == "none" and gap is None
    assert "first request" in evidence and "6,336 of its 6,848" in evidence


def test_a_first_request_that_read_under_half_is_still_the_first_write():
    assert causes(run([(body(1), 6848, 0)]))[0][0] == "first_write"
    assert causes(run([(body(1), 6848, 3000)]))[0][0] == "first_write"


def test_a_declared_fork_that_read_half_is_a_hit_and_one_that_read_little_is_the_fork_boundary():
    fork = {**H, "x-prefixwise-fork-of": "parent"}
    assert causes(run([(body(1), 6848, 6336)], fork))[0][0] == "none"
    assert causes(run([(body(1), 6848, 0)], fork))[0][0] == "fork_boundary"


def test_the_check_gate_does_not_count_a_first_request_hit_as_a_turn_with_a_previous_turn():
    led = run([(body(1), 6848, 6336), (body(2), 6906, 6336), (body(3), 6962, 6336)])
    with led.reader() as c:
        rows = [dict(zip(("cause", "status", "model", "provider", "session_id"), r)) for r in c.execute(
            "SELECT cause, status, model, provider, session_id FROM entries ORDER BY id")]
    assert [r["cause"] for r in rows] == ["none", "none", "none"]
    assert judge(rows, ("tool_reserialize",)).eligible == 2
    base = baseline_from_ledger(led)
    (model,) = base["models"].values()
    assert model["turns_per_month"] / model["eligible_turns_per_month"] == 1.5  # 3 turns, 2 eligible


# -- an upper bound, and the report says so ---------------------------------------------------------


def test_the_live_case_a_tool_reorder_stays_waste_and_the_report_says_its_tokens_are_an_upper_bound():
    led = run([(body(1), 6848, 6336), (body(2, SHUFFLED), 6906, 6336), (body(3), 6962, 6336)])
    assert [c[0] for c in causes(led)] == ["none", "tool_reserialize", "tool_reserialize"]
    f = findings(led)
    assert f["summary"]["avoidable_upper_bound"]["requests"] == 2
    text = render(f)
    assert "Avoidable: at most " in text
    assert "is an upper bound: it assumes the provider would have kept the whole previous prompt" in text
    assert "could take the share served from cache from" in text and " to up to " in text


def test_on_anthropic_with_measured_writes_the_figure_is_not_called_an_upper_bound():
    led = Ledger()
    for i, (cause, avoidable, writes) in enumerate([("first_write", 0, 20_000), ("none", 0, 300),
                                                    ("tool_reserialize", 20_000, 20_400)]):
        led.record(LedgerEntry(session_id="s", agent_id="a", provider="anthropic", model="claude-opus-5-5",
                               cause=cause, legit=False if avoidable else None, prompt_tokens=20_400,
                               cached_tokens=0 if avoidable else 20_000, avoidable_tokens=avoidable,
                               avoidable_cost=0.01 if avoidable else 0.0, cache_write_tokens=writes, cost=0.1),
                   at=1_800_000_000 + i)
    led.flush()
    f = findings(led)
    assert f["summary"]["avoidable_upper_bound"] == {"requests": 0, "tokens": 0}
    text = render(f)
    assert "Avoidable: 20,000 tokens" in text and "upper bound" not in text
    assert "would take the share served from cache" in text


def test_eligibility_is_told_by_the_order_of_the_rows_whatever_they_carry():
    """`check --bodies` builds rows from explain, with no gap: the rule is the rows' order, so it holds there too.
    A second session, and a second model in the same session, each start without a previous turn."""
    rows = [{"session_id": sid, "model": model, "provider": "openai", "cause": cause, "status": 200}
            for sid, model, cause in [("a", "m1", "none"), ("a", "m1", "none"), ("b", "m1", "none"),
                                      ("a", "m2", "none"), ("a", "m2", "tool_reserialize"),
                                      ("a", "m1", "first_write")]]
    rep = judge(rows, ("tool_reserialize",))
    assert rep.eligible == 2  # a/m1's second row and a/m2's second; a later first_write (a new conversation) is not


def upper_bound_ledger(prev_writes):
    """An OpenAI lane: a first turn, a turn that read 4,000 and wrote `prev_writes`, then a waste turn that
    wrote nothing."""
    led = Ledger()
    rows = [("none", 6000, 0, 0, None), ("none", 6000, 4000, 0, prev_writes),
            ("tool_reserialize", 6100, 0, 5000, 0)]
    for i, (cause, prompt, cached, avoidable, writes) in enumerate(rows):
        led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="gpt-6", cause=cause,
                               legit=False if avoidable else None, prompt_tokens=prompt, cached_tokens=cached,
                               avoidable_tokens=avoidable, avoidable_cost=0.001 if avoidable else 0.0,
                               cache_write_tokens=writes, cost=0.01), at=1_800_000_000 + i)
    led.flush()
    return led


def test_the_bound_is_decided_by_the_previous_turn_s_write_count_as_the_cap_is():
    """The collector caps avoidable at what the previous turn left when that turn reported a write
    (ledger.held_for_turn): then the figure is exact. Without one it is an upper bound."""
    assert findings(upper_bound_ledger(1000))["summary"]["avoidable_upper_bound"]["requests"] == 0
    assert findings(upper_bound_ledger(0))["summary"]["avoidable_upper_bound"] == {"requests": 1, "tokens": 5000}
    assert findings(upper_bound_ledger(None))["summary"]["avoidable_upper_bound"]["requests"] == 1


def test_the_share_block_says_at_most_too():
    text = render_share(findings(upper_bound_ledger(0)))
    assert "avoidable: at most 5,000 tokens" in text
    exact = render_share(findings(upper_bound_ledger(1000)))
    assert "avoidable: 5,000 tokens" in exact and "at most" not in exact
