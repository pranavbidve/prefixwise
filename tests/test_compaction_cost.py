"""What a history compaction cost: the rebuild overhang and whether the compaction paid back.

A provider rebuilds its cache from the last breakpoint at or before the first changed block, not from the
change itself. With breakpoints only on the system prompt and the last message (LiteLLM's injection
default), shortening one tool result in the middle of a long history rewrites everything after the
system prompt. Each test drives a real proxy whose upstream caches like Anthropic (`AnthropicCache`:
breakpoints, a 20-position lookback, exact read and write counts from its own tokenizer).
"""
import hashlib
import json
import math

import pytest
from test_classifier_verdicts import idle

from prefixwise.findings import findings, render
from prefixwise.ledger import Ledger, LedgerEntry
from prefixwise.proxy import PrefixwiseProxy

HAIKU = "claude-haiku-5-5"
S = {"x-prefixwise-session-id": "s"}
SYS = "You are a coding agent. Follow the repository's conventions and run the tests. " * 120
TOOL_OUT = "".join(f"{i:04d}: def handler(request): return respond(request, status=200)\n" for i in range(60))
COMPACTED = "[tool output cleared: 60 lines]"
LOOKBACK = 20


def _unmarked(value):
    if isinstance(value, dict):
        return {k: _unmarked(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_unmarked(v) for v in value]
    return value


def _marked(value) -> bool:
    if isinstance(value, dict):
        return "cache_control" in value or any(_marked(v) for v in value.values())
    if isinstance(value, list):
        return any(_marked(v) for v in value)
    return False


class AnthropicCache:
    """A scripted upstream that caches as Anthropic documents it: each system block and each message is
    one position; a request reads the longest prefix that ends at a position an earlier request wrote,
    looked up from each breakpoint and up to 19 positions before it; it writes from there to its last
    breakpoint. Tokens are its own count, a quarter of each position's JSON bytes."""

    def __init__(self):
        self.entries: set[str] = set()

    @staticmethod
    def positions(body):
        return list(body["system"]) + list(body["messages"])

    def tokens(self, body) -> list[int]:
        return [len(json.dumps(_unmarked(p))) // 4 for p in self.positions(body)]

    def __call__(self, provider, body, request_id, session_id, client_headers, api="chat", route=None):
        units = self.positions(body)
        tokens = self.tokens(body)
        ends = [sum(tokens[:i + 1]) for i in range(len(tokens))]
        keys = [hashlib.sha256(json.dumps(_unmarked(units[:i + 1])).encode()).hexdigest() for i in range(len(units))]
        marks = [i for i, u in enumerate(units) if _marked(u)]
        read = 0
        for bp in marks:
            hit = next((p for p in range(bp, max(-1, bp - LOOKBACK), -1) if keys[p] in self.entries), None)
            if hit is not None:
                read = max(read, ends[hit])
        last = ends[marks[-1]] if marks else 0
        write = max(0, last - read)
        self.entries.update(keys[i] for i in marks)
        usage = {"input_tokens": ends[-1] - max(read, last), "output_tokens": 5,
                 "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                 "cache_creation": {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0}}
        return 200, {"id": "msg_" + request_id[:8], "usage": usage}


def mark(block: dict) -> dict:
    return {**block, "cache_control": {"type": "ephemeral"}}


def history(rounds: int, compacted: tuple = (), before: int | None = None, nudge: bool = False) -> list[dict]:
    """A coding agent's conversation after `rounds` tool calls, its last block marked (the moving
    breakpoint). `compacted`: the tool results (1-based) shortened to a stub. `before`: also mark the
    tool call just before that tool result, the breakpoint placed before the part that gets compacted.
    `nudge`: the harness sends the same "continue" message after every tool result."""
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Fix the failing test in the handlers."}]}]
    for i in range(1, rounds + 1):
        call = {"type": "tool_use", "id": f"toolu_{i:02d}", "name": "read_file", "input": {"path": f"src/h{i}.py"}}
        result = {"type": "tool_result", "tool_use_id": f"toolu_{i:02d}",
                  "content": COMPACTED if i in compacted else TOOL_OUT}
        msgs += [{"role": "assistant", "content": [mark(call) if i == before else call]},
                 {"role": "user", "content": [result]}]
        if nudge:
            msgs.append({"role": "user", "content": [{"type": "text", "text": "continue"}]})
    msgs[-1] = {**msgs[-1], "content": [mark(msgs[-1]["content"][-1])]}
    return msgs


def body(rounds: int, compacted: tuple = (), before: int | None = None, nudge: bool = False) -> dict:
    return {"model": HAIKU, "max_tokens": 64, "system": [mark({"type": "text", "text": SYS})],
            "messages": history(rounds, compacted, before, nudge)}


def session(before: int | None = None, later: int = 0, compacted: tuple = (3,)):
    """15 rounds, a 16th, then the compaction (of tool result 3) on the 17th round, then `later` rounds."""
    upstream = AnthropicCache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    rows = [proxy.handle("anthropic", body(n, before=before), S)[1] for n in (15, 16)]
    rows += [proxy.handle("anthropic", body(n, compacted=compacted, before=before), S)[1]
             for n in range(17, 18 + later)]
    return proxy, upstream, rows


def payback_turns(upstream, edit, before=None, compacted=(3,)) -> int:
    """The later turns a compaction on round 17 takes to pay back, from the provider's own token counts:
    the history as it was (round 16) and as it is after the compaction, rewritten from where the read
    stopped, against what each later turn no longer reads. Haiku 5.5: a 5-minute write $0.125 and a read
    $0.01 per million tokens."""
    was = upstream.tokens(body(16, before=before))
    now = upstream.tokens(body(17, compacted=compacted, before=before))[:len(was)]
    rebuilt, shrink = sum(now) - edit.cached_tokens, sum(was) - sum(now)
    return math.ceil(rebuilt * (0.125 - 0.01) / (shrink * 0.01))


def test_a_compaction_with_breakpoints_on_the_system_prompt_and_last_message_rewrites_the_history_before_it():
    """Shortening tool result 3 of 17: the cache read stops at the system prompt (the history's last
    entry is more than 20 positions after the change), so the three positions between the system prompt
    and the changed block are written again. That is the rebuild overhang: about the tokens of the first
    message and the first two rounds and a tool call (the provider's own count), give or take the
    estimate of where the changed block starts."""
    _, upstream, (_, _, edit) = session()
    assert edit.cause == "tool_result_mutation"
    tokens = upstream.tokens(body(17, compacted=(3,)))
    assert edit.cached_tokens == tokens[0]  # the read stopped at the system prompt's breakpoint
    overhang = sum(tokens[1:7])  # the opening message, rounds 1 and 2, and tool call 3
    assert edit.rebuild_overhang_tokens == pytest.approx(overhang, rel=0.1)
    assert "rebuild overhang" in edit.evidence


def test_a_compaction_the_client_announces_is_weighed_the_same_way():
    """With the compaction event header the cause is `compaction_rewrite` (legitimate), and the overhang is
    what it is: where the breakpoints sat, not who made the edit."""
    upstream = AnthropicCache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    for n in (15, 16):
        proxy.handle("anthropic", body(n), S)
    edit = proxy.handle("anthropic", body(17, compacted=(3,)), {**S, "x-prefixwise-compaction-event": "1"})[1]
    tokens = upstream.tokens(body(17, compacted=(3,)))
    assert (edit.cause, edit.legit) == ("compaction_rewrite", True)
    assert edit.rebuild_overhang_tokens == pytest.approx(sum(tokens[1:7]), rel=0.1)


def test_a_breakpoint_just_before_the_compacted_part_leaves_almost_no_overhang():
    """The same compaction with a breakpoint kept on tool call 3, the block before the part that gets
    compacted: the read reaches it, and what is written again starts at the change."""
    _, upstream, (_, _, edit) = session(before=3)
    tokens = upstream.tokens(body(17, compacted=(3,), before=3))
    assert edit.cause == "tool_result_mutation" and edit.cached_tokens == sum(tokens[:7])
    assert edit.rebuild_overhang_tokens < 0.05 * sum(tokens[1:7])
    assert "rebuild overhang" not in edit.evidence


def test_the_report_shows_the_overhang_and_the_fix():
    proxy, upstream, (_, _, edit) = session()
    found = findings(proxy.ledger)
    (c,) = found["history_edits"]
    assert (c["session"], c["cause"], c["overhang_tokens"], c["basis"]) == (
        "s", "tool_result_mutation", edit.rebuild_overhang_tokens, "measured")
    text = render(found)
    assert f"{edit.rebuild_overhang_tokens:,}" in text and "Rebuild overhang" in text
    assert "breakpoint just before the part" in text and "after the cache has expired" in text
    assert "cache_control_injection_points" not in text  # (no sign that LiteLLM placed the markers)


def test_on_a_wasteful_edit_the_overhang_is_part_of_the_avoidable_tokens_never_added_to_them():
    """A `tool_result_mutation` is waste: its avoidable tokens are what the previous turn held that this
    turn did not read, and the overhang is a part of them. The report says so and adds nothing."""
    proxy, _, (_, _, edit) = session()
    assert 0 < edit.rebuild_overhang_tokens <= edit.avoidable_tokens
    (c,) = findings(proxy.ledger)["history_edits"]
    assert c["within_avoidable"] is True
    text = render(findings(proxy.ledger))
    assert (f"of the avoidable tokens above, about {edit.rebuild_overhang_tokens:,} were rewritten before the edit "
            "because of breakpoint placement") in text and "not added to them" in text
    assert findings(proxy.ledger)["summary"]["avoidable_tokens"] == edit.avoidable_tokens


def test_the_overhang_never_exceeds_what_the_previous_turn_had_cached():
    """The previous turn's last breakpoint was on tool call 2, so the cache held the history only up to
    there; this turn's breakpoints (system prompt, last message) read the system prompt alone. From the
    read to the change at tool result 3 is about 2,100 tokens, but only what was cached could be rewritten:
    the overhang stays within the avoidable tokens, what was cached and not read."""
    upstream = AnthropicCache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    proxy.handle("anthropic", body(15), S)
    early = body(16, before=2)
    early["messages"][-1] = {**early["messages"][-1],
                             "content": [{k: v for k, v in early["messages"][-1]["content"][-1].items()
                                          if k != "cache_control"}]}
    proxy.handle("anthropic", early, S)
    edit = proxy.handle("anthropic", body(17, compacted=(3,)), S)[1]
    tokens = upstream.tokens(body(17, compacted=(3,)))
    assert edit.cause == "tool_result_mutation" and edit.cached_tokens == tokens[0]
    assert edit.avoidable_tokens == sum(tokens[1:5])  # what was cached after the read: up to tool call 2
    assert edit.rebuild_overhang_tokens <= edit.avoidable_tokens < sum(tokens[1:7])


MANY = tuple(range(3, 16))  # tool results 3 to 15 cleared, the newest kept


@pytest.mark.parametrize("before", [None, 3])
def test_a_compaction_that_frees_more_than_it_rewrites_pays_back_and_a_breakpoint_before_it_pays_back_sooner(before):
    """Clearing 13 tool results saves about 12,600 tokens of reads on every later turn. With breakpoints on
    the system prompt and the last message it rewrites the whole history after the system prompt (about
    3,900 tokens) and pays back after 4 later turns; with a breakpoint kept before the compacted part it
    rewrites about 1,800, and pays back after 2."""
    proxy, upstream, rows = session(before=before, later=8, compacted=MANY)
    (c,) = findings(proxy.ledger)["history_edits"]
    expected = payback_turns(upstream, rows[2], before, MANY)
    assert expected == (4 if before is None else 2)
    assert (c["status"], c["paid_back_after"]) == ("paid back", expected)
    assert c["shrink_tokens"] == pytest.approx(12_584, rel=0.05)
    assert c["premium_usd"] > 0 and c["saving_per_turn_usd"] > 0 and c["break_even_turns"] == expected
    assert f"paid back after {expected} later turns" in render(findings(proxy.ledger))


def expire(proxy, upstream):
    """The session goes idle for 15 minutes: the provider's 5-minute entries are gone."""
    idle(proxy, 900)
    upstream.entries.clear()


def test_a_compaction_that_frees_little_is_pending_until_the_cache_expires_and_then_did_not_pay_back():
    """Clearing one tool result of 17 with breakpoints on the system prompt and the last message rewrites
    about 15,500 tokens to read about 970 fewer a turn: break-even after about 185 later turns. Two later
    turns read from the cache, and the account stays open; once the session's cache expires it is settled."""
    proxy, upstream, rows = session(later=2)
    (c,) = findings(proxy.ledger)["history_edits"]
    assert (c["status"], c["later_turns"], c["paid_back_after"]) == ("pending", 2, None)
    assert c["break_even_turns"] == pytest.approx(payback_turns(upstream, rows[2]), abs=2)
    expire(proxy, upstream)
    assert proxy.handle("anthropic", body(20, compacted=(3,)), S)[1].cause == "ttl_expired"
    (c,) = findings(proxy.ledger)["history_edits"]
    assert (c["status"], c["later_turns"]) == ("not paid back", 2)
    assert "not paid back: 2 later turns read from the cache" in render(findings(proxy.ledger))


def test_a_compaction_made_after_the_cache_expired_is_free():
    """The same compaction sent after a 15-minute idle gap: nothing was left to read, so the rebuild costs
    no premium and every later turn's smaller read is pure saving."""
    upstream = AnthropicCache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    for n in (15, 16):
        proxy.handle("anthropic", body(n), S)
    expire(proxy, upstream)
    edit = proxy.handle("anthropic", body(17, compacted=MANY), S)[1]
    assert (edit.cause, edit.secondary_causes) == ("ttl_expired", "tool_result_mutation")
    assert (edit.rebuild_overhang_tokens, edit.rebuild_tokens, edit.rebuild_cost) == (None, 0, 0.0)
    proxy.handle("anthropic", body(18, compacted=MANY), S)
    (c,) = findings(proxy.ledger)["history_edits"]
    assert (c["status"], c["later_turns"], c["break_even_turns"]) == ("free", 1, 0)
    assert c["shrink_tokens"] == pytest.approx(12_584, rel=0.05)
    assert "free: made after the cache had expired" in render(findings(proxy.ledger))


def row(cause, cached=1000, **kw):
    return LedgerEntry(session_id=kw.pop("session_id", "s"), agent_id="a", provider="anthropic",
                       model=kw.pop("model", HAIKU),
                       cause=cause, prompt_tokens=5000, cached_tokens=cached, avoidable_tokens=0,
                       avoidable_cost=None, cache_ttl_seconds=300.0, **kw)


def test_the_next_edit_settles_the_account_and_only_reads_of_the_cache_on_the_same_model_count():
    """A worked example: rewriting cost $0.0012 once, each later turn saves $0.0005 (break-even after 3).
    Two later turns read from the cache (a turn on another model and one that read nothing do not count),
    then the next compaction rebuilds the cache: settled, not paid back."""
    led = Ledger(":memory:")
    edit = dict(rebuild_overhang_tokens=2000, rebuild_tokens=10_000, rebuild_cost=0.0012,
                compaction_shrink_tokens=50_000, compaction_saving_cost=0.0005, rebuild_basis="measured")
    for at, r in enumerate([row("none"), row("compaction_rewrite", **edit), row("none"),
                            row("none", model="claude-opus-5-5"), row("unknown", cached=0), row("none"),
                            row("compaction_rewrite", **edit)], start=1):
        led.record(r, at=at)
    first, second = findings(led, until=100)["history_edits"]
    assert (first["turn"], first["status"], first["later_turns"], first["break_even_turns"]) == (
        2, "not paid back", 2, 3)
    assert first["saved_usd"] == pytest.approx(0.001)
    assert (second["turn"], second["status"], second["later_turns"]) == (7, "pending", 0)
    assert findings(led, until=1000)["history_edits"][1]["status"] == "not paid back"  # its cache has expired since


class OpenAICache:
    """A scripted upstream that caches as OpenAI documents it: automatically, the longest prefix seen before,
    in whole blocks of 128 tokens (1,024 at least); no cache-write count. Tokens are a quarter of each
    message's JSON bytes, or half for a tool's output when `dense` (code that tokenizes densely)."""

    def __init__(self, dense: bool = False):
        self.seen: list[list[str]] = []
        self.dense = dense

    def __call__(self, provider, body, request_id, session_id, client_headers, api="chat", route=None):
        msgs = [json.dumps(m) for m in body["messages"]]
        tokens = [len(m) // (2 if self.dense and m.startswith('{"role": "tool"') else 4) for m in msgs]
        same = max((next((i for i, (a, b) in enumerate(zip(old, msgs)) if a != b), min(len(old), len(msgs)))
                    for old in self.seen), default=0)
        prefix = sum(tokens[:same])
        cached = prefix // 128 * 128 if prefix >= 1024 else 0
        self.seen.append(msgs)
        usage = {"prompt_tokens": sum(tokens), "completion_tokens": 5,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        return 200, {"id": "chatcmpl-" + request_id[:8], "usage": usage}


def openai_body(rounds: int, compacted: tuple = ()) -> dict:
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": "Fix the failing test in the handlers."}]
    for i in range(1, rounds + 1):
        call = {"id": f"call_{i:02d}", "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/h{i}.py"})}}
        msgs += [{"role": "assistant", "tool_calls": [call]},
                 {"role": "tool", "tool_call_id": f"call_{i:02d}", "content": COMPACTED if i in compacted else TOOL_OUT}]
    return {"model": "gpt-5.6-terra", "messages": msgs}


def test_where_no_breakpoints_are_visible_the_overhang_is_unknown_and_the_rest_an_estimate():
    """OpenAI caches automatically, with no cache_control: where its cache stops is not Prefixwise's to see,
    so the overhang is unknown and no breakpoint fix is printed. The rebuild and the shrink stand, from the
    read count and block sizes; with no cache-write count, what the previous turn held is taken as its whole
    prompt, so the row says `estimate`."""
    upstream = OpenAICache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    for n in (15, 16):
        proxy.handle("openai", openai_body(n), S)
    edit = proxy.handle("openai", openai_body(17, compacted=(3,)), S)[1]
    assert edit.cause == "tool_result_mutation" and edit.rebuild_basis == "estimate"
    assert edit.rebuild_overhang_tokens is None and edit.rebuild_tokens > 0 and edit.compaction_shrink_tokens > 0
    assert "rebuild overhang" not in edit.evidence
    (c,) = findings(proxy.ledger)["history_edits"]
    assert (c["basis"], c["overhang_tokens"], c["fix"]) == ("estimate", None, None)
    labelled = {"overhang_tokens", "rebuild_tokens", "premium_usd", "shrink_tokens", "saving_per_turn_usd",
                "break_even_turns", "later_turns", "saved_usd", "paid_back_after"}
    assert set(c["labels"]) == labelled and labelled <= set(c)  # every figure, and only the figures output
    assert c["labels"]["shrink_tokens"] == "estimate" and c["labels"]["later_turns"] == "measured"
    text = render(findings(proxy.ledger))
    assert "overhang unknown" in text and "cache_control breakpoint" not in text


def test_without_a_read_count_nothing_is_figured():
    """A server that reports no cached-token count: where the rebuild started is not known, so every figure
    is unknown (`rebuild_basis` unknown), and the report says so rather than guess."""
    upstream = OpenAICache()

    def unreported(*a, **k):
        status, payload = upstream(*a, **k)
        payload["usage"].pop("prompt_tokens_details")
        return status, payload

    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = unreported
    for n in (15, 16):
        proxy.handle("openai", openai_body(n), S)
    edit = proxy.handle("openai", openai_body(17, compacted=(3,)), S)[1]
    assert edit.rebuild_basis == "unknown"
    assert (edit.rebuild_overhang_tokens, edit.rebuild_tokens, edit.rebuild_cost) == (None, None, None)
    (c,) = findings(proxy.ledger)["history_edits"]
    assert c["status"] == "unknown"


def test_the_shrink_ends_where_the_previous_prompt_ended_when_its_last_message_comes_again():
    """The harness ends every round with the same "continue" message, so the previous prompt's last block
    is also this request's last. The compacted part ends at the previous prompt's end, not at the new
    round's "continue": the shrink is the provider's count of what clearing 13 results removed."""
    upstream = AnthropicCache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    for n in (15, 16):
        proxy.handle("anthropic", body(n, nudge=True), S)
    edit = proxy.handle("anthropic", body(17, compacted=MANY, nudge=True), S)[1]
    was = upstream.tokens(body(16, nudge=True))
    now = upstream.tokens(body(17, compacted=MANY, nudge=True))[:len(was)]
    assert edit.cause == "tool_result_mutation"
    assert edit.compaction_shrink_tokens == pytest.approx(sum(was) - sum(now), rel=0.05)


EDIT = dict(rebuild_overhang_tokens=2000, rebuild_tokens=10_000, compaction_shrink_tokens=50_000,
            rebuild_basis="measured")


def ledger_of(*rows_at) -> Ledger:
    led = Ledger(":memory:")
    for at, r in rows_at:
        led.record(r, at=at)
    return led


def test_break_even_and_turn_counts_read_as_numbers_and_agree():
    """Worked examples. $0.0005 once against $0.0005 a turn: break-even after 1 later turn, paid back after
    1 later turn. No premium at all (not an expiry: the read reached the change): paid back at once, before
    any later turn. A saving too small to price ($0 a turn) never breaks even: no number is made up."""
    led = ledger_of((1, row("tool_result_mutation", **EDIT, rebuild_cost=0.0005, compaction_saving_cost=0.0005)),
                    (2, row("none")),
                    (3, row("tool_result_mutation", session_id="t", **EDIT, rebuild_cost=0.0,
                            compaction_saving_cost=0.0005)),
                    (4, row("tool_result_mutation", session_id="u", **EDIT, rebuild_cost=0.0005,
                            compaction_saving_cost=0.0)),
                    (5, row("none", session_id="u")))
    one, none, never = findings(led, until=100)["history_edits"]
    assert (one["status"], one["paid_back_after"], one["break_even_turns"]) == ("paid back", 1, 1)
    assert (none["status"], none["paid_back_after"], none["break_even_turns"]) == ("paid back", 0, 0)
    assert (never["status"], never["paid_back_after"], never["break_even_turns"]) == ("pending", None, None)
    text = render(findings(led, until=100))
    assert "break-even after 1 later turn)" in text and "paid back after 1 later turn" in text
    assert "paid back at once" in text and "None" not in text and "1 later turns" not in text


GPT = "gpt-5.6-terra"


def openai_row(cause, session="s", cached=1024, **kw):
    return LedgerEntry(session_id=session, agent_id="a", provider="openai", model=GPT, cause=cause,
                       prompt_tokens=5000, cached_tokens=cached, avoidable_tokens=0, avoidable_cost=None, **kw)


@pytest.mark.parametrize("evidence, idle, status", [
    (False, 100_000, "unknown"),  # no stated lifetime and none learned: whether the cache expired is not known
    (True, 300, "pending"),  # within the lifetime this ledger has seen the cache hold
    (True, 1200, "unknown"),  # between the longest hold seen and the shortest expiry seen
    (True, 2000, "not paid back"),  # past the gap after which this ledger has seen it expire
])
def test_without_a_stated_lifetime_the_account_settles_by_the_learned_one(evidence, idle, status):
    """OpenAI states no cache lifetime. Here the cache was seen to hold after 600 s idle five times and to
    have gone after 1,800 s five times (prefixwise.lifetime)."""
    learned = [(i, openai_row("none", session="l", gap_seconds=600.0, lifetime_evidence=1)) for i in range(5)]
    learned += [(5 + i, openai_row("routing_miss", session="l", cached=0, gap_seconds=1800.0, lifetime_evidence=0))
                for i in range(5)]
    rows = (learned if evidence else []) + [
        (20, openai_row("tool_result_mutation", rebuild_cost=0.01, compaction_saving_cost=0.0001,
                        **{**EDIT, "rebuild_basis": "estimate"})),
        (30, openai_row("none"))]
    (c,) = findings(ledger_of(*rows), until=30 + idle)["history_edits"]
    assert (c["status"], c["later_turns"]) == (status, 1)


def test_an_edit_with_no_session_is_listed_but_not_settled():
    """A row with no session id has no later turns that are known to be its own."""
    led = ledger_of((1, row("tool_result_mutation", **EDIT, rebuild_cost=0.0005, compaction_saving_cost=0.0005,
                            session_id=None)),
                    (2, row("none", session_id=None)))
    (c,) = findings(led, until=1000)["history_edits"]
    assert (c["session"], c["status"], c["later_turns"]) == (None, "unknown", 0)


def test_when_litellm_placed_the_markers_the_fix_names_its_injection_points():
    led = ledger_of((1, row("tool_result_mutation", **EDIT, rebuild_cost=0.0005, compaction_saving_cost=0.0005,
                            cache_markers_from="litellm")))
    (c,) = findings(led, until=100)["history_edits"]
    assert c["markers_from"] == "litellm" and "cache_control_injection_points" in c["fix"]
    assert "cache_control_injection_points" in render(findings(led, until=100))


def test_on_a_wasteful_edit_the_rebuild_and_its_cost_never_exceed_the_avoidable_ones():
    """Tool output that tokenizes twice as densely as the rest: the shrink, estimated at the request's average
    tokens per byte, comes out short, so the estimated rebuild would exceed what the cause's avoidable tokens
    count (what the previous turn held that this one did not read, from usage). The rebuild is a part of
    those tokens: it is capped at them, and its cost at theirs."""
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = OpenAICache(dense=True)
    for n in (15, 16):
        proxy.handle("openai", openai_body(n), S)
    edit = proxy.handle("openai", openai_body(17, compacted=MANY), S)[1]
    assert edit.cause == "tool_result_mutation" and edit.rebuild_basis == "estimate"
    assert 0 < edit.rebuild_tokens == edit.avoidable_tokens  # capped
    assert edit.rebuild_cost <= edit.avoidable_cost
