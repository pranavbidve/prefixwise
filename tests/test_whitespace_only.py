"""The `whitespace_only` detail (#236): a changed block that is the same once the whitespace inside its
strings is removed. A formatter or serializer re-formatted it; the cause stays what the change is.

Covers the fingerprint (the unspaced hash, keyed and memoised like the masked one), the classifier on
consecutive turns in every block role, the record on the wire to and from a 0.13.0 collector, the
proxy end to end, the importers and the report.
"""

import copy
import json
from dataclasses import dataclass, field

import pytest
from test_details import a_usage, body, proxy, turn

from prefixwise import fingerprint
from prefixwise.classifier import WHITESPACE_NOTE, WHITESPACE_ONLY, MissCause, RequestSnapshot, classify
from prefixwise.collector import Collector
from prefixwise.fingerprint import Fingerprinter, canonical_bytes, unspaced_text
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.proxy import extract_blocks
from prefixwise.records import UNSPACED_TAG, RecordError, TurnRecord

# (before, after): the same text, only its whitespace changed
WHITESPACE = {
    "trailing newline": ('{"a": 1}', '{"a": 1}\n'),
    "re-indented JSON in a string": ('{"a": 1, "b": [1, 2]}', '{\n  "a": 1,\n  "b": [\n    1,\n    2\n  ]\n}'),
    "CRLF for LF": ("line one\nline two\nline three\n", "line one\r\nline two\r\nline three\r\n"),
    "tabs for spaces": ("def f():\n    return 1\n", "def f():\n\treturn 1\n"),
}
REAL = ('{"a": "one"}', '{"a": "two"}')  # a real content change (a word: a number would be volatile)
MIXED = ('{"a": "one"}', '{\n  "a": "two"\n}')  # whitespace and a real change in one block

SYSTEM = "You are a careful agent. Follow the rules below.\n" + "Rule: be careful.\n" * 200


def chat(tool_result="{}", user="please read the file", assistant="reading it now", system=SYSTEM,
         description="Read a file from disk.", tools_order=(0, 1)):
    """An OpenAI chat body: tools, a system prompt, a user message, an assistant tool call, its
    result and a new user turn."""
    tools = [{"type": "function", "function": {"name": "read", "description": description,
                                                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
             {"type": "function", "function": {"name": "write", "description": "Write a file.",
                                                "parameters": {"type": "object", "properties": {}}}}]
    return {"model": "gpt-5.6", "tools": [tools[i] for i in tools_order],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant, "tool_calls": [
                             {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": tool_result},
                         {"role": "user", "content": "thanks, go on"}]}


def snapshot(b, fp=None, **kw):
    fp = fp or Fingerprinter()
    return RequestSnapshot(model=b["model"], provider="openai", blocks=fp.fingerprint_blocks(extract_blocks(b, "openai")),
                           prompt_tokens=kw.pop("prompt_tokens", 6000), cached_tokens=kw.pop("cached_tokens", 0),
                           gap_seconds=10.0, **kw)


# Where the text sits, the body built with it, and the cause a change there gets (whitespace or not).
WHERE = {
    "tool result": (lambda t: chat(tool_result=t), MissCause.TOOL_RESULT_MUTATION, False),
    "user message": (lambda t: chat(user=t), MissCause.HISTORY_EDIT, False),
    "earlier assistant message": (lambda t: chat(assistant=t), MissCause.HISTORY_EDIT, False),
    "system prompt": (lambda t: chat(system=SYSTEM + t), MissCause.SYSTEM_EDIT, None),
    "tool description": (lambda t: chat(description=t), MissCause.TOOL_CATALOG_CHANGE, True),
}


def verdict(where, before, after, fp=None):
    build = WHERE[where][0]
    return classify(snapshot(build(before), fp), snapshot(build(after), fp))


# -- the fingerprint ------------------------------------------------------------------

@pytest.mark.parametrize("case", list(WHITESPACE))
def test_canonical_stays_byte_faithful_and_the_unspaced_hash_is_equal(case):
    before, after = WHITESPACE[case]
    fp = Fingerprinter()
    a, b = fp.fingerprint_block("tool_results", 0, before), fp.fingerprint_block("tool_results", 0, after)
    assert a.raw != b.raw and a.canonical != b.canonical and a.masked != b.masked  # the cause rules see a change
    assert a.unspaced == b.unspaced and len(a.unspaced) == 64


def test_whitespace_between_json_tokens_still_changes_nothing():
    compact = json.loads('{"role":"user","content":[{"type":"text","text":"hi there"}]}')
    pretty = json.loads('{\n  "role" : "user",\n\t"content": [ {"type": "text", "text": "hi there"} ]\n}')
    fp = Fingerprinter()
    a, b = fp.fingerprint_block("messages", 0, compact), fp.fingerprint_block("messages", 0, pretty)
    assert (a.raw, a.canonical, a.masked, a.unspaced) == (b.raw, b.canonical, b.masked, b.unspaced)


def test_unspaced_text_removes_unicode_whitespace_inside_strings_and_nothing_else():
    def u(value):
        return unspaced_text(canonical_bytes(value).decode())
    # every White_Space character, as a character or as JSON's escape for it
    for ch in "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2005\u200a\u2028\u2029\u202f\u205f\u3000":
        assert u({"k": f"a{ch}b"}) == '{"k":"ab"}', repr(ch)
    # not whitespace: a zero-width space, a file separator (escaped by JSON), a literal backslash-n
    assert u({"k": "a\u200bb"}) == '{"k":"a\u200bb"}'
    assert u({"k": "a\x1cb"}) == '{"k":"a\\u001cb"}'
    assert u({"k": "a\\nb"}) == '{"k":"a\\\\nb"}'
    assert u({"k": "a\\\nb"}) == '{"k":"a\\\\b"}'  # a backslash, then a line break: the break goes
    assert u({"k": "x\\\\nb", "j": "c\nd"}) == '{"j":"cd","k":"x\\\\\\\\nb"}'  # (the slow path: escaped backslashes)
    # structure stays: what differs beyond whitespace still differs
    assert u(["a b", "c"]) != u(["a", "bc"])
    assert u({"a": "1 2"}) != u({"a": "1 3"})


def test_the_unspaced_hash_is_keyed_with_the_hmac_key():
    plain = Fingerprinter().fingerprint_block("system", 0, "Be brief.\n")
    keyed = Fingerprinter(hmac_key=b"k1").fingerprint_block("system", 0, "Be brief.\n")
    other = Fingerprinter(hmac_key=b"k2").fingerprint_block("system", 0, "Be brief.\n")
    assert keyed.hmac and len({plain.unspaced, keyed.unspaced, other.unspaced}) == 3
    import hashlib
    import hmac
    text = unspaced_text(canonical_bytes("Be brief.\n").decode()).encode()
    assert keyed.unspaced == hmac.new(b"k1", text, hashlib.sha256).hexdigest()
    assert plain.unspaced == hashlib.sha256(text).hexdigest()
    # a block with no whitespace at all: its unspaced hash is its canonical hash, keyed or not
    bare = Fingerprinter(hmac_key=b"k1").fingerprint_block("system", 0, "Brief.")
    assert bare.unspaced == bare.canonical
    assert Fingerprinter(hmac_key=b"k1").fingerprint_block("system", 0, "Br ief.").unspaced == bare.canonical


def test_the_unspaced_hash_is_memoised_by_canonical_hash(monkeypatch):
    fp = Fingerprinter()
    first = fp.fingerprint_block("system", 0, "Be brief.\n")
    calls = []
    real = fingerprint.unspaced_text
    monkeypatch.setattr(fingerprint, "unspaced_text", lambda t: calls.append(t) or real(t))
    again = fp.fingerprint_block("system", 0, "Be brief.\n")
    assert again.unspaced == first.unspaced and calls == []  # a repeat costs a cache lookup only
    fp.fingerprint_block("system", 0, "Be brief!\n")
    assert len(calls) == 1
    assert len(fp._masked_cache[first.canonical]) == 3  # (masked, kinds, unspaced): one entry


def test_soft_tokens_still_hash_only_their_count():
    fp = Fingerprinter()
    a = fp.fingerprint_block("soft_tokens", 0, 128)
    assert a.unspaced == a.canonical == a.raw


# -- the classifier, on consecutive turns ------------------------------------------------

@pytest.mark.parametrize("where", list(WHERE))
@pytest.mark.parametrize("case", list(WHITESPACE))
def test_a_whitespace_only_change_gets_the_detail_and_keeps_its_cause(where, case):
    before, after = WHITESPACE[case]
    _, cause, legit = WHERE[where]
    c = verdict(where, before, after)
    assert (c.cause, c.legit) == (cause, legit)
    assert c.detail == WHITESPACE_ONLY and c.evidence.endswith("; " + WHITESPACE_NOTE)
    # the same verdict as a real change at the same place, but for the detail
    real = verdict(where, *REAL)
    assert (real.cause, real.legit, real.detail) == (cause, legit, None) and WHITESPACE_NOTE not in real.evidence
    assert c.evidence == f"{real.evidence}; {WHITESPACE_NOTE}"


@pytest.mark.parametrize("where", list(WHERE))
def test_whitespace_and_a_real_change_in_one_block_get_no_detail(where):
    c = verdict(where, *MIXED)
    assert c.cause is WHERE[where][1] and c.detail is None and WHITESPACE_NOTE not in c.evidence


def test_a_whitespace_change_beside_a_real_change_elsewhere_gets_no_detail():
    before = chat(tool_result='{"a": 1}', assistant="reading it now")
    after = chat(tool_result='{"a": 1}\n', assistant="reading it later")  # (the assistant message comes first)
    c = classify(snapshot(before), snapshot(after))
    assert c.cause is MissCause.HISTORY_EDIT and c.detail is None
    after = chat(tool_result='{"a": 2}', user="please read the file\n")  # whitespace first, a real change after
    c = classify(snapshot(chat(tool_result='{"a": 1}')), snapshot(after))
    assert c.cause is MissCause.HISTORY_EDIT and c.detail is None
    # and in the tools: one description re-indented, another tool's changed
    b2 = chat(description="Read a file from disk.\n")
    b2["tools"][1]["function"]["description"] = "Write a file, or append."
    c = classify(snapshot(chat()), snapshot(b2))
    assert c.cause is MissCause.TOOL_CATALOG_CHANGE and c.detail is None


def test_a_whitespace_change_beside_a_block_added_or_removed_gets_no_detail():
    # a tool added, and another's description re-indented
    b2 = chat(description="Read a file from disk.\n")
    b2["tools"].append({"type": "function", "function": {"name": "grep", "parameters": {"type": "object"}}})
    c = classify(snapshot(chat()), snapshot(b2))
    assert c.cause is MissCause.TOOL_CATALOG_CHANGE and c.detail is None
    # the history truncated (the last tool result and user turn gone), and the first message re-indented
    before = chat(user="please read the file")
    after = chat(user="please read the file\n")
    after["messages"] = after["messages"][:3]
    c = classify(snapshot(before), snapshot(after))
    assert c.cause is MissCause.HISTORY_EDIT and c.detail is None


def test_key_order_alone_is_not_whitespace():
    """A message whose keys come in another order: raw differs, canonical is equal. Not whitespace."""
    before = chat()
    after = copy.deepcopy(before)
    after["messages"][1] = {"content": before["messages"][1]["content"], "role": "user"}
    c = classify(snapshot(before), snapshot(after))
    assert c.cause is MissCause.HISTORY_EDIT and c.detail is None


def test_tool_reserialize_is_chosen_exactly_as_before():
    # Reordered tools: tool_reserialize, no detail.
    c = classify(snapshot(chat()), snapshot(chat(tools_order=(1, 0))))
    assert (c.cause, c.legit, c.detail) == (MissCause.TOOL_RESERIALIZE, False, None)
    # A tool's schema `required` list in another order (canonically the same): tool_reserialize, no detail.
    b1, b2 = chat(), chat()
    b1["tools"][0]["function"]["parameters"]["required"] = ["path", "mode"]
    b2["tools"][0]["function"]["parameters"]["required"] = ["mode", "path"]
    c = classify(snapshot(b1), snapshot(b2))
    assert (c.cause, c.detail) == (MissCause.TOOL_RESERIALIZE, None)
    # Reordered and one description re-indented: the multiset differs, a catalog change as before, and
    # no detail: the blocks at each position are different tools.
    c = classify(snapshot(chat()), snapshot(chat(description="Read a file from disk.\n", tools_order=(1, 0))))
    assert (c.cause, c.legit, c.detail) == (MissCause.TOOL_CATALOG_CHANGE, True, None)


def test_a_system_prompt_with_a_volatile_value_and_whitespace():
    """volatile_system stays volatile_system. A date that changed beside a re-indent is not whitespace
    only; a date whose own spacing changed (masked equal) is."""
    c = classify(snapshot(chat(system=SYSTEM + "Today is 2026-11-07.")),
                 snapshot(chat(system=SYSTEM + "Today is 2026-11-08.\n")))
    assert c.cause is MissCause.SYSTEM_EDIT and c.detail is None  # (masked differs: the newline)
    c = classify(snapshot(chat(system=SYSTEM + "Today is 2026-11-07.")),
                 snapshot(chat(system=SYSTEM + "Today is 2026-11-08.")))
    assert c.cause is MissCause.VOLATILE_SYSTEM and c.detail is None
    c = classify(snapshot(chat(system=SYSTEM + "Today is Nov 7, 2026.")),
                 snapshot(chat(system=SYSTEM + "Today is Nov  7, 2026.")))
    assert c.cause is MissCause.VOLATILE_SYSTEM and c.detail == WHITESPACE_ONLY


def test_with_an_hmac_key():
    fp = Fingerprinter(hmac_key=b"per-install-key")
    for where in WHERE:
        c = verdict(where, *WHITESPACE["trailing newline"], fp=fp)
        assert c.cause is WHERE[where][1] and c.detail == WHITESPACE_ONLY, where
        assert verdict(where, *REAL, fp=fp).detail is None


def test_blocks_from_an_older_edge_get_no_detail():
    """A record from an edge of 0.13.0 or earlier has no unspaced hash: the verdict is as it was then."""
    before, after = snapshot(chat(tool_result='{"a": 1}')), snapshot(chat(tool_result='{"a": 1}\n'))
    for b in after.blocks:
        b.unspaced = ""
    c = classify(before, after)  # one side new, one side old
    assert c.cause is MissCause.TOOL_RESULT_MUTATION and c.detail is None
    for b in before.blocks:
        b.unspaced = ""
    assert classify(before, after).detail is None


def test_a_change_that_cost_nothing_carries_no_detail():
    """The detail belongs to the verdict that names the change: a change the cache read past is `none`."""
    prev = snapshot(chat(tool_result='{"a": 1}'), prompt_tokens=6000)
    curr = snapshot(chat(tool_result='{"a": 1}\n'), prompt_tokens=6100, cached_tokens=6000)
    c = classify(prev, curr)
    assert c.cause is MissCause.NONE and c.detail is None and WHITESPACE_NOTE not in c.evidence


def test_a_change_that_expired_or_was_too_short_to_cache_carries_no_detail():
    """The detail stays only on the verdict that names the change: not on ttl_expired (the entry had
    expired, so the change cost nothing more) nor below_min_prefix (nothing could be cached)."""
    prev = snapshot(chat(tool_result='{"a": 1}'))
    curr = snapshot(chat(tool_result='{"a": 1}\n'), ttl_seconds=300.0, cache_age_seconds=400.0)
    c = classify(prev, curr)
    assert c.cause is MissCause.TTL_EXPIRED and c.detail is None and WHITESPACE_NOTE not in c.evidence
    curr = snapshot(chat(tool_result='{"a": 1}\n'), prompt_tokens=500)  # gpt-5.6: under OpenAI's 1,024
    c = classify(prev, curr)
    assert c.cause is MissCause.BELOW_MIN_PREFIX and c.detail is None and WHITESPACE_NOTE not in c.evidence
    # (the same requests, in time and long enough: the detail)
    assert classify(prev, snapshot(chat(tool_result='{"a": 1}\n'))).detail == WHITESPACE_ONLY


@pytest.mark.parametrize("where", ["tool result", "user message"])
def test_a_compaction_that_changed_only_whitespace_gets_the_detail(where):
    build = WHERE[where][0]
    c = classify(snapshot(build("{}")), snapshot(build("{}\n"), compaction_event=True))
    assert c.cause is MissCause.COMPACTION_REWRITE and c.legit is True and c.detail == WHITESPACE_ONLY
    # (each branch: a tool result's compaction, and a message's)
    assert c.evidence.startswith("earlier tool results cleared" if where == "tool result"
                                 else "previous message blocks rewritten")
    real = classify(snapshot(build("{}")), snapshot(build("{} more"), compaction_event=True))
    assert real.cause is MissCause.COMPACTION_REWRITE and real.detail is None


# Each location's change as a keyword of chat(): whitespace (a trailing newline) or a real change.
CHANGE = {
    "tool result": lambda real: {"tool_result": '{"a": "two"}' if real else "{}\n"},
    "user message": lambda real: {"user": "please DELETE the file" if real else "please read the file\n"},
    "earlier assistant message": lambda real: {"assistant": "deleting it now" if real else "reading it now\r\n"},
    "system prompt": lambda real: {"system": "Something else entirely." if real else SYSTEM + "\n"},
    "tool description": lambda real: {"description": "Delete a file." if real else "Read a file from disk.\n"},
}
PAIRS = [(ws, real) for ws in CHANGE for real in CHANGE if ws != real]


@pytest.mark.parametrize("ws,real", PAIRS, ids=[f"{w} ws + {r} real" for w, r in PAIRS])
def test_whitespace_in_one_part_beside_a_real_change_in_another_gets_no_detail(ws, real):
    """Whichever comes first in the prompt (every ordered pair: each pair both ways round), a real change
    anywhere in the request means "only whitespace changed" is not true of it: no detail."""
    after = chat(**CHANGE[ws](False), **CHANGE[real](True))
    c = classify(snapshot(chat()), snapshot(after))
    assert c.detail is None and WHITESPACE_NOTE not in c.evidence, c
    assert classify(snapshot(chat()), snapshot(chat(**CHANGE[ws](False)))).detail == WHITESPACE_ONLY  # (alone: yes)


def test_system_whitespace_beside_a_system_dynamic_edit_gets_no_detail():
    fp = Fingerprinter()

    def snap(system, dynamic):
        blocks = fp.fingerprint_blocks([("system", system), ("system_dynamic", dynamic),
                                        ("messages", {"role": "user", "content": "hi"})])
        return RequestSnapshot(model="gpt-5.6", provider="openai", blocks=blocks, prompt_tokens=6000,
                               cached_tokens=0, gap_seconds=10.0)
    before = snap("Be careful.", "Working on task A.")
    for after in (snap("Be careful.\n", "Working on task B."), snap("Be sloppy.", "Working on task A.\n")):
        c = classify(before, after)
        assert c.cause is MissCause.SYSTEM_EDIT and c.detail is None
    assert classify(before, snap("Be careful.\n", "Working on task A.\r\n")).detail == WHITESPACE_ONLY


def test_whitespace_beside_a_changed_prompt_parameter_gets_no_detail():
    """A parameter rendered into the prompt (tool_choice, thinking, ...) changed too: not only whitespace."""
    c = classify(snapshot(chat(), params={"tool_choice": "a"}),
                 snapshot(chat(tool_result="{}\n"), params={"tool_choice": "b"}))
    assert c.cause is MissCause.TOOL_RESULT_MUTATION and c.detail is None
    c = classify(snapshot(chat(), params={"tool_choice": "a"}),
                 snapshot(chat(tool_result="{}\n"), params={"tool_choice": "a"}))
    assert c.detail == WHITESPACE_ONLY


def test_a_role_changed_by_whitespace_is_not_only_whitespace():
    """"tool " is not "tool": the message is no longer a tool result, though its text differs only in a space."""
    after = chat(tool_result="{}")
    after["messages"][3]["role"] = "tool "
    c = classify(snapshot(chat(tool_result="{}")), snapshot(after))
    assert c.cause is MissCause.TOOL_RESULT_MUTATION and c.detail is None


def test_an_earlier_point_of_the_conversation_is_judged_on_tools_and_system_alone():
    """A rewind (an earlier point of the compared turn's conversation, 2.4): its conversation is shorter
    by design and is not compared, so a tools change that is only whitespace still gets the detail."""
    after = chat(description="Read a file from disk.\n")
    after["messages"] = after["messages"][:2]
    c = classify(snapshot(chat()), snapshot(after), earlier_point="an earlier point of this conversation")
    assert c.cause is MissCause.TOOL_CATALOG_CHANGE and c.detail == WHITESPACE_ONLY
    after = chat(description="Delete a file.")
    after["messages"] = after["messages"][:2]
    assert classify(snapshot(chat()), snapshot(after), earlier_point="x").detail is None
    # the same in the system prompt: an edit, and a date whose own spacing changed (volatile_system)
    for before_text, after_text, cause in (("", "\n", MissCause.SYSTEM_EDIT),
                                           ("Today is Nov 7, 2026.", "Today is Nov  7, 2026.", MissCause.VOLATILE_SYSTEM)):
        after = chat(system=SYSTEM + after_text)
        after["messages"] = after["messages"][:2]
        c = classify(snapshot(chat(system=SYSTEM + before_text)), snapshot(after), earlier_point="x")
        assert c.cause is cause and c.detail == WHITESPACE_ONLY


def test_an_unchanged_request_is_not_called_whitespace_only():
    from prefixwise.classifier import _whitespace_only_prompt
    assert not _whitespace_only_prompt(snapshot(chat()), snapshot(chat()))
    assert _whitespace_only_prompt(snapshot(chat()), snapshot(chat(user="please read the file\n")))


def test_the_first_changed_block_says_only_whitespace_changed():
    from prefixwise.classifier import first_divergence
    d = first_divergence(snapshot(chat(tool_result='{"a": 1}')).blocks, snapshot(chat(tool_result='{"a":1}')).blocks)
    assert d["role"] == "tool_results" and d["kind"].startswith("only whitespace inside its text changed")
    d = first_divergence(snapshot(chat(tool_result=REAL[0])).blocks, snapshot(chat(tool_result=REAL[1])).blocks)
    assert d["kind"] == "content changed"


# -- end to end through the proxy --------------------------------------------------------

def anthropic_turns(result_before, result_after):
    tool_use = {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "read", "input": {"path": "a"}}]}

    def result(text):
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": text}]}
    first = body([{"role": "user", "content": "read a"}, tool_use, result(result_before)])
    second = body([{"role": "user", "content": "read a"}, tool_use, result(result_after),
                   {"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}])
    return first, second


def test_a_detail_from_the_facts_takes_the_column_and_the_note_stays():
    """markers_ignored (a marker on the last block, a prompt far above any minimum, nothing written or
    read) says more than whitespace_only: nothing was cached at all. It takes the detail column; the
    classifier's note stays in the evidence."""
    first, second = anthropic_turns('{"a": 1}', '{\n  "a": 1\n}')
    second = body(second["messages"], last_marker=True)
    p = proxy([a_usage(write5=6000), a_usage(fresh=9000)])
    turn(p, first)
    e = turn(p, second)
    assert e.cause == "tool_result_mutation" and e.detail == "markers_ignored"
    assert WHITESPACE_NOTE in e.evidence


@pytest.mark.parametrize("key", [None, b"per-install-key"])
def test_through_the_proxy(key):
    rows = {}
    for name, (before, after) in (("whitespace", WHITESPACE["re-indented JSON in a string"]), ("real", REAL)):
        p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
        if key:
            p.fingerprinter = Fingerprinter(hmac_key=key)
        first, second = anthropic_turns(before, after)
        turn(p, first)
        rows[name] = turn(p, second)
    ws, real = rows["whitespace"], rows["real"]
    assert ws.cause == real.cause == "tool_result_mutation" and ws.legit is real.legit is False
    assert ws.avoidable_tokens == real.avoidable_tokens > 0  # the waste is counted as before
    assert ws.detail == WHITESPACE_ONLY and real.detail is None
    assert WHITESPACE_NOTE in ws.evidence and WHITESPACE_NOTE not in real.evidence
    assert ws.divergence_role == "tool_results"


def test_over_http_a_pretty_printed_body_is_not_a_change_and_a_reindented_result_is():
    from test_proxy import FakeUpstream, post, run_proxy
    payload = {"id": "chatcmpl-1", "object": "chat.completion",
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
               "usage": {"prompt_tokens": 6000, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}}
    up = FakeUpstream(payload=payload)
    p, server, port = run_proxy(upstream_url=up.url, api_key="k")
    h = {"x-prefixwise-session-id": "http"}
    try:
        b = chat(tool_result='{"a": 1}')
        assert post(port, "/v1/chat/completions", json.dumps(b).encode(), h)[0] == 200
        # The same request pretty-printed: whitespace between JSON tokens is not part of the prompt.
        st, _, hd = post(port, "/v1/chat/completions", json.dumps(b, indent=4).encode(), h)
        assert st == 200 and hd["X-Prefixwise-Cause"] != "tool_result_mutation"
        assert p.ledger.recent(1)[0]["detail"] is None and p.ledger.recent(1)[0]["divergence_role"] is None
        st, _, hd = post(port, "/v1/chat/completions", chat(tool_result='{\n  "a": 1\n}'), h)
        assert st == 200 and hd["X-Prefixwise-Cause"] == "tool_result_mutation"
        row = p.ledger.recent(1)[0]
        assert row["detail"] == WHITESPACE_ONLY and row["divergence_role"] == "tool_results"
    finally:
        server.shutdown()


# -- the record on the wire ------------------------------------------------------------

def _records(bodies, key=None):
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    if key:
        p.fingerprinter = Fingerprinter(hmac_key=key)
    seen, real = [], p.collector.ingest
    p.collector.ingest = lambda rec: seen.append(rec) or real(rec)
    for b in bodies:
        turn(p, b)
    return p, seen


# A 0.13.0 collector's reading of a record (records.TurnRecord.from_dict at 03e6ac8): it refuses a
# block key, a facts key or a record key it does not know, and checks that `volatile` is a list of
# strings. Its classifier reads `volatile` only for the kinds it knows (classifier._volatile_kinds).
BLOCK_KEYS_0_13_0 = {"role", "index", "raw", "canonical", "masked", "byte_length", "hmac", "volatile",
                     "token_estimate", "rebuilt", "rendered"}


@dataclass
class Block_0_13_0:
    role: str
    index: int
    raw: str
    canonical: str
    masked: str
    byte_length: int
    hmac: bool = False
    volatile: list = field(default_factory=list)
    token_estimate: int | None = None
    rebuilt: bool = False
    rendered: str = ""


def test_a_new_edge_sends_records_a_0_13_0_collector_accepts():
    first, second = anthropic_turns(*WHITESPACE["trailing newline"])
    _, recs = _records([first, second])
    for rec in recs:
        wire = json.loads(json.dumps(rec.to_dict()))
        for b in wire["blocks"]:
            assert set(b) <= BLOCK_KEYS_0_13_0  # no key it would refuse
            old = Block_0_13_0(**b)  # what 0.13.0's BlockFingerprint(**b) does
            assert isinstance(old.volatile, list) and all(isinstance(k, str) for k in old.volatile)
            tags = [k for k in b["volatile"] if k.startswith(UNSPACED_TAG)]
            assert len(tags) == 1 and len(tags[0]) == len(UNSPACED_TAG) + 64
        # The old classifier names only the kinds it knows: the tag changes no note.
        from prefixwise.classifier import _volatile_kinds
        blocks = [Block_0_13_0(**b) for b in wire["blocks"]]
        assert _volatile_kinds(blocks, blocks) == _volatile_kinds(rec.blocks, rec.blocks)


def test_the_detail_survives_the_wire_with_the_same_rows():
    from test_records import _rows
    for key in (None, b"k"):
        first, second = anthropic_turns(*WHITESPACE["CRLF for LF"])
        direct, recs = _records([first, second], key)
        again = Collector(Ledger(), PriceTable.load())
        for rec in recs:
            back = TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict())))
            assert [b.unspaced for b in back.blocks] == [b.unspaced for b in rec.blocks]
            assert [b.volatile for b in back.blocks] == [b.volatile for b in rec.blocks]  # the tag is taken out
            again.ingest(back)
        assert _rows(again.ledger) == _rows(direct.ledger)
        assert _rows(again.ledger)[1][22] == WHITESPACE_ONLY  # the detail column


def test_a_new_collector_reads_an_old_edges_records_without_the_detail():
    first, second = anthropic_turns(*WHITESPACE["CRLF for LF"])
    direct, recs = _records([first, second])
    again = Collector(Ledger(), PriceTable.load())
    for rec in recs:
        wire = json.loads(json.dumps(rec.to_dict()))
        for b in wire["blocks"]:  # as an edge of 0.13.0 sends it
            b["volatile"] = [k for k in b["volatile"] if not k.startswith(UNSPACED_TAG)]
        back = TurnRecord.from_dict(wire)
        assert all(b.unspaced == "" for b in back.blocks)
        again.ingest(back)
    old, new = again.ledger.recent(1)[0], direct.ledger.recent(1)[0]
    assert old["cause"] == new["cause"] == "tool_result_mutation" and old["avoidable_tokens"] == new["avoidable_tokens"]
    assert new["detail"] == WHITESPACE_ONLY and old["detail"] is None
    assert WHITESPACE_NOTE not in old["evidence"]


def test_the_collector_refuses_a_malformed_unspaced_hash():
    first, _ = anthropic_turns("x", "x")
    _, [rec] = _records([first])
    good = json.loads(json.dumps(rec.to_dict()))
    assert TurnRecord.from_dict(copy.deepcopy(good)).blocks[0].unspaced
    for bad in ([UNSPACED_TAG + "short"], [UNSPACED_TAG], [UNSPACED_TAG + "a" * 64, UNSPACED_TAG + "b" * 64]):
        d = copy.deepcopy(good)
        d["blocks"][0]["volatile"] = bad
        with pytest.raises(RecordError):
            TurnRecord.from_dict(d)
    d = copy.deepcopy(good)
    d["blocks"][0]["unspaced"] = "short"  # (a key of its own, as a later edge may send it)
    d["blocks"][0]["volatile"] = []
    with pytest.raises(RecordError):
        TurnRecord.from_dict(d)


# -- importers and the report ---------------------------------------------------------------

def test_claude_code_import_names_a_whitespace_only_system_prompt_change(tmp_path):
    from test_import_claude_code import one_log, ts, usage

    def build(before, after, then=None, now=None):
        def changes(log):
            log.lines.append({"type": "attachment", "timestamp": ts(1), "attachment": {
                "type": "prompt_snapshot", "systemPrompt": [before]}})
            log.user(2); log.reply(5, usage(w1h=20000), model="claude-opus-5", **(then or {}))
            log.lines.append({"type": "attachment", "timestamp": ts(9), "attachment": {
                "type": "prompt_snapshot", "systemPrompt": [after]}})
            log.user(10); log.reply(15, usage(w1h=20100), model="claude-opus-5", **(now or {}))
        return changes
    ws = one_log(tmp_path / "ws", build("Be careful.\nBe brief.", "Be careful.\r\n    Be brief.\n"))
    real = one_log(tmp_path / "real", build("Be careful.", "Be reckless."))
    assert [r[1] for r in ws] == [r[1] for r in real] == ["first_write", "system_edit"]
    assert WHITESPACE_NOTE in ws[1][5] and WHITESPACE_NOTE not in real[1][5]
    led = Ledger()
    from prefixwise.importers import import_claude_code
    import_claude_code(tmp_path / "ws", led)
    assert [r["detail"] for r in led.recent(2)] == [WHITESPACE_ONLY, None]
    # Whitespace beside another change the log shows at the front of the prompt: no detail.
    for name, then, now in (("upgraded", {"version": "2.1.318"}, {"version": "2.1.319"}),
                            ("effort", {"perTurnEffort": "medium"}, {"perTurnEffort": "high"})):
        rows = one_log(tmp_path / name, build("Be careful.", "Be careful.\n", then, now))
        assert rows[1][1] == "system_edit" and WHITESPACE_NOTE not in rows[1][5], name


def test_codex_import_names_a_whitespace_only_tool_catalog_change(tmp_path):
    from test_import_codex import line, record, ts, write_log

    from prefixwise.importers import import_codex
    a = {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object"}}
    log = [line(0, "session_meta", {"id": "th9", "timestamp": ts(0)}), line(1, "turn_context", {"model": "gpt-5.6-luna"}),
           line(2, "dynamic_tools_updated", {"thread_id": "th9", "tools": [a]}),
           record(5, "r1", 12000, 0, 12000),
           line(8, "dynamic_tools_updated", {"thread_id": "th9", "tools": [{**a, "description": "Read a file.\n"}]}),
           record(10, "r2", 12400, 0),
           line(12, "dynamic_tools_updated", {"thread_id": "th9", "tools": [{**a, "description": "Read two files."}]}),
           record(15, "r3", 12800, 0)]
    write_log(tmp_path / "sessions" / "rollout-2026-11-09T09-00-00-th9.jsonl", log)
    led = Ledger()
    import_codex(tmp_path, ledger=led)
    by = {r["request_id"]: r for r in led.recent(3)}
    assert by["r2"]["cause"] == by["r3"]["cause"] == "tool_catalog_change" and by["r2"]["legit"] == by["r3"]["legit"] == 1
    assert by["r2"]["detail"] == WHITESPACE_ONLY and by["r3"]["detail"] is None
    assert WHITESPACE_NOTE in by["r2"]["evidence"]


def test_the_report_names_it_with_its_fix():
    from prefixwise import findings
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    first, second = anthropic_turns(*WHITESPACE["tabs for spaces"])
    turn(p, first)
    turn(p, second)
    text = findings.render(findings.findings(p.ledger))
    assert "1 of these: only whitespace changed (a formatter or serializer re-formatting it?)." in text
    assert "For those: Keep the formatting stable" in text


def test_the_report_line_for_a_tool_catalog_change_reads_right():
    """Under tool_catalog_change the cause's words used to be "tools were added or removed", which the
    detail contradicted: a tool's description changed, in whitespace only. No tool was added or removed
    (the detail is never given then)."""
    from prefixwise import findings
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    first, second = anthropic_turns("x", "x")
    second["tools"] = copy.deepcopy(second["tools"])
    second["tools"][0]["description"] += "\n"
    turn(p, first)
    assert turn(p, second).detail == WHITESPACE_ONLY
    text = findings.render(findings.findings(p.ledger))
    assert "1 x tools were added, removed or changed: only whitespace changed" in text
    assert "added or removed:" not in text


def test_explain_and_check_carry_the_detail(tmp_path):
    from prefixwise.check import rows_from_bodies
    from prefixwise.explain import Turn, explain_pair
    usage = {"prompt_tokens": 6000, "prompt_tokens_details": {"cached_tokens": 0}}
    before, after = chat(tool_result='{"a": 1}'), chat(tool_result='{"a": 1}\n')
    e = explain_pair(Turn(before, usage), Turn(after, usage))
    assert (e.cause, e.detail) == ("tool_result_mutation", WHITESPACE_ONLY) and WHITESPACE_NOTE in e.evidence
    assert e.to_dict()["detail"] == WHITESPACE_ONLY
    path = tmp_path / "turns.jsonl"
    path.write_text("\n".join(json.dumps({"request": b, "usage": usage}) for b in (before, after)))
    rows = rows_from_bodies([str(path)])
    assert [(r["cause"], r["detail"]) for r in rows] == [("first_write", None), ("tool_result_mutation", WHITESPACE_ONLY)]
