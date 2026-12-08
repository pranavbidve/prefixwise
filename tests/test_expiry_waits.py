"""What a conversation was waiting on before each request (`waited_on`), and why its cache expired.

Live (every edge: the proxy, prefixwise.wrap, the LiteLLM callback), the end of the request says what came in
since the previous response: tool results (named by the tool call they answer) or a user message. The
Claude Code importer reads the same from the session log, which also tells a person from a parent agent
and from a background job's notification. Never any text: a label from a fixed set, or a tool's name.
"""

import json

import pytest
from test_classifier_verdicts import Edge, collector, idle
from test_compaction_cost import HAIKU, S, SYS, AnthropicCache, mark
from test_import_claude_code import Log, usage

from prefixwise.details import body_facts
from prefixwise.findings import findings, render
from prefixwise.importers import import_claude_code
from prefixwise.ledger import SCHEMA_VERSION, Ledger, LedgerEntry
from prefixwise.proxy import PrefixwiseProxy
from prefixwise.records import TurnRecord


def call(i, name):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": {"command": "pytest -q"}}


def result(i, text="12 passed"):
    return {"type": "tool_result", "tool_use_id": f"toolu_{i}", "content": text}


def anthropic(*msgs):
    return {"model": HAIKU, "max_tokens": 64, "system": [mark({"type": "text", "text": SYS})], "messages": list(msgs)}


ASK = {"role": "user", "content": "Fix the failing test."}


# -- the label, from the request ------------------------------------------------------------------


def test_anthropic_tool_results_name_the_tool_they_answer():
    body = anthropic(ASK, {"role": "assistant", "content": [call(1, "Read"), call(2, "Bash")]},
                     {"role": "user", "content": [result(1), result(2)]})
    assert body_facts("anthropic", body).waited_on == "tool:Bash"  # the last result in the message


def test_text_riding_along_with_tool_results_does_not_make_it_a_message():
    """Claude Code appends reminders as text blocks to the tool results' message."""
    body = anthropic(ASK, {"role": "assistant", "content": [call(1, "Bash")]},
                     {"role": "user", "content": [result(1), {"type": "text", "text": "<system-reminder>"}]})
    assert body_facts("anthropic", body).waited_on == "tool:Bash"


def test_a_user_message_is_a_message():
    body = anthropic(ASK, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks, now X."})
    assert body_facts("anthropic", body).waited_on == "message"
    assert body_facts("anthropic", anthropic(ASK)).waited_on == "message"


def test_openai_chat_tool_messages_name_the_function():
    body = {"model": "gpt-6", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]}
    assert body_facts("openai", body).waited_on == "tool:run_tests"


def test_openai_responses_function_call_output_names_the_function():
    body = {"model": "gpt-6", "input": [
        {"role": "user", "content": "go"},
        {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "ok"}]}
    assert body_facts("openai", body).waited_on == "tool:shell"


def test_gemini_function_response_names_the_function():
    body = {"contents": [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "search", "args": {}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "search", "response": {"r": 1}}}]}]}
    assert body_facts("gemini", body, model="gemini-4-pro").waited_on == "tool:search"


def test_a_result_whose_call_is_not_in_the_request_or_an_odd_name_is_just_a_tool():
    body = anthropic(ASK, {"role": "user", "content": [result(9)]})
    assert body_facts("anthropic", body).waited_on == "tool"
    odd = anthropic(ASK, {"role": "assistant", "content": [call(1, "x" * 200)]}, {"role": "user", "content": [result(1)]})
    assert body_facts("anthropic", odd).waited_on == "tool"
    spaced = anthropic(ASK, {"role": "assistant", "content": [call(1, "two words")]},
                       {"role": "user", "content": [result(1)]})
    assert body_facts("anthropic", spaced).waited_on == "tool"


def test_nothing_to_say_is_none():
    assert body_facts("anthropic", anthropic(ASK, {"role": "assistant", "content": "prefill"})).waited_on is None
    assert body_facts("anthropic", anthropic()).waited_on is None


# -- across the wire ------------------------------------------------------------------------------


def test_the_label_travels_where_an_older_collector_ignores_it():
    from prefixwise.fingerprint import fingerprint_blocks
    blocks = fingerprint_blocks([("system", "s"), ("user", "u")])
    rec = TurnRecord(provider="anthropic", api="messages", model=HAIKU, session_id="s", agent_id="a",
                     request_id="r", blocks=blocks)
    rec.facts.waited_on = "tool:Bash"
    d = rec.to_dict()
    assert "waited_on" not in d["facts"]  # a collector up to 0.14 refuses a facts key it does not know
    assert "waited:tool:Bash" in d["blocks"][-1]["volatile"]
    back = TurnRecord.from_dict(json.loads(json.dumps(d)))
    assert back.facts.waited_on == "tool:Bash" and "waited:tool:Bash" not in back.blocks[-1].volatile
    rec.facts.waited_on = None
    assert not any(k.startswith("waited:") for b in rec.to_dict()["blocks"] for k in b["volatile"])


@pytest.mark.parametrize("bad", ["waited:", "waited:tool:two words", "waited:" + "x" * 100, "waited:secret text"])
def test_a_malformed_label_is_refused(bad):
    from prefixwise.fingerprint import fingerprint_blocks
    from prefixwise.records import RecordError
    rec = TurnRecord(provider="anthropic", api="messages", model=HAIKU, session_id="s", agent_id="a",
                     request_id="r", blocks=fingerprint_blocks([("user", "u")]))
    d = rec.to_dict()
    d["blocks"][-1]["volatile"].append(bad)
    with pytest.raises(RecordError):
        TurnRecord.from_dict(d)


# -- live, end to end -----------------------------------------------------------------------------


def agent_turns(rounds):
    msgs = [ASK]
    for i in range(1, rounds + 1):
        msgs += [{"role": "assistant", "content": [call(i, "Bash")]}, {"role": "user", "content": [result(i)]}]
    msgs[-1] = {**msgs[-1], "content": [mark(msgs[-1]["content"][-1])]}
    return anthropic(*msgs)


def test_through_the_proxy_an_expiry_while_a_tool_ran_is_recorded_with_the_tool():
    upstream = AnthropicCache()
    proxy = PrefixwiseProxy(upstream_url="http://unused.invalid", api_key="k")
    proxy._forward = upstream
    proxy.handle("anthropic", agent_turns(1), S)
    proxy.handle("anthropic", agent_turns(2), S)
    idle(proxy, 450)  # a 7.5-minute test suite
    upstream.entries.clear()
    proxy.handle("anthropic", agent_turns(3), S)
    proxy.ledger.flush()
    with proxy.ledger.reader() as c:
        got = c.execute("SELECT cause, waited_on FROM entries ORDER BY id").fetchall()
    assert [tuple(r) for r in got][-1] == ("ttl_expired", "tool:Bash")
    assert all(r[1] == "tool:Bash" for r in got)


# -- the Claude Code importer ---------------------------------------------------------------------


class Session(Log):
    def tool_call(self, t, u, *names):
        self.n += 1
        content = [{"type": "tool_use", "id": f"tu_{self.n}_{k}", "name": n, "input": {"command": "secret cmd"}}
                   for k, n in enumerate(names)]
        self.lines.append({"type": "assistant", "timestamp": f"{_ts(t)}", "requestId": f"req_{self.ids}{self.n}",
                           "message": {"id": f"msg_{self.ids}{self.n}", "model": "claude-opus-5-5", "usage": u,
                                       "content": content}})
        return [c["id"] for c in content]

    def tool_result(self, t, tid, extra_text=False):
        content = [{"type": "tool_result", "tool_use_id": tid, "content": "secret output"}]
        if extra_text:
            content.append({"type": "text", "text": "<system-reminder>secret</system-reminder>"})
        self.lines.append({"type": "user", "timestamp": _ts(t), "message": {"role": "user", "content": content}})

    # `origin` as Claude Code wrote it on a user entry (Claude Code on the web, session logs read 2026-12-08;
    # ids replaced): a person's message is not isMeta, another agent's ("peer") and the parent's
    # ("coordinator") are, a background job's notice is not.
    ORIGINS = {"human": ({"kind": "human"}, False),
               "task-notification": ({"kind": "task-notification", "producer": "session-task", "runId": "0mx-1"}, False),
               "peer": ({"kind": "peer", "from": "a0000000000000001", "senderTaskId": "a0000000000000001"}, True),
               "coordinator": ({"kind": "coordinator"}, True)}

    def notice(self, t, kind):
        origin, meta = self.ORIGINS[kind]
        entry = {"type": "user", "timestamp": _ts(t), "origin": origin,
                 "message": {"role": "user", "content": "secret notice"}}
        if meta:
            entry["isMeta"] = True
        self.lines.append(entry)

    def meta(self, t):
        self.lines.append({"type": "user", "timestamp": _ts(t), "isMeta": True,
                           "message": {"role": "user", "content": [{"type": "text", "text": "secret meta"}]}})


def _ts(t):
    from test_import_claude_code import ts
    return ts(t)


def imported(tmp_path, log, sub=False):
    path = (tmp_path / "-p" / "sess" / "subagents" / "agent-x.jsonl") if sub else (tmp_path / "-p" / "sess.jsonl")
    log.write(path)
    if sub:
        path.with_name("agent-x.meta.json").write_text(json.dumps({"agentType": "general-purpose",
                                                                   "description": "secret task"}))
    led = Ledger()
    import_claude_code(tmp_path, led)
    with led.reader() as c:
        return led, [tuple(r) for r in c.execute("SELECT cause, waited_on, gap_seconds FROM entries ORDER BY recorded_at, id")]


def test_import_names_the_tool_whose_result_came_last(tmp_path):
    s = Session()
    s.user(0)
    a, b = s.tool_call(5, usage(w5=20000), "Read", "Bash")
    s.tool_result(6, a)
    s.tool_result(455, b, extra_text=True)  # the slow one, with a reminder riding along
    s.meta(455)
    s.reply(460, usage(w5=20100))
    _, rows = imported(tmp_path, s)
    assert rows[0][1] == "person"
    assert rows[1][:2] == ("ttl_expired", "tool:Bash")


def test_import_tells_a_person_from_a_parent_agent_and_a_background_job(tmp_path):
    s = Session()
    s.user(0); s.reply(5, usage(w5=20000))
    s.notice(600, "task-notification"); s.reply(605, usage(w5=20100))
    s.notice(1300, "coordinator"); s.reply(1305, usage(w5=20200))
    s.user(2000); s.reply(2005, usage(w5=20300))
    s.notice(2700, "peer"); s.reply(2705, usage(w5=20400))
    s.notice(3400, "human"); s.reply(3405, usage(w5=20500))
    s.meta(4100); s.reply(4105, usage(w5=20600))  # a reminder Claude Code adds is not a reason to send
    _, rows = imported(tmp_path, s)
    assert [r[1] for r in rows] == ["person", "background_task", "parent_agent", "person", "agent", "person", None]
    assert [r[0] for r in rows[1:]] == ["ttl_expired"] * 6


def test_import_stores_no_text(tmp_path):
    s = Session()
    s.user(0)
    (a,) = s.tool_call(5, usage(w5=20000), "Bash")
    s.tool_result(400, a, extra_text=True)
    s.reply(405, usage(w5=20100))
    led, _ = imported(tmp_path, s, sub=True)
    with led.reader() as c:
        dump = json.dumps([list(r) for r in c.execute("SELECT * FROM entries")])
    assert "secret" not in dump


# -- the report -----------------------------------------------------------------------------------


def row(cause, waited, gap, missed, cost=1.0):
    return LedgerEntry(session_id="s", agent_id="a", provider="anthropic", model="claude-opus-5-5", cause=cause,
                       legit=True, prompt_tokens=100_000, cached_tokens=0 if cause == "ttl_expired" else 99_000,
                       avoidable_tokens=0, avoidable_cost=0.0, cost=cost, gap_seconds=gap, missed_cost=missed,
                       missed_tokens=90_000 if missed else None, waited_on=waited)


def ledger_of(rows):
    led = Ledger()
    for i, r in enumerate(rows):
        led.record(r, at=1_800_000_000 + i)
    led.flush()
    return led


def test_the_report_groups_expiries_by_what_the_conversation_waited_on():
    led = ledger_of([row("none", "tool:Bash", 20, None, cost=2.0)] * 10
                    + [row("ttl_expired", "tool:Bash", g, 1.0) for g in (420, 450, 480)]
                    + [row("ttl_expired", "person", 9000, 2.5)]
                    + [row("ttl_expired", "background_task", 1500, 0.5)]
                    + [row("ttl_expired", None, 700, 0.25)])
    f = findings(led)
    waits = {w["waited_on"]: w for w in f["expiry_waits"]}
    assert waits["tool:Bash"]["requests"] == 3 and waits["tool:Bash"]["missed_usd"] == pytest.approx(3.0)
    assert waits["tool:Bash"]["median_gap_seconds"] == 450
    assert waits["person"]["requests"] == 1 and waits[None]["requests"] == 1
    assert [w["waited_on"] for w in f["expiry_waits"]] == ["tool:Bash", "person", "background_task", None]  # not known last
    text = render(f)
    assert "waiting on when its cache expired" in text
    assert "a Bash tool call (3 requests, $3.00, median wait 7.5 min)" in text
    assert "a person's message" in text and "a background job" in text
    assert "inferred" in text


def test_no_avoidable_waste_says_when_expiry_was_a_large_share_of_the_bill():
    big = ledger_of([row("none", None, 20, None, cost=1.0)] * 5 + [row("ttl_expired", "tool:Bash", 450, 2.0)])
    line = next(l for l in render(findings(big)).splitlines() if l.startswith("No avoidable waste"))
    assert "expired" in line and "%" in line
    small = ledger_of([row("none", None, 20, None, cost=10.0)] * 5 + [row("ttl_expired", "tool:Bash", 450, 0.5)])
    line = next(l for l in render(findings(small)).splitlines() if l.startswith("No avoidable waste"))
    assert line == "No avoidable waste found: every miss had a legitimate cause."


def test_the_ledger_has_the_column():
    assert SCHEMA_VERSION >= 14
    led = Ledger()
    with led.reader() as c:
        assert "waited_on" in {r[1] for r in c.execute("PRAGMA table_info(entries)")}


def test_every_no_waste_headline_carries_the_expiry_note():
    unexplained = row("unknown", None, 20, None, cost=1.0)
    unexplained.legit = None
    led = ledger_of([row("none", None, 20, None, cost=1.0)] * 5 + [unexplained, row("ttl_expired", "tool:Bash", 450, 2.0)])
    line = next(l for l in render(findings(led)).splitlines() if l.startswith("No avoidable waste"))
    assert line.startswith("No avoidable waste found among the misses whose cause is known.") and "expired" in line


def test_partial_dollars_say_how_many_were_priced_and_a_long_list_says_what_it_left_out():
    unpriced = row("ttl_expired", "tool:Bash", 450, None)
    unpriced.missed_tokens = 90_000
    rows = [row("ttl_expired", "tool:Bash", 450, 1.0), unpriced]
    rows += [row("ttl_expired", f"tool:T{i}", 400, 0.1) for i in range(7)]
    text = render(findings(ledger_of(rows)))
    assert "a Bash tool call (2 requests, $1.00 on the 1 priced, median wait 7.5 min)" in text
    assert "2 more (2 requests; report --json lists them)" in text


def test_a_schema_13_ledger_gains_the_column(tmp_path):
    import sqlite3

    from prefixwise.ledger import _MIGRATIONS
    path = tmp_path / "v13.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col != "waited_on":
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, schema_version, recorded_at, gap_seconds) "
                 "VALUES ('s', 'ttl_expired', 10, 13, 1, 600)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.record(row("ttl_expired", "person", 900, 1.0), at=2)
    led.flush()
    with led.reader() as c:
        got = c.execute("SELECT schema_version, waited_on FROM entries ORDER BY id").fetchall()
    assert [tuple(r) for r in got] == [(13, None), (SCHEMA_VERSION, "person")]
    assert [w["waited_on"] for w in findings(led)["expiry_waits"]] == ["person", None]


def test_across_the_wire_a_collector_records_the_label():
    """An edge's record, sent as JSON to a collector elsewhere (prefixwise.transport)."""
    edge, col = Edge(), collector()
    body = anthropic(ASK, {"role": "assistant", "content": [call(1, "pytest_runner")]},
                     {"role": "user", "content": [result(1)]})
    rec = edge.record("anthropic", body, S, sent=1_800_000_000, done=1_800_000_001,
                      usage={"input_tokens": 50, "output_tokens": 5}, api="messages")
    _, entry = col.ingest(TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict()))))
    assert entry.waited_on == "tool:pytest_runner"
