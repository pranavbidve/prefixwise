"""Ledger sinks (prefixwise.sinks): a copy of every row, without the ledger ever waiting on it."""

import http.server
import json
import threading
import urllib.parse

import pytest

from prefixwise.ledger import Ledger, LedgerEntry
from prefixwise.sinks import ClickHouseSink, JSONLSink, sink_from_url
from test_transport import wait_for


def entry(rid, cause="none"):
    return LedgerEntry(session_id="s", agent_id="a", provider="anthropic", model="claude-haiku-5-5", cause=cause,
                       prompt_tokens=2000, cached_tokens=1000, avoidable_tokens=0, avoidable_cost=0.0, request_id=rid)


def test_jsonl_sink_gets_every_row_after_the_ledger_commit(tmp_path):
    led = Ledger()
    path = tmp_path / "rows.jsonl"
    led.add_sink(sink_from_url(f"file://{path}"))
    led.record(entry("r1"))
    led.record(entry("r2", "volatile_system"), at=123.0)
    led.close_sinks()
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert [l["request_id"] for l in lines] == ["r1", "r2"] and lines[1]["recorded_at"] == 123.0
    assert lines[1]["cause"] == "volatile_system" and "prompt_tokens" in lines[1] and "schema_version" in lines[1]
    assert led.summary()["requests"] == 2  # the ledger itself


class _ClickHouse(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.requests = []
        ch = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                ch.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        self.srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.url = f"clickhouse://writer:pw@127.0.0.1:{self.srv.server_address[1]}/prefixwise.entries"
        self.start()

    def run(self):
        self.srv.serve_forever()


def test_clickhouse_sink_posts_json_each_row_in_batches():
    ch = _ClickHouse()
    led = Ledger()
    sink = sink_from_url(ch.url)
    assert isinstance(sink, ClickHouseSink)
    sink.sender.flush_seconds = 0.02
    led.add_sink(sink)
    try:
        for i in range(3):
            led.record(entry(f"r{i}"))
        wait_for(lambda: sum(len(b.splitlines()) for _, _, b in ch.requests) == 3)
        wait_for(lambda: sink.stats()["sent"] == 3)  # the sender counts a batch after it reads the reply
        path, headers, body = ch.requests[0]
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)["query"][0]
        assert query == "INSERT INTO prefixwise.entries FORMAT JSONEachRow"
        assert headers["x-clickhouse-user"] == "writer" and headers["x-clickhouse-key"] == "pw"
        rows = [json.loads(l) for l in body.splitlines()]
        assert rows[0]["request_id"] == "r0" and rows[0]["model"] == "claude-haiku-5-5"
        assert rows[0]["legit"] is None and isinstance(rows[0]["prompt_tokens"], int)
        assert sink.stats()["sent"] == 3 and sink.stats()["dropped"] == 0
    finally:
        led.close_sinks(1)
        ch.srv.shutdown()


def test_a_failing_sink_never_fails_the_ledger(capsys):
    class Bad:
        name = "bad"

        def record(self, entry, at=None):
            raise RuntimeError("warehouse down")

        def close(self, timeout=5.0):
            pass
    led = Ledger()
    led.add_sink(Bad())
    for i in range(3):
        led.record(entry(f"r{i}"))  # must not raise
    assert led.summary()["requests"] == 3
    # The writer thread hands rows to the sinks after the read has returned: wait for it to finish.
    assert led.flush(sinks=True)
    assert capsys.readouterr().err.count("prefixwise:") == 1  # said once


def test_sink_urls(tmp_path):
    assert isinstance(sink_from_url(str(tmp_path / "x.jsonl")), JSONLSink)
    s = sink_from_url("clickhouse://us%40er:p%40ss%25@h:8123/db.t")
    assert (s.sender.backend.user, s.sender.backend.password) == ("us@er", "p@ss%")
    s.close(0.1)
    with pytest.raises(ValueError):
        sink_from_url("clickhouse://host:8123/")  # no table
    with pytest.raises(ValueError):
        sink_from_url("postgres://host/db")
    with pytest.raises(ValueError):
        ClickHouseSink("http://h:8123", "entries; DROP TABLE x")


# The columns of the first ClickHouse DDL in docs/DATA.md (commit 257166b, schema 6): every table made from
# that statement or a later one has them.
FIRST_DDL = {"session_id", "agent_id", "provider", "model", "cause", "prompt_tokens", "cached_tokens",
             "avoidable_tokens", "avoidable_cost", "task_success", "legit", "native_reason", "classifier_version",
             "task_id", "request_id", "completion_tokens", "fixes", "cost", "price_as_of", "status", "error", "api",
             "stream", "uncached_tokens", "cache_write_tokens", "latency_ms", "overhead_ms", "gap_seconds",
             "evidence", "secondary_causes", "divergence_role", "divergence_index", "detail", "cache_ttl_seconds",
             "unread_write_tokens", "unread_write_cost", "schema_version", "recorded_at"}
# Added to the DDL later, each with the schema that added it.
LATER = {"cost_cache_read": 7, "cost_input": 7, "cost_cache_write": 7, "cost_output": 7, "lifetime_evidence": 8,
         "cache_age_seconds": 9, "missed_tokens": 9, "missed_cost": 9, "priced_model": 10,
         "divergence_offset": 11, "divergence_span": 11,
         "instructions_uncached_tokens": 12, "instructions_uncached_cost": 12,
         "rebuild_overhang_tokens": 13, "rebuild_tokens": 13, "rebuild_cost": 13, "compaction_shrink_tokens": 13,
         "compaction_saving_cost": 13, "rebuild_basis": 13, "cache_markers_from": 13, "waited_on": 14,
         "team": 15, "org": 15, "project": 15, "edge": 15}
SET = {"cost_cache_read": 0.5, "cost_input": 0.25, "cost_cache_write": 0.125, "cost_output": 0.0625,
       "lifetime_evidence": 0, "cache_age_seconds": 12.5, "missed_tokens": 900, "missed_cost": 0.003,
       "priced_model": "azure/eu/gpt-6-sol", "divergence_offset": 28_410, "divergence_span": 60,
       "instructions_uncached_tokens": 1697, "instructions_uncached_cost": 0.004,
       "rebuild_overhang_tokens": 2115, "rebuild_tokens": 15545, "rebuild_cost": 0.0018,
       "compaction_shrink_tokens": 966, "compaction_saving_cost": 0.00001, "rebuild_basis": "measured",
       "cache_markers_from": "litellm", "waited_on": "tool:Bash",
       "team": "ml-platform", "org": "acme", "project": "rag", "edge": "litellm/1.113.2"}


def _ddl_text():
    """The column list of the CREATE TABLE in docs/DATA.md."""
    import pathlib
    import re
    text = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "DATA.md").read_text()
    return re.search(r"CREATE TABLE prefixwise\.entries \((.*?)\n\) ENGINE", text, re.DOTALL).group(1)


def _ddl_columns():
    import re
    return {m.group(1): m.group(2) for m in re.finditer(r"(\w+) (Nullable\(\w+\)|\w+)", _ddl_text())}


def test_the_later_columns_are_the_ones_the_first_ddl_lacked_and_are_nullable_with_no_default():
    from dataclasses import fields

    from prefixwise.sinks import _LATER_COLUMNS
    ledger_columns = {f.name for f in fields(LedgerEntry)} | {"recorded_at"}
    assert FIRST_DDL <= ledger_columns
    assert set(_LATER_COLUMNS) == ledger_columns - FIRST_DDL  # a new column has to be listed, with its schema
    assert _LATER_COLUMNS == LATER
    ddl = _ddl_columns()
    assert set(ddl) == ledger_columns  # the DDL in docs/DATA.md has every column
    # Nullable, and no DEFAULT anywhere in the statement: a table that has the column stores NULL (a Nullable
    # column's default) for a row that leaves it out
    assert not {"DEFAULT", "MATERIALIZED", "ALIAS"} & set(_ddl_text().upper().replace(",", " ").split())
    for name in LATER:
        assert ddl[name].startswith("Nullable("), (name, ddl[name])


def test_a_clickhouse_row_leaves_out_each_later_column_while_it_is_empty():
    plain, full = entry("plain"), entry("full")
    for k, v in SET.items():
        setattr(full, k, v)
    row = ClickHouseSink.row(plain, 1.0)
    assert not set(LATER) & set(row)
    assert FIRST_DDL <= set(row)  # the first DDL's columns are sent as before, None included
    assert row["legit"] is None and row["task_id"] is None and row["recorded_at"] == 1.0
    full_row = ClickHouseSink.row(full, 1.0)
    assert {k: full_row[k] for k in LATER} == SET
    # A zero is a value, not an empty column: 0, 0.0, False and "" are sent (False as 0, like every boolean)
    zeros = {"cost_cache_read": 0.0, "cost_input": 0.0, "cost_cache_write": 0.0, "cost_output": 0.0,
             "lifetime_evidence": False, "cache_age_seconds": 0.0, "missed_tokens": 0, "missed_cost": 0.0,
             "priced_model": "", "divergence_offset": 0, "divergence_span": 0,
             "instructions_uncached_tokens": 0, "instructions_uncached_cost": 0.0,
             "rebuild_overhang_tokens": 0, "rebuild_tokens": 0, "rebuild_cost": 0.0, "compaction_shrink_tokens": 0,
             "compaction_saving_cost": 0.0, "rebuild_basis": "", "cache_markers_from": "", "waited_on": "",
             "team": "", "org": "", "project": "", "edge": ""}
    zero = entry("zero")
    for k, v in zeros.items():
        setattr(zero, k, v)
    zero_row = ClickHouseSink.row(zero, 1.0)
    assert set(LATER) <= set(zero_row)
    assert {k: zero_row[k] for k in LATER} == zeros
    assert zero_row["lifetime_evidence"] == 0 and type(zero_row["lifetime_evidence"]) is int
    assert type(zero_row["cost_cache_read"]) is float and type(zero_row["missed_tokens"]) is int


def test_the_clickhouse_body_leaves_them_out_of_a_plain_row_and_keeps_a_set_missed_cost():
    ch = _ClickHouse()
    sink = sink_from_url(ch.url)
    sink.sender.flush_seconds = 0.02
    expired = entry("expired", "ttl_expired")
    expired.missed_tokens, expired.missed_cost = 900, 0.003
    try:
        sink.record(entry("plain"), at=5.0)
        sink.record(expired, at=6.0)
        wait_for(lambda: sum(len(b.splitlines()) for _, _, b in ch.requests) == 2)
        rows = [json.loads(l) for _, _, b in ch.requests for l in b.splitlines()]
        assert [r["request_id"] for r in rows] == ["plain", "expired"]
        assert not set(LATER) & set(rows[0]) and rows[0]["legit"] is None and rows[0]["recorded_at"] == 5.0
        assert rows[1]["missed_cost"] == 0.003 and rows[1]["missed_tokens"] == 900
        assert not (set(LATER) - {"missed_cost", "missed_tokens"}) & set(rows[1])
    finally:
        sink.close(1)
        ch.srv.shutdown()


def test_the_jsonl_sink_keeps_every_key_it_has_always_written(tmp_path):
    """A JSONL file has no schema to refuse a key, and its readers may expect schema 7 to 9's keys on every row,
    as they always were: only a key from schema 10 on is left out while empty."""
    sink = JSONLSink(str(tmp_path / "rows.jsonl"))
    sink.record(entry("plain"), at=1.0)
    sink.close()
    (row,) = [json.loads(l) for l in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert {k for k, s in LATER.items() if s < 10} <= set(row)
    assert all(row[k] is None for k, s in LATER.items() if s < 10)
    assert "priced_model" not in row and "divergence_offset" not in row and "divergence_span" not in row


def test_a_real_clickhouse_table_without_schema_9s_columns_takes_a_plain_row():
    """Against ClickHouse itself (chdb, embedded; not a dependency, so skipped without it): a table made from
    the DDL before schema 9, with input_format_skip_unknown_fields off, takes the body the sink sends for a row
    that has none of schema 9's values, and one with every column of the DDL stores NULL for what the row left
    out. A row with a value for a column the table lacks is still refused (code 117), with its batch."""
    # chdb is not in the `dev` extra, so CI skips this test. To run it: `pip install chdb`, then
    # `python -m pytest -q tests/test_sinks.py -k real_clickhouse`.
    pytest.importorskip("chdb")
    from chdb import session
    s = session.Session()
    ddl = _ddl_columns()
    s.query("CREATE DATABASE IF NOT EXISTS prefixwise")
    old = ", ".join(f"{k} {v}" for k, v in ddl.items() if LATER.get(k, 0) < 9)
    s.query(f"CREATE TABLE prefixwise.old ({old}) ENGINE = MergeTree ORDER BY (model, recorded_at)")
    full = ", ".join(f"{k} {v}" for k, v in ddl.items())
    s.query(f"CREATE TABLE prefixwise.full ({full}) ENGINE = MergeTree ORDER BY (model, recorded_at)")

    ch = _ClickHouse()
    sink = sink_from_url(ch.url)
    sink.sender.flush_seconds = 0.02
    aged = entry("aged")
    aged.cache_age_seconds = 30.0
    try:
        sink.record(entry("first"), at=5.0)
        wait_for(lambda: len(ch.requests) == 1)
        sink.record(aged, at=6.0)
        wait_for(lambda: len(ch.requests) == 2)
    finally:
        sink.close(1)
        ch.srv.shutdown()
    plain_body, aged_body = ch.requests[0][2].decode(), ch.requests[1][2].decode()

    def insert(table, body):
        s.query(f"INSERT INTO prefixwise.{table} SETTINGS input_format_skip_unknown_fields = 0 "
                f"FORMAT JSONEachRow {body}")
    insert("old", plain_body)
    insert("full", plain_body)
    assert s.query("SELECT request_id FROM prefixwise.old", "CSV").bytes().decode().split() == ['"first"']
    got = s.query("SELECT request_id, isNull(cache_age_seconds), isNull(missed_cost), isNull(priced_model), "
                  "isNull(cost_input) FROM prefixwise.full", "CSV").bytes().decode().strip()
    assert got == '"first",1,1,1,1'
    with pytest.raises(Exception, match="Code: 117"):
        insert("old", aged_body)  # a value for a column the table lacks: the table needs that column
    insert("full", aged_body)
    assert s.query("SELECT count() FROM prefixwise.full", "CSV").bytes().decode().strip() == "2"
