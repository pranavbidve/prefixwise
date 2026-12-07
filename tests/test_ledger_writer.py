"""Ledger writes off the request path: the collector classifies and
updates its state under its lock, then hands the row to the ledger's one writer thread, which
commits rows in the order they were handed over, in batches. Readers in the same process see every
row the collector accepted; sinks get a row once it is committed; a row the writer cannot commit is
counted and reported, as the proxy's fail-open path reports one."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading

from test_transport import SESSION, scripted, turns

from prefixwise.collector import Collector
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.proxy import PrefixwiseProxy
from prefixwise.records import TurnRecord


def records(sessions):
    """The three-turn record set (write, hit, system edit) of each session, as a proxy makes them."""
    p = scripted(PrefixwiseProxy(mock=True, collector_url=""), SESSION * len(sessions))
    out = []
    real = p.collector.ingest
    p.collector.ingest = lambda rec: (out.append(rec.to_dict()), real(rec))[1]
    for s in sessions:
        for body, headers in turns(s):
            p.handle("anthropic", dict(body), headers)
    return [TurnRecord.from_dict(r) for r in out]


class BlockedSink:
    """A sink that waits until released: a slow warehouse, or a slow disk behind the ledger."""

    def __init__(self, path):
        self.path, self.release, self.rows, self.committed = path, threading.Event(), [], []

    def record(self, entry, at):
        self.release.wait(10)
        with sqlite3.connect(path_ro(self.path), uri=True) as other:  # another process's view
            self.committed.append(other.execute("SELECT COUNT(*) FROM entries WHERE request_id = ?",
                                                (entry.request_id,)).fetchone()[0])
        self.rows.append(entry.request_id)

    def close(self, timeout):
        pass


def path_ro(path):
    return f"file:{path}?mode=ro"


def test_ingest_does_not_wait_for_the_write_and_sinks_get_the_row_once_committed(tmp_path):
    path = str(tmp_path / "l.db")
    c = Collector(Ledger(path), PriceTable.load())
    sink = BlockedSink(path)
    c.ledger.add_sink(sink)
    recs = records(["s"])
    done = threading.Event()
    threading.Thread(target=lambda: (c.ingest(recs[0]), done.set()), daemon=True).start()
    assert done.wait(5), "ingest waited for the ledger's write"
    # Read-your-writes: a reader in this process sees every row ingested before it, the sink still busy.
    c.ingest(recs[1])
    ids = [r.request_id for r in recs[:2]]
    assert [r["request_id"] for r in c.ledger.turns("s")] == ids
    assert c.ledger.get_request(recs[1].request_id)["cause"] == "none"
    assert sink.rows == []
    sink.release.set()
    c.ledger.close_sinks()
    assert sink.rows == ids and sink.committed == [1, 1]


def causes_by_session(path):
    with sqlite3.connect(path_ro(path), uri=True) as conn:  # a connection of its own: what another process sees
        got = {}
        for session, cause, rid in conn.execute("SELECT session_id, cause, request_id FROM entries ORDER BY id"):
            got.setdefault(session, []).append((cause, rid))
    return got


def test_concurrent_ingest_keeps_each_conversations_rows_in_order_and_close_loses_none(tmp_path):
    path = str(tmp_path / "l.db")
    sessions = [f"s{i}" for i in range(24)]
    recs = records(sessions)
    c = Collector(Ledger(path), PriceTable.load())
    per_thread = [recs[i:i + 3] for i in range(0, len(recs), 3)]  # one conversation, in order, per thread

    def run(rs):
        for r in rs:
            c.ingest(r)
    threads = [threading.Thread(target=run, args=(rs,)) for rs in per_thread]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    c.ledger.close_sinks()  # what the proxy's close calls
    got = causes_by_session(path)
    assert sorted(got) == sorted(sessions)
    for s, rs in zip(sessions, per_thread):
        assert [rid for _, rid in got[s]] == [r.request_id for r in rs]  # row order = classification order
        assert [cause for cause, _ in got[s]][:2] == ["first_write", "none"]
        assert got[s][2][0] not in ("first_write", "none", None)  # the system edit, judged against turn 2


def test_rows_still_queued_when_the_process_exits_are_written(tmp_path):
    path = str(tmp_path / "l.db")
    recs = records(["a", "b"])
    script = ("import json, sys\n"
              "from prefixwise.collector import Collector\n"
              "from prefixwise.ledger import Ledger\n"
              "from prefixwise.pricing import PriceTable\n"
              "from prefixwise.records import TurnRecord\n"
              "c = Collector(Ledger(sys.argv[1], writer=True), PriceTable.load())\n"
              "for r in json.load(sys.stdin):\n"
              "    c.ingest(TurnRecord.from_dict(r))\n")  # and exits without closing anything
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, "-c", script, path], input=json.dumps([r.to_dict() for r in recs]),
                   text=True, check=True, env=env, timeout=60)
    shutil.copy(path, tmp_path / "copy.db")  # the file alone, without its write-ahead log, holds them
    got = causes_by_session(str(tmp_path / "copy.db"))
    assert [rid for _, rid in got["a"] + got["b"]] == [r.request_id for r in recs]


def refusing(ledger, refuse: bool):
    """A ledger that refuses writes (as a full disk would) or takes them again."""
    with ledger._lock:
        ledger.conn.execute(f"PRAGMA query_only = {int(refuse)}")


def test_a_row_the_ledger_refuses_is_counted_and_reported_and_ingest_still_answers(tmp_path, capsys):
    path = str(tmp_path / "l.db")
    c = Collector(Ledger(path), PriceTable.load())
    first, second, third = records(["s"])
    c.ingest(first)
    refusing(c.ledger, True)
    verdict, _ = c.ingest(second)  # the edge gets its verdict: the write happens after
    assert verdict["cause"] == "none"
    assert [r["request_id"] for r in c.ledger.turns("s")] == [first.request_id]
    assert c.stats["unwritten"] == 1
    assert f"request {second.request_id} not recorded" in capsys.readouterr().err
    refusing(c.ledger, False)
    c.ingest(third)  # the rows after it are kept, and judged against it
    rows = c.ledger.turns("s")
    assert [r["request_id"] for r in rows] == [first.request_id, third.request_id]
    assert rows[1]["cause"] not in ("first_write", "none", None)


def test_a_batch_whose_rows_are_refused_fails_and_its_retry_writes_the_rows_it_judged(tmp_path):
    """Over the wire (POST /api/v1/ingest, the record log), a batch is answered once its rows are
    committed, so an edge's retry or an unacknowledged log entry covers a row the ledger refused. The
    retry writes the row judged the first time: the conversation's state has moved on since."""
    path = str(tmp_path / "l.db")
    c = Collector(Ledger(path), PriceTable.load())
    recs = records(["s"])
    refusing(c.ledger, True)
    try:
        c.ingest_many([r.to_dict() for r in recs])
        assert False, "the refused rows must fail the batch"
    except RuntimeError as exc:
        assert "3 row(s)" in str(exc)
    refusing(c.ledger, False)
    assert c.ingest_many([r.to_dict() for r in recs]) == {"accepted": 3, "duplicates": 0, "rejected": []}
    with sqlite3.connect(path_ro(path), uri=True) as other:  # committed before ingest_many answered
        causes = [r[0] for r in other.execute("SELECT cause FROM entries ORDER BY id")]
    assert causes[:2] == ["first_write", "none"] and len(causes) == 3
    assert c.ingest_many([r.to_dict() for r in recs])["duplicates"] == 3
