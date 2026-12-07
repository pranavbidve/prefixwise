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
import time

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


def test_a_reader_that_commits_the_queue_leaves_the_sinks_to_the_writer(tmp_path):
    """Found flaky: a read that commits a row before the writer thread got to it handed the row to the
    sinks on the reader's own thread, so a slow sink stalled the reader (a report, GET /requests/<id>,
    a collector answering an edge's batch). The reader commits; the writer thread delivers."""
    from prefixwise.ledger import LedgerEntry

    path = str(tmp_path / "l.db")
    led = Ledger(path)
    sink = BlockedSink(path)
    led.add_sink(sink)
    with led._lock:  # the writer thread cannot commit yet: the read below, on this thread, commits the row
        led.record(LedgerEntry("s", "a", "openai", "m", "none", 1, 0, 0, None, request_id="r1"))
        started = time.monotonic()
        assert led.get_request("r1")["cause"] == "none"
        assert time.monotonic() - started < 2, "the read waited for a sink"
    assert sink.rows == []
    sink.release.set()
    led.close_sinks()
    assert sink.rows == ["r1"] and sink.committed == [1]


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




def _finishes(target, timeout: float) -> bool:
    """Run `target` on a daemon thread: whether it returned within `timeout` (a regression that waits
    on a held lock then fails the test instead of hanging it)."""
    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    return not t.is_alive()

def _child(script: str, *args, timeout: float = 60) -> subprocess.CompletedProcess:
    """Run `script` in a child Python with this checkout's prefixwise first on the path. A regression
    that deadlocks (here or at the child's exit) fails on the timeout instead of hanging the suite."""
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    try:
        return subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, env=env,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        raise AssertionError(f"the child did not finish within {timeout} s (deadlocked or waiting forever)") from None


def test_two_ledgers_on_one_file_read_from_two_threads_without_deadlock(tmp_path):
    """Each read commits what any Ledger on the same file has queued here (read-your-writes). Two
    Ledgers read from two threads while both have rows queued must not wait on each other's lock."""
    script = ("import sys, threading\n"
              "from prefixwise.fixes import breakpoints_paid\n"
              "from prefixwise.ledger import Ledger, LedgerEntry\n"
              "a, b = Ledger(sys.argv[1]), Ledger(sys.argv[1])\n"
              "def reads(mine, other, tag):\n"
              "    for i in range(300):\n"
              "        other.record(LedgerEntry('s', 'a', 'openai', 'm', 'none', 1, 0, 0, None, request_id=f'{tag}{i}'))  # the other's writer busy\n"
              "        breakpoints_paid(mine)  # a read that holds this ledger's lock (fixes.py)\n"
              "ts = [threading.Thread(target=reads, args=(a, b, 'x')), threading.Thread(target=reads, args=(b, a, 'y'))]\n"
              "for t in ts: t.start()\n"
              "for t in ts: t.join()\n"
              "print(len(Ledger(sys.argv[1]).request_ids()))\n")
    done = _child(script, str(tmp_path / "l.db"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "600"


def test_flush_returns_under_sustained_writes_once_the_rows_recorded_before_it_are_committed(tmp_path, monkeypatch):
    """A read (and `ingest_many`) waits for the rows recorded before it, not for a queue that writers
    keep filling: under sustained writes it still returns."""
    import prefixwise.ledger
    from test_ledger import entry

    # Writers that stay below the queue's bound never commit it themselves: the queue only empties
    # when they pause, which here they never do.
    monkeypatch.setattr(prefixwise.ledger, "WRITE_QUEUE", 10**9)
    path = str(tmp_path / "l.db")
    led = Ledger(path)
    stop = threading.Event()

    def write(tag):
        i = 0
        while not stop.is_set():
            led.record(entry(request_id=f"{tag}{i}"))
            i += 1
    writers = [threading.Thread(target=write, args=(f"w{n}-",), daemon=True) for n in range(4)]
    for w in writers:
        w.start()
    try:
        led.record(entry(request_id="mine"))
        seen = []
        flushed = threading.Thread(target=lambda: seen.append(led.get_request("mine")), daemon=True)
        flushed.start()
        flushed.join(10)
        assert not flushed.is_alive(), "the read waited for rows recorded after it"
        assert seen[0]["request_id"] == "mine"
    finally:
        stop.set()
        for w in writers:
            w.join()
        led.flush()


def test_the_exit_flush_leaves_the_connection_open_for_threads_still_using_it(tmp_path):
    """At exit the queue is committed, but the connection is not closed under code that may still use
    it (a daemon thread serving a request, an exit handler that runs after the ledger's). The file alone
    still holds every row."""
    path = str(tmp_path / "l.db")
    script = ("import atexit, sys\n"
              "atexit.register(lambda: print(len(led.request_ids())))  # registered first: runs after the ledger's\n"
              "from prefixwise.ledger import Ledger, LedgerEntry\n"
              "led = Ledger(sys.argv[1], writer=True)\n"
              "for i in range(5):\n"
              "    led.record(LedgerEntry('s', 'a', 'openai', 'm', 'none', 1, 0, 0, None, request_id=f'r{i}'))\n")
    done = _child(script, path)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert done.stdout.strip() == "5"
    shutil.copy(path, tmp_path / "copy.db")  # without its write-ahead log
    with sqlite3.connect(path_ro(str(tmp_path / "copy.db")), uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 5


def test_every_collector_on_one_ledger_hears_of_a_refused_row(tmp_path):
    """A second Collector on the same Ledger does not silently take the refused-row callback over: the
    first still counts the rows the ledger refuses (/health ingest.unwritten)."""
    led = Ledger(str(tmp_path / "l.db"))
    first, second = Collector(led, PriceTable.load()), Collector(led, PriceTable.load())
    refusing(led, True)
    first.ingest(records(["s"])[0])
    led.flush()
    assert first.stats["unwritten"] == 1


def test_a_full_queue_on_a_stalled_disk_does_not_hold_the_collector_lock(tmp_path, monkeypatch):
    """Past WRITE_QUEUE rows, `ingest` waits for the queue to be committed (backpressure), but outside
    the collector's lock: the commit (and the sinks after it) never stall the collector's other callers."""
    import time

    import prefixwise.ledger

    monkeypatch.setattr(prefixwise.ledger, "WRITE_QUEUE", 2)
    path = str(tmp_path / "l.db")
    c = Collector(Ledger(path), PriceTable.load())
    recs = records(["a", "b"])
    disk = sqlite3.connect(path, isolation_level=None)
    disk.execute("BEGIN IMMEDIATE")  # another process holds the write lock: every commit waits
    ingesting = threading.Thread(target=lambda: [c.ingest(r) for r in recs[:4]], daemon=True)
    try:
        ingesting.start()
        time.sleep(0.5)  # the writer is stuck on its first row; the third row reaches WRITE_QUEUE
        assert _finishes(lambda: c.stitched_opening("resp-unknown"), 3), "backpressure held the collector's lock"
    finally:
        disk.rollback()
        disk.close()
    ingesting.join(30)
    assert len(c.ledger.request_ids()) == 4


def test_a_row_refused_for_its_value_is_counted_once_and_not_asked_for_again(tmp_path, capsys):
    """A row SQLite cannot store (a token count past its integer range) is refused on every attempt:
    retrying it cannot help. It is counted and reported, and the batch answers, so an edge or the
    record log does not send it again forever."""
    c = Collector(Ledger(str(tmp_path / "l.db")), PriceTable.load())
    rec = records(["s"])[0].to_dict()
    rec["usage"] = {**rec["usage"], "input_tokens": 10**20}
    assert c.ingest_many([rec])["accepted"] == 1
    assert c.stats["unwritten"] == 1
    assert f"request {rec['request_id']} not recorded" in capsys.readouterr().err
    assert c.ingest_many([rec])["duplicates"] == 1  # sent again anyway: nothing more to try
    assert c.stats["unwritten"] == 1
