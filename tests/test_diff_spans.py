"""Where inside a large block the prompt changed: when a system prompt or a tool of 2 KB or
more changes, the ledger records the byte range of the first changed segment, and `report --session`
shows it (`system[0] @ 28,410–28,470 B`). The segment digests are keyed with a random salt that lives
only in the edge's process: a turn fingerprinted under another salt (an edge restart) gets no range,
never a wrong one."""

import json

from test_proxy import FakeUpstream, post, run_proxy

from prefixwise import fingerprint
from prefixwise.cli import main

MODEL = "claude-sonnet-5-5"
MISS = {"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 9000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                  "output_tokens": 1}}
LINES = [f"Rule {i:03d}: always answer in the house style and cite the handbook section that applies here."
         for i in range(330)]
SYSTEM = "\n".join(LINES)  # ~30 KB
EDITED = SYSTEM.replace("Rule 310: always", "Rule 310: never")


def _body(system: str, question: str) -> dict:
    return {"model": MODEL, "max_tokens": 16, "session_id": "s", "system": system,
            "messages": [{"role": "user", "content": question}]}


def _two_turns(tmp_path, between=None):
    up = FakeUpstream(payload=MISS)
    path = str(tmp_path / "l.db")
    proxy, server, port = run_proxy(upstream_url=up.url, api_key="k", ledger_path=path)
    try:
        assert post(port, "/v1/messages", _body(SYSTEM, "q1"))[0] == 200
        if between:
            between()
        assert post(port, "/v1/messages", _body(EDITED, "q1"))[0] == 200
    finally:
        server.shutdown()
        up.server.shutdown()
    return path, proxy.ledger.turns("s")


def test_a_late_edit_in_a_long_system_prompt_is_located_to_a_short_byte_range(tmp_path, capsys):
    assert len(SYSTEM.encode()) > 29_000
    path, turns = _two_turns(tmp_path)
    row = turns[1]
    assert row["divergence_role"] == "system" and row["divergence_index"] == 0
    # The block as fingerprinted is its JSON (the string in quotes, line breaks escaped): the first
    # changed byte is where "never" starts in it.
    at = json.dumps(EDITED).index("never")
    off, span = row["divergence_offset"], row["divergence_span"]
    assert off is not None and off <= at < off + span, (off, span, at)
    assert 0 < span <= 256  # a segment, not the block
    assert row["first_changed"] == f"system[0] @ {off:,}–{off + span:,} B"
    assert turns[0]["divergence_offset"] is None  # a first turn: nothing compared

    assert main(["report", "--ledger", path, "--session", "s"]) == 0
    assert f"system[0] @ {off:,}–{off + span:,} B" in capsys.readouterr().out


def test_a_turn_fingerprinted_under_another_salt_gets_no_range(tmp_path, monkeypatch):
    def restart():  # what a restarted edge has: a new salt and a new salt id
        monkeypatch.setattr(fingerprint, "_SEGMENT_SALT", b"another process's salt")
        monkeypatch.setattr(fingerprint, "SEGMENT_SALT_ID", "0123456789abcdef")

    _, turns = _two_turns(tmp_path, between=restart)
    row = turns[1]
    assert row["divergence_role"] == "system" and row["divergence_index"] == 0  # the block is still named
    assert row["divergence_offset"] is None and row["divergence_span"] is None
    assert row["first_changed"] == "system[0]"


# -- from a remote edge: the segment digests travel in the record's `volatile` list ----------------

def _remote_turns(rewrite=None):
    """Two turns through an edge and `collect` (the HTTP transport): the long system prompt, then
    its late edit. rewrite(record dict) may change each record on its way, as another edge would
    have sent it. Returns the collector's ledger rows of the session."""
    from test_transport import collector_server, scripted, wait_for

    from prefixwise.proxy import PrefixwiseProxy

    coll, srv, url = collector_server()
    edge = scripted(PrefixwiseProxy(upstream_url="http://unused", api_key="k", collector_url=url),
                    [MISS["usage"], MISS["usage"]])
    if rewrite:
        send = edge.collector.sender.send
        edge.collector.sender.send = lambda d: send(rewrite(d))
    try:
        for system in (SYSTEM, EDITED):
            edge.handle("anthropic", _body(system, "q1"), {"x-prefixwise-session-id": "s"})
        wait_for(lambda: coll.collector.stats["records"] == 2)
        edge.close()
        return coll.ledger.turns("s")
    finally:
        srv.shutdown()


def test_a_late_edit_sent_by_a_remote_edge_is_located_on_the_collector():
    row = _remote_turns()[1]
    at = json.dumps(EDITED).index("never")
    off, span = row["divergence_offset"], row["divergence_span"]
    assert row["divergence_role"] == "system" and off is not None and off <= at < off + span, (off, span, at)
    assert 0 < span <= 256
    assert row["first_changed"] == f"system[0] @ {off:,}–{off + span:,} B"


def test_a_record_from_an_older_edge_gives_the_block_and_no_range():
    def as_0_13_2_sent_it(d):  # no segment data: the volatile kinds and the unspaced hash only
        for b in d["blocks"]:
            b["volatile"] = [k for k in b["volatile"] if k in ("date", "time", "id", "path", "number")
                             or k.startswith("unspaced:")]
        return d

    row = _remote_turns(as_0_13_2_sent_it)[1]
    assert row["divergence_role"] == "system" and row["divergence_index"] == 0
    assert row["divergence_offset"] is None and row["divergence_span"] is None
    assert row["first_changed"] == "system[0]"


def test_segment_digests_count_toward_the_snapshot_byte_budget(monkeypatch):
    """A record from a remote edge brings its own copy of each large block's digests (~2.3 kB for a
    30 kB system prompt), which the collector keeps with the session's snapshot: the snapshot byte
    budget counts them, so the same budget holds fewer such sessions than ones without them."""
    from test_classifier_verdicts import T0, Edge, collector

    from prefixwise import collector as module
    from prefixwise.records import TurnRecord

    edge = Edge()
    wires = [edge.record("anthropic", _body(SYSTEM.replace("Rule 000", f"Rule {i}"), "q1"),
                         {"x-prefixwise-session-id": f"s{i}"}, T0 + 10 * i, T0 + 10 * i + 5, MISS["usage"]).to_dict()
             for i in range(20)]

    def kept(with_digests):
        sink = collector()
        for d in wires:
            d = json.loads(json.dumps(d))
            if not with_digests:  # as an edge of 0.13.2 sent it
                for b in d["blocks"]:
                    b["volatile"] = [k for k in b["volatile"] if not k.startswith("segments:")]
            sink.ingest(TurnRecord.from_dict(d))
        return len(sink.last_snapshot)

    # room for the 20 sessions' blocks at the per-block estimate alone (two blocks a turn)
    monkeypatch.setattr(module, "SNAPSHOT_BYTES", 20 * 2 * (module.BLOCK_BYTES + 8))
    assert kept(with_digests=False) == 20
    assert kept(with_digests=True) <= 10  # each turn's digests take more than its two blocks
