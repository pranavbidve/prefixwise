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
