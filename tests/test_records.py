"""The turn record (prefixwise.records): the edge → collector boundary.

A record carries everything the collector needs and no prompt text; it survives the wire
(to_dict / from_dict) without changing a verdict; a collector refuses what it cannot read.
"""

import json

import pytest
from test_details import MODEL, USER, a_usage, body, proxy

from prefixwise import metrics
from prefixwise.collector import Collector
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.records import RECORD_VERSION, RecordError, TurnRecord

SECRET = "zqx-the-quick-brown-fox-7f3a"  # a string that appears nowhere but in the prompt


def _rows(ledger):
    with ledger.reader() as c:
        c.row_factory = None
        return c.execute("SELECT session_id, agent_id, provider, model, api, stream, status, error, task_id, cause, "
                         "legit, native_reason, prompt_tokens, cached_tokens, uncached_tokens, cache_write_tokens, "
                         "completion_tokens, avoidable_tokens, avoidable_cost, cost, price_as_of, evidence, detail, "
                         "secondary_causes, divergence_role, divergence_index, cache_ttl_seconds, fixes, "
                         "unread_write_tokens, unread_write_cost, gap_seconds IS NOT NULL, latency_ms IS NOT NULL "
                         "FROM entries ORDER BY id").fetchall()


def _records(p, bodies):
    """Drive a proxy, capturing the records it hands its collector."""
    seen = []
    real = p.collector.ingest

    def spy(rec):
        seen.append(rec)
        return real(rec)
    p.collector.ingest = spy
    for b in bodies:
        p.handle("anthropic", b, {"x-prefixwise-session-id": "s"})
    return seen


def test_a_record_holds_no_prompt_text():
    b = body([{"role": "user", "content": f"please {SECRET} now"}])
    b["system"] = [{"type": "text", "text": f"You know {SECRET}.", "cache_control": {"type": "ephemeral"}}]
    b["tools"] = [{"name": "t", "description": SECRET, "input_schema": {"type": "object", "properties": {}}}]
    # Review finding: request parameters and the cache key can hold text too; they travel as digests.
    b["tool_choice"] = {"type": "tool", "name": f"tool_{SECRET}"}
    b["output_format"] = {"type": "json_schema", "schema": {"description": SECRET}}
    b["prompt_cache_key"] = f"key_{SECRET}"
    p = proxy([a_usage(write5=8_000)])
    [rec] = _records(p, [b])
    wire = json.dumps(rec.to_dict())
    assert SECRET not in wire and "quick" not in wire and "You know" not in wire
    assert set(rec.params) == {"tool_choice", "output_format"} and rec.facts.cache_key
    assert len(rec.blocks) == 3 and all(len(h) == 64 for blk in rec.blocks for h in (blk.raw, blk.canonical, blk.masked))


def test_round_trip_through_the_wire_gives_the_same_rows():
    bodies = [body([USER]), body([USER, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}])]
    bodies[0]["system"][0]["text"] += " Today is 2026-11-07."
    bodies[1]["system"][0]["text"] += " Today is 2026-11-08."  # a volatile change
    usages = [a_usage(write5=8_000), a_usage(write5=8_100, fresh=100)]
    direct = proxy(list(usages))
    recs = _records(direct, bodies)
    wire = [json.loads(json.dumps(r.to_dict())) for r in recs]
    again = Collector(Ledger(), PriceTable.load())
    for d in wire:
        again.ingest(TurnRecord.from_dict(d))
    assert _rows(again.ledger) == _rows(direct.ledger)
    assert _rows(again.ledger)[1][9] == "volatile_system"  # the cause column


def test_the_collector_refuses_what_it_cannot_read():
    good = TurnRecord(provider="openai", api="chat", model="m", session_id="s", agent_id="a", request_id="r").to_dict()
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**good, "version": RECORD_VERSION + 1})
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**good, "extra_field": 1})
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**good, "session_id": ""})
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**good, "blocks": [{"role": "system", "index": 0, "raw": "short", "canonical": "x",
                                                   "masked": "y", "byte_length": 1}]})
    with pytest.raises(RecordError):
        TurnRecord.from_dict("not an object")
    with pytest.raises(RecordError):  # segment digests never travel as a block key (in-process only)
        TurnRecord.from_dict({**good, "blocks": [{"role": "system", "index": 0, "raw": "a" * 64, "canonical": "b" * 64,
                                                   "masked": "c" * 64, "byte_length": 1, "segments": "x/64/1.ab"}]})
    assert TurnRecord.from_dict(good).request_id == "r"


def test_a_failure_record_leaves_a_row_with_no_verdict():
    c = Collector(Ledger(), PriceTable.load())
    rec = TurnRecord(provider="anthropic", api="chat", model=MODEL, session_id="s", agent_id="a", request_id="r",
                     status=502, error="upstream_unreachable")
    e = c.ingest_failure(rec)
    assert e.cause is None and e.status == 502 and e.error == "upstream_unreachable"
    assert metrics.query(c.ledger, ["requests_failed"])[0]["requests_failed"] == 1
    assert c.stats["failures"] == 1 and c.stats["records"] == 0


def test_the_engine_block_size_travels_on_the_record():
    """The proxy puts the block size its KV-event watcher has seen on every record (None until
    seen), it survives the wire, and the collector hands it to the classifier as the read slack."""
    from types import SimpleNamespace
    b = body([{"role": "user", "content": "hi"}])
    p = proxy([a_usage(write5=8_000), a_usage(write5=8_000)])
    [plain] = _records(p, [b])
    assert plain.engine_block is None
    # the block size is the engine's: a watcher stub that has seen 16-token blocks and joins nothing
    p.engine, p.engine_events = "vllm", SimpleNamespace(block_size=16, request_sent=lambda s: None,
                                                        discard=lambda t: None)
    [rec] = _records(p, [b])
    assert rec.engine_block == 16 and TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict()))).engine_block == 16


# -- a large block's segment digests on the wire --------------------------------------------------

LONG_SYSTEM = "\n".join(f"Rule {i:03d}: answer in the house style and cite the handbook section." for i in range(400))


def _module_0_13_2(name):
    """A module of prefixwise as released in 0.13.2 (7a5dcc8), loaded beside today's package (its
    relative imports get today's modules). Skipped where the repository's history is not at hand."""
    import importlib.util
    import os
    import subprocess
    import sys
    try:
        source = subprocess.run(["git", "show", f"7a5dcc8:src/prefixwise/{name}.py"], capture_output=True,
                                text=True, check=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("the 0.13.2 source is not available (no git history)")
    spec = importlib.util.spec_from_loader(f"prefixwise._{name}_0_13_2", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "prefixwise"
    sys.modules[spec.name] = mod  # (dataclasses look their module up)
    try:
        exec(compile(source, f"{name}_0_13_2.py", "exec"), mod.__dict__)
    finally:
        del sys.modules[spec.name]
    return mod


def _records_0_13_2():
    """The record parser of every collector up to 0.13.2: its records.py with its own BlockFingerprint
    (which has no `segments` field, so a block key of that name would be refused)."""
    records = _module_0_13_2("records")
    records.BlockFingerprint = _module_0_13_2("fingerprint").BlockFingerprint
    return records


def _long_record():
    from prefixwise.fingerprint import Fingerprinter
    fp = Fingerprinter()
    return TurnRecord(provider="anthropic", api="chat", model=MODEL, session_id="s", agent_id="a", request_id="r",
                      blocks=[fp.fingerprint_block("system", 0, LONG_SYSTEM), fp.fingerprint_block("user", 1, "hi")])


def test_a_0_13_2_collector_accepts_a_record_with_segment_digests_and_ignores_them():
    rec = _long_record()
    assert rec.blocks[0].segments and not rec.blocks[1].segments
    wire = json.loads(json.dumps(rec.to_dict()))
    assert "segments" not in wire["blocks"][0]  # never a key of its own: 0.13.2 refuses unknown keys
    old = _records_0_13_2().TurnRecord.from_dict(json.loads(json.dumps(wire)))  # no RecordError: not lost
    assert [b.raw for b in old.blocks] == [b.raw for b in rec.blocks]
    assert old.blocks[0].unspaced == rec.blocks[0].unspaced  # the tag it knows is still read
    # the entry stays in `volatile`, where 0.13.2 looks only for the kinds it names: no note changes
    assert any(k.startswith("segments:") for k in old.blocks[0].volatile)
    from prefixwise.classifier import _volatile_kinds
    assert _volatile_kinds(old.blocks, old.blocks) == _volatile_kinds(rec.blocks, rec.blocks)
    # today's collector takes the digests back out of the same dict
    new = TurnRecord.from_dict(wire)
    assert new.blocks[0].segments == rec.blocks[0].segments and new.blocks[0].volatile == rec.blocks[0].volatile


def test_a_malformed_or_oversized_segment_entry_is_refused():
    from prefixwise.fingerprint import SEGMENT_MAX
    from prefixwise.records import SEGMENTS_TAG
    good = _long_record().to_dict()
    entry = next(k for k in good["blocks"][0]["volatile"] if k.startswith(SEGMENTS_TAG))
    salt_id, grain, _ = entry[len(SEGMENTS_TAG):].split("/")
    too_many = ",".join(f"{64 * (i + 1)}.{'a' * 12}" for i in range(SEGMENT_MAX + 1))
    for bad in (SEGMENTS_TAG, SEGMENTS_TAG + "x", f"{SEGMENTS_TAG}{salt_id}/{grain}/{too_many}",
                f"{SEGMENTS_TAG}{salt_id}/63/64.{'a' * 12}",  # not a grain block_segments makes
                f"{SEGMENTS_TAG}{salt_id}/{grain}/128.{'a' * 12},64.{'b' * 12}",  # ends going back
                f"{SEGMENTS_TAG}{salt_id}/{grain}/64.{'A' * 12}"):
        d = json.loads(json.dumps(good))
        d["blocks"][0]["volatile"] = [k for k in d["blocks"][0]["volatile"] if k != entry] + [bad]
        with pytest.raises(RecordError):
            TurnRecord.from_dict(d)
    d = json.loads(json.dumps(good))
    d["blocks"][0]["volatile"].append(entry)  # twice
    with pytest.raises(RecordError):
        TurnRecord.from_dict(d)


def test_segment_digests_grow_a_record_by_a_bounded_amount():
    """At most SEGMENT_MAX (256) digests a block: about 3 kB on the wire for a 30 kB system prompt, and
    under 6 kB for a 1 MB block (at most ~7 kB for any)."""
    from prefixwise.fingerprint import Fingerprinter
    from prefixwise.records import SEGMENTS_TAG

    def growth(text):
        rec = TurnRecord(provider="anthropic", api="chat", model=MODEL, session_id="s", agent_id="a",
                         request_id="r", blocks=[Fingerprinter().fingerprint_block("system", 0, text)])
        [entry] = [k for k in rec.to_dict()["blocks"][0]["volatile"] if k.startswith(SEGMENTS_TAG)]
        return len(json.dumps(entry))

    assert growth(LONG_SYSTEM[:30_000]) <= 3_500
    assert growth("Be concise and kind. " * 50_000) <= 6_000  # ~1 MB


def test_who_placed_the_cache_markers_travels_only_when_known():
    """`cache_markers_from` ("litellm") survives the wire; a record without it carries no key, so a 0.13.2
    collector still reads it (it refuses a record that carries one: upgrade the collector first)."""
    rec = _long_record()
    assert "cache_markers_from" not in rec.to_dict()
    _records_0_13_2().TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict())))
    rec.cache_markers_from = "litellm"
    assert TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict()))).cache_markers_from == "litellm"
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**rec.to_dict(), "cache_markers_from": 1})


def test_an_edges_gateway_note_never_travels():
    """`gateway_note` (the LiteLLM callback's upgrade note) is for a collector in the same process: a record
    carrying one is sent without it, so any collector reads it, and a record that names it is refused."""
    rec = _long_record()
    rec.gateway_note = "upgrade LiteLLM"
    assert "gateway_note" not in rec.to_dict()
    _records_0_13_2().TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict())))
    assert TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict()))).gateway_note is None
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**rec.to_dict(), "gateway_note": "upgrade LiteLLM"})
