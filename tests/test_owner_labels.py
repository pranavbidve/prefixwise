"""Owner labels (team, org, project) on every row, from what the edge already knows.

A platform team's gateway knows which team sent each request; the row records it, so waste can be put down to its
owner (GLOSSARY.md: Owner). A label is the customer's own word, stored as given, or dropped when it is not a plain
label; a row with no owner still counts.
"""

import json

import pytest

from prefixwise.proxy import PrefixwiseProxy

OWNER = ("team", "org", "project")


def _ask(p, headers=None, provider="openai"):
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    return p.handle(provider, body, headers or {})


def _owner(p):
    with p.ledger.reader() as c:
        return [tuple(r) for r in c.execute("SELECT team, org, project FROM entries ORDER BY id")]


def test_the_proxy_records_the_owner_its_headers_name():
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    _ask(p, {"X-Prefixwise-Team": "ml-platform", "X-Prefixwise-Org": "acme", "X-Prefixwise-Project": "search.v2"})
    _ask(p, {"x-prefixwise-team": "payments"})
    _ask(p)
    p.ledger.flush()
    assert _owner(p) == [("ml-platform", "acme", "search.v2"), ("payments", None, None), (None, None, None)]


@pytest.mark.parametrize("bad", ["two words", "x" * 65, "a/b", "naïve", "", "team:x"])
def test_a_label_that_is_not_a_plain_label_is_dropped_not_rewritten(bad):
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    _ask(p, {"X-Prefixwise-Team": bad, "X-Prefixwise-Org": "acme"})
    p.ledger.flush()
    assert _owner(p) == [(None, "acme", None)]  # the request is still recorded, its good labels kept


class _Upstream:
    """An OpenAI-compatible server that keeps the headers of each request it is sent."""

    def __init__(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        self.headers = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                outer.headers.append({k.lower(): v for k, v in self.headers.items()})
                b = json.dumps({"id": "chatcmpl-x", "object": "chat.completion", "created": 0, "model": "gpt-5.6",
                                "choices": [{"index": 0, "finish_reason": "stop",
                                             "message": {"role": "assistant", "content": "ok"}}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11,
                                          "prompt_tokens_details": {"cached_tokens": 0}}}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


def test_wrap_records_the_owner_its_headers_name_and_does_not_send_them_to_the_provider():
    openai = pytest.importorskip("openai")
    import prefixwise
    from prefixwise.sdk import Recorder
    up = _Upstream()
    rec = Recorder(":memory:")
    client = prefixwise.wrap(openai.OpenAI(base_url=up.url, api_key="sk-test"), recorder=rec)
    msgs = [{"role": "user", "content": "hi"}]
    client.chat.completions.create(model="gpt-5.6", messages=msgs,
                                   extra_headers={"X-Prefixwise-Team": "ml-platform", "X-Prefixwise-Project": "rag",
                                                  "X-Other": "kept"})
    client.chat.completions.create(model="gpt-5.6", messages=msgs)
    up.server.shutdown()
    rec.ledger.flush()
    with rec.ledger.reader() as c:
        assert [tuple(r) for r in c.execute("SELECT team, org, project FROM entries ORDER BY id")] == [
            ("ml-platform", None, "rag"), (None, None, None)]
    assert not any(k.startswith("x-prefixwise-") for h in up.headers for k in h)
    assert up.headers[0]["x-other"] == "kept"


# -- across the wire, to a collector elsewhere ------------------------------------------------------------------------

def _records_0_15_0():
    """The record parser of a 0.15.0 collector (d356079, the 0.15.0 release), loaded beside today's package. Skipped
    where the repository's history is not at hand."""
    import importlib.util
    import os
    import subprocess
    import sys
    try:
        source = subprocess.run(["git", "show", "d356079:src/prefixwise/records.py"], capture_output=True, text=True,
                                check=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("the 0.15.0 source is not available (no git history)")
    spec = importlib.util.spec_from_loader("prefixwise._records_0_15_0", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "prefixwise"
    sys.modules[spec.name] = mod
    try:
        exec(compile(source, "records_0_15_0.py", "exec"), mod.__dict__)
    finally:
        del sys.modules[spec.name]
    return mod


def _wire_records(headers):
    """The records a proxy hands its collector for two turns of one conversation, as they cross the wire."""
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    seen, real = [], p.collector.ingest
    p.collector.ingest = lambda rec: (seen.append(json.loads(json.dumps(rec.to_dict()))), real(rec))[1]
    _ask(p, {"x-prefixwise-session-id": "s", **headers})
    return seen


def test_the_owner_and_the_edge_reach_a_collector_elsewhere():
    from prefixwise.collector import Collector
    from prefixwise.ledger import Ledger
    from prefixwise.pricing import PriceTable
    from prefixwise.records import TurnRecord
    [wire] = _wire_records({"X-Prefixwise-Team": "ml-platform", "X-Prefixwise-Project": "rag"})
    assert not set(wire) & {"team", "org", "project", "edge"}  # never fields: a 0.15.0 collector refuses those
    assert {"team:ml-platform", "project:rag"} <= set(wire["blocks"][0]["volatile"])
    led = Ledger(":memory:")
    Collector(led, PriceTable.load()).ingest(TurnRecord.from_dict(wire))
    led.flush()
    with led.reader() as c:
        row = c.execute("SELECT team, org, project, edge FROM entries").fetchone()
    assert tuple(row)[:3] == ("ml-platform", None, "rag") and row[3].startswith("prefixwise-proxy/")


def test_a_0_15_0_collector_still_accepts_a_record_that_names_its_owner():
    [wire] = _wire_records({"X-Prefixwise-Team": "ml-platform", "X-Prefixwise-Org": "acme"})
    old = _records_0_15_0().TurnRecord.from_dict(wire)  # no RecordError: the record is not lost
    assert old.request_id == wire["request_id"]


@pytest.mark.parametrize("bad", ["team:two words", "team:", "edge:a/b/c", "org:" + "x" * 65])
def test_a_malformed_owner_tag_is_refused(bad):
    from prefixwise.records import RecordError, TurnRecord
    [wire] = _wire_records({})
    wire["blocks"][0]["volatile"].append(bad)
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)


@pytest.mark.parametrize("field", ["team", "org", "project", "edge"])
def test_an_owner_sent_as_a_record_field_is_refused(field):
    from prefixwise.records import RecordError, TurnRecord
    [wire] = _wire_records({})
    with pytest.raises(RecordError):
        TurnRecord.from_dict({**wire, field: "x"})


# -- reading it back: metrics, the API and the report -------------------------------------------------------------------

def _ledger(tmp_path):
    from prefixwise.ledger import Ledger, LedgerEntry
    led = Ledger(str(tmp_path / "l.db"))
    for team, avoidable, edge in (("ml-platform", 800, "litellm/1.113.2"), ("ml-platform", 100, "litellm/1.114.0"),
                                  ("payments", 50, "litellm/1.114.0"), (None, 300, None)):  # (an older row)
        led.record(LedgerEntry(session_id="s", agent_id="a", provider="openai", model="gpt-5.6", cause="volatile_system",
                               prompt_tokens=1000, cached_tokens=0, avoidable_tokens=avoidable, avoidable_cost=None,
                               legit=False, team=team, edge=edge))
    led.flush()
    return led


def test_metrics_group_and_filter_by_owner_and_edge_and_keep_rows_with_no_owner(tmp_path):
    from prefixwise import metrics
    led = _ledger(tmp_path)
    by_team = {r["team"]: r["avoidable_tokens"] for r in metrics.query(led, ["avoidable_tokens"], by="team")}
    assert by_team == {"ml-platform": 900, "payments": 50, None: 300}  # no owner: a group of its own, not dropped
    assert metrics.query(led, ["requests"], filters={"team": "ml-platform", "edge": "litellm/1.114.0"})[0]["requests"] == 1
    by_edge = {r["edge"]: r["requests"] for r in metrics.query(led, ["requests"], by="edge")}
    assert by_edge == {"litellm/1.113.2": 1, "litellm/1.114.0": 2, None: 1}
    for dim in ("org", "project"):
        assert metrics.query(led, ["requests"], by=dim)[0]["requests"] == 4


def test_the_api_breaks_down_by_team(tmp_path):
    from types import SimpleNamespace

    from prefixwise import api
    led = _ledger(tmp_path)
    status, got = api.get(SimpleNamespace(ledger=led), "/api/v1/breakdown", "by=team&metrics=requests&edge=litellm/1.114.0")
    assert status == 200 and {r["team"]: r["requests"] for r in got["rows"]} == {"ml-platform": 1, "payments": 1}


@pytest.mark.parametrize("by, empty", [("team", "(no team)"), ("org", "(no org)"), ("project", "(no project)"),
                                       ("edge", "(no edge)")])
def test_report_by_an_owner_shows_rows_with_none_and_says_so(tmp_path, capsys, by, empty):
    from prefixwise.cli import main
    _ledger(tmp_path)
    assert main(["report", "--ledger", str(tmp_path / "l.db"), "--by", by]) == 0
    out = capsys.readouterr().out
    assert empty in out and "(none)" not in out
    if by == "team":
        assert "ml-platform" in out and "payments" in out


def test_a_failure_keeps_its_owner_and_edge_across_the_wire_and_a_0_15_0_collector_still_accepts_it():
    """A failure record has no prompt blocks; its owner and edge ride on one block made to carry them, so a team's
    errors are counted as that team's at a collector elsewhere too."""
    from prefixwise.collector import Collector
    from prefixwise.ledger import Ledger
    from prefixwise.pricing import PriceTable
    from prefixwise.records import TurnRecord
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    seen, real = [], p.collector.ingest_failure
    p.collector.ingest_failure = lambda rec: (seen.append(json.loads(json.dumps(rec.to_dict()))), real(rec))[1]
    ctx = p.prepare("openai", {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    {"X-Prefixwise-Team": "ml-platform", "X-Prefixwise-Org": "acme"})
    p.record_failure(ctx, 502, error="upstream_unreachable")
    [wire] = seen
    old = _records_0_15_0().TurnRecord.from_dict(json.loads(json.dumps(wire)))
    assert old.failed  # a 0.15.0 collector sends it to its failure path, which never reads blocks
    rec = TurnRecord.from_dict(wire)
    assert rec.blocks == [] and (rec.team, rec.org, rec.project) == ("ml-platform", "acme", None)
    led = Ledger(":memory:")
    Collector(led, PriceTable.load()).ingest_many([wire])
    led.flush()
    with led.reader() as c:
        row = c.execute("SELECT team, org, edge, status FROM entries").fetchone()
    assert tuple(row)[:2] == ("ml-platform", "acme") and row[2].startswith("prefixwise-proxy/") and row[3] == 502


def test_a_carrier_block_on_a_record_that_did_not_fail_is_refused():
    from prefixwise.records import RecordError, TurnRecord
    [wire] = _wire_records({})
    wire["blocks"] = [{"role": "carrier", "index": 0, "raw": "0" * 64, "canonical": "0" * 64, "masked": "0" * 64,
                       "byte_length": 0, "volatile": ["team:x"]}]
    with pytest.raises(RecordError):
        TurnRecord.from_dict(wire)
