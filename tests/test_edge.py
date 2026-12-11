"""The edge on every row (GLOSSARY.md: Edge): which program recorded the request, with its version, so a change in
caching can later be laid beside a change of the gateway or of Prefixwise."""

import json
import random

import pytest

import prefixwise
from prefixwise.ledger import Ledger
from prefixwise.proxy import PrefixwiseProxy

V = prefixwise.__version__


def _edges(led):
    led.flush()
    with led.reader() as c:
        return [r[0] for r in c.execute("SELECT edge FROM entries ORDER BY id")]


def test_the_proxy_names_itself_with_its_version_on_verdicts_and_failures():
    p = PrefixwiseProxy(mock=True, ledger_path=":memory:")
    p.handle("openai", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, {})
    ctx = p.prepare("openai", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, {})
    p.record_failure(ctx, 502, error="upstream_unreachable")
    assert _edges(p.ledger) == [f"prefixwise-proxy/{V}"] * 2


def test_wrap_and_a_recorder_name_themselves():
    from prefixwise.sdk import Recorder
    rec = Recorder(":memory:")
    rec.record("openai", {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
               {"id": "x", "model": "m", "usage": {"prompt_tokens": 10, "completion_tokens": 1}})
    rec.record_failure("openai", {"model": "m", "messages": []}, status=499, error="client_disconnected")
    assert _edges(rec.ledger) == [f"prefixwise-wrap/{V}"] * 2


def test_the_vllm_middleware_names_itself():
    from test_asgi import FakeEngine, call, middleware, openai_payload
    mw = middleware(FakeEngine([("json", openai_payload(0))]))
    call(mw, "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, {})
    assert _edges(mw.proxy.ledger) == [f"prefixwise-asgi/{V}"]


def test_an_imported_gateway_log_is_import_gateway(tmp_path):
    from test_gateway_import import T0, _response
    from test_invariants import _body

    from prefixwise.gateway_import import read_log, replay
    log = tmp_path / "g.jsonl"
    log.write_text(json.dumps({"start_time": T0, "latency_ms": 500, "request": _body(random.Random(1), "openai", 1, 1, None),
                               "response": _response("openai", 0, 2_000, 0)}))
    entries, _ = read_log(log)
    replay(entries, str(tmp_path / "l.db"))
    assert _edges(Ledger(str(tmp_path / "l.db"))) == ["import-gateway"]


def test_imported_agent_logs_name_their_importer(tmp_path):
    from test_import_claude_code import build as claude_code_log
    from test_import_codex import build as codex_log

    from prefixwise.importers import import_claude_code, import_codex
    claude_code_log(tmp_path / "cc")
    codex_log(tmp_path / "cx")
    led = Ledger()
    import_claude_code(tmp_path / "cc", led)
    assert set(_edges(led)) == {"import-claude-code"}
    led = Ledger()
    import_codex(tmp_path / "cx", led)
    assert set(_edges(led)) == {"import-codex"}
