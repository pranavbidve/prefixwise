"""A model id answered by another model than the compared turn's (#259): the provider or a gateway switched
the model (a deprecated Gemini id re-routed, a router's pick, a harness's forced upgrade), not the client.
model_switch, legitimate, with the provider_switched detail; never when the response names no model, on a
hit, on a server-side fallback (already its own case), or when the answering model stayed the same."""

import pytest

from prefixwise.collector import Collector
from prefixwise.fingerprint import Fingerprinter
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.proxy import extract_blocks
from prefixwise.records import TurnRecord

SYSTEM = "You are a careful agent.\n" + "Rule: check twice.\n" * 300
FP = Fingerprinter()


def _body(turns: int) -> dict:
    messages = [{"role": "system", "content": SYSTEM}]
    for i in range(turns):
        messages += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]
    messages.append({"role": "user", "content": "go on"})
    return {"model": "gpt-5.6-luna", "messages": messages}


def _turn(i: int, answered: str | None, cached: int, **over) -> TurnRecord:
    usage = {"prompt_tokens": 4000 + 20 * i, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": cached}}
    kw = dict(provider="openai", api="chat", model="gpt-5.6-luna", session_id="s", agent_id="a", request_id=f"r{i}",
              blocks=FP.fingerprint_blocks(extract_blocks(_body(i), "openai")), usage=usage, response_model=answered,
              sent_at=1_000.0 + 10 * i, done_at=1_001.0 + 10 * i)
    kw.update(over)
    return TurnRecord(**kw)


def _run(*turns):
    c = Collector(Ledger(":memory:"), PriceTable.load(""))
    return [c.ingest(t)[1] for t in turns]


def test_the_same_id_answered_by_another_model_is_a_switch_the_client_did_not_make():
    rows = _run(_turn(0, "gpt-5.6-luna-2026-11-01", 0), _turn(1, "gpt-5.6-luna-2026-11-01", 3968),
                _turn(2, "gpt-6-luna-2026-12-01", 0))
    assert [r.cause for r in rows] == ["first_write", "none", "model_switch"]
    switched = rows[2]
    assert switched.legit is True and switched.detail == "provider_switched" and switched.avoidable_tokens == 0
    assert "gpt-5.6-luna-2026-11-01 before and by gpt-6-luna-2026-12-01 now" in switched.evidence


def test_a_hit_after_the_switch_stays_a_hit_and_the_next_turn_compares_with_the_new_model():
    rows = _run(_turn(0, "m-a", 0), _turn(1, "m-a", 3968), _turn(2, "m-b", 3990), _turn(3, "m-b", 4000))
    assert [r.cause for r in rows] == ["first_write", "none", "none", "none"]
    assert all(r.detail != "provider_switched" for r in rows)


@pytest.mark.parametrize("first,second", [(None, "m-b"), ("m-a", None), ("m-a", "m-a"), ("M-A", "m-a")])
def test_no_switch_without_two_named_and_different_answering_models(first, second):
    rows = _run(_turn(0, first, 0), _turn(1, second, 0))
    assert rows[1].cause != "model_switch" and rows[1].detail != "provider_switched"


def test_a_server_side_fallback_keeps_its_own_evidence():
    rows = _run(_turn(0, "m-a", 0), _turn(1, "m-b", 0, fallback_from="gpt-5.6-luna"))
    assert rows[1].detail != "provider_switched"


def test_a_snapshot_of_the_requested_id_is_the_same_model():
    """Review of #269: one edge can name the requested id on one response (a stream LiteLLM assembled, a reply
    naming no model) and its dated snapshot on another. That is no switch, so a real miss keeps its cause."""
    for first, second in (("gpt-5.6-luna", "gpt-5.6-luna-2026-11-01"), ("gpt-5.6-luna-2026-11-01", "gpt-5.6-luna")):
        rows = _run(_turn(0, first, 0), _turn(1, second, 0))
        assert rows[1].detail != "provider_switched" and rows[1].cause != "model_switch"


@pytest.mark.parametrize("gap", [120, 400])
def test_a_switched_turn_teaches_nothing_about_the_cache_lifetime(gap):
    """An unchanged prompt read cold after a gap is lifetime evidence (an expiry at that gap), unless another
    model answered: its cold read is that model's cache, not an expiry (review of #269)."""
    same = FP.fingerprint_blocks(extract_blocks(_body(1), "openai"))
    late = dict(blocks=same, sent_at=1011.0 + gap, done_at=1012.0 + gap)
    kept = _run(_turn(0, "m-a", 0), _turn(1, "m-a", 3968), _turn(2, "m-a", 0, **late))
    assert kept[2].cause != "model_switch" and kept[2].lifetime_evidence == 0  # the evidence a switch must not give
    rows = _run(_turn(0, "m-a", 0), _turn(1, "m-a", 3968), _turn(2, "m-b", 0, **late))
    assert rows[2].detail == "provider_switched" and rows[2].lifetime_evidence is None


@pytest.mark.parametrize("asked,first,second", [("gpt-6", "gpt-6", "gpt-6-luna"),
                                                ("gemini-2.5-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite")])
def test_another_model_whose_name_starts_with_the_id_is_still_a_switch(asked, first, second):
    """Only a dated or versioned snapshot is the same model (re-review of #269)."""
    rows = _run(_turn(0, first, 0, model=asked), _turn(1, first, 3968, model=asked), _turn(2, second, 0, model=asked))
    assert rows[2].cause == "model_switch" and rows[2].detail == "provider_switched"


@pytest.mark.parametrize("tail", ["-2026-11-01", "-20261101", "-001"])
def test_a_dated_or_versioned_snapshot_of_the_id_is_the_same_model(tail):
    rows = _run(_turn(0, "gpt-5.6-luna", 0), _turn(1, "gpt-5.6-luna" + tail, 0))
    assert rows[1].detail != "provider_switched"
