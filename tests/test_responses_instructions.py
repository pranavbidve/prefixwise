"""Top-level `instructions` on the Responses API, on a model that appends them after `input`.

OpenAI's prompt-caching guide (read 2026-12-07): "In the Responses API, models starting with GPT-6.2
append top-level `instructions` after `input`" and "bill those tokens at the uncached input rate, even
on a cache hit"; "To make reusable instructions eligible for caching, put them in a `developer` message
at the beginning of `input`."

This is a finding on top of the verdict, never a cause: the request keeps the verdict it would have had
(a hit stays `none`), and the instructions' tokens are recorded beside it (`instructions_uncached_tokens`).
Each test drives the proxy's edge and the collector with Responses requests built from the guide's
description (not captured from the live API).
"""
import json

import pytest
from test_classifier_verdicts import S, T0, Edge, collector, responses_usage

from prefixwise import fixes
from prefixwise.findings import findings, render
from prefixwise.records import RecordError, TurnRecord

SECRET = "zqx-instructions-only-9c1e"  # appears nowhere but in the instructions
INSTRUCTIONS = "You are helpful. " * 400  # 6,800 bytes
OPENING = [{"role": "user", "content": "read the repo " * 1000}]  # 14,031 bytes as JSON
LATER = OPENING + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]  # +40, +35


def record(edge, body, n, usage, answered=None, azure=None):
    """The record the edge builds for turn `n` (sent 10 s apart); `answered`: the model the response
    names; `azure`: the Azure fields a declared deployment puts on the record."""
    ctx = edge.proxy.prepare("openai", body, S, api="responses")
    ctx["sent_at"], ctx["span_end"] = T0 + 10 * n, T0 + 10 * n + 5
    ctx["facts"].sent_at = T0 + 10 * n
    ctx.update(azure or {})
    from prefixwise.proxy import extract_blocks
    fps = edge.proxy.fingerprinter.fingerprint_blocks(extract_blocks(ctx["forward_body"], "openai"))
    payload = {"id": f"resp_{n + 1}", "usage": usage, **({"model": answered} if answered else {})}
    return edge.proxy._record(ctx, 200, fps, usage=usage, payload=payload)


def conversation(model, second=None, instructions=INSTRUCTIONS, cached=3456, answered=(None, None), azure=None,
                 first=None, usages=None):
    """Two turns of one Responses conversation. The first sends 5,200 prompt tokens and reads
    nothing; the second sends 5,220 and reads `cached` (3,456: the input the first turn cached, in
    128-token blocks, but not the ~1,700 tokens of instructions placed after it)."""
    edge, sink = Edge(), collector()
    first = first or {"model": model, "instructions": instructions, "input": OPENING}
    second = second or {"model": model, "instructions": instructions, "input": LATER}
    usages = usages or (responses_usage(5200, 0), responses_usage(5220, cached))
    rows = [sink.ingest(record(edge, body, n, usage, answered[n], azure))[1]
            for n, (body, usage) in enumerate(zip((first, second), usages))]
    return sink, rows


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.2-sol-2026-11-01", "gpt-6.3",
                                   "gpt-7", "openai/gpt-6.2-sol", "ft:gpt-6.2-sol:acme::abc123"])
def test_a_hit_stays_a_hit_and_the_instructions_tokens_are_recorded_beside_it(model):
    """The same instructions as the turn before, the input read: the verdict is the hit it is, and the
    instructions' tokens, billed uncached, are the finding: estimated as their share of the request's
    bytes times its prompt tokens, 5,220 x 6,800 / 20,906."""
    _, (_, row) = conversation(model)
    assert (row.cause, row.legit, row.avoidable_tokens) == ("none", None, 0)
    assert row.instructions_uncached_tokens == 1697
    assert "estimate" in row.evidence and "1,697" in row.evidence and "developer" in row.evidence


def test_the_hit_is_judged_as_on_a_model_the_finding_does_not_apply_to():
    """Everything a hit drives (the lifetime the ledger learns, the verdict's fields) is what the same
    turns give on GPT-6.1, where nothing is claimed."""
    _, (_, old) = conversation("gpt-6.1-sol")
    _, (_, new) = conversation("gpt-6.2-sol")
    keep = ("cause", "legit", "avoidable_tokens", "secondary_causes", "detail", "lifetime_evidence")
    assert [getattr(new, k) for k in keep] == [getattr(old, k) for k in keep]
    assert new.lifetime_evidence == 1 and old.instructions_uncached_tokens is None


def test_a_hit_answered_by_another_model_stays_a_hit():
    """The same model id answered by another model than on the turn before: a miss there is a switch the
    provider made (model_switch), but this turn read its prefix, so it is a hit, as on GPT-6.1."""
    _, (_, old) = conversation("gpt-6.1-sol", answered=("gpt-6.1-sol", "gpt-6.1-terra"))
    _, (_, row) = conversation("gpt-6.2-sol", answered=("gpt-6.2-sol", "gpt-6.2-astra"))
    assert old.cause == row.cause == "none" and row.instructions_uncached_tokens == 1697


def test_hits_are_not_counted_as_misses_in_the_unexplained_share():
    """A third turn, 400 s later with nothing read, is an unexplained miss: one of two misses (the first
    turn's write is the other), the hit between them none."""
    for model in ("gpt-6.1-sol", "gpt-6.2-sol"):
        sink, _ = conversation(model)
        third = {"model": model, "instructions": INSTRUCTIONS, "input": LATER + [{"role": "user", "content": "more"}]}
        rec = record(Edge(), third, 2, responses_usage(5240, 0))
        rec.sent_at, rec.done_at = T0 + 420, T0 + 425
        rec.facts.sent_at = T0 + 420
        assert sink.ingest(rec)[1].cause == "unknown"
        share = findings(sink.ledger)["unexplained_share"]
        assert (share["requests"], share["of_misses"]) == (1, 2), model


def test_a_full_read_of_the_input_is_a_hit_however_large_the_instructions():
    """The instructions are never cached on these models, so whether the prefix was read is judged against
    the cacheable part only. Instructions of about 14,399 of 18,020 prompt tokens (56,100 of 70,206 bytes),
    the input's 3,584 tokens read: a hit and a warm read for the lifetime the ledger learns, not a
    routing miss because 3,584 is under half of 18,000."""
    big = "You are helpful. " * 3300  # 56,100 bytes
    _, (_, row) = conversation("gpt-6.2-sol", instructions=big,
                               usages=(responses_usage(18000, 0), responses_usage(18020, 3584)))
    assert (row.cause, row.avoidable_tokens, row.lifetime_evidence) == ("none", 0, 1)
    assert row.instructions_uncached_tokens == 14399  # 18,020 x 56,100 / 70,206
    _, (_, old) = conversation("gpt-6.1-sol", instructions=big,
                               usages=(responses_usage(18000, 0), responses_usage(18020, 3584)))
    assert old.cause == "routing_miss"  # where the instructions are cached, that read is a miss


def test_a_turn_continuing_a_stored_response_is_estimated_over_its_whole_conversation():
    """With previous_response_id the input holds only the new item, but the prompt is the whole
    conversation: the share is taken over the stitched blocks, 5,220 x 6,800 / (6,800 + 14,031 + 35)."""
    second = {"model": "gpt-6.2-sol", "instructions": INSTRUCTIONS, "previous_response_id": "resp_1",
              "input": [{"role": "user", "content": "next"}]}
    _, (_, row) = conversation("gpt-6.2-sol", second=second)
    assert (row.cause, row.instructions_uncached_tokens) == ("none", 1701)


def test_a_partial_miss_keeps_its_cause_and_the_finding_is_added():
    """An unchanged prompt that read a part (1,024 of 5,200) within the cache's lifetime is a routing
    miss, as on any model; the instructions were billed uncached all the same."""
    _, (_, row) = conversation("gpt-6.2-sol", cached=1024)
    assert (row.cause, row.avoidable_tokens) == ("routing_miss", 0)
    assert row.instructions_uncached_tokens == 1697


def test_a_wasteful_partial_miss_keeps_its_count_and_no_token_is_counted_twice():
    """An earlier message edited: `history_edit`, its avoidable tokens what they are on main
    (min(6,200, 6,300) - 3,456 = 2,744). Those already include the instructions (they are compared where
    the request sends them, before the input), so the finding adds only what is left of the uncached
    part, 6,300 - 3,456 - 2,744 = 100: never more than the request paid uncached."""
    a, b = OPENING[0], {"role": "assistant", "content": "answer " * 500}
    first = {"model": "gpt-6.2-sol", "instructions": INSTRUCTIONS, "input": [a, b]}
    second = {"model": "gpt-6.2-sol", "instructions": INSTRUCTIONS,
              "input": [a, {"role": "assistant", "content": "edited " * 500}, {"role": "user", "content": "go"}]}
    _, (_, row) = conversation("gpt-6.2-sol", first=first, second=second,
                               usages=(responses_usage(6200, 0), responses_usage(6300, 3456)))
    assert (row.cause, row.legit, row.avoidable_tokens) == ("history_edit", False, 2744)
    assert row.instructions_uncached_tokens == 100


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6-sol", "gpt-6-sol-2026-11-01", "gpt-5.6", "gpt-52-mini",
                                   "o4-mini", "gpt-oss-120b", "deepseek-v4"])
def test_not_claimed_on_models_before_gpt_6_2_or_other_providers(model):
    _, (_, row) = conversation(model)
    assert row.cause == "none" and row.instructions_uncached_tokens is None


def test_azure_is_judged_by_the_declared_model_only():
    """On a declared Azure deployment the model the request names is the deployment's name: only the
    declared model says which model it is."""
    named_like = {"azure_zone": "us", "azure_deployment": "gpt-6.2-sol"}  # no model declared
    _, (_, row) = conversation("gpt-6.2-sol", azure=named_like)
    assert row.instructions_uncached_tokens is None
    declared = {"azure_zone": "us", "azure_model": "gpt-6.2-sol", "azure_deployment": "prod"}
    _, (_, row) = conversation("prod", azure=declared)
    assert row.instructions_uncached_tokens == 1697
    older = {"azure_zone": "us", "azure_model": "gpt-6.1-sol", "azure_deployment": "gpt-6.2-sol"}
    _, (_, row) = conversation("gpt-6.2-sol", azure=older)
    assert row.instructions_uncached_tokens is None


def test_not_claimed_on_chat_completions():
    """Chat Completions has no top-level instructions: a system message there is in the prefix."""
    edge, sink = Edge(), collector()
    msgs = [{"role": "system", "content": INSTRUCTIONS}, *OPENING]
    usage = lambda prompt, cached: {"prompt_tokens": prompt, "completion_tokens": 3,  # noqa: E731
                                    "prompt_tokens_details": {"cached_tokens": cached}}
    sink.ingest(edge.record("openai", {"model": "gpt-6.2-sol", "messages": msgs}, S, T0, T0 + 5, usage(5200, 0)))
    row = sink.ingest(edge.record("openai", {"model": "gpt-6.2-sol", "messages": msgs + LATER[1:]}, S, T0 + 10,
                                  T0 + 15, usage(5220, 5120)))[1]
    assert row.cause == "none" and row.instructions_uncached_tokens is None


def test_not_claimed_when_the_instructions_change_between_turns():
    """Per-request guidance is what top-level instructions are for: as a leading developer message
    that changes every turn it would break the cache instead."""
    second = {"model": "gpt-6.2-sol", "instructions": "You are terse. " * 450, "input": LATER}
    _, (_, row) = conversation("gpt-6.2-sol", second=second)
    assert row.instructions_uncached_tokens is None


def test_not_claimed_when_nothing_was_read():
    """Nothing read: a developer message would not have been read either."""
    _, (_, row) = conversation("gpt-6.2-sol", cached=0)
    assert row.instructions_uncached_tokens is None


def test_the_report_and_fixes_name_the_fix():
    sink, _ = conversation("gpt-6.2-sol")
    [rec] = fixes.recommend(sink.ledger)["recommendations"]
    assert (rec["finding"], rec["cause"], rec["predicted_savings_tokens"]) == ("instructions_uncached", None, 1697)
    assert "developer" in rec["fix"] and rec["proxy_toggle"] is None
    f = findings(sink.ledger)
    assert f["waste"] == [] and f["summary"]["avoidable_tokens"] == 0  # (the causes' waste: none)
    [item] = f["instructions_uncached"]
    assert (item["model"], item["requests"], item["tokens"]) == ("gpt-6.2-sol", 1, 1697)
    assert item["cost_usd"] > 0 and item["priced"] == 1  # (gpt-6.2-sol has a cache-read rate)
    assert "developer message" in render(f)


# -- the record ----------------------------------------------------------------------------------

def test_the_record_carries_a_marker_never_the_instructions_text():
    """The instructions' size is their block's byte length, which every record carries: the record adds
    only a marker, on that block, that it holds top-level instructions."""
    body = {"model": "gpt-6.2-sol", "instructions": f"Remember {SECRET}. " * 10, "input": "hi"}
    rec = record(Edge(), body, 0, responses_usage(50, 0))
    wire = json.dumps(rec.to_dict())
    assert SECRET not in wire and "Remember" not in wire
    d = json.loads(wire)
    assert [b["volatile"].count("instructions:top-level") for b in d["blocks"]] == [1, 0]
    assert "instructions" not in d["facts"]
    assert TurnRecord.from_dict(d).facts.instructions is True
    plain = record(Edge(), {"model": "gpt-6.2-sol", "input": "hi"}, 0, responses_usage(50, 0))
    assert not any(k.startswith("instructions:") for b in plain.to_dict()["blocks"] for k in b["volatile"])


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
    """The record parser of every collector up to 0.13.2: its records.py with its own Facts and
    BlockFingerprint, which refuse a field they do not know."""
    records = _module_0_13_2("records")
    records.Facts = _module_0_13_2("details").Facts
    records.BlockFingerprint = _module_0_13_2("fingerprint").BlockFingerprint
    return records


def test_a_0_13_2_collector_accepts_a_record_carrying_the_marker():
    """The marker travels inside a field 0.13.2 already reads (a block's `volatile` list, where it looks
    only for the kinds it names), never as a facts key of its own, which 0.13.2 refuses: an edge can be
    upgraded before its collector. Today's collector takes it back out and still records the finding."""
    edge, sink = Edge(), collector()
    first = {"model": "gpt-6.2-sol", "instructions": INSTRUCTIONS, "input": OPENING}
    second = {"model": "gpt-6.2-sol", "instructions": INSTRUCTIONS, "input": LATER}
    recs = [record(edge, body, n, usage)
            for n, (body, usage) in enumerate(((first, responses_usage(5200, 0)), (second, responses_usage(5220, 3456))))]
    wire = [json.loads(json.dumps(r.to_dict())) for r in recs]
    old = _records_0_13_2().TurnRecord
    parsed = [old.from_dict(json.loads(json.dumps(d))) for d in wire]  # no RecordError: the records are not lost
    assert [[b.raw for b in p.blocks] for p in parsed] == [[b.raw for b in r.blocks] for r in recs]
    assert not hasattr(parsed[0].facts, "instructions")  # it really is 0.13.2's Facts
    from prefixwise.classifier import _volatile_kinds  # no volatile note changes on 0.13.2 either
    assert _volatile_kinds(parsed[0].blocks, parsed[1].blocks) == _volatile_kinds(recs[0].blocks, recs[1].blocks)
    back = [TurnRecord.from_dict(d) for d in wire]
    assert [r.facts.instructions for r in back] == [True, True]
    assert [[b.volatile for b in r.blocks] for r in back] == [[b.volatile for b in r.blocks] for r in recs]
    row = [sink.ingest(r)[1] for r in back][1]
    assert (row.cause, row.instructions_uncached_tokens) == ("none", 1697)


def _wire(body=None, api="responses"):
    body = body or {"model": "gpt-6.2-sol", "instructions": INSTRUCTIONS, "tools": [{"type": "function",
                    "name": "t", "parameters": {}}], "input": [{"role": "developer", "content": "be brief"}, "hi"]}
    d = record(Edge(), body, 0, responses_usage(1800, 0)).to_dict()
    d["api"] = api
    return d


def test_the_marker_is_read_only_where_it_belongs():
    from prefixwise.records import INSTRUCTIONS_TAG
    good = _wire()
    roles = [b["role"] for b in good["blocks"]]
    assert roles[:3] == ["tools", "system", "system"] and good["blocks"][1]["volatile"].count(INSTRUCTIONS_TAG) == 1
    assert TurnRecord.from_dict(json.loads(json.dumps(good))).facts.instructions is True

    def refused(change):
        d = json.loads(json.dumps(good))
        change(d)
        with pytest.raises(RecordError):
            TurnRecord.from_dict(d)
    refused(lambda d: d["blocks"][1]["volatile"].append(INSTRUCTIONS_TAG))                 # twice
    refused(lambda d: (d["blocks"][1]["volatile"].remove(INSTRUCTIONS_TAG),
                       d["blocks"][2]["volatile"].append(INSTRUCTIONS_TAG)))               # not the first system block
    refused(lambda d: (d["blocks"][1]["volatile"].remove(INSTRUCTIONS_TAG),
                       d["blocks"][0]["volatile"].append(INSTRUCTIONS_TAG)))               # a tool
    refused(lambda d: d.update(api="chat"))                                                # not the Responses API
    refused(lambda d: d["blocks"][1]["volatile"].append(INSTRUCTIONS_TAG + "6800"))        # anything but the marker
    refused(lambda d: d["facts"].update(instructions=True))                                # never a facts key
