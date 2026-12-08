"""A previous prompt too short for this provider to cache is not a routing miss.

From a validation run on 2026-12-08: our coding agent through a Prefixwise sidecar and collector to
`nvidia/nemotron-3.5-lightning:free` on OpenRouter, an OpenAI-compatible API whose minimum cacheable length
Prefixwise does not know. Every read it made was 0, 2,112 or 4,224 tokens. Four turns read nothing after a
previous prompt of 730, 729, 1,420 and 1,656 tokens, and were called routing misses. The usage numbers below
are that run's (prompt, cached), in its order; the bodies are an append-only agent conversation of its shape.

What is learned is the step the provider reads in (the greatest common divisor of its reads), not its smallest
read: the smallest read is only an upper bound on a minimum (found in review, 2026-12-08: on an API whose
minimum is 64, an app whose prompts were all long read 8,448 three times, and genuine routing misses after
3,000-token prompts were relabelled "too short").
"""

from test_classifier_verdicts import Edge, collector

MODEL = "nvidia/nemotron-3.5-lightning:free"
H = {"x-prefixwise-session-id": "s"}


def body(turn, model=MODEL):
    msgs = [{"role": "system", "content": "You are a coding agent. Fix the issue in /testbed."},
            {"role": "user", "content": "The test for skip location reporting fails."}]
    for i in range(1, turn):
        msgs += [{"role": "assistant", "content": None, "tool_calls": [
                     {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": f"output {i}"}]
    return {"model": model, "messages": msgs,
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]}


def usage(prompt, cached):
    return {"prompt_tokens": prompt, "completion_tokens": 20, "total_tokens": prompt + 20,
            "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0}}


def run(turns, col=None, model=MODEL, session="s", edge=None):
    """turns: (prompt tokens, cached tokens), an append-only conversation. The ledger rows, in order."""
    edge, col = edge or Edge(), col or collector()
    t = 1_800_000_000.0 + (0 if session == "s" else 10_000)
    for i, (prompt, cached) in enumerate(turns, 1):
        col.ingest(edge.record("openai", body(i, model), {"x-prefixwise-session-id": session}, sent=t, done=t + 1,
                               usage=usage(prompt, cached)))
        t += 5
    col.ledger.flush()
    with col.ledger.reader() as c:
        return col, [dict(zip(("cause", "evidence"), r)) for r in c.execute(
            "SELECT cause, evidence FROM entries WHERE session_id = ? ORDER BY id", (session,))]


def test_a_previous_prompt_under_1024_tokens_on_an_api_whose_minimum_is_unknown_is_not_a_routing_miss():
    _, rows = run([(730, 0), (2727, 0)])
    assert rows[1]["cause"] == "unknown"
    assert "730" in rows[1]["evidence"] and "minimum" in rows[1]["evidence"]


def test_after_reads_in_steps_of_2112_a_previous_prompt_shorter_than_one_step_is_below_the_minimum_inferred():
    """The plain session's reads, in its order: 2,112 four times, then 4,224."""
    col, _ = run([(729, 0), (3682, 2112), (3897, 2112), (3983, 2112), (4191, 2112), (4640, 4224)])
    _, rows = run([(1420, 0), (1656, 0), (2036, 0)], col=col, session="t")
    assert [r["cause"] for r in rows[1:]] == ["below_min_prefix", "below_min_prefix"]
    assert rows[1]["evidence"].startswith("inferred: this provider has only been seen to read its cache in steps "
                                          "of 2,112 tokens on this model (the greatest common divisor of 5 reads)")
    assert "1,420 tokens, is shorter than one step" in rows[1]["evidence"]


def test_equal_reads_say_nothing_of_the_step():
    """The compaction session read 2,112 every time: no step is inferred from that."""
    col, _ = run([(730, 0), (2816, 2112), (2903, 2112), (3109, 2112)])
    _, rows = run([(1420, 0), (1656, 0)], col=col, session="t")
    assert rows[1]["cause"] == "routing_miss"


def test_an_api_whose_reads_share_only_a_small_step_keeps_its_routing_misses():
    """The review's probe: reads of 8,448 from long prompts on an API whose step is 64. With equal reads nothing
    is inferred; once the reads differ the step shrinks to 64, and a 3,000-token prompt is far above it."""
    col, _ = run([(9000, 0), (9100, 8448), (9200, 8448), (9300, 8448)], model="deepseek-chat")
    _, rows = run([(3000, 0), (3100, 0)], col=col, model="deepseek-chat", session="t")
    assert rows[1]["cause"] == "routing_miss"
    col, _ = run([(9000, 0), (9100, 8448), (9200, 8512), (9300, 8448)], model="deepseek-chat")
    _, rows = run([(3000, 0), (3100, 0)], col=col, model="deepseek-chat", session="t")
    assert rows[1]["cause"] == "routing_miss"


def test_under_three_reads_the_step_is_not_trusted_yet():
    col, _ = run([(729, 0), (3682, 2112), (4640, 4224)])  # two reads
    _, rows = run([(1420, 0), (1656, 0)], col=col, session="t")
    assert rows[1]["cause"] == "routing_miss"


def test_a_change_is_never_judged_by_the_step():
    """Waste stays waste: a change is weighed before any of this."""
    col, _ = run([(729, 0), (3682, 2112), (3897, 2112), (4640, 4224)])
    edge = Edge()
    t = 1_800_020_000.0
    tools = body(2)["tools"] + [{"type": "function", "function": {"name": "submit", "parameters": {"type": "object"}}}]
    for b, (prompt, cached) in (({**body(2), "tools": tools}, (1656, 0)),
                                ({**body(3), "tools": list(reversed(tools))}, (2036, 0))):
        col.ingest(edge.record("openai", b, {"x-prefixwise-session-id": "u"}, sent=t, done=t + 1,
                               usage=usage(prompt, cached)))
        t += 5
    col.ledger.flush()
    with col.ledger.reader() as c:
        causes = [r[0] for r in c.execute("SELECT cause FROM entries WHERE session_id = 'u' ORDER BY id")]
    assert causes[1] == "tool_reserialize"


def test_openai_s_own_models_keep_their_known_minimum_and_teach_no_step():
    col, rows = run([(900, 0), (2816, 0), (3682, 2112), (3897, 2112), (4640, 4224)], model="gpt-5.6")
    assert rows[1]["cause"] == "below_min_prefix" and not rows[1]["evidence"].startswith("inferred")
    assert col.read_steps.estimate("openai", "gpt-5.6") is None
    _, rows = run([(1420, 0), (1656, 0)], col=col, model="gpt-5.6", session="t")
    assert rows[1]["cause"] == "routing_miss"  # 1,420 is above OpenAI's 1,024, and no step is learned for it


def test_a_self_hosted_engine_teaches_no_step():
    """vLLM and SGLang cache from one KV block: their reads are not a hosted API's step."""
    col, _ = run([(729, 0), (3682, 2112), (3897, 2112), (4640, 4224)], edge=Edge(engine="vllm"))
    assert col.read_steps.estimate("openai", MODEL) is None


def test_a_restarted_collector_remembers_the_step_from_its_ledger(tmp_path):
    from prefixwise.collector import Collector
    from prefixwise.ledger import Ledger
    from prefixwise.pricing import PriceTable

    path = str(tmp_path / "ledger.db")
    first = Collector(Ledger(path), PriceTable.load())
    run([(729, 0), (3682, 2112), (3897, 2112), (4640, 4224)], col=first)
    first.ledger.close()
    again = Collector(Ledger(path), PriceTable.load())  # a restart: nothing in memory
    _, rows = run([(1420, 0), (1656, 0)], col=again, session="t")
    assert rows[1]["cause"] == "below_min_prefix" and "of 3 reads" in rows[1]["evidence"]


def test_the_report_says_the_floor_was_inferred_from_the_step():
    from prefixwise.findings import findings, render
    col, _ = run([(729, 0), (3682, 2112), (3897, 2112), (4640, 4224)])
    run([(1420, 0), (1656, 0), (2036, 0)], col=col, session="t")
    text = render(findings(col.ledger))
    assert ("2 x the prompt was too short for the provider to cache: inferred: shorter than one step of the cache, "
            "which this provider has only been seen to read in whole steps on that model, its minimum not being "
            "known") in text
