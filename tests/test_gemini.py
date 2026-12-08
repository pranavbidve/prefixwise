"""Gemini's own API (`generateContent`): its request read as blocks, its usage as Prefixwise's usage,
its misses classified, and its tokens priced (#173, step 1: no edge records it yet).

Every request and response here is built from the REST shapes in Google's reference, read
2026-11-30 (https://ai.google.dev/api/generate-content, which now redirects to
https://aistudio.google.com/api-reference/generate-content):

- GenerateContentRequest: `contents` (Content[]), `systemInstruction` (Content), `tools` (Tool[]),
  `toolConfig`, `generationConfig`, `cachedContent` ("cachedContents/{id}");
- Content: `role` ("user" or "model") and `parts`; Part: `text`, `inlineData` {mimeType, data},
  `fileData` {mimeType, fileUri}, `functionCall` {name, args}, `functionResponse` {name, response};
- Tool: `functionDeclarations` (FunctionDeclaration: name, description, parameters as a Schema with
  upper-case types), `googleSearch`, `codeExecution`, ...;
- GenerateContentResponse: `candidates`, `usageMetadata` {promptTokenCount, cachedContentTokenCount,
  candidatesTokenCount, toolUsePromptTokenCount, thoughtsTokenCount, totalTokenCount,
  promptTokensDetails, serviceTier}, `modelVersion`, `responseId`.

Prices are from the Gemini API's pricing page (https://ai.google.dev/gemini-api/docs/pricing, now
https://aistudio.google.com/docs/pricing) and Vertex AI's (https://cloud.google.com/model-garden/pricing),
both read 2026-11-30.
"""

import itertools
import json
from datetime import date

import pytest

from prefixwise import gemini
from prefixwise.classifier import RequestSnapshot, classify, served_all
from prefixwise.collector import Collector
from prefixwise.details import body_facts
from prefixwise.fingerprint import Fingerprinter
from prefixwise.ledger import Ledger
from prefixwise.pricing import (
    PriceTable,
    breakdown,
    cache_reported,
    completion_tokens_of,
    normalize_usage,
    priced_as,
    write_reported,
)
from prefixwise.proxy import extract_blocks
from prefixwise.records import TurnRecord

T = PriceTable.load()
MODEL = "gemini-4-neon"  # implicit caching only; minimum 4,096 tokens (Google's caching page)
T0 = 1_800_000_000.0

# -- request and response shapes (Google's reference) ---------------------------------------------

SYSTEM = {"parts": [{"text": "You are a careful coding agent working in a large repository. " * 40}]}
WEATHER = {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "OBJECT", "properties": {"location": {"type": "STRING"},
                                                           "unit": {"type": "STRING", "enum": ["c", "f"]}},
                          "required": ["location", "unit"]}}
SEARCH = {"name": "search_files", "description": "Search the repository.",
          "parameters": {"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]}}
TOOLS = [{"functionDeclarations": [WEATHER, SEARCH]}, {"googleSearch": {}}]


def user(text):
    return {"role": "user", "parts": [{"text": text}]}


def model_says(text):
    return {"role": "model", "parts": [{"text": text}]}


CALL = {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"location": "Paris", "unit": "c"}}}]}
RESULT = {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 12}}}]}
MEDIA = {"role": "user", "parts": [{"text": "What is in these?"},
                                   {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAANSUhEUg=="}},
                                   {"fileData": {"mimeType": "application/pdf",
                                                 "fileUri": "https://generativelanguage.googleapis.com/v1beta/files/abc"}}]}
HISTORY = [user("What's the weather in Paris?"), CALL, RESULT, model_says("12 degrees and cloudy."),
           user("And should I take an umbrella?")]


def request(contents=None, *, system=SYSTEM, tools=TOOLS, **extra):
    body = {"contents": list(HISTORY if contents is None else contents)}
    if system is not None:
        body["systemInstruction"] = system
    if tools is not None:
        body["tools"] = tools
    body.update(extra)
    return body


def usage(prompt, cached=0, out=100, thoughts=0, tool_use=0, **extra):
    """usageMetadata as the API sends it: a zero count is left out (proto3 JSON)."""
    u = {"promptTokenCount": prompt, "candidatesTokenCount": out,
         "totalTokenCount": prompt + out + thoughts + tool_use,
         "promptTokensDetails": [{"modality": "TEXT", "tokenCount": prompt}]}
    if cached:
        u["cachedContentTokenCount"] = cached
    if thoughts:
        u["thoughtsTokenCount"] = thoughts
    if tool_use:
        u["toolUsePromptTokenCount"] = tool_use
    u.update(extra)
    return u


def response(meta, model=MODEL):
    out = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Yes."}]}, "finishReason": "STOP"}],
           "usageMetadata": meta, "responseId": "resp-1"}
    if model:  # (no modelVersion: a response that names no model)
        out["modelVersion"] = model
    return out


_ids = itertools.count()


class Run:
    """A collector fed Gemini turns, as an edge feeds it (the proxy and the LiteLLM callback, #173 steps 2 and 3)."""

    def __init__(self, prices=T):
        self.c = Collector(Ledger(), prices)
        self.fp = Fingerprinter()
        self.t = T0

    def turn(self, body, meta, *, model=MODEL, gap=10.0, session="s", ttl=None, answered=None):
        self.t += gap
        sent = self.t
        self.t += 2.0  # the response takes 2 s
        rec = TurnRecord(provider="gemini", api="generate_content", model=model, session_id=session, agent_id="a",
                         request_id=f"r{next(_ids)}", sent_at=sent, done_at=self.t,
                         **{**gemini.read_request(body, self.fp, model=model), "ttl_seconds": ttl},
                         **gemini.read_response(response(meta, model if answered is None else answered)))
        verdict, entry = self.c.ingest(rec)
        return verdict, entry


def cause(run_turns):
    return [v["cause"] for v, _ in run_turns]


# -- each block kind -------------------------------------------------------------------------------

def test_each_block_kind_in_the_order_assumed():
    body = request(HISTORY + [MEDIA])
    blocks = gemini.extract_blocks(body)
    roles = [r for r, _ in blocks]
    # PREFIX_ORDER (provisional, #170): the system instruction, then tools, then contents.
    assert roles == ["system", "tools", "tools", "tools",
                     "messages", "messages", "tool_results", "messages", "messages", "messages"]
    assert blocks[0][1] == SYSTEM["parts"]  # the system instruction's parts (its role means nothing there)
    # one block per function declaration, and one per built-in tool
    assert blocks[1][1] == {"functionDeclarations": [WEATHER]}
    assert blocks[2][1] == {"functionDeclarations": [SEARCH]}
    assert blocks[3][1] == {"googleSearch": {}}
    # the same declarations, in the same order, regrouped into one Tool object each: the same blocks
    regrouped = {**body, "tools": [{"functionDeclarations": [WEATHER]}, {"functionDeclarations": [SEARCH]},
                                   {"googleSearch": {}}]}
    assert gemini.extract_blocks(regrouped) == blocks
    # a model turn with a functionCall is a message; a user turn of functionResponse parts is a tool result
    assert blocks[5][1] is CALL and blocks[6][1] is RESULT
    # inlineData and fileData parts stay in their message, as sent
    assert blocks[-1][1] is MEDIA
    assert gemini.PREFIX_ORDER == ("cached_content", "system", "tools", "conversation")
    assert gemini.HEAD_ROLES == ("cached_content", "system", "system_dynamic", "tools")


def test_cached_content_is_its_own_block_ahead_of_the_contents():
    # caching guide (aistudio.google.com/docs/caching): generateContent with "cachedContent": "<name>"
    body = {"contents": [user("Please summarize this transcript")], "cachedContent": "cachedContents/abc123"}
    assert gemini.extract_blocks(body) == [("cached_content", "cachedContents/abc123"),
                                           ("messages", user("Please summarize this transcript"))]
    a, b = (Fingerprinter().fingerprint_blocks(gemini.extract_blocks({**body, "cachedContent": name}))
            for name in ("cachedContents/abc123", "cachedContents/def456"))
    assert a[0].raw != b[0].raw and a[1].raw == b[1].raw


def test_both_spellings_of_a_field_are_read():
    # The API's proto JSON takes snake_case too; Google's own curl example sends "inline_data".
    camel = request(generationConfig={"thinkingConfig": {"thinkingLevel": "LOW"}}, cachedContent="cachedContents/x")
    snake = {"contents": camel["contents"], "system_instruction": camel["systemInstruction"],
             "tools": [{"function_declarations": [WEATHER, SEARCH]}, {"googleSearch": {}}],
             "generation_config": {"thinking_config": {"thinkingLevel": "LOW"}}, "cached_content": "cachedContents/x"}
    assert gemini.extract_blocks(snake) == gemini.extract_blocks(camel)
    assert gemini.request_params(snake) == gemini.request_params(camel)
    tool_result = {"role": "user", "parts": [{"function_response": {"name": "f", "response": {}}}]}
    assert gemini.extract_blocks({"contents": [tool_result]})[0][0] == "tool_results"


def test_a_system_instruction_is_one_block_however_it_is_written():
    fp = Fingerprinter()
    text = "Answer briefly."
    forms = [{"parts": [{"text": text}]}, {"role": "system", "parts": [{"text": text}]}, text]
    hashes = {fp.fingerprint_blocks(gemini.extract_blocks({"contents": [], "systemInstruction": s}))[0].raw
              for s in forms}
    assert len(hashes) == 1
    assert gemini.extract_blocks({"contents": [], "systemInstruction": {"parts": []}}) == []


def test_prompt_affecting_parameters_only():
    body = request(toolConfig={"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}},
                   generationConfig={"temperature": 0.2, "maxOutputTokens": 512, "topP": 0.9,
                                     "thinkingConfig": {"thinkingLevel": "HIGH"},
                                     "responseMimeType": "application/json",
                                     "responseJsonSchema": {"type": "object"}})
    assert set(gemini.request_params(body)) == {"toolConfig", "generationConfig.thinkingConfig",
                                                "generationConfig.responseMimeType",
                                                "generationConfig.responseJsonSchema"}
    assert gemini.request_params(request(generationConfig={"temperature": 1.0})) == {}


def test_the_shared_extractor_reads_gemini_bodies_unchanged():
    # A `cache_control` key is no marker on Gemini (it has none): a tool call's args keep it.
    call = {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {"cache_control": {"type": "x"}}}}]}
    body = request([user("hi"), call])
    assert extract_blocks(body, "gemini") == gemini.extract_blocks(body)
    assert extract_blocks(body, "gemini")[-1][1] is call


def test_a_record_holds_no_prompt_text():
    secret = "zqx-the-quick-brown-fox-7f3a"
    body = request([user(f"please {secret}")], system={"parts": [{"text": f"You know {secret}."}]},
                   tools=[{"functionDeclarations": [{**WEATHER, "description": secret}]}],
                   toolConfig={"functionCallingConfig": {"allowedFunctionNames": [secret]}},
                   cachedContent=f"cachedContents/{secret}")
    rec = TurnRecord(provider="gemini", api="generate_content", model=MODEL, session_id="s", agent_id="a",
                     request_id="r", **gemini.read_request(body), **gemini.read_response(response(usage(5000))))
    wire = json.dumps(rec.to_dict())
    assert secret not in wire and "quick" not in wire and "You know" not in wire
    assert TurnRecord.from_dict(json.loads(wire)).blocks == rec.blocks
    assert rec.response_model == MODEL and rec.response_id == "resp-1" and not rec.has_breakpoint


def test_request_facts():
    f = body_facts("gemini", request(), model=MODEL)
    assert f.prefix_key and len(f.msgs) == len(HISTORY) and not f.breakpoints and f.cache_key is None
    # another explicit cache is another prefix, even with the same tools and system instruction
    g = body_facts("gemini", request(cachedContent="cachedContents/a"), model=MODEL)
    assert g.prefix_key != f.prefix_key


# -- the causes ------------------------------------------------------------------------------------

def test_an_unchanged_growing_conversation_that_reads_is_a_hit():
    r = Run()
    first = r.turn(request(HISTORY[:3]), usage(6_000))
    hit = r.turn(request(HISTORY), usage(6_400, cached=6_000))
    assert cause([first, hit]) == ["first_write", "none"]
    assert hit[1].divergence_role == "messages"  # the first block after the previous prompt: appended


@pytest.mark.parametrize("change, expected, legit", [
    # the same declarations in another order: the same tools
    (lambda b: {**b, "tools": [{"functionDeclarations": [SEARCH, WEATHER]}, {"googleSearch": {}}]},
     "tool_reserialize", False),
    # the same schema with its `required` in another order is the same tool
    (lambda b: {**b, "tools": [{"functionDeclarations": [
        {**WEATHER, "parameters": {**WEATHER["parameters"], "required": ["unit", "location"]}}, SEARCH]},
        {"googleSearch": {}}]}, "tool_reserialize", False),
    # a tool added, or a built-in tool removed
    (lambda b: {**b, "tools": TOOLS + [{"codeExecution": {}}]}, "tool_catalog_change", True),
    (lambda b: {**b, "tools": TOOLS[:1]}, "tool_catalog_change", True),
    # the system instruction reworded, or only a date in it changed
    (lambda b: {**b, "systemInstruction": {"parts": [{"text": "You are a terse agent."}]}}, "system_edit", None),
    (lambda b: {**b, "systemInstruction": {"parts": SYSTEM["parts"] + [{"text": "Today is 2026-11-30."}]}},
     "system_edit", None),
    # an earlier message rewritten, an earlier tool result changed
    (lambda b: {**b, "contents": [user("What's the weather in Lyon?")] + b["contents"][1:]}, "history_edit", False),
    (lambda b: {**b, "contents": b["contents"][:2] + [
        {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 13}}}]}]
        + b["contents"][3:]}, "tool_result_mutation", False),
])
def test_one_change_is_named(change, expected, legit):
    r = Run()
    r.turn(request(), usage(8_000))
    before = request()
    after = change(before)
    after["contents"] = after["contents"] + [model_says("Probably not."), user("Thanks.")]
    v, entry = r.turn(after, usage(8_300))
    assert (v["cause"], v["legit"]) == (expected, legit), v["evidence"]
    # the "first changed" block lies in the section the cause names (a tool added or removed shifts the
    # blocks after it: "tools -> messages", "messages -> tools")
    section = {"tool_reserialize": "tools", "tool_catalog_change": "tools", "system_edit": "system",
               "history_edit": "messages", "tool_result_mutation": "tool_results"}[expected]
    assert section in entry.divergence_role.split(" -> ")
    if legit is False:
        assert entry.avoidable_tokens == 8_000  # the whole previous prompt could have been read


def test_a_volatile_value_in_the_system_instruction_is_named_as_such():
    r = Run()
    stamp = lambda day: {"parts": [{"text": SYSTEM["parts"][0]["text"] + f" Today is 2026-11-{day}."}]}
    r.turn(request(system=stamp(29)), usage(8_000))
    v, _ = r.turn(request(system=stamp(30)), usage(8_000))
    assert v["cause"] == "volatile_system" and v["legit"] is False


def test_the_system_instruction_is_named_before_the_tools():
    # Both changed: the cause is the one earlier in the prefix order assumed (systemInstruction first;
    # provisional until #170 measures it). Anthropic and OpenAI, tools first, would name the tools.
    r = Run()
    r.turn(request(), usage(8_000))
    v, entry = r.turn(request(system={"parts": [{"text": "Another agent."}]}, tools=TOOLS[:1]), usage(8_000))
    assert v["cause"] == "system_edit" and entry.divergence_role == "system"
    assert "tool_catalog_change" not in (entry.secondary_causes or "")


def test_a_change_the_cache_read_past_costs_nothing():
    r = Run()
    r.turn(request(), usage(8_000))
    v, _ = r.turn(request(tools=TOOLS[:1]), usage(8_000, cached=8_000))
    assert v["cause"] == "none" and "tool_catalog_change" in v["evidence"]


def test_model_switch_first_write_and_a_new_conversation():
    r = Run()
    assert r.turn(request(), usage(8_000))[0]["cause"] == "first_write"
    assert r.turn(request(), usage(8_000), model="gemini-4-hydrogen")[0]["cause"] == "model_switch"
    # a one-shot side call, then another opening: a new conversation on the same tools and system
    r.turn(request([user("Title this chat.")]), usage(5_000))
    v, _ = r.turn(request([user("Summarize the file.")]), usage(5_000))
    assert v["cause"] == "first_write" and v["legit"] is None


def test_expiry_and_routing_with_no_stated_lifetime():
    # Gemini states no lifetime for implicit caching: within 5 minutes an unchanged prefix that read
    # nothing reached a cache that did not hold it (inferred); after that, expiry and routing look alike.
    for gap, expected in ((60.0, "routing_miss"), (1_800.0, "unknown")):
        r = Run()
        r.turn(request(HISTORY[:3]), usage(8_000))
        v, _ = r.turn(request(HISTORY), usage(8_400), gap=gap)
        assert v["cause"] == expected, v["evidence"]
        assert (expected != "routing_miss") or v["evidence"].startswith("inferred")


def test_expiry_with_a_stated_lifetime():
    r = Run()
    r.turn(request(HISTORY[:3]), usage(8_000), ttl=600.0)
    v, _ = r.turn(request(HISTORY), usage(8_400), gap=900.0, ttl=600.0)
    assert v["cause"] == "ttl_expired" and v["legit"] is True


def test_below_the_minimum_per_model():
    # 3,000 tokens: below Gemini 4's 4,096 (nothing could be cached), above Gemini 2.5 Flash's 2,048.
    r = Run()
    r.turn(request(HISTORY[:3]), usage(3_000))
    assert r.turn(request(HISTORY), usage(3_300))[0]["cause"] == "below_min_prefix"
    r = Run()
    r.turn(request(HISTORY[:3]), usage(3_000), model="gemini-2.5-flash")
    assert r.turn(request(HISTORY), usage(3_300), model="gemini-2.5-flash")[0]["cause"] == "routing_miss"
    assert gemini.min_prefix("gemini-4-carbon") == 4096 and gemini.min_prefix("gemini-3.1-pro-preview") == 4096
    assert gemini.min_prefix("gemini-2.5-pro") == 2048
    assert gemini.min_prefix("gemini-2.5-flash-lite") == gemini.MIN_PREFIX_FLOOR == 2048  # not listed: the floor


def test_a_changed_parameter_and_a_retry():
    r = Run()
    r.turn(request(generationConfig={"thinkingConfig": {"thinkingLevel": "LOW"}}), usage(8_000))
    v, _ = r.turn(request(generationConfig={"thinkingConfig": {"thinkingLevel": "HIGH"}}), usage(8_000))
    assert v["cause"] == "param_rendered"
    r = Run()
    r.turn(request(), usage(8_000))
    assert r.turn(request(), usage(8_000), gap=5.0)[0]["cause"] == "retry_replay"


def test_no_cache_markers_on_gemini():
    # Implicit caching is automatic: a request without cache_control is never breakpoint_misplaced.
    r = Run()
    r.turn(request(HISTORY[:3]), usage(8_000))
    v, _ = r.turn(request(HISTORY), usage(8_400), gap=30.0)
    assert v["cause"] != "breakpoint_misplaced" and "breakpoint_misplaced" not in v["evidence"]


# -- cachedContent ---------------------------------------------------------------------------------

EXPLICIT = "gemini-3.8-flash"  # explicit caching is on Gemini 3 and 2.5 models, not Gemini 4 (caching guide)


def cached(name, contents):
    return {"contents": contents, "cachedContent": name}  # no systemInstruction or tools beside a cache


def test_switching_explicit_caches_is_a_change():
    r = Run()
    r.turn(cached("cachedContents/aaa111", HISTORY[:3]), usage(33_000, cached=32_000), model=EXPLICIT)
    v, entry = r.turn(cached("cachedContents/bbb222", HISTORY), usage(21_500, cached=20_000), model=EXPLICIT)
    assert v["cause"] == "system_edit" and "names another explicit cache" in v["evidence"]
    assert entry.divergence_role == "cached_content"
    # a cache name holds an id, which the masked hash hides: still an edit, never volatile_system
    assert v["cause"] != "volatile_system"


def test_starting_and_stopping_an_explicit_cache_is_a_change():
    r = Run()
    r.turn({"contents": HISTORY[:3]}, usage(9_000), model=EXPLICIT)
    v, _ = r.turn(cached("cachedContents/aaa111", HISTORY), usage(9_400, cached=2_000), model=EXPLICIT)
    assert v["cause"] == "system_edit" and "where the previous turn named none" in v["evidence"]
    v, _ = r.turn({"contents": HISTORY}, usage(9_400), model=EXPLICIT)
    assert v["cause"] == "system_edit" and "names no explicit cache" in v["evidence"]


def test_an_explicit_cache_read_in_full_claims_no_miss_of_what_follows_it():
    # The same cache, read in full both times; 38,000 tokens of contents after it, in no explicit cache.
    # Whether implicit caching also covers them is not known (#170): no routing miss is inferred.
    r = Run()
    contents = HISTORY[:3]
    r.turn(cached("cachedContents/aaa111", contents), usage(70_000, cached=32_000), model=EXPLICIT)
    v, _ = r.turn(cached("cachedContents/aaa111", HISTORY), usage(75_000, cached=32_000), model=EXPLICIT)
    assert v["cause"] == "unknown" and "explicit cache" in v["evidence"], v["evidence"]
    # read less than before: the explicit cache did not serve all it held, judged as any prefix
    v, _ = r.turn(cached("cachedContents/aaa111", HISTORY + [user("more")]), usage(76_000), model=EXPLICIT)
    assert v["cause"] == "routing_miss"


# -- read rounding (provisional, #170) -------------------------------------------------------------

def _pair(model, prev_prompt, prompt, cached):
    prev = RequestSnapshot(model=model, provider="gemini", prompt_tokens=prev_prompt)
    curr = RequestSnapshot(model=model, provider="gemini", prompt_tokens=prompt, cached_tokens=cached)
    return prev, curr


def test_gemini_4_reprocesses_the_last_2050_tokens_of_a_short_turn():
    # Google's caching page: on Gemini 4 a turn that adds under 2,050 tokens re-processes the last
    # 2,050 of the previous request. A read that far short of it is the cache serving all it could.
    assert served_all(*_pair("gemini-4-neon", 10_000, 11_000, 10_000 - 2_050))
    assert not served_all(*_pair("gemini-4-neon", 10_000, 11_000, 10_000 - 2_050 - 200))
    # other Gemini models: one 128-token reporting unit, as for any provider whose reads are not exact
    assert not served_all(*_pair("gemini-3.1-pro-preview", 10_000, 11_000, 10_000 - 2_050))
    assert served_all(*_pair("gemini-3.1-pro-preview", 10_000, 11_000, 10_000 - 100))
    # ... but only for a turn that added under 2,050 tokens: one that added more caches the whole previous
    # request (the same page), and a read 2,050 short of it is a miss
    assert not served_all(*_pair("gemini-4-neon", 10_000, 12_050, 10_000 - 2_050))
    assert served_all(*_pair("gemini-4-neon", 10_000, 12_050, 10_000 - 100))
    assert gemini.read_slack("gemini-4-carbon", 10_000, 1_000, 128) == 2_178
    assert gemini.read_slack("gemini-4-carbon", 3_000, 1_000, 128) == 1_500  # never more than half
    assert gemini.read_slack("gemini-4-carbon", 10_000, 2_050, 128) is None  # the classifier's general rule
    assert gemini.read_slack("gemini-4-carbon", 10_000, None, 128) is None
    assert gemini.read_slack("gemini-2.5-pro", 10_000, 1_000, 128) is None


def test_a_change_inside_the_gemini_4_tail_cost_nothing():
    r = Run()
    r.turn(request(HISTORY[:3]), usage(10_000))
    # the last message of the previous turn re-sent edited, read up to the 2,050-token tail
    edited = HISTORY[:2] + [{"role": "user", "parts": [{"functionResponse": {"name": "get_weather",
                                                                            "response": {"temp_c": 13}}}]}]
    v, _ = r.turn(request(edited + HISTORY[3:]), usage(10_900, cached=7_950))
    assert v["cause"] == "none" and "tool_result_mutation" in v["evidence"]
    classify(*_pair(MODEL, 1, 1, 0))  # (a snapshot pair with no blocks classifies without error)


# -- usage -----------------------------------------------------------------------------------------

def test_usage_mapping_with_thoughts_and_tool_use_prompt():
    meta = usage(10_000, cached=6_000, out=500, thoughts=1_500, tool_use=1_000)
    assert normalize_usage("gemini", meta) == (10_000, 6_000)  # promptTokenCount includes the cached part
    b = breakdown("gemini", meta)
    assert (b.uncached_input, b.cache_read, b.writes, b.output, b.tool_use_input) == (4_000, 6_000, 0, 2_000, 1_000)
    assert b.prompt == 10_000  # the tool-use prompt is apart from the request's prompt
    assert completion_tokens_of("gemini", meta) == 2_000  # candidates + thoughts, both billed as output
    # no cache-write count: the write is "not reported", never a zero
    assert write_reported("gemini", meta) is False
    # no cachedContentTokenCount (the API leaves a zero out) is a read of 0, reported
    plain = usage(10_000)
    assert "cachedContentTokenCount" not in plain and cache_reported("gemini", plain)
    assert normalize_usage("gemini", plain) == (10_000, 0)
    # the SDKs' snake_case dumps read the same
    snake = {"prompt_token_count": 10_000, "cached_content_token_count": 6_000, "candidates_token_count": 500,
             "thoughts_token_count": 1_500, "tool_use_prompt_token_count": 1_000}
    assert breakdown("gemini", snake) == b


def test_the_ledger_row_carries_the_mapped_usage():
    r = Run()
    r.turn(request(HISTORY[:3]), usage(10_000))
    _, entry = r.turn(request(HISTORY), usage(10_500, cached=10_000, out=300, thoughts=700, tool_use=250))
    assert (entry.prompt_tokens, entry.cached_tokens, entry.uncached_tokens) == (10_500, 10_000, 500)
    assert entry.completion_tokens == 1_000 and entry.cache_write_tokens == 0
    assert entry.missed_tokens is None  # what the previous turn left is not known: Gemini reports no writes


# -- prices ----------------------------------------------------------------------------------------

GEMINI_ROWS = ("gemini-4-carbon", "gemini-4-argon", "gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash",
               "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-pro-preview",
               "gemini-3.1-pro-preview-customtools", "gemini-3-flash-preview", "gemini-2.5-pro", "gemini-2.5-flash",
               "gemini-2.5-flash-lite", "publishers/google/models/gemini-2.5-pro",
               "publishers/google/models/gemini-2.5-flash")
# Vertex AI's rows for models the Gemini API routes to another model (read 2026-12-07 from Vertex AI's page only)
VERTEX_ONLY_ROWS = ("publishers/google/models/gemini-3.7-flash", "publishers/google/models/gemini-3.5-flash")


def test_rows_from_google_s_pages():
    for name in GEMINI_ROWS:
        r = T.models[name]
        assert r["provider"] == "gemini"
        assert "ai.google.dev/gemini-api/docs/pricing" in r["source"] and "read 2026-11-30" in r["source"]
        assert "cloud.google.com" in r["source"]  # Vertex AI's page, checked against
        assert not any(k.startswith("cache_write") for k in r), name  # Gemini reports no write
        assert "not modelled" in r["note"] or "Implicit caching only" in r["note"]
    for name in VERTEX_ONLY_ROWS:
        r = T.models[name]
        assert r["provider"] == "gemini" and "not modelled" in r["note"]
        assert r["source"].startswith("https://cloud.google.com/vertex-ai/generative-ai/pricing")
        assert "read 2026-12-07" in r["source"]
    for name in GEMINI_ROWS + VERTEX_ONLY_ROWS:  # rates that follow a row's end name their own page and read
        nxt = T.models[name].get("next")
        assert nxt is None or ("cloud.google.com" in nxt["source"] and "read 2026-12-07" in nxt["source"]), name
    assert {k for k, v in T.models.items() if v.get("provider") == "gemini"} == set(GEMINI_ROWS + VERTEX_ONLY_ROWS)


def test_request_cost_by_hand():
    meta = usage(10_000, cached=6_000, out=500, thoughts=1_500, tool_use=1_000)
    # Gemini 4 Neon: input $3.00, output $15.00, cache read $0.15 per 1M
    # 4,000 uncached x 3.00 + 1,000 tool-use prompt x 3.00 + 6,000 read x 0.15 + 2,000 output x 15.00
    # = 12,000 + 3,000 + 900 + 30,000 = 45,900 per 1M
    assert T.request_cost(MODEL, "gemini", meta) == pytest.approx(45_900e-6)
    parts = T.request_cost_parts(MODEL, "gemini", meta)
    assert parts == pytest.approx({"input": 15_000e-6, "cache_read": 900e-6, "cache_write": 0.0, "output": 30_000e-6})
    # Gemini 2.5 Flash-Lite: 9,000 x 0.10 + 1,000 x 0.01 + 100 x 0.40 = 900 + 10 + 40 = 950 per 1M
    assert T.request_cost("gemini-2.5-flash-lite", "gemini", usage(10_000, cached=1_000)) == pytest.approx(950e-6)


def test_the_long_context_tier():
    # Gemini 3.1 Pro Preview: prompts over 200K at $4.00 input, $18.00 output, $0.40 cache read
    # 250,000-token prompt, 200,000 read: 50,000 x 4.00 + 200,000 x 0.40 + 1,000 x 18.00 = 298,000 per 1M
    assert T.request_cost("gemini-3.1-pro-preview", "gemini",
                          usage(250_000, cached=200_000, out=1_000)) == pytest.approx(0.298)
    # exactly 200,000 is the short tier ("prompts <= 200k tokens"): 200,000 x 2.00 + 1,000 x 12.00
    assert T.request_cost("gemini-3.1-pro-preview", "gemini", usage(200_000, out=1_000)) == pytest.approx(0.412)
    # Gemini 2.5 Pro on Vertex AI (its own row: no end date) over 200K: 210,000 x 2.50 + 1,000 x 15.00 = 540,000
    # per 1M; under: 100,000 x 1.25 + 1,000 x 10.00 = 135,000 per 1M
    pro = priced_as("gemini-2.5-pro", "gemini-2.5-pro", "us-central1")
    assert T.request_cost(pro, "gemini", usage(210_000, out=1_000)) == pytest.approx(0.54)
    assert T.request_cost(pro, "gemini", usage(100_000, out=1_000)) == pytest.approx(0.135)
    # the tool-use prompt does not move a request into the long tier: the tier is the prompt's
    assert T.request_cost("gemini-3.1-pro-preview", "gemini", usage(199_000, out=0, tool_use=5_000)) == pytest.approx(
        (199_000 + 5_000) * 2.00 / 1e6)


def test_vertex_endpoints():
    # Vertex AI: the Global endpoint is the Gemini API's price; Non-global is 1.1x where the page lists it.
    regional = priced_as(MODEL, MODEL, "us-central1")
    assert regional == f"locations/us-central1/publishers/google/models/{MODEL}"
    assert T.rates_for(regional)["input"] == pytest.approx(3.30) and T.rates_for(regional)["cache_read"] == pytest.approx(0.165)
    assert T.rates_for(priced_as(MODEL, MODEL, "global"))["input"] == 3.0
    assert T.rates_for(priced_as("gemini-4-carbon", None, "eu"))["output"] == pytest.approx(22.0)
    # listed on the Global endpoint only: no premium
    assert T.rates_for(priced_as("gemini-3.1-pro-preview", None, "us-east5"))["input"] == 2.0
    # without a location the id is the model's
    assert priced_as(MODEL, MODEL) == MODEL


def test_what_the_rows_do_not_price_is_unknown_not_wrong():
    # another service tier (usageMetadata.serviceTier): the rows hold the standard tier
    assert T.request_cost(MODEL, "gemini", usage(10_000, serviceTier="flex")) is None
    assert T.request_cost(MODEL, "gemini", usage(10_000, serviceTier="standard")) is not None
    # "unspecified" is the API's name for the default tier, standard (REST reference, ServiceTier)
    assert T.request_cost(MODEL, "gemini", usage(10_000, serviceTier="unspecified")) == pytest.approx(
        T.request_cost(MODEL, "gemini", usage(10_000)))
    assert T.request_cost(MODEL, "gemini", usage(10_000, serviceTier="priority")) is None
    # audio in the prompt on a model whose audio input costs more than text
    audio = usage(10_000, promptTokensDetails=[{"modality": "TEXT", "tokenCount": 4_000},
                                               {"modality": "AUDIO", "tokenCount": 6_000}])
    assert T.request_cost("gemini-2.5-flash-lite", "gemini", audio) is None
    assert T.request_cost("gemini-3.5-flash-lite", "gemini", audio) is not None  # one price for every modality
    # an introductory price ends: the rates the page lists from the next day apply
    assert T.resolve("gemini-3.8-flash", today=date(2026, 12, 31))[1]["input"] == 0.75
    assert T.resolve("gemini-3.8-flash", today=date(2027, 1, 1))[1]["input"] == 1.50
    # no usage at all: no cost, not $0
    assert T.request_cost(MODEL, "gemini", {}) is None
    # a Gemini call recorded in OpenAI's shape (the LiteLLM callback's rebuilt chat completion) stays
    # unpriced, as before these rows, until that edge reads the Gemini body it sent (#173, step 3)
    chat = {"prompt_tokens": 10_000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 6_000}}
    assert T.request_cost(MODEL, "openai", chat) is None and T.miss_rate(MODEL, "openai", 10_000) is None
    assert T.miss_rate(MODEL, "gemini", 10_000) == pytest.approx((3.00 - 0.15) / 1e6)


def test_avoidable_cost_of_a_waste_verdict():
    r = Run()
    r.turn(request(), usage(10_000))
    v, entry = r.turn(request(tools=[{"functionDeclarations": [SEARCH, WEATHER]}, {"googleSearch": {}}]),
                      usage(10_500))
    assert v["cause"] == "tool_reserialize" and entry.avoidable_tokens == 10_000
    # 10,000 tokens sent uncached at $3.00 that a hit would have read at $0.15: 10,000 x 2.85 per 1M
    assert entry.avoidable_cost == pytest.approx(0.0285)
    # the request itself: 10,500 x 3.00 + 100 x 15.00 = 33,000 per 1M
    assert entry.cost == pytest.approx(0.033) and entry.price_as_of == T.as_of


# -- round 2 of the review (#221) -------------------------------------------------------------------

# Every Gemini row, as read on 2026-11-30 from https://ai.google.dev/gemini-api/docs/pricing (now
# https://aistudio.google.com/docs/pricing; Standard tab, paid tier) and https://cloud.google.com/model-garden/pricing
# (Standard tab): (input, output, cache read, the >200K tier as (input, output, cache read) or None,
# vertex_premium, valid_until, audio_input_unpriced).
PINNED = {
    "gemini-4-carbon": (4.00, 20.00, 0.20, None, 1.1, None, False),   # the rates from 2026-12-01
    "gemini-4-argon": (4.00, 20.00, 0.20, None, 1.1, None, False),    # the rates from 2026-12-01
    "gemini-4-neon": (3.00, 15.00, 0.15, None, 1.1, None, False),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075, None, 1.1, None, False),
    "gemini-3.8-flash": (0.75, 3.75, 0.075, None, 1.1, "2026-12-31", False),  # introductory
    "gemini-3.6-flash": (0.75, 3.75, 0.075, None, 1.1, "2026-12-31", False),  # introductory
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03, None, 1.1, None, False),
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.025, None, 1.1, None, True),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20, (4.00, 18.00, 0.40), None, None, False),
    "gemini-3.1-pro-preview-customtools": (2.00, 12.00, 0.20, (4.00, 18.00, 0.40), None, None, False),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05, None, None, None, True),
    "gemini-2.5-pro": (1.25, 10.00, 0.125, (2.50, 15.00, 0.25), None, "2026-11-30", False),  # rerouted 12-01
    "gemini-2.5-flash": (0.30, 2.50, 0.03, None, None, "2026-11-30", True),  # rerouted 12-01
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01, None, None, None, True),
    "publishers/google/models/gemini-2.5-pro": (1.25, 10.00, 0.125, (2.50, 15.00, 0.25), None, None, False),
    "publishers/google/models/gemini-2.5-flash": (0.30, 2.50, 0.03, None, None, None, True),
    # read 2026-12-07 from Vertex AI's page
    "publishers/google/models/gemini-3.7-flash": (0.75, 3.75, 0.075, None, 1.1, "2026-12-31", False),  # introductory
    "publishers/google/models/gemini-3.5-flash": (1.50, 9.00, 0.15, None, 1.1, None, False),
}
# The rates that follow a row's valid_until (its `next`), read 2026-12-07: (valid_from, input, output, cache read)
PINNED_NEXT = {
    "gemini-3.8-flash": ("2027-01-01", 1.50, 7.50, 0.15),
    "gemini-3.6-flash": ("2027-01-01", 1.50, 7.50, 0.15),
    "publishers/google/models/gemini-3.7-flash": ("2027-01-01", 1.50, 7.50, 0.15),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_every_gemini_row_is_pinned(name):
    inp, out, read, long, premium, until, audio = PINNED[name]
    r = T.models[name]
    assert (r["input"], r["output"], r["cache_read"]) == (inp, out, read)
    lp = r.get("long_prompt")
    assert (None if lp is None else (lp["above_prompt_tokens"], lp["input"], lp["output"], lp["cache_read"])) == (
        None if long is None else (200_000, *long))
    assert r.get("vertex_premium") == premium and r.get("valid_until") == until
    assert bool(r.get("audio_input_unpriced")) is audio
    nxt = r.get("next")
    assert (None if nxt is None else (nxt["valid_from"], nxt["input"], nxt["output"], nxt["cache_read"])) == (
        PINNED_NEXT.get(name))
    assert nxt is None or not (set(nxt) & {"long_prompt", "next", "valid_until"})  # no tier or end of their own


def test_the_pinned_table_is_the_whole_table():
    assert set(PINNED) == set(GEMINI_ROWS + VERTEX_ONLY_ROWS) == {
        k for k, v in T.models.items() if v.get("provider") == "gemini"}


def test_a_read_above_the_prompt_is_clamped():
    # cachedContentTokenCount is part of promptTokenCount; a count above it is never more than the prompt
    b = breakdown("gemini", usage(1_000, cached=1_500))
    assert (b.uncached_input, b.cache_read) == (0, 1_000)
    assert normalize_usage("gemini", usage(1_000, cached=1_500)) == (1_000, 1_000)


def test_the_2_5_rerouting():
    # Deprecations and pricing pages (read 2026-11-30): from 2026-12-01 Gemini API requests to gemini-2.5-pro
    # are served and billed as gemini-3.8-flash, and to gemini-2.5-flash as gemini-3.5-flash-lite.
    for name in ("gemini-2.5-pro", "gemini-2.5-flash"):
        assert T.resolve(name, today=date(2026, 11, 30))[0] == name
        assert T.resolve(name, today=date(2026, 12, 1)) == (None, None, False)  # unpriced, not overpriced
        # Vertex AI keeps its 2.5 prices: the longest key that matches a located id is Vertex's own row
        for loc in ("global", "us", "us-central1"):
            vertex = priced_as(name, name, loc)
            assert T.resolve(vertex, today=date(2027, 6, 1))[0] == f"publishers/google/models/{name}"
    # a response that names the model that answered is priced as that model
    assert priced_as("gemini-2.5-pro", "gemini-3.8-flash") == "gemini-3.8-flash"
    assert priced_as("gemini-2.5-flash", "gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"
    r = Run()
    _, entry = r.turn(request(), usage(10_000, out=1_000), model="gemini-2.5-pro", answered="gemini-3.5-flash-lite")
    # 10,000 x 0.30 + 1,000 x 2.50 = 5,500 per 1M (3.5 Flash-Lite's rates, not 2.5 Pro's)
    assert entry.cost == pytest.approx(5_500e-6)


def test_the_minimum_is_the_answering_model_s():
    # A 3,000-token repeated prompt on gemini-2.5-pro (minimum 2,048) answered by gemini-3.8-flash (4,096):
    # nothing could be cached, so it is below the minimum, not a routing miss.
    r = Run()
    r.turn(request(HISTORY[:3]), usage(3_000), model="gemini-2.5-pro", answered="gemini-3.8-flash")
    v, _ = r.turn(request(HISTORY), usage(3_300), model="gemini-2.5-pro", answered="gemini-3.8-flash")
    assert v["cause"] == "below_min_prefix", v["evidence"]
    # a response that names no model: the requested model's minimum, as before
    r = Run()
    r.turn(request(HISTORY[:3]), usage(3_000), model="gemini-2.5-pro", answered="")
    v, _ = r.turn(request(HISTORY), usage(3_300), model="gemini-2.5-pro", answered="")
    assert v["cause"] == "routing_miss"


@pytest.mark.parametrize("model", ["gemini-2.0-flash", "gemini-1.5-pro", "gemma-3-27b-it"])
def test_a_model_that_does_not_cache_implicitly_names_no_miss(model):
    # "Implicit caching is enabled by default for all Gemini 2.5 and newer models" (caching page): on another
    # model a read of 0 is no miss. As for an engine with no prefix cache: unknown, legitimate, no cause.
    assert not gemini.caches_implicitly(model) and not cache_reported("gemini", usage(8_000), model=model)
    r = Run()
    r.turn(request(HISTORY[:3]), usage(8_000), model=model)
    v, entry = r.turn(request(HISTORY), usage(8_400), model=model)
    assert (v["cause"], v["legit"]) == ("unknown", True) and "does not cache implicitly" in v["evidence"]
    assert entry.avoidable_tokens == 0 and entry.lifetime_evidence is None
    # a read above 0 (an explicit cache) is reported whatever the model
    assert cache_reported("gemini", usage(8_000, cached=4_000), model=model)


def test_models_that_cache_implicitly():
    for model in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.1-pro-preview", "gemini-4-neon",
                  "models/gemini-3.8-flash", "gemini-2.5-flash-001"):
        assert gemini.caches_implicitly(model), model
        assert cache_reported("gemini", usage(8_000), model=model)
    assert cache_reported("gemini", usage(8_000))  # no model given: as before


def test_a_continuation_resume_is_not_a_retry():
    # continuationToken resumes a generation that stopped; contents "must identically replicate the prompt"
    # (REST reference): the same request again by design, never retry_replay (waste)
    r = Run()
    r.turn(request(), usage(8_000))
    v, _ = r.turn(request(continuationToken="tok-1"), usage(8_000), gap=5.0)
    assert v["cause"] == "unknown" and "continuationToken" in v["evidence"]
    rec = TurnRecord(provider="gemini", api="generate_content", model=MODEL, session_id="s", agent_id="a",
                     request_id="r", **gemini.read_request(request(continuationToken="secret-token")))
    assert rec.facts.continuation and "secret-token" not in json.dumps(rec.to_dict())
    # (left out of the wire form when False, so an older collector still reads the record)
    plain = TurnRecord(provider="gemini", api="generate_content", model=MODEL, session_id="s", agent_id="a",
                       request_id="r", **gemini.read_request(request()))
    assert "continuation" not in plain.to_dict()["facts"]


def test_versioned_names_and_the_custom_tools_endpoint():
    # a stable version is its model's row, reported as approximate (the page prices the model)
    assert T.resolve("gemini-4-neon-002")[0::2] == ("gemini-4-neon", True)
    located = T.resolve("locations/us/publishers/google/models/gemini-2.5-flash-001")[0]
    assert located == "publishers/google/models/gemini-2.5-flash"
    assert T.resolve("gemini-2.5-flash-lite-001")[0] == "gemini-2.5-flash-lite"  # not gemini-2.5-flash
    assert T.resolve("gemini-4-neon-preview")[0] is None  # a variant is not a version
    # the Custom Tools endpoint is priced as 3.1 Pro Preview (pricing page), and judged by its minimum
    assert T.resolve("gemini-3.1-pro-preview-customtools")[0] == "gemini-3.1-pro-preview-customtools"
    assert gemini.min_prefix("gemini-3.1-pro-preview-customtools") == 4096
    assert gemini.min_prefix("gemini-3.8-flash-001") == 4096 and gemini.min_prefix("models/gemini-4-argon") == 4096


def test_the_report_says_why_a_listed_model_is_unpriced():
    from prefixwise.findings import findings, render
    c = Collector(Ledger(), T)
    # a Gemini call recorded in OpenAI's shape (as the LiteLLM callback does today): the row does not price it
    chat = {"prompt_tokens": 8_000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}
    c.ingest(TurnRecord(provider="openai", api="chat", model=MODEL, session_id="s", agent_id="a", request_id="r1",
                        usage=chat))
    c.ingest(TurnRecord(provider="openai", api="chat", model="my-unknown-model", session_id="s2", agent_id="a",
                        request_id="r2", usage=chat))
    f = findings(c.ledger, prices=T)
    assert f["unpriced_models"] == ["gemini-4-neon", "my-unknown-model"] and f["unpriced_listed"] == ["gemini-4-neon"]
    text = render(f)
    assert "Not priced: my-unknown-model (not in the price table" in text
    assert ("Not priced: gemini-4-neon (the price table now has a row for it; these requests were not priced when "
            "recorded") in text


# -- round 3 of the review (#221) -------------------------------------------------------------------

def test_requests_recorded_before_the_table_had_the_row():
    # Two models recorded unpriced under an older table that had no row for them, reported with today's
    # table, which has: the report says so, and not that a rate did not apply.
    from prefixwise.findings import findings, render
    older = PriceTable(models={k: v for k, v in T.models.items() if k not in ("gpt-6-sol", "gpt-6-luna")},
                       as_of="2026-11-28", sources=["an older table"])
    c = Collector(Ledger(), older)
    chat = {"prompt_tokens": 8_000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}
    for i, model in enumerate(("gpt-6-sol", "gpt-6-sol", "gpt-6-luna")):
        c.ingest(TurnRecord(provider="openai", api="chat", model=model, session_id=f"s{i}", agent_id="a",
                            request_id=f"r{i}", usage=chat))
    # recorded now, after gpt-6-sol's row joined the table (priced_since 2026-11-29): the ledger cannot tell
    # whether the table of the day had it, so the wording is neutral
    f = findings(c.ledger, prices=T)
    assert f["unpriced_listed"] == ["gpt-6-luna", "gpt-6-sol"] and f["unpriced_before_row"] == []
    text = render(f)
    assert ("Not priced: gpt-6-luna, gpt-6-sol (the price table now has a row for each; these requests were not "
            "priced when recorded") in text
    assert "its rates" not in text and "not in the price table" not in text
    # recorded on 2026-11-20, before the rows' priced_since (2026-11-29): said plainly
    c.ledger.conn.execute("UPDATE entries SET recorded_at = ?", (1_795_132_800.0,))  # 2026-11-20 UTC
    c.ledger.conn.commit()
    f = findings(c.ledger, prices=T)
    assert f["unpriced_before_row"] == ["gpt-6-luna", "gpt-6-sol"]
    assert ("Not priced: gpt-6-luna, gpt-6-sol (recorded before the price table had a row for each; stored costs "
            "are kept as computed then).") in render(f)
    # one model: "a row for it"
    c.ledger.conn.execute("DELETE FROM entries WHERE model = 'gpt-6-luna'")
    c.ledger.conn.commit()
    assert "Not priced: gpt-6-sol (recorded before the price table had a row for it;" in render(findings(c.ledger,
                                                                                                         prices=T))


@pytest.mark.parametrize("alias", ["gemini-flash-latest", "gemini-pro-latest", "gemini-flash-lite-latest"])
def test_a_latest_alias_caches(alias):
    # A -latest alias points at the newest model of its line (2.5 or later): a real waste cause stays named,
    # even with no modelVersion in the response.
    assert gemini.caches_implicitly(alias) is True and cache_reported("gemini", usage(10_000), model=alias)
    r = Run()
    r.turn(request(), usage(10_000), model=alias, answered="")
    v, entry = r.turn(request(tools=[{"functionDeclarations": [SEARCH, WEATHER]}, {"googleSearch": {}}]),
                      usage(10_500), model=alias, answered="")
    assert (v["cause"], v["legit"]) == ("tool_reserialize", False) and entry.avoidable_tokens == 10_000


def test_an_id_with_no_version_is_unknown_whether_it_caches():
    # Not "does not cache implicitly": whether it does is not known, so no cause and no legitimacy are claimed.
    for model in ("gemini-exp-1206", "tunedModels/my-model", "gemini-embedding-001"):
        assert gemini.caches_implicitly(model) is None, model
    assert gemini.caches_implicitly("gemma-3-27b-it") is False and gemini.caches_implicitly("gemini-2.0-flash") is False
    r = Run()
    r.turn(request(HISTORY[:3]), usage(8_000), model="gemini-exp-1206")
    v, entry = r.turn(request(HISTORY), usage(8_400), model="gemini-exp-1206")
    assert (v["cause"], v["legit"]) == ("unknown", None), v["evidence"]
    assert "names no Gemini version" in v["evidence"] and "does not cache implicitly" not in v["evidence"]
    assert entry.avoidable_tokens == 0 and entry.lifetime_evidence is None


def test_the_cache_is_judged_by_the_model_that_answered():
    # An id that names no version, answered by a model that caches: the answering model decides that the
    # cache is reported, so a real waste cause is named.
    r = Run()
    r.turn(request(), usage(10_000), model="gemini-exp-1206", answered="gemini-4-neon")
    v, entry = r.turn(request(tools=[{"functionDeclarations": [SEARCH, WEATHER]}, {"googleSearch": {}}]),
                      usage(10_500), model="gemini-exp-1206", answered="gemini-4-neon")
    assert (v["cause"], v["legit"]) == ("tool_reserialize", False) and entry.avoidable_tokens == 10_000


def test_the_read_rounding_is_the_model_that_answered():
    # Requested gemini-2.5-pro (128-token rounding), answered by gemini-4-neon: a short turn that read up to
    # the 2,050-token tail Gemini 4 re-processes served all it could, so the change it carries cost nothing.
    r = Run()
    r.turn(request(HISTORY[:3]), usage(10_000), model="gemini-2.5-pro", answered="gemini-4-neon")
    edited = HISTORY[:2] + [{"role": "user", "parts": [{"functionResponse": {"name": "get_weather",
                                                                            "response": {"temp_c": 13}}}]}]
    v, _ = r.turn(request(edited + HISTORY[3:]), usage(10_900, cached=7_950), model="gemini-2.5-pro",
                  answered="gemini-4-neon")
    assert v["cause"] == "none" and "tool_result_mutation" in v["evidence"]
    # the same turn answered by gemini-2.5-pro itself: the change is named
    r = Run()
    r.turn(request(HISTORY[:3]), usage(10_000), model="gemini-2.5-pro")
    v, _ = r.turn(request(edited + HISTORY[3:]), usage(10_900, cached=7_950), model="gemini-2.5-pro")
    assert v["cause"] == "tool_result_mutation"


def test_the_no_cache_override_is_gemini_s_only():
    # A server that reports no cached-token count (Ollama, in OpenAI's shape) is not a Gemini model that does
    # not cache: a change it carries is still named, as before.
    from prefixwise.proxy import extract_blocks as blocks_of
    fp = Fingerprinter()
    c = Collector(Ledger(), T)
    tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in ("a", "b")]
    msgs = [{"role": "system", "content": "You are terse. " * 50}, {"role": "user", "content": "hi"}]
    t = T0
    out = []
    for i, order in enumerate((tools, tools[::-1])):
        body = {"model": "llama3", "messages": msgs, "tools": order}
        t += 10
        rec = TurnRecord(provider="openai", api="chat", model="llama3", session_id="s", agent_id="a",
                         request_id=f"o{i}", sent_at=t, done_at=t + 1,
                         blocks=fp.fingerprint_blocks(blocks_of(body, "openai")),
                         usage={"prompt_tokens": 3_000, "completion_tokens": 5})  # no prompt_tokens_details
        out.append(c.ingest(rec)[0])
    assert out[1]["cause"] == "tool_reserialize", out[1]["evidence"]
    assert "cache implicitly" not in out[1]["evidence"]


# -- round 4 of the review (#221) -------------------------------------------------------------------

NOV_01, NOV_20, NOV_28 = 1_793_491_200.0, 1_795_132_800.0, 1_795_824_000.0  # 2026-11-01, -20, -28 UTC


def _unpriced(models, at):
    """A ledger of unpriced OpenAI rows, recorded under a table without these models' rows, stamped `at`."""
    older = PriceTable(models={k: v for k, v in T.models.items() if k not in models}, as_of="2026-11-01",
                       sources=["an older table"])
    c = Collector(Ledger(), older)
    chat = {"prompt_tokens": 8_000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}
    for i, (model, when) in enumerate(zip(models, at)):
        c.ingest(TurnRecord(provider="openai", api="chat", model=model, session_id=f"s{i}", agent_id="a",
                            request_id=f"r{i}", usage=chat))
        c.ledger.conn.execute("UPDATE entries SET recorded_at = ? WHERE request_id = ?", (when, f"r{i}"))
    c.ledger.conn.commit()
    return c.ledger


def test_a_row_with_no_priced_since_gets_the_neutral_line():
    # gpt-5.6-sol's row has no priced_since: the ledger cannot tell whether its unpriced rows predate it,
    # so the line is neutral, however old the rows are.
    from prefixwise.findings import findings, render
    assert "priced_since" not in T.models["gpt-5.6-sol"]
    f = findings(_unpriced(["gpt-5.6-sol"], [NOV_01]), prices=T)
    assert f["unpriced_listed"] == ["gpt-5.6-sol"] and f["unpriced_before_row"] == []
    text = render(f)
    assert "Not priced: gpt-5.6-sol (the price table now has a row for it; these requests were not priced" in text
    assert "recorded before the price table" not in text
    # the line reads with one pair of parentheses
    line = next(x for x in text.splitlines() if x.startswith("Not priced: gpt-5.6-sol"))
    assert line.count("(") == 1 and line.endswith("usage shape).")


def test_a_row_with_no_recorded_time_is_from_before_the_table_had_the_row():
    # recorded_at is NULL only on rows from before 0.3.1 (2026-11-07), older than any built-in priced_since
    from prefixwise.findings import findings, render
    ledger = _unpriced(["gpt-6-sol"], [NOV_28])
    ledger.conn.execute("UPDATE entries SET recorded_at = NULL")
    ledger.conn.commit()
    f = findings(ledger, prices=T)
    assert f["unpriced_before_row"] == ["gpt-6-sol"]
    assert "Not priced: gpt-6-sol (recorded before the price table had a row for it;" in render(f)


def test_recorded_before_the_row_is_judged_in_the_report_s_window():
    # gpt-6-sol (priced_since 2026-11-29): one unpriced row from 2026-11-20, one from now. Over the whole
    # ledger the two disagree (neutral); in a window that holds only the old one, it was recorded before.
    import time

    from prefixwise.findings import findings, render
    ledger = _unpriced(["gpt-6-sol", "gpt-6-sol"], [NOV_20, time.time()])
    assert findings(ledger, prices=T)["unpriced_before_row"] == []
    f = findings(ledger, since=NOV_01, until=NOV_28, prices=T)
    assert f["unpriced_models"] == ["gpt-6-sol"] and f["unpriced_before_row"] == ["gpt-6-sol"]
    assert "recorded before the price table had a row for it" in render(f)
    f = findings(ledger, since=NOV_28, prices=T)
    assert f["unpriced_before_row"] == []


def test_only_the_listed_latest_aliases_are_placed():
    for alias in ("gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest", "models/gemini-pro-latest"):
        assert gemini.caches_implicitly(alias) is True, alias
    for other in ("gemini-exp-latest", "gemini-ultra-latest", "gemini-live-latest"):
        assert gemini.caches_implicitly(other) is None, other  # not known whether it caches
    assert gemini.caches_implicitly("gemini-1.5-flash-latest") is False  # a version, and before 2.5
