"""Fix toggles and fix advice.

A toggle is a rewrite the proxy can apply to a request before forwarding
it, opt-in and reversible (turn it off and requests go through unchanged).
Only rewrites that cannot change what the prompt means are toggles:

- canonical_tools: tools sorted by name, each tool's keys sorted at every
  depth, and the schema arrays that are sets (`required`, a list `type`)
  sorted; enum, anyOf and other arrays keep their order. The
  provider caches by exact prefix, and tools come first in every
  provider's prefix, so a tool list whose order or key order drifts
  between turns (plugin load order, dict/set iteration, a framework
  rebuilding definitions) misses the whole cache. Sorting is stable:
  same tool set, same bytes, every turn.

- auto_breakpoints (Anthropic): cache_control markers for a request that
  carries none, placed where agents reuse: the end of tools + system and
  the latest message, with a third on the previous user turn when more
  than Anthropic's 20-block lookback lies between. Not lossless for the
  bill (a write costs 1.25x input, 2x for 1 hour, and pays off only when
  read), so the proxy places them only when this edge saw the same
  tools + system within the cache TTL (the session's own previous turn,
  or another session's), the prefix is above the model's minimum, and the
  client set no marker of its own (a client's markers are never moved).
  Proven on Anthropic (E4 live 2026-11-09), so --optimize turns it on.

`--optimize` turns on PROVEN_FIXES, the set with an E4 run behind it, and
any --fix the user names on top.

Everything else is advice: changes only the application can make safely
(moving a timestamp out of the system prompt changes the text the model
reads). FIX_ADVICE maps each wasteful cause to its fix, and says whether
the proxy can apply it.

A fix ships as "recommended" on predicted savings (the avoidable tokens
the ledger attributes to its cause) and is "proven" only after a replay
(experiments/e4) shows realised savings of at least half the prediction
with task success flat.
"""

from __future__ import annotations

import json

from .fingerprint import cache_markers, schema_sets

AVAILABLE_FIXES = ("canonical_tools", "auto_breakpoints", "cache_key")
PROVEN_FIXES = ("canonical_tools", "auto_breakpoints")  # what --optimize turns on; a fix joins after an E4 run (FIX_STATUS)
OPTIMIZE = "optimize"  # the name --optimize stands for in a fix list

# Evidence per fix. Change only with a committed E4 run behind it.
FIX_STATUS = {
    "canonical_tools": {
        "status": "proven",
        "evidence": "E4 live 2026-11-06: 99.9% of predicted savings realised on Anthropic (Haiku 5.5), "
                    "97.5% on vLLM (Qwen3-4B); task success flat (0/60 and 1/60 turns changed). "
                    "experiments/e4/runs/2026-11-06-live.md",
    },
    "auto_breakpoints": {
        "status": "proven",
        "evidence": "E4 live 2026-11-09 on Anthropic (Haiku 5.5), a client with no cache_control: 106.8% of "
                    "predicted savings realised, prompt-side cost down 85.6% with the write surcharge included, "
                    "task success flat (59/60 off, 60/60 on), no marker rejected. Multi-turn sessions; one model. "
                    "experiments/e4/runs/2026-11-09-auto-breakpoints-live.md",
    },
    "cache_key": {
        "status": "recommended",
        "evidence": "Not yet an E4 run. Live 2026-11-22/23 (experiments/litellm): OpenAI's Responses API without "
                    "prompt_cache_key read under half of the cached prefix (or reported no usage) on 93 of 132 turns "
                    "replaying four real Claude Code conversations through LiteLLM, against 5 of 116 on Chat Completions. In a probe of one "
                    "conversation on its own, the Responses API read nothing on most turns without the key and "
                    "the prefix on 3 of 3 with it (gpt-4.1-mini; runs/2026-11-22-live.md).",
    },
}


def cache_key_for(session_id: str, hmac_key: bytes | None = None) -> str:
    """The prompt_cache_key --fix cache_key sends for a conversation: stable for the session, and a hash,
    so the session id itself (which may name a user) never reaches the provider. Keyed with
    PREFIXWISE_HMAC_KEY when one is set, so a guessable id ("alice") cannot be recovered from the key."""
    import hashlib
    import hmac
    raw = str(session_id).encode("utf-8", "surrogatepass")
    digest = (hmac.new(hmac_key, raw, hashlib.sha256) if hmac_key else hashlib.sha256(raw)).hexdigest()
    return "pw-" + digest[:32]

MARKER = {"type": "ephemeral"}
_THINKING = ("thinking", "redacted_thinking")  # Anthropic rejects cache_control on these
LOOKBACK_BLOCKS = 20  # Anthropic checks this many blocks before each marker for an earlier entry
_CHARS_PER_TOKEN = 4  # a generous estimate: an over-count places a marker below the minimum, which Anthropic ignores at no cost


def _with_marker(block) -> dict:
    return {**block, "cache_control": MARKER} if isinstance(block, dict) else {"type": "text", "text": str(block),
                                                                                 "cache_control": MARKER}


def _mark_last(content):
    """A message's content with a marker on its last block (a string becomes one text block); None
    when the last block is a thinking block, which cannot carry one."""
    if isinstance(content, list) and content:
        if isinstance(content[-1], dict) and content[-1].get("type") in _THINKING:
            return None
        return content[:-1] + [_with_marker(content[-1])]
    if isinstance(content, str) and content:
        return [_with_marker(content)]
    return None


def _n_blocks(content) -> int:
    return len(content) if isinstance(content, list) else (1 if content not in (None, "") else 0)


def auto_breakpoints(body: dict, min_prefix_tokens: int = 1024) -> dict | None:
    """An Anthropic Messages body with cache_control markers placed, or None when none belongs:
    the client set a marker anywhere (never moved), there is no tools + system prefix, or the
    prefix is estimated below `min_prefix_tokens` (Anthropic would ignore the marker). Marker 1
    ends tools + system (on the last system block, which covers the tools before it; on the last
    tool when there is no system). Marker 2 is on the last block of the last message. Marker 3 is
    on the last block of the previous user turn when more than LOOKBACK_BLOCKS blocks follow it,
    where the previous request's marker 2 sat. Never mutates body."""
    if cache_markers(body):  # a marker the client set, not the word in its text or a schema
        return None
    tools, system = body.get("tools"), body.get("system")
    if not tools and not system:
        return None
    if len(json.dumps(tools or [], default=str)) + len(json.dumps(system or "", default=str)) \
            < min_prefix_tokens * _CHARS_PER_TOKEN:
        return None
    out = dict(body)
    if isinstance(system, list) and system:
        out["system"] = system[:-1] + [_with_marker(system[-1])]
    elif isinstance(system, str) and system:
        out["system"] = [_with_marker(system)]
    elif isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        out["tools"] = tools[:-1] + [_with_marker(tools[-1])]
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict):
        marked = _mark_last(msgs[-1].get("content"))
        if marked is not None:
            msgs = msgs[:-1] + [{**msgs[-1], "content": marked}]
            # the previous user turn: the previous request ended there, so its marker 2 sat there
            after = _n_blocks(msgs[-1].get("content"))
            for i in range(len(msgs) - 2, -1, -1):
                m = msgs[i]
                if isinstance(m, dict) and m.get("role") == "user":
                    if after > LOOKBACK_BLOCKS:
                        prev = _mark_last(m.get("content"))
                        if prev is not None:
                            msgs = msgs[:i] + [{**m, "content": prev}] + msgs[i + 1:]
                    break
                after += _n_blocks(m.get("content")) if isinstance(m, dict) else 0
            out["messages"] = msgs
    return out


def _tool_name(tool: object) -> str | None:
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"])  # OpenAI chat completions
    return str(tool["name"]) if tool.get("name") else None  # Anthropic, Responses API


def _sorted_keys(value: object) -> object:
    # json round trip with sort_keys: nested dicts come back in sorted key order.
    return json.loads(json.dumps(value, sort_keys=True))


def _marker_of(tool: object):
    """(where, value) of a tool's cache_control: on the tool itself (Anthropic), or inside its
    `function` (a shape LiteLLM also reads); (None, None) when it has none."""
    if not isinstance(tool, dict):
        return None, None
    if "cache_control" in tool:
        return "tool", tool["cache_control"]
    fn = tool.get("function")
    if isinstance(fn, dict) and "cache_control" in fn:
        return "function", fn["cache_control"]
    return None, None


def _tool_without_marker(tool: object) -> object:
    where, _ = _marker_of(tool)
    if where == "tool":
        return {k: v for k, v in tool.items() if k != "cache_control"}
    if where == "function":
        return {**tool, "function": {k: v for k, v in tool["function"].items() if k != "cache_control"}}
    return tool


def _tool_with_marker(tool: object, where: str, value) -> object:
    if not isinstance(tool, dict):
        return tool
    if where == "function" and isinstance(tool.get("function"), dict):
        return {**tool, "function": {**tool["function"], "cache_control": value}}
    return {**tool, "cache_control": value}


def _takes_marker(tool: object) -> bool:
    """Whether a `cache_control` may be put on this tool. Not on a tool-search tool or a tool whose
    loading is deferred (they are not part of the prompt's tool prefix; LiteLLM never marks them),
    nor on something that is not a tool object."""
    if not isinstance(tool, dict):
        return False
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
    return (not tool.get("defer_loading") and not fn.get("defer_loading")
            and not str(tool.get("type") or "").startswith("tool_search_tool"))


def canonical_tools(tools: list) -> list:
    """Tools sorted by name (unnamed tools keep their order, at the end), with every tool's keys
    sorted and its schema's set arrays (`required`, a list `type`) sorted. Same set in, same bytes
    out.

    A `cache_control` marker on a tool is a position, not a property of that tool: it caches the
    tools up to and including it. So the list is sorted within each stretch that ends at a marker,
    and the marker goes back at the end of its stretch: it covers the same tools as the client
    marked, in an order that no longer depends on how the client listed them. (Sorting the whole
    list moved a marker with its tool, so one on the last tool, which caches every tool, could end
    up covering one.) The marker may therefore sit on another tool than the client put it on. It is
    only put on a tool that can carry one: tools that cannot are ordered first in their stretch,
    and a stretch with no tool that can is left as the client sent it."""
    def ordered(stretch: list) -> list:
        named = sorted((t for t in stretch if _tool_name(t) is not None), key=_tool_name)
        return named + [t for t in stretch if _tool_name(t) is None]

    out: list = []
    stretch: list = []  # the client's tools since the last marker, marker included, untouched
    for tool in tools:
        stretch.append(tool)
        where, value = _marker_of(tool)
        if where is None:
            continue
        bare = [_tool_without_marker(t) for t in stretch]
        carriers = ordered([t for t in bare if _takes_marker(t)])
        if not carriers:
            out.extend(stretch)  # nothing here may carry the marker: as sent
        else:
            done = [_sorted_keys(schema_sets(t)) for t in ordered([t for t in bare if not _takes_marker(t)]) + carriers]
            done[-1] = _sorted_keys(_tool_with_marker(done[-1], where, value))
            out.extend(done)
        stretch = []
    out.extend(_sorted_keys(schema_sets(t)) for t in ordered(stretch))
    return out


def apply_fixes(body: dict, fixes: tuple[str, ...] | list[str]) -> tuple[dict, list[str]]:
    """Return (body to forward, fixes that changed it). Never mutates body."""
    applied: list[str] = []
    out = body
    if "canonical_tools" in fixes and isinstance(body.get("tools"), list) and body["tools"]:
        tools = canonical_tools(body["tools"])
        if tools != body["tools"] or json.dumps(tools) != json.dumps(body["tools"]):
            out = {**out, "tools": tools}
            applied.append("canonical_tools")
    return out, applied


def parse_fixes(spec: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """'canonical_tools,other' or a list -> validated tuple. 'optimize' stands for PROVEN_FIXES.
    Unknown names raise."""
    if not spec:
        return ()
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec) if s and s.strip()]
    if OPTIMIZE in names:
        names = [n for n in names if n != OPTIMIZE] + list(PROVEN_FIXES)
    unknown = [n for n in names if n not in AVAILABLE_FIXES]
    if unknown:
        raise ValueError(f"unknown fix {unknown}; available: {', '.join(AVAILABLE_FIXES)}")
    return tuple(dict.fromkeys(names))


# Cause -> how to fix it. "toggle" names a proxy fix that applies it for you.
# Where a --fix can be applied, said once under any advice that names one (#184): Prefixwise rewrites a
# request only where it forwards it. prefixwise.wrap and the LiteLLM callback see the request after the
# client sent it, so there the change is the user's to make.
FIX_WHERE = ("--fix works where Prefixwise forwards the requests: prefixwise serve, prefixwise run, and "
             "PREFIXWISE_FIX in the vLLM middleware. Through prefixwise.wrap or the LiteLLM callback it only "
             "records, so make the change in your own code.")

FIX_ADVICE: dict[str, dict] = {
    "tool_reserialize": {"toggle": "canonical_tools",
                         "fix": "Send tools in a fixed order with deterministic serialization "
                                "(or let the proxy do it: prefixwise serve --fix canonical_tools)."},
    "volatile_system": {"toggle": None,
                        "fix": "Move dates, times and ids out of the system prompt, to the end of the prompt or "
                               "the latest user message, in one fixed format (a working directory there keeps "
                               "other sessions from sharing the prefix)."},
    "tool_result_mutation": {"toggle": None,
                             "fix": "Store each tool result once, exactly as first sent; never re-render it."},
    "history_edit": {"toggle": None,
                     "fix": "Append to the conversation; do not rewrite earlier messages. If you must, "
                            "send X-Prefixwise-Compaction-Event: 1 and compact at task boundaries."},
    "retry_replay": {"toggle": None,
                     "fix": "Check retry logic: identical requests within seconds are re-billed in full."},
    "breakpoint_misplaced": {"toggle": "auto_breakpoints",
                             "fix": "Anthropic: add a cache_control breakpoint after the stable prefix "
                                    "(tools and system), and one on the last message so the growing "
                                    "history is cached too."},
}


# Findings beside the verdict (not causes) -> how to fix them. Each has its own ledger columns, so a
# cause's avoidable tokens stay that cause's; `recommend` ranks them with the causes.
FINDING_ADVICE: dict[str, dict] = {
    "instructions_uncached": {
        "toggle": None,
        "fix": "OpenAI Responses API, GPT-6.2 and later: move reusable top-level instructions into a developer "
               "message at the beginning of input. Those models append top-level instructions after input and "
               "bill them uncached on every request, even on a cache hit; keep top-level instructions for "
               "guidance that changes per request."},
    "rebuild_overhang": {
        "toggle": None,
        "fix": "Put a cache_control breakpoint just before the part that gets compacted, and keep it there on "
               "every turn so its entry is written and then read; or compact only after the cache has expired (an "
               "idle gap past its lifetime), when the rebuild costs nothing extra. A provider rebuilds its cache "
               "from the last cached point at or before the first changed block, not from the change: with "
               "breakpoints only on the system prompt and the last message, an edit more than 20 positions back "
               "(Anthropic's lookback window) rewrites everything after the system prompt.",
        # (added to the fix when LiteLLM placed the markers: prefixwise.litellm_callback)
        "litellm": " LiteLLM placed these markers (cache_control_injection_points): add an injection point on "
                   "the message just before the part that gets compacted (location \"message\" with its index)."},
}


# Detail -> its fix (printed by findings.render, under the cause it came with).
DETAIL_ADVICE: dict[str, str] = {
    "whitespace_only": (
        "Keep the formatting stable: send each text exactly as it was first sent, with the same indentation, "
        "line endings and trailing newline, or have the formatter or serializer that writes it produce the same "
        "output every time. Whitespace between the request's JSON tokens is not part of the prompt; whitespace "
        "inside a string is."),
    "session_header_dropped": (
        "Send the conversation's id as a body session_id as well as the x-session-id header: SGLang reads the "
        "session from the body only, and a body field passes through sgl-router, which per sglang#47763 forwards "
        "only an allowlist of headers (should_forward_request_header), without x-session-id. SGLang PR #45620 would "
        "read the header when the body has no session_id; it is not merged."),
    # Anthropic's async tools docs (async-tools-with-other-features, Prompt caching) and prompt-caching docs
    # (Pre-warming the cache), read 2026-12-11.
    "wait_tool_added": (
        "Declare the wait tool on the first request of the conversation, and keep it on every later request "
        "that sends tools. Adding it later changes tools, which invalidates the cache."),
    "wait_outlasted_cache": (
        "To keep the cache during a long wait, send the request that Claude answered with the wait call again "
        "with max_tokens: 0 before the cache expires, with the same thinking setting and effort as that request: "
        "with others it writes a cache entry the next request does not read. A max_tokens: 0 request cannot set "
        "stream: true, thinking type \"enabled\", output_config.format, or a tool_choice of tool or any, so a "
        "conversation with thinking type \"enabled\" cannot keep its cache this way. For that "
        "conversation, use the 1-hour cache (cache_control ttl \"1h\") instead: Anthropic's prompt-caching docs "
        "(Pre-warming the cache) give it for longer gaps."),
}


# Anthropic's multipliers on the input rate: a 5-minute cache write 1.25x, a read 0.1x (docs.anthropic.com
# prompt caching pricing, Nov 2026). auto_breakpoints places 5-minute markers only. Against a placed marker
# counts the surcharge above sending the tokens uncached, 0.25 per token written; a read saves 0.9.
_WRITE_SURCHARGE = 0.25
_READ_SAVING = 0.9


def breakpoints_paid(ledger) -> dict | None:
    """Did the markers auto_breakpoints placed pay for themselves? Over the rows it rewrote: the cache
    writes those markers caused, the reads they enabled (Anthropic serves no read without a marker; a
    few may be of entries another client's own markers wrote, whose write is not counted here), and
    the reads' saving against the writes' surcharge, in input-token equivalents. Reads of these writes
    by a client with its own markers are not credited. None when it rewrote nothing. A model from
    the multipliers above, not a bill."""
    conn = ledger.conn  # before the lock: it commits what other Ledgers on the file have queued
    with ledger._lock:
        rows = conn.execute(
            "SELECT cache_write_tokens, cached_tokens FROM entries "
            "WHERE fixes IS NOT NULL AND (',' || fixes || ',') LIKE '%,auto_breakpoints,%' AND error IS NULL").fetchall()
    if not rows:
        return None
    written = sum(w or 0 for w, _ in rows)
    read = sum(r or 0 for _, r in rows)
    surcharge = written * _WRITE_SURCHARGE
    saving = read * _READ_SAVING
    return {"requests": len(rows), "written_tokens": written, "read_tokens": read,
            "write_surcharge_token_equivalents": round(surcharge), "read_saving_token_equivalents": round(saving),
            "net_token_equivalents": round(saving - surcharge),
            "paid": (saving > surcharge) if (written or read) else None}


def recommend(ledger) -> dict:
    """Fixes ranked by the avoidable tokens this ledger attributes to their cause, or to a finding beside
    the verdict (`finding`, with `cause` None: instructions_uncached), the data behind `prefixwise fixes`
    and GET /api/v1/fixes."""
    from . import metrics

    total = metrics.query(ledger, ["prompt_tokens"])
    prompt = total[0]["prompt_tokens"] if total else 0
    rows = {r["cause"]: r for r in metrics.query(
        ledger, ["requests", "avoidable_tokens", "avoidable_cost_usd", "requests_priced"], by="cause")}
    conn = ledger.conn  # before the lock, as above
    with ledger._lock:
        fixed = dict(conn.execute(
            "SELECT fixes, COUNT(*) FROM entries WHERE fixes IS NOT NULL GROUP BY fixes").fetchall())
    recs = []
    for cause, advice in FIX_ADVICE.items():
        r = rows.get(cause)
        if not r or not r["avoidable_tokens"]:
            continue
        status = FIX_STATUS.get(advice["toggle"] or "", {})
        recs.append({"cause": cause, "finding": None, "requests": r["requests"],
                     "predicted_savings_tokens": r["avoidable_tokens"],
                     "predicted_savings_usd": r["avoidable_cost_usd"],
                     "unpriced_requests": r["requests"] - (r["requests_priced"] or 0),
                     "share_of_prompt_tokens": (r["avoidable_tokens"] / prompt) if prompt else None,
                     "fix": advice["fix"], "proxy_toggle": advice["toggle"],
                     "status": status.get("status") or "recommended (predicted; prove it with experiments/e4)",
                     "evidence": status.get("evidence")})
    found = metrics.query(ledger, ["requests_instructions_uncached", "instructions_uncached_tokens",
                                   "instructions_uncached_cost_usd", "requests_instructions_uncached_priced"])
    f = found[0] if found else {}
    if f.get("instructions_uncached_tokens"):
        n, tokens = f["requests_instructions_uncached"], f["instructions_uncached_tokens"]
        recs.append({"cause": None, "finding": "instructions_uncached", "requests": n,
                     "predicted_savings_tokens": tokens, "predicted_savings_usd": f["instructions_uncached_cost_usd"],
                     "unpriced_requests": n - (f["requests_instructions_uncached_priced"] or 0),
                     "share_of_prompt_tokens": (tokens / prompt) if prompt else None,
                     "fix": FINDING_ADVICE["instructions_uncached"]["fix"], "proxy_toggle": None,
                     "status": "recommended (predicted from an estimate; prove it with experiments/e4)",
                     "evidence": "OpenAI's prompt-caching guide (read 2026-12-07); the tokens are an estimate, "
                                 "not measured"})
    recs.sort(key=lambda x: -x["predicted_savings_tokens"])
    return {"recommendations": recs, "requests_rewritten_by_fixes": fixed, "auto_breakpoints": breakpoints_paid(ledger)}
