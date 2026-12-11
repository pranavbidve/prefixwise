"""Sub-reasons: the why behind a cause, for the ways agents break the cache in practice.

The cause says what broke reuse first; the detail says why, where the evidence allows.
A detail is claimed only when every precondition below holds; "no detail" is always
an acceptable answer, a wrong one is not. Sources: Anthropic's prompt-caching and
extended-thinking docs (Nov 2026), Claude Code / Codex / opencode / LiteLLM issues.

  ttl_shortened      The previous request asked for a 1-hour cache on every breakpoint
                     (and used no server tools, which add a 5-minute breakpoint), yet
                     Anthropic reports its write in the 5-minute bucket only, and this
                     request was sent more than 5 minutes after that one was sent (the
                     entry's age: the previous turn's generation time counts). Promotes a
                     routing_miss/unknown to ttl_expired.
  lookback_exceeded  Anthropic checks at most 20 positions back from each breakpoint
                     (a run of tool_use blocks, or of tool_result blocks, is one
                     position). Claimed when tools, system and earlier messages are
                     provably unchanged, the previous request wrote at its breakpoint,
                     this request was sent within 5 minutes of that one being sent (so
                     even a 5-minute write was alive), and every breakpoint now is at least
                     22 positions past that write (20 per the docs, plus a margin for
                     how blocks are counted). Promotes routing_miss/unknown to
                     breakpoint_misplaced: an earlier breakpoint fixes it.
  read_step_inferred (set by the classifier) below_min_prefix where the provider's minimum is not known: every
                     read seen on the model is a multiple of one step (the greatest common divisor of at least
                     3 reads, with two different values), and the previous request was shorter than one step,
                     so none of it could have been cached. Inferred from the reads, not stated by the provider.
  host_restored      a hit (none) behind one self-hosted engine with KV events, where blocks of
                     the previous request that this read covered had been removed from the
                     GPU: the prefix came back from a host or offload tier (vLLM CPU offload,
                     LMCache, SGLang HiCache) without recomputing prefill. A hit, but one that
                     cost a restore; it says the GPU cache alone is too small for the session.
  output_rerendered  a hit (none) behind a self-hosted engine (vLLM, SGLang) where the read covered
                     the previous prompt and stopped there: none of the previous turn's output (at
                     least 160 tokens) was read back, although the request repeats the earlier
                     messages. The chat template renders history differently from how it was
                     generated (Qwen3 drops reasoning; a thinking stub differs), or the client did
                     not resend the output, so each turn re-prefills it. Not waste the client
                     caused and not an eviction: the cost of the template. Engines only: a hosted
                     API counts reasoning it never returns in the output, and may not cache output
                     at all, so there the comparison means nothing. Below 160 output tokens the
                     rounding of reads could hide a reused output, so nothing is claimed. Live
                     (experiments/e_template): the previous output was recomputed on 47 of 50 turns
                     on vLLM and SGLang, 25-36% of prompt tokens; the detail, added after that run,
                     would have named 29 of them (the floor leaves the short answers out). Live on a
                     DeepSeek-R1 distill: 25 of 25 turns (57%); on Qwen2.5, whose template keeps
                     history as generated: 0 of 25.
  thinking_stripped  history_edit on a model that keeps earlier turns' thinking (Opus
                     4.5+, Sonnet 4.6+, Haiku 5.5, Fable, Mythos), where the only
                     change to earlier messages is removed thinking blocks. On other
                     models the API strips them itself, so it is no cause.
  markers_ignored    cache_control on the last block, a prompt of at least 8,192 tokens
                     (twice the largest minimum of any model), and nothing written or
                     read: the markers did not reach a caching endpoint.
  sent_before_cache_written
                     The first request of a session, sent within 1 second of another
                     request with the same model, credentials, tools and system prompt
                     that was still waiting for its response (a fan-out): the entry did
                     not exist yet.
  volatile_prefix_at_start
                     The first request of a session (first_write), reading nothing, within the
                     cache window (5 minutes, counted from when that request was sent) of another
                     session's completed request with the same model, credential and tools
                     (canonically) and a system prompt that differs only in volatile values (a
                     timestamp set at session start, a per-user id): a restart,
                     or another user of the same prompt, recomputed a prefix it could have
                     shared. Says what differed (dates/times, ids, or mixed), from per-kind masked
                     keys; no text is kept. Any provider; on Anthropic the other request must have
                     written an entry ending inside tools+system. Judged after
                     shared_prefix_not_reused (an exact match within reach wins). The prefix's
                     size is not measured, so the cause stays first_write with no avoidable
                     tokens; the report prints the fix.
  shared_prefix_not_reused
                     Anthropic: the first request of a session, sent within 5 minutes
                     of another session's request being sent (same model, credentials,
                     tools and system prompt) that wrote an entry ending inside tools/system,
                     with a breakpoint here that could reach it, yet it read little.
  cache_key_changed  OpenAI prompt_cache_key differs from the previous turn's.
  session_header_dropped
                     An eviction (the cause stays evicted) on SGLang whose /server_info shows
                     --enable-session-radix-cache, where the client sent x-session-id and no body
                     session_id reached the worker. SGLang reads the session only from the body
                     (sglang#47763; #45620 would read the header, and is not merged), and the RFC
                     reports that sgl-router does not forward it. With the flag on, KV that no session holds is
                     evicted first, so this conversation's prefix went before registered sessions'.
                     Not a cause of its own: the miss is an eviction, and a session holds KV softly,
                     so it might have been evicted anyway. Live (SGLang 0.5.23, Qwen2.5-1.5B, a
                     16,384-token pool flooded between turns): turn 2 read 4,000 of 4,012 tokens with
                     a body session_id and 3 of 4,012 without; with the flag off, 3 of 4,012 either way.
  wait_tool_added    tool_catalog_change where this request declares Anthropic's async wait tool (a `tools`
                     entry of type wait_20261101) and the previous turn did not. Anthropic's async tools docs
                     (async-tools-with-other-features, Prompt caching, read 2026-12-11): adding it "changes
                     `tools`, which invalidates the cache. Declare it on the first request."
  wait_outlasted_cache
                     ttl_expired where this request declares the wait tool and its last message answers a
                     call named `wait`. That call is the wait tool's: "A custom tool named `wait` doesn't
                     count as the wait tool, and `tools` can't have both" (make-tool-calls-async, Declare the
                     wait tool, read 2026-12-11). The same docs: to keep the cache during a long wait, send the
                     request that Claude answered with the wait call again with `max_tokens: 0` before the
                     cache expires. Neither is set by the log importers (Claude Code, Codex): their logs do
                     not record the request's `tools`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field

import threading
from collections import OrderedDict

from .classifier import MARKERS_MIN_PROMPT  # twice the largest minimum cacheable prefix of any Claude model
from .fingerprint import cache_markers, mask_only, mask_volatiles, rendered_bytes, schema_sets, without_cache_markers
from .gemini import facts_view as gemini_facts_view, field as gemini_field

LOOKBACK_POSITIONS = 20  # Anthropic: positions checked per breakpoint, the breakpoint itself first
LOOKBACK_CLAIM = LOOKBACK_POSITIONS + 2  # claim only this far out: block counting may differ slightly
FANOUT_SECONDS = 1.0  # a request sent this soon after a same-prefix one: its prefill cannot be done
SHARED_WINDOW = 300.0  # seconds: the default Anthropic cache lifetime
_THINKING = ("thinking", "redacted_thinking")
_COLLAPSE = ("tool_use", "tool_result")  # a run of these is one lookback position
# Anthropic models that keep earlier turns' thinking in context (thinking docs, "preservation by model").
_KEEPS_THINKING = re.compile(r"opus-4-[5-9]|opus-[5-9]|sonnet-4-[6-9]|sonnet-[5-9]|haiku-5-5|haiku-[6-9]|fable|mythos")


def keeps_thinking(model: str) -> bool:
    return bool(_KEEPS_THINKING.search((model or "").lower()))


@dataclass
class Facts:
    """What the proxy knows about one request beyond its block fingerprints."""
    provider: str = ""
    model: str = ""
    prefix_key: str | None = None  # model, credentials, tools and system prompt as sent
    # The same prefix in other forms, for the cross-session comparison: canonical (key order and markers
    # aside), with every volatile value in the system prompt masked, with dates and times only, with
    # ids only. Tools are compared canonically in all of them: a tool that changed is a catalog change.
    prefix_key_canonical: str | None = None
    prefix_key_masked: str | None = None
    prefix_key_masked_time: str | None = None
    prefix_key_masked_id: str | None = None
    sys_end: int = 0  # lookback positions taken by tools and system
    breakpoints: list[int] = field(default_factory=list)  # lookback positions carrying cache_control
    n_pos: int = 0
    msgs: list[str] = field(default_factory=list)  # per-message hashes (cache_control removed)
    nothink: list[str] = field(default_factory=list)  # the same, thinking blocks removed
    had_thinking: bool = False
    all_1h: bool = False  # every cache_control asks for ttl 1h
    server_tools: bool = False  # server tools add an automatic 5-minute breakpoint
    cache_key: str | None = None
    sent_at: float | None = None
    done_at: float | None = None
    write_5m: int = 0
    write_1h: int = 0
    cache_write: int = 0
    prompt_tokens: int = 0  # this request's prompt and output, from its usage (output_rerendered reads
    completion_tokens: int = 0  # the previous turn's)
    fanout_age: float | None = None  # seconds since a same-prefix request still in flight was sent
    shared_age: float | None = None  # seconds since another session sent a request that wrote an entry inside tools/system
    shared_write_pos: int | None = None  # where that entry ends
    volatile_shared_age: float | None = None  # seconds since another session sent a (since completed) request
    #   whose tools+system equal this one's except for volatile values in the system prompt (a fresh timestamp)
    volatile_shared_wrote: bool = False  # that request wrote a cache entry ending inside tools+system
    volatile_shared_kind: str | None = None  # what differed: "date" (dates/times only), "id", or "mixed"
    # SGLang with --enable-session-radix-cache, a client x-session-id, and no body session_id sent: the
    # worker never registered this request's session, so its KV had no session protection.
    session_unprotected: bool = False
    # The engine keeps no prefix cache (SGLang --disable-radix-cache, which HiSparse requires and
    # deterministic inference sets on most backends): nothing can be read back, so no cause applies.
    no_prefix_cache: bool = False
    # Gemini: the request resumes a generation that stopped (`continuationToken`), sending the same
    # contents again by the API's own rule: never a retry.
    continuation: bool = False
    # OpenAI Responses: the request carries top-level `instructions` (their block, the first system block,
    # holds their size). A model that appends them after `input` bills them uncached
    # (classifier.instructions_after_input): the collector's instructions_uncached finding.
    instructions: bool = False
    # What the conversation was waiting on before this request (LedgerEntry.waited_on): read from its end
    # (`waited_on`). A label or a tool's name, never text.
    waited_on: str | None = None
    # Anthropic async tools: None, or WAIT_DECLARED (the request declares the wait tool, a `tools` entry of type
    # WAIT_TOOL_TYPE) or WAIT_ANSWERED (and its last message answers a call named `wait`, which is then the wait
    # tool's: "A custom tool named `wait` doesn't count as the wait tool, and `tools` can't have both",
    # make-tool-calls-async, read 2026-12-11).
    wait_tool: str | None = None


# The wait tool's type, as Anthropic's async tools docs give it ("Always `wait_20261101`", read 2026-12-11).
WAIT_TOOL_TYPE = "wait_20261101"
WAIT_DECLARED, WAIT_ANSWERED = "declared", "answered"
WAIT_TOOL_VALUES = (WAIT_DECLARED, WAIT_ANSWERED)


# A tool's name as a waited_on label carries it: an identifier from the tool's definition. Anything else
# (spaces, other characters, longer) is recorded as "tool" alone, so no free text can ride in a name.
TOOL_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
TOOL_PREFIX = "tool:"
# Every waited_on label but "tool:<name>", and how the report says it.
WAITED_LABELS = {"message": "the next message (a person, another agent or a notice: a request does not say which)",
                 "tool": "a tool call",
                 "person": "a person's message",
                 "parent_agent": "a message from the parent agent",
                 "agent": "a message from another agent, such as a subagent reporting back",
                 "background_task": "a background job's notice that it finished"}


def tool_label(name) -> str:
    return TOOL_PREFIX + name if isinstance(name, str) and TOOL_NAME.fullmatch(name) else "tool"


def tool_of(label) -> str | None:
    """The tool's name in a "tool:<name>" label; None for any other label."""
    return label[len(TOOL_PREFIX):] if isinstance(label, str) and label.startswith(TOOL_PREFIX) else None


def is_tool_wait(label) -> bool:
    return label == "tool" or tool_of(label) is not None


def valid_waited_on(label) -> bool:
    name = tool_of(label)
    return label in WAITED_LABELS if name is None else TOOL_NAME.fullmatch(name) is not None


def waited_plain(label) -> str:
    """A waited_on label in the report's words."""
    name = tool_of(label)
    return f"a {name} tool call" if name else WAITED_LABELS.get(label, "not known")


def answered_tool(content, names: dict) -> str | None:
    """The label of a message's tool results (Anthropic `tool_result` blocks): the tool whose call the last
    one answers, by its id in `names`; None when the message carries no tool result."""
    if not isinstance(content, list):
        return None
    results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
    return tool_label(names.get(results[-1].get("tool_use_id"))) if results else None


def tool_call_names(items: list) -> dict:
    """A tool call's id -> its name, from the calls a request's messages carry (Anthropic `tool_use` blocks,
    OpenAI chat `tool_calls`, Responses `function_call` items)."""
    names: dict = {}
    for m in items:
        if not isinstance(m, dict):
            continue
        if m.get("type") in ("function_call", "custom_tool_call"):  # Responses
            names[m.get("call_id")] = m.get("name")
        for c in m.get("tool_calls") or []:  # OpenAI chat
            if isinstance(c, dict):
                names[c.get("id")] = (c.get("function") or {}).get("name") if isinstance(c.get("function"), dict) else None
        content = m.get("content")
        if m.get("role") == "assistant" and isinstance(content, list):  # Anthropic
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    names[b.get("id")] = b.get("name")
    return names


def waited_on(provider: str, body: dict) -> str | None:
    """What came in since the conversation's previous response, from the end of the request: tool results
    ("tool:<name>", the name from the call the last result answers, "tool" when that call is not in the
    request or its name is not a plain identifier) or a user message ("message": a person, another agent
    or an automated notice; the request does not say which). Text sent with tool results (an agent's
    reminders) does not make it a message: the results are what the turn waited for. None when the request
    ends otherwise (an assistant prefill) or is empty."""
    if not isinstance(body, dict):
        return None
    if provider == "gemini":
        contents = gemini_field(body, "contents")
        last = contents[-1] if isinstance(contents, list) and contents and isinstance(contents[-1], dict) else None
        if last is None or gemini_field(last, "role", "user") not in ("user", "function"):
            return None
        parts = [p for p in gemini_field(last, "parts") or [] if isinstance(p, dict)]
        answers = [gemini_field(p, "functionResponse") for p in parts if gemini_field(p, "functionResponse")]
        if answers:
            return tool_label(answers[-1].get("name") if isinstance(answers[-1], dict) else None)
        return "message" if parts else None
    items = body.get("messages")
    if items is None:  # OpenAI Responses
        items = body.get("input")
        if isinstance(items, str):
            return "message" if items else None
    if not isinstance(items, list) or not items or not isinstance(items[-1], dict):
        return None
    names = tool_call_names(items)
    last = items[-1]
    kind, role = last.get("type"), last.get("role")
    if kind in ("function_call_output", "custom_tool_call_output"):
        return tool_label(names.get(last.get("call_id")))
    if kind and kind.endswith("_call_output"):  # a built-in tool's (computer use, local shell)
        return "tool"
    if role == "tool":
        return tool_label(names.get(last.get("tool_call_id")))
    if role == "function":  # OpenAI chat's older function messages carry the name
        return tool_label(last.get("name"))
    if role != "user":
        return None
    content = last.get("content")
    return answered_tool(content, names) or ("message" if content else None)


def _answers_wait(messages) -> bool:
    """The last message is a user message with a tool_result for a call named `wait` (Anthropic Messages)."""
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict) \
            or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), list):
        return False
    names = tool_call_names(messages)
    return any(isinstance(b, dict) and b.get("type") == "tool_result" and names.get(b.get("tool_use_id")) == "wait"
               for b in messages[-1]["content"])


def _digest(data: bytes, key: bytes | None, length: int) -> str:
    """A digest for comparing only: keyed with the per-install key when there is one, so that what
    it was made from (a short message, a cache key, a salt) cannot be guessed from it."""
    if key:
        return hmac.new(key, data, hashlib.sha256).hexdigest()[:length]
    return hashlib.sha256(data).hexdigest()[:length]


def cache_key_digest(cache_key, key: bytes | None = None) -> str | None:
    """A request's `prompt_cache_key` as a record carries it: only ever compared for equality."""
    return _digest(str(cache_key).encode("utf-8", "surrogatepass"), key, 32) if cache_key else None


def _h(obj, key: bytes | None = None) -> str:
    return _digest(json.dumps(obj, sort_keys=False, default=str).encode("utf-8", "surrogatepass"), key, 16)


def _strip_markers(value):
    """Without its cache markers; a `cache_control` inside a tool's schema or a tool call's input is
    content and stays (fingerprint.without_cache_markers)."""
    return without_cache_markers(value)


def _cache_controls(value, out: list) -> None:
    """The cache markers of a request, where the APIs define one (fingerprint.cache_markers)."""
    cache_markers(value, out)


_PREFIX_KEYS: OrderedDict = OrderedDict()  # prefix_key -> the four comparison keys; an agent resends its prefix
_PREFIX_KEYS_LOCK = threading.Lock()
PREFIX_KEYS_CACHE = 4096
_TIME_KINDS, _ID_KINDS = frozenset({"date", "time"}), frozenset({"id"})


def _prefix_keys(prefix_key: str, provider: str, model: str, credential: str, tools, system,
                 key: bytes | None = None) -> tuple:
    """(canonical, masked, masked dates/times only, masked ids only) for tools+system, memoised by the
    raw prefix key: masking a large system prompt costs milliseconds and the same prefix comes back
    every turn. Tools are canonical in every key; only the system prompt is masked."""
    with _PREFIX_KEYS_LOCK:
        hit = _PREFIX_KEYS.get(prefix_key)
        if hit is not None:
            _PREFIX_KEYS.move_to_end(prefix_key)
            return hit
    tools_c = json.dumps(schema_sets(_strip_markers(tools)), sort_keys=True, default=str)
    system_c = json.dumps(_strip_markers(system), sort_keys=True, default=str)
    head = [provider, model, credential, tools_c]
    keys = (_h(head + [system_c], key), _h(head + [mask_volatiles(system_c, json_text=True)], key),
            _h(head + [mask_only(system_c, _TIME_KINDS, json_text=True)], key),
            _h(head + [mask_only(system_c, _ID_KINDS, json_text=True)], key))
    with _PREFIX_KEYS_LOCK:
        _PREFIX_KEYS[prefix_key] = keys
        if len(_PREFIX_KEYS) > PREFIX_KEYS_CACHE:
            _PREFIX_KEYS.popitem(last=False)
    return keys


def body_facts(provider: str, body: dict, model: str = "", credential: str = "",
               hmac_key: bytes | None = None, rendered: bool = False) -> Facts:
    """The request-side facts (the response fills in the rest). hmac_key: the per-install key; with
    it every digest made here (of a message, the tools and system prompt, a cache key, a salt) is
    keyed, like the block hashes. rendered: the request is of a conversation that uses message
    threads, whose assistant messages are digested as rendered."""
    f = Facts(provider=provider, model=model or str(body.get("model") or ""))
    f.waited_on = waited_on(provider, body)
    if provider == "gemini":
        # Gemini's request (prefixwise.gemini): each tool definition, the system instruction's parts and
        # `contents`. It has no cache markers and no cache key; an explicit cache is part of what a
        # prefix is shared with, like a salt: a request on another cache could never share it.
        tools, system, items = gemini_facts_view(body)
        cache = gemini_field(body, "cachedContent")
        f.continuation = bool(gemini_field(body, "continuationToken"))
        if cache:
            credential = f"{credential}:{_digest(str(cache).encode('utf-8', 'surrogatepass'), hmac_key, 12)}"
        if tools or system:
            f.prefix_key = _h([provider, f.model, credential, tools, system], hmac_key)
            (f.prefix_key_canonical, f.prefix_key_masked, f.prefix_key_masked_time,
             f.prefix_key_masked_id) = _prefix_keys(f.prefix_key, provider, f.model, credential, tools, system,
                                                    hmac_key)
        for m in items:
            f.msgs.append(_h(m, hmac_key))
            f.nothink.append(_h(m, hmac_key))
        return f
    tools = body.get("tools") or []
    if any(isinstance(t, dict) and t.get("type") == WAIT_TOOL_TYPE for t in tools):
        f.wait_tool = WAIT_ANSWERED if _answers_wait(body.get("messages")) else WAIT_DECLARED
    f.server_tools = any(isinstance(t, dict) and t.get("type") and t.get("type") != "custom"
                         and "input_schema" not in t for t in tools)
    items = body.get("messages")
    if items is None:
        items = body.get("input") if isinstance(body.get("input"), list) else []
    system = body.get("system", body.get("instructions"))
    if system is None:  # OpenAI chat: the system prompt is the first system/developer message
        system = next((m.get("content") for m in items or []
                       if isinstance(m, dict) and m.get("role") in ("system", "developer")), None)
    f.instructions = "messages" not in body and body.get("instructions") is not None  # (the Responses API's own)
    salt = body.get("cache_salt")
    if salt:  # vLLM and SGLang isolate caches by it: another salt could never have shared the prefix
        salted = _digest(str(salt).encode("utf-8", "surrogatepass"), hmac_key, 12)
        credential = f"{credential}:{salted}"
    if tools or system:
        f.prefix_key = _h([provider, f.model, credential, _strip_markers(tools), _strip_markers(system)], hmac_key)
        (f.prefix_key_canonical, f.prefix_key_masked, f.prefix_key_masked_time,
         f.prefix_key_masked_id) = _prefix_keys(f.prefix_key, provider, f.model, credential, tools, system, hmac_key)
    key = body.get("prompt_cache_key")  # only ever compared for equality: carried as a digest
    f.cache_key = cache_key_digest(key, hmac_key)
    controls: list = []
    _cache_controls(body, controls)
    f.all_1h = bool(controls) and all(c.get("ttl") == "1h" for c in controls)

    pos = 0
    for t in tools:
        if isinstance(t, dict) and "cache_control" in t:
            f.breakpoints.append(pos)
        pos += 1
    if provider == "anthropic":
        for b in system if isinstance(system, list) else ([system] if system else []):
            if isinstance(b, dict) and "cache_control" in b:
                f.breakpoints.append(pos)
            pos += 1
    f.sys_end = pos
    last_type = None
    for m in items or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        blocks = content if isinstance(content, list) else ([content] if content not in (None, "") else [])
        kept = []
        for b in blocks:
            btype = b.get("type") if isinstance(b, dict) else "text"
            if btype in _THINKING:
                f.had_thinking = True
            else:
                kept.append(_strip_markers(b))
            if not (btype in _COLLAPSE and btype == last_type):
                pos += 1
            last_type = btype
            if isinstance(b, dict) and "cache_control" in b:
                f.breakpoints.append(pos - 1)
        if rendered and m.get("role") == "assistant":
            # In a conversation that uses a message thread: as rendered (rendered_bytes), since the
            # edge rebuilds replies in the API's key order and a client sends its copy in its own.
            f.msgs.append(_digest(rendered_bytes(_strip_markers(m)), hmac_key, 16))
            f.nothink.append(_digest(rendered_bytes([m.get("role"), m.get("type"), kept]), hmac_key, 16))
        else:
            f.msgs.append(_h(_strip_markers(m), hmac_key))
            f.nothink.append(_h([m.get("role"), m.get("type"), kept], hmac_key))
    f.n_pos = pos
    if body.get("cache_control") and pos:  # automatic caching: the breakpoint is the last block
        f.breakpoints.append(pos - 1)
    return f


def last_block_marked(f: Facts) -> bool:
    """cache_control on the request's last block: the marked prefix is the whole prompt."""
    return bool(f.breakpoints and f.n_pos and max(f.breakpoints) == f.n_pos - 1)


TEXT_BYTES_PER_TOKEN = 16  # text and JSON run at 2 to 8 bytes a token; an image or a PDF at hundreds


def marked_tokens(f: Facts, blocks, prompt_tokens: int) -> tuple[int, int] | None:
    """(at least, at most): how many tokens this request's cache_control covered, that is everything
    up to and including the block that carries its LAST marker, in Anthropic's order (tools, system,
    conversation). Estimated as that part's share of the request's bytes (the fingerprints'
    sizes) times its prompt tokens. The two numbers are equal where the bytes are known: a marker
    on a tool, or on the last block of the system prompt. Elsewhere only bounds are: the system
    prompt is one fingerprint and a message's content blocks are not sized one by one, so a marker
    on an earlier system block covers between the tools alone and the tools with the whole system
    prompt, and one inside the conversation between the tools and system prompt and the whole
    request.

    None, no estimate, with no marker, no usage, or a request whose bytes are not text's: over
    TEXT_BYTES_PER_TOKEN bytes a token means images or documents (base64), whose size in bytes says
    nothing about their tokens."""
    if not f.breakpoints or not f.n_pos:
        return None
    last = max(f.breakpoints)
    tools = [b.byte_length for b in blocks if b.role == "tools"]
    system = sum(b.byte_length for b in blocks if b.role in ("system", "system_dynamic"))
    conversation = sum(b.byte_length for b in blocks if b.role not in ("tools", "system", "system_dynamic"))
    total = sum(tools) + system + conversation
    if not _bytes_are_text(total, prompt_tokens):
        return None
    if last < len(tools):
        low = high = sum(tools[:last + 1])
    elif last == f.sys_end - 1:
        low = high = sum(tools) + system
    elif last < f.sys_end:
        low, high = sum(tools), sum(tools) + system
    else:
        low, high = sum(tools) + system, total
    return int(prompt_tokens * low / total), int(prompt_tokens * high / total)


def _bytes_are_text(total: int, prompt_tokens: int) -> bool:
    """A request's bytes can estimate a part's tokens by its share of them: there are bytes and usage, and
    no more than TEXT_BYTES_PER_TOKEN bytes a token (more means images or documents, whose size in bytes
    says nothing about their tokens). No usage, 0 tokens, is no estimate either."""
    return 0 < total <= TEXT_BYTES_PER_TOKEN * prompt_tokens


def instructions_tokens(blocks, at: int | None, prompt_tokens: int) -> int | None:
    """An estimate of the tokens of a Responses request's top-level instructions, the block at `at`: its
    share of the request's bytes (the fingerprints' sizes, over the whole conversation: a turn continuing a
    stored response is taken with the blocks it was stitched to) times its prompt tokens, as
    `marked_tokens` estimates. None with no instructions, or bytes that are not text's."""
    total = sum(b.byte_length for b in blocks)
    if at is None or not _bytes_are_text(total, prompt_tokens):
        return None
    return int(prompt_tokens * blocks[at].byte_length / total)


def shared_breakpoint(prev: Facts | None, curr: Facts) -> bool:
    """The compared turn marked a block inside (or at the end of) tools+system, and this request
    marks the same block: what that turn cached up to its last such marker, this one could read."""
    if prev is None or not prev.sys_end or prev.sys_end != curr.sys_end:
        return False
    inside = [b for b in prev.breakpoints if b < prev.sys_end]
    return bool(inside) and max(inside) in curr.breakpoints


def last_marker_shared(prev: Facts | None, curr: Facts) -> bool:
    """This request's last cache_control is at a position the compared turn had marked too: what
    that turn cached up to there is what a live cache would have served this request. (Positions
    compare only where the prompt up to there is the same in both, which the caller has judged.)"""
    return bool(prev is not None and curr.breakpoints and max(curr.breakpoints) in prev.breakpoints)


def usage_facts(f: Facts, usage: dict, cache_write: int) -> Facts:
    created = (usage or {}).get("cache_creation") or {}
    f.write_5m = int(created.get("ephemeral_5m_input_tokens") or 0)
    f.write_1h = int(created.get("ephemeral_1h_input_tokens") or 0)
    f.cache_write = int(cache_write or 0)
    from .pricing import completion_tokens_of, normalize_usage
    f.prompt_tokens = normalize_usage(f.provider, usage or {})[0]
    f.completion_tokens = completion_tokens_of(f.provider, usage or {})
    if f.provider == "anthropic" and not created and f.cache_write:
        f.write_5m = f.cache_write  # no split reported: a 5-minute write (as pricing.breakdown reads it)
    return f


MIN_RERENDERED_OUTPUT = 160  # above one 128-token read block plus a 16-token engine block: a reused output shows


VOLATILE_START_WORDING = {
    "date": ("a date or time", "set the timestamp once per day, or move it to the end of the prompt"),
    "id": ("an id", "move the id out of the system prompt, to the end of the prompt or the first user message"),
    "mixed": ("volatile values (dates, ids or numbers)", "move them out of the system prompt, to the end of the prompt"),
}


def detail_for(cause: str, prev: Facts | None, curr: Facts, *, prompt_tokens: int, cached_tokens: int,
               evicted_blocks: int | None = None, engine: bool = False,
               prompt_served: bool = False) -> tuple[tuple[str, bool | None] | None, str | None, str]:
    """((new cause, its legitimacy) or None to keep the cause, detail or None, evidence to append).
    `evicted_blocks`: from the engine's KV events (one cache only): on a hit, blocks of the previous
    request this read covered that had been removed from the GPU. `engine`: a self-hosted engine
    (vLLM, SGLang) served this request. `prompt_served`: the read covered the previous prompt to
    within the engine's block (the classifier's hit check), so what it did not read is the output."""
    if prompt_tokens <= 0:
        return None, None, ""
    cold = cached_tokens < 0.1 * prompt_tokens
    read = f"read {cached_tokens:,} of {prompt_tokens:,} prompt tokens from the cache"

    if cause == "evicted" and curr.session_unprotected:
        return None, "session_header_dropped", (
            "the worker runs --enable-session-radix-cache, which evicts KV no session holds first, but this "
            "conversation named its session only in an x-session-id header, which SGLang does not read "
            "(sglang#47763): its KV was never held by a session")

    if cause == "none" and evicted_blocks and cached_tokens > 0:
        return None, "host_restored", (
            f"restored from the host or offload tier: {evicted_blocks} of the previous request's KV blocks had "
            f"been removed from GPU memory (KV events; the tier's own stores were seen), yet this request {read} "
            "without recomputing them")
    # The age of what the previous request left in the cache: since it was sent (a provider counts
    # an entry's lifetime from the request that wrote or read it, so its generation time is part of
    # the age), or since it ended when its send time is not known. Never before it ended.
    age = None
    if prev is not None and curr.sent_at and (prev.sent_at or prev.done_at):
        age = max(0.0, curr.sent_at - min(prev.sent_at or prev.done_at, prev.done_at or prev.sent_at))
    anthropic = curr.provider == "anthropic"

    if cause == "none" and engine and prompt_served and prev is not None \
            and prev.completion_tokens >= MIN_RERENDERED_OUTPUT \
            and 0 < prev.prompt_tokens and cached_tokens <= prev.prompt_tokens < prompt_tokens \
            and prev.msgs and curr.msgs[:len(prev.msgs)] == prev.msgs:
        return None, "output_rerendered", (
            f"the previous turn's {prev.completion_tokens:,}-token output was not reused: the read stopped at the "
            f"previous prompt ({cached_tokens:,} of {prompt_tokens:,} read; it was {prev.prompt_tokens:,}), so the "
            "history renders that output differently from how it was generated (a reasoning model's thinking is "
            "dropped) or the client did not resend it, and the turn after it is prefilled again each time")

    if anthropic and prev is not None and cold and age is not None and age > 300 \
            and cause in ("ttl_expired", "routing_miss", "unknown") \
            and prev.all_1h and not prev.server_tools and prev.write_5m > 0 and prev.write_1h == 0:
        why = (f"the previous request asked for a 1-hour cache on every breakpoint, but its write "
               f"({prev.write_5m:,} tokens) was kept for 5 minutes, and this request was sent {age:.0f} s after "
               f"it was; this request {read}")
        return (None if cause == "ttl_expired" else ("ttl_expired", True)), "ttl_shortened", why

    if anthropic and prev is not None and cold and cause in ("routing_miss", "unknown") \
            and age is not None and age <= 300 and prev.cache_write > 0 and prev.breakpoints and curr.breakpoints \
            and prev.prefix_key == curr.prefix_key and prev.model == curr.model \
            and curr.msgs[:len(prev.msgs)] == prev.msgs:
        written = max(prev.breakpoints)
        ahead = [b - written for b in curr.breakpoints if b >= written]
        if ahead and min(ahead) >= LOOKBACK_CLAIM:
            return ("breakpoint_misplaced", False), "lookback_exceeded", (
                f"prompt unchanged but out of reach: the previous write ends at position {written} and the "
                f"nearest breakpoint now is {min(ahead)} positions later; Anthropic looks back at most "
                f"{LOOKBACK_POSITIONS}. Add a breakpoint at the start of each turn")

    if anthropic and prev is not None and cold and cause == "history_edit" and keeps_thinking(curr.model) \
            and prev.had_thinking and prev.nothink and curr.nothink[:len(prev.nothink)] == prev.nothink:
        return None, "thinking_stripped", (
            "the only change to earlier messages is removed thinking blocks; this model keeps them in context, "
            "so removing them changes the prompt")

    # (The classifier checks the same conditions on its snapshot, `_markers_ignored`, so that a
    # turn whose markers were ignored is never said to have had a marked prefix below the minimum.)
    if anthropic and last_block_marked(curr) and cached_tokens == 0 \
            and curr.cache_write == 0 and prompt_tokens >= MARKERS_MIN_PROMPT \
            and cause not in ("none", "below_min_prefix"):
        return None, "markers_ignored", (
            "cache_control was on the last block and the prompt far above any minimum, yet nothing was written "
            "or read: the markers did not reach a caching endpoint (a gateway stripping them?)")

    if cause == "tool_catalog_change" and prev is not None and curr.wait_tool and not prev.wait_tool:
        return None, "wait_tool_added", (
            f"the async tools wait tool ({WAIT_TOOL_TYPE}) was added to tools partway through the conversation: "
            "adding it changes tools, which invalidates the cache")

    if cause == "ttl_expired" and curr.wait_tool == WAIT_ANSWERED:
        return None, "wait_outlasted_cache", (
            "this request answers Claude's call to the async tools wait tool, and the cache expired before it was "
            f"sent; this request {read}")

    if cold and cause in ("first_write", "fork_boundary") and curr.fanout_age is not None \
            and curr.fanout_age <= FANOUT_SECONDS:
        return None, "sent_before_cache_written", (
            f"sent {curr.fanout_age:.2f} s after another request with the same model, tools and system prompt "
            f"that was still waiting for its response, so its cache entry did not exist yet; this request {read}. "
            "Stagger parallel requests, or warm the prefix first")

    if anthropic and cold and cause == "first_write" and curr.shared_age is not None \
            and curr.shared_age <= SHARED_WINDOW and curr.shared_write_pos is not None \
            and any(0 <= b - curr.shared_write_pos < LOOKBACK_POSITIONS for b in curr.breakpoints):
        return None, "shared_prefix_not_reused", (
            f"another session's request, sent {curr.shared_age:.0f} s earlier, wrote a cache entry for the same "
            f"model, tools and system prompt, within reach of a breakpoint here, yet this request {read}")

    if cold and cause == "first_write" and curr.volatile_shared_age is not None \
            and curr.volatile_shared_age <= SHARED_WINDOW and (curr.volatile_shared_wrote or not anthropic):
        what, fix = VOLATILE_START_WORDING.get(curr.volatile_shared_kind or "mixed", VOLATILE_START_WORDING["mixed"])
        return None, "volatile_prefix_at_start", (
            f"the first request of this session: {curr.volatile_shared_age:.0f} s earlier another session (a restart "
            f"of this agent, or another user of the same prompt) sent a request, since answered, with the same model, "
            f"tools and system prompt except for {what} in the system prompt, so a value that changes per session kept this "
            f"one from sharing that prefix; this request {read}. The prefix's size is not measured, so nothing is "
            f"counted as avoidable. Fix: {fix}")

    if cause in ("routing_miss", "unknown", "ttl_expired") and prev is not None \
            and prev.cache_key != curr.cache_key and (prev.cache_key or curr.cache_key):
        return None, "cache_key_changed", "prompt_cache_key differs from the previous turn's"

    return None, None, ""
