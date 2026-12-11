"""Prefixwise as a LiteLLM callback: every call through LiteLLM (SDK or proxy server), recorded.

    import litellm
    from prefixwise.litellm_callback import PrefixwiseCallback
    litellm.callbacks = [PrefixwiseCallback()]          # ledger: ./prefixwise.db

LiteLLM proxy server (config.yaml):

    litellm_settings:
      callbacks: prefixwise.litellm_callback.prefixwise_callback

Sessions: LiteLLM's own `litellm_session_id`, else `metadata={"session_id": ..., "task_id": ...,
"agent_id": ...}`, else the run of a LiteLLM agent_eval (one attempt at one task by one target: the
run is the session, the task the task, the target the agent; the eval's judge is recorded apart, as
agent `agent_eval_judge` in session `<run>:judge`; read from the call's metadata, or through the
LiteLLM proxy server from `spend_logs_metadata`: agent_eval's own tool loop labels its calls only
through the gateway, its judge both ways), else the `user` field, else, on a Messages API call,
Anthropic's `metadata.user_id` (Claude Code's names its session). Completed chat completions and Anthropic
Messages API calls (`litellm.anthropic.messages`, the proxy server's /v1/messages, Claude Code's
route; the proxy server turns its `x-claude-code-session-id` header into `litellm_session_id`) are
recorded, streamed or not; other call types pass through unrecorded. Through the Messages API,
each call is classified from the body LiteLLM sent: Claude by Anthropic's rules, in Anthropic's
format, on Bedrock Converse (its cachePoints as breakpoints) or as a chat completion with its
cache_control markers (OpenRouter); OpenAI's models as the Responses API calls LiteLLM makes of them;
another model when LiteLLM sent it a chat completion (vLLM); DeepSeek's own Anthropic-compatible API by
the rules of an automatic prefix cache, as DeepSeek caches there (markers are ignored, no writes are
reported). Not another provider's own Anthropic-compatible API (MiniMax's): its cache rules are not
known to be Anthropic's or automatic. Nothing is sent anywhere
and LiteLLM's behaviour is unchanged. Answers from LiteLLM's own response cache reached no provider
and are not recorded.

A stream is recorded once, when LiteLLM has assembled it, with the usage the provider reported.
Claude streams always carry usage. An OpenAI-format stream carries it only when it was asked for: the
LiteLLM proxy server asks by default (`always_include_stream_usage`), and an SDK caller sets
`stream_options={"include_usage": True}`. Where no usage came back, LiteLLM fills in its own estimate
(its tokenizer's count of the messages, with no prompt-token details): such a stream is not
recorded, with one warning saying so, since an estimate with nothing cached would read as a miss
that never happened. Usage counts as the provider's when it carries prompt-token details (OpenAI
reports them even with nothing cached) or Claude's cache fields, or failing those, a prompt count
other than LiteLLM's estimate. Two cases cannot be counted locally: a prompt with a high-detail image
by URL (LiteLLM would fetch it to size it) is not recorded, and a model whose tokenizer LiteLLM
would download (Llama, Cohere) is believed only when usage was asked for; a server that ignores the
request would then have LiteLLM's estimate recorded, and one that sends usage unasked (vLLM with
`--enable-force-include-usage`) has it dropped unless the caller asks.

What is classified is the request body LiteLLM actually sent the provider (its
`complete_input_dict`): after its translation to the provider's format, the breakpoints it
injected (`cache_control_injection_points`) and every parameter. Claude, through Anthropic,
Vertex AI or Bedrock's Anthropic format, is classified by Anthropic's rules and prices, with
the 5-minute / 1-hour split of cache writes LiteLLM reports; everything else as
OpenAI-compatible, except Gemini, and Bedrock's other models (Nova, Llama, Mistral, or an inference
profile's ARN that names no model), whose cache rules are Bedrock's own and which are not recorded.
Claude is known by its name, Anthropic's body, on Bedrock LiteLLM's base_model, and elsewhere a cache-write
count with a value (Claude behind another gateway under an alias); never by the key alone (Bedrock always
reports one). Like the proxy, only hashes of the prompt are stored, never its text.

Gemini (`gemini/` and `vertex_ai/` Gemini models, by chat completions or the Messages API, streamed or
not): whenever the body LiteLLM sent is Gemini's own generateContent request (`gemini.is_gemini_body`), the
call is recorded as the proxy records Gemini, as provider "gemini": that body with the model of the URL
LiteLLM called, priced on Vertex AI in that URL's location (where LiteLLM's default location shows, and
nowhere else; an api_base whose path names none is priced at the global rate), with Google's usageMetadata.
A call that was not streamed has Google's own response in LiteLLM's log (`original_response`); a stream's
usageMetadata is rebuilt from LiteLLM's usage (`_gemini_usage`). A stream without Google's usage is not
recorded (LiteLLM 1.108 leaves its counts at 0, 1.111 puts its own estimate there), nor is an answer
LiteLLM continued over several requests (long decode), whose usage it sums, nor a stream that reports a tools'
prompt and may have been grounded with Search or Maps, or used an explicit cache that may hold such a tool
(`_may_be_grounded`: LiteLLM adds that prompt to its count
chunk by chunk, and the assembled stream does not say whether it did), nor a Gemini call whose body LiteLLM
passed on to no callback. With cache_control, LiteLLM
first creates an explicit cache (cachedContents, logged before the call but never as a success, so never a
row) and sends cachedContent: that request is recorded, and the cache's tokens LiteLLM adds to its
prompt_tokens are not. Claude on Vertex AI, Vertex AI's partner models and Gemini through an
OpenAI-compatible endpoint send other bodies, and are recorded by them as before.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict

from .converse import _anthropic_from_converse, _converse_blocks, _is_anthropic_body, _marked  # noqa: F401
from .fingerprint import cache_markers
from .gemini import base_model as gemini_base_model, field as gemini_field, is_gemini_body
from .otel import provider_name
from .records import owner_label, valid_edge
from .sdk import Recorder

try:  # subclass LiteLLM's base when it is installed; plain object otherwise (tests, import checks)
    from litellm.integrations.custom_logger import CustomLogger as _Base
except Exception:  # noqa: BLE001 - litellm absent or broken: the callback is still importable
    _Base = object

# LiteLLM runs sync success callbacks on a pool of threads, so a conversation's turns can reach
# the callback out of order, and a turn compared with the turn after it reads as rewritten history.
# Turns of one conversation are sequential (the next is sent after the previous answer), so the
# previous turn's callback is due when the next one's arrives: each turn waits at most this long
# for earlier turns of its own conversation (streams included), never for other conversations.
ORDER_WAIT_SECONDS = 2.0
# A call whose callback never comes (an abandoned call, a task LiteLLM dropped) is forgotten
# 2 x ORDER_WAIT_SECONDS after the next turn of its conversation was sent (its answer had come
# by then), or ORDER_FORGET_SECONDS after it was sent (longer than any generation), whichever
# comes first; at most ORDER_MAX_CALLS are tracked (past that, as on a LiteLLM proxy with more
# calls in flight, the oldest stop being ordered: recorded as they come, as before).
ORDER_FORGET_SECONDS = 900.0
ORDER_MAX_CALLS = 10_000
_REDACTED = "redacted-by-litellm"  # what LiteLLM logs in place of messages with logging turned off
# A sync stream's success callback carries no sent body; the one LiteLLM logged before the call is
# kept until the stream ends, for every stream, and let go when it is recorded or fails, or
# ORDER_FORGET_SECONDS after it was sent (a stream abandoned unread sends no callback; checked whenever
# a call is sent). At most this many are kept, and at most this many bytes of them counted as compact
# JSON (the parsed bodies can take more memory than that); past either the oldest is let go, and a body
# larger than the byte cap by itself is not kept. A stream whose body is not kept is classified from
# LiteLLM's messages; a Messages API call's goes unrecorded unless its success callback still carries the
# body. These caps apply to each callback.
STREAM_BODIES_MAX = 256
STREAM_BODIES_BYTES = max(0, int(os.environ.get("PREFIXWISE_LITELLM_BODY_BYTES", str(256 * 1024 * 1024))))
# LiteLLM's Anthropic Messages API (`litellm.anthropic.messages`, the proxy server's /v1/messages, the
# route Claude Code uses): its sent body is logged before the call and cleared by the success callback,
# streamed or not, so it is kept like a stream's.
_MESSAGES_CALLS = ("anthropic_messages", "aanthropic_messages")
_RECORDED_CALLS = (None, "completion", "acompletion") + _MESSAGES_CALLS
# The URL LiteLLM sent a Gemini call to (litellm_params["api_base"], set when the call is sent): the model it
# names, and on Vertex AI the location, which LiteLLM resolves from vertex_location, VERTEXAI_LOCATION or its
# own default (us-central1, or the first region its model list gives the model) and writes only there.
_GEMINI_URL = re.compile(r"/models/(?P<model>[^/:]+):(?:generateContent|streamGenerateContent)$")
_VERTEX_URL = re.compile(r"/projects/[^/]+/locations/(?P<location>[^/]+)/publishers/google/models/[^/:]+:"
                         r"(?:generateContent|streamGenerateContent)$")
# The LiteLLM providers that send Google's models in Gemini's own format.
_GEMINI_PROVIDERS = ("gemini", "vertex_ai", "vertex_ai_beta")
# Gemini's tools that cannot ground an answer with Google Search or Maps, the grounding LiteLLM leaves the tools'
# prompt out of prompt_tokens for (webSearchQueries or a maps groundingChunk: grounding_requests.py, both
# versions). LiteLLM's own comment there says URL context's groundingMetadata carries no webSearchQueries. Any
# other tool (googleSearch, googleSearchRetrieval, googleMaps, enterpriseWebSearch, retrieval, fileSearch, one
# added later) is taken to be able to.
_UNGROUNDED_TOOLS = frozenset(("functionDeclarations", "function_declarations", "codeExecution", "code_execution",
                               "urlContext", "url_context"))
# LiteLLM before 1.114 sent Claude on Vertex AI, through its Messages API, a body with `messages` ahead of
# `system` and `tools`, and every follow-up turn wrote the cache again (why the key order matters to Vertex AI is
# not verified here). The fix, BerriAI/litellm#56544, reorders the body. It was first released in 1.114.0rc1, a
# release candidate of 2026-12-10, whose notes say "Fixed Vertex Claude `/v1/messages` follow-up turns re-billing
# prompt cache writes". Prefixwise sees an unchanged prompt written again and names a cause from the timing
# (routing_miss, ttl_expired or unknown: the classifier's cold_unchanged verdicts); that cause stands, and the
# collector adds this note to its evidence (TurnRecord.gateway_note).
_VERTEX_MESSAGES_NOTE = ("LiteLLM before 1.114 wrote the cache again on every turn for Claude on Vertex AI through "
                         "/v1/messages (BerriAI/litellm#56544), so a prompt written again on the next turn may be "
                         "LiteLLM's doing rather than the cause named; upgrade LiteLLM (1.114.0rc1 or later)")


def _litellm_before_vertex_messages_fix() -> bool:
    """The installed LiteLLM is older than 1.114.0rc1 (1.114.0's dev, alpha and beta releases included: they come
    before rc1). False when its version cannot be read."""
    try:
        from importlib import metadata
        found = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?(.*)$", metadata.version("litellm"))
    except Exception:  # noqa: BLE001 - not installed, or no metadata
        return False
    if found is None:
        return False
    release = (int(found.group(1)), int(found.group(2)), int(found.group(3) or 0))
    return release < (1, 114, 0) or (release == (1, 114, 0)
                                     and re.match(r"[.\-_]?(dev|a|b|alpha|beta)\d*", found.group(4)) is not None)


def _dump(obj) -> dict:
    if isinstance(obj, dict):
        return obj
    dump = getattr(obj, "model_dump", None)
    return dump() if callable(dump) else {}


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _openai_details(details: dict, usage: dict) -> dict:
    """An OpenAI-format call's prompt-token details, as the provider reported them through LiteLLM: the
    cached tokens, and the tokens written to the cache when it gives a count, with their 12-hour split
    when LiteLLM passes one on. LiteLLM (1.108 and 1.111) puts the write count in
    prompt_tokens_details.cache_write_tokens on Chat Completions and on the Responses API alike, mirrored
    as cache_creation_tokens; without it the writes were priced as uncached input. This holds for every
    provider on this route, not only OpenAI. The split comes in one of two shapes:
    - a chat completion's cache_write_tokens_details (ttl_30m_tokens, ttl_12h_tokens), kept as sent
      when a server sends one;
    - from LiteLLM 1.111, the Responses API's split, converted to cache_creation_token_details
      (ephemeral_30m_input_tokens, ephemeral_12h_input_tokens; responses/utils.py, _cache_write_lifetimes).
    LiteLLM 1.108 drops the Responses API's split, so there those writes are priced at the 30-minute
    rate (`pricing.breakdown`). Either shape is recorded as OpenAI's own cache_write_tokens_details."""
    out = {"cached_tokens": _int(details.get("cached_tokens") or usage.get("cached_tokens"))}
    write = details.get("cache_write_tokens")
    if write is None:
        write = details.get("cache_creation_tokens")
    if write is not None:
        out["cache_write_tokens"] = _int(write)
        split = _as_dict(details.get("cache_write_tokens_details"))
        kept = {k: _int(split[k]) for k in ("ttl_30m_tokens", "ttl_12h_tokens") if split.get(k) is not None}
        if not kept:  # LiteLLM 1.111's shape. Its 5m and 1h keys are Anthropic's lifetimes, not OpenAI's: left out.
            lifetimes = _as_dict(details.get("cache_creation_token_details"))
            kept = {ttl: _int(lifetimes[key]) for ttl, key in (("ttl_30m_tokens", "ephemeral_30m_input_tokens"),
                                                               ("ttl_12h_tokens", "ephemeral_12h_input_tokens"))
                    if lifetimes.get(key) is not None}
        if kept:
            out["cache_write_tokens_details"] = kept
    return out


def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else _dump(value) if value is not None else {}


def _gemini_url(url) -> tuple[str | None, str | None]:
    """(model, Vertex AI location) as the URL LiteLLM sent a Gemini call to names them, each None when it
    names none (an api_base with a path of its own, a tuned model's endpoint). Only the path is read."""
    if not isinstance(url, str) or not url:
        return None, None
    path = urllib.parse.urlsplit(url).path
    found = _GEMINI_URL.search(path)
    if found is None:
        return None, None
    vertex = _VERTEX_URL.search(path)
    return (urllib.parse.unquote(found.group("model")),
            urllib.parse.unquote(vertex.group("location")) if vertex else None)


def _gemini_raw(kwargs, response: dict) -> dict | None:
    """Google's own response to a call that was not streamed, as LiteLLM logged it when it arrived
    (`original_response`, its JSON text: LiteLLM 1.108 and 1.111, VertexGeminiConfig.transform_response and
    _transform_long_decode_hops in llms/vertex_ai/gemini/vertex_and_google_ai_studio_gemini.py). None when there
    is no such thing: a stream (LiteLLM logs a placeholder string there), a body without usageMetadata, or
    another response's (its responseId is not the id LiteLLM returned)."""
    raw = kwargs.get("original_response")
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(raw, dict) or not isinstance(gemini_field(raw, "usageMetadata"), dict):
        return None
    rid = gemini_field(raw, "responseId")
    if rid and response.get("id") and str(rid) != str(response["id"]):
        return None
    return raw


def _gemini_usage(usage: dict) -> dict | None:
    """Google's usageMetadata, rebuilt from LiteLLM's usage, for a call whose own response is not in hand (a
    stream). LiteLLM 1.108 and 1.111 map it the same way (VertexGeminiConfig._calculate_usage):

    - prompt_tokens is promptTokenCount (the cached part included), plus toolUsePromptTokenCount unless the
      answer was grounded with Google Search or Maps (then prompt_tokens_details counts web_search_requests or
      google_maps_grounding_requests), plus the tokens of an explicit cache LiteLLM created for this call
      (cache_creation_input_tokens). Each is taken back out;
    - prompt_tokens_details: cached_tokens is cachedContentTokenCount, tool_use_tokens toolUsePromptTokenCount,
      and audio_tokens and image_tokens the promptTokensDetails counts as Google sent them (LiteLLM changes the
      text and video ones), which are kept;
    - completion_tokens is candidatesTokenCount plus thoughtsTokenCount (reasoning_tokens), so the candidates
      are what is left once the thoughts are taken out. One case reads differently: Google documents
      totalTokenCount as the sum of the prompt, the candidates, the tool-use prompt and the thoughts, and where
      a response's total leaves the thoughts out, LiteLLM takes the candidates to include them and does not add
      them (is_candidate_token_count_inclusive). The output rebuilt here is then Google's candidatesTokenCount
      alone, while the proxy and a call not streamed, which read Google's own fields, count candidates plus
      thoughts as documented. Which of the two Google bills in that case is not known.

    A tools' prompt reported with Search or Maps grounding cannot be undone from the stream: see
    `_may_be_grounded`, which the caller checks first.

    None when the usage is not Google's: with none in the stream, LiteLLM's usage has no prompt-token details
    (1.108 leaves the counts at 0, 1.111 puts its own tokenizer's estimate there)."""
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else _dump(details) if details is not None else None
    if not details:
        return None
    created = _int(usage.get("cache_creation_input_tokens") or details.get("cache_creation_tokens"))
    tool_use = _int(details.get("tool_use_tokens"))
    grounded = bool(details.get("web_search_requests") or details.get("google_maps_grounding_requests"))
    prompt = _int(usage.get("prompt_tokens")) - created - (0 if grounded else tool_use)
    if prompt <= 0:
        return None
    out = _as_dict(usage.get("completion_tokens_details"))
    thoughts = _int(out.get("reasoning_tokens") or usage.get("reasoning_tokens"))
    meta = {"promptTokenCount": prompt,
            "candidatesTokenCount": max(0, _int(usage.get("completion_tokens")) - thoughts)}
    if details.get("cached_tokens") is not None:
        meta["cachedContentTokenCount"] = _int(details["cached_tokens"])
    if thoughts:
        meta["thoughtsTokenCount"] = thoughts
    if tool_use:
        meta["toolUsePromptTokenCount"] = tool_use
    # Google's total is the sum of these (pricing._gemini_usage); LiteLLM's total_tokens on a stream is its own
    # sum of prompt_tokens and completion_tokens, so it is not used.
    meta["totalTokenCount"] = prompt + tool_use + meta["candidatesTokenCount"] + thoughts
    cached = _as_dict(details.get("cached_tokens_details"))
    for name, counts in (("promptTokensDetails", details), ("cacheTokensDetails", cached)):
        kept = [{"modality": modality, "tokenCount": _int(counts.get(key))}
                for modality, key in (("AUDIO", "audio_tokens"), ("IMAGE", "image_tokens")) if _int(counts.get(key))]
        if kept:
            meta[name] = kept
    return meta


def _may_be_grounded(sent: dict, details: dict) -> bool:
    """Could LiteLLM have taken some chunk of this answer as grounded with Google Search or Maps? Then whether
    its prompt_tokens includes toolUsePromptTokenCount is not known: LiteLLM decides it chunk by chunk, from
    each chunk's own candidates, while the stream it assembles takes prompt_tokens from the last chunk with
    usage and the grounding counts from any chunk (a candidate with neither content nor a finishReason sets
    none). Nothing else in the assembled stream says which, in 1.108 or 1.111. True when the counts say it was
    grounded, or when the request offered a tool that can ground (anything but `_UNGROUNDED_TOOLS`), or named an
    explicit cache (`cachedContent`), whose tools are not in the request: with cache_control LiteLLM moves the
    tools into the cache it creates, and a cache the caller names holds its own."""
    if details.get("web_search_requests") or details.get("google_maps_grounding_requests"):
        return True
    if gemini_field(sent, "cachedContent"):
        return True
    tools = gemini_field(sent, "tools")
    return any(not isinstance(tool, dict) or set(tool) - _UNGROUNDED_TOOLS
               for tool in (tools if isinstance(tools, list) else []))


def _eval_labels(kwargs) -> dict:
    """The labels LiteLLM's agent_eval puts on each model call of an evaluation run
    (agent_eval_run, agent_eval_task, agent_eval_target, agent_eval_trial): in the call's metadata,
    or, through the LiteLLM proxy server, under `spend_logs_metadata` (the x-litellm-spend-logs-metadata
    header). Empty when the call is not part of an evaluation."""
    params = kwargs.get("litellm_params") or {}
    for meta in (params.get("metadata"), params.get("litellm_metadata"), kwargs.get("metadata")):
        if not isinstance(meta, dict):
            continue
        for labels in (meta, meta.get("spend_logs_metadata")):
            if isinstance(labels, dict) and labels.get("agent_eval_run"):
                return labels
    return {}


# A LiteLLM proxy's virtual key names who the call belongs to (GLOSSARY.md: Owner) in the call's metadata (LiteLLM
# 1.113's proxy/litellm_pre_call_utils.py, get_sanitized_user_information_from_key; the proxy removes any such key a
# caller sent itself). Each label: its alias, else its id, when it is a plain label (records.owner_label). Never the
# key, its hash (user_api_key_hash) or the key's alias (user_api_key_alias, often a person's name).
_OWNER_KEYS = {"team": ("user_api_key_team_alias", "user_api_key_team_id"),
               "org": ("user_api_key_org_alias", "user_api_key_org_id"),
               "project": ("user_api_key_project_alias", "user_api_key_project_id")}


_EDGE: list = []  # litellm/<its installed version>, read once (_edge)


def _edge() -> str:
    """The edge LiteLLM's rows are recorded as: litellm/<version>, as importlib.metadata reads it (once per process);
    `litellm` alone when that cannot be read."""
    if not _EDGE:
        try:
            from importlib.metadata import version
            name = f"litellm/{version('litellm')}"
        except Exception:  # noqa: BLE001 - no distribution metadata (a vendored copy): the name alone
            name = "litellm"
        _EDGE.append(name if valid_edge(name) else "litellm")
    return _EDGE[0]


def _owner_of(kwargs) -> dict:
    """The call's team, org and project, from the first of LiteLLM's metadata dicts that names any of them (where
    _eval_labels looks): {name: label or None}."""
    params = kwargs.get("litellm_params") or {}
    for meta in (params.get("metadata"), params.get("litellm_metadata"), kwargs.get("metadata")):
        if not isinstance(meta, dict):
            continue
        owner = {name: next((owner_label(meta.get(k)) for k in keys if owner_label(meta.get(k))), None)
                 for name, keys in _OWNER_KEYS.items()}
        if any(owner.values()):
            return owner
    return dict.fromkeys(_OWNER_KEYS)


def _eval_session(labels: dict) -> str | None:
    """The run is the session; its judge's calls (agent_eval_stage "judge", grading the attempt) are a
    conversation of their own, never part of the agent's."""
    run = labels.get("agent_eval_run")
    if not run:
        return None
    return f"{run}:judge" if labels.get("agent_eval_stage") == "judge" else run


def _eval_agent(labels: dict) -> str | None:
    if labels.get("agent_eval_stage") == "judge":
        return "agent_eval_judge"  # the grader, not the target: its tokens are not the agent's
    return labels.get("agent_eval_target")


def _messages_user_id(kwargs) -> str | None:
    """Anthropic's `metadata.user_id` on a Messages API call, as the client sent it."""
    if kwargs.get("call_type") not in _MESSAGES_CALLS:
        return None
    meta = (kwargs.get("litellm_params") or {}).get("metadata") or {}
    user_id = meta.get("user_id") if isinstance(meta, dict) else None
    return user_id if isinstance(user_id, str) and user_id else None


def _claude_code_session_of(kwargs) -> str | None:
    """Claude Code's conversation id, from the JSON it sends as metadata.user_id (its device and
    account ids are never used: proxy._claude_code_session)."""
    from .proxy import _claude_code_session
    return _claude_code_session(_messages_user_id(kwargs))


def _user_of(kwargs) -> str | None:
    """The end user: OpenAI's `user`, else, on a Messages API call, Anthropic's `metadata.user_id`
    unless it is Claude Code's JSON (a conversation, read by _claude_code_session_of)."""
    if kwargs.get("user"):
        return str(kwargs["user"])
    user_id = _messages_user_id(kwargs)
    return None if user_id is None or _claude_code_session_of(kwargs) else user_id


def _session_of(kwargs) -> str | None:
    params = kwargs.get("litellm_params") or {}
    meta = params.get("metadata") or {}
    return (params.get("litellm_session_id") or meta.get("session_id")
            or _eval_session(_eval_labels(kwargs)) or _claude_code_session_of(kwargs) or _user_of(kwargs))


def _conversation(model, messages, kwargs) -> tuple | None:
    """(session, model, opening message): the turns that must be recorded in order. None when
    the call is not recorded (other call types) or has no session."""
    if kwargs.get("call_type") not in _RECORDED_CALLS:
        return None
    session = _session_of(kwargs)
    if not session:
        return None
    sent = _sent_body((kwargs.get("additional_args") or {}).get("complete_input_dict"))
    thread = sent.get("thread") if isinstance(sent, dict) else None
    if isinstance(thread, dict) and thread.get("type") == "continue":
        # An Anthropic message thread's continue request carries only its new messages: its opening is
        # not its thread's, and which call wrote the response it continues is not known until that
        # call is recorded. It waits for no other call. Recorded before the turn it continues, it is
        # unjudged, and its thread goes on from it once that turn is recorded (prefixwise.threads).
        return None
    opening = next((m.get("content") for m in messages or [] if isinstance(m, dict)
                    and m.get("role") not in ("system", "developer")), None)
    digest = hashlib.sha256(_text(opening).encode("utf-8", "surrogatepass")).hexdigest()
    return session, str(model), digest


def _sent_body(value) -> dict | None:
    """LiteLLM's `complete_input_dict`: a dict, or (Anthropic streams) the JSON it sent."""
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (str, bytes)):
        try:
            parsed = json.loads(value)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _fetches_image(messages) -> bool:
    """Would LiteLLM's token_counter fetch an image to size it? Only for a high-detail image given by
    an http(s) URL; base64 images and auto or low detail are counted locally. Blocks nest (a
    tool_result holds its own content list, which the counter walks too), so every level is looked at."""
    def walk(blocks, depth=0) -> bool:
        if depth > 16 or not isinstance(blocks, list):
            return False
        for b in blocks:
            if not isinstance(b, dict):
                continue
            image = b.get("image_url") if b.get("type") == "image_url" else None
            if isinstance(image, dict) and image.get("detail") == "high" \
                    and str(image.get("url") or "").lower().startswith(("http://", "https://")):
                return True
            if walk(b.get("content"), depth + 1):
                return True
        return False

    return any(isinstance(m, dict) and walk(m.get("content")) for m in messages or [])


def _markers_injected(kwargs, sent) -> bool:
    """LiteLLM placed the cache markers of the body it sent (its cache_control_injection_points): that body
    carries markers, and either LiteLLM names its cache-control hook as the call's prompt integration
    (`prompt_integration`, LiteLLM 1.112.2: the hook also replaces the `messages` callbacks get with the
    marked ones, so they cannot be compared), or the caller's messages, system prompt and tools carry
    none. Markers the caller placed, with no hook named, say nothing."""
    if not isinstance(sent, dict) or not cache_markers(sent):
        return False
    if kwargs.get("prompt_integration") == "AnthropicCacheControlHook":
        return True
    return not cache_markers([kwargs.get("messages"), kwargs.get("system"), kwargs.get("tools")])


def _text(content) -> str:
    """A message's content as the same string turn after turn: a string and text blocks with the
    same text agree, and markers (cache_control, which clients move to the last message) are
    ignored."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                parts.append(b["text"])
            elif isinstance(b, dict):
                parts.append(json.dumps({k: v for k, v in b.items() if k != "cache_control"},
                                        sort_keys=True, default=str))
            else:
                parts.append(str(b))
        return "".join(parts)
    return json.dumps(content, sort_keys=True, default=str)


def _chat_shaped(body: dict) -> bool:
    """A chat completion body: system, developer or tool messages, tool calls, or function tools.
    Anthropic's format has none of them (its system prompt is a top-level field)."""
    if "system" in body or "anthropic_version" in body:
        return False
    for m in body.get("messages") or []:
        if isinstance(m, dict) and (m.get("role") in ("system", "developer", "tool") or "tool_calls" in m):
            return True
    return any(isinstance(t, dict) and (t.get("type") == "function" or "function" in t)
               for t in body.get("tools") or [])


def _converse_shaped(body: dict) -> bool:
    return not _is_anthropic_body(body) or "toolConfig" in body or "inferenceConfig" in body


def _claude_name(model: str) -> str:
    """OpenRouter's model ids (anthropic/claude-sonnet-4.5) as Anthropic names them, so prices,
    minimums and per-model rules apply."""
    name = model.rsplit("/", 1)[-1]
    return re.sub(r"(?<=\d)\.(?=\d)", "-", name) if "claude" in name.lower() else model


def _marker_ttls(body) -> set:
    """The lifetimes the body's cache_control markers ask for (5m when none is given)."""
    found: set = set()
    def walk(x, depth=0):
        if depth > 32:
            return
        if isinstance(x, dict):
            marker = x.get("cache_control")
            if isinstance(marker, dict):
                found.add(marker.get("ttl") or "5m")
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, list):
            for v in x:
                walk(v, depth + 1)
    walk(body)
    return found


def _sent_natively(model: str, provider: str, sent) -> bool:
    """Did LiteLLM send a Messages API call on in Anthropic's format (the provider's own Messages
    API), rather than translate it to a chat completion? LiteLLM's own answer; failing that, the body."""
    try:
        from litellm import LlmProviders
        from litellm.utils import ProviderConfigManager
        return ProviderConfigManager.get_provider_anthropic_messages_config(
            model=model, provider=LlmProviders(provider)) is not None
    except Exception:  # noqa: BLE001 - another LiteLLM version, or an unknown provider
        return _anthropic_shaped(sent)


def _anthropic_shaped(body) -> bool:
    """Only Anthropic's format would have this: a top-level system prompt or anthropic_version, or
    tool_use / tool_result / thinking blocks. A chat completion body has none of them."""
    if not isinstance(body, dict):
        return False
    if "system" in body or "anthropic_version" in body:
        return True
    for m in body.get("messages") or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") in
                                             ("tool_use", "tool_result", "thinking", "redacted_thinking")
                                             for b in content):
            return True
    return False


def _plain_blocks(value):
    """Blocks without their cache_control markers (DeepSeek ignores them). A marker is a key of a block
    (a dict with a "type"); the same name inside a tool's input or schema is kept."""
    if isinstance(value, dict):
        block = "type" in value
        return {k: v if k in ("input", "input_schema") else _plain_blocks(v) for k, v in value.items()
                if not (block and k == "cache_control")}
    if isinstance(value, list):
        return [_plain_blocks(v) for v in value]
    return value


def _openai_from_anthropic(body: dict, model: str) -> dict:
    """An Anthropic Messages body as a chat completion, for a provider whose Messages API caches the way an
    OpenAI-compatible API does (DeepSeek's). The system prompt becomes the system message, tool_use blocks
    an assistant message's tool calls and tool_result blocks tool messages (ahead of the rest of their user
    message, where Anthropic requires them). Text is one form whether it was sent as a string or as text
    blocks, as Anthropic reads them ("x" and [{"type": "text", "text": "x"}] are the same prompt); a text
    block with anything more (citations), an image and any other block (thinking included) keep their
    whole JSON, so a change to any of them shows. Markers are dropped. Not seen: the order of text against
    tool_use blocks within one assistant message."""
    def parts(content):
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if not isinstance(content, list):
            return [{"type": "text", "text": json.dumps(content, ensure_ascii=False)}]
        out = []
        for b in content:
            if (isinstance(b, dict) and b.get("type") == "text"
                    and not {k: v for k, v in b.items() if k not in ("type", "text", "cache_control") and v is not None}):
                out.append({"type": "text", "text": b.get("text", "")})
            elif (isinstance(b, dict) and b.get("type") == "image" and isinstance(b.get("source"), dict)
                  and b["source"].get("type") in ("base64", "url")):
                src = b["source"]
                url = src.get("url") if src["type"] == "url" else \
                    f"data:{src.get('media_type', '')};base64,{src.get('data', '')}"
                out.append({"type": "image_url", "image_url": {"url": url}})
            else:
                out.append({"type": "text", "text": json.dumps(_plain_blocks(b), ensure_ascii=False)})
        return out

    out = []
    if body.get("system"):
        out.append({"role": "system", "content": parts(body["system"])})
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "assistant" and isinstance(content, list):
            calls = [{"id": b.get("id"), "type": "function",
                      "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input"), ensure_ascii=False)}}
                     for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
            msg = {"role": "assistant",
                   "content": parts([b for b in content if not (isinstance(b, dict) and b.get("type") == "tool_use")])}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        if not isinstance(content, list):
            out.append({"role": role, "content": parts(content)})
            continue
        rest = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                # Its content in the same one form as a message's (a string or text blocks alike); an error
                # flag or any other field as a part of its own; the block's marker dropped, since it moves.
                result = b.get("content")
                extra = {k: v for k, v in b.items()
                         if k not in ("type", "tool_use_id", "content", "cache_control") and v not in (None, False)}
                shown = parts(result if result is not None else "")
                if extra:
                    shown = [{"type": "text", "text": json.dumps(_plain_blocks(extra), ensure_ascii=False)}] + shown
                out.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": shown})
            else:
                rest.append(b)
        if rest or not content:
            out.append({"role": role, "content": parts(rest)})
    chat = {"model": model, "messages": out}
    tools = [t for t in body.get("tools") or [] if isinstance(t, dict)]
    if tools:
        def tool(t):
            if "input_schema" not in t and t.get("type") not in (None, "custom"):
                return _plain_blocks(t)  # a server tool (web search): kept whole
            extra = {k: v for k, v in t.items() if k not in ("type", "name", "description", "input_schema",
                                                                 "cache_control")}
            return {"type": "function", "function": {"name": t.get("name"), "description": t.get("description", ""),
                                                     "parameters": t.get("input_schema") or {"type": "object"},
                                                     **extra}}
        chat["tools"] = [tool(t) for t in tools]
    for key in ("tool_choice", "thinking", "output_format", "output_config"):
        if body.get(key) is not None:
            chat[key] = body[key]
    return chat


def _anthropic_from_openai(messages: list, tools, model: str) -> dict:
    """No sent body in hand: rebuild Anthropic's format from LiteLLM's OpenAI-format messages."""
    system = []
    for m in messages:
        if m.get("role") == "system":
            c = m.get("content")
            system += c if isinstance(c, list) else [{"type": "text", "text": c}]
    rest = [m for m in messages if m.get("role") != "system"]
    try:  # LiteLLM's own translation: tool calls and results become tool_use / tool_result blocks
        from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
        rest = anthropic_messages_pt(rest, model=model, llm_provider="anthropic")
    except Exception:  # noqa: BLE001 - keep the messages as they are
        pass
    body = {"model": model, "messages": rest}
    if system:
        body["system"] = system
    if tools:
        body["tools"] = tools
    return body


class PrefixwiseCallback(_Base):
    def __init__(self, ledger_path: str | None = None, *, recorder: Recorder | None = None,
                 agent_id: str = "litellm"):
        if _Base is not object:
            super().__init__()
        self.recorder = recorder or Recorder(ledger_path, agent_id=agent_id)
        self._warned = False
        self._warned_redacted = False
        self._warned_stream_usage = False
        self._warned_vertex_messages = False
        self._litellm_unfixed: bool | None = None  # _litellm_before_vertex_messages_fix(), read once
        self._warned_gemini: set = set()  # the reasons a Gemini call went unrecorded, each warned of once
        self._warned_other: set = set()  # the same, for other calls left unrecorded (_not_recorded)
        # call id -> (the body logged before a stream, when it was sent, its size in bytes of JSON)
        self._stream_bodies: OrderedDict = OrderedDict()
        self._stream_bytes = 0  # the sizes of the kept bodies, added up
        # conversation -> OrderedDict(call id -> when it became due, or None), in send order
        self._turns: dict = {}
        self._key: OrderedDict = OrderedDict()  # call id -> (conversation, send time), oldest first
        self._order = threading.Condition()

    # LiteLLM calls these with keyword arguments: the parameter names must be exactly these.
    def log_pre_api_call(self, model, messages, kwargs):
        key, call = _conversation(model, messages, kwargs), kwargs.get("litellm_call_id")
        now = time.monotonic()
        with self._order:
            self._sweep_bodies(now)
        if call and (kwargs.get("stream") or kwargs.get("call_type") in _MESSAGES_CALLS):
            body = _sent_body((kwargs.get("additional_args") or {}).get("complete_input_dict"))
            size = len(json.dumps(body, separators=(",", ":"), default=str)) if body is not None else 0
            with self._order:
                if body is not None:
                    self._let_go(call)
                    if size <= STREAM_BODIES_BYTES:  # larger than the cap by itself: not kept
                        self._stream_bodies[call] = (body, now, size)
                        self._stream_bytes += size
                    while (len(self._stream_bodies) > STREAM_BODIES_MAX
                           or self._stream_bytes > STREAM_BODIES_BYTES):
                        self._let_go(next(iter(self._stream_bodies)))
        if key is None or not call:
            return
        with self._order:
            turns = self._turns.setdefault(key, OrderedDict())
            for c, due in list(turns.items()):  # this conversation's earlier turns have been answered
                if due is None:
                    turns[c] = now
                elif due < now - 2 * ORDER_WAIT_SECONDS:
                    self._drop(c)
                    self._order.notify_all()
            self._sweep(now)
            self._turns.setdefault(key, OrderedDict())[call] = None
            self._key[call] = (key, now)

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            with self._order:
                self._order.wait_for(lambda: self._first(kwargs), timeout=ORDER_WAIT_SECONDS)
            self._record(kwargs, response_obj, start_time, end_time)
        finally:
            self._done(kwargs)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:  # on the event loop: wait without blocking it (the earlier turn may be logged by it)
            deadline = time.monotonic() + ORDER_WAIT_SECONDS
            while time.monotonic() < deadline:
                with self._order:
                    if self._first(kwargs):
                        break
                await asyncio.sleep(0.01)
            self._record(kwargs, response_obj, start_time, end_time)
        finally:  # also when LiteLLM cancels the coroutine
            self._done(kwargs)

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._done(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._done(kwargs)

    def _first(self, kwargs) -> bool:
        """No earlier turn of this call's conversation is still to be recorded. Caller holds _order."""
        call = kwargs.get("litellm_call_id")
        entry = self._key.get(call)
        turns = self._turns.get(entry[0]) if entry else None
        return not turns or next(iter(turns)) == call

    def _drop(self, call) -> None:
        """Caller holds _order."""
        self._let_go(call)
        entry = self._key.pop(call, None)
        if entry is not None:
            turns = self._turns.get(entry[0])
            if turns is not None:
                turns.pop(call, None)
                if not turns:
                    self._turns.pop(entry[0], None)

    def _sweep(self, now: float) -> None:
        """Forget calls sent ORDER_FORGET_SECONDS ago, and keep at most ORDER_MAX_CALLS. Caller
        holds _order."""
        stale = now - ORDER_FORGET_SECONDS
        dropped = False
        while self._key:
            call, (_, sent) = next(iter(self._key.items()))
            if sent >= stale and len(self._key) < ORDER_MAX_CALLS:
                break
            self._drop(call)
            dropped = True
        if dropped:
            self._order.notify_all()

    def _sweep_bodies(self, now: float) -> None:
        """Let go of kept stream bodies sent ORDER_FORGET_SECONDS ago (kept in send order). Caller
        holds _order."""
        stale = now - ORDER_FORGET_SECONDS
        while self._stream_bodies and next(iter(self._stream_bodies.values()))[1] < stale:
            self._let_go(next(iter(self._stream_bodies)))

    def _let_go(self, call) -> None:
        """Let go of the body kept for this call, if any. Caller holds _order."""
        kept = self._stream_bodies.pop(call, None)
        if kept is not None:
            self._stream_bytes -= kept[2]

    def _done(self, kwargs) -> None:
        with self._order:
            self._drop(kwargs.get("litellm_call_id"))
            self._order.notify_all()

    def _record(self, kwargs, response_obj, start_time, end_time) -> None:
        try:
            if kwargs.get("call_type") not in _RECORDED_CALLS:
                return
            messages_api = kwargs.get("call_type") in _MESSAGES_CALLS
            if kwargs.get("cache_hit"):
                return  # answered from LiteLLM's response cache: nothing reached a provider
            params = kwargs.get("litellm_params") or {}
            meta = params.get("metadata") or {}
            provider = str(params.get("custom_llm_provider") or kwargs.get("custom_llm_provider") or "")
            response = _dump(response_obj)
            usage = response.get("usage")
            usage = usage if isinstance(usage, dict) else _dump(usage)
            if not usage:
                return
            model = str(kwargs.get("model") or response.get("model") or "unknown")
            if provider and model.startswith(provider + "/"):
                model = model[len(provider) + 1:]
            sent = _sent_body((kwargs.get("additional_args") or {}).get("complete_input_dict"))
            if not sent and (kwargs.get("stream") or messages_api):
                with self._order:
                    kept = self._stream_bodies.get(kwargs.get("litellm_call_id"))
                sent = kept[0] if kept else None
            messages = list(kwargs.get("messages") or [])
            tools = kwargs.get("tools") or (kwargs.get("optional_params") or {}).get("tools")
            latency = ended = None
            try:
                latency = (end_time - start_time).total_seconds() * 1000
                ended = end_time.timestamp()  # the response ended then, not when this callback runs
            except Exception:  # noqa: BLE001 - timing is optional
                pass
            labels = _eval_labels(kwargs)  # an agent_eval run: one attempt at one task, by one target
            session = (params.get("litellm_session_id") or meta.get("session_id")
                       or _eval_session(labels) or _claude_code_session_of(kwargs))  # (_session_of adds user)
            common = dict(session_id=session or _user_of(kwargs), session_is_user=not session,
                          task_id=meta.get("task_id") or labels.get("agent_eval_task"),
                          agent_id=meta.get("agent_id") or _eval_agent(labels), latency_ms=latency,
                          ended_at=ended, genai_provider=provider_name(provider) if provider else None,
                          owner=_owner_of(kwargs), edge=_edge())
            if is_gemini_body(sent):
                # Gemini's own generateContent, as LiteLLM sent it (Google AI Studio's gemini/ and Vertex AI's
                # vertex_ai/ Gemini models, through either API): recorded as the proxy records it, by Gemini's
                # rules, from the body sent and Google's usage. Never another format's rules.
                self._record_gemini(kwargs, response_obj, response, usage, sent, model, provider, common)
                return
            if (not sent and provider in _GEMINI_PROVIDERS
                    and gemini_base_model(model).startswith(("gemini-", "gemma-"))):
                # A Gemini call whose body LiteLLM passed on to no callback: never judged by another format's rules
                # (LiteLLM's usage for it would read as Claude's, since it carries cache_creation_input_tokens).
                self._gemini_not_recorded("no body", "LiteLLM passed on no request body for a Gemini call")
                return
            returned = str(response.get("model") or model)
            if "prompt_tokens" not in usage and "input_tokens" in usage:  # Anthropic's own shape
                usage = dict(usage, prompt_tokens=_int(usage.get("input_tokens"))
                             + _int(usage.get("cache_read_input_tokens")) + _int(usage.get("cache_creation_input_tokens")),
                             completion_tokens=_int(usage.get("output_tokens")))
            prompt, completion = _int(usage.get("prompt_tokens")), _int(usage.get("completion_tokens"))
            details = usage.get("prompt_tokens_details") or {}
            details = details if isinstance(details, dict) else _dump(details)
            responses = False
            if messages_api:
                # Classified only from the body LiteLLM sent: the caller's request has no cache
                # breakpoints LiteLLM injected, and on the chat-completion route its system prompt and
                # markers are gone. Claude (by name, or by Anthropic's body on Bedrock or Vertex AI) is
                # judged by Anthropic's rules in whatever format LiteLLM sent it: Anthropic's, Bedrock
                # Converse (translated back block for block, cachePoints as breakpoints), or a chat
                # completion with its cache_control markers (OpenRouter). Another model is recorded when
                # LiteLLM sent it a chat completion, or OpenAI's Responses API (OpenAI's models); not a
                # provider's own Messages API (DeepSeek's, MiniMax's), whose cache rules are not Anthropic's.
                if not isinstance(sent, dict):
                    return
                claude = provider == "anthropic" or "claude" in model.lower() or "anthropic_version" in sent
                listed = isinstance(sent.get("messages"), list)
                if claude:
                    if not listed:
                        return
                    if _converse_shaped(sent):
                        sent = _anthropic_from_converse(sent, model)
                    elif _chat_shaped(sent):  # a chat completion with its cache_control markers (OpenRouter)
                        chat = sent
                        model, returned = _claude_name(model), _claude_name(returned)
                        sent = _anthropic_from_openai(chat["messages"], chat.get("tools"), model)
                        for key in ("tool_choice", "thinking", "reasoning", "response_format"):
                            if chat.get(key) is not None:
                                sent[key] = chat[key]
                    # else Anthropic's own format, as sent
                elif listed:
                    # Recorded only as a chat completion: a Converse body (Nova, Llama: not Anthropic's
                    # cache) or an Anthropic one (a provider's own Messages API) is not, except DeepSeek's,
                    # which caches automatically, whatever the markers say, and reports no writes (probe,
                    # experiments/litellm/runs/2026-11-23-deepseek-probe.md): judged as the
                    # OpenAI-compatible API it caches like, from its reads.
                    if provider == "deepseek" and not _converse_shaped(sent) and (
                            _anthropic_shaped(sent) or _sent_natively(model, provider, sent)):
                        sent = _openai_from_anthropic(sent, model)
                        if not details and usage.get("cache_read_input_tokens") is not None:
                            details = {"cached_tokens": _int(usage.get("cache_read_input_tokens"))}
                    elif _converse_shaped(sent) or _anthropic_shaped(sent) or _sent_natively(model, provider, sent):
                        return
                elif isinstance(sent.get("input"), list):
                    responses = True
                else:
                    return
            else:
                # Claude by its name or Anthropic's body, as on the Messages API path. Not by a usage key:
                # LiteLLM's Bedrock Converse usage always carries cache_creation_input_tokens, None or not (#227).
                # Through another gateway under an alias (litellm_proxy/sonnet), only the usage says so: Claude's
                # cache-write count, with a value. Not on Bedrock, whose Converse usage carries it for every model.
                # On Bedrock, LiteLLM's base_model (model_info, set for an inference profile's ARN) can name it.
                claude = (provider == "anthropic" or "claude" in model.lower()
                          or (isinstance(sent, dict) and "anthropic_version" in sent)
                          or (provider == "bedrock" and "claude" in str(params.get("base_model") or "").lower())
                          or (provider != "bedrock" and usage.get("cache_creation_input_tokens") is not None))
                if not claude and provider == "bedrock":
                    # Nova, Llama, Mistral...: Bedrock's cache rules for them are not Anthropic's or OpenAI's,
                    # and are not modelled, as prefixwise.wrap leaves them (the Messages API path does too).
                    # So is an id that names no model (an application inference profile's ARN).
                    self._not_recorded("bedrock", "a Bedrock model other than Claude (or an id that names no "
                                       "model, such as an inference profile's ARN) is judged by no rules here")
                    return
            if kwargs.get("stream") and not self._stream_usage_reported(usage, model, messages, prompt, details,
                                                                       kwargs):
                self._no_stream_usage()
                return
            if claude:
                if messages_api or _is_anthropic_body(sent):
                    body = sent
                else:
                    if self._redacted(messages):
                        return
                    body = _anthropic_from_openai(messages, tools, model)
                body.setdefault("model", model)  # Bedrock and Vertex carry the model in the URL
                read = _int(usage.get("cache_read_input_tokens") or details.get("cached_tokens"))
                write = _int(usage.get("cache_creation_input_tokens") or details.get("cache_creation_tokens"))
                # LiteLLM's prompt_tokens for Claude includes cache reads and writes.
                shaped = {"input_tokens": max(0, prompt - read - write), "cache_read_input_tokens": read,
                          "cache_creation_input_tokens": write, "output_tokens": completion}
                split = details.get("cache_creation_token_details")
                split = split if isinstance(split, dict) else _dump(split)
                if not split and write and _marker_ttls(body) == {"1h"}:  # no split given (OpenRouter)
                    split = {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": write}
                if split:
                    shaped["cache_creation"] = {k: _int(split.get(k)) for k in
                                                ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")}
                if isinstance(usage.get("iterations"), list):  # a server-side fallback's fallback_message entry
                    shaped["iterations"] = usage["iterations"]
                payload = {"id": response.get("id"), "model": returned, "usage": shaped}
                if isinstance(response.get("content"), list):  # a message thread's reply joins its conversation
                    payload["content"] = response["content"]
                extra = {"cache_markers_from": "litellm"} if _markers_injected(kwargs, sent) else {}
                if messages_api and provider == "vertex_ai" and self._litellm_before_fix():
                    extra["gateway_note"] = _VERTEX_MESSAGES_NOTE
                entry = self.recorder.record("anthropic", body, payload, **common, **extra)
                if "gateway_note" in extra:
                    self._vertex_messages_note(entry)
            elif responses:  # OpenAI's Responses API, as LiteLLM sent it
                body = dict(sent)
                body.setdefault("model", model)
                shaped = {"input_tokens": prompt, "output_tokens": completion}
                if details or usage.get("cached_tokens") is not None:
                    shaped["input_tokens_details"] = _openai_details(details, usage)
                self.recorder.record("openai", body, {"id": response.get("id"), "model": returned, "usage": shaped},
                                     api="responses", **common)
            else:
                if sent and isinstance(sent.get("messages"), list):
                    body = sent
                else:
                    if self._redacted(messages):
                        return
                    body = {"model": model, "messages": messages}
                    if tools:
                        body["tools"] = tools
                body.setdefault("model", model)
                shaped = {"prompt_tokens": prompt, "completion_tokens": completion}
                # only when the backend reported one: LiteLLM in front of Ollama sends no count
                if details or usage.get("cached_tokens") is not None:
                    shaped["prompt_tokens_details"] = _openai_details(details, usage)
                self.recorder.record("openai", body, {"id": response.get("id"), "model": returned, "usage": shaped},
                                     **common)
        except Exception as exc:  # noqa: BLE001 - never break LiteLLM's logging
            if not self._warned:
                self._warned = True
                print(f"prefixwise: LiteLLM call not recorded ({type(exc).__name__}: {exc})", file=sys.stderr)

    def _record_gemini(self, kwargs, response_obj, response: dict, usage: dict, sent: dict, model: str,
                       provider: str, common: dict) -> None:
        """A Gemini generateContent call LiteLLM made, recorded as the proxy records one: provider "gemini",
        the body sent with the model of the URL LiteLLM called, priced on Vertex AI in that URL's location.

        Usage is Google's usageMetadata as LiteLLM received it when the call was not streamed. A stream's own
        chunks are not kept by LiteLLM, so its usageMetadata is rebuilt from LiteLLM's usage (`_gemini_usage`),
        the model that answered (modelVersion) from the one LiteLLM kept for its own pricing
        (`provider_response_model`; the assembled stream names the model asked for) and the response's id
        from the one it read in the stream (`received_model_id`). A stream whose usage is not Google's is not
        recorded, and neither is a call LiteLLM continued over several requests (its long-decode hops), whose
        usage is the sum of them all, nor a stream that reports a tools' prompt and may have been grounded
        (`_may_be_grounded`), whose prompt count cannot be told."""
        hidden = _as_dict(getattr(response_obj, "_hidden_params", None))
        details = _as_dict(usage.get("prompt_tokens_details"))
        if details.get("initial_prompt_tokens") is not None:
            self._gemini_not_recorded("long decode", "LiteLLM continued a Gemini answer over several requests "
                                      "(long decode), and reports their usage summed")
            return
        streamed = bool(kwargs.get("stream"))
        raw = None if streamed else _gemini_raw(kwargs, response)
        if raw is not None:
            payload = {"usageMetadata": dict(gemini_field(raw, "usageMetadata"))}
            served, rid = gemini_field(raw, "modelVersion"), gemini_field(raw, "responseId")
            candidates = gemini_field(raw, "candidates")
            if isinstance(candidates, list):  # each candidate's finishReason, for OpenTelemetry; never its text
                payload["candidates"] = [{k: gemini_field(c, k) for k in ("index", "finishReason")
                                          if gemini_field(c, k) is not None} for c in candidates if isinstance(c, dict)]
        else:
            # Only a stream: a call that was not streamed has one response, whose candidates LiteLLM read for both
            # its grounding and its prompt count, so its usage is rebuilt exactly.
            if streamed and _int(details.get("tool_use_tokens")) and _may_be_grounded(sent, details):
                self._gemini_not_recorded("grounded", "a LiteLLM Gemini stream that may have been grounded with "
                                          "Google Search or Maps reported a tools' prompt, which LiteLLM adds to "
                                          "its prompt count or not chunk by chunk, so the prompt is not known")
                return
            meta = _gemini_usage(usage)
            if meta is None:
                self._gemini_not_recorded("no usage", "a LiteLLM Gemini call came back without Google's usage "
                                          "(LiteLLM's own count stands in)")
                return
            payload = {"usageMetadata": meta}
            served, rid = hidden.get("provider_response_model"), hidden.get("received_model_id")
            if not streamed and served == model:
                served = None  # LiteLLM names the model asked for when the response names none
            if isinstance(rid, str) and rid.startswith("chatcmpl-"):
                rid = None  # LiteLLM's own id, made up when Google's response carries none
        if served:
            payload["modelVersion"] = str(served)
        if rid:
            payload["responseId"] = str(rid)
        usage_meta = payload["usageMetadata"]
        tier = response.get("service_tier")  # LiteLLM's reading of Google's x-gemini-service-tier header
        if gemini_field(usage_meta, "serviceTier") is None and isinstance(tier, str) \
                and tier not in ("default", "standard"):
            usage_meta["serviceTier"] = tier  # flex or priority: the price table holds standard rates only
        named, location = _gemini_url((kwargs.get("litellm_params") or {}).get("api_base"))
        model = named or model
        location = location if provider != "gemini" else None  # the Gemini API has no location
        self.recorder.record("gemini", {**sent, "model": model}, payload, api="generate_content", stream=streamed,
                             vertex_location=location, **common)

    def _litellm_before_fix(self) -> bool:
        if self._litellm_unfixed is None:
            self._litellm_unfixed = _litellm_before_vertex_messages_fix()
        return self._litellm_unfixed

    def _vertex_messages_note(self, entry) -> None:
        """Claude on Vertex AI through LiteLLM's Messages API, before LiteLLM 1.114: when the collector put
        `_VERTEX_MESSAGES_NOTE` on the row (an unchanged prompt written again), say it once on stderr too. The
        verdict is left as it is. Not when the verdict is made by a remote collector: the row is not known here."""
        if not self._warned_vertex_messages and entry is not None and _VERTEX_MESSAGES_NOTE in (entry.evidence or ""):
            self._warned_vertex_messages = True
            print(f"prefixwise: {_VERTEX_MESSAGES_NOTE}", file=sys.stderr)

    def _not_recorded(self, reason: str, why: str) -> None:
        """Warn once per reason that such calls go unrecorded."""
        if reason not in self._warned_other:
            self._warned_other.add(reason)
            print(f"prefixwise: {why}; such calls are not recorded", file=sys.stderr)

    def _gemini_not_recorded(self, reason: str, why: str) -> None:
        if reason not in self._warned_gemini:
            self._warned_gemini.add(reason)
            print(f"prefixwise: {why}; such calls are not recorded", file=sys.stderr)

    @staticmethod
    def _stream_usage_reported(usage: dict, model, messages, prompt: int, details: dict, kwargs=None) -> bool:
        """Did the provider report this stream's usage, or is it LiteLLM's estimate? With no usage
        in the stream, LiteLLM counts the messages with its tokenizer and leaves the prompt-token
        details out. The provider's usage has them (OpenAI's, even with nothing cached) or Claude's
        cache fields; a server that reports neither is believed when its count is not the estimate
        (OpenAI's own count can equal LiteLLM's tokenizer, so the count alone cannot decide)."""
        if prompt <= 0:
            return False
        if details or "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
            return True
        # The comparison counts exactly as LiteLLM's estimate does, and stays local: it runs inside
        # LiteLLM's logging, on the event loop for async calls, so nothing may block it. A prompt whose
        # count would fetch an image (a high-detail image by URL) is not counted and not recorded: it
        # cannot be told from an estimate without the fetch. A model whose tokenizer LiteLLM would
        # download from Hugging Face (Llama, Cohere) is not counted either: its count is believed
        # only when usage was asked for (stream_options.include_usage, as the LiteLLM proxy server asks
        # by default), since an OpenAI-format server sends none unasked.
        if _fetches_image(messages):
            return False
        try:
            from litellm import token_counter
            from litellm.utils import huggingface_tokenizer_kind
            if huggingface_tokenizer_kind(str(model)) is not None:
                kwargs = kwargs or {}
                options = kwargs.get("stream_options") or (kwargs.get("optional_params") or {}).get("stream_options")
                return isinstance(options, dict) and options.get("include_usage") is True
            return prompt != token_counter(model=model, messages=messages)
        except Exception:  # noqa: BLE001 - no local tokenizer at hand: take the count as reported
            return True

    def _no_stream_usage(self) -> None:
        if not self._warned_stream_usage:
            self._warned_stream_usage = True
            print("prefixwise: a LiteLLM stream ended without usage from the provider (LiteLLM estimated it), "
                  'so it is not recorded; ask for it with stream_options={"include_usage": True} (the LiteLLM '
                  "proxy server asks by default)", file=sys.stderr)

    def _redacted(self, messages: list) -> bool:
        """With turn_off_message_logging and no sent body, every request would look the same."""
        if not any(isinstance(m, dict) and m.get("content") == _REDACTED for m in messages):
            return False
        if not self._warned_redacted:
            self._warned_redacted = True
            print("prefixwise: LiteLLM redacted these messages (turn_off_message_logging) and passed on no "
                  "request body; such calls are not recorded", file=sys.stderr)
        return True


def __getattr__(name: str):
    """`prefixwise.litellm_callback.prefixwise_callback`: one shared instance, created on first use
    (for the LiteLLM proxy server's config.yaml)."""
    if name == "prefixwise_callback":
        global prefixwise_callback
        prefixwise_callback = PrefixwiseCallback()
        return prefixwise_callback
    raise AttributeError(name)
