"""Gemini's own API (`generateContent`), read as Prefixwise reads every request: blocks in prefix
order, prompt-affecting parameters as digests, and the response's `usageMetadata` as the usage.

Read from the REST shapes in Google's reference (aistudio.google.com/api-reference/generate-content,
read 2026-11-30; ai.google.dev redirects there). A request is a `GenerateContentRequest`:

- `systemInstruction`: a Content; its parts are the system block (its `role` means nothing there);
- `tools`: Tool objects. Each function declaration is its own block, and so is each built-in tool
  (`googleSearch`, `codeExecution`, `urlContext`, ...), so a reordered or regrouped catalog is the
  same multiset (`tool_reserialize`) and an added, removed or edited tool is a catalog change;
- `toolConfig`: a parameter, as OpenAI's `tool_choice` is;
- `contents`: one block per Content (roles `user` and `model`; parts `text`, `inlineData`,
  `fileData`, `functionCall`, `functionResponse`, ...). A Content made only of `functionResponse`
  (or `toolResponse`) parts is a tool result;
- `generationConfig`: the fields that can change what the model is given (thinking, a response
  schema or MIME type, media resolution) are parameters; sampling settings (temperature, topP,
  maxOutputTokens, ...) are not, since they do not touch the prompt;
- `cachedContent`: the name of an explicit cache, a block of its own ahead of everything else, so
  that switching caches, or starting or stopping using one, is a change.

The proto JSON the API takes accepts both spellings of a field (`systemInstruction` and
`system_instruction`; Google's own curl examples mix them), and so does this module. Blocks keep the
client's bytes: Gemini has no cache markers, so nothing is removed before hashing.

**Provisional until the probe (#170) has measured them.** Three rules are not measured yet. Each
lives in one place below and nowhere else: the prefix order (`PREFIX_ORDER`), the minimum cacheable
prefix per model (`min_prefix`), and how much short of the previous prompt a full read may be
reported (`read_slack`). Change them there when #170 reports.

At import time this module imports only prefixwise.fingerprint: the classifier reads its Gemini rules
from here, so nothing here may import the classifier before it is loaded.
"""

from __future__ import annotations

import re

from .fingerprint import Fingerprinter

# -- the provisional rules (#170) ------------------------------------------------------------------

PREFIX_ORDER = ("cached_content", "system", "tools", "conversation")
"""The order in which Gemini is taken to render a request, so the order its prefix cache matches it:
the explicit cache first, then `systemInstruction`, then `tools`, then `contents`.

UNCONFIRMED. Google's documents do not state the order of `systemInstruction` and `tools` in the
prompt, and the issue's probe (#170, step 2: change only the tools, then only the system
instruction, and see where the read stops) has not run yet. Anthropic and OpenAI put tools first;
this assumes Gemini puts the system instruction first, as chat templates do. It decides which change
is named when both the tools and the system instruction changed, and where the "first changed" block
is said to be. An explicit cache (`cachedContent`) holds a system instruction, tools and contents of
its own and a request that names one may set none of the first two, so it is the front of the prompt
whatever the order inside it.

This one constant drives both the block extractor (`extract_blocks`) and the classifier's walk."""

# The head of the prompt in the classifier's roles, from PREFIX_ORDER (the conversation is walked
# apart, in the order it was sent).
_HEAD_ROLES = {"cached_content": ("cached_content",), "system": ("system", "system_dynamic"), "tools": ("tools",)}
HEAD_ROLES = tuple(r for section in PREFIX_ORDER for r in _HEAD_ROLES.get(section, ()))

def base_model(model: str | None) -> str:
    """A Gemini model id as the rules below read it: lowercased, without a resource path
    (`models/...`, `.../publishers/google/models/...`) and without a stable-version suffix
    (`gemini-2.5-flash-001` is `gemini-2.5-flash`)."""
    m = (model or "").strip().lower().rsplit("/", 1)[-1]
    return re.sub(r"-\d{3}$", "", m)


_GEMINI_4 = re.compile(r"^gemini-4(?![\d.])")  # Gemini 4 Carbon, Argon, Neon, Hydrogen
_VERSION = re.compile(r"^gemini-(\d+)(?:\.(\d+))?(?![\d.])")

# Minimum input tokens for implicit caching, per model: Google's caching page
# (aistudio.google.com/docs/caching, read 2026-11-30).
_MIN_PREFIX = ((_GEMINI_4, 4096),
               (re.compile(r"^gemini-3\.[68]-flash$"), 4096),  # Gemini 3.8 Flash, 3.6 Flash
               (re.compile(r"^gemini-3\.1-pro"), 4096),          # Gemini 3.1 Pro Preview (and -customtools)
               (re.compile(r"^gemini-2\.5-(pro|flash)$"), 2048))  # Gemini 2.5 Pro, 2.5 Flash
MIN_PREFIX_FLOOR = 2048  # the lowest minimum the page lists


# The `-latest` aliases taken to cache implicitly. Google's models page (aistudio.google.com/docs/models,
# read 2026-11-30) documents the pattern ("Points to the latest release for a specific model variation",
# hot-swapped with each release) with one example, `gemini-flash-latest`, and does not say which version any
# alias points to. These three are the ones in use; each is taken as a 2.5-or-later model because the alias
# pattern belongs to the naming convention of September 2025 on, whose every model is 2.5 or later (an
# inference, not stated on the page; a response's modelVersion overrides it). Any other `-latest` id is not
# placed: whether it caches is not known.
_LATEST = frozenset(("gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"))


def caches_implicitly(model: str | None) -> bool | None:
    """Whether a model caches implicitly, so that a read of 0 is a reported 0: "Implicit caching is
    enabled by default for all Gemini 2.5 and newer models" (Google's caching page, read 2026-11-30).

    True for Gemini 2.5 and later, and for the three `-latest` aliases in `_LATEST` (taken to point at a
    2.5-or-later model; any other `-latest` id is None).
    False for an earlier Gemini version (2.0, 1.5) and for Gemma: they do not, so nothing they read
    is claimed as a miss. None for any other id that names no Gemini version (`gemini-exp-1206`, a
    tuned model): whether it caches is not known, and nothing it reads is claimed as a miss either.
    Falsy both ways; the caller words the two apart."""
    m = base_model(model)
    if m.startswith("gemma-"):
        return False
    if m in _LATEST:
        return True
    v = _VERSION.match(m)
    if not v:
        return None
    return (int(v.group(1)), int(v.group(2) or 0)) >= (2, 5)


def min_prefix(model: str) -> int:
    """The minimum cacheable prefix for a Gemini model, in tokens: of the model that answered
    (`modelVersion`) where the response names one, since a deprecated id is served by another model.

    PROVISIONAL (#170, step 3: the smallest prompt that ever reads). From Google's caching page, which
    lists 4,096 for the Gemini 4 models, 3.8 Flash, 3.6 Flash and 3.1 Pro Preview, and 2,048 for 2.5
    Pro and 2.5 Flash. A model the page does not list (3.5 Flash-Lite, 3.1 Flash-Lite, 3 Flash
    Preview, 2.5 Flash-Lite, a newer one) gets the lowest minimum it lists, 2,048, so "below the
    minimum" is claimed for it only where no listed model could have cached the prompt either."""
    m = base_model(model)
    for pattern, tokens in _MIN_PREFIX:
        if pattern.search(m):
            return tokens
    return MIN_PREFIX_FLOOR


GEMINI_4_TAIL = 2050  # tokens: the tail of the previous request Gemini 4 re-processes (caching page)


def read_slack(model: str, target: int, added: int | None, granularity: int) -> int | None:
    """How many tokens short of the reusable prefix (`target`) a read may be and still count as the
    cache serving all of it, where Gemini has a rule of its own; None where it has none, and the
    classifier's rule for every provider whose reads are not exact applies (`granularity`, 128
    tokens, at most an eighth of the prefix).

    PROVISIONAL (#170, step 1: is a read the whole previous prompt, or rounded to a block, and what
    size?). One rule, until measured: on Gemini 4, Google's caching page (read 2026-11-30) says a
    turn caches the full previous request only if it adds at least 2,050 tokens; for a smaller
    addition the last 2,050 tokens of the previous request are processed again at the input rate. So
    a turn that added under 2,050 tokens (`added`: this prompt minus the previous one) may read
    2,050 tokens short, plus the rounding (`granularity`), never more than half the prefix (a read
    of less than half is not a hit by any rule). A turn that added 2,050 or more, or whose addition
    is not known, gets the general rule."""
    if _GEMINI_4.search(base_model(model)) and added is not None and added < GEMINI_4_TAIL:
        return min(GEMINI_4_TAIL + granularity, target // 2)
    return None


# -- reading a request ---------------------------------------------------------------------------

def _snake(name: str) -> str:
    return re.sub(r"([A-Z])", r"_\1", name).lower()


def field(obj, name: str, default=None):
    """A field of a Gemini object in either spelling: `systemInstruction` or `system_instruction`."""
    if not isinstance(obj, dict):
        return default
    if name in obj:
        return obj[name]
    return obj.get(_snake(name), default)


def is_gemini_body(body) -> bool:
    """A `generateContent` request body: its prompt is in `contents`."""
    return isinstance(body, dict) and isinstance(field(body, "contents"), list)


def _parts(content) -> list:
    parts = field(content, "parts")
    return parts if isinstance(parts, list) else []


_TOOL_RESULT_PARTS = ("functionResponse", "toolResponse")


def _is_tool_result(content) -> bool:
    """A Content made only of function (or server-side tool) responses: what a tool sent back."""
    parts = _parts(content)
    return bool(parts) and all(isinstance(p, dict) and any(field(p, k) is not None for k in _TOOL_RESULT_PARTS)
                               for p in parts)


def _system(body) -> list | None:
    """The system instruction's parts (a string is one text part, as the SDKs send it); None for none."""
    si = field(body, "systemInstruction")
    if isinstance(si, str):
        return [{"text": si}] if si else None
    if isinstance(si, dict):
        parts = _parts(si)
        return parts or None
    if isinstance(si, list) and si:  # a bare list of parts
        return si
    return None


def tool_blocks(body) -> list:
    """Each function declaration, and each built-in tool, as its own tool definition."""
    out: list = []
    tools = field(body, "tools")
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            out.append(tool)
            continue
        for key, value in tool.items():
            if key in ("functionDeclarations", "function_declarations") and isinstance(value, list):
                out.extend({"functionDeclarations": [d]} for d in value)
            else:
                out.append({key: value})
    return out


def extract_blocks(body: dict) -> list[tuple[str, object]]:
    """A Gemini request split into blocks, in the prefix order assumed (`PREFIX_ORDER`)."""
    sections: dict[str, list] = {"cached_content": [], "system": [], "tools": [], "conversation": []}
    cache = field(body, "cachedContent")
    if cache:
        sections["cached_content"].append(("cached_content", cache))
    system = _system(body)
    if system is not None:
        sections["system"].append(("system", system))
    sections["tools"].extend(("tools", t) for t in tool_blocks(body))
    contents = field(body, "contents")
    for c in contents if isinstance(contents, list) else []:
        sections["conversation"].append(("tool_results" if _is_tool_result(c) else "messages", c))
    return [b for section in PREFIX_ORDER for b in sections[section]]


# generationConfig fields that can change what the model is given, compared as parameters; the rest
# (temperature, topP, topK, seed, maxOutputTokens, stopSequences, candidateCount, penalties,
# logprobs, speech and image settings) only shape the output.
GENERATION_PARAMS = ("thinkingConfig", "responseMimeType", "responseSchema", "responseJsonSchema",
                     "responseFormat", "mediaResolution")


def request_params(body: dict, key: bytes | None = None) -> dict:
    """The request's prompt-affecting parameters, as a record carries them (digests): `toolConfig`,
    and the fields of `generationConfig` in GENERATION_PARAMS, as `generationConfig.<field>`."""
    from .records import param_fingerprint
    out = {}
    config = field(body, "toolConfig")
    if config is not None:
        out["toolConfig"] = param_fingerprint(config, key)
    gen = field(body, "generationConfig")
    for name in GENERATION_PARAMS:
        value = field(gen, name)
        if value is not None:
            out[f"generationConfig.{name}"] = param_fingerprint(value, key)
    return out


def facts_view(body: dict) -> tuple[list, list | None, list]:
    """(tools, system prompt, conversation) for the request facts (prefixwise.details.body_facts)."""
    contents = field(body, "contents")
    return tool_blocks(body), _system(body), contents if isinstance(contents, list) else []


def read_request(body: dict, fingerprinter: Fingerprinter | None = None, *, model: str = "",
                 credential: str = "") -> dict:
    """What a turn record carries of a Gemini request: blocks, params, facts, and no cache markers
    or stated lifetime (implicit caching has neither; an explicit cache's lifetime was set when it
    was created and is not in the request). Keyword arguments for `TurnRecord`, with provider
    "gemini" and the model from the request's path."""
    from .details import body_facts
    fp = fingerprinter or Fingerprinter()
    return {"blocks": fp.fingerprint_blocks(extract_blocks(body)),
            "params": request_params(body, fp.hmac_key),
            "facts": body_facts("gemini", body, model=model, credential=credential, hmac_key=fp.hmac_key),
            "has_breakpoint": False, "ttl_seconds": None}


def read_response(payload: dict) -> dict:
    """What a turn record carries of a `GenerateContentResponse`: its `usageMetadata` (the usage the
    pricing reads under provider "gemini"), the model that answered (`modelVersion`) and its id."""
    usage = field(payload, "usageMetadata")
    model = field(payload, "modelVersion")
    rid = field(payload, "responseId")
    return {"usage": dict(usage) if isinstance(usage, dict) else {},
            "response_model": str(model) if model else None,
            "response_id": str(rid) if rid else None}
