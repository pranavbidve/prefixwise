"""Measure the Gemini API's prompt cache on the live API (issue #170).

Prefixwise needs Gemini's cache rules from the API itself before it judges Gemini's own API (#173): the
order of the cached prefix, the smallest prefix that is ever read, how reads are rounded or cut short, how
often an unchanged prefix comes back short, and how long an idle cache lasts. Nothing here assumes them.

Every request is plain HTTPS from the standard library, so each body is exactly known. The key comes from
GEMINI_API_KEY, is checked for a plausible shape before anything is sent, and is sent only as a header
(x-goog-api-key, or Authorization on the OpenAI-compatible endpoint): never in a URL, never on a redirect,
and never printed. Every string written or printed is also scrubbed of it (and of GCP project numbers).
Each session's prompt starts with a fresh nonce, so no earlier run's cache can serve it.

  python experiments/gemini/probe.py --quick            # print the plan and its cost; sends nothing
  python experiments/gemini/probe.py --quick --yes      # about 17 minutes for the three default models
  python experiments/gemini/probe.py --full --yes       # the same, plus idle gaps up to 20 minutes
  python experiments/gemini/probe.py --full --only idle --yes    # only the long idle gaps

Experiments, per model (README.md has the requests and tokens of each):
  preflight  the model's metadata (free); tiny calls that settle thinkingLevel and reasoning_effort, and one
             two-turn call (a model turn in the history): if that is refused, the multi-turn experiments are
             skipped for the model
  growth     an unchanged conversation growing ~1.1k tokens a turn for 8 turns: what each turn reads
  stream     the first 4 turns of the same conversation, streamed: is the read the same?
  bigstep    a conversation growing ~1.9k to ~4.1k tokens a turn, and a second one adding ~2.2k, either side of
             the 2,050 tokens Google documents for Gemini 4: does a large addition read the whole previous
             request, a small one not?
  order      a large systemInstruction and large tools; then only the tools changed, then only the
             systemInstruction, each twice: which of the two comes first in the cached prefix
  minimum    prefixes of ~2.2k to ~6.5k tokens, each sent, then extended by ~2.4k tokens twice: the smallest
             prefix that is read (stopping at the first size that reads)
  short      one ~8.3k-token request sent 6 times, 1 to 5 s apart: how often an unchanged prefix reads short
  explicit   a cachedContents entry, then generateContent with cachedContent and new contents; deleted after
  openai     the OpenAI-compatible endpoint, twice and once streamed: is prompt_tokens_details.cached_tokens there?
  v1         the same request on /v1 instead of /v1beta
  idle       one conversation with idle gaps (quick: 1 min; full: 1, 3, 5, 10, 20 min): when does the read stop?
  rerouted   once per run, not per model: one short call to a retired id that Google serves with a newer model
             (gemini-3.7-flash, served as 3.8 Flash): does modelVersion name the model that served it?

Writes runs/<UTC time>-<quick|full>.json (every request's summary and raw usage) and a .md summary beside it.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://generativelanguage.googleapis.com"
# The current Flash and Flash-Lite models, and the cheapest Gemini 4 model (implicit caching only, so its explicit
# experiment is expected to fail and be recorded), on Google's pricing page
# (https://ai.google.dev/gemini-api/docs/pricing, which redirects to aistudio.google.com/docs/pricing; read
# 2026-11-30). Pass --models to change them.
DEFAULT_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen")
PRICES = {  # USD per 1M text tokens, Standard paid tier: input, context-cache read, output (thinking included).
    "gemini-3.8-flash": (0.75, 0.075, 3.75),       # through 2026-12-31; doubles on 2027-01-01
    "gemini-3.6-flash": (0.75, 0.075, 3.75),       # through 2026-12-31; doubles on 2027-01-01
    "gemini-3.7-flash": (0.75, 0.075, 3.75),       # not on the page: served as 3.8 Flash, so priced as it
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),   # context caching not available on the free tier
    "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
    "gemini-3-flash-preview": (0.50, 0.05, 3.00),  # "legacy"; the model of the 2026-11-24 run
    "gemini-3.1-pro-preview": (2.00, 0.20, 12.00),  # prompts up to 200k tokens; not on the free tier
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),      # Gemini 4: implicit caching only (no cachedContents)
    "gemini-4-neon": (3.00, 0.15, 15.00),          # implicit only; not on the free tier
    "gemini-4-argon": (4.00, 0.20, 20.00),         # from 2026-12-01 (half that before); implicit only; paid only
    "gemini-4-carbon": (4.00, 0.20, 20.00),        # from 2026-12-01 (half that before); implicit only; paid only
}
UNKNOWN_PRICE = (4.00, 0.40, 20.00)  # above every listed model's, so an unknown model is not underestimated
TOKENS_PER_WORD = 1.2  # measured for these words on 2026-11-24: 5,100 words gave 6,115 prompt tokens

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu river stone cloud ember maple "
         "harbor lantern meadow orbit pixel quartz saddle timber velvet willow anchor basalt cobalt dune "
         "falcon garnet hazel iris jasper kelp lotus marble nectar onyx pepper quill russet sage thistle").split()

# Sizes in words (about 1.2 tokens each). Google's caching page gives a 4,096-token minimum for Gemini 4, 3.8 and
# 3.6 Flash, and says that on Gemini 4 a request that adds under 2,050 tokens to the previous one has the last
# 2,050 tokens of that previous request processed again. Reads on 2026-11-24 came in steps of about 4,096. So the
# prompts that test rounding, partial reads and order span at least 4,096 + 2,050 tokens.
GROWTH_SYSTEM_WORDS, GROWTH_STEP_WORDS, GROWTH_TURNS, STREAM_TURNS = 2800, 900, 8, 4
BIGSTEP_SYSTEM_WORDS, BIGSTEP_FIRST_WORDS = 4130, 100
# Adds ~4.1k, 1.9k, 2.2k and 2.2k tokens to prompts of ~5.1k, 9.2k, 11.1k and 13.3k. The ~4.1k, ~1.9k and second
# ~2.2k additions follow a prompt ~1.0k above a multiple of 4,096, so a 2,050-token tail, or its absence, moves the
# read by a whole block even if reads are also rounded to 4,096-token blocks; the ~1.9k one follows ~9.2k, so even
# with the tail its read stays above the 4,096 minimum. The first ~2.2k addition brings the next prompt back to
# such a place. Under 4,096-token blocks the threshold is then bracketed by ~1.9k and ~2.2k.
BIGSTEP_STEPS = (3400, 1580, 1830, 1830)
BIGSTEP2_SYSTEM_WORDS, BIGSTEP2_STEP_WORDS = 7530, 1830  # a second session: ~9.2k, then ~2.2k more
ORDER_SYSTEM_WORDS, ORDER_TOOLS, ORDER_TOOL_WORDS, ORDER_CONTENTS_WORDS = 5800, 6, 1150, 250
ORDER_MARKERS = ("CHANGED-A", "CHANGED-B")
MINIMUM_WORDS = (1800, 3150, 3650, 4150, 5400)   # ~2.2k, 3.8k, 4.4k, 5.0k, 6.5k tokens: either side of 4,096
MINIMUM_ADD_WORDS, MINIMUM_EXTENSIONS = 2000, 2  # ~2.4k tokens added, over Gemini 4's 2,050
BIG_WORDS = 6900                      # ~8.3k tokens: short, explicit, openai, v1, idle
SHORT_REPEATS, SHORT_GAPS = 6, (1, 2, 3, 4, 5)
IDLE_GAPS = {"quick": (60,), "full": (60, 180, 300, 600, 1200)}
IDLE_STEP_WORDS = 40
EXPLICIT_TTL, EXPLICIT_SEED_WORDS, EXPLICIT_NEW_WORDS, EXPLICIT_CALLS = "600s", 120, 150, 2
OPENAI_CALLS, OPENAI_STREAM_CALLS, V1_CALLS = 2, 1, 2
MAX_OUTPUT = 64
EXPERIMENTS = ("growth", "stream", "bigstep", "order", "minimum", "short", "explicit", "openai", "v1", "idle",
               "rerouted")
MULTI_TURN = ("growth", "stream", "bigstep", "idle")  # need a model turn in the history
PER_RUN = ("rerouted",)  # sent once per run, not per model
# A retired model id that Google serves with a newer model; from 2026-12-01, 2.5 Pro and 2.5 Flash too. Does the
# response's modelVersion name the model that served it?
REROUTED_MODEL = "gemini-3.7-flash"
RETRY_STATUSES = (0, 429, 500, 502, 503, 504)
SECS_PER_REQUEST = 3.0  # for the time estimate
CAP_FACTOR = 1.25       # each model stops sending at this times its own estimate


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def text(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


def est_tokens(obj) -> int:
    ss = list(strings(obj))
    return round(TOKENS_PER_WORD * sum(len(s.split()) for s in ss) + 4 * len(ss))


def digest(obj) -> str:
    raw = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def part_summary(obj) -> dict:
    words = sum(len(s.split()) for s in strings(obj))
    first = next(strings(obj), "")
    return {"words": words, "est_tokens": est_tokens(obj), "sha256": digest(obj), "head": first[:40]}


def summarize(body) -> dict | None:
    """What a request carried, without its text: sizes, hashes and the first few characters of each part."""
    if body is None:
        return None
    s = {"bytes": len(json.dumps(body).encode()), "sha256": digest(body), "est_tokens": est_tokens(body)}
    if "systemInstruction" in body:
        s["systemInstruction"] = part_summary(body["systemInstruction"])
    if "tools" in body:
        decls = [d for t in body["tools"] for d in t.get("functionDeclarations", [])]
        s["tools"] = {"n": len(decls), **part_summary(body["tools"])}
    if "contents" in body:
        s["contents"] = {"turns": len(body["contents"]), **part_summary(body["contents"])}
    if "messages" in body:
        s["messages"] = [{"role": m["role"], **part_summary(m["content"])} for m in body["messages"]]
    for k in ("cachedContent", "model", "ttl", "generationConfig", "max_tokens", "reasoning_effort", "stream",
              "stream_options"):
        if k in body:
            s[k] = body[k]
    return s


# ---------------------------------------------------------------- the key

# The forms a GCP project number takes in Google's error bodies (a 403 SERVICE_DISABLED has all of them):
# "used in project 123456789012", "?project=123…" in its activation and help URLs, "consumer": "projects/123…" and
# "containerInfo": "123…" in its ErrorInfo metadata. Quotes may be escaped once (a body inside a string).
_PROJECT_NUMBER = re.compile(
    r"(projects/|project[ =:#]+|(?:containerInfo|consumer|projectNumber|project_number|projectId)[\\\"'\s:=]*"
    r"(?:projects/)?)(\d{5,})", re.IGNORECASE)


def scrub(obj, key):
    """Replace the key wherever it appears (in case an error body ever echoed it), and GCP project numbers,
    which some error bodies carry. Scrub before truncating, so that no cut-off part of either survives."""
    if isinstance(obj, str):
        if key:
            obj = obj.replace(key, "[REDACTED]")
        return _PROJECT_NUMBER.sub(lambda m: m.group(1) + "[project number]", obj)
    if isinstance(obj, dict):  # a parsed body: a field such as containerInfo holds the bare number
        return {k: re.sub(r"\d{5,}", "[project number]", scrub(v, key))
                if isinstance(v, str) and str(k).lower() in _PROJECT_FIELDS else scrub(v, key) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, key) for v in obj]
    return obj


_PROJECT_FIELDS = {"containerinfo", "consumer", "projectnumber", "project_number", "projectid", "project"}


def key_problem(key: str) -> str | None:
    """Why a key cannot be sent safely, without quoting it; None when it looks like an API key. A key with a
    newline would make http.client raise an error that quotes it."""
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in key):
        return "it holds whitespace or a control character"
    if not 20 <= len(key) <= 512:
        return f"it is {len(key)} characters long; an API key is 20 to 512"
    if not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", key):
        return "it holds characters an API key does not"
    return None


class Call:
    """One HTTP request an experiment plans."""

    def __init__(self, label, method, path, body=None, api="v1beta", stream=False, bearer=False, billed=True,
                 session=None):
        self.label, self.method, self.path, self.body = label, method, path, body
        self.api, self.stream, self.bearer, self.billed, self.session = api, stream, bearer, billed, session


class Sleep:
    """A deliberate gap (scaled by --gap-scale); no pause is added after it."""

    def __init__(self, seconds):
        self.seconds = seconds


class Result:
    def __init__(self, status, usage=None, data=None):
        self.status, self.usage, self.data = status, usage, data or {}

    @property
    def ok(self):
        return 200 <= self.status < 300

    @property
    def refused(self):  # a 4xx other than a rate limit: the request itself was not accepted
        return 400 <= self.status < 500 and self.status != 429

    @property
    def cached(self) -> int:
        u = self.usage or {}
        if "cachedContentTokenCount" in u:
            return u["cachedContentTokenCount"] or 0
        return ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0


class Ctx:
    """One model's state across its experiments."""

    def __init__(self, model, seed, thinking, reasoning):
        self.model, self.seed, self.thinking, self.reasoning = model, seed, thinking, reasoning
        self.available, self.reason, self.caches, self.info = True, None, [], None
        self.multiturn, self.multiturn_error = True, None
        self.cache_tokens = 0  # the est. size of the cachedContents entry, which its calls' prompts include

    def rng(self, name):
        return random.Random(f"{self.seed}-{name}")  # the same text for every model: a fair comparison

    @staticmethod
    def nonce():
        return uuid.uuid4().hex[:8]

    def cfg(self):
        c = {"maxOutputTokens": MAX_OUTPUT}  # includes thought tokens (Google's thinking guide)
        if self.thinking:
            c["thinkingConfig"] = {"thinkingLevel": self.thinking}
        return c

    def body(self, system, turns, tools=None):
        """A request whose model turns are fixed text. Google's thought-signature guide validates signatures
        only on function calls, so text-only model turns need none."""
        contents = []
        for i, t in enumerate(turns, 1):
            contents.append({"role": "user", "parts": [{"text": t}]})
            if i < len(turns):
                contents.append({"role": "model", "parts": [{"text": f"Noted, step {i}."}]})
        b = {}
        if system is not None:
            b["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            b["tools"] = [{"functionDeclarations": tools}]
        b["contents"] = contents
        b["generationConfig"] = self.cfg()
        return b

    def generate(self, label, body, stream=False, session=None, api="v1beta"):
        verb = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return Call(label, "POST", f"/{api}/models/{self.model}:{verb}", body, api=api, stream=stream,
                    session=session)


# ---------------------------------------------------------------- experiments (generators of Call and Sleep)

def thinking_ladder(level):
    """The documented REST enum (LOW) first, then the guide's lower-case example, then none at all."""
    if not level:
        return [None]
    out = [level.upper(), level.lower(), None]
    return list(dict.fromkeys(out))


def exp_preflight(ctx):
    info = yield Call("model metadata", "GET", f"/v1beta/models/{ctx.model}", billed=False)
    if not info.ok:
        ctx.available, ctx.reason = False, f"GET models/{ctx.model} returned {info.status}"
        return
    ctx.info = info.data
    n = ctx.nonce()
    system = f"[probe {n}] Reply with one word."
    for level in thinking_ladder(ctx.thinking):
        ctx.thinking = level
        r = yield ctx.generate("tiny call" + (f", thinkingLevel {level}" if level else ", no thinkingConfig"),
                               ctx.body(system, ["Say ok."]), session=n)
        if not r.refused:
            break
    r = yield ctx.generate("tiny two-turn call (a model turn in the history)",
                           ctx.body(system, ["Say ok.", "Say ok again."]), session=n)
    if r.refused:
        ctx.multiturn = False
        ctx.multiturn_error = f"a two-turn request was refused ({r.status})"
    body = {"model": ctx.model, "max_tokens": MAX_OUTPUT,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Say ok."}]}
    if ctx.reasoning:
        body["reasoning_effort"] = ctx.reasoning
    r = yield Call("tiny OpenAI-compatible call", "POST", "/v1beta/openai/chat/completions", body, api="openai",
                   bearer=True, session=n)
    if r.refused and ctx.reasoning:
        ctx.reasoning = None
        body.pop("reasoning_effort")
        yield Call("tiny OpenAI-compatible call without reasoning_effort", "POST",
                   "/v1beta/openai/chat/completions", body, api="openai", bearer=True, session=n)


def exp_growth(ctx, stream=False):
    rng = ctx.rng("growth")  # the same words streamed and not; only the nonce differs
    n = ctx.nonce()
    system = f"[probe {n}] " + text(rng, GROWTH_SYSTEM_WORDS)
    steps = [text(rng, GROWTH_STEP_WORDS) for _ in range(GROWTH_TURNS)]
    for k in range(1, (STREAM_TURNS if stream else GROWTH_TURNS) + 1):
        yield ctx.generate(f"turn {k}", ctx.body(system, steps[:k]), stream=stream, session=n)


def exp_stream(ctx):
    yield from exp_growth(ctx, stream=True)


def exp_bigstep(ctx):
    rng = ctx.rng("bigstep")
    n = ctx.nonce()
    system = f"[probe {n}] " + text(rng, BIGSTEP_SYSTEM_WORDS)
    turns = [text(rng, BIGSTEP_FIRST_WORDS)]
    yield ctx.generate("turn 1", ctx.body(system, turns), session=n)
    for k, words in enumerate(BIGSTEP_STEPS, 2):
        turns.append(text(rng, words))
        yield ctx.generate(f"turn {k} (+~{round(words * TOKENS_PER_WORD)})", ctx.body(system, turns), session=n)
    # A second session, for a second ~2.2k addition after an aligned prompt: under 4,096-token blocks the upper side
    # of the threshold then rests on two reads, not one.
    n = ctx.nonce()
    system = f"[probe {n}] " + text(rng, BIGSTEP2_SYSTEM_WORDS)
    turns = [text(rng, BIGSTEP_FIRST_WORDS)]
    yield ctx.generate("second session, turn 1", ctx.body(system, turns), session=n)
    turns.append(text(rng, BIGSTEP2_STEP_WORDS))
    yield ctx.generate(f"second session, turn 2 (+~{round(BIGSTEP2_STEP_WORDS * TOKENS_PER_WORD)})",
                       ctx.body(system, turns), session=n)


def exp_order(ctx):
    rng = ctx.rng("order")
    n = ctx.nonce()
    system = f"[probe {n}] " + text(rng, ORDER_SYSTEM_WORDS)
    tools = [{"name": f"tool_{i}", "description": (f"[probe {n}] " if i == 0 else "") + text(rng, ORDER_TOOL_WORDS),
              "parameters": {"type": "OBJECT", "properties": {"path": {"type": "STRING"}}, "required": ["path"]}}
             for i in range(ORDER_TOOLS)]
    base = ctx.body(system, [f"[probe {n}] " + text(rng, ORDER_CONTENTS_WORDS)], tools)
    for i in (1, 2):
        yield ctx.generate(f"unchanged {i}", base, session=n)
    for marker in ORDER_MARKERS:  # each change twice, with different markers: two independent samples
        changed = copy.deepcopy(base)
        decl = changed["tools"][0]["functionDeclarations"][0]
        decl["description"] = f"{marker} " + decl["description"]
        yield ctx.generate(f"tools changed {marker[-1]}", changed, session=n)
    for marker in ORDER_MARKERS:
        changed = copy.deepcopy(base)
        part = changed["systemInstruction"]["parts"][0]
        part["text"] = f"{marker} " + part["text"]
        yield ctx.generate(f"systemInstruction changed {marker[-1]}", changed, session=n)


def exp_minimum(ctx):
    """Each prefix is sent, then extended by more than 2,050 tokens (so that Gemini 4's rule does not cut the
    read), twice: the read is then the prefix, if it is cached at all. Without multi-turn: identical repeats."""
    rng = ctx.rng("minimum")
    for words in MINIMUM_WORDS:
        n = ctx.nonce()
        system = f"[probe {n}] " + text(rng, words)
        prefix = ctx.body(system, ["Say ok."])
        size = est_tokens(prefix)
        yield ctx.generate(f"~{size} tokens, try 1", prefix, session=n)
        read = False
        for i in range(2, MINIMUM_EXTENSIONS + 2):
            if ctx.multiturn:
                body = ctx.body(system, ["Say ok.", text(rng, MINIMUM_ADD_WORDS)])
                label = f"~{size} tokens + ~{round(MINIMUM_ADD_WORDS * TOKENS_PER_WORD)}, try {i}"
            else:
                body, label = prefix, f"~{size} tokens, try {i}"
            r = yield ctx.generate(label, body, session=n)
            read = read or r.cached > 0
        if read:
            return  # the smallest size that reads is found


def exp_short(ctx):
    rng = ctx.rng("short")
    n = ctx.nonce()
    body = ctx.body(f"[probe {n}] " + text(rng, BIG_WORDS), ["Say ok."])
    for i in range(1, SHORT_REPEATS + 1):
        if i > 1:
            yield Sleep(SHORT_GAPS[(i - 2) % len(SHORT_GAPS)])
        yield ctx.generate(f"repeat {i}", body, session=n)


def exp_explicit(ctx):
    rng = ctx.rng("explicit")
    n = ctx.nonce()
    entry = {"model": f"models/{ctx.model}", "displayName": f"cache-probe-{n}", "ttl": EXPLICIT_TTL,
             "systemInstruction": {"parts": [{"text": f"[probe {n}] " + text(rng, BIG_WORDS)}]},
             "contents": [{"role": "user", "parts": [{"text": text(rng, EXPLICIT_SEED_WORDS)}]}]}
    ctx.cache_tokens = est_tokens(entry)
    created = yield Call("create cachedContents", "POST", "/v1beta/cachedContents", entry, session=n)
    name = created.data.get("name")
    if not created.ok or not name:
        raise RuntimeError(f"cachedContents was not created (status {created.status})")
    ctx.caches.append(name)
    for i in range(1, EXPLICIT_CALLS + 1):
        yield ctx.generate(f"cachedContent + new contents {i}", {
            "cachedContent": name, "contents": [{"role": "user", "parts": [{"text": text(rng, EXPLICIT_NEW_WORDS)}]}],
            "generationConfig": ctx.cfg()}, session=n)
    yield Call("get cachedContents", "GET", f"/v1beta/{name}", billed=False, session=n)
    gone = yield Call("delete cachedContents", "DELETE", f"/v1beta/{name}", billed=False, session=n)
    if gone.ok and name in ctx.caches:
        ctx.caches.remove(name)


def exp_openai(ctx):
    rng = ctx.rng("openai")
    n = ctx.nonce()
    body = {"model": ctx.model, "max_tokens": MAX_OUTPUT,
            "messages": [{"role": "system", "content": f"[probe {n}] " + text(rng, BIG_WORDS)},
                         {"role": "user", "content": "Say ok."}]}
    if ctx.reasoning:
        body["reasoning_effort"] = ctx.reasoning
    for i in range(1, OPENAI_CALLS + 1):
        yield Call(f"chat completion {i}", "POST", "/v1beta/openai/chat/completions", body, api="openai",
                   bearer=True, session=n)
    streamed = {**body, "stream": True, "stream_options": {"include_usage": True}}
    for i in range(1, OPENAI_STREAM_CALLS + 1):
        yield Call(f"chat completion streamed {i}", "POST", "/v1beta/openai/chat/completions", streamed,
                   api="openai", bearer=True, stream=True, session=n)


def exp_v1(ctx):
    rng = ctx.rng("v1")
    n = ctx.nonce()
    system = f"[probe {n}] " + text(rng, BIG_WORDS)
    body = ctx.body(system, ["Say ok."])
    r = yield ctx.generate("v1 1", body, session=n, api="v1")
    if r.status == 400:  # v1 may not know systemInstruction or thinkingConfig: the same words in contents only
        body = {"contents": [{"role": "user", "parts": [{"text": system + "\n\nSay ok."}]}],
                "generationConfig": {"maxOutputTokens": MAX_OUTPUT}}
        for i in range(1, V1_CALLS + 1):
            yield ctx.generate(f"v1 contents only {i}", body, session=n, api="v1")
        return
    for i in range(2, V1_CALLS + 1):
        yield ctx.generate(f"v1 {i}", body, session=n, api="v1")


def exp_idle(ctx, gaps):
    rng = ctx.rng("idle")
    n = ctx.nonce()
    system = f"[probe {n}] " + text(rng, BIG_WORDS)
    turns = [text(rng, IDLE_STEP_WORDS)]
    yield ctx.generate("start", ctx.body(system, turns), session=n)
    for gap in gaps:
        yield Sleep(gap)
        turns.append(text(rng, IDLE_STEP_WORDS))
        yield ctx.generate(f"after {gap / 60:g} min idle", ctx.body(system, turns), session=n)


def exp_rerouted(ctx):
    """Once per run: a model id Google reroutes. The record keeps modelVersion and the full usage."""
    yield Call("model metadata", "GET", f"/v1beta/models/{ctx.model}", billed=False)  # 404 or not, go on
    n = ctx.nonce()
    system = f"[probe {n}] Reply with one word."
    r = yield ctx.generate("short call", ctx.body(system, ["Say ok."]), session=n)
    if r.refused and ctx.thinking:
        ctx.thinking = None
        yield ctx.generate("short call, no thinkingConfig", ctx.body(system, ["Say ok."]), session=n)


RUNS = {"preflight": exp_preflight, "growth": exp_growth, "stream": exp_stream, "bigstep": exp_bigstep,
        "order": exp_order, "minimum": exp_minimum, "short": exp_short, "explicit": exp_explicit,
        "openai": exp_openai, "v1": exp_v1}


# ---------------------------------------------------------------- HTTP

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: urllib would send the key header to wherever it points."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(_NoRedirect)


class Client:
    def __init__(self, base, key, retries, max_wait, timeout=180.0, say=print):
        self.base, self.key, self.retries, self.max_wait, self.timeout = base.rstrip("/"), key, retries, max_wait, timeout
        self.say = say

    def request(self, call: Call):
        """Send a call, retrying a rate limit, an overload or a dropped connection up to --retries times,
        waiting what the API asks (RetryInfo's retryDelay, or Retry-After), else 5, 10, 20, 40 s."""
        statuses = []
        for attempt in range(self.retries + 1):
            status, raw, secs, wait = self._once(call)
            if status not in RETRY_STATUSES or attempt == self.retries:
                return status, raw, secs, statuses
            statuses.append(status)
            wait = min(wait if wait is not None else 5.0 * 2 ** attempt, self.max_wait)
            self.say(f"      ({status}; retry {attempt + 1} of {self.retries} in {wait:.0f} s)")
            time.sleep(wait)
        return status, raw, secs, statuses

    def _once(self, call: Call):
        headers = {"content-type": "application/json"}
        if call.bearer:
            headers["authorization"] = "Bearer " + self.key
        else:
            headers["x-goog-api-key"] = self.key
        data = json.dumps(call.body).encode() if call.body is not None else None
        req = urllib.request.Request(self.base + call.path, data=data, headers=headers, method=call.method)
        t0, wait = time.time(), None
        try:
            with OPENER.open(req, timeout=self.timeout) as r:
                return r.status, r.read().decode(errors="replace"), time.time() - t0, None
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace") if e.fp else ""
            if 300 <= e.code < 400:
                raw = f"redirect to {e.headers.get('Location')!r} not followed (the key is never sent on)\n{raw}"
            m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', raw)
            after = e.headers.get("Retry-After") if e.headers else None
            if m:
                wait = float(m.group(1)) + 1
            elif after and after.strip().isdigit():
                wait = float(after)
            return e.code, raw, time.time() - t0, wait
        except Exception as e:  # noqa: BLE001 - a timeout or a dropped connection: recorded, maybe retried
            return 0, f"{type(e).__name__}: {e}", time.time() - t0, None


def parse(call: Call, status: int, raw: str):
    """(usage, extras, data) from a response body; usage is the raw usageMetadata or OpenAI usage."""
    if not 200 <= status < 300:
        return None, None, {}
    if call.stream:
        usages, n = [], 0
        for line in raw.splitlines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                chunk = json.loads(line[5:])
            except ValueError:
                continue
            n += 1
            u = chunk.get("usageMetadata") or chunk.get("usage")
            if u:
                usages.append(u)
        extras = {"chunks": n, "chunks_with_usage": len(usages)}
        if len({json.dumps(u, sort_keys=True) for u in usages}) > 1:
            extras["first_usage"] = usages[0]
        return (usages[-1] if usages else None), extras, {}
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return None, {"unparsed": raw}, {}  # the caller scrubs it before keeping 300 characters
    if not isinstance(data, dict):
        return None, None, {}
    usage = data.get("usageMetadata") if call.api != "openai" else data.get("usage")
    extras = {k: data[k] for k in ("modelVersion", "responseId", "name", "model", "displayName", "expireTime",
                                   "createTime", "version", "inputTokenLimit", "outputTokenLimit",
                                   "supportedGenerationMethods", "thinking") if k in data}
    cands = data.get("candidates") or data.get("choices") or []
    if cands and isinstance(cands[0], dict):
        extras["finish"] = cands[0].get("finishReason") or cands[0].get("finish_reason")
    return usage, extras or None, data


def prompt_tokens(usage) -> int | None:
    if not usage:
        return None
    return usage.get("promptTokenCount", usage.get("prompt_tokens"))


# ---------------------------------------------------------------- the run

class Runner:
    def __init__(self, record, client, pause, gap_scale, caps, dry=False, out=None, key=None):
        self.record, self.client, self.pause, self.gap_scale, self.caps = record, client, pause, gap_scale, caps or {}
        self.dry, self.out, self.key, self.seq, self.slept = dry, out, key, 0, 0.0
        self.spent: dict = {}
        self.session_end: dict = {}

    def say(self, msg):
        if not self.dry:
            print(scrub(msg, self.key), flush=True)

    def sleep(self, seconds):
        self.slept += seconds
        if not self.dry and seconds > 0:
            time.sleep(seconds)

    def send(self, call: Call, ctx: Ctx, exp: dict) -> Result:
        self.seq += 1
        est = est_tokens(call.body) if call.billed and call.body else 0
        if call.body and call.body.get("cachedContent"):
            est += ctx.cache_tokens
        row = {"seq": self.seq, "model": ctx.model, "experiment": exp["experiment"], "label": call.label,
               "session": call.session, "api": call.api, "method": call.method, "path": call.path,
               "stream": call.stream, "request": summarize(call.body), "sent_at": now_iso(), "t": round(time.time(), 2)}
        if row["request"]:
            row["request"]["est_prompt_tokens"] = est  # with the cachedContents entry's size, when one is used
        if call.session in self.session_end:
            row["gap_s"] = round(time.time() - self.session_end[call.session], 2)
        exp["calls"].append(row)
        if self.dry:
            row.update(status=200, usage=None)
            return Result(200, None, {"name": f"cachedContents/dry-{self.seq}"})
        cap, spent = self.caps.get(ctx.model), self.spent.get(ctx.model, 0)
        if cap and call.billed and spent + est > cap:
            row.update(status=None, skipped="budget cap reached (--max-prompt-tokens)")
            self.say(f"  {ctx.model} {exp['experiment']:9s} {call.label:44s} skipped: budget cap")
            return Result(0)
        status, raw, secs, retried = self.client.request(call)
        self.session_end[call.session] = time.time()
        usage, extras, data = parse(call, status, raw)
        raw = scrub(raw, self.key)  # before any truncation below: a cut could leave part of a key or number
        row.update(status=status, secs=round(secs, 2), retries=len(retried), retry_statuses=retried, usage=usage)
        if extras and "unparsed" in extras:
            extras["unparsed"] = scrub(extras["unparsed"], self.key)[:300]
        if extras:
            row["response"] = extras
        if not 200 <= status < 300:
            row["error"] = raw[:1000]
        if call.billed:
            self.spent[ctx.model] = spent + (prompt_tokens(usage) or (est if 200 <= status < 300 else 0))
        res = Result(status, usage, data)
        u = usage or {}
        self.say(f"  {ctx.model} {exp['experiment']:9s} {call.label:44s} {status}  prompt {prompt_tokens(u)}  cached "
                 f"{res.cached if u else None}" + (f"  ERROR {raw[:160]}" if row.get("error") else ""))
        return res

    def start(self, ctx, name):
        exp = {"model": ctx.model, "experiment": name, "status": "running", "started": now_iso(), "calls": []}
        self.record["experiments"].append(exp)
        return exp

    def skip(self, ctx, name, reason):
        exp = self.start(ctx, name)
        exp.update(status="skipped", error=reason, finished=now_iso())

    @staticmethod
    def finish(exp, error=None):
        calls = [c for c in exp["calls"] if c.get("status") is not None]
        ok = [c for c in calls if 200 <= (c["status"] or 0) < 300]
        if error:
            exp["status"], exp["error"] = "failed", error
        elif not exp["calls"]:
            exp["status"] = "ok"
        elif not ok:
            exp["status"] = "failed"
        else:
            exp["status"] = "ok" if len(ok) == len(exp["calls"]) else "partial"
        exp["finished"] = now_iso()

    def failed(self, ctx, exp, e):
        self.finish(exp, f"{type(e).__name__}: {e}")
        self.say(f"  {ctx.model} {exp['experiment']}: FAILED {type(e).__name__}: {e}")

    def drive(self, gen, ctx, exp):
        try:
            item, after_sleep = next(gen), False
            while True:
                if isinstance(item, Sleep):
                    self.sleep(item.seconds * self.gap_scale)
                    res, after_sleep = None, True
                else:
                    if not after_sleep and self.seq:
                        self.sleep(self.pause)
                    res, after_sleep = self.send(item, ctx, exp), False
                item = gen.send(res)
        except StopIteration:
            self.finish(exp)
        except Exception as e:  # noqa: BLE001 - one failed experiment is recorded; the rest go on
            self.failed(ctx, exp, e)
        self.save()

    def lockstep(self, triples):
        """Run one generator per model side by side, so every model's idle gaps pass together. A generator
        waiting on a Sleep keeps it until no other generator has a call to send."""
        live = []
        for gen, ctx, exp in triples:
            try:
                live.append({"gen": gen, "ctx": ctx, "exp": exp, "item": next(gen)})
            except StopIteration:
                self.finish(exp)
            except Exception as e:  # noqa: BLE001
                self.failed(ctx, exp, e)
        while live:
            ready = [x for x in live if isinstance(x["item"], Call)]
            if ready:
                for x in ready:
                    if self.seq:
                        self.sleep(self.pause)
                    x["res"] = self.send(x["item"], x["ctx"], x["exp"])
            else:
                self.sleep(max(x["item"].seconds for x in live) * self.gap_scale)
                ready = list(live)
                for x in ready:
                    x["res"] = None
            for x in ready:
                try:
                    x["item"] = x["gen"].send(x.pop("res"))
                except StopIteration:
                    self.finish(x["exp"])
                    live.remove(x)
                except Exception as e:  # noqa: BLE001
                    self.failed(x["ctx"], x["exp"], e)
                    live.remove(x)
            self.save()

    def save(self):
        if self.dry or not self.out:
            return
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(scrub(self.record, self.key), indent=1))
        os.replace(tmp, self.out)


def run_all(runner, models, selected, mode, seed, thinking, reasoning, ctxs=None):
    ctxs = [] if ctxs is None else ctxs  # the caller's list, so it holds every model's caches if interrupted
    for model in models:
        ctx = Ctx(model, seed, thinking, reasoning)
        ctxs.append(ctx)
        runner.drive(exp_preflight(ctx), ctx, runner.start(ctx, "preflight"))
        if not ctx.available:
            runner.say(f"  {model}: skipped, {ctx.reason}")
            for name in selected:
                if name not in PER_RUN:
                    runner.skip(ctx, name, ctx.reason)
            continue
        if not ctx.multiturn:
            runner.say(f"  {model}: {ctx.multiturn_error}; skipping {', '.join(MULTI_TURN)}")
        for name in selected:
            if name in MULTI_TURN and not ctx.multiturn:
                runner.skip(ctx, name, ctx.multiturn_error)
            elif name != "idle" and name not in PER_RUN:
                runner.drive(RUNS[name](ctx), ctx, runner.start(ctx, name))
    if "rerouted" in selected:  # its own context: no preflight, no caches
        ctx = Ctx(REROUTED_MODEL, seed, thinking_ladder(thinking)[0], reasoning)
        runner.drive(exp_rerouted(ctx), ctx, runner.start(ctx, "rerouted"))
    if "idle" in selected:
        live = [c for c in ctxs if c.available and c.multiturn]
        runner.lockstep([(exp_idle(c, IDLE_GAPS[mode]), c, runner.start(c, "idle")) for c in live])
    return ctxs


def plan(mode, models, selected=EXPERIMENTS, seed=7, pause=2.0, gap_scale=1.0):
    """The run's requests and estimated tokens, from the same generators the run uses (no reads assumed,
    so the minimum experiment's early stop never comes: an upper bound)."""
    record = {"experiments": []}
    runner = Runner(record, None, pause, gap_scale, None, dry=True)
    run_all(runner, models, selected, mode, seed, "low", "low")
    per = {}
    for exp in record["experiments"]:
        m = per.setdefault(exp["model"], {})
        e = m.setdefault(exp["experiment"], {"requests": 0, "billed": 0, "prompt_tokens": 0})
        for c in exp["calls"]:
            e["requests"] += 1
            if c["method"] == "POST" and not c["path"].endswith("/cachedContents"):
                e["billed"] += 1  # a call that can return output
            if c["method"] == "POST":
                e["prompt_tokens"] += (c["request"] or {}).get("est_prompt_tokens", 0)
    return per, runner.seq, runner.slept


def model_caps(per, override=None):
    """Each model's own stop, so that one model tokenizing above the estimate cannot starve the others.
    At least 1,000 tokens, since a tiny call's template tokens are not in the estimate."""
    return {m: override or max(1000, round(CAP_FACTOR * sum(e["prompt_tokens"] for e in exps.values())))
            for m, exps in per.items()}


def estimate_text(mode, models, selected, pause, gap_scale, seed, override=None):
    per, n, slept = plan(mode, models, selected, seed, pause, gap_scale)
    caps = model_caps(per, override)
    lines = [f"Plan: {mode} run, models {', '.join(models)}, experiments {', '.join(selected)}", "",
             f"  {'model':24s} {'requests':>8s} {'prompt tokens (est.)':>21s} {'output (max)':>13s} "
             f"{'USD, all uncached':>18s} {'stops at':>10s}"]
    total_tokens, total_usd = 0, 0.0
    for model, exps in per.items():
        req = sum(e["requests"] for e in exps.values())
        toks = sum(e["prompt_tokens"] for e in exps.values())
        out = sum(e["billed"] for e in exps.values()) * MAX_OUTPUT
        pin, _, pout = PRICES.get(model, UNKNOWN_PRICE)
        usd = toks / 1e6 * pin + out / 1e6 * pout
        total_tokens, total_usd = total_tokens + toks, total_usd + usd
        lines.append(f"  {model:24s} {req:8d} {toks:21,d} {out:13,d} {usd:18.2f} {caps[model]:10,d}"
                     + ("  (price unknown: the highest assumed)" if model not in PRICES else ""))
    minutes = (n * SECS_PER_REQUEST + slept) / 60  # slept: the pauses and the deliberate gaps
    lines += [f"  {'total':24s} {n:8d} {total_tokens:21,d} {'':13s} {total_usd:18.2f}", "",
              f"About {minutes:.0f} minutes ({slept / 60:.0f} of them pauses and deliberate gaps). The cost is an upper "
              "bound: it prices every prompt token as uncached, and cache reads are billed at about a tenth. "
              "Prices: Google's pricing page, Standard paid tier, as read on 2026-11-30 (README.md).",
              "Each model stops sending once its own prompt tokens reach the 'stops at' figure (--max-prompt-tokens)."]
    return "\n".join(lines), total_tokens, caps


# ---------------------------------------------------------------- the summary

def calls_of(record, model, experiment):
    for exp in record["experiments"]:
        if exp["model"] == model and exp["experiment"] == experiment:
            return exp, [c for c in exp["calls"] if c.get("status") and 200 <= c["status"] < 300 and c.get("usage")]
    return None, []


def read_of(c) -> int:
    u = c.get("usage") or {}
    if "cachedContentTokenCount" in u:
        return u["cachedContentTokenCount"] or 0
    return (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


# 1: no rounding. Blocks of 2 x FIT_TOLERANCE or less cannot be told from no rounding (a tail shifted by up to
# the tolerance makes them fit exact reads), so the smallest block tried is 256.
FIT_BLOCKS = (1, 256, 512, 1024, 2048, 4096, 8192)
FIT_TOLERANCE = 64       # tokens: reads on 2026-11-24 sat ~20 under a multiple of 4,096
FIT_TAILS = range(16, 4097, 16)
FIT_SHARE = 2 / 3        # a fit must explain at least this share of the reads; the rest are listed as outliers
FIT_MIN_READS = 6        # fewer distinct reads than this that fit: "too few reads", the best fit only as tentative
FIT_TAIL_MARGIN = 2      # a tail must explain this many more distinct reads than the best fit without one
FIT_SIDE_MIN = 2         # a threshold side with fewer distinct reads than this makes the bracket tentative


def _round(x, b):
    return x if b == 1 else (x // b) * b


def _blocks_text(blocks):
    sizes = [b for b in blocks if b > 1]
    if not sizes:
        return ""
    text = f", rounded down to blocks of {' or '.join(str(b) for b in sizes)} tokens"
    if len(sizes) > 1:
        text += " (these reads cannot tell those sizes apart)"
    if 1 in blocks:
        text = ", not rounded or" + text[1:]
    return text


def fit_reads(steps):
    """What the reads of consecutive requests show, fitted rather than assumed. steps: dicts with 'previous
    prompt', 'added' (this prompt minus the previous one) and 'read'. Models tried, simplest first on a tie:
    read = previous prompt, rounded down to blocks of b (b = 1: not rounded); and read = previous prompt less a
    fixed tail T, then rounded, for additions under a threshold (Google documents T = 2,050 for Gemini 4).

    Repeats of one request with the same read count once, so that they cannot outvote reads after different
    prompts. The fit that explains the most distinct reads wins; the reads it does not explain are listed as
    outliers, not fatal. A tail is only reported when the reads it is reported for come after at least two
    different previous prompts. Block sizes that fit equally well are all named. Fewer than FIT_MIN_READS
    distinct reads that fit give "too few", with the best fit only as tentative. Reads of 0 are not fitted
    (a 0 can be a routing miss); they are counted."""
    raw = [x for x in steps if x.get("previous prompt") and x.get("added") is not None and x["read"] > 0]
    zeros = sum(1 for x in steps if x.get("previous prompt") and x["read"] == 0)
    groups = {}
    for x in raw:
        groups.setdefault((x["previous prompt"], x["added"], x["read"]), []).append(x)
    data = [dict(g[0], repeats=len(g)) for g in groups.values()]
    base = {"reads fitted": len(raw), "distinct reads": len(data), "reads of 0 (not fitted)": zeros}
    if not data:
        return {**base, "pattern": "no reads", "text": "no reads"}
    if len({x["previous prompt"] for x in data}) < 2:
        return {**base, "pattern": "too few",
                "text": f"{len(raw)} reads, all after the same previous prompt ({data[0]['previous prompt']}): too few "
                        "to tell the rounding or a tail"}
    cands = []  # (explained, no tail, block, fit)
    for b in FIT_BLOCKS:
        full = [abs(x["read"] - _round(x["previous prompt"], b)) <= FIT_TOLERANCE for x in data]
        ok = [i for i, f in enumerate(full) if f]
        cands.append((len(ok), 1, b, {"block": b, "tail": 0, "explained": ok, "tail steps": [], "whole steps": ok,
                                      "either": []}))
        top = None  # this block size's best tail fit, with every tail that does as well
        for t in FIT_TAILS:
            tl = [abs(x["read"] - _round(x["previous prompt"] - t, b)) <= FIT_TOLERANCE for x in data]
            both = [i for i in range(len(data)) if full[i] and tl[i]]
            tail_only = sorted((data[i]["added"], i) for i in range(len(data)) if tl[i] and not full[i])
            full_only = sorted((data[i]["added"], i) for i in range(len(data)) if full[i] and not tl[i])
            tail_adds = [a for a, _ in tail_only]
            full_adds = [a for a, _ in full_only]
            prompts_upto, seen = [0], set()  # distinct previous prompts among the first k tail reads
            for _, i in tail_only:
                seen.add(data[i]["previous prompt"])
                prompts_upto.append(len(seen))
            best_here = None
            for theta in sorted(set(tail_adds + full_adds)) + [float("inf")]:
                k = bisect.bisect_left(tail_adds, theta)
                if prompts_upto[k] < 2:
                    continue  # the tail this threshold would report rests on one prompt
                j = bisect.bisect_left(full_adds, theta)
                n = len(both) + k + (len(full_adds) - j)
                if best_here is None or n > best_here[0]:
                    best_here = (n, k, j)
            if best_here is None:
                continue
            n, k, j = best_here
            if top is None or n > top[0]:
                tails = [i for _, i in tail_only[:k]]
                wholes = [i for _, i in full_only[j:]]
                top = (n, {"block": b, "tail": t, "tail values": [t], "explained": both + tails + wholes,
                           "tail steps": tails, "whole steps": wholes, "either": both})
            elif n == top[0]:
                top[1]["tail values"].append(t)
        if top:
            cands.append((top[0], 0, b, top[1]))
    # A tail must earn its place: it is only reported if it explains FIT_TAIL_MARGIN more distinct reads than the
    # best fit without one, so that a stray read or two cannot outvote repeats that agree (counted once).
    no_tail = max(c[0] for c in cands if c[1] == 1)
    cands = [c for c in cands if c[1] == 1 or c[0] >= no_tail + FIT_TAIL_MARGIN]
    best_key = max((c[0], c[1]) for c in cands)  # most explained; then no tail
    tied = [c for c in cands if (c[0], c[1]) == best_key]
    blocks = sorted(c[2] for c in tied)
    fit = max(tied, key=lambda c: c[2])[3]  # the largest tied block is used to tag steps; all of them are named
    explained = set(fit["explained"])
    out = dict(base, block=fit["block"], explained=len(explained))
    if len(blocks) > 1:
        out["blocks that fit equally"] = blocks
    out["outliers"] = [{"label": data[i].get("label"), "experiment": data[i].get("experiment"),
                        "previous prompt": data[i]["previous prompt"], "added": data[i]["added"], "read": data[i]["read"],
                        "repeats": data[i]["repeats"]} for i in range(len(data)) if i not in explained]
    note = f" ({len(explained)} of {len(data)} distinct reads fit"
    if len(data) < len(raw):
        note += f"; repeats of one request count once, {len(raw)} reads in all"
    note += ("; outliers: " + "; ".join(f"{o['experiment'] or ''} {o['label']} read {o['read']} after {o['previous prompt']}"
                                       f" (+{o['added']})" + (f" x{o['repeats']}" if o["repeats"] > 1 else "")
                                       for o in out["outliers"]) if out["outliers"] else "")
    note += f"; {zeros} reads of 0 not fitted)" if zeros else ")"
    if len(explained) < FIT_SHARE * len(data):
        shortfalls = sorted(x["previous prompt"] - x["read"] for x in data)
        out.update(pattern="other", shortfalls=shortfalls,
                   text=f"no simple fit: reads fall short of the previous prompt by {shortfalls[0]} to {shortfalls[-1]} "
                        f"tokens{note}")
        return out
    rounding = _blocks_text(blocks)
    if not fit["tail"]:
        out["pattern"] = "whole" if blocks == [1] else "blocks"
        out["text"] = ("each read is the whole previous prompt" if blocks == [1] else
                       f"each read is the previous prompt{rounding}") + f", within {FIT_TOLERANCE} tokens" + note
    else:
        tail_steps = [data[i] for i in fit["tail steps"]]
        whole_steps = [data[i] for i in fit["whole steps"]]
        if fit["block"] == 1:
            tail = round(statistics.median(x["previous prompt"] - x["read"] for x in tail_steps))
            tail_text = f"a fixed ~{tail} tokens"
            out["tail"] = tail
        else:
            lo_t, hi_t = min(fit["tail values"]), max(fit["tail values"])
            tail_text = f"a fixed tail of {lo_t} to {hi_t} tokens"
            out["tail range"] = [lo_t, hi_t]
        lo = max(x["added"] for x in tail_steps)
        bigger = [x["added"] for x in whole_steps if x["added"] > lo]
        out["pattern"] = "fixed tail" if fit["block"] == 1 else "fixed tail, then blocks"
        out["largest addition with the tail"] = lo
        out["reads with the tail"] = len(tail_steps)
        out["reads that fit either way"] = len(fit["either"])
        text = (f"after additions of {min(x['added'] for x in tail_steps)} to {lo} tokens, reads are the previous prompt "
                f"less {tail_text}{rounding} ({len(tail_steps)} distinct reads)")
        if bigger:
            out["threshold between"] = [lo, min(bigger)]
            out["reads whole above it"] = len(bigger)
            text += (f"; after additions of {min(bigger)} or more, the whole previous prompt{rounding} ({len(bigger)} "
                     f"distinct reads): the threshold is between {lo} and {min(bigger)} tokens added")
            thin = [side for side, n in (("below", len(tail_steps)), ("above", len(bigger))) if n < FIT_SIDE_MIN]
            if thin:  # one read on a side: a single routing miss there would move the bracket
                out["threshold tentative"] = True
                text += f" (tentative: one distinct read {' and '.join(thin)} it)"
        else:
            text += "; no larger addition was seen to read the whole previous prompt"
        if fit["either"]:
            text += f"; {len(fit['either'])} reads fit either way"
        out["text"] = text + note
        out["fit"] = {"block": fit["block"], "tail": out.get("tail") or round(statistics.median(fit["tail values"])),
                      "threshold": min(bigger) if bigger else None, "largest with tail": lo}
    if len(explained) < FIT_MIN_READS:
        out["tentative"] = {"pattern": out["pattern"], "text": out["text"]}
        out["pattern"] = "too few"
        out["text"] = (f"too few reads to state a rule: only {len(explained)} distinct reads fit; the best fit would be: "
                       + out["text"])
        out.pop("fit", None)
    return out


def describe_steps(steps, pooled):
    """One experiment's reads, read against the model's pooled fit."""
    data = [x for x in steps if x.get("previous prompt") and x.get("added") is not None]
    if not data:
        return "no reads after a previous prompt"
    b = pooled.get("block") or 1
    fit = pooled.get("fit")
    tags = []
    for x in data:
        whole = abs(x["read"] - _round(x["previous prompt"], b)) <= FIT_TOLERANCE
        tail = bool(fit) and abs(x["read"] - _round(x["previous prompt"] - fit["tail"], b)) <= FIT_TOLERANCE
        tag = "read 0" if x["read"] == 0 else "either" if whole and tail else "tail" if tail else \
            "whole" if whole else "outlier"
        tags.append(f"+{x['added']}: {tag}")
    head = f"against the pooled fit ({pooled.get('pattern')}"
    if fit:
        head += f", tail {fit['tail']}"
    head += f", blocks {b})" if b > 1 else ")"
    return head + ": " + ", ".join(tags)


def session_steps(calls):
    """Consecutive successful calls of one session, as steps with what each added and read."""
    out, prev = [], {}
    for c in calls:
        p = prompt_tokens(c["usage"])
        last = prev.get(c["session"])
        out.append({"label": c["label"], "prompt": p, "read": read_of(c), "previous prompt": last,
                    "added": (p - last) if (p is not None and last is not None) else None,
                    "cachedContentTokenCount present": "cachedContentTokenCount" in c["usage"]})
        prev[c["session"]] = p
    return out


def analyse(record):
    out = {}
    for model in record["models"]:
        s = out[model] = {}
        pre = record.get("preflight", {}).get(model, {})
        if pre and not pre.get("multiturn", True):
            s["multi-turn"] = pre.get("multiturn_error")
        fields = sorted({k for e in record["experiments"] if e["model"] == model for c in e["calls"]
                         for k in (c.get("usage") or {})})
        s["usage fields seen"] = fields
        pooled, rows = [], {}
        for name in ("growth", "stream", "bigstep", "short", "idle"):
            _, cs = calls_of(record, model, name)
            rows[name] = session_steps(cs)
            pooled += [dict(r, experiment=name) for r in rows[name] if r["previous prompt"] is not None]
        fit = s["read pattern (growth, stream, bigstep, short, idle)"] = fit_reads(pooled)
        for name in ("growth", "stream", "bigstep"):
            if rows[name]:
                s[name] = {"turns": rows[name], "reads": describe_steps(rows[name], fit)}
        if rows.get("growth") and rows.get("stream"):
            g = {r["label"]: r["read"] for r in rows["growth"]}
            diffs = [f"{r['label']}: {g.get(r['label'])} vs {r['read']} streamed" for r in rows["stream"]
                     if r["label"] in g and g[r["label"]] != r["read"]]
            s["stream"]["same as not streamed"] = "yes, turn for turn" if not diffs else "no: " + "; ".join(diffs)
        _, cs = calls_of(record, model, "order")
        if cs:
            reads = {c["label"]: read_of(c) for c in cs}
            tools = [v for k, v in reads.items() if k.startswith("tools changed")]
            system = [v for k, v in reads.items() if k.startswith("systemInstruction changed")]
            full = max(reads.values())
            req = cs[0].get("request") or {}
            o = {"reads": reads, "largest read": full, "read with only the tools changed (best of 2)": max(tools, default=None),
                 "read with only the systemInstruction changed (best of 2)": max(system, default=None),
                 "systemInstruction est. tokens": (req.get("systemInstruction") or {}).get("est_tokens"),
                 "tools est. tokens": (req.get("tools") or {}).get("est_tokens"),
                 "contents": "not placed: the contents are under one block, so where they sit is not tested"}
            small = 0.15 * full
            t, sy = max(tools, default=None), max(system, default=None)
            if not full or t is None or sy is None:
                o["order"] = "inconclusive: nothing read, or a changed request failed"
            elif sy <= small < t:
                o["order"] = "systemInstruction before tools"
            elif t <= small < sy:
                o["order"] = "tools before systemInstruction"
            else:
                o["order"] = "inconclusive: both changes read about the same"
            s["order"] = o
        allreads = [(read_of(c), prompt_tokens(c["usage"]), e["experiment"]) for e in record["experiments"]
                    if e["model"] == model for c in e["calls"] if c.get("usage") and c["method"] == "POST"
                    and "cachedContents" not in c["path"] and (c.get("request") or {}).get("cachedContent") is None]
        _, cs = calls_of(record, model, "minimum")
        sizes = {}
        for c in cs:
            sizes.setdefault(c["session"], []).append(c)
        m = {"prefixes": []}
        for v in sizes.values():
            first = [c for c in v if c["label"].endswith("try 1")]
            m["prefixes"].append({"prefix": prompt_tokens(first[0]["usage"]) if first else None,
                                  "reads": [read_of(c) for c in v if not c["label"].endswith("try 1")]})
        read_ = [x for x in m["prefixes"] if x["prefix"] and any(x["reads"])]
        never = [x["prefix"] for x in m["prefixes"] if x["prefix"] and len(x["reads"]) >= MINIMUM_EXTENSIONS
                 and not any(x["reads"])]
        if read_:
            m["smallest prefix read"] = min(x["prefix"] for x in read_)
        if never:
            m["largest prefix never read"] = max(never)
        hits = [x for x in allreads if x[0] > 0]
        if hits:
            r, p, e = min(hits)
            m["smallest read anywhere"] = {"read": r, "prompt": p, "experiment": e}
        s["minimum"] = m
        if rows.get("short"):
            reads = [r["read"] for r in rows["short"]]
            later = reads[1:]
            best = max(reads)
            s["short"] = {"reads": reads, "gaps_s": [c.get("gap_s") for c in calls_of(record, model, "short")[1]][1:],
                          "repeats that read nothing": sum(1 for r in later if r == 0),
                          "repeats that read part": sum(1 for r in later if 0 < r < best - 64),
                          "repeats that read the most seen": sum(1 for r in later if r >= best - 64 and r > 0),
                          "of": len(later),
                          "note": "one sample per gap: a 0 at 1 s may be a cache not yet written, not a miss"}
        _, cs = calls_of(record, model, "idle")
        if cs:
            idle = [{"label": c["label"], "gap_s": c.get("gap_s"), "prompt": prompt_tokens(c["usage"]),
                     "read": read_of(c)} for c in cs]
            gaps = [x for x in idle if x["gap_s"] is not None]
            zero = [x["gap_s"] for x in gaps if x["read"] == 0]
            read_gaps = [x["gap_s"] for x in gaps if x["read"] > 0]
            v = {"turns": idle, "longest gap that read": max(read_gaps, default=None),
                 "shortest gap that read 0": min(zero, default=None),
                 "note": "one sample per gap"}
            if zero and read_gaps and min(zero) < max(read_gaps):
                v["note"] += (f"; the 0 after {min(zero)} s came before a read after {max(read_gaps)} s, so that 0 "
                              "was not expiry (a routing miss, most likely)")
            s["idle"] = v
        exp, cs = calls_of(record, model, "explicit")
        if exp:
            x = {"status": exp["status"]}
            if exp.get("error"):
                x["error"] = exp["error"]
            for c in cs:
                if c["method"] == "GET":
                    x["cache size (GET usageMetadata)"] = c["usage"]
            gen = [c for c in cs if (c.get("request") or {}).get("cachedContent")]
            x["calls"] = [{"promptTokenCount": c["usage"].get("promptTokenCount"),
                           "cachedContentTokenCount": c["usage"].get("cachedContentTokenCount"),
                           "new contents est. tokens": c["request"]["contents"]["est_tokens"]} for c in gen]
            if gen:
                u, new = gen[0]["usage"], gen[0]["request"]["contents"]["est_tokens"]
                p, c_ = u.get("promptTokenCount") or 0, u.get("cachedContentTokenCount")
                if c_ is None:
                    x["promptTokenCount includes the cache"] = "unknown: no cachedContentTokenCount"
                else:
                    x["promptTokenCount includes the cache"] = "yes" if p >= c_ + 0.3 * new else "no"
            s["explicit"] = x
        exp, cs = calls_of(record, model, "openai")
        if exp:
            s["openai"] = {"status": exp["status"], "usages": [c["usage"] for c in cs],
                           "reports prompt_tokens_details.cached_tokens":
                               any("cached_tokens" in (c["usage"].get("prompt_tokens_details") or {}) for c in cs)}
        exp, _ = calls_of(record, model, "v1")
        if exp:
            s["v1"] = [{"label": c["label"], "status": c.get("status"), "prompt": prompt_tokens(c.get("usage")),
                        "read": read_of(c) if c.get("usage") else None,
                        "error": (c.get("error") or "")[:200] or None} for c in exp["calls"]]
        s["experiment status"] = {e["experiment"]: e["status"] for e in record["experiments"] if e["model"] == model}
    return out


def analyse_rerouted(record):
    exp = next((e for e in record["experiments"] if e["experiment"] == "rerouted"), None)
    if not exp:
        return None
    meta = next((c for c in exp["calls"] if c["method"] == "GET"), None)
    gen = [c for c in exp["calls"] if c["method"] == "POST"]
    last = gen[-1] if gen else {}
    version = (last.get("response") or {}).get("modelVersion")
    out = {"requested": exp["model"], "status": exp["status"], "error": exp.get("error"),
           "metadata status": meta.get("status") if meta else None,
           "metadata": {k: v for k, v in ((meta or {}).get("response") or {}).items()
                        if k in ("name", "version", "displayName")},
           "generate status": last.get("status"), "modelVersion": version, "usage": last.get("usage"),
           "error body": (last.get("error") or "")[:300] or None}
    if version:
        out["names the serving model"] = "no: it echoes the requested id" if version == exp["model"] else \
            f"yes: {version}"
    return out


def observed_cost(record):
    tot = {}
    for e in record["experiments"]:
        pin, pc, pout = PRICES.get(e["model"], UNKNOWN_PRICE)
        t = tot.setdefault(e["model"], {"prompt": 0, "cached": 0, "output": 0, "usd": 0.0})
        for c in e["calls"]:
            u = c.get("usage") or {}
            if not u or c["method"] != "POST":
                continue
            p, r = prompt_tokens(u) or u.get("totalTokenCount", 0), read_of(c)  # a created cache: its size
            o = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0) + (u.get("completion_tokens") or 0)
            t["prompt"], t["cached"], t["output"] = t["prompt"] + p, t["cached"] + r, t["output"] + o
            t["usd"] += (p - r) / 1e6 * pin + r / 1e6 * pc + o / 1e6 * pout
    for t in tot.values():
        t["usd"] = round(t["usd"], 4)
    return tot


def _table(rows):
    lines = ["", "| turn | prompt | added | read | previous prompt |", "|---|---|---|---|---|"]
    return lines + [f"| {r['label']} | {r['prompt']} | {r['added'] if r['added'] is not None else '-'} | {r['read']} | "
                    f"{r['previous prompt'] or '-'} |" for r in rows]


def summary_md(record):
    lines = [f"# Gemini cache probe, {record['mode']} run, {record['started'][:10]}", "",
             f"Models: {', '.join(record['models'])}. Base: `{record['base']}`. Started {record['started']}, "
             f"finished {record.get('finished')}" + (" (interrupted)" if record.get("interrupted") else "")
             + f". Raw record: `{record.get('file')}`.", ""]
    for model, t in record.get("cost", {}).items():
        if not record["preflight"].get(model, {}).get("available", True):
            lines.append(f"- {model}: not run ({record['preflight'][model]['reason']}).")
            continue
        lines.append(f"- {model}: {t['prompt']:,} prompt tokens ({t['cached']:,} read from cache), {t['output']:,} "
                     f"output, about ${t['usd']:.3f} at the probe's prices.")
    for model, s in record.get("summary", {}).items():
        lines += ["", f"## {model}", "", "Experiments: " + ", ".join(f"{k} {v}" for k, v in s["experiment status"].items()),
                  f"Usage fields seen: {', '.join(s['usage fields seen']) or 'none'}."]
        if "multi-turn" in s:
            lines.append(f"Multi-turn: {s['multi-turn']}; growth, stream, bigstep and idle were skipped.")
        lines += ["", f"**Reads, all sessions:** {s['read pattern (growth, stream, bigstep, short, idle)']['text']}."]
        for name in ("growth", "stream", "bigstep"):
            if name in s:
                lines += ["", f"**{name}:** {s[name]['reads']}."
                          + (f" Same as not streamed: {s[name]['same as not streamed']}." if "same as not streamed" in s[name] else "")]
                lines += _table(s[name]["turns"])
        if "order" in s:
            o = s["order"]
            lines += ["", f"**order:** {o['order']}. Largest read {o['largest read']}; only tools changed: "
                          f"{o['read with only the tools changed (best of 2)']}; only systemInstruction changed: "
                          f"{o['read with only the systemInstruction changed (best of 2)']} (systemInstruction "
                          f"~{o['systemInstruction est. tokens']} tokens, tools ~{o['tools est. tokens']}). Contents: "
                          f"{o['contents']}. Reads: {o['reads']}."]
        m = s.get("minimum", {})
        sm = m.get("smallest read anywhere")
        lines += ["", "**minimum:** "
                  + (f"smallest prefix read: {m['smallest prefix read']}" if "smallest prefix read" in m else "no prefix read")
                  + (f"; largest never read: {m['largest prefix never read']}" if "largest prefix never read" in m else "")
                  + (f"; smallest read anywhere: {sm['read']} (prompt {sm['prompt']}, {sm['experiment']})" if sm else "")
                  + ". Prefixes: " + "; ".join(f"{t['prefix']}: {t['reads']}" for t in m.get("prefixes", []))]
        if "short" in s:
            x = s["short"]
            lines += ["", f"**short gaps:** of {x['of']} repeats, {x['repeats that read nothing']} read nothing and "
                          f"{x['repeats that read part']} read part. Reads {x['reads']}, gaps {x['gaps_s']} s ({x['note']})."]
        if "idle" in s:
            v = s["idle"]
            lines += ["", "**idle:** " + "; ".join(f"{r['label']} (gap {r['gap_s']} s): read {r['read']} of {r['prompt']}"
                                                  for r in v["turns"]) + f". ({v['note']}.)"]
        if "explicit" in s:
            x = s["explicit"]
            lines += ["", f"**explicit:** {x['status']}" + (f" ({x['error']})" if x.get("error") else "")
                      + (f". promptTokenCount includes the cache: {x['promptTokenCount includes the cache']}"
                         if "promptTokenCount includes the cache" in x else "")
                      + f". Calls: {x['calls']}. Cache: {x.get('cache size (GET usageMetadata)')}."]
        if "openai" in s:
            x = s["openai"]
            lines += ["", f"**OpenAI-compatible:** {x['status']}; reports prompt_tokens_details.cached_tokens: "
                          f"{'yes' if x['reports prompt_tokens_details.cached_tokens'] else 'no'}. Usage: "
                          + "; ".join(json.dumps(u) for u in x["usages"])]
        if "v1" in s:
            lines += ["", "**v1:** " + "; ".join(f"{r['label']} {r['status']}, read {r['read']} of {r['prompt']}"
                                                 + (f" ({r['error'][:120]})" if r["error"] else "") for r in s["v1"])]
    r = record.get("rerouted")
    if r:
        lines += ["", f"## Rerouted model id: {r['requested']}", "",
                  f"{r['status']}. Metadata: {r['metadata status']} {r['metadata'] or ''}. generateContent: "
                  f"{r['generate status']}, modelVersion {r['modelVersion']!r}"
                  + (f" ({r['names the serving model']})" if r.get("names the serving model") else "")
                  + f". Usage: {json.dumps(r['usage'])}." + (f" Error: {r['error body']}" if r["error body"] else "")]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--quick", action="store_true", help="every experiment; idle gap of 1 minute only")
    which.add_argument("--full", action="store_true", help="every experiment; idle gaps of 1, 3, 5, 10, 20 minutes")
    p.add_argument("--yes", action="store_true", help="send the requests (without it: print the plan and stop)")
    p.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma-separated model ids")
    p.add_argument("--only", help=f"comma-separated subset of {','.join(EXPERIMENTS)}")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--base", default=BASE, help="API base URL (a local fake, for the tests)")
    p.add_argument("--pause", type=float, default=2.0, help="seconds between requests (6 on the free tier)")
    p.add_argument("--retries", type=int, default=4, help="retries of a 429, 5xx or dropped connection")
    p.add_argument("--max-wait", type=float, default=60.0, help="longest wait before a retry, seconds")
    p.add_argument("--gap-scale", type=float, default=1.0, help="multiplies the short and idle gaps (tests: 0)")
    p.add_argument("--thinking-level", default="LOW",
                   help="thinkingConfig.thinkingLevel (REST enum; lower case, then none, are tried if refused); "
                        "'none' sends none")
    p.add_argument("--reasoning-effort", default="low", help="OpenAI-compatible reasoning_effort; 'none' sends none")
    p.add_argument("--max-prompt-tokens", type=int, help="per model: stop once this many prompt tokens are spent "
                                                         f"(default: {CAP_FACTOR} x that model's estimate)")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    mode = "full" if a.full else "quick"
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    selected = [x.strip() for x in (a.only or ",".join(EXPERIMENTS)).split(",") if x.strip()]
    unknown = [x for x in selected if x not in EXPERIMENTS]
    if unknown or not models:
        p.error(f"unknown experiments {unknown}; choose from {', '.join(EXPERIMENTS)}" if unknown else "no models")
    thinking = None if a.thinking_level == "none" else a.thinking_level
    reasoning = None if a.reasoning_effort == "none" else a.reasoning_effort

    report, est_total, caps = estimate_text(mode, models, selected, a.pause, a.gap_scale, a.seed, a.max_prompt_tokens)
    print(report, flush=True)
    if not a.yes:
        print("\nNothing sent. Run again with --yes to send these requests.")
        return 0
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY is not set.", file=sys.stderr)
        return 1
    problem = key_problem(key)
    if problem:
        print(f"GEMINI_API_KEY does not look like an API key ({problem}). Nothing was sent.", file=sys.stderr)
        return 1

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out = out_dir / f"{stamp}-{mode}.json"
    record = {"probe": "experiments/gemini/probe.py", "record_version": 2, "issue": 170, "mode": mode,
              "started": now_iso(), "finished": None, "file": out.name, "models": models, "base": a.base,
              "args": {"experiments": selected, "idle_gaps_s": list(IDLE_GAPS[mode]), "pause": a.pause,
                       "retries": a.retries, "max_wait": a.max_wait, "gap_scale": a.gap_scale,
                       "thinking_level": thinking, "reasoning_effort": reasoning,
                       "max_prompt_tokens_per_model": caps, "seed": a.seed, "max_output_tokens": MAX_OUTPUT,
                       "tokens_per_word": TOKENS_PER_WORD},
              "prices_usd_per_1m": {m: PRICES.get(m, UNKNOWN_PRICE) for m in models},
              "estimate": {"prompt_tokens": est_total}, "preflight": {}, "experiments": []}
    runner = Runner(record, None, a.pause, a.gap_scale, caps, out=out, key=key)
    client = runner.client = Client(a.base, key, a.retries, a.max_wait, say=runner.say)
    runner.say(f"\nWriting {out}")
    ctxs, code = [], 0
    try:
        run_all(runner, models, selected, mode, a.seed, thinking, reasoning, ctxs)
    except KeyboardInterrupt:
        record["interrupted"], code = True, 130
        for exp in record["experiments"]:
            if exp["status"] == "running":
                exp.update(status="interrupted", finished=now_iso())
        runner.say("Interrupted: writing what was measured.")
    finally:
        for ctx in ctxs:
            for name in list(ctx.caches):  # a cache left behind is billed by the hour
                status, _, _, _ = client.request(Call("delete leftover cache", "DELETE", f"/v1beta/{name}",
                                                      billed=False))
                if 200 <= status < 300:
                    ctx.caches.remove(name)
                runner.say(f"  deleted leftover {name}: {status}")
        for ctx in ctxs:
            record["preflight"][ctx.model] = {"available": ctx.available, "reason": ctx.reason,
                                              "thinking_level": ctx.thinking, "reasoning_effort": ctx.reasoning,
                                              "multiturn": ctx.multiturn, "multiturn_error": ctx.multiturn_error,
                                              "caches_left": list(ctx.caches),
                                              "model": {k: (ctx.info or {}).get(k) for k in (
                                                  "name", "version", "displayName", "inputTokenLimit",
                                                  "outputTokenLimit", "supportedGenerationMethods", "thinking")
                                                  if k in (ctx.info or {})}}
        record["finished"] = now_iso()
        md = None
        try:
            record["cost"] = observed_cost(record)
            record["summary"] = analyse(record)
            record["rerouted"] = analyse_rerouted(record)
            md = summary_md(record)
        except Exception as e:  # noqa: BLE001 - the raw record matters more than its summary
            record["summary_error"] = f"{type(e).__name__}: {e}"
        runner.save()
        md = scrub(md or f"# Gemini cache probe\n\nThe summary failed ({record['summary_error']}); the raw record "
                         f"is `{out.name}`.\n", key)
        out.with_suffix(".md").write_text(md)
        runner.say("\n" + md)
        runner.say(f"Record: {out}\nSummary: {out.with_suffix('.md')}")
    if code:
        return code
    return 0 if any(c.available for c in ctxs) else 3


if __name__ == "__main__":
    sys.exit(main())
