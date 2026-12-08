"""Dollar costs from a dated price table.

Rule (README): if a rate is unknown, the cost is None, never invented.
The built-in table (prices.json) holds only rates read from a provider's
own pricing page for confirmed API model ids, each with its source and
date. Users extend or override it with their own file (negotiated rates,
OpenAI models, anything missing): PREFIXWISE_PRICES=/path.json or
`prefixwise serve --prices /path.json`. Same format as prices.json.

Rates are USD per 1M tokens. Per model:
  input, output, cache_read           required to price a request
  cache_write_5m, cache_write_1h      Anthropic cache writes (5-minute / 1-hour TTL)
  cache_write                         one write rate (providers that report a single
                                      write count; OpenAI's 30-minute write). A row without
                                      one prices a single write count at cache_write_5m: Claude
                                      behind an OpenAI-compatible gateway (OpenRouter) reports
                                      its writes as one count, without their TTL, and 5 minutes
                                      is Anthropic's default (1-hour writes cost more: 2x input
                                      against 1.25x, so such a request would be underpriced)
  cache_write_12h                     OpenAI's 12-hour cache write, for the writes its usage
                                      reports as 12-hour (absent: the cache_write rate)
  Any write rate may be the string "input": writes billed at the input rate, as an
  explicit choice. No other rate may.
  long_prompt                         {"above_prompt_tokens": N, <same rate fields>}:
                                      rates for requests whose whole prompt exceeds N
  valid_until                         "YYYY-MM-DD": the last day the row's rates apply
                                      (unpriced after it, unless `next` follows)
  next                                {"valid_from": the day after valid_until, <rate fields>,
                                      long_prompt?, source?, note?}: the rates from that day,
                                      one period with no end. They replace the row's rates,
                                      long_prompt, dates and source (and note, if given); its
                                      other fields (provider, premiums, flags, priced_since)
                                      carry over, and may not be set in `next`
  Dates are UTC dates: a row's rates end at midnight UTC after valid_until, the boundary the
  report uses. Google's pricing pages state no time zone for a price change (not verified
  which one it bills by).

Request cost = uncached input x input + cache reads x cache_read
             + cache writes x their rate + output x output.
Avoidable cost = avoidable tokens x (paid - cache_read), where paid is the rate this request
was billed for its prompt tokens not read from the cache: on a miss those tokens are written to
the cache again (Anthropic: 1.25x input for 5 minutes, 2x for 1 hour) or sent uncached, and a hit
would have read them. Without the request's usage, paid is the input rate.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from dataclasses import dataclass, field
from importlib import resources

from .gemini import caches_implicitly

RATE_FIELDS = ("input", "output", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h", "cache_write_12h")
EXPIRY_NOTICE_DAYS = 14  # a row that ends within this many days is warned of early, still priced


@dataclass
class Breakdown:
    """Billable token counts for one request, from the provider's usage."""

    uncached_input: int = 0
    cache_read: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_write: int = 0  # single write count (providers that do not split by TTL; OpenAI's 30-minute writes)
    output: int = 0
    cache_write_12h: int = 0  # OpenAI's writes with 12-hour retention, when its usage splits them out
    # Gemini's tool-use prompt (toolUsePromptTokenCount): the prompts of the model calls a server-side
    # tool makes, billed at the input rate. Not part of the request's prompt (`prompt`), which is what a
    # cache compares and what the long-context tier is chosen by.
    tool_use_input: int = 0

    @property
    def writes(self) -> int:
        """Every prompt token written to the cache, whatever its lifetime."""
        return self.cache_write_5m + self.cache_write_1h + self.cache_write + self.cache_write_12h

    @property
    def prompt(self) -> int:
        return self.uncached_input + self.cache_read + self.writes


def _vendor_cached(usage: dict) -> int | None:
    """A cache-read count some OpenAI-compatible providers report outside prompt_tokens_details:
    DeepSeek's API sends prompt_cache_hit_tokens (and prompt_cache_miss_tokens), the field LiteLLM
    maps to cached tokens. None when the usage has no such field."""
    hit = usage.get("prompt_cache_hit_tokens")
    return int(hit) if isinstance(hit, int) and not isinstance(hit, bool) else None


def _chat_prompt(usage: dict) -> int:
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    if not prompt and _vendor_cached(usage) is not None:  # hit + miss when prompt_tokens is missing
        prompt = _vendor_cached(usage) + int(usage.get("prompt_cache_miss_tokens", 0) or 0)
    return prompt


def _chat_cached(usage: dict, details: dict) -> int:
    cached = int(details.get("cached_tokens", 0) or usage.get("cached_tokens", 0) or 0)
    if not cached and _vendor_cached(usage) is not None:
        cached = _vendor_cached(usage)
    return cached


def _gemini(usage: dict, name: str) -> int:
    """A count of Gemini's `usageMetadata`, in either spelling (`promptTokenCount`, or
    `prompt_token_count` as the SDKs' objects dump it). A count the API leaves out is 0: its JSON
    omits a zero (proto3), so a request that read nothing from the cache carries no
    `cachedContentTokenCount` at all."""
    value = usage.get(name)
    if value is None:
        value = usage.get(re.sub(r"([A-Z])", r"_\1", name).lower())
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _gemini_usage(usage: dict) -> tuple[int, int, int, int]:
    """(prompt, read from the cache, output, tool-use prompt) from Gemini's `usageMetadata`
    (aistudio.google.com/api-reference/generate-content, read 2026-11-30):

    - `promptTokenCount` is the whole prompt: "when cached_content is set, this is still the total
      effective prompt size", so it includes `cachedContentTokenCount`, the part read from the cache
      (an explicit cache's, or an implicit hit). The read is never more than the prompt.
    - Output is `candidatesTokenCount` plus `thoughtsTokenCount`: the pricing page bills output
      "including thinking tokens", and `totalTokenCount` is prompt + tool-use prompt + thoughts +
      candidates, so thoughts are not inside the candidates' count.
    - `toolUsePromptTokenCount` is apart from the prompt (the total adds it); the pricing page bills it
      at the input rate ("reported as tool-use tokens and charged at the input token rate").
    No cache write is reported: implicit caching charges none, and an explicit cache is written when
    it is created (cachedContents.create), not by the request that reads it."""
    prompt = _gemini(usage, "promptTokenCount")
    cached = min(_gemini(usage, "cachedContentTokenCount"), prompt)
    out = _gemini(usage, "candidatesTokenCount") + _gemini(usage, "thoughtsTokenCount")
    return prompt, cached, out, _gemini(usage, "toolUsePromptTokenCount")


def breakdown(provider: str, usage: dict) -> Breakdown:
    """Split provider usage into billable parts. Each provider's own fields."""
    usage = usage or {}
    if provider == "gemini":
        prompt, cached, out, tool_use = _gemini_usage(usage)
        return Breakdown(uncached_input=prompt - cached, cache_read=cached, output=out, tool_use_input=tool_use)
    if provider == "anthropic":
        read = int(usage.get("cache_read_input_tokens", 0) or 0)
        total_write = int(usage.get("cache_creation_input_tokens", 0) or 0)
        split = usage.get("cache_creation") or {}
        w1h = int(split.get("ephemeral_1h_input_tokens", 0) or 0)
        w5m = int(split.get("ephemeral_5m_input_tokens", 0) or 0) if split else total_write - w1h
        return Breakdown(uncached_input=int(usage.get("input_tokens", 0) or 0), cache_read=read,
                         cache_write_5m=w5m, cache_write_1h=w1h,
                         output=int(usage.get("output_tokens", 0) or 0))
    if "prompt_tokens" not in usage and "input_tokens" in usage:  # OpenAI Responses API
        prompt = int(usage.get("input_tokens", 0) or 0)
        details = usage.get("input_tokens_details") or {}
        out = int(usage.get("output_tokens", 0) or 0)
    else:  # chat completions (OpenAI, vLLM, DeepSeek and other OpenAI-compatible APIs)
        prompt = _chat_prompt(usage)
        details = usage.get("prompt_tokens_details") or {}
        out = int(usage.get("completion_tokens", 0) or 0)
    cached = _chat_cached(usage, details)
    write = int(details.get("cache_write_tokens", 0) or 0)
    w12h = _ttl_12h(details, write)
    return Breakdown(uncached_input=max(0, prompt - cached - write), cache_read=cached,
                     cache_write=write - w12h, cache_write_12h=w12h, output=out)


def _single_write_rate(r: dict):
    """The rate for a single write count (a usage that does not split writes by TTL): the row's
    cache_write, else its cache_write_5m (see the module docstring), else None. An explicit
    "cache_write": null counts as absent. After the long-prompt merge, a row whose base sets
    cache_write and whose long_prompt sets only cache_write_5m prices long prompts' single counts
    at the base's cache_write (as before this fallback)."""
    rate = r.get("cache_write")
    return r.get("cache_write_5m") if rate is None else rate


# OpenRouter's id for a Claude model: its vendor prefix and a dotted version (anthropic/claude-haiku-5.5).
# (Behind an Azure price id too, azure/<zone>/..., when a Foundry Claude response names it that way.)
_OPENROUTER_CLAUDE = re.compile(r"(?:azure/(?:global|us|eu|apac)/)?anthropic/(?P<name>claude-[a-z]+-\d+)\.(?P<minor>\d+)")


def _prices_provider(rates: dict, provider: str | None) -> bool:
    """Whether a row prices usage of this provider's shape. A Gemini row prices Gemini's own usage
    (`usageMetadata`, provider "gemini") only: a Gemini call recorded in OpenAI's shape (Gemini through an
    OpenAI-compatible endpoint) is left unpriced, as it was before the table had Gemini rows. Every other
    row prices any provider's."""
    return rates.get("provider") != "gemini" or provider == "gemini"


_GEMINI_STANDARD_TIERS = ("", "standard", "unspecified", "service_tier_unspecified")
_GEMINI_DETAILS = ("promptTokensDetails", "cacheTokensDetails", "toolUsePromptTokensDetails")


def gemini_unpriced(usage: dict, rates: dict) -> bool:
    """A Gemini request the table's rates do not price, so its cost is unknown rather than wrong:
    - served on another tier than standard (`usageMetadata.serviceTier` flex or priority, which the
      pricing page prices at other rates; the rows hold the standard ones);
    - with audio in its prompt, on a row whose audio input costs more than text (`audio_input_unpriced`:
      the row holds the text, image and video rate, and the usage's per-modality counts are not
      priced one by one)."""
    usage = usage or {}
    tier = usage.get("serviceTier", usage.get("service_tier"))
    if tier is not None and str(tier).strip().lower() not in _GEMINI_STANDARD_TIERS:
        return True
    if rates.get("audio_input_unpriced"):
        for name in _GEMINI_DETAILS:
            details = usage.get(name, usage.get(re.sub(r"([A-Z])", r"_\1", name).lower()))
            for d in details if isinstance(details, list) else []:
                if (isinstance(d, dict) and str(d.get("modality") or "").upper() == "AUDIO"
                        and _gemini(d, "tokenCount") > 0):
                    return True
    return False


def _ttl_12h(details: dict, write: int) -> int:
    """Of `write` tokens written, those OpenAI's usage reports as written with 12-hour retention:
    cache_write_tokens_details.ttl_12h_tokens (beside ttl_30m_tokens), under input_tokens_details on the
    Responses API, as the openai SDK types it. Its Chat Completions usage has no such split; one a
    compatible server sends under prompt_tokens_details is read the same way. 0 when there is no split:
    every write is then a 30-minute one, as before. Never more than the writes reported."""
    split = details.get("cache_write_tokens_details")
    if not isinstance(split, dict):
        return 0
    try:
        w12h = int(split.get("ttl_12h_tokens") or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, min(w12h, write))


def _rate_12h(r: dict):
    """The rate for 12-hour cache writes: the row's cache_write_12h. A row without one (a price file's own
    row, say) prices them at its 30-minute rate (cache_write), the rate every write was priced at before
    the 12-hour split was read: low when the 12-hour rate is higher, but never invented. Like every
    rate, the long-prompt tier's comes from the tier when the tier sets it, else from the row (`_tier`):
    a row whose long_prompt sets cache_write but not cache_write_12h prices long prompts' 12-hour writes
    at the short tier's 12-hour rate. Every built-in row sets both."""
    rate = r.get("cache_write_12h")
    return r.get("cache_write") if rate is None else rate


def normalize_usage(provider: str, usage: dict) -> tuple[int, int]:
    """Return (prompt_tokens, cached_tokens) from a provider usage object.

    Anthropic reports input_tokens EXCLUDING cache reads and writes, so
    the full prompt is input + cache_read + cache_creation.
    OpenAI/vLLM report prompt_tokens with prompt_tokens_details.cached_tokens.
    """
    if provider == "gemini":  # promptTokenCount includes the cached part (_gemini_usage)
        return _gemini_usage(usage or {})[:2]
    if provider == "anthropic":
        read = int(usage.get("cache_read_input_tokens", 0) or 0)
        write = int(usage.get("cache_creation_input_tokens", 0) or 0)
        return int(usage.get("input_tokens", 0) or 0) + read + write, read
    if "prompt_tokens" not in usage and "input_tokens" in usage:  # Responses API
        details = usage.get("input_tokens_details") or {}
        return int(usage.get("input_tokens", 0) or 0), int(details.get("cached_tokens", 0) or 0)
    details = usage.get("prompt_tokens_details") or {}
    return _chat_prompt(usage), _chat_cached(usage, details)


def write_reported(provider: str, usage: dict) -> bool:
    """Whether Anthropic-shaped usage carries a cache-write count (`cache_creation_input_tokens`, or
    the `cache_creation` split). Anthropic's own API always sends it, 0 included; a server that only
    speaks the request shape (an engine's /v1/messages, a compatible API) may leave it out, and then
    "wrote 0" is "not reported"."""
    usage = usage or {}
    return provider == "anthropic" and (usage.get("cache_creation_input_tokens") is not None
                                        or isinstance(usage.get("cache_creation"), dict))


def cache_reported(provider: str, usage: dict, model: str | None = None) -> bool:
    """Whether the usage says anything about the cache. OpenAI always sends prompt_tokens_details
    (input_tokens_details on the Responses API), cached_tokens 0 included; vLLM does with
    --enable-prompt-tokens-details. Ollama and many llama.cpp builds send prompt_tokens only: their
    0 cached is "not reported", not "nothing reused". Anthropic's usage always carries the cache
    counts. An empty usage is decided elsewhere (no prompt tokens at all).

    Gemini's usage reports a read whenever there is one, and its JSON omits a zero, so no
    `cachedContentTokenCount` is a read of 0, but only on a model that caches implicitly (Gemini 2.5
    and later: `gemini.caches_implicitly`, by `model`, the model that answered where the response
    names one). On any other model (Gemini 2.0 and 1.5, Gemma) a 0 says nothing was cached, not that
    a cache missed; a read above 0 (an explicit cache) is reported whatever the model. With no
    `model` given, Gemini's usage is taken as reported."""
    if provider == "gemini":
        return model is None or caches_implicitly(model) or _gemini(usage or {}, "cachedContentTokenCount") > 0
    if provider == "anthropic" or not usage:
        return True
    # A null details object (vLLM without --enable-prompt-tokens-details) reports nothing either.
    if "prompt_tokens" not in usage and "input_tokens" in usage:  # Responses API
        return usage.get("input_tokens_details") is not None or usage.get("cached_tokens") is not None
    return (usage.get("prompt_tokens_details") is not None or usage.get("cached_tokens") is not None
            or _vendor_cached(usage) is not None)


def completion_tokens_of(provider: str, usage: dict) -> int:
    if provider == "gemini":  # candidates plus thoughts, both billed as output (_gemini_usage)
        return _gemini_usage(usage or {})[2]
    if provider == "anthropic" or ("completion_tokens" not in usage and "output_tokens" in usage):
        return int(usage.get("output_tokens", 0) or 0)
    return int(usage.get("completion_tokens", 0) or 0)



def _builtin() -> dict:
    return json.loads(resources.files("prefixwise").joinpath("prices.json").read_text())


@dataclass
class PriceTable:
    models: dict = field(default_factory=dict)
    as_of: str | None = None
    sources: list[str] = field(default_factory=list)  # files the table was built from
    # `as_of` is the table's revision date (the newest read of any provider's page), stamped on
    # priced ledger rows as price_as_of; each row of the table names its own source and read date.
    today: date | None = None  # the date rates are looked up on (None: the clock's UTC date), for tests
    # Unix time now. valid_until and next's valid_from are UTC dates, as the report reads them (a request recorded
    # from midnight UTC after valid_until is past it), whatever the host's time zone.
    clock: Callable[[], float] = field(default=time.time, repr=False, compare=False)
    # Rows with a valid_until that pricing resolved ({table id: valid_until}): past it (`expired`: the
    # cost is unknown) or within EXPIRY_NOTICE_DAYS of it (`expiring`: still priced). Each is warned of
    # on stderr once per process (`expiry_warning`); /health and the report list the expired ones.
    expired: dict = field(default_factory=dict)
    expiring: dict = field(default_factory=dict)
    # Request threads add to the two as they price while /health reads them: changed under this lock,
    # and read through `ended_rows()`, a copy taken under it.
    _ends_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def load(cls, extra_path: str | None = None) -> "PriceTable":
        """Built-in rates, then the user's file (env PREFIXWISE_PRICES or extra_path) on top."""
        base = _builtin()
        table = cls(models=dict(base["models"]), as_of=base.get("as_of"), sources=["built-in prices.json"])
        # "" is "no file, whatever the environment says" (the demo, a caller that wants only the built-in table)
        path = extra_path if extra_path is not None else os.environ.get("PREFIXWISE_PRICES")
        if path:
            try:
                with open(path) as f:
                    user = json.load(f)
            except OSError as exc:
                raise ValueError(f"cannot read the price file {path}: {exc.strerror or exc}") from None
            except ValueError as exc:
                raise ValueError(f"{path} is not JSON ({exc})") from None
            models = user.get("models", user) if isinstance(user, dict) else None
            if not isinstance(models, dict):
                raise ValueError(f"{path}: expected {{'models': {{model_id: rates}}}}")
            for name, rates in models.items():
                _validate(name, rates, path)
            table.models.update(models)
            table.sources.append(path)
        return table

    def resolve(self, model: str, today: date | None = None,
                family: bool = True) -> tuple[str | None, dict | None, bool]:
        """(table id, rates, approximate) for a model id. Exact, or a table id plus only a dated
        snapshot (-20261007; OpenAI's -2026-10-07 too, as approximate) and/or a cloud version suffix (-v1, -v1:0), optionally behind a cloud
        prefix ('us.anthropic.'); a different model that merely starts with a table id
        (gpt-5.6-sol-pro) is NOT matched that way. OpenRouter's Claude id (anthropic/claude-haiku-5.5) is
        the dashed row of that version (claude-haiku-5-5), when the table has one. Failing that, a Claude id of a known family
        (claude-opus-4-9) is priced at the nearest version of that family in the table, the newest
        at or below it, else the nearest above, and `approximate` is True so the report can say so:
        a dash where the cost should be helps no one, and families keep their price across point
        releases far more often than not (family=False: no such approximation). Rates past their
        valid_until date (promotional prices) are unknown: (None, None, False). Looked up on the
        table's date (`today` not given), such a row, or one that ends within EXPIRY_NOTICE_DAYS, is
        recorded in `expired` or `expiring` and warned of."""
        if not model:
            return None, None, False
        key = model if model in self.models else None
        approx = False
        if key is None:
            for k in self.models:
                # A dated snapshot: Anthropic's -20261007 is the model itself. OpenAI's -2026-10-07 is one
                # snapshot of the alias, and snapshots of one alias have had different prices: it is
                # priced at the alias's rate and reported as approximate.
                at = r"|@\d{8}|@default" if k.startswith("claude-") else ""  # Google Cloud's ids, for Claude
                # A Gemini stable version (gemini-2.5-flash-001) is that model's, priced at its row and reported
                # as approximate: Google's pricing page prices the model, not each version.
                at += r"|(?P<version>-\d{3})" if "gemini-" in k else ""
                m = re.search(rf"(^|[./:]){re.escape(k)}(-\d{{8}}{at}|(?P<dashed>-20\d\d-(0[1-9]|1[0-2])-"
                              rf"(0[1-9]|[12]\d|3[01])))?(-v\d+(:\d+)?)?$", model)
                if m and (key is None or len(k) > len(key)):
                    key, approx = k, bool(m.group("dashed") or m.groupdict().get("version"))
        if key is None:
            # OpenRouter names Claude with its vendor and a dotted version (anthropic/claude-haiku-5.5):
            # Anthropic's own id for it is the dashed one (claude-haiku-5-5), when the table has it.
            dotted = _OPENROUTER_CLAUDE.fullmatch(model)
            if dotted and f"{dotted['name']}-{dotted['minor']}" in self.models:
                key = f"{dotted['name']}-{dotted['minor']}"
        if key is None and family:
            key, approx = self._nearest_in_family(model), True
        if key is None:
            return None, None, False
        on = today or self.on()
        rates = _in_effect(self.models[key], on)
        until = rates.get("valid_until")
        if until:
            end = date.fromisoformat(until)
            if today is None and not rates.get("next"):  # a row its next rates continue does not end
                self._note_end(key, until, (end - on).days)
            if on > end:
                return None, None, False
        return key, rates, approx

    def on(self) -> date:
        """The date rates are looked up on: `today` when set, else the clock's date in UTC (the report's
        day boundary: midnight UTC)."""
        return self.today or datetime.fromtimestamp(self.clock(), timezone.utc).date()

    def ended(self, model: str) -> str | None:
        """The valid_until of the row `model` resolves to when that date has passed on the table's date
        (its rate has ended: `resolve` gives none), else None; a row whose `next` rates have begun has not
        ended. Records nothing."""
        on = self.on()
        rates = self.resolve(model, date.min)[1]
        rates = _in_effect(rates, on) if rates else None
        until = rates.get("valid_until") if rates else None
        return until if until and on > date.fromisoformat(until) else None

    def _note_end(self, key: str, until: str, days_left: int) -> None:
        """Record row `key`, valid until `until`, as expired or expiring, and warn of it once per process."""
        if days_left > EXPIRY_NOTICE_DAYS:
            return
        with self._ends_lock:
            (self.expired if days_left < 0 else self.expiring)[key] = until
        if _EXPIRY_WARNED.first((key, days_left < 0)):
            print(expiry_warning(key, until, days_left < 0, self.as_of), file=sys.stderr, flush=True)

    def has_rate(self, model: str) -> bool:
        """Whether `model` has a rate today (`rates_for`), recording and warning of nothing: for a model
        looked up only to word advice (the Azure misnaming check), which priced no request."""
        return self.rates_for(model, self.on()) is not None

    def ended_rows(self) -> dict:
        """{table id: valid_until} of the rows found past their date when pricing (`expired`), sorted:
        a copy, taken under the lock the request threads that add to it hold."""
        with self._ends_lock:
            return dict(sorted(self.expired.items()))

    def row_of(self, model: str) -> tuple[str | None, dict | None]:
        """(table id, row) a model id names: the row itself, a dated id of it (gpt-6-sol-2026-11-01,
        claude-haiku-4-5-20251001) or a cloud-prefixed one (us.anthropic.claude-opus-5-5-v1:0), whatever
        the row's validity dates. Never the nearest model of a family (claude-haiku-3 is not Haiku 4.5):
        (None, None) for an id the table has no row for."""
        key, rates, _ = self.resolve(model, date.min, family=False)
        return key, rates

    @staticmethod
    def _family_version(model: str) -> tuple[str, tuple[int, int]] | None:
        # A bare family id only (a cloud prefix, a dated snapshot or a version suffix allowed): a variant
        # such as -fast or -pro is another product at another price, and stays unpriced.
        # The minor is at most three digits: a dated snapshot (claude-opus-4-20250514) is not a minor.
        m = re.fullmatch(r"(?:.*[./:])?claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,3}))?(?:-\d{8}|@\d{8}|@default)?"
                         r"(?:-v\d+(?::\d+)?)?", model or "")
        return (m.group(1), (int(m.group(2)), int(m.group(3) or 0))) if m else None

    def _family_rows(self, family: str) -> dict[str, tuple[int, int]]:
        """{table id: (major, minor)} of the rows `_nearest_in_family` picks from for a family."""
        out = {}
        for k in self.models:
            # as for a response: the minor is at most three digits, and a dated row (a price file's
            # claude-opus-4-20250514) reads as the version it dates, not as minor 20250514
            mk = re.fullmatch(rf"claude-{family}-(\d+)(?:-(\d{{1,3}}))?(?:-\d{{8}})?", k)
            if mk:
                out[k] = (int(mk.group(1)), int(mk.group(2) or 0))
        return out

    def in_family_of(self, model: str, key: str | None) -> bool:
        """Whether table id `key` is one of the rows the family approximation (`resolve`) would choose
        among for `model`: `model` is a bare id of a family the table lists, and `key` is a row of
        that family."""
        found = self._family_version(model)
        return found is not None and key in self._family_rows(found[0])

    def covers_in_family(self, model: str, key: str | None) -> bool:
        """`in_family_of(model, key)`, and row `key`'s version is at least `model`'s (major, minor), as
        the family approximation reads both: the row is the same model written another way, or a newer
        one. A `model` newer than the row is likely a newer model than the one the row prices."""
        found = self._family_version(model)
        rows = self._family_rows(found[0]) if found is not None else {}
        return key in rows and rows[key] >= found[1]

    def _nearest_in_family(self, model: str) -> str | None:
        found = self._family_version(model)
        if not found:
            return None
        family, want = found
        best = None
        for k, have in self._family_rows(family).items():
            # the newest at or below the asked version first; else the nearest above
            rank = (0, (-have[0], -have[1])) if have <= want else (1, have)
            if best is None or rank < best[0]:
                best = (rank, k)
        return best[1] if best else None

    def rates_for(self, model: str, today: date | None = None) -> dict | None:
        """Rates for a model id (see `resolve`); None when unknown. On an Amazon Bedrock Claude id, a
        row's `regional_premium` (a regional or geographic endpoint) or `govcloud_premium` (GovCloud)
        multiplies every rate, on a Google Cloud id that names a multi-region or regional location
        (`vertex_endpoint`), its `vertex_premium`, and on an Azure id that names a Data Zone
        (`azure_endpoint`: azure/us/..., azure/eu/..., azure/apac/...), that zone's factor in its
        `azure_premium` (none: the row's rate); unless the id is an older version priced at a newer
        row (see `bedrock_endpoint`)."""
        key, rates, _ = self.resolve(model, today)
        if not rates:
            return rates
        where = bedrock_endpoint(model)
        premium = (rates.get("govcloud_premium") if where == "govcloud" else
                   rates.get("regional_premium") if where == "regional" else None)
        if where is None and vertex_endpoint(model) in ("multi_region", "regional"):
            premium = rates.get("vertex_premium")
        if where is None and azure_endpoint(model) in AZURE_DATA_ZONES:
            factors = rates.get("azure_premium")
            premium = factors.get(azure_endpoint(model)) if isinstance(factors, dict) else None
        if premium and not _older_than_row(model, key):
            return _scaled(rates, float(premium))
        return rates

    @staticmethod
    def _tier(rates: dict, prompt_tokens: int) -> dict:
        lp = rates.get("long_prompt")
        if lp and prompt_tokens > lp.get("above_prompt_tokens", float("inf")):
            return {**rates, **{k: v for k, v in lp.items() if k in RATE_FIELDS}}
        return rates

    def request_cost_parts(self, model: str, provider: str, usage: dict) -> dict | None:
        """Where one request's dollars went: {"cache_read", "input", "cache_write", "output"} in USD
        (input = prompt tokens neither read from nor written to the cache). None when a part that has
        tokens has no rate: then the whole cost is unknown, not a partial sum. None too when the usage
        has no prompt tokens: every request has some, so the response reported no usage. Unrounded: the
        cost is rounded once, from their sum."""
        rates = self.rates_for(model)
        if rates is None or not _prices_provider(rates, provider):
            return None
        b = breakdown(provider, usage)
        if not b.prompt:
            return None  # no prompt tokens: the response reported no usage. Its cost is not known, and is not $0
        if provider == "gemini" and gemini_unpriced(usage, rates):
            return None
        r = self._tier(rates, b.prompt)
        parts = [("input", b.uncached_input, r.get("input")), ("input", b.tool_use_input, r.get("input")),
                 ("cache_read", b.cache_read, r.get("cache_read")),
                 ("output", b.output, r.get("output")),
                 ("cache_write", b.cache_write_5m, r.get("cache_write_5m", r.get("cache_write"))),
                 ("cache_write", b.cache_write_1h, r.get("cache_write_1h")),
                 ("cache_write", b.cache_write, _single_write_rate(r)),
                 ("cache_write", b.cache_write_12h, _rate_12h(r))]
        out = {"cache_read": 0.0, "input": 0.0, "cache_write": 0.0, "output": 0.0}
        for part, tokens, rate in parts:
            if not tokens:
                continue
            if rate == "input":
                rate = r.get("input")
            if not isinstance(rate, (int, float)):
                return None  # a part we cannot price: unknown, not zero
            out[part] += tokens * rate / 1e6
        return out

    def request_cost(self, model: str, provider: str, usage: dict) -> float | None:
        parts = self.request_cost_parts(model, provider, usage)
        return None if parts is None else round(sum(parts.values()), 8)

    def cost_fields(self, model: str, provider: str, usage: dict) -> dict:
        """A ledger row's cost columns: the total and its parts (all None when unpriced)."""
        parts = self.request_cost_parts(model, provider, usage)
        if parts is None:
            return {"cost": None, "cost_cache_read": None, "cost_input": None, "cost_cache_write": None,
                    "cost_output": None}
        return {"cost": round(sum(parts.values()), 8), "cost_cache_read": parts["cache_read"],
                "cost_input": parts["input"], "cost_cache_write": parts["cache_write"], "cost_output": parts["output"]}

    def avoidable_cost(self, model: str, avoidable_tokens: int, prompt_tokens: int,
                       provider: str | None = None, usage: dict | None = None) -> float | None:
        if not avoidable_tokens:
            return 0.0 if self.rates_for(model) else None
        rates = self.rates_for(model)
        if rates is None:
            return None
        r = self._tier(rates, prompt_tokens)
        read = r.get("cache_read")
        if not isinstance(r.get("input"), (int, float)) or not isinstance(read, (int, float)):
            return None
        paid = self._paid_rate(r, breakdown(provider, usage)) if provider and usage else None
        return round(avoidable_tokens * ((r["input"] if paid is None else paid) - read) / 1e6, 8)

    def missed_cost(self, model: str, missed_tokens: int, prompt_tokens: int,
                    provider: str | None = None, usage: dict | None = None) -> float | None:
        """USD an expiry paid for `missed_tokens` above reading them from the cache. They are the
        front of the prompt, so they were written to the cache again before anything else was: they
        are priced at what this request wrote, front first (a 1-hour write comes before a 5-minute
        one in a prompt, by Anthropic's rule; OpenAI's 12-hour write is taken before its 30-minute one,
        an assumption that makes the figure an upper bound), and as uncached input beyond what it wrote. (Not the
        blended rate `avoidable_cost` uses: a long uncached tail, or a 5-minute tail, would dilute
        the rate the re-sent prefix actually paid.) None when a rate is not known."""
        rates = self.rates_for(model)
        if rates is None:
            return None
        if not missed_tokens:
            return 0.0
        r = self._tier(rates, prompt_tokens)
        read, fresh = r.get("cache_read"), r.get("input")
        if not isinstance(read, (int, float)) or not isinstance(fresh, (int, float)):
            return None
        b = breakdown(provider, usage) if provider and usage else None
        left, cost = missed_tokens, 0.0
        # The 12-hour write before the 30-minute one is an assumption: OpenAI does not say where in the
        # prompt each lifetime's writes fall. Taking the dearer write first makes the figure an upper bound.
        for n, rate in (() if b is None else (
                (b.cache_write_1h, r.get("cache_write_1h")),
                (b.cache_write_5m, r.get("cache_write_5m", r.get("cache_write"))),
                (b.cache_write_12h, _rate_12h(r)),
                (b.cache_write, _single_write_rate(r)))):
            if not n or not left:
                continue
            rate = fresh if rate == "input" else rate
            if not isinstance(rate, (int, float)):
                return None
            take = min(left, n)
            left, cost = left - take, cost + take * max(0.0, rate - read)
        return round((cost + left * max(0.0, fresh - read)) / 1e6, 8)

    def read_cost(self, model: str, tokens: int, prompt_tokens: int) -> float | None:
        """USD to read `tokens` from the cache (the rate for a prompt of `prompt_tokens`); None when the
        rate is not known."""
        rates = self.rates_for(model)
        read = self._tier(rates, prompt_tokens).get("cache_read") if rates else None
        if not isinstance(read, (int, float)):
            return None
        return round(max(0, tokens) * read / 1e6, 8)

    def miss_rate(self, model: str, provider: str | None, prompt_tokens: int) -> float | None:
        """USD per token a miss costs above a hit for prefix tokens that are sent again: the rate
        paid to resend them (on Anthropic the 5-minute cache-write rate, as they are written again;
        elsewhere the input rate) minus the cache-read rate. None when a rate is unknown."""
        rates = self.rates_for(model)
        if rates is None or (provider is not None and not _prices_provider(rates, provider)):
            return None
        r = self._tier(rates, prompt_tokens)
        inp, read = r.get("input"), r.get("cache_read")
        if not isinstance(inp, (int, float)) or not isinstance(read, (int, float)):
            return None
        paid = inp
        if provider == "anthropic":
            w = r.get("cache_write_5m", r.get("cache_write"))
            paid = inp if w == "input" else w if isinstance(w, (int, float)) else inp
        return max(0.0, paid - read) / 1e6

    def write_surcharge(self, model: str, prompt_tokens: int, write_5m: int = 0, write_1h: int = 0,
                        cache_write: int = 0, write_12h: int = 0) -> float | None:
        """USD paid to write these tokens into the cache above sending them uncached: Anthropic
        0.25x input for 5 minutes, 1x for 1 hour; OpenAI 0.25x for 30 minutes (`cache_write`), 1.5x
        for 12 hours (`write_12h`, at the row's 12-hour rate); a provider billing writes at the input
        rate pays none. None when a needed rate is unknown."""
        rates = self.rates_for(model)
        if rates is None:
            return None
        r = self._tier(rates, prompt_tokens)
        inp = r.get("input")
        if not isinstance(inp, (int, float)):
            return None
        total = 0.0
        for n, rate in ((write_5m, r.get("cache_write_5m", r.get("cache_write"))),
                        (write_1h, r.get("cache_write_1h")), (cache_write, _single_write_rate(r)),
                        (write_12h, _rate_12h(r))):
            if not n:
                continue
            if rate == "input":
                rate = inp
            if not isinstance(rate, (int, float)):
                return None
            total += n * max(0.0, rate - inp) / 1e6
        return round(total, 8)

    @staticmethod
    def _paid_rate(r: dict, b: Breakdown) -> float | None:
        """USD per 1M tokens this request paid for the prompt tokens it did not read from the
        cache (uncached input and cache writes, at their own rates); None if it read them all or
        a rate is unknown."""
        parts = [(b.uncached_input, r.get("input")), (b.cache_write_5m, r.get("cache_write_5m", r.get("cache_write"))),
                 (b.cache_write_1h, r.get("cache_write_1h")), (b.cache_write, _single_write_rate(r)),
                 (b.cache_write_12h, _rate_12h(r))]
        tokens = cost = 0
        for n, rate in parts:
            if not n:
                continue
            if rate == "input":
                rate = r.get("input")
            if not isinstance(rate, (int, float)):
                return None
            tokens, cost = tokens + n, cost + n * rate
        return cost / tokens if tokens else None


# A Bedrock id for Claude: `anthropic.claude-...`, with one of Bedrock's cross-region prefixes or
# none, alone or inside an ARN (foundation-model/..., inference-profile/...).
_BEDROCK_PREFIXES = ("us", "eu", "apac", "ap", "jp", "au", "ca", "us-gov", "global")
_BEDROCK_CLAUDE = re.compile(r"(?:^|[:/])(?:(?P<prefix>[a-z][a-z-]*)\.)?anthropic\.claude", re.I)


def bedrock_endpoint(model: str) -> str | None:
    """Which Bedrock price applies to a Claude id: "global" (the global. profile), "govcloud" (the
    us-gov. profile, or an ARN in the aws-us-gov partition), "regional" (a geographic profile, or a
    model called in its own region with no prefix), or None for an id that is not Bedrock's
    (Anthropic's own claude-..., Google Cloud's claude-...@date, an unknown prefix)."""
    m = _BEDROCK_CLAUDE.search(model or "")
    if not m:
        return None
    prefix = (m.group("prefix") or "").lower()
    if prefix and prefix not in _BEDROCK_PREFIXES:
        return None
    if prefix == "us-gov" or (model or "").lower().startswith("arn:aws-us-gov:"):
        return "govcloud"
    return "global" if prefix == "global" else "regional"


def bedrock_regional(model: str) -> bool:
    """A Bedrock Claude id that is not the global endpoint (GovCloud included). Bedrock prices
    these above the global endpoint for Claude 4.5 and later (AWS price list, read 2026-11-28)."""
    return bedrock_endpoint(model) in ("regional", "govcloud")


# A Google Cloud (Vertex AI) id with the location it was called in, as Google's resource names write
# it: locations/<location>/publishers/anthropic/models/<model id>, behind a project or not; Gemini's
# are publishers/google/models/<model id>.
_VERTEX_CLAUDE = re.compile(r"(?:^|/)locations/(?P<location>[a-z][a-z0-9-]*)/publishers/(?:anthropic|google)/"
                            r"models/[^/]+$")
_VERTEX_MULTI_REGIONS = ("us", "eu")


def vertex_location(value) -> str | None:
    """A Google Cloud location as a request names it (global, us, eu, us-east5), lowercased; None for
    anything that is not one (no location given, or a value no Google URL could carry)."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value if re.fullmatch(r"[a-z][a-z0-9-]{0,62}", value) else None


def vertex_endpoint(model: str) -> str | None:
    """Which Google Cloud price applies to an id that names its location (see `priced_as`): "global",
    "multi_region" (us, eu), "regional" (a region such as us-east5), or None for an id that names
    none (a Google Cloud model id alone, or any other provider's). Google prices Claude 4.5 and
    later 10% higher on multi-region and regional endpoints than on the global one (Google Cloud's
    partner-model price page, read 2026-11-29), and most Gemini models the same way off the global
    endpoint ("Non-global", Google's Model Garden price page, read 2026-11-30); `vertex_premium` on a
    row holds that."""
    m = _VERTEX_CLAUDE.search(model or "")
    if not m:
        return None
    loc = m.group("location")
    return "global" if loc == "global" else "multi_region" if loc in _VERTEX_MULTI_REGIONS else "regional"


# Azure (Azure OpenAI, and Claude in Microsoft Foundry): a deployment's type (Global, or a Data Zone)
# is chosen when it is created and is in no request or response, so it is declared
# (PREFIXWISE_AZURE_DEPLOYMENTS). The id an Azure request is priced by names the zone:
# azure/<zone>/<model id>.
AZURE_ZONES = ("global", "us", "eu", "apac")
AZURE_DATA_ZONES = ("us", "eu", "apac")
AZURE_SETTING = "PREFIXWISE_AZURE_DEPLOYMENTS"
_AZURE_ID = re.compile(r"azure/(?P<zone>global|us|eu|apac)/.+")  # (a model id may hold a "/" itself)


def azure_zone(value) -> str | None:
    """An Azure deployment zone as declared (global, us, eu, apac), lowercased; None for anything else."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value if value in AZURE_ZONES else None


def azure_endpoint(model: str) -> str | None:
    """The Azure zone a price id names (azure/<zone>/<model id>, see `priced_as`): "global", "us",
    "eu" or "apac"; None for any other id. A row's `azure_premium` holds each Data Zone's factor off
    the Global rate (prices.json's azure_premium_note)."""
    m = _AZURE_ID.fullmatch(model or "")
    return m.group("zone") if m else None


def parse_azure_deployments(text: str | None, name: str = AZURE_SETTING,
                            prices: "PriceTable | None" = None) -> dict[str, tuple[str, str | None]]:
    """PREFIXWISE_AZURE_DEPLOYMENTS: a comma-separated list of `<deployment>=<zone>` or
    `<deployment>=<model>@<zone>`, the zone one of global, us, eu, apac; `*` as the deployment sets
    the zone (and model) of every deployment not named. <model> is the model behind the deployment,
    priced when the model the response names is not in the price table, and must resolve to one of
    the table's rows (`prices`, when given; a dated id resolves to its model's row). Returns
    {deployment: (zone, model or None)}; ValueError, naming the entry, for anything else."""
    out: dict[str, tuple[str, str | None]] = {}
    for entry in (text or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        deployment, eq, value = entry.partition("=")
        deployment = deployment.strip()
        model, at, zone_text = value.strip().rpartition("@")
        model = model.strip() if at else None
        zone = azure_zone(zone_text)
        if eq and model and "@" in model and zone is not None:
            dashed = re.sub(r"@(\d{8})$", r"-\1", model) if re.search(r"@\d{8}$", model) else model.split("@")[0]
            raise ValueError(f"{name}: {entry!r} declares {model!r}: a Google Cloud id with @ cannot be declared, "
                             f"since @ comes before the zone; write it as {dashed!r} (a dated id with a dash names "
                             "the same row)")
        if (not eq or not deployment or zone is None or (at and not model)
                or any(c.isspace() or c in "/@=" for c in deployment + (model or ""))):
            raise ValueError(f"{name}: {entry!r} is not <deployment>=<zone> or <deployment>=<model>@<zone> "
                             f"(zone: {', '.join(AZURE_ZONES)}; * for every deployment not named)")
        if deployment in out:
            raise ValueError(f"{name}: deployment {deployment!r} is named twice")
        if model and prices is not None and prices.row_of(model)[1] is None:
            raise ValueError(f"{name}: {entry!r} declares {model!r}, which is not a model in the price table "
                             "(`prefixwise prices` lists them; add yours with PREFIXWISE_PRICES)")
        out[deployment] = (zone, model)
    return out


AZURE_WARNED_MAX = 10_000  # deployments remembered as warned of, per kind of warning


class WarnOnce:
    """Keys already warned of (an Azure deployment and the kind of warning), so each is warned of once.
    At most AZURE_WARNED_MAX of them are kept, the oldest forgotten first: that bounds memory (the
    deployment names come from requests), not the warnings, and a forgotten key can be warned of again."""

    def __init__(self):
        import threading
        from collections import OrderedDict
        self._seen: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def first(self, key) -> bool:
        """True the first time `key` is seen (since it was last forgotten)."""
        with self._lock:
            if key in self._seen:
                return False
            self._seen[key] = None
            while len(self._seen) > AZURE_WARNED_MAX:
                self._seen.popitem(last=False)
            return True

    def __len__(self) -> int:
        return len(self._seen)


# Table rows warned of as expired or expiring: once per process, whichever table priced them.
_EXPIRY_WARNED = WarnOnce()


def expiry_warning(key: str, until: str, ended: bool, as_of: str | None) -> str:
    """The stderr line for a row whose rate has ended (`ended`: its requests are not priced) or ends soon.
    Prefixwise never fetches prices: the fix is a newer release or the user's own rates."""
    table = f"price table of {as_of}" if as_of else "price table"
    if ended:
        what = f"the {key} rate ended on {until}, so its requests are not priced (cost -)"
    else:
        what = f"the {key} rate ends on {until}; from the next day its requests will not be priced"
    return f"prefixwise: {table}: {what}: update prefixwise or pass --prices FILE with current rates"


def azure_passed_over_warning(deployment, declared, answered) -> str:
    return (f"prefixwise: {AZURE_SETTING}: deployment {str(deployment)!r} is declared {declared!r}, but its "
            f"response names {str(answered)!r}: priced as the model the response names")


def azure_substitution_warning(deployment, answered, declared, priced: bool = True) -> str:
    """A response of the declared model's family that the table has no row for, taken as the declared
    model (`azure_priced_as`, 3): the report does not list it as approximate, so this says it, once.
    priced=False: the declared model's row has no rate today (a promotion that ended), so the request
    is not priced."""
    head = (f"prefixwise: {AZURE_SETTING}: deployment {str(deployment)!r}: the response names {str(answered)!r}, "
            "which the price table has no row for; ")
    if priced:
        return head + f"priced as the declared model {declared!r}, of the same family"
    return head + f"taken as the declared model {declared!r}, of the same family, which has no rate today: not priced"


def azure_misnamed_warning(deployment, named, declared, priced: bool = True, named_priced: bool = True) -> str:
    """A response that echoes a deployment named exactly like one row of the table (`named`), or names no
    model, while the deployment is declared as another (#209): priced as declared (`azure_priced_as`, 1),
    and this says once per deployment that the declaration is likely a mistake. A response that names a
    model is priced as `azure_priced_as` says, so the text speaks only of these. priced=False: the
    declared model's row has no rate today, so the request is not priced. named_priced=False: the named
    model's row has no rate today (a promotion that ended), so correcting the declaration would leave
    these requests unpriced, and the advice says so."""
    how = "is priced as declared" if priced else "is taken as declared, which has no rate today: not priced"
    return (f"prefixwise: {AZURE_SETTING}: deployment {str(deployment)!r} is named like the model {named!r} but "
            f"declared as {declared!r}; a response that echoes the name, or names no model, {how}. If the "
            f"deployment runs {named!r}, correct the declaration"
            + ("." if named_priced else f" ({named!r} has no rate today, so its requests would then be unpriced)."))


def azure_declared(deployments: dict, deployment: str | None) -> tuple[str, str | None] | None:
    """(zone, model or None) a deployment is declared with (the `*` entry for one not named), or None:
    undeclared, and priced at the Global rate."""
    if deployment is not None and str(deployment) in deployments:
        return deployments[str(deployment)]
    return deployments.get("*")


def azure_echoes(answered, deployment) -> bool:
    """The response's model is the deployment's own name, as sent (trimmed, any case): it names no model."""
    return (bool(answered) and bool(deployment)
            and str(answered).strip().lower() == str(deployment).strip().lower())


def azure_priced_as(asked: str | None, answered: str | None, zone: str | None, azure_model: str | None,
                    prices: "PriceTable | None", provider: str | None,
                    deployment: str | None = None) -> tuple[str | None, bool, bool, str | None]:
    """(the id an Azure request is priced by, azure/<zone>/<model id>; whether a declared model was passed
    over for a different model the response names; whether the declared model was priced in place of a
    response of its family that has no row, 3 below; the row the deployment's name is, when 1 priced the
    declared model of another row). In this order:
    1. the response names the deployment itself (`azure_echoes`, `deployment` being the deployment as
       sent; with no response model, the request's stands in): the declared model, when one is. When
       that name is itself a row of the table (`row_of`: exact, dated or cloud id) other than the
       declared model's, and a row of `provider`'s (or of no provider's), as a declared model must be,
       the fourth value is that row, so the caller can warn once per deployment that the declaration is
       likely a mistake (`azure_misnamed_warning`, #209); the price stays the declared one. A row of the
       other provider's is no model the deployment could be declared as, so it is not warned of;
    2. the response names a model the table has a row for (exact, dated or cloud id): that row, and
       unpriced when the row has no rate today (a promotion that ended);
    3. it names a model of a family the table lists but has no row for: the declared model's price, when
       its row is of that same family at the response's version or newer (`PriceTable.covers_in_family`:
       one of the rows the family approximation chooses among; #210), and the third value is True so
       the caller can warn of the substitution (`azure_substitution_warning`) once per deployment. The
       report's "priced at a related model's rate" note does not list such a row: the id priced is the
       declared model's exact row, and the ledger does not keep the model the response named (a declared
       row with no rate today leaves the request unpriced, as in 1 and 4). Otherwise, a response newer
       than the declared model included (likely a newer model than the deployment was declared with, one
       the table does not list yet), that family's nearest row, which the report does flag;
    4. the table cannot place it at all, or there is no response model: the declared model.
    The response's model is the request's when the response names none. A declared model whose row is
    another provider's than `provider` is never used. A declared model priced in 3 is not passed over."""
    zone = azure_zone(zone)
    model = answered or asked
    row = prices.row_of(azure_model)[1] if (prices is not None and azure_model) else None
    if row is not None and provider is not None and row.get("provider") not in (None, provider):
        azure_model = None  # another provider's rates: never priced on this request
    passed_over = substituted = False
    misnamed = None
    if azure_model and azure_echoes(model, deployment):
        if prices is not None:
            named, named_row = prices.row_of(str(model).strip().lower())
            if (named is not None and named != prices.row_of(azure_model)[0]
                    and (provider is None or named_row.get("provider") in (None, provider))):
                misnamed = named  # named like one model, declared as another (#209)
        model = azure_model
    elif azure_model and (not model or (prices is not None and prices.resolve(model, date.min)[0] is None)):
        model = azure_model
    elif azure_model and prices is not None:
        declared_key = prices.row_of(azure_model)[0]
        if (prices.row_of(model)[0] is None and declared_key is not None
                and prices.covers_in_family(model, declared_key)):
            # only the family matched, and the declared model is of it, at the response's version or newer
            model, substituted = azure_model, True
        else:
            passed_over = prices.resolve(model, date.min)[0] != declared_key
    return (f"azure/{zone}/{model}" if model else None), passed_over, substituted, misnamed


def priced_as(asked: str | None, answered: str | None, location: str | None = None, *,
              azure_zone_of: str | None = None, azure_model: str | None = None,
              prices: "PriceTable | None" = None, provider: str | None = None,
              deployment: str | None = None) -> str | None:
    """The id to price a request by. The model that answered, as the provider names it, since a
    gateway's fallback can answer with another model; but on Bedrock the answer names the model
    only (claude-sonnet-4-5-20250929), and the price depends on the endpoint that was called. So a
    Bedrock request is priced as the answering model on the requested endpoint. On Google Cloud no
    id names the endpoint: `location` is the one the request was sent to (from its URL, or the
    client's region), and a Claude model is priced as Google's resource name for it there
    (locations/<location>/publishers/anthropic/models/<model id>), a Gemini model likewise
    (.../publishers/google/models/<model id>). On Azure nothing names it
    either: `azure_zone_of` is the zone the request's deployment was declared in, and the request is
    priced as azure/<zone>/<model id>, `azure_model` (the model declared behind `deployment`)
    standing in as `azure_priced_as` says."""
    if azure_zone(azure_zone_of) is not None:
        return azure_priced_as(asked, answered, azure_zone_of, azure_model, prices, provider, deployment)[0]
    location = vertex_location(location)
    if location is not None:
        model = answered or asked
        if model and str(model).startswith("claude-"):
            return f"locations/{location}/publishers/anthropic/models/{model}"
        if model and str(model).startswith("gemini-"):  # Google's own models
            return f"locations/{location}/publishers/google/models/{model}"
        return model
    if not answered:
        return asked
    if not asked:
        return answered
    m = _BEDROCK_CLAUDE.search(asked)
    if m is None or bedrock_endpoint(asked) is None or not str(answered).startswith("claude-"):
        return answered
    prefix = (m.group("prefix") + ".") if m.group("prefix") else ""
    if bedrock_endpoint(asked) == "govcloud" and not prefix:
        return f"arn:aws-us-gov:bedrock:::foundation-model/anthropic.{answered}"
    return f"{prefix}anthropic.{answered}"


_CLAUDE_VERSION = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:[-.](\d{1,3}))?(?![\d])")  # (. : OpenRouter)


def _older_than_row(model: str, key: str | None) -> bool:
    """A Claude id priced at a newer version's row (no row of its own): that row's endpoint premium
    is the newer model's, not necessarily this one's."""
    a, b = _CLAUDE_VERSION.search(model or ""), _CLAUDE_VERSION.search(key or "")
    if not a or not b or a.group(1) != b.group(1):
        return False
    return (int(a.group(2)), int(a.group(3) or 0)) < (int(b.group(2)), int(b.group(3) or 0))


# The fields a row's `next` rates replace; the row's others (provider, premiums, flags, priced_since) carry over.
_PERIOD_FIELDS = RATE_FIELDS + ("long_prompt", "valid_until", "next", "source")
# The fields a `next` may hold.
_NEXT_FIELDS = RATE_FIELDS + ("long_prompt", "valid_from", "source", "note")


def next_rates(row: dict) -> dict | None:
    """The rates a row's `next` sets from its valid_from (the day after the row's valid_until): the row,
    with next's fields in place of its rates, long_prompt, dates and source (its note too, if next has
    one: else the row's, which describes both periods). None without a next.
    One period only: a next has no end and no next of its own (`_validate`)."""
    nxt = row.get("next")
    if not isinstance(nxt, dict):
        return None
    return {**{k: v for k, v in row.items() if k not in _PERIOD_FIELDS},
            **{k: v for k, v in nxt.items() if k in _NEXT_FIELDS}}


def _in_effect(row: dict, on: date) -> dict:
    """A row's rates on date `on`: its `next_rates` from their valid_from, else the row's own."""
    later = next_rates(row)
    return later if later is not None and on >= date.fromisoformat(later["valid_from"]) else row


def _scaled(rates: dict, factor: float) -> dict:
    """The rates multiplied by `factor`, the long-prompt tier too (the 12-hour cache write included); a
    string rate ("input") kept."""
    scaled = RATE_FIELDS
    out = {k: (round(v * factor, 6) if k in scaled and isinstance(v, (int, float)) and not isinstance(v, bool) else v)
           for k, v in rates.items()}
    lp = rates.get("long_prompt")
    if isinstance(lp, dict):
        out["long_prompt"] = {k: (round(v * factor, 6) if k in scaled and isinstance(v, (int, float))
                                  and not isinstance(v, bool) else v)
                              for k, v in lp.items()}
    return out


def _day(value) -> date | None:
    """A date written "2026-11-26" (dashes required: dates are compared as text too), else None."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _validate(name: str, rates: object, path: str) -> None:
    if not isinstance(rates, dict):
        raise ValueError(f"{path}: rates for {name!r} must be an object")
    lp = rates.get("long_prompt")
    for where, fields in ((name, rates), (f"{name}.long_prompt", lp if isinstance(lp, dict) else {})):
        for k in RATE_FIELDS:
            v = fields.get(k)
            # the string "input" (writes billed at the input rate) is any write rate's explicit choice
            if v is not None and not (isinstance(v, (int, float)) and v >= 0) \
                    and not (k.startswith("cache_write") and v == "input"):
                raise ValueError(f"{path}: {where}.{k} must be a non-negative number")
    for field_name in ("regional_premium", "govcloud_premium", "vertex_premium"):
        premium = rates.get(field_name)
        if premium is not None and (isinstance(premium, bool) or not isinstance(premium, (int, float)) or premium < 1):
            raise ValueError(f"{path}: {name}.{field_name} must be a number of at least 1")
    zones = rates.get("azure_premium")
    if zones is not None and (not isinstance(zones, dict) or any(
            zone not in AZURE_DATA_ZONES or (factor is not None and (isinstance(factor, bool)
                                                                  or not isinstance(factor, (int, float)) or factor < 1))
            for zone, factor in zones.items())):
        raise ValueError(f"{path}: {name}.azure_premium must be null or an object of zone factors, each a number "
                         f"of at least 1 or null (zones: {', '.join(AZURE_DATA_ZONES)})")
    since = rates.get("priced_since")
    if since is not None and _day(since) is None:
        raise ValueError(f"{path}: {name}.priced_since must be a date like \"2026-11-26\"")
    nxt = rates.get("next")
    if nxt is not None:
        # the rates from the day after valid_until: no gap, and no day priced twice
        until, start = _day(rates.get("valid_until")), _day(nxt.get("valid_from")) if isinstance(nxt, dict) else None
        if until is None or start != until + timedelta(1):
            raise ValueError(f"{path}: {name}.next must be an object whose valid_from is the day after "
                             f"{name}.valid_until")
        # only the rates change: the row's other fields carry over, and there is one period after the row's
        if other := sorted(set(nxt) - set(_NEXT_FIELDS)):
            raise ValueError(f"{path}: {name}.next may hold only rates, long_prompt, valid_from, source and note, "
                             f"not {', '.join(other)}")
        _validate(f"{name}.next", nxt, path)
