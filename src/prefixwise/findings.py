"""What the ledger means, in plain English: the findings behind `prefixwise report`,
`prefixwise run` and GET /api/v1/findings.

`findings()` returns data (every number from prefixwise.metrics); `render()` turns it
into a few sentences a person can act on: how much was served from cache, what the
waste cost, the fix for each cause, and what was expected.
"""

from __future__ import annotations

import re

from . import metrics
from .details import is_tool_wait, waited_plain
from .fixes import DETAIL_ADVICE, FINDING_ADVICE, FIX_ADVICE, FIX_STATUS
from .pricing import PriceTable

# Anthropic cache lifetimes, seconds: the default, and the 1-hour option (cache_control ttl "1h").
TTL_5M, TTL_1H = 300.0, 3600.0

# One sentence per cause: what happened, in words that do not need the docs.
CAUSE_PLAIN = {
    "none": "served from cache",
    "first_write": "first request of a session or a new conversation: nothing of its own to reuse yet",
    "model_switch": "switched model: each model has its own cache",
    "volatile_system": "the system prompt changed only in a date, time or id",
    "system_edit": "the system prompt was edited",
    "tool_reserialize": "the same tools were sent in a different order or format",
    "tool_catalog_change": "tools were added, removed or changed",
    "compaction_rewrite": "the conversation was compacted (summarised)",
    "history_edit": "earlier messages were rewritten",
    "tool_result_mutation": "an earlier tool result was re-rendered differently",
    "fork_boundary": "a forked session started from its parent's history",
    "param_rendered": "a request parameter that is part of the cached prefix changed",
    "below_min_prefix": "the prompt was too short for the provider to cache",
    "breakpoint_misplaced": "the cache breakpoint is missing, after volatile content, or left early while the stable prompt grew past it",
    "ttl_expired": "too long since the previous turn: the cache entry expired",
    "evicted": "the engine evicted the cached prefix (memory full)",
    "routing_miss": "nothing changed, but the request reached a machine without the cache",
    "retry_replay": "an identical request was retried and missed",
    "unknown": "the cause could not be determined",
}


# The why behind a cause (prefixwise.details), in words, with what to do where it is clear.
DETAIL_PLAIN = {
    "ttl_shortened": "asked for a 1-hour cache but the entry was kept for 5 minutes",
    "read_step_inferred": "inferred: shorter than one step of the cache, which this provider has only been seen to "
                          "read in whole steps on that model, its minimum not being known",
    "lookback_exceeded": "more than 20 content blocks since the last cached point; add a breakpoint at the "
                         "start of each turn",
    "markers_ignored": "cache_control was sent but nothing was cached; check that no gateway strips the markers",
    "sent_before_cache_written": "sent in parallel before the first request had cached the prefix; stagger them "
                                 "or warm the prefix first",
    "shared_prefix_not_reused": "another session had just cached the same tools and system prompt, yet nothing "
                                "was read",
    "volatile_prefix_at_start": "another session (a restart, or another user of the same prompt) had the same "
                                "tools and system prompt moments earlier except for a date, time or id in it, so "
                                "this one recomputed a prefix it could have shared",
    "thinking_stripped": "thinking blocks were removed from earlier messages",
    "cache_key_changed": "prompt_cache_key changed between turns",
    "session_header_dropped": "the worker runs session radix cache, but the session was sent only in an "
                              "x-session-id header, which SGLang does not read, so its KV was evicted first",
    "whitespace_only": "only whitespace changed (a formatter or serializer re-formatting it?)",
    "provider_switched": "the same model id was answered by another model: the provider or a gateway switched it, "
                         "not the request",
    "wait_tool_added": "the async tools wait tool was added to tools partway through the conversation",
    "wait_outlasted_cache": "the cache expired before Claude's wait call (async tools) was answered",
}


# Details under an expected cause that still have something to fix: printed with their fix.
DETAIL_FIX = {
    "volatile_prefix_at_start": "Move the value that changes per session (a timestamp, an id) out of the system "
                                "prompt to the end of the prompt; a timestamp can also be set once per day. Then a "
                                "restarted or parallel session shares the cached tools and system prompt.",
    **DETAIL_ADVICE,
}


BILL_PARTS = (("cache_read", "cache re-reads"), ("input", "new input"), ("cache_write", "cache writes"),
              ("output", "output"))


def bill(ledger, since: float | None = None, until: float | None = None) -> dict | None:
    """Where the dollars went, over priced requests that carry the cost split (ledger schema 7
    or later): {"cache_read", "input", "cache_write", "output"} in USD, "total", "requests" (with a
    split) and "requests_priced". None when no request has a split. cache_read is the floor: on a
    long, well-cached session it is most of the bill, though no miss caused it."""
    row = metrics.query(ledger, ["cost_cache_read_usd", "cost_input_usd", "cost_cache_write_usd", "cost_output_usd",
                                 "requests_cost_split", "requests_priced"], since=since, until=until)
    r = row[0] if row else {}
    if not r.get("requests_cost_split"):
        return None
    out = {"cache_read": r["cost_cache_read_usd"] or 0.0, "input": r["cost_input_usd"] or 0.0,
           "cache_write": r["cost_cache_write_usd"] or 0.0, "output": r["cost_output_usd"] or 0.0}
    out["total"] = sum(out.values())
    out["requests"], out["requests_priced"] = r["requests_cost_split"], r["requests_priced"] or 0
    return out


def hit_rate_if_fixed(s: dict) -> float | None:
    """The share of prompt tokens served from the cache had every avoidable miss been fixed:
    (cached + avoidable) / prompt, over the same requests. Avoidable tokens are, by definition, the
    part of each wasteful request's reusable prefix the cache did not serve, so fixing the cause
    moves exactly them from uncached to cached; everything else (new content each turn, legitimate
    misses, unexplained ones) stays as it is. A prediction: measured, a fix realised 97.5% to 99.9%
    of what was predicted (experiments/e4), and a real run predicted at 87.1% read 87.1% with the
    fixes on (experiments/demo/2026-11-10-optimize-real-run.md). None without usage."""
    prompt, cached, avoidable = s.get("prompt_tokens") or 0, s.get("cached_tokens") or 0, s.get("avoidable_tokens") or 0
    if prompt <= 0:
        return None
    return min(1.0, (cached + avoidable) / prompt)


def ceiling_line(s: dict) -> str | None:
    """'Fixing these would take the share served from cache from 74.6% to 87.1%; ...', said after the
    list of avoidable causes ("could take ... up to", when part of it is an upper bound:
    `avoidable_upper_bound`). None when there is nothing avoidable, or too little to show."""
    pair = from_to(s.get("cache_hit_rate"), s.get("cache_hit_rate_if_fixed"), 1) if s.get("avoidable_tokens") else None
    if pair is None:
        return None
    bounded = bool((s.get("avoidable_upper_bound") or {}).get("requests"))
    verb, upto = ("could take", "up to ") if bounded else ("would take", "")
    return (f"Fixing these {verb} the share served from cache from {pair[0]} to {upto}{pair[1]}; "
            "the rest is new content each turn, misses with a legitimate cause and misses whose cause "
            "is not known.")


def avoidable_upper_bound(ledger, since: float | None = None, until: float | None = None) -> dict:
    """The avoidable tokens that are an upper bound: on a provider that reports no cache writes (every API
    but Anthropic's, as a rule), what the previous turn left in the cache is not known, so a waste verdict
    counts the whole previous prompt as reusable (ledger.avoidable_for_turn). A provider that keeps less (seen
    live on 2026-12-08: an OpenAI-compatible API that read 6,336 tokens every turn, bug or no bug) would have
    resent part of it anyway. Whether the figure was capped depends on the previous turn, as the collector
    decides it (ledger.held_for_turn: Anthropic, or a previous turn that reported a write): here, the previous
    row of the same session on the same model. {"requests", "tokens"}: the waste rows whose previous turn left
    no known amount, and their tokens."""
    where, args = metrics._where(None, since, until)
    with ledger.reader() as conn:
        n, tokens = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(avoidable_tokens), 0) FROM ("
            " SELECT avoidable_tokens, provider, recorded_at,"
            "  LAG(cache_write_tokens) OVER (PARTITION BY session_id, model ORDER BY id) AS prev_writes"
            " FROM entries)"
            f"{where}{' AND' if where else ' WHERE'} avoidable_tokens > 0 AND provider != 'anthropic'"
            " AND COALESCE(prev_writes, 0) = 0", args).fetchone()
    return {"requests": n, "tokens": tokens}


def share_pct(share: float, decimals: int = 0) -> str:
    """A share as a percentage, rounded, but never up to 100% when it is not (99.6% is "99%")."""
    import math

    scale = 10 ** decimals
    v = round(share * 100 * scale) / scale
    if share < 1 and v >= 100:
        v = math.floor(share * 100 * scale) / scale
    return f"{v:.{decimals}f}%"


def from_to(now: float | None, fixed: float | None, decimals: int = 0) -> tuple[str, str] | None:
    """The current and the if-fixed share, printed together at one precision: the current share
    rounded (never up to 100% when it is not), the if-fixed one rounded down (a prediction is never
    rounded up into a promise), with as many decimals as it takes, up to two, for the second to be
    above the first. None when the gain is too small to show that way."""
    import math

    if now is None or fixed is None:
        return None
    for d in range(decimals, 3):
        scale = 10 ** d
        n = float(share_pct(now, d)[:-1])  # as the headline prints it
        f = math.floor(fixed * 100 * scale + 1e-9) / scale
        if f > n and (f < 100 or fixed >= 1):
            return f"{n:.{d}f}%", f"{f:.{d}f}%"
    return None


def _share(v: float, total: float) -> str:
    p = v / total
    return "<1%" if 0 < p < 0.005 else f"{p:.0%}"


def bill_line(b: dict | None, short: bool = False) -> str | None:
    """One sentence on where the dollars went; None without a split or with nothing billed."""
    if not b or not b.get("total"):
        return None
    parts = [(label, b[key]) for key, label in BILL_PARTS if b[key]]
    partial = b["requests"] < b["requests_priced"]
    if short:
        return ("bill" + (f" ({b['requests']} of {b['requests_priced']} priced requests)" if partial else "") + ": "
                + ", ".join(f"{_share(v, b['total'])} {label}" for label, v in parts))
    text = "Where the bill went: " + ", ".join(f"{label} {_usd(v)} ({_share(v, b['total'])})" for label, v in parts)
    if partial:
        text += f" ({b['requests']} of {b['requests_priced']} priced requests; older rows have no split)"
    return text + "."


def floor_advice(b: dict | None) -> str | None:
    """When re-reading cached context is the biggest part of the bill, say where the lever is."""
    if not b or not b.get("total"):
        return None
    if b["cache_read"] >= max(b["input"], b["cache_write"], b["output"]) and b["cache_read"] > 0:
        return ("The largest part re-reads context the cache already holds, so a better hit rate would not lower it: "
                "the lever is how much context each turn re-reads (a new session for a new task, compacting at "
                "task boundaries, shorter tool results).")
    return None


def _details(ledger, cause: str, window: dict) -> list[dict]:
    rows = metrics.query(ledger, ["requests"], by="detail", filters={"cause": cause}, **window)
    return sorted(({"detail": r["detail"], "what": DETAIL_PLAIN.get(r["detail"], r["detail"]),
                    "requests": r["requests"]} for r in rows if r["detail"] and r["requests"]),
                  key=lambda d: -d["requests"])


def ttl_advice(ledger, since: float | None = None, until: float | None = None,
               prices: PriceTable | None = None) -> list[dict]:
    """Per Anthropic model: could the 1-hour cache have paid on this ledger?

    Each row's own cache lifetime is in `cache_ttl_seconds` (schema 5). Kept by 1 hour: the
    ttl_expired misses on the 5-minute cache whose entry was less than an hour old (counted from when
    the turn that wrote it was sent; from its end on rows older than schema 9), except ttl_shortened
    (they asked for 1 hour already). Under 1 hour their rewrites would have been reads (saved);
    every other 5-minute write is billed at the 1-hour rate instead (extra). Writes already on
    1 hour cost nothing more; rows without a known lifetime (older ledgers, OpenAI) are left out.
    Part of each rewrite is new tail that would be written anyway, so saved - extra is an upper
    bound on what 1 hour gains: when it is not positive, 1 hour cannot pay. A model without both
    write rates is left out (never a guessed price). Rates at the long-prompt tier where the
    row's prompt is in it."""
    if prices is None:
        try:
            prices = PriceTable.load()
        except (OSError, ValueError):
            return []
    clauses, args = ["provider = 'anthropic'", "cause IS NOT NULL"], []
    if since is not None:
        clauses.append("recorded_at >= ?")
        args.append(since)
    if until is not None:
        clauses.append("recorded_at < ?")
        args.append(until)
    # The entry's age (since the turn that wrote it was sent) is what a lifetime is counted against;
    # rows from before schema 9 have only the idle gap.
    sql = (f"SELECT model, prompt_tokens, COALESCE(cache_write_tokens, 0), cause, "
           f"COALESCE(cache_age_seconds, gap_seconds), cache_ttl_seconds, detail FROM entries "
           f"WHERE {' AND '.join(clauses)}")
    with ledger.reader() as conn:
        rows = conn.execute(sql, args).fetchall()
    acc: dict = {}
    for model, prompt, writes, cause, age, ttl, detail in rows:
        r = prices.rates_for(model)
        if r is None:
            continue
        r = prices._tier(r, prompt or 0)
        w5, w1, read = r.get("cache_write_5m"), r.get("cache_write_1h"), r.get("cache_read")
        if not all(isinstance(x, (int, float)) for x in (w5, w1, read)):
            continue
        a = acc.setdefault(model, {"misses": 0, "saved": 0.0, "extra": 0.0})
        if cause == "ttl_expired" and ttl == TTL_5M and age is not None and age <= TTL_1H \
                and detail != "ttl_shortened":  # asked for 1 hour already: the downgrade is the problem
            a["misses"] += 1
            a["saved"] += writes * (w5 - read) / 1e6
        elif ttl == TTL_5M and detail != "ttl_shortened":  # on 1 hour already, or unknown: not counted
            a["extra"] += writes * (w1 - w5) / 1e6
    out = [{"model": m, "misses": a["misses"], "saved_at_most_usd": round(a["saved"], 6),
            "extra_write_cost_usd": round(a["extra"], 6), "pays": a["saved"] > a["extra"]}
           for m, a in acc.items() if a["misses"]]
    return sorted(out, key=lambda x: -(x["saved_at_most_usd"] - x["extra_write_cost_usd"]))


def unread_writes(ledger, since: float | None = None, until: float | None = None) -> list[dict]:
    """Per model: cache writes that the next turn of the same conversation left unread (it replaced
    the prefix, or let it expire, and read nothing). The provider charged the write rate for tokens no one read: the surcharge
    above sending them uncached is money caching cost rather than saved. Not part of avoidable
    cost (fixing the miss saves it too); shown so the price of a freshly written, then invalidated,
    prefix is visible."""
    clauses, args = ["unread_write_tokens > 0"], []
    if since is not None:
        clauses.append("recorded_at >= ?")
        args.append(since)
    if until is not None:
        clauses.append("recorded_at < ?")
        args.append(until)
    sql = (f"""SELECT model, COUNT(*), SUM(unread_write_tokens), SUM(unread_write_cost),
                      SUM(CASE WHEN unread_write_cost IS NOT NULL THEN 1 ELSE 0 END)
               FROM entries WHERE {" AND ".join(clauses)} GROUP BY model ORDER BY 3 DESC""")
    with ledger.reader() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [{"model": m, "requests": n, "tokens": tok, "surcharge_usd": cost, "priced": priced}
            for m, n, tok, cost, priced in rows]


def expiry_waits(ledger, since: float | None = None, until: float | None = None) -> list[dict]:
    """The ttl_expired misses by what their conversation was waiting on (LedgerEntry.waited_on): how many,
    what they sent again above a cache read (over the requests that carry a priced figure: `priced`), and the
    median wait (metrics: gap_seconds_p50). Says why a cache had time to expire: a tool that runs longer
    than the cache lasts, a person away, a background job. Empty when no expiry carries a label (a source
    that does not record it, rows from before schema 14). Costliest first, "not known" last."""
    import sqlite3
    try:
        rows = metrics.query(ledger, ["requests", "missed_cost_usd", "requests_missed_priced", "gap_seconds_p50"],
                             by="waited_on", filters={"cause": "ttl_expired"}, since=since, until=until)
    except sqlite3.OperationalError:  # no waited_on column: an older ledger, read as it is
        return []
    if not any(r["waited_on"] for r in rows):
        return []
    out = [{"waited_on": r["waited_on"], "what": waited_plain(r["waited_on"]), "requests": r["requests"],
            "missed_usd": r["missed_cost_usd"], "priced": r["requests_missed_priced"] or 0,
            "median_gap_seconds": r["gap_seconds_p50"]} for r in rows if r["requests"]]
    out.sort(key=lambda x: (x["waited_on"] is None, -(x["missed_usd"] or 0), -x["requests"]))
    return out


def instructions_uncached(ledger, since: float | None = None, until: float | None = None) -> list[dict]:
    """Per model: the instructions_uncached finding (OpenAI Responses, GPT-6.2 and later): top-level
    instructions, the previous turn's, billed uncached beside a read prefix, which a leading developer
    message would have read from the cache. An estimate of their tokens, and what they cost above a cache
    read. Avoidable, beside the causes' avoidable tokens (never also in them); each item carries the fix."""
    clauses, args = ["instructions_uncached_tokens > 0", "error IS NULL"], []
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
    sql = (f"""SELECT model, COUNT(*), SUM(instructions_uncached_tokens), SUM(instructions_uncached_cost),
                      SUM(CASE WHEN instructions_uncached_cost IS NOT NULL THEN 1 ELSE 0 END)
               FROM entries WHERE {" AND ".join(clauses)} GROUP BY model ORDER BY 3 DESC""")
    import sqlite3
    try:
        with ledger.reader() as conn:
            rows = conn.execute(sql, args).fetchall()
    except sqlite3.OperationalError:  # a ledger from before schema 12, read as it is
        return []
    fix = FINDING_ADVICE["instructions_uncached"]["fix"]
    return [{"model": m, "requests": n, "tokens": tok, "cost_usd": cost, "priced": priced, "fix": fix}
            for m, n, tok, cost, priced in rows]


_SESSION_ROWS = ("id", "session_id", "provider", "model", "request_id", "cause", "legit", "cached_tokens",
                 "recorded_at", "cache_ttl_seconds", "rebuild_basis", "rebuild_overhang_tokens", "rebuild_tokens",
                 "rebuild_cost", "compaction_shrink_tokens", "compaction_saving_cost", "cache_markers_from")
# What each figure of a history edit's output stands on (prefixwise.compaction): where the changed block starts
# and the shrink are estimated from block sizes, so everything derived from them is an estimate too; the later
# turns that read from the cache are counted.
_EDIT_LABELS = {"overhang_tokens": "estimate", "rebuild_tokens": "estimate", "premium_usd": "estimate",
                "shrink_tokens": "estimate", "saving_per_turn_usd": "estimate", "break_even_turns": "estimate",
                "later_turns": "measured", "saved_usd": "estimate", "paid_back_after": "estimate"}


def history_edits(ledger, since: float | None = None, until: float | None = None,
                  now: float | None = None) -> list[dict]:
    """Each history edit (prefixwise.compaction) recorded in the window, in time order: its session and turn
    there, its cause (`ttl_expired` when the cache had expired before it), the rebuild overhang (tokens before
    the first changed block written again instead of read; None when unknown or free), the whole rebuild and
    its premium, the shrink and what it saves per later turn, what the figures stand on (`basis`, and
    `labels`: measured or estimate, per figure), whether they are part of the row's avoidable tokens
    (`within_avoidable`: a wasteful cause, whose avoidable tokens already count what was rewritten), and
    whether the edit paid back over the later turns of its session on its model (compaction.settle; `now`,
    or `until`, or the time of the call, says whether the cache has expired since the last of them; with no
    stated lifetime, by the one this ledger has learned, prefixwise.lifetime). An edit with no session id has
    no later turns known to be its own: listed, settled as unknown. `fix`: the breakpoint advice, where the
    request carried breakpoints (none where the overhang is unknown), naming LiteLLM's injection points when
    LiteLLM placed the markers. Never prompt text: counts the edge recorded."""
    import sqlite3
    import time

    from .compaction import UNKNOWN, settle
    from .lifetime import from_ledger

    clauses, args = ["rebuild_basis IS NOT NULL", "error IS NULL"], []
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
    later = "error IS NULL" + (" AND recorded_at < ?" if until is not None else "")
    sql = (f"SELECT {', '.join(_SESSION_ROWS)} FROM entries WHERE {later} AND (session_id IN "
           f"(SELECT session_id FROM entries WHERE {' AND '.join(clauses)}) "
           f"OR (session_id IS NULL AND {' AND '.join(clauses)})) "
           "ORDER BY recorded_at IS NULL, recorded_at, id")
    try:
        with ledger.reader() as conn:
            rows = [dict(zip(_SESSION_ROWS, r)) for r in
                    conn.execute(sql, ([until] if until is not None else []) + args + args).fetchall()]
    except sqlite3.OperationalError:  # a ledger from before schema 13, read as it is
        return []
    if not rows:
        return []
    now = now if now is not None else until if until is not None else time.time()
    learned = from_ledger(ledger, until=until)
    fix = FINDING_ADVICE["rebuild_overhang"]["fix"]
    turns: dict = {}
    lanes: dict = {}  # (session, model) -> its rows, in time order
    for r in rows:
        if r["session_id"] is not None:
            lanes.setdefault((r["session_id"], r["model"]), []).append(r)
    at: dict = {}
    out = []
    for r in rows:
        lane = (r["session_id"], r["model"])
        if r["session_id"] is not None:
            turns[r["session_id"]] = turns.get(r["session_id"], 0) + 1
            at[lane] = at.get(lane, -1) + 1
        if r["rebuild_basis"] is None or (since is not None and (r["recorded_at"] or 0) < since):
            continue
        after = lanes[lane][at[lane] + 1:] if r["session_id"] is not None else []
        settled = settle(r, after, now, learned.get((r["provider"], r["model"])))
        if r["session_id"] is None and settled["status"] in ("paid back", "not paid back", "pending"):
            settled = {**settled, "status": UNKNOWN, "paid_back_after": None}
        free = r["cause"] == "ttl_expired"
        visible = r["rebuild_overhang_tokens"] is not None and not free
        litellm = r["cache_markers_from"] == "litellm"
        out.append({"session": r["session_id"], "model": r["model"], "request_id": r["request_id"],
                    "turn": turns.get(r["session_id"]), "cause": r["cause"],
                    "within_avoidable": r["legit"] == 0 and r["cause"] != "ttl_expired",
                    "overhang_tokens": r["rebuild_overhang_tokens"], "rebuild_tokens": r["rebuild_tokens"],
                    "premium_usd": r["rebuild_cost"], "shrink_tokens": r["compaction_shrink_tokens"],
                    "saving_per_turn_usd": r["compaction_saving_cost"], "basis": r["rebuild_basis"],
                    "labels": dict(_EDIT_LABELS), "markers_from": r["cache_markers_from"], **settled,
                    "fix": (fix + (FINDING_ADVICE["rebuild_overhang"]["litellm"] if litellm else ""))
                    if visible else None})
    return out


_AZURE_PRICED = re.compile(r"^azure/(?:global|us|eu|apac)/")


def _priced_by(ledger, since: float | None, until: float | None) -> dict:
    """For each model (column) that has priced rows recorded with a `priced_model` (Azure's, where the
    column is the deployment): {"ids": the ids those rows were priced by, "plain": whether the model also
    has priced rows without one}. {} on a ledger from before schema 10."""
    clauses, args = ["cost IS NOT NULL"], []
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
    import sqlite3
    try:
        with ledger.reader() as conn:
            rows = conn.execute(f"SELECT DISTINCT model, priced_model FROM entries WHERE {' AND '.join(clauses)}",
                                args).fetchall()
    except sqlite3.OperationalError:  # no priced_model column: an older ledger, read as it is
        return {}
    out: dict = {}
    plain = {m for m, p in rows if p is None}
    for model, priced in rows:
        if priced is not None:
            out.setdefault(model, {"ids": set(), "plain": model in plain})["ids"].add(priced)
    return out


def findings(ledger, since: float | None = None, until: float | None = None,
             prices: PriceTable | None = None) -> dict:
    """The facts a person needs, for the whole ledger or a time window."""
    window = {"since": since, "until": until}
    s = metrics.summary(ledger, **window)
    by_cause = metrics.query(ledger, ["requests", "prompt_tokens", "cached_tokens", "avoidable_tokens",
                                      "avoidable_cost_usd", "requests_wasteful", "missed_tokens",
                                      "missed_cost_usd", "requests_missed", "requests_missed_priced"],
                             by="cause", **window)
    waste, expected, unexplained = [], [], []
    for r in by_cause:
        cause = r["cause"]
        if cause is None or not r["requests"] or cause == "none":
            continue
        item = {"cause": cause, "what": CAUSE_PLAIN.get(cause, cause), "requests": r["requests"],
                "avoidable_tokens": r["avoidable_tokens"], "avoidable_cost_usd": r["avoidable_cost_usd"],
                # what an expected miss sent again and what that cost: not waste, but on the bill
                "missed_tokens": r["missed_tokens"], "missed_cost_usd": r["missed_cost_usd"],
                "requests_missed": r["requests_missed"], "requests_missed_priced": r["requests_missed_priced"],
                "details": _details(ledger, cause, window)}
        if cause == "unknown":  # not known to be expected, nor waste
            unexplained.append(item)
        elif r["avoidable_tokens"]:
            advice = FIX_ADVICE.get(cause, {})
            item["fix"] = advice.get("fix")
            item["proxy_fix"] = advice.get("toggle")
            item["fix_status"] = FIX_STATUS.get(advice.get("toggle") or "", {}).get("status")
            waste.append(item)
        else:
            expected.append(item)
    waste.sort(key=lambda x: -x["avoidable_tokens"])
    expected.sort(key=lambda x: (-(x["missed_cost_usd"] or 0), -(x["missed_tokens"] or 0), -x["requests"]))  # what cost most first
    table = prices or PriceTable.load(None)
    unpriced, approximate, earlier_rate, expired = [], [], [], []
    priced_by = _priced_by(ledger, since, until)  # Azure rows: {deployment: {ids priced}}; the rest have none
    for row in metrics.query(ledger, ["requests", "requests_priced", "prompt_tokens"], by="model", **window):
        model = row["model"]
        if not model or not row["requests"]:
            continue
        # its row's rate has ended, and a request in the window was recorded after that: it is not priced
        if (ended := table.ended(model)) and _recorded_after(ledger, model, ended, since, until):
            expired.append((model, ended))
        if not row["requests_priced"]:  # from the rows, as they were priced: not from today's table
            if row["prompt_tokens"]:  # (none of its responses reported usage: counted below, not a missing rate)
                unpriced.append(model)
            continue
        for priced in sorted(priced_by.get(model, {}).get("ids", ())):
            # On Azure the model column is the deployment: what was priced is the model the response named
            # (or the one declared behind the deployment), in its zone.
            key, _, approx = table.resolve(priced)
            name = _AZURE_PRICED.sub("", priced)
            if approx and (model if name == model else f"{model} ({name})", key) not in approximate:
                approximate.append((model if name == model else f"{model} ({name})", key))
        if model in priced_by and not priced_by[model]["plain"]:
            continue  # only Azure rows: their model column was not what was priced
        key, rates, approx = table.resolve(model)
        if approx:
            approximate.append((model, key))
        elif rates and rates.get("priced_since"):
            # Its own rates joined the table on that date. Rows priced before it used a related
            # model's rate, and stored costs are kept as computed then (docs/DATA.md).
            clauses, args = ["model = ?", "cost IS NOT NULL", "price_as_of < ?"], [model, rates["priced_since"]]
            for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
                if val is not None:
                    clauses.append(f"{col} {op} ?")
                    args.append(val)
            with ledger.reader() as conn:
                n = conn.execute("SELECT COUNT(*) FROM entries WHERE " + " AND ".join(clauses), args).fetchone()[0]
            if n:
                earlier_rate.append((model, n, rates["priced_since"]))
    from .classifier import CACHE_NOT_REPORTED
    clauses, args = ["cause = 'unknown'", _starts_with("evidence")], [CACHE_NOT_REPORTED, CACHE_NOT_REPORTED]
    # Answered requests whose response reported no usage: they have no cost, whatever the table holds.
    silent, silent_args = ["error IS NULL", "cost IS NULL", "prompt_tokens = 0"], []
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
            silent.append(f"{col} {op} ?")
            silent_args.append(val)
    with ledger.reader() as conn:
        not_reported = conn.execute("SELECT COUNT(*) FROM entries WHERE " + " AND ".join(clauses), args).fetchone()[0]
        no_usage = conn.execute("SELECT COUNT(*) FROM entries WHERE " + " AND ".join(silent), silent_args).fetchone()[0]
    errors = metrics.query(ledger, ["requests_failed"], by="error", **window)
    statuses = metrics.query(ledger, ["requests_failed"], by="status", **window)
    summary = {k: s[k] for k in ("requests", "requests_failed", "prompt_tokens", "cached_tokens",
                                 "cache_hit_rate", "avoidable_tokens", "avoidable_share",
                                 "cost_usd", "avoidable_cost_usd", "requests_priced",
                                 "missed_tokens", "missed_cost_usd",
                                 "tasks_successful", "tokens_per_successful_task")}
    summary["cache_hit_rate_if_fixed"] = hit_rate_if_fixed(summary)
    summary["avoidable_upper_bound"] = avoidable_upper_bound(ledger, since, until)
    return {"summary": summary,
            "waste": waste, "expected": expected, "unexplained": unexplained,
            "rejected_credentials": sum(x["requests_failed"] or 0 for x in statuses if x["status"] in (401, 403)),
            "failures": [{"error": e["error"], "requests": e["requests_failed"]}
                         for e in errors if e["error"] and e["requests_failed"]],
            "ttl": ttl_advice(ledger, prices=table, **window),
            "unread_writes": unread_writes(ledger, **window),
            "instructions_uncached": instructions_uncached(ledger, **window),
            "history_edits": history_edits(ledger, **window),
            "expiry_waits": expiry_waits(ledger, **window),
            "unpriced_models": sorted(unpriced), "approximate_prices": sorted(approximate),
            "expired_prices": sorted(expired),  # (model, valid_until) of the rows whose rate has ended
            # of those, the models today's table has a row for: these requests were not priced when recorded
            "unpriced_listed": sorted(listed := [m for m in unpriced if table.row_of(m)[1] is not None]),
            # ... and of those, the models whose unpriced requests were all recorded before the row's priced_since
            "unpriced_before_row": sorted(m for m in listed if _recorded_before_row(ledger, m, table, since, until)),
            "no_usage_requests": no_usage, "priced_at_an_earlier_rate": sorted(earlier_rate),
            "bill": bill(ledger, **window),
            "cache_not_reported": not_reported,
            "unexplained_share": unexplained_share(ledger, since, until),
            "observed_lifetimes": observed_lifetimes(ledger, since, until),
            "tasks": task_costs(ledger, since, until)}


def _recorded_after(ledger, model: str, day: str, since: float | None, until: float | None) -> bool:
    """Whether a request of `model` in the window was recorded after the date `day` (from midnight UTC
    of the next day): one its row's rate, valid until `day`, no longer covered."""
    from datetime import date, datetime, time, timedelta, timezone
    cut = datetime.combine(date.fromisoformat(day) + timedelta(days=1), time(), timezone.utc).timestamp()
    clauses, args = ["model = ?", "recorded_at >= ?"], [model, cut]
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
    with ledger.reader() as conn:
        return conn.execute("SELECT EXISTS (SELECT 1 FROM entries WHERE " + " AND ".join(clauses) + ")",
                            args).fetchone()[0] == 1


def _recorded_before_row(ledger, model: str, table: PriceTable, since: float | None, until: float | None) -> bool:
    """Whether every unpriced request of `model` (answered, with usage, no cost) was recorded before the date its
    row joined the table (`priced_since`): then the table of the day had no row for it. False when the row has
    no such date, so the ledger cannot tell (a row older than the field, or one from a price file)."""
    from datetime import datetime, timezone
    row = table.row_of(model)[1] or {}
    joined = row.get("priced_since")
    if not joined:
        return False
    cut = datetime.fromisoformat(joined).replace(tzinfo=timezone.utc).timestamp()
    clauses, args = ["model = ?", "cost IS NULL", "error IS NULL", "prompt_tokens > 0"], [model]
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
    where = " AND ".join(clauses)
    with ledger.reader() as conn:
        total, before = conn.execute(f"SELECT COUNT(*), SUM(CASE WHEN recorded_at IS NULL OR recorded_at < ? THEN 1 "
                                     f"ELSE 0 END) FROM entries WHERE {where}", [cut, *args]).fetchone()
    return bool(total) and before == total


def task_costs(ledger, since: float | None = None, until: float | None = None) -> dict | None:
    """What the tasks with a recorded outcome cost, and what a success cost: the unit a person
    decides by. None when no task with requests in the window has an outcome.

    A task's tokens and dollars are those of its requests that got a verdict (as in
    prefixwise.metrics), and with a window only of its requests inside it (`window_only`).
    `tasks_cut` counts the tasks that also have requests outside the window: they cost more than
    is counted here. The cost of a success includes
    the failed tasks: they were paid for too. Dollars are given only when every such request is
    priced; a partial sum would understate them. The avoidable dollars need more: a request can be
    priced and its avoidable part not (a price file with no cache-read rate), and then they are not
    given either. `unresolved` counts the tasks that have requests and no outcome yet: they are in
    none of the sums here."""
    clauses, args = [], []
    for op, val in ((">=", since), ("<", until)):
        if val is not None:
            clauses.append(f"recorded_at {op} ?")
            args.append(val)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = f"(SELECT *, ({metrics.OK}) AS ok FROM entries{where})"
    with ledger.reader() as conn:
        by_outcome = conn.execute(
            f"""SELECT t.success, COUNT(DISTINCT t.task_id), SUM(e.ok),
                       SUM(CASE WHEN e.ok AND e.cost IS NOT NULL THEN 1 ELSE 0 END),
                       SUM(CASE WHEN e.ok THEN e.cost END),
                       SUM(CASE WHEN e.ok THEN e.prompt_tokens + COALESCE(e.completion_tokens, 0) END)
                FROM {rows} e JOIN tasks t ON e.task_id = t.task_id GROUP BY t.success""", args).fetchall()
        if not by_outcome:
            return None
        causes = conn.execute(
            f"""SELECT e.cause, SUM(e.avoidable_tokens), SUM(e.avoidable_cost),
                       SUM(CASE WHEN e.avoidable_cost IS NULL THEN 1 ELSE 0 END)
                FROM {rows} e JOIN tasks t ON e.task_id = t.task_id
                WHERE e.ok AND e.avoidable_tokens > 0 GROUP BY e.cause""", args).fetchall()
        unresolved = conn.execute(
            f"""SELECT COUNT(DISTINCT task_id) FROM entries{where}{' AND' if where else ' WHERE'} task_id IS NOT NULL
                AND task_id != '' AND task_id NOT IN (SELECT task_id FROM tasks)""", args).fetchone()[0]
        cut = 0
        if where:  # resolved tasks counted here that also have requests outside the window, with a
            # verdict (a failed request is in none of the sums, so leaving it out changes nothing); a
            # row with no time (written before 0.3.1) is outside every window
            cut = conn.execute(
                f"""SELECT COUNT(DISTINCT task_id) FROM entries
                    WHERE (recorded_at IS NULL OR NOT ({' AND '.join(clauses)})) AND ({metrics.OK})
                    AND task_id IN (SELECT task_id FROM tasks)
                    AND task_id IN (SELECT task_id FROM entries{where})""", args + args).fetchone()[0]
    got = {bool(r[0]): r for r in by_outcome}
    zero = (None, 0, 0, 0, None, None)
    ok, bad = got.get(True, zero), got.get(False, zero)
    both = lambda i: (ok[i] or 0) + (bad[i] or 0)  # noqa: E731
    all_priced = both(3) == both(2)  # every request with a verdict has a cost (none at all: nothing was spent)
    successful, tokens = ok[1], both(5)
    # The avoidable dollars are known when the requests are priced and every avoidable row has its own.
    avoidable_known = all_priced and not any(c[3] for c in causes)
    avoidable_tokens = sum(c[1] for c in causes)
    causes = [(c[0], c[1], max(0.0, c[2] or 0.0), c[3]) for c in causes]  # (an odd price file: never negative)
    avoidable_cost = sum(c[2] for c in causes) if avoidable_known else None
    out = {"resolved": ok[1] + bad[1], "successful": successful, "failed": bad[1], "unresolved": unresolved,
           "window_only": since is not None or until is not None, "tasks_cut": cut,
           "tokens": tokens, "tokens_failed": bad[5] or 0,
           "tokens_per_successful": tokens / successful if successful else None,
           "avoidable_tokens": avoidable_tokens,
           "cost_usd": both(4) if all_priced else None,
           "cost_failed_usd": (bad[4] or 0) if all_priced else None,
           "cost_per_successful_usd": both(4) / successful if all_priced and successful else None,
           "avoidable_cost_usd": avoidable_cost,
           "top_waste": None}
    if causes:
        # The cause that wasted most: by dollars where they are known, else by tokens. `share` is
        # its part of the avoidable total in that same unit.
        size = (lambda c: c[2]) if avoidable_known else (lambda c: c[1])
        total = avoidable_cost if avoidable_known else avoidable_tokens
        top = max(causes, key=lambda c: (size(c), c[1], c[0]))
        out["top_waste"] = {"cause": top[0], "what": CAUSE_PLAIN.get(top[0], top[0]), "avoidable_tokens": top[1],
                            "avoidable_cost_usd": top[2] if avoidable_known else None,
                            "share": size(top) / total if total else None}
    return out


def _turns(n: int) -> str:
    return f"{n:,} later turn{'' if n == 1 else 's'}"


def _small(x: float) -> str:
    """Dollars, with a sum too small for four decimals said as such, not as $0.0000."""
    return "under $0.0001" if 0 < x < 0.00005 else _usd(x)


def _tasks(t: dict | None, span: str = "window") -> list[str]:
    """The report's lines on what a finished task cost. `span` names what a time window is to the
    reader: "window" for `report --since`, "run" for the summary `prefixwise run` prints."""
    if not t:
        return []
    n, ok, bad = t["resolved"], t["successful"], t["failed"]
    dollars = t["cost_usd"] is not None
    spent = _small(t["cost_usd"]) if dollars else f"{_n(t['tokens'])} tokens"
    here = f" in this {span}" if t["tasks_cut"] else ""
    head = f"Tasks: {n:,} with an outcome, {ok:,} succeeded."
    if not ok:
        head = f"Tasks: {n:,} with an outcome, none succeeded: {spent} spent on {'it' if n == 1 else 'them'}{here}."
    else:
        each = (f"{_small(t['cost_per_successful_usd'])} ({_n(t['tokens_per_successful'])} tokens)" if dollars
                else f"{_n(t['tokens_per_successful'])} tokens")
        head += f" Each success cost {each}{here}"
        if bad:
            lost = t["cost_failed_usd"] if dollars else t["tokens_failed"]
            total = t["cost_usd"] if dollars else t["tokens"]
            head += (f", the {'failed task' if bad == 1 else f'{bad:,} failed tasks'} included: "
                     f"{'it was' if bad == 1 else 'they were'} "
                     f"{_small(lost) if dollars else _n(lost) + ' tokens'} of the {spent} spent"
                     + (f" ({share_pct(lost / total)})" if total else ""))
        head += "."
    lines = [head]
    w = t["top_waste"]
    if w and t["avoidable_tokens"]:
        if t["avoidable_cost_usd"] is not None and t["cost_usd"]:
            per = f"{_small(t['avoidable_cost_usd'] / ok)} a success, " if ok else ""
            amount = f"{per}{share_pct(t['avoidable_cost_usd'] / t['cost_usd'])} of what they cost"
        else:  # no dollars for them, or tasks that cost nothing (a model priced at zero)
            amount = f"{_n(t['avoidable_tokens'])} tokens" + (
                " (their dollars are not known: a rate is missing for them)"
                if dollars and t["avoidable_cost_usd"] is None else "")
        part = ("" if w["share"] is None else "Most of it: " if w["share"] > 0.5
                else f"The largest part ({share_pct(w['share'])}): ")
        lines.append(f"  Avoidable on these tasks: {amount}." + (f" {part}{w['what']}." if part else ""))
    if not dollars:
        lines.append("  No dollars: not every request of these tasks is priced.")
    if t["tasks_cut"]:
        m = t["tasks_cut"]
        lines.append(f"  {m:,} of these tasks also {'have' if m != 1 else 'has'} requests outside this {span}, which are "
                     f"not counted: {'they' if m != 1 else 'it'} cost more than this.")
    if t["unresolved"]:
        m = t["unresolved"]
        lines.append(f"  {m:,} more task{'s have' if m != 1 else ' has'} requests and no outcome yet, and "
                     f"{'are' if m != 1 else 'is'} not counted here: prefixwise task ID --success (or --failure).")
    return lines


def observed_lifetimes(ledger, since: float | None = None, until: float | None = None) -> list[dict]:
    """How long caches with no stated TTL were seen to last, per provider and model (prefixwise.lifetime):
    observed in this ledger, not a promise of the provider's."""
    from .lifetime import from_ledger
    return [{"provider": p, "model": m, "alive_up_to_seconds": o.alive_up_to, "cold_from_seconds": o.cold_from,
             "hits": o.hits, "colds": o.colds, "what": o.describe()}
            for (p, m), o in sorted(from_ledger(ledger, since, until).items())]


def _starts_with(col: str) -> str:
    """SQL for `col` starting with the next bound parameter (bind it twice). Evidence can have text
    appended after the classifier's own (an interleaved conversation, a detail), so never `=`."""
    return f"substr({col}, 1, length(?)) = ?"


def unexplained_share(ledger, since: float | None = None, until: float | None = None) -> dict | None:
    """The misses whose cause is not known, as a share of all misses and of the prompt tokens the
    misses left uncached; None when there are none.

    A miss is a request that got a response (no error) and a cause other than `none`. An `unknown`
    request is left out of both sides when it is not known to be a miss at all: the server reports no
    cached-token count, the provider returned no usage, it continues a response this proxy never saw,
    or its session's latest turn was forgotten for the snapshot budget (it may well have been a hit)."""
    from .classifier import CACHE_NOT_REPORTED, FORGOTTEN_PARENT, UNSEEN_PARENT
    sw = _starts_with("COALESCE(evidence, '')")
    not_judged = f"(cause = 'unknown' AND (COALESCE(prompt_tokens, 0) <= 0 OR {sw} OR {sw} OR {sw}))"
    uncached = "MAX(0, COALESCE(prompt_tokens, 0) - COALESCE(cached_tokens, 0))"
    clauses = ["error IS NULL", "cause IS NOT NULL", "cause != 'none'", f"NOT {not_judged}"]
    args: list = [CACHE_NOT_REPORTED, CACHE_NOT_REPORTED, UNSEEN_PARENT, UNSEEN_PARENT,
                  FORGOTTEN_PARENT, FORGOTTEN_PARENT]
    for col, op, val in (("recorded_at", ">=", since), ("recorded_at", "<", until)):
        if val is not None:
            clauses.append(f"{col} {op} ?")
            args.append(val)
    sql = (f"SELECT COUNT(*), COALESCE(SUM({uncached}), 0), "
           f"COALESCE(SUM(CASE WHEN cause = 'unknown' THEN 1 ELSE 0 END), 0), "
           f"COALESCE(SUM(CASE WHEN cause = 'unknown' THEN {uncached} ELSE 0 END), 0) "
           f"FROM entries WHERE " + " AND ".join(clauses))
    with ledger.reader() as conn:
        total, total_tokens, n, tokens = conn.execute(sql, args).fetchone()
    if not n or not total:
        return None
    return {"requests": n, "of_misses": total, "share_of_misses": n / total,
            "uncached_tokens": tokens, "of_uncached_tokens": total_tokens,
            "share_of_uncached_tokens": (tokens / total_tokens) if total_tokens else None}


def _usd(x) -> str:
    if x is None:
        return "-"
    return f"${x:,.2f}" if abs(x) >= 1 or x == 0 else f"${x:.4f}"  # cents need precision


def _missed(e: dict, bill) -> str:
    """What an expected miss cost, for the report: the tokens sent again that the cache had held, their
    cost above a cache read, and its share of the bill. Empty when the ledger has no such figure (a
    cause it is not computed for, rows from before 0.12.9)."""
    tokens, cost = e.get("missed_tokens"), e.get("missed_cost_usd")
    if not tokens:
        return ""
    # The figure covers the requests that have one, which can be fewer than the cause's count (a
    # prompt that had also changed, a previous turn of unknown size, rows from an older version),
    # and the dollars cover the priced ones among those: say so when the numbers differ.
    n, with_figure, priced = e.get("requests") or 0, e.get("requests_missed") or 0, e.get("requests_missed_priced") or 0
    scope = f"on {with_figure:,} of them, " if with_figure and with_figure != n else ""
    money = ""
    if cost and cost >= 0.00005:  # (a sum that would print as $0.0000 says nothing)
        money = (f", {_usd(cost)} more than reading them"
                 + (f" on the {priced:,} that {'is' if priced == 1 else 'are'} priced"
                    if priced and priced != with_figure else "")
                 + (f", {_share(cost, bill)} of the bill" if bill else ""))
    return f" ({scope}{_n(tokens)} tokens the cache had held were sent again{money})"


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _expiry_note(f: dict, s: dict) -> str:
    """When expiry cost a large share of the bill (10% or more), the "no avoidable waste" line says so:
    not waste, but the first thing to look at."""
    bill = s.get("cost_usd")
    expired = next((e for e in f.get("expected") or [] if e.get("cause") == "ttl_expired"), None)
    cost = (expired or {}).get("missed_cost_usd")
    if not bill or not cost or cost < 0.1 * bill:
        return ""
    priced, n = expired.get("requests_missed_priced") or 0, expired.get("requests") or 0
    scope = f" (on the {priced:,} of {n:,} with a priced figure)" if priced != n else ""
    return (f" But the cache expired between turns often enough to cost {_share(cost, bill)} of the bill{scope}: "
            "not waste, but the first thing to look at (below: what the conversations were waiting on).")


def _req(n: int) -> str:
    return f"{n:,} request{'s' if n != 1 else ''}"


def _n(x) -> str:
    return "-" if x is None else f"{x:,.0f}"


def render(f: dict, command: str = "serve", headline: bool = True) -> str:
    """Plain sentences from findings(). `command` is how the user runs the proxy
    (serve or run), so the advice names a command they can type. `headline=False` leaves out the
    totals line, for a caller that has printed them already (render_share)."""
    s = f["summary"]
    if not s["requests"] and not s["requests_failed"]:
        return ("No requests recorded yet. Point your agent's base URL at the proxy, or run it with "
                "`prefixwise run -- <your agent>`.")
    lines = []
    if not s["requests"]:
        lines.append(f"No request got a response with usage: {_n(s['requests_failed'])} failed.")
    else:
        hit = s["cache_hit_rate"]
        head = f"{_req(s['requests'])}, {_n(s['prompt_tokens'])} prompt tokens"
        if hit is not None:
            head += f", {share_pct(hit)} served from cache"
        partial = s["requests_priced"] and s["requests_priced"] < s["requests"]
        if s["requests_priced"]:
            head += f". Cost {_usd(s['cost_usd'])}"
            if partial:
                head += f" ({s['requests_priced']} of {s['requests']} requests priced)"
        if headline:
            lines.append(head + ".")
        # Without the headline (import prints the short block first, with the split), the advice only.
        for extra in ((bill_line(f.get("bill")) if headline else None), floor_advice(f.get("bill"))):
            if extra:
                lines.append(extra)
        if f.get("approximate_prices"):
            lines.append("Priced at a related model's rate: " + "; ".join(f"{m} as {k}" for m, k in f["approximate_prices"])
                         + " (add the exact rates with --prices FILE).")
        if f.get("priced_at_an_earlier_rate"):
            lines.append("Priced before the model had its own rates, at a related model's: " + "; ".join(
f"{n:,} request{'' if n == 1 else 's'} on {m} (recorded before the table of {since})"
                for m, n, since in f["priced_at_an_earlier_rate"])
                + ". Stored costs are kept as computed then.")
        ended = {m for m, _ in f.get("expired_prices") or ()}  # said once, by "Price ended" below
        listed = set(f.get("unpriced_listed") or ()) - ended  # (a newer findings dict; an older one lists none)
        missing = [m for m in f.get("unpriced_models") or [] if m not in listed and m not in ended]
        if missing:
            lines.append("Not priced: " + ", ".join(missing)
                         + " (not in the price table: `prefixwise prices` shows the table, --prices FILE adds rates).")
        before = set(f.get("unpriced_before_row") or ()) & listed
        for names, why in (
                (sorted(before), "recorded before the price table had {rows}; stored costs are kept as computed then"),
                (sorted(listed - before), "the price table now has {rows}; these requests were not priced when "
                                          "recorded, by an older table without {the} or because {the} did not price "
                                          "them: a rate that had ended, a service tier, modality or cache write "
                                          "{the} does not price, or a Gemini call recorded in another provider's "
                                          "usage shape")):
            if names:
                one = len(names) == 1
                lines.append("Not priced: " + ", ".join(names) + " (" + why.format(
                    rows="a row for it" if one else "a row for each", the="the row" if one else "its row") + ").")
        if f.get("expired_prices"):
            lines.append("Price ended: " + ", ".join(f"{m} on {d}" for m, d in f["expired_prices"])
                         + f" ({'its' if len(f['expired_prices']) == 1 else 'their'} requests since are not priced: "
                         "update prefixwise or pass --prices FILE).")
        if f.get("no_usage_requests"):
            n = f["no_usage_requests"]
            lines.append(f"No cost for {n:,} request{'' if n == 1 else 's'} whose response{'' if n == 1 else 's'} "
                         "reported no usage.")
        if f["waste"]:
            waste_usd = ""
            if s["requests_priced"]:
                waste_usd = f" ({_usd(s['avoidable_cost_usd'])}{', priced requests only' if partial else ''})"
            bound = s.get("avoidable_upper_bound") or {}
            whole = bound.get("tokens") and bound["tokens"] >= (s["avoidable_tokens"] or 0)
            lines.append(f"Avoidable: {'at most ' if whole else ''}{_n(s['avoidable_tokens'])} tokens{waste_usd}, "
                         f"{(s['avoidable_share'] or 0):.1%} of prompt tokens. Fix these, biggest first:")
            if bound.get("requests"):
                part = "All" if whole else f"{_n(bound['tokens'])} tokens"
                lines.append(f"  ({part} of this, on providers that report no cache writes, is an upper bound: it "
                             "assumes the provider would have kept the whole previous prompt, and one that keeps less "
                             "would have resent part of it anyway.)")
            for i, w in enumerate(f["waste"], 1):
                cost = f", {_usd(w['avoidable_cost_usd'])}" if w["avoidable_cost_usd"] is not None else ""
                lines.append(f"  {i}. {w['what'].capitalize()} ({_req(w['requests'])}, "
                             f"{_n(w['avoidable_tokens'])} tokens{cost}).")
                for d in w.get("details") or []:
                    lines.append(f"     {d['requests']} of these: {d['what']}.")
                    if d["detail"] in DETAIL_FIX:
                        lines.append(f"     For those: {DETAIL_FIX[d['detail']]}")
                if w.get("fix"):
                    lines.append(f"     Fix: {w['fix']}")
                if w.get("proxy_fix"):
                    lines.append(f"     Prefixwise can do it for you: prefixwise {command} --fix {w['proxy_fix']}"
                                 + (f" ({w['fix_status']})" if w.get("fix_status") else ""))
            # Not after `prefixwise run`: that run was already behind the proxy, where --fix works.
            if command != "run" and any(w.get("proxy_fix") for w in f["waste"]):
                from .fixes import FIX_WHERE
                lines.append(f"  ({FIX_WHERE})")
            ceiling = ceiling_line(s)
            if ceiling:
                lines.append(ceiling)
        elif f["unexplained"] and sum(u["requests"] for u in f["unexplained"]) > (f.get("cache_not_reported") or 0):
            lines.append("No avoidable waste found among the misses whose cause is known." + _expiry_note(f, s))
        elif f["unexplained"]:
            lines.append("No avoidable waste found in the prompts." + _expiry_note(f, s))
        else:
            lines.append("No avoidable waste found: every miss had a legitimate cause." + _expiry_note(f, s))
    blind = f.get("cache_not_reported") or 0
    if blind:
        lines.append(f"This server does not report cached tokens ({_req(blind)} with an unchanged prompt): Ollama "
                     "and many llama.cpp builds leave the count out, so the share served from cache above is not "
                     "known, not zero. Prefixwise still names every change to the prompt. With vLLM, start it with "
                     "--enable-prompt-tokens-details.")
    if f["unexplained"] and sum(u["requests"] for u in f["unexplained"]) > blind:
        n = sum(u["requests"] for u in f["unexplained"]) - blind
        share = f.get("unexplained_share")
        if share:
            n = share["requests"]
            tok = (f", {_n(share['uncached_tokens'])} of {_n(share['of_uncached_tokens'])} uncached prompt tokens "
                   f"({share['share_of_uncached_tokens']:.1%})" if share["share_of_uncached_tokens"] is not None else "")
            lines.append(f"Cause not determined for {n:,} of {share['of_misses']:,} misses "
                         f"({share['share_of_misses']:.1%}){tok} (`prefixwise report --detail` shows the evidence).")
        else:
            lines.append(f"Cause not determined for {n} request{'s' if n != 1 else ''} "
                         "(`prefixwise report --detail` shows the evidence).")
    if f["expected"]:
        parts = [f"{e['requests']:,} x {e['what']}{_missed(e, s.get('cost_usd'))}" for e in f["expected"][:4]]
        lines.append("Expected misses (not waste): " + "; ".join(parts) + ".")
        for e in f["expected"]:
            for d in e.get("details") or []:
                lines.append(f"  {d['requests']} x {e['what'].split(':')[0]}: {d['what']}.")
                if d["detail"] in DETAIL_FIX:
                    lines.append(f"     Fix: {DETAIL_FIX[d['detail']]}")
    expiry_groups = f.get("expiry_waits") or []
    if expiry_groups:
        parts = []
        for w in expiry_groups[:6]:
            said = [_req(w["requests"])]
            if w["missed_usd"]:
                said.append(_usd(w["missed_usd"]) + (f" on the {w['priced']:,} priced" if w["priced"] != w["requests"]
                                                      else ""))
            if w["median_gap_seconds"] is not None:
                said.append(f"median wait {_duration(w['median_gap_seconds'])}")
            parts.append(f"{w['what']} ({', '.join(said)})")
        rest = expiry_groups[6:]
        if rest:
            parts.append(f"{len(rest)} more ({_req(sum(w['requests'] for w in rest))}; report --json lists them)")
        lines.append("What the conversation was waiting on when its cache expired (inferred from the requests or "
                     "the session log; the dollars are what was sent again above a cache read): " + "; ".join(parts) + ".")
        if any(is_tool_wait(w["waited_on"]) for w in expiry_groups):
            lines.append("  A tool that runs longer than the cache lasts makes the turn after it miss every time: "
                         "a shorter run, or running it while the conversation goes on, keeps the cache.")
    unread = f.get("unread_writes") or []
    if unread:
        tok = sum(u["tokens"] for u in unread)
        n = sum(u["requests"] for u in unread)
        priced = [u for u in unread if u["priced"] == u["requests"] and u["surcharge_usd"] is not None]
        line = (f"Cache writes never read: {_n(tok)} tokens were written to the cache, and the next turn of the "
                f"same conversation replaced the prefix before reading them ({_req(n)})")
        if priced:
            line += (f"; the write surcharge on them cost {_usd(sum(u['surcharge_usd'] for u in priced))} above "
                     "sending them uncached" + ("" if len(priced) == len(unread) else ", priced models only"))
        lines.append(line + ". Fixing the misses above saves this too; it is not counted twice.")
    found = f.get("instructions_uncached") or []
    if found:
        tok, n = sum(i["tokens"] for i in found), sum(i["requests"] for i in found)
        priced = [i for i in found if i["priced"] == i["requests"] and i["cost_usd"] is not None]
        line = (f"Top-level instructions billed uncached (OpenAI Responses, GPT-6.2 and later): about {_n(tok)} "
                f"tokens, an estimate, on {_req(n)} whose prefix was read")
        if priced:
            line += (f", {_usd(sum(i['cost_usd'] for i in priced))} above a cache read"
                     + ("" if len(priced) == len(found) else ", priced models only"))
        lines.append(line + ". Avoidable, beside the causes above, never counted in them.")
        lines.append(f"  Fix: {found[0]['fix']}")
    edits = f.get("history_edits") or []
    over = [c for c in edits if c["overhang_tokens"]]
    if over:
        waste = [c for c in over if c["within_avoidable"]]
        legit = [c for c in over if not c["within_avoidable"]]
        said = []
        if waste:
            said.append(f"Rebuild overhang: of the avoidable tokens above, about "
                        f"{_n(sum(c['overhang_tokens'] for c in waste))} were rewritten before the edit because of "
                        f"breakpoint placement ({_req(len(waste))} with a history_edit or tool_result_mutation: "
                        "unchanged tokens before the first changed block, with no breakpoint's entry closer to it; "
                        "a part of those avoidable tokens, not added to them).")
        if legit:
            said.append(f"{'Announced compactions' if waste else 'Rebuild overhang: announced compactions'} "
                        f"(compaction_rewrite, not waste) on {_req(len(legit))} rewrote about "
                        f"{_n(sum(c['overhang_tokens'] for c in legit))} unchanged tokens before the first changed "
                        "block, because no breakpoint's entry sat closer to it.")
        lines.append(" ".join(said) + " An estimate: the cache read is measured, where each changed block starts "
                     "is estimated from block sizes.")
        fixes = [c["fix"] for c in over if c["fix"]]
        lines.append(f"  Fix: {max(fixes, key=len)}")
    unseen = [c for c in edits if c["overhang_tokens"] is None and c["cause"] != "ttl_expired"]
    if unseen:
        lines.append(f"History edits with the rebuild overhang unknown: {_req(len(unseen))} on a cache whose "
                     "breakpoints Prefixwise cannot see (no cache_control: OpenAI, Gemini), or with no cached-token "
                     "count; their rebuild and payback are below where the usage allows.")
    shrunk = [c for c in edits if c["status"] not in ("no shrink", None)]
    if shrunk:
        lines.append("Compactions (history edits that shortened the prompt), weighed over the later turns of their "
                     "session: the one-time rebuild above the read rate against reading fewer tokens on every later "
                     "turn. Estimates from block sizes and the provider's read and write counts; a wasteful edit's "
                     "rebuild is part of the avoidable cost above, not added to it:")
        for c in shrunk[:5]:
            where = f"  {c['session']} turn {c['turn']}: " if c["session"] is not None else "  (no session): "
            if c["status"] == "unknown" and c["rebuild_tokens"] is None:
                lines.append(f"{where}reads about {_n(c['shrink_tokens'])} fewer tokens on every later turn; the "
                             "server reports no cached-token count, so what it rewrote is not known")
                continue
            if c["status"] == "free":
                lines.append(f"{where}free: made after the cache had expired, so it rewrote nothing extra; reads "
                             f"about {_n(c['shrink_tokens'])} fewer tokens on every later turn")
                continue
            head = (f"{where}rewrote about {_n(c['rebuild_tokens'])} tokens"
                    + (f" ({_n(c['overhang_tokens'])} of them before the change)" if c["overhang_tokens"] else "")
                    + f" to read about {_n(c['shrink_tokens'])} fewer on every later turn")
            if c["status"] == "unpriced":
                lines.append(f"{head}; not priced (no rates for {c['model']})")
                continue
            even = c["break_even_turns"]
            cost = (f" ({_usd(c['premium_usd'])} once, {_small(c['saving_per_turn_usd'])} saved a turn, "
                    + ("no premium)" if even == 0 else f"break-even after {_turns(even)})" if even is not None
                       else "a saving too small to break even)"))
            n, seen = c["paid_back_after"], _turns(c["later_turns"])
            verdict = ("paid back at once: the rebuild cost nothing above a read" if c["status"] == "paid back" and n == 0
                       else f"paid back after {_turns(n)}" if c["status"] == "paid back"
                       else f"not paid back: {seen} read from the cache before it expired or was rebuilt"
                       if c["status"] == "not paid back"
                       else f"not settled yet: {seen} so far" if c["status"] == "pending"
                       else f"{seen} so far; whether the cache has expired since is not known (no stated or learned "
                            "lifetime)")
            lines.append(f"{head}{cost}: {verdict}")
        if len(shrunk) > 5:
            lines.append(f"  ... and {len(shrunk) - 5} more (prefixwise report --json)")
    for t in f.get("ttl") or []:
        n = t["misses"]
        head = (f"{n} {t['model']} request{'s' if n != 1 else ''} missed because the 5-minute cache had expired, "
                "within the hour: a 1-hour cache (cache_control ttl \"1h\") would have kept "
                f"{'them' if n != 1 else 'it'}. ")
        if t["pays"]:
            lines.append(head + f"It would save at most {_usd(t['saved_at_most_usd'])} and cost "
                         f"{_usd(t['extra_write_cost_usd'])} more in cache writes: worth trying, and "
                         "worth measuring (part of each saving is new content that is written anyway).")
        else:
            lines.append(head + f"But it would cost {_usd(t['extra_write_cost_usd'])} more in cache writes and "
                         f"save at most {_usd(t['saved_at_most_usd'])}: it cannot pay, keep the 5-minute cache.")
    for o in f.get("observed_lifetimes") or []:
        use = []
        if o["alive_up_to_seconds"] is not None:
            use.append("an unchanged prompt that came back short within it is counted as a routing miss")
        if o["cold_from_seconds"] is not None:
            use.append("one that came back short past it as an expiry")
        lines.append(f"Observed cache lifetime, {o['model']} ({o['provider']}): {o['what']}. Seen in this ledger, "
                     f"not a promise of the provider's; {', and '.join(use)}.")
    if f["failures"]:
        parts = [f"{x['requests']} x {x['error']}" for x in f["failures"]]
        lines.append("Failed requests (no verdict): " + ", ".join(parts) + ".")
        if any(x["error"] == "prefixwise_proxy_error" for x in f["failures"]):
            lines.append("  prefixwise_proxy_error: Prefixwise got no usable answer from the upstream (it could not be "
                         "reached, timed out, or broke off). The client was sent the reason in a 502; check the "
                         "upstream URL the proxy printed when it started.")
    if f.get("rejected_credentials"):
        lines.append("The provider rejected the credentials (401/403). Prefixwise passes your agent's own API key "
                     "through; an agent signed in with a subscription instead of an API key (for example Codex "
                     "with a ChatGPT login) cannot be routed through a proxy.")
    lines.extend(_tasks(f.get("tasks"), span="run" if command == "run" else "window"))
    return "\n".join(lines)


def render_share(f: dict, since_label: str | None = None) -> str:
    """A short block for pasting into a chat or a thread: the headline numbers, a pricing note when
    the dollars are partial or approximate, the top cause and its fix, the unread writes. Counts and
    dollars only; no prompt text exists to leak. At most ten lines."""
    s = f["summary"]
    if not s["requests"]:
        return "prefixwise: no requests recorded yet."
    lines = ["prefixwise" + (f" ({since_label})" if since_label else "")]
    hit = f"{share_pct(s['cache_hit_rate'])} from cache" if s["cache_hit_rate"] is not None else "cache hit rate unknown"
    head = f"{_req(s['requests'])}, {_n(s['prompt_tokens'])} prompt tokens, {hit}"
    if s["requests_priced"]:
        head += f", {_usd(s['cost_usd'])}"
    lines.append(head)
    split = bill_line(f.get("bill"), short=True)
    if split:
        lines.append(split)
    notes = []
    if s["requests_priced"] and s["requests_priced"] < s["requests"]:
        notes.append(f"{s['requests_priced']} of {s['requests']} requests priced")
    if f.get("approximate_prices"):
        notes.append("priced at a related model's rate: " + ", ".join(f"{m} as {k}" for m, k in f["approximate_prices"]))
    ended = f.get("expired_prices") or []
    if unpriced := [m for m in f.get("unpriced_models") or [] if m not in {e for e, _ in ended}]:
        notes.append("not priced: " + ", ".join(unpriced))
    if ended:
        notes.append("price ended: " + ", ".join(f"{m} on {d}" for m, d in ended))
    if notes:
        lines.append("pricing: " + "; ".join(notes))
    if f["waste"]:
        w = f["waste"][0]
        cost = f" ({_usd(s['avoidable_cost_usd'])})" if s["requests_priced"] else ""
        bound = s.get("avoidable_upper_bound") or {}  # (an upper bound in part, or whole: ceiling_line)
        at_most = "at most " if bound.get("tokens") and bound["tokens"] >= (s["avoidable_tokens"] or 0) else ""
        upto = "up to " if bound.get("requests") else ""
        lines.append(f"avoidable: {at_most}{_n(s['avoidable_tokens'])} tokens{cost}, {(s['avoidable_share'] or 0):.0%} of the prompt"
                     + (", {} to {}{} from cache if fixed".format(pair[0], upto, pair[1])
                        if (pair := from_to(s.get("cache_hit_rate"), s.get("cache_hit_rate_if_fixed"))) else ""))
        lines.append(f"top cause: {w['what']} ({_req(w['requests'])})")
        if w.get("fix"):
            lines.append(f"fix: {w['fix']}")
    elif f["unexplained"] and sum(u["requests"] for u in f["unexplained"]) > (f.get("cache_not_reported") or 0):
        lines.append("no avoidable waste among the misses whose cause is known")
    elif f["unexplained"]:
        lines.append("no avoidable waste in the prompts")
    else:
        lines.append("no avoidable waste: every miss had a legitimate cause")
    if share := f.get("unexplained_share"):
        lines.append(f"cause not determined: {share['requests']:,} of {share['of_misses']:,} misses "
                     f"({share['share_of_misses']:.1%})")
    if f.get("cache_not_reported"):
        lines.append("this server does not report cached tokens: the share served from cache is not known")
    unread = f.get("unread_writes") or []
    if unread:
        tok = sum(u["tokens"] or 0 for u in unread)
        usd = sum(u["surcharge_usd"] or 0 for u in unread)
        lines.append(f"cache writes never read back: {_n(tok)} tokens" + (f" ({_usd(usd)} write surcharge)" if usd else ""))
    lines.append("pip install prefixwise  ·  github.com/tejachavali/prefixwise")
    return "\n".join(lines)
