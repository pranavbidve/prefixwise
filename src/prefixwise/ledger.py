"""Efficiency ledger (SQLite).

Headline metric: tokens per successful task, defined as all tokens
(prompt + completion) spent on resolved tasks, failed ones included,
divided by the number of successful tasks. A request belongs to a task
through task_id; a task is resolved once its outcome is recorded
(set_task_outcome). Requests with no task_id, and tasks still in
progress, are left out rather than guessed. Cost is a secondary column.
Avoidable tokens are priced from versioned provider rate tables; if a
rate is unknown, cost is None, never invented.

Predicted vs realised savings: a fix toggle ships as "recommended" on
predicted savings and graduates to "proven" only after realised savings
are measured with task success held flat (realised >= 50% of predicted
over 50 requests, success flat).

Reuse-adjusted saving is a *model*, not a verified fact:
k = write multiplier / (1 - read multiplier), e.g. Anthropic 5-min
1.25/0.9 ~= 1.4 reads, OpenAI 12h 2.5/0.9 ~= 2.8. The read multiplier
is model-dependent, so 0.9 is not universal; label it as a model.
"""

from __future__ import annotations

import time

import atexit
import json
import os
import sqlite3
import sys
import threading
import weakref
from collections import deque
from dataclasses import astuple, dataclass, fields

SCHEMA_VERSION = 15
# Seconds the ledger's writer thread waits for another row before it ends (the next row starts it
# again); the most rows one commit takes; and the most rows queued: past it, `record` commits the
# queue itself (a disk that stalls slows the caller down, as before the writer, rather than fill memory).
WRITER_IDLE = 1.0
WRITE_BATCH = 1000
WRITE_QUEUE = 10_000


@dataclass
class LedgerEntry:
    session_id: str
    agent_id: str
    provider: str
    model: str
    cause: str
    prompt_tokens: int
    cached_tokens: int
    avoidable_tokens: int
    avoidable_cost: float | None
    task_success: bool | None = None  # if set with task_id, records the task outcome
    legit: bool | None = None
    native_reason: str | None = None
    classifier_version: str = "2.0"
    task_id: str | None = None
    request_id: str | None = None
    completion_tokens: int = 0
    fixes: str | None = None  # comma-separated proxy fixes that rewrote this request
    cost: float | None = None  # USD for the whole request; None = a rate was unknown, or no usage was reported
    price_as_of: str | None = None  # date of the price table that priced it
    # Schema 3 (docs/DATA.md): facts observed for every request, failures included.
    status: int = 200  # upstream HTTP status; >= 400 rows have no verdict and no tokens
    error: str | None = None  # short error class for failed requests
    api: str | None = None  # chat | responses | messages
    stream: bool | None = None
    uncached_tokens: int | None = None  # prompt tokens neither read from nor written to the cache
    cache_write_tokens: int | None = None  # prompt tokens written to the cache (all TTLs)
    latency_ms: float | None = None  # upstream time (to the last byte for streams)
    overhead_ms: float | None = None  # Prefixwise's own processing time
    gap_seconds: float | None = None  # since this session's previous turn on this model
    evidence: str | None = None  # why the verdict was given (Prefixwise's words, never prompt text)
    secondary_causes: str | None = None  # comma-separated
    divergence_role: str | None = None  # where the prompt first changed: system, tools, messages, ...
    divergence_index: int | None = None  # block index of that first change
    # Schema 4: the why behind the cause, where the evidence allows (prefixwise.details):
    # ttl_shortened, lookback_exceeded, markers_ignored, sent_before_cache_written,
    # shared_prefix_not_reused, thinking_stripped, cache_key_changed, host_restored,
    # output_rerendered, volatile_prefix_at_start, session_header_dropped, whitespace_only,
    # provider_switched, read_step_inferred, wait_tool_added, wait_outlasted_cache.
    detail: str | None = None
    # Schema 5: this request's own cache lifetime: what its write was granted or what it asked for
    # (Anthropic 300 or 3600; an X-Prefixwise-Cache-Ttl header; None when unknown, as on OpenAI).
    cache_ttl_seconds: float | None = None
    # Schema 6: a miss that read nothing, right after the previous turn wrote the prefix to the
    # cache: those tokens were written (at the write rate) and never read. The surcharge paid
    # for writing them above sending them uncached; None when unpriced or not applicable.
    unread_write_tokens: int | None = None
    unread_write_cost: float | None = None
    # Schema 7: where `cost` went (USD, summing to it; None on unpriced and older rows). cache_read is the
    # re-read of what was already cached: on a well-cached long session, most of the bill.
    cost_cache_read: float | None = None
    cost_input: float | None = None
    cost_cache_write: float | None = None
    cost_output: float | None = None
    # Schema 8: 1 when this turn showed the cache still holding an unchanged prefix after its idle gap,
    # 0 when such a prefix came back short (prefixwise.lifetime learns lifetimes from them); None otherwise.
    lifetime_evidence: int | None = None
    # Schema 9: seconds from when the compared turn was SENT to when this request was sent: the age of
    # the cache entry this request could read, which a stated TTL is compared with. `gap_seconds` is
    # the idle time (from that turn's end). None with no compared turn on this model, and on older rows.
    cache_age_seconds: float | None = None
    # Schema 9: what an expected miss cost. On an expiry (`ttl_expired`) of a prompt that had not
    # changed, where what the previous turn left in the cache is known: the tokens it had left that
    # this turn sent again, and what they cost above reading them (USD). Not waste, so not in
    # `avoidable_*`: nothing in the request was wrong. None on every other row, and on older rows.
    missed_tokens: int | None = None
    missed_cost: float | None = None
    # Schema 10: the id the request was priced by, where `model` is not it: on Azure, `model` is the
    # deployment as sent, and the request is priced as the model the response named (or the one declared
    # behind the deployment) in its zone (azure/<zone>/<model id>). What the report's "priced at a related
    # model's rate" note reads for such rows. None on every other row, and on older rows.
    priced_model: str | None = None
    # Schema 11: where inside the first changed block (divergence_role/index) the change is, when that
    # block is a system prompt or a tool of 2 KB or more and both turns were fingerprinted by one
    # process: the byte offset and length, in the block's canonical JSON, of the first segment that
    # differs (prefixwise.fingerprint.segment_span). None otherwise, and on older rows.
    divergence_offset: int | None = None
    divergence_span: int | None = None
    # Schema 12: a finding beside the verdict, never a cause. OpenAI's Responses API on a model that appends
    # top-level `instructions` after `input` (GPT-6.2 and later) bills them uncached on every request; when
    # they were the compared turn's and the cache read this request's prefix, a leading developer message
    # would have been read from the cache. An estimate of those tokens (their share of the request's bytes
    # times its prompt tokens, never more than its uncached tokens less the cause's avoidable_tokens, so no
    # token is counted twice) and what they cost above a cache read (USD). Avoidable, but kept out of
    # `avoidable_*`, which belong to the cause. None on every other row, and on older rows.
    instructions_uncached_tokens: int | None = None
    instructions_uncached_cost: float | None = None
    # Schema 13: what a history edit cost (prefixwise.compaction), on the edit's own row. The rebuild
    # overhang: tokens before the first changed block that were written to the cache again instead of read,
    # because no cached point sat closer to the change (a breakpoint's placement). The rebuild: every token
    # of what the previous turn had cached that was written again (the overhang, then the edited part as it
    # now is), and its premium, what writing them cost above reading them (USD; 0 when the cache had expired
    # before the edit: everything was written again anyway). The shrink: how many fewer tokens every later
    # turn reads (an estimate from block sizes; 0 or less when the edit did not shorten the prompt), and what
    # that saves per later turn at the read rate (USD). All are estimates (where the changed block starts, and
    # the shrink, come from block sizes); `rebuild_basis` says what the rest stands on: "measured" (the
    # provider's read and write counts), "estimate" (no write count: what the previous turn held is taken as
    # its whole prompt) or "unknown" (no read count: the other columns are None). On a wasteful edit the
    # overhang, the rebuild and its cost are capped at the row's avoidable tokens and cost, of which they are a
    # part. The report weighs them over the later turns (findings.history_edits). None on every other row, and
    # on older rows.
    rebuild_overhang_tokens: int | None = None
    rebuild_tokens: int | None = None
    rebuild_cost: float | None = None
    compaction_shrink_tokens: int | None = None
    compaction_saving_cost: float | None = None
    rebuild_basis: str | None = None
    # Schema 13: who placed the request's cache markers, when not the client ("litellm": LiteLLM's
    # cache_control_injection_points, seen by the LiteLLM callback). Named in the rebuild overhang's fix.
    cache_markers_from: str | None = None
    # Schema 14: what the conversation was waiting on before this request, from what came in since its previous
    # response: "tool:<name>" (tool results, named by the call they answer; "tool" when the name is not known
    # or not a plain identifier), "message" (a user message: a person, another agent or a notice, which a
    # request does not tell apart), and from Claude Code's logs, which do, "person", "parent_agent" (a
    # parent agent's message to a subagent), "agent" (another agent's message: a subagent reporting back) or
    # "background_task" (a background job's notification). A label
    # or a tool's name, never text. Says why a cache had time to expire (findings.expiry_waits). None where
    # nothing says, and on older rows.
    waited_on: str | None = None
    # Schema 15: who the request belongs to (GLOSSARY.md: Owner), as the edge knew it: its team, organization and
    # project, labels the gateway or the caller chose, stored as given (plain labels only: records.owner_label). None when
    # nothing named one (the report says "(no team)"), and on older rows.
    team: str | None = None
    org: str | None = None
    project: str | None = None
    # Schema 15: the edge that recorded the request, with its version (litellm/1.113.2, prefixwise-proxy/0.15.0,
    # import-gateway), so a change in caching can be laid beside a change of the edge. None on older rows.
    edge: str | None = None
    schema_version: int = SCHEMA_VERSION


# Causes that replaced the cached prefix (or let it expire): the previous turn's write is of no
# further use. A retry, a routing miss or an eviction leave the entry as it was, so they are not
# here: a later turn may still read it.
_WRITE_REPLACED = frozenset({"volatile_system", "system_edit", "tool_reserialize", "tool_catalog_change",
                             "history_edit", "tool_result_mutation", "compaction_rewrite", "ttl_expired",
                             "param_rendered"})


def unread_write(cause: str, cached_tokens: int, prev_write_5m: int, prev_write_1h: int,
                 prev_cache_write: int, prev_cached_tokens: int = 0,
                 prev_write_12h: int = 0) -> tuple[int, int, int, int]:
    """(5-minute, 1-hour, single-rate, 12-hour) tokens the previous turn wrote that this turn, a miss
    that replaced the prefix, left unread; all zero when not applicable. `prev_cache_write` is a
    single write count, OpenAI's 12-hour writes included; `prev_write_12h` is those of them its usage
    split out (`pricing.breakdown`), returned apart so they are priced at the 12-hour rate.

    The previous turn wrote after what it read: its new entry spans [prev_cached_tokens,
    prev_cached_tokens + write). This turn's read, from the front of the prompt, covers the first
    `cached_tokens` of it; whatever it reads beyond `prev_cached_tokens` came from that write, and
    the rest of the write was paid for and never read. A read that stops inside the stable
    system+tools prefix (an agent that trims history every turn while its system prompt still
    hits) leaves the whole write unread: before, any read at all zeroed this (Reddit,
    Specialist-Can2889: 535k tokens written, 334k read, in one session that trims history).
    Where the two cache lifetimes both wrote, the 1-hour part comes first in the prompt (Anthropic
    requires 1-hour breakpoints before 5-minute ones), so a partial read consumes it first. OpenAI's
    12-hour write is taken to come before its 30-minute one, as `PriceTable.missed_cost` takes it
    (OpenAI does not say where each falls), so a partial read consumes it first too."""
    if cause not in _WRITE_REPLACED:
        return 0, 0, 0, 0
    total = (prev_write_5m + prev_write_1h) or prev_cache_write
    if total <= 0:
        return 0, 0, 0, 0
    read_from_write = max(0, cached_tokens - max(0, prev_cached_tokens))
    unread = max(0, total - read_from_write)
    if unread == 0:
        return 0, 0, 0, 0
    if prev_write_5m or prev_write_1h:
        read_1h = min(prev_write_1h, read_from_write)
        read_5m = min(prev_write_5m, read_from_write - read_1h)
        return prev_write_5m - read_5m, prev_write_1h - read_1h, 0, 0
    w12h = max(0, min(prev_write_12h, total))
    unread_12h = w12h - min(w12h, read_from_write)
    return 0, 0, unread - unread_12h, unread_12h


def avoidable_tokens(prompt_tokens: int, cached_tokens: int, *,
                     first_write_tokens: int = 0, legitimate_change_tokens: int = 0) -> int:
    return max(0, prompt_tokens - cached_tokens - first_write_tokens - legitimate_change_tokens)


def avoidable_for_turn(legit: bool | None, prompt_tokens: int, cached_tokens: int,
                       prev_prompt_tokens: int | None, prev_held_tokens: int | None = None) -> int:
    """Avoidable tokens for one classified turn.

    Only waste counts (legit is False). Legitimate changes (model
    switch, catalog change, compaction, first write) still cost tokens
    but are not waste; undetermined legitimacy (None: NONE, routing,
    unknown, ...) is not counted either, never a guess.

    For waste, avoidable is the prior prefix that could have been
    reused but was not: min(prev, curr) prompt tokens minus cache_read.
    Tokens appended after the prior prefix are new content, never
    avoidable. When what the previous turn left in the cache is known
    (`prev_held_tokens`: what it read plus what it wrote, which on
    Anthropic ends at its last breakpoint), no more than that could
    have been reused: the uncached tail after the breakpoint is not
    this turn's waste.
    """
    if legit is not False or not prev_prompt_tokens:
        # Without the previous turn's usage, how much of it was reusable is not known: claiming this
        # whole prompt would count appended content as waste.
        return 0
    reusable = min(prev_prompt_tokens, prompt_tokens)
    if prev_held_tokens:
        reusable = min(reusable, prev_held_tokens)
    return max(0, reusable - cached_tokens)


# The expected miss that gets a figure: the cache entry expired. (Not an engine's eviction yet: what
# an engine held is counted in blocks and its dollars are not priced. Not a miss after a change with
# a legitimate cause, a compaction or a new tool: how much of the prompt before the change could
# have been read is not known in tokens.)
EXPECTED_MISS_CAUSES = frozenset({"ttl_expired"})


def missed_for_turn(cause: str | None, legit: bool | None, prompt_tokens: int, cached_tokens: int,
                    prev_prompt_tokens: int | None, prev_left_tokens: int | None, *,
                    unchanged: bool = True, covered_tokens: int | None = None,
                    marker_shared: bool = False) -> int | None:
    """Tokens an expiry sent again that the previous turn had left in the cache, less what was read
    all the same. A figure is given only where it is true:

    - the cause is an expiry and is not waste (waste is counted in `avoidable_tokens`, never both);
    - the prompt had not changed (`unchanged`): after a change, a live cache would not have served
      the changed part, and how much it would have served is not known;
    - what the previous turn left in the cache is known and is not zero (`prev_left_tokens`: what it
      read plus what it wrote). A turn that left nothing had nothing to expire, and where a provider
      does not report writes, what was held is a guess.

    - what this request's own markers cover is known (`covered_tokens`: what it read plus what it
      wrote, where its usage reports a write count). A read stops at a breakpoint, so a live cache
      could not have served a request past its last one, whatever the previous turn had left;
    - where its markers cover less than the previous turn left, its last marker is on a block the
      previous turn had marked too (`marker_shared`). A live cache is read only at a place that was
      written: with the last marker somewhere the previous turn had not marked, how much would
      have been served is not known, and may be nothing.

    None otherwise."""
    if (legit is False or cause not in EXPECTED_MISS_CAUSES or not unchanged
            or not prev_prompt_tokens or not prev_left_tokens or covered_tokens is None):
        return None
    reach = min(prev_prompt_tokens, prompt_tokens, prev_left_tokens)
    if covered_tokens < reach:
        if not marker_shared:
            return None
        reach = covered_tokens
    return max(0, reach - cached_tokens)


def held_for_turn(prev, cause: str, cached_tokens: int) -> int | None:
    """The cap `avoidable_for_turn` takes as `prev_held_tokens`, as the collector computes it: what
    the compared turn (a RequestSnapshot, or None) left in the cache, where that is known (Anthropic,
    or any provider that reported a write) and is not zero. None, no cap, otherwise, and for a
    breakpoint left early (`breakpoint_misplaced` while the cache served all it held): there the
    waste is the stable prefix the breakpoint left out. A turn known to have left nothing needs no
    cap of zero: the classifier gives no waste verdict after it, except for a request with no
    cache_control at all, whose waste is what a marked, stable prompt would have reused."""
    if prev is None or not (prev.provider == "anthropic" or prev.cache_written):
        return None
    held = prev.cached_tokens + prev.cache_written
    if held and cause == "breakpoint_misplaced" and cached_tokens >= held:
        return None
    return held or None


def reuse_adjusted_reads(write_multiplier: float, read_multiplier: float) -> float:
    """Model (not a verified fact): reads needed for a fix to pay.

    k = write_multiplier / (1 - read_multiplier).
    """
    if read_multiplier >= 1:
        raise ValueError("read_multiplier must be < 1")
    return write_multiplier / (1 - read_multiplier)


# Columns added after the first schema; added in place to older ledgers.
_MIGRATIONS = {"task_id": "TEXT", "request_id": "TEXT", "completion_tokens": "INTEGER",
               "fixes": "TEXT", "cost": "REAL", "price_as_of": "TEXT",
               "recorded_at": "REAL",  # unix time; NULL on rows from before 0.3.1
               # schema 3; NULL on older rows (status NULL means it succeeded)
               "status": "INTEGER", "error": "TEXT", "api": "TEXT", "stream": "INTEGER",
               "uncached_tokens": "INTEGER", "cache_write_tokens": "INTEGER",
               "latency_ms": "REAL", "overhead_ms": "REAL", "gap_seconds": "REAL",
               "evidence": "TEXT", "secondary_causes": "TEXT", "divergence_role": "TEXT",
               "divergence_index": "INTEGER", "schema_version": "INTEGER",
               "detail": "TEXT",  # schema 4
               "cache_ttl_seconds": "REAL",  # schema 5
               "unread_write_tokens": "INTEGER", "unread_write_cost": "REAL",  # schema 6
               "cost_cache_read": "REAL", "cost_input": "REAL", "cost_cache_write": "REAL",
               "cost_output": "REAL",  # schema 7
               "lifetime_evidence": "INTEGER",  # schema 8
               "cache_age_seconds": "REAL", "missed_tokens": "INTEGER", "missed_cost": "REAL",  # schema 9
               "priced_model": "TEXT",  # schema 10
               "divergence_offset": "INTEGER", "divergence_span": "INTEGER",  # schema 11
               "instructions_uncached_tokens": "INTEGER", "instructions_uncached_cost": "REAL",  # schema 12
               "rebuild_overhang_tokens": "INTEGER", "rebuild_tokens": "INTEGER", "rebuild_cost": "REAL",
               "compaction_shrink_tokens": "INTEGER", "compaction_saving_cost": "REAL",
               "rebuild_basis": "TEXT", "cache_markers_from": "TEXT",  # schema 13
               "waited_on": "TEXT",  # schema 14
               "team": "TEXT", "org": "TEXT", "project": "TEXT", "edge": "TEXT"}  # schema 15

_COLUMNS = [f.name for f in fields(LedgerEntry)]


_SCRUB_WHERE = ("session_id >= '{' AND session_id < '|' AND json_valid(session_id) "
                "AND json_type(session_id, '$.session_id') = 'text' AND json_extract(session_id, '$.session_id') != '' "
                "AND json_type(session_id, '$.device_id') = 'text' AND json_type(session_id, '$.account_uuid') = 'text'")
REBUILD_MAX_BYTES = 256 * 1024 * 1024  # a larger ledger is not rebuilt on open: that would hold the write lock too long


def _scrub_claude_code_ids(conn, path: str = "") -> int:
    """Rows written before 0.12.7 keyed a Claude Code session on its whole metadata.user_id, a JSON
    string carrying the device and account ids. Rewrite each to its session_id alone. Only Claude
    Code's shape is touched (device_id, account_uuid and session_id, all text), and a read-only check
    comes first, so an open with nothing to rewrite never waits for the write lock. Returns the rows
    rewritten; a ledger another process is writing is left for a later open, and says so."""
    try:
        if not conn.execute(f"SELECT EXISTS (SELECT 1 FROM entries WHERE {_SCRUB_WHERE})").fetchone()[0]:
            return 0
    except Exception:  # noqa: BLE001 - an SQLite without JSON functions: nothing can be done here
        return 0
    try:
        conn.execute("PRAGMA secure_delete = ON")  # the old values are zeroed where they are freed
        cur = conn.execute(f"UPDATE entries SET session_id = json_extract(session_id, '$.session_id') WHERE {_SCRUB_WHERE}")
        return cur.rowcount or 0
    except Exception:  # noqa: BLE001 - busy (another process is writing) or read-only
        print(f"prefixwise: {path or 'the ledger'} still holds Claude Code's device and account ids in older rows, "
              "but could not rewrite them now (another process is writing it, or it is read-only); open it again "
              "once that stops (0.12.7)", file=sys.stderr)
        return 0


def _purge_freed_pages(conn, path: str, scrubbed: int) -> None:
    """After a scrub, the old values can still sit in the file's freed pages and in the write-ahead
    log. Rebuild the file (VACUUM) and empty the log, so the device and account ids are gone from the
    ledger itself; copies and backups taken before keep them. Only if nothing else is using the file
    right now (a short busy timeout, and the checkpoint must complete), and only for a ledger small
    enough to rebuild quickly; otherwise say what is left and the command that finishes it."""
    done = (f"prefixwise: removed Claude Code's device and account ids from {scrubbed} ledger row(s) in {path} "
            "(0.12.7 keeps the session id only)")
    finish = (f"; old values may remain in the file's free space until you stop every Prefixwise process using it "
              f"and run: sqlite3 {path} VACUUM")
    try:
        size = os.path.getsize(path) + (os.path.getsize(path + "-wal") if os.path.exists(path + "-wal") else 0)
    except OSError:
        size = 0
    if size > REBUILD_MAX_BYTES:
        print(f"{done}, but did not rebuild the {size // (1024 * 1024)} MB file now{finish}", file=sys.stderr)
        return
    try:
        conn.execute("PRAGMA busy_timeout = 1000")
        conn.execute("VACUUM")
        busy, log, checkpointed = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        ok = not busy and (log <= 0 or checkpointed >= log)
    except Exception:  # noqa: BLE001 - another process holds it
        ok = False
    finally:
        try:
            conn.execute("PRAGMA busy_timeout = 10000")
        except Exception:  # noqa: BLE001
            pass
    print(done if ok else f"{done}, but another process was using the file{finish}", file=sys.stderr)


def _claim_writer(path: str):
    """Take the advisory lock file beside a ledger (`<path>.lock`) that a long-running writer holds
    for its lifetime. If another live process holds it, say so once and carry on: two processes on
    one ledger keep separate conversation state (wrong parents, false edits) and compete for SQLite's
    write lock (rows lost to `database is locked`), but refusing would break setups that run today.
    The kernel drops the lock when its process exits, so a lock file left by a dead process is simply
    taken over. Returns the open lock file (keep it open), or None where no lock could be taken
    (no fcntl, as on Windows, an unwritable directory, a lock file that is a link, or another holder).
    A writer that got None does not try again later: once the holder exits, a third writer takes the
    lock without a warning while this one is still writing (documented in docs/GUIDE.md)."""
    try:
        import fcntl
    except ImportError:  # no advisory locks here: no warning either
        return None
    import stat

    lock_path = path + ".lock"
    try:
        # Never through a link: a `.lock` planted as a link to another file would have that file
        # truncated and written (O_NOFOLLOW for a symbolic link, one name for a hard link).
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError as exc:
        if os.path.islink(lock_path):
            print(f"prefixwise: {lock_path} is a link, not a lock file: not using it (remove it). {exc.strerror}",
                  file=sys.stderr, flush=True)
        return None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(fd)
        print(f"prefixwise: {lock_path} is not a plain file of its own (a link to another file?): not using it "
              "(remove it)", file=sys.stderr, flush=True)
        return None
    f = os.fdopen(fd, "r+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # per open file: a second open in one process conflicts too
    except OSError:
        holder = f.read().strip()
        f.close()
        who = (f"another writer in this process (PID {holder}, another Ledger opened as a writer)"
               if holder == str(os.getpid()) else
               f"another Prefixwise process (PID {holder})" if holder.isdigit() else "another Prefixwise process")
        print(f"prefixwise: {who} is already writing {path}. Each keeps its own conversation state, so a session "
              "split between them gets wrong verdicts, and they compete for the ledger's write lock (rows can be "
              "lost). For several proxies on one ledger, run one `prefixwise collect` and start each proxy with "
              "--collector, or use the Redis record log (docs/GUIDE.md). Carrying on.", file=sys.stderr, flush=True)
        return None
    try:
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
    except OSError:
        pass
    return f


_writing: "weakref.WeakSet[Ledger]" = weakref.WeakSet()  # ledgers whose writer thread is running


@atexit.register
def _flush_at_exit() -> None:
    """Rows still queued when the interpreter exits are committed (the writer is a daemon thread), and
    the write-ahead log is folded back into the file (a checkpoint), so a copy of the file alone holds
    every row. The connection stays open: a daemon thread serving a request, or an exit handler that
    runs after this one, may still be using it."""
    for ledger in list(_writing):
        try:
            ledger.flush()
            ledger._deliver()  # the writer is a daemon thread: it may not get to them
            if ledger.path != ":memory:":
                with ledger._lock:
                    ledger._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except Exception:  # noqa: BLE001 - exiting anyway
            pass


class Ledger:
    """The SQLite ledger. Rows are written off the caller's thread: `record` queues a row and returns,
    and one writer thread per ledger commits the queue in order, in batches, then hands each committed
    row to the sinks. Every read here (and `conn`, `reader()`) first commits what is queued (by any
    Ledger on the same file), so a reader in the same process sees every row recorded before it, even
    through a Ledger of its own; another process sees a row once the writer has committed it (normally
    within a millisecond). `flush()` commits the rows queued before it now (`flush(sinks=True)` also
    waits until the sinks have had them); `close_sinks()`, `close()` and the interpreter's exit flush
    them too. A row the writer cannot commit is reported on stderr,
    counted in `write_errors` and handed to `on_unwritten(entry, at, exc)` if set and to each
    `add_unwritten_listener`; the rows around it are kept. A sink's `record` runs on the writer thread
    (or on the thread in `flush(sinks=True)` or `close_sinks`, in `throttle` when the queue is full, or
    at exit), never on a reader's: it must not write to this ledger."""

    def __init__(self, path: str = ":memory:", writer: bool = False):
        # check_same_thread=False: the proxy serves on threads, and the writer thread commits; every
        # read and write goes through self._lock instead (reentrant: a read inside it flushes).
        self._lock = threading.RLock()
        self._queue: deque = deque()  # (entry, at) recorded and not yet committed, in order
        self._queue_cv = threading.Condition()
        # Rows ever queued, and ever taken off the queue (and committed or refused, under _lock): a
        # flush waits for the rows queued before it, not for a queue that writers keep filling.
        self._queued = 0
        self._taken = 0
        self._writer = None  # the writer thread, while it runs
        # Committed rows on their way to the sinks, in commit order. One thread at a time hands them
        # over, outside the ledger's lock; a thread that commits while another is at it moves on.
        self._committed: deque = deque()
        self._sinks_cv = threading.Condition()
        self._delivering = False
        self.write_errors = 0
        self.on_unwritten = None
        self._unwritten_listeners: list = []  # weak references (add_unwritten_listener)
        self._closed = False
        # writer: a long-running writer (the proxy's or collector's ledger) holds the lock file beside
        # the ledger and is warned if another process holds it. Reads (report, turns) take no lock.
        self._writer_lock = _claim_writer(path) if writer and path != ":memory:" else None
        # The ledger holds no prompt text, but its ids and counts are still
        # the user's business: create it owner-only (0600).
        if path != ":memory:":
            import os

            if not os.path.exists(path):
                os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        # timeout: the CLI and a running proxy may share one ledger file.
        self.path = path
        self.sinks: list = []  # copies of every row (prefixwise.sinks); never on the write's critical path
        self._sink_warned: set = set()
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
        with self._lock:
            if path != ":memory:":
                # WAL lets `prefixwise report` read while the proxy writes.
                self._conn.execute("PRAGMA journal_mode=WAL")
                # WAL with NORMAL: a commit no longer waits for the disk; a power loss can lose
                # the last few rows, never corrupt the ledger (SQLite's documented guarantee).
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT, agent_id TEXT, provider TEXT, model TEXT,
                    cause TEXT, legit INTEGER, prompt_tokens INTEGER,
                    cached_tokens INTEGER, avoidable_tokens INTEGER,
                    avoidable_cost REAL, task_success INTEGER,
                    native_reason TEXT, classifier_version TEXT
                )"""
            )
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(entries)")}
            for col, typ in _MIGRATIONS.items():
                if col not in cols:
                    self._conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
            self._conn.execute("CREATE INDEX IF NOT EXISTS entries_task ON entries(task_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS entries_request ON entries(request_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS entries_session ON entries(session_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS entries_time ON entries(recorded_at)")
            scrubbed = _scrub_claude_code_ids(self._conn, path)
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY, success INTEGER NOT NULL, recorded_at REAL
                )"""
            )
            self._conn.commit()
            if scrubbed:
                _purge_freed_pages(self._conn, path, scrubbed)

    def add_unwritten_listener(self, listener) -> None:
        """Also hand each row the writer cannot commit to `listener(entry, at, exc)`, as `on_unwritten`,
        alongside every other listener: several collectors on one ledger each hear of every refused
        row. Held weakly (a bound method as `weakref.WeakMethod`): a collector that is gone stops
        listening."""
        ref = weakref.WeakMethod(listener) if hasattr(listener, "__self__") else weakref.ref(listener)
        with self._lock:
            self._unwritten_listeners = [r for r in self._unwritten_listeners if r() is not None] + [ref]

    def add_sink(self, sink) -> None:
        """A LedgerSink (record(entry, at), close(timeout)) that gets a copy of every row once it is
        committed here. A sink that raises is reported once and skipped; the ledger is unaffected."""
        self.sinks.append(sink)

    def close_sinks(self, timeout: float = 5.0) -> None:
        """Commit the rows still queued, let the sinks have every committed row, then close them."""
        self.flush(sinks=True, timeout=timeout)
        for sink in self.sinks:
            try:
                sink.close(timeout)
            except Exception:  # noqa: BLE001
                pass

    def close(self, timeout: float = 5.0) -> None:
        """Done with this ledger: commit what is queued, let the sinks have it and close them
        (`close_sinks`), let go of the writer's lock file, and close the connection. Use it, rather
        than waiting for the ledger to be freed, wherever a writer finishes before its process does
        (an import), so the next writer is not warned of it. Calling it again does nothing."""
        if self._closed:
            return
        self._closed = True
        self.close_sinks(timeout)
        _writing.discard(self)
        with self._lock:
            if self._writer_lock is not None:
                self._writer_lock.close()  # the kernel drops the lock with the last descriptor
                self._writer_lock = None
            self._conn.close()

    @property
    def conn(self) -> sqlite3.Connection:
        """The ledger's own connection, with every row recorded so far committed. Take it before taking
        _lock, then use it under _lock: taken with _lock already held, the rows other Ledgers on the
        same file have queued are not committed first (that would wait on their locks while holding
        this one, and two such readers would wait on each other)."""
        self._before_read()
        return self._conn

    def record(self, entry: LedgerEntry, at: float | None = None, throttle: bool = True) -> None:
        """Store one row: queued for the writer thread, which commits it after every row recorded
        before it. `at` is when it happened (default now); imports pass the log's time. Past
        WRITE_QUEUE queued rows it commits the queue itself (`throttle()`) before returning; a caller
        that holds a lock of its own passes throttle=False and calls `throttle()` once it has let go,
        so the commit and the sinks never run under that lock."""
        at = time.time() if at is None else at
        with self._queue_cv:
            self._queue.append((entry, at))
            self._queued += 1
            if self._writer is None:
                self._writer = threading.Thread(target=self._write_loop, name="prefixwise-ledger-writer",
                                                daemon=True)
                _writing.add(self)
                self._writer.start()
            else:
                self._queue_cv.notify()
        if throttle:
            self.throttle()

    def throttle(self) -> None:
        """Backpressure: with WRITE_QUEUE rows or more queued (a disk that stalls), commit the queue in
        this thread, so the caller slows down rather than the queue filling memory."""
        if len(self._queue) >= WRITE_QUEUE:
            self.flush()
            self._deliver()  # the caller slows down for the sinks too, unless the writer is at it

    def _idle(self) -> bool:
        """Nothing for the writer: no row queued, and no committed row waiting for a deliverer (rows
        another thread is handing to the sinks are its to finish). Under _queue_cv."""
        return not self._queue and (not self._committed or self._delivering)

    def _write_loop(self) -> None:
        while True:
            with self._queue_cv:
                if self._idle():
                    self._queue_cv.wait(WRITER_IDLE)
                if self._idle():
                    self._writer = None
                    _writing.discard(self)
                    return
            try:
                self._commit_queued()
                self._deliver()
            except Exception as exc:  # noqa: BLE001 - the writer must outlive one bad batch
                print(f"prefixwise: ledger writer error ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)

    def flush(self, sinks: bool = False, timeout: float = 5.0) -> bool:
        """Commit every row recorded so far, in this thread if the writer has not yet: on return, a
        read sees them, and a refused row has been counted. Rows recorded after the call began are
        not waited for, so writers that keep recording cannot hold it up. Sinks get each committed
        row after the commit, in commit order, from the writer thread while it runs: a slow sink
        never holds up a read or the caller of `flush`. With sinks=True, also wait (up to `timeout`
        seconds, handing rows over in this thread unless the writer is at it) until the sinks have
        had every committed row, and whatever they raised has been reported; returns whether they
        had within the time (always True without sinks=True)."""
        if self._commit_queued():
            handed = False
            if self.sinks and not sinks:
                with self._queue_cv:  # the writer, if running, sees the rows: it only stops once they are handed over
                    if self._writer is not None:
                        self._queue_cv.notify()
                        handed = True
            if not handed:
                self._deliver()  # no writer thread left to hand them over (or no sinks: the rows are let go)
        if not sinks:
            return True
        self._deliver()  # rows committed by another thread, unless the writer is at them
        with self._sinks_cv:  # the writer's last batch may still be on its way to the sinks
            return self._sinks_cv.wait_for(lambda: not self._delivering and not self._committed, timeout)

    def _commit_queued(self) -> bool:
        """Commit the rows queued before the call; whether this thread committed any."""
        with self._queue_cv:
            upto = self._queued
        committed = False
        while True:
            with self._lock:  # taken even with nothing queued: a batch the writer is committing ends first
                if not self._queue or self._taken >= upto:
                    return committed
                batch = []
                while self._queue and len(batch) < WRITE_BATCH:
                    batch.append(self._queue.popleft())
                self._taken += len(batch)
                written, failed = self._write_locked(batch)
                for entry, at, exc in failed:
                    self._refused(entry, at, exc)
                self._committed.extend(written)
                committed = True

    def _deliver(self) -> None:
        """Hand committed rows to the sinks, unless another thread is doing so (it takes these too)."""
        if not self.sinks:
            self._committed.clear()
            return
        with self._sinks_cv:
            if self._delivering:
                return
            self._delivering = True
        while True:
            with self._sinks_cv:  # checked and given up at once: a row committed meanwhile is not left behind
                if not self._committed:
                    self._delivering = False
                    self._sinks_cv.notify_all()
                    return
                entry, at = self._committed.popleft()
            self._to_sinks(entry, at)  # never raises

    def _before_read(self) -> None:
        """Read-your-writes in this process: commit what this ledger, and any other open on the same
        file here, has queued. Another ledger's queue only while this thread holds no lock of this
        one: a reader never waits on another ledger's lock while holding its own (two Ledgers on one
        file read from two threads would otherwise each wait for the other)."""
        if self.path != ":memory:" and not self._lock._is_owned():
            for other in list(_writing):
                if other is not self and other.path == self.path:
                    other.flush()
        self.flush()

    def _write_locked(self, batch: list) -> tuple[list, list]:
        """One transaction for the batch. If a row fails (a value SQLite cannot store), each row is tried
        on its own, so it does not cost the others; if the file fails (full, locked, read-only), the
        batch is refused. Returns (written, [(entry, at, exc) not written])."""
        try:
            for entry, at in batch:
                values = [int(v) if isinstance(v, bool) else v for v in astuple(entry)]
                self._conn.execute(f"INSERT INTO entries ({', '.join(_COLUMNS)}, recorded_at) "
                                   f"VALUES ({', '.join('?' * (len(_COLUMNS) + 1))})", (*values, at))
                if entry.task_id and entry.task_success is not None:
                    self._set_task_outcome_locked(entry.task_id, entry.task_success)
            self._conn.commit()
            return batch, []
        except Exception as exc:  # noqa: BLE001 - disk full, locked, a value SQLite cannot store
            try:
                self._conn.rollback()
            except Exception:  # noqa: BLE001
                pass
            if len(batch) == 1 or isinstance(exc, sqlite3.OperationalError):  # the file, not one row
                return [], [(*item, exc) for item in batch]
            written, failed = [], []
            for item in batch:
                w, f = self._write_locked([item])
                written += w
                failed += f
            return written, failed

    def _refused(self, entry: LedgerEntry, at: float, exc: Exception) -> None:
        """A row the writer could not commit: reported as the proxy reports a request it could not
        record. Called under the ledger's lock: `on_unwritten` must not wait on a lock held around a
        `record` call."""
        self.write_errors += 1
        print(f"prefixwise: request {entry.request_id} not recorded: the ledger refused its row "
              f"({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        listeners = [r() for r in self._unwritten_listeners]
        for listener in [self.on_unwritten, *listeners]:
            if listener is not None:
                try:
                    listener(entry, at, exc)
                except Exception:  # noqa: BLE001
                    pass

    def _to_sinks(self, entry: LedgerEntry, at: float) -> None:
        for sink in self.sinks:
            try:
                sink.record(entry, at)
            except Exception as exc:  # noqa: BLE001 - a warehouse must never cost a row here
                key = getattr(sink, "name", type(sink).__name__)
                if key not in self._sink_warned:
                    self._sink_warned.add(key)
                    print(f"prefixwise: sink {key} failed ({type(exc).__name__}: {exc}); the ledger is unaffected",
                          file=sys.stderr, flush=True)

    def prune(self, older_than_seconds: float, undated: bool = False) -> int:
        """Delete entries recorded more than older_than_seconds ago (and, with
        undated, rows from before timestamps were recorded). Tasks no remaining
        entry refers to go too. Returns the number of entries deleted."""
        self._before_read()
        with self._lock:
            cutoff = time.time() - older_than_seconds
            where = "recorded_at < ?" + (" OR recorded_at IS NULL" if undated else "")
            n = self._conn.execute(f"DELETE FROM entries WHERE {where}", (cutoff,)).rowcount
            self._conn.execute("DELETE FROM tasks WHERE task_id NOT IN "
                               "(SELECT task_id FROM entries WHERE task_id IS NOT NULL)")
            self._conn.commit()
            if n:
                self._conn.execute("VACUUM")
            return n

    def _set_task_outcome_locked(self, task_id: str, success: bool) -> None:
        import time

        self._conn.execute(
            """INSERT INTO tasks (task_id, success, recorded_at) VALUES (?,?,?)
               ON CONFLICT(task_id) DO UPDATE SET success=excluded.success,
                                                 recorded_at=excluded.recorded_at""",
            (task_id, int(success), time.time()))

    def set_task_outcome(self, task_id: str, success: bool) -> None:
        """Resolve a task. Re-recording an outcome overwrites it."""
        self._before_read()
        with self._lock:
            self._set_task_outcome_locked(task_id, success)
            self._conn.commit()

    def task_counts(self) -> dict:
        """Resolved and successful tasks. Defined in prefixwise.metrics."""
        from . import metrics

        m = metrics.query(self, ["tasks_resolved", "tasks_successful"])
        row = m[0] if m else {}
        return {"resolved": row.get("tasks_resolved") or 0, "successful": row.get("tasks_successful") or 0}

    def tokens_per_successful_task(self, agent_id: str | None = None) -> float | None:
        """Tokens on resolved tasks (failed tasks included) / successful tasks; None until
        a task succeeds. Defined in prefixwise.metrics."""
        from . import metrics

        m = metrics.query(self, ["tokens_per_successful_task"],
                          filters={"agent": agent_id} if agent_id else None)
        return m[0]["tokens_per_successful_task"] if m else None

    def reader(self):
        """A connection for long reads (metrics, the API, exports). A file ledger
        gets its own read-only connection, so a big query never blocks the proxy
        recording requests (WAL lets readers and the writer run together)."""
        import contextlib

        @contextlib.contextmanager
        def _cm():
            self._before_read()
            if self.path == ":memory:":
                with self._lock:
                    yield self._conn
                return
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
            try:
                yield conn
            finally:
                conn.close()
        return _cm()

    def recent_request_ids(self, limit: int = 200_000) -> list[str]:
        """The newest request ids, for a collector's idempotency set after a restart."""
        self._before_read()
        with self._lock:
            return [r[0] for r in self._conn.execute(
                "SELECT request_id FROM entries WHERE request_id IS NOT NULL ORDER BY id DESC LIMIT ?", (limit,))]

    def request_ids(self) -> set[str]:
        """Every request id in the ledger (imports skip what is already there)."""
        self._before_read()
        with self._lock:
            return {r[0] for r in self._conn.execute("SELECT request_id FROM entries WHERE request_id IS NOT NULL")}

    def get_request(self, request_id: str) -> dict | None:
        self._before_read()
        with self._lock:
            cur = self._conn.execute("SELECT * FROM entries WHERE request_id = ?", (request_id,))
            row = cur.fetchone()
            names = [d[0] for d in cur.description]
        return dict(zip(names, row)) if row else None

    def latest_session(self) -> str | None:
        """The session of the most recent row, for `report --session latest`."""
        self._before_read()
        with self._lock:
            row = self._conn.execute(  # by time where known (imported logs arrive out of order), else by row
                "SELECT session_id FROM entries WHERE session_id IS NOT NULL "
                "ORDER BY recorded_at IS NULL, recorded_at DESC, id DESC LIMIT 1").fetchone()
        return row[0] if row else None

    def turns(self, session_id: str, since: float | None = None) -> list[dict]:
        """One session's requests in time order (imported logs are recorded out of order; rows
        without a time, from before 0.3.1, come last), numbered from 1 over the whole session even
        when `since` cuts the list. Hashes, counts and verdicts only. `first_changed` names the
        block where the prompt first diverged from the turn it was compared with (the session's
        previous request on the same model and conversation) as role[position], the position
        counted from 0 over the whole prompt in Prefixwise's prefix order: tools, then system,
        then the conversation (`messages[n]`, or `tool_results[n]` for a tool result). One
        position per tool, per system prompt and per message, not per content block: `tools[0]`
        is the first tool; with six tools and one system prompt `messages[7]` is the first
        message. `a -> b[n]` means the block at n changed kind. On an append-only hit it is the
        first block of the new turn. None when nothing diverged, there was no verdict, or the
        turn is a first write or a model switch (what it was compared with, if anything, is
        another conversation's or another model's request)."""
        self._before_read()
        with self._lock:
            cur = self._conn.execute("SELECT * FROM entries WHERE session_id = ? "
                                     "ORDER BY recorded_at IS NULL, recorded_at, id", (session_id,))
            names = [d[0] for d in cur.description]
            rows = [dict(zip(names, r)) for r in cur.fetchall()]
        for n, r in enumerate(rows, 1):
            r["turn"] = n
            role, idx = r.get("divergence_role"), r.get("divergence_index")
            r["first_changed"] = (None if r.get("cause") in ("model_switch", "first_write") else
                                  f"{role}[{idx}]" if role and idx is not None else (role or None))
            off, span = r.get("divergence_offset"), r.get("divergence_span")
            if r["first_changed"] and off is not None and span is not None:
                r["first_changed"] += f" @ {off:,}–{off + span:,} B" if span else f" @ {off:,} B"
            p = r.get("prompt_tokens") or 0
            r["hit_rate"] = (r.get("cached_tokens") or 0) / p if p else None
        if since is not None:
            rows = [r for r in rows if r.get("recorded_at") is not None and r["recorded_at"] >= since]
        return rows

    def summary(self, since: float | None = None) -> dict:
        """Totals across the whole ledger (or since a time), for reports. Defined in prefixwise.metrics."""
        from . import metrics

        m = metrics.summary(self, since=since)
        priced = m["requests_priced"] or 0
        return {"requests": m["requests"] or 0, "failed_requests": m["requests_failed"] or 0,
                "prompt_tokens": m["prompt_tokens"] or 0, "cached_tokens": m["cached_tokens"] or 0,
                "completion_tokens": m["completion_tokens"] or 0, "avoidable_tokens": m["avoidable_tokens"] or 0,
                "cache_hit_rate": m["cache_hit_rate"], "avoidable_share": m["avoidable_share"],
                "tasks": {"resolved": m["tasks_resolved"] or 0, "successful": m["tasks_successful"] or 0},
                "tokens_per_successful_task": m["tokens_per_successful_task"],
                # Dollars cover only priced requests; priced_requests says how many.
                "priced_requests": priced,
                "cost": m["cost_usd"] if priced else None,
                "avoidable_cost": (m["avoidable_cost_usd"] or 0) if priced else None,
                "cost_per_successful_task": m["cost_per_successful_task_usd"]}

    ROLLUP_KEYS = ("cause", "session_id", "agent_id", "model", "provider", "task_id", "team", "org", "project", "edge")

    def rollup(self, by: str = "cause", since: float | None = None) -> list[dict]:
        """Requests and tokens grouped by one column, most avoidable first.
        Defined in prefixwise.metrics; groups with no verdict (failures only) are left out."""
        from . import metrics

        if by not in self.ROLLUP_KEYS:
            raise ValueError(f"rollup key must be one of {self.ROLLUP_KEYS}")
        dim = {"session_id": "session", "agent_id": "agent", "task_id": "task"}.get(by, by)
        rows = metrics.query(self, ["requests", "prompt_tokens", "cached_tokens", "avoidable_tokens",
                                    "requests_wasteful", "requests_priced", "cost_usd", "avoidable_cost_usd",
                                    "tasks_successful", "tokens_per_successful_task"], by=dim, since=since)
        out = [{by: r[dim], "requests": r["requests"], "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"], "avoidable_tokens": r["avoidable_tokens"],
                "waste_requests": r["requests_wasteful"] or 0, "priced_requests": r["requests_priced"] or 0,
                "cost": r["cost_usd"], "avoidable_cost": r["avoidable_cost_usd"],
                "successful_tasks": r["tasks_successful"],
                "tokens_per_successful_task": r["tokens_per_successful_task"]} for r in rows if r["requests"]]
        out.sort(key=lambda r: (-r["avoidable_tokens"], -r["requests"]))
        return out

    def recent(self, limit: int = 20) -> list[dict]:
        self._before_read()
        with self._lock:
            cur = self._conn.execute("SELECT * FROM entries ORDER BY id DESC LIMIT ?", (limit,))
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def rollup_by_cause(self) -> list[dict]:
        self._before_read()
        with self._lock:
            rows = self._conn.execute(
                """SELECT cause, COUNT(*), SUM(avoidable_tokens), SUM(avoidable_cost)
                   FROM entries WHERE error IS NULL GROUP BY cause ORDER BY SUM(avoidable_tokens) DESC"""
            ).fetchall()
        return [{"cause": c, "requests": n, "avoidable_tokens": t or 0,
                 "avoidable_cost": cost} for c, n, t, cost in rows]

    def to_json(self) -> str:
        s = self.summary()
        return json.dumps({"tokens_per_successful_task": s["tokens_per_successful_task"],
                           "tasks": s["tasks"],
                           "by_cause": self.rollup_by_cause()}, indent=2)
