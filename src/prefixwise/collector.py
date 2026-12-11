"""The collector: Prefixwise's control plane.

It receives one `TurnRecord` per completed request (`prefixwise.records`) from an edge (the proxy,
`prefixwise.wrap`, the LiteLLM callback, or over the wire), compares it with the previous turn of
its own conversation, names the cause (`prefixwise.classifier`, `prefixwise.details`), prices it
and writes the ledger. All conversation state lives here: the lanes, the snapshots the Responses
API stitches to, the per-session facts. The edge keeps only what a request needs on its way out.

One collector serves one ledger; `ingest` is serialized by one lock, which is the ordering
guarantee a conversation needs (turn N is recorded before turn N+1 is compared with it). Under it a
turn is classified, its row handed to the ledger's writer thread (`Ledger.record` queues it; the
queue is committed in order, in batches, off the request path), then its state kept: rows are in
classification order. It never sees prompt text: a record is hashes, positions and counts.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import OrderedDict

from .classifier import (FORGOTTEN_PARENT, PROVIDER_SWITCHED, UNSEEN_PARENT, UNSEEN_THREAD, same_block, Classification, MissCause, RequestSnapshot, classify, first_divergence,
                         instructions_after_input, openai_model, served_all, unknown_minimum)
from .details import (Facts, detail_for, instructions_tokens, last_block_marked, last_marker_shared, marked_tokens,
                      shared_breakpoint)
from .compaction import rebuild_for_turn
from .diagnostics import AgreementScorer
from .ledger import Ledger, LedgerEntry, avoidable_for_turn, held_for_turn, missed_for_turn, unread_write
from .lifetime import LEDGER_SQL, READ_SQL, LifetimeTracker, ReadStepTracker
from .gemini import caches_implicitly as gemini_caches_implicitly
from .pricing import (PriceTable, WarnOnce, azure_misnamed_warning, azure_passed_over_warning,
                      azure_priced_as, azure_substitution_warning, azure_zone, breakdown,
                      cache_reported, completion_tokens_of, normalize_usage, priced_as,
                      write_reported)
from .prom import Metrics
from .records import RecordError, TurnRecord

SEEN_REQUESTS = 200_000  # request ids remembered for idempotent ingest (a retried batch adds no rows)
UNWRITTEN_ROWS = 10_000  # rows the ledger refused, kept for a redelivery of their record (newest kept)
# Seconds a turn may appear to have been sent before the compared turn ended and still count as
# sequential: the two timestamps may come from different edges' clocks.
CLOCK_SKEW = float(os.environ.get("PREFIXWISE_CLOCK_SKEW", "1.0"))
MAX_BATCH = 1000

# Sessions remembered at once (snapshot, facts); the least recently seen are forgotten. A
# proxy serving many short sessions stays bounded in memory.
MAX_SESSIONS = int(os.environ.get("PREFIXWISE_MAX_SESSIONS", "10000"))
# Conversations remembered per (session, model) lane: parallel subagents sharing one session
# are each compared with their own previous turn. Each remembered conversation holds its latest
# turn's fingerprints and facts, about 0.75 kB per tool, system block and message (measured: 37 kB
# for a 20-message turn with 20 tools, 780 kB for a 1,000-message one). A conversation is known
# by its opening message, so every request with an opening not seen before adds one: the 65th
# drops the least recently used.
LANE_THREADS = max(1, int(os.environ.get("PREFIXWISE_LANE_THREADS", "64")))
# ... and a lane's memory is bounded: its remembered turns hold at most this many blocks between them
# (about 12 MB at 0.75 kB each), so 64 very long conversations, or one agent that trims a long
# history every turn, cannot grow a lane to 50 MB. Past the budget the least recently used go, but
# never below the 8 conversations a lane kept before it remembered 64, whatever their size.
LANE_BLOCKS = max(0, int(os.environ.get("PREFIXWISE_LANE_BLOCKS", "16000")))
LANE_THREADS_FLOOR = 8
_CONVERSATION = ("messages", "tool_results", "user")
# The snapshots kept per session (its latest turn) and per Responses id (so a later turn that names
# it can be judged) are bounded by bytes as well as by count: without it, 10,000 long turns each could
# take gigabytes. Estimated at BLOCK_BYTES for each distinct block they hold between them (a turn kept
# in both, or one that continues a response and shares its blocks, counts once) and a pointer for each
# block of each snapshot. (Measured: about 1 kB a block, this budget's own bookkeeping included, for
# records received by `prefixwise collect`; 60 Responses turns of 101 blocks took 6.4 MB.) Past the
# budget the least recently stored entry of either is forgotten, never the turn just stored; a turn
# that would have been compared with a forgotten one is then `unknown`, as for a parent never seen.
# Default 256 MB, about 270,000 blocks. A large system or tool block's segment digests
# (BlockFingerprint.segments) count on top, at their length plus SEGMENTS_OVERHEAD: measured with
# tracemalloc on records decoded as `collect` receives them, a 30 kB system prompt's 2,313-character
# string held 2,355 bytes more than the same record without it (3 kB: 902 characters, 964 bytes). In
# one process the string is shared with the fingerprint memo, so this counts it once per block, not
# once per string: an overestimate there.
BLOCK_BYTES = 1000
SEGMENTS_OVERHEAD = 64
SNAPSHOT_BYTES = max(0, int(os.environ.get("PREFIXWISE_SNAPSHOT_BYTES", str(256 * 1024 * 1024))))


class _SessionMap(OrderedDict):
    """LRU dict: reads and writes refresh a key; oldest keys are evicted."""

    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.limit:
            self.popitem(last=False)


class _SnapshotBudget:
    """The bytes the snapshot maps sharing it hold between them (SNAPSHOT_BYTES, above), and the
    order their entries were stored in, so the least recently stored of any map goes first."""

    def __init__(self):
        self.order: OrderedDict = OrderedDict()  # (id(map), key) -> (map, key)
        self.snapshots: dict[int, int] = {}  # id(snapshot) -> entries holding it
        self.blocks: dict[int, int] = {}  # id(block) -> snapshots holding it
        self.bytes = 0

    @staticmethod
    def _hold(counts: dict, obj, step: int) -> bool:
        """Count one more (step 1) or one fewer (-1) holder of obj: whether it was the first or the last."""
        n = counts.get(id(obj), 0) + step
        if n:
            counts[id(obj)] = n
        else:
            del counts[id(obj)]
        return n == (step > 0)

    def _count(self, snapshot, step: int) -> None:
        if not self._hold(self.snapshots, snapshot, step):
            return  # another entry holds the same snapshot
        self.bytes += step * 8 * len(snapshot.blocks)  # its list's pointers
        for block in snapshot.blocks:
            if self._hold(self.blocks, block, step):
                segments = len(block.segments) + SEGMENTS_OVERHEAD if block.segments else 0
                self.bytes += step * (BLOCK_BYTES + segments)

    def stored(self, snapshots: "_SnapshotMap", key, old, value) -> None:
        if old is not None:
            self._count(old, -1)
        self._count(value, 1)
        self.order[(id(snapshots), key)] = (snapshots, key)
        self.order.move_to_end((id(snapshots), key))
        kept = self.snapshots[id(value)]  # its entries: the turn just stored is never forgotten
        while self.bytes > SNAPSHOT_BYTES and len(self.order) > kept:
            where, oldest = next(iter(self.order.values()))
            if where[oldest] is value:
                self.order.move_to_end((id(where), oldest))
            else:
                self.dropped(where, oldest, OrderedDict.pop(where, oldest))

    def dropped(self, snapshots: "_SnapshotMap", key, value) -> None:
        del self.order[(id(snapshots), key)]
        self._count(value, -1)


class _SnapshotMap(_SessionMap):
    """A _SessionMap of RequestSnapshots whose blocks count toward a byte budget shared with others."""

    def __init__(self, limit: int, budget: _SnapshotBudget):
        super().__init__(limit)
        self.budget = budget

    def __setitem__(self, key, value):
        old = OrderedDict.get(self, key)
        super().__setitem__(key, value)
        self.budget.stored(self, key, old, value)

    def popitem(self, last=True):
        key, value = super().popitem(last)
        self.budget.dropped(self, key, value)
        return key, value


class _Lane:
    """One (session, model) lane: each conversation's latest turn, by opening message (LRU)."""

    __slots__ = ("latest", "threads")

    def __init__(self):
        self.latest = None
        self.threads: OrderedDict = OrderedDict()


def _identity(blocks) -> tuple:
    """(opening message hash or None, masked system hashes): what names a conversation, and
    what tells a subagent of another type (its system prompt beyond dates and ids)."""
    opening = next((b.raw for b in blocks if b.role in _CONVERSATION), None)
    return opening, tuple(b.masked for b in blocks if b.role in ("system", "system_dynamic"))


def _best_parent(lane: _Lane, identity: tuple, compaction: bool = False) -> tuple[tuple, bool, bool]:
    """(the turn to compare with, whether another conversation came between, whether this
    request starts a new one).

    A conversation is known by its opening message. Its previous turn is the lane's latest turn
    when that is the same conversation (the usual case), else this conversation's own latest turn
    if remembered (interleaved subagents). If neither, it is a new conversation only when its
    system prompt differs beyond dates and ids from the latest turn's (a subagent of another
    type); otherwise it is compared with the latest turn as before, so a rewritten first message
    (an edit, a compaction) never passes for a new conversation."""
    opening, system = identity
    latest = lane.threads[lane.latest]
    if opening is None or lane.latest is None or opening == lane.latest:
        return latest, False, False
    mine = lane.threads.get(opening)
    if mine is not None:
        return mine, True, False
    theirs = _identity(latest[0].blocks)[1]
    return latest, False, bool(not compaction and system and system != theirs)


def _instructions_model(rec: TurnRecord) -> str | None:
    """The model whose rules place a Responses request's top-level instructions: the one that answered, or
    on a declared Azure deployment the declared model only (the request names the deployment)."""
    return rec.azure_model if rec.azure_zone else (rec.response_model or rec.model)


def _age(started: float, parent, parent_done: float | None) -> float | None:
    """Seconds since the compared turn (a RequestSnapshot) was sent: the age of what it left in the
    cache. Providers count a cache entry's lifetime from the request that wrote or read it, so that
    turn's own generation time is part of the age. Its done time stands in when its send time is not
    known; None when neither is. (A snapshot's send time is never after its done time: `_ingest_locked`
    bounds it where it reads the record.)"""
    sent = getattr(parent, "sent_at", None) or parent_done
    return max(0.0, started - sent) if sent else None


_WALKED = ("messages", "tool_results")  # the conversation, in the order it was sent


def _declined_attempts(usage: dict) -> list[tuple[str, dict]]:
    """(model, its counts) for each attempt in `usage.iterations` that declined after producing output."""
    iterations = usage.get("iterations") if isinstance(usage, dict) else None
    return [(str(e["model"]), e) for e in iterations or [] if isinstance(e, dict) and e.get("type") == "message"
            and e.get("model") and isinstance(e.get("output_tokens"), int) and e["output_tokens"] > 0]


def _earlier_point(parent_blocks, blocks) -> tuple[int, int] | None:
    """(blocks here, blocks in the compared turn) when this request's conversation (messages and
    tool results, in order) is a proper prefix of the compared turn's: an earlier point of the same
    conversation, with nothing in it changed. None otherwise."""
    mine = [b for b in blocks if b.role in _WALKED]
    theirs = [b for b in parent_blocks if b.role in _WALKED]
    if not mine or len(mine) >= len(theirs):
        return None
    if any(a.role != b.role or not (a.raw == b.raw or ((a.rebuilt or b.rebuilt) and same_block(a, b)))
           for a, b in zip(mine, theirs)):
        return None
    return len(mine), len(theirs)


SEED_ROWS = 20_000  # recent ledger turns a collector learns cache lifetimes from at start


_SNAPSHOT_TAIL = r"-(\d{4}-\d{2}-\d{2}|\d{8}|\d{3})"  # OpenAI's -2026-11-01, Anthropic's -20261101, Gemini's -001


def _same_answer(a: str, b: str, asked: str) -> bool:
    """Two answering-model names for one model (#259): equal ignoring case and any provider prefix, or the
    requested id and a dated or versioned snapshot of it (gpt-x and gpt-x-2026-11-01), as when one edge names
    the snapshot on one response and the requested id on another (a stream assembled by LiteLLM, a response
    naming no model). Another model whose name merely starts with the id (gpt-6-luna for gpt-6) is not it."""
    a, b, asked = (x.lower().rsplit("/", 1)[-1] for x in (a, b, asked))
    if a == b:
        return True
    return any(x == asked and re.fullmatch(re.escape(asked) + _SNAPSHOT_TAIL, y) for x, y in ((a, b), (b, a)))


class Collector:
    def __init__(self, ledger: Ledger, prices: PriceTable, metrics: Metrics | None = None,
                 scorer: AgreementScorer | None = None):
        self.ledger = ledger
        self.prices = prices
        self._azure_warned = WarnOnce()  # Azure deployments warned of, by kind of warning
        self.metrics = metrics or Metrics()
        self.scorer = scorer or AgreementScorer()
        self._lock = threading.RLock()
        # Conversation state (docs/ARCHITECTURE.md): per (session, model) lane, each
        # conversation's latest turn; per session, the latest snapshot on any model (for
        # model_switch), when it was seen, its last response id and its request facts; per
        # Responses id, the snapshot a stitched turn continues.
        self.lane_threads: dict[tuple, _Lane] = _SessionMap(MAX_SESSIONS)
        snapshots = _SnapshotBudget()  # the two snapshot maps share one byte budget
        self.last_snapshot: dict[str, RequestSnapshot] = _SnapshotMap(MAX_SESSIONS, snapshots)
        self.last_seen: dict[str, float] = _SessionMap(MAX_SESSIONS)
        self.last_response_id: dict[str, str] = _SessionMap(MAX_SESSIONS)
        self.snapshot_by_response: dict[str, RequestSnapshot] = _SnapshotMap(MAX_SESSIONS, snapshots)
        self.session_facts: dict[str, Facts] = _SessionMap(MAX_SESSIONS)
        self._seen: OrderedDict = OrderedDict()  # request ids ingested, for idempotent batches
        self.stats = {"records": 0, "failures": 0, "duplicates": 0, "rejected": 0, "errors": 0, "concurrent": 0,
                      "unwritten": 0}
        # Rows the ledger's writer could not commit (disk full, locked), by request id: counted, and
        # written as they were judged if their record is delivered again (an edge's retry, the log).
        # Its own lock, taken last and holding nothing: the ledger calls in with its lock held.
        self._unwritten: OrderedDict = OrderedDict()
        self._unwritten_lock = threading.Lock()
        ledger.add_unwritten_listener(self._row_refused)  # beside any other collector on this ledger
        # How long caches with no stated TTL have been seen to last (prefixwise.lifetime), seeded
        # from the ledger's recent turns so a restart does not forget it.
        self.lifetimes = LifetimeTracker()
        try:
            with ledger.reader() as conn:
                rows = conn.execute(LEDGER_SQL + "ORDER BY id DESC LIMIT ?", (SEED_ROWS,)).fetchall()
            self.lifetimes.seed(reversed(rows))
        except Exception as exc:  # noqa: BLE001 - start with nothing learned, and say so
            print(f"prefixwise: cache lifetimes not loaded from the ledger ({type(exc).__name__}: {exc})",
                  file=sys.stderr)
        # The step each provider reads its cache in, where its minimum is not known (prefixwise.lifetime
        # ReadStepTracker), seeded from the same recent turns. (The ledger does not say which rows came from a
        # self-hosted engine: one in the seed can only make the step smaller, so the rule fires less.)
        self.read_steps = ReadStepTracker()
        try:
            with ledger.reader() as conn:
                rows = conn.execute(READ_SQL + "AND provider = 'openai' ORDER BY id DESC LIMIT ?",
                                    (SEED_ROWS,)).fetchall()
            self.read_steps.seed(r for r in reversed(rows) if not openai_model(r[1]))
        except Exception as exc:  # noqa: BLE001 - start with nothing learned, and say so
            print(f"prefixwise: read steps not loaded from the ledger ({type(exc).__name__}: {exc})",
                  file=sys.stderr)

    # -- what the edge asks before a request goes out -----------------------------------------

    def stitched_opening(self, previous_response_id: str):
        """The opening of the conversation a stitched Responses turn continues, if its parent is
        known (None otherwise)."""
        with self._lock:
            prior = self.snapshot_by_response.get(str(previous_response_id))
        return _identity(prior.blocks)[0] if prior is not None else None

    def chain_parent(self, session_id: str, lane: tuple, identity: tuple, compaction: bool,
                     previous_response_id: str | None) -> str | None:
        """The response id of the previous turn of this request's own conversation: what the
        provider's diagnostics are chained to, so its verdict compares the pair the classifier
        compares. None for a new conversation."""
        with self._lock:
            if previous_response_id:
                return str(previous_response_id)  # the turn it names
            state = self.lane_threads.get(lane)
            if state is not None:
                parent, _, new_thread = _best_parent(state, identity, compaction)
                return None if new_thread else parent[3]
            return self.last_response_id.get(session_id)

    # -- one record in, one row out -----------------------------------------------------------

    def ingest(self, rec: TurnRecord) -> tuple[dict, LedgerEntry]:
        """Classify and record one completed turn. Returns (the verdict as the API reports it,
        the ledger row). Raises on a broken record or ledger; the edge decides what that means
        for the request (the proxy fails open)."""
        with self._lock:
            out = self._ingest_locked(rec)
        self.ledger.throttle()  # backpressure once the lock is let go: no commit or sink runs under it
        return out

    def _row_refused(self, entry: LedgerEntry, at: float, exc: Exception) -> None:
        """The ledger's writer could not commit this row (it has said so on stderr): as on the proxy's
        fail-open path, the request is counted as not recorded. A row refused for the file (full, locked,
        read-only: `sqlite3.OperationalError`) is kept for a redelivery of its record; one refused for
        its own value (a number SQLite cannot store) would be refused every time, so it is not, and its
        batch is not failed for it. Called by the ledger, under its lock."""
        import sqlite3

        with self._unwritten_lock:
            self.stats["unwritten"] += 1
            if entry.request_id and isinstance(exc, sqlite3.OperationalError):
                self._unwritten[entry.request_id] = (entry, at)
                while len(self._unwritten) > UNWRITTEN_ROWS:
                    self._unwritten.popitem(last=False)

    def seed_seen(self, request_ids) -> None:
        """Request ids already in the ledger (after a restart): their redelivery is a duplicate."""
        ids = [rid for rid in request_ids if rid]
        with self._lock:
            for rid in reversed(ids):  # given newest first: insert oldest first, so the newest survive eviction
                self._seen[rid] = None
            while len(self._seen) > SEEN_REQUESTS:
                self._seen.popitem(last=False)

    def ingest_many(self, items: list, replay: bool = False) -> dict:
        """A batch from an edge over the wire (POST /api/v1/ingest, or the record log). Each item
        is a record's dict form; malformed ones are reported back by index and skipped, a request
        id already ingested is a duplicate (a retried batch) and skipped, and a record the
        collector itself fails on becomes a failure row (`not_recorded`) rather than a lost
        request. Never raises on bad input; raises on a broken ledger.

        replay: records this collector (or its predecessor) already turned into rows, read again
        after a restart to rebuild the conversation state: no row, no metric, no agreement score,
        and a duplicate check that only seeds the set.

        Answers once the batch's rows are committed, so a sender may count them as delivered (the log
        acknowledges them); raises if the ledger refused any for the file (full, locked), and a
        redelivery of such a record writes the row judged the first time (the conversation's state has
        moved on since). A row refused for its own value is counted (`stats["unwritten"]`), not retried."""
        if not isinstance(items, list):
            raise RecordError("records must be a list")
        if len(items) > MAX_BATCH:
            raise RecordError(f"at most {MAX_BATCH} records per batch")
        accepted, duplicates, rejected = 0, 0, []
        replayed: set = set()
        written: list = []  # request ids whose rows this batch handed to the ledger
        for i, item in enumerate(items):
            try:
                rec = TurnRecord.from_dict(item)
            except RecordError as exc:
                rejected.append({"index": i, "error": str(exc)})
                continue
            if replay:
                # State only. The duplicate set is seeded from the ledger, not from here: a record that
                # was delivered but never written must still be written when it is delivered again.
                if rec.request_id in replayed:
                    continue
                replayed.add(rec.request_id)
                if not rec.failed:
                    try:
                        with self._lock:
                            self._ingest_locked(rec, write=False)
                    except Exception as exc:  # noqa: BLE001 - a record that broke once must not break every start
                        with self._lock:
                            self.stats["errors"] += 1
                        print(f"prefixwise: record {rec.request_id} skipped in replay ({type(exc).__name__}: {exc})",
                              file=sys.stderr, flush=True)
                accepted += 1
                continue
            with self._lock:
                if rec.request_id in self._seen:
                    with self._unwritten_lock:
                        again = self._unwritten.pop(rec.request_id, None)
                    if again is None:
                        duplicates += 1
                        continue
                    self.ledger.record(*again, throttle=False)  # committed below, outside the lock
                    written.append(rec.request_id)
                    accepted += 1
                    continue
                self._seen[rec.request_id] = None
                while len(self._seen) > SEEN_REQUESTS:
                    self._seen.popitem(last=False)
            try:
                if rec.failed:
                    self.ingest_failure(rec)
                else:
                    self.ingest(rec)
            except Exception as exc:  # noqa: BLE001 - one record must not sink the batch
                with self._lock:
                    self.stats["errors"] += 1
                print(f"prefixwise: record {rec.request_id} not classified ({type(exc).__name__}: {exc})",
                      file=sys.stderr, flush=True)
                rec.error = "not_recorded"
                try:
                    self.ingest_failure(rec)
                except Exception:
                    with self._lock:  # nothing written: a retry of this record must not read as a duplicate
                        self._seen.pop(rec.request_id, None)
                    raise
            written.append(rec.request_id)
            accepted += 1
        with self._lock:
            self.stats["duplicates"] += duplicates
            self.stats["rejected"] += len(rejected)
        if written:
            self.ledger.flush()
            with self._unwritten_lock:
                refused = sum(1 for rid in written if rid in self._unwritten)
            if refused:
                raise RuntimeError(f"the ledger refused {refused} row(s) of this batch; send it again")
        return {"accepted": accepted, "duplicates": duplicates, "rejected": rejected}

    def ingest_failure(self, rec: TurnRecord) -> LedgerEntry:
        """A request that produced no verdict (upstream error, cut-off stream, a recording
        failure) is a row too, so error rates exist and every other rate has an honest
        denominator (docs/DATA.md). The ledger write may raise; metrics count it first."""
        entry = LedgerEntry(
            session_id=rec.session_id, agent_id=rec.agent_id, provider=rec.provider,
            model=rec.model, cause=None, prompt_tokens=0, cached_tokens=0, avoidable_tokens=0,
            avoidable_cost=None, task_id=rec.task_id, request_id=rec.request_id,
            status=rec.status, error=str(rec.error or f"http_{rec.status}")[:80], api=rec.api,
            stream=rec.stream, latency_ms=rec.latency_ms, overhead_ms=rec.overhead_ms, **rec.owner_and_edge())
        with self._lock:
            self.ledger.record(entry, throttle=False)  # queued in order, as for verdicts: a redelivery is then counted once
            self.stats["failures"] += 1
        self.ledger.throttle()
        self.metrics.observe(entry)
        return entry

    def _stitch(self, previous_response_id: str, fps: list) -> tuple[list | None, RequestSnapshot | None]:
        """Responses API with previous_response_id: the input holds only new items. The cached
        prefix is the prior turn's blocks plus these, so the comparable request is prior message
        blocks + new message blocks, under this turn's own tools and instructions (both are
        resent). Returns (blocks, prior snapshot); (None, None) if the prior turn was never seen.
        Caller holds the lock."""
        prior = self.snapshot_by_response.get(previous_response_id)
        if prior is None:
            return None, None
        head = [b for b in fps if b.role not in ("messages", "tool_results")]
        new_msgs = [b for b in fps if b.role in ("messages", "tool_results")]
        old_msgs = [b for b in prior.blocks if b.role in ("messages", "tool_results")]
        # The prior turn's system and developer items that opened its input are in the stored
        # response too, after its instructions; a continuing turn resends only the instructions.
        prior_system = [b for b in prior.blocks if b.role == "system"]
        carried = prior_system[sum(1 for b in head if b.role == "system"):]
        return head + carried + old_msgs + new_msgs, prior

    def _instructions_uncached(self, entry: LedgerEntry, rec: TurnRecord, prev: RequestSnapshot | None,
                               curr: RequestSnapshot, priced_model: str, usage: dict) -> str:
        """The instructions_uncached finding, beside the verdict (never a cause): fills the entry's
        instructions_uncached_tokens and _cost and returns the evidence note, or "" when it does not apply.

        OpenAI's Responses API on a model that appends top-level `instructions` after `input`
        (classifier.instructions_after_input) bills them uncached on every request. Claimed only when a
        leading developer message would have been read from the cache instead: the request's instructions
        are the compared turn's (the same block), and this request read something of its prefix. The model
        is the one that answered, or on a declared Azure deployment the declared model only (the request
        names the deployment). The tokens are an estimate (details.instructions_tokens), never more than
        the request's uncached tokens less the cause's own avoidable tokens: on these models the classifier
        compares the instructions where they are sent, before the input, so a miss's avoidable count can
        already hold them, and no token is counted twice."""
        at, was = curr.instructions_at, prev.instructions_at if prev is not None else None
        if (at is None or was is None or not curr.uncacheable_tokens or not curr.usage_known
                or curr.cached_tokens <= 0 or not same_block(prev.blocks[was], curr.blocks[at])):
            return ""
        model = _instructions_model(rec)
        # (the estimate, set where the model appends the instructions after input: curr.uncacheable_tokens)
        tokens = min(curr.uncacheable_tokens, curr.prompt_tokens - curr.cached_tokens - entry.avoidable_tokens)
        if tokens <= 0:
            return ""
        entry.instructions_uncached_tokens = tokens
        entry.instructions_uncached_cost = self.prices.avoidable_cost(priced_model, tokens, curr.prompt_tokens,
                                                                      rec.provider, usage)
        return (f"also (instructions_uncached): the top-level instructions, which {model} appends after input, "
                f"were billed uncached: about {tokens:,} tokens (an estimate: their share of the request's bytes "
                "times its prompt tokens). They are the previous turn's, so as a leading developer message in "
                "input they would have been read from the cache")

    def _rebuild(self, entry: LedgerEntry, result: Classification, prev: RequestSnapshot | None,
                 curr: RequestSnapshot, priced_model: str, usage: dict) -> str:
        """What a history edit cost (prefixwise.compaction): fills the entry's rebuild columns and returns
        the evidence note, or "" when the turn is no edit or no figure would be true. The premium is what
        writing the rebuilt tokens cost above reading them, at what this request wrote (`missed_cost`)."""
        found = rebuild_for_turn(prev, curr, result.cause.value, [c.value for c in result.secondary])
        if found is None:
            return ""
        overhang, rebuild = found.overhang_tokens, found.rebuild_tokens
        waste = result.legit is False
        if waste:
            # The cause's avoidable tokens already count what was cached and not read: the rebuild, and the
            # overhang within it, are a part of them, never more
            overhang = None if overhang is None else min(overhang, entry.avoidable_tokens)
            rebuild = None if rebuild is None else min(rebuild, entry.avoidable_tokens)
        entry.rebuild_basis = found.basis
        entry.rebuild_overhang_tokens, entry.rebuild_tokens = overhang, rebuild
        entry.compaction_shrink_tokens = found.shrink_tokens
        if rebuild is not None:
            entry.rebuild_cost = self.prices.missed_cost(priced_model, rebuild, curr.prompt_tokens,
                                                         curr.provider, usage)
            if waste and entry.rebuild_cost is not None and entry.avoidable_cost is not None:
                entry.rebuild_cost = min(entry.rebuild_cost, entry.avoidable_cost)  # (and so is its cost)
            entry.compaction_saving_cost = self.prices.read_cost(priced_model, found.shrink_tokens,
                                                                 curr.prompt_tokens)
        if found.free or not overhang:  # (free: nothing was rewritten for where a breakpoint sat)
            return ""
        how = ("an estimate: the read and write counts are the provider's, where the changed block starts is "
               "estimated from block sizes" if found.basis == "measured" else
               "an estimate: the provider reported no cache writes, and where the changed block starts is "
               "estimated from block sizes")
        part = " (part of this request's avoidable tokens, not added to them)" if result.legit is False else ""
        return (f"rebuild overhang: the cache was read up to {curr.cached_tokens:,} tokens, the last cached point "
                f"at or before the first changed block, so about {overhang:,} unchanged tokens between it and "
                f"the change were written again{part} ({how}). A breakpoint just before the part that changes, "
                "or the edit made after the cache has expired, would not rewrite them")

    def _declared(self, rec: TurnRecord) -> str | None:
        """The model a record says is declared behind its Azure deployment, when this collector's price
        table names it (exact, dated or cloud id: `PriceTable.row_of`), as an edge checks at startup. A
        record from an edge with another table, or an older edge, may carry one it does not: it is
        ignored (the zone still applies), with one warning per deployment."""
        model = rec.azure_model
        if not model or self.prices.row_of(model)[1] is not None:
            return model
        if self._azure_warned.first(("unknown model", rec.azure_deployment or rec.model)):
            print(f"prefixwise: a record for Azure deployment {rec.model!r} declares {model!r}, which this "
                  "collector's price table does not name: priced by the model the response names instead",
                  file=sys.stderr)
        return None

    def _ingest_locked(self, rec: TurnRecord, write: bool = True) -> tuple[dict, LedgerEntry]:
        """Classify against the conversation's previous turn, hand the row to the ledger's writer, then
        commit the new state. The row comes first: rows are committed in the order they are handed
        over, so in classification order. If `Ledger.record` raises, nothing has changed here, so the
        record can be delivered again and compared with the same predecessor; a row the writer
        refuses later is counted (`_row_refused`)."""
        provider, session_id, usage = rec.provider, rec.session_id, rec.usage
        prompt_tokens, cached = normalize_usage(provider, usage)
        native_reason, response_id, fps = rec.native_reason, rec.response_id, list(rec.blocks)
        now = rec.done_at or time.time()  # when the response completed (a record may arrive later)
        # The gap a cache entry had to survive: from the previous response to this request's send
        # (not to its response: this request's own generation time is not idle time). A request is
        # never sent after it ended: an edge that records a call after the fact may stamp it so.
        started = min(rec.sent_at or now, now)
        stitched = rec.api == "responses" and bool(rec.previous_response_id)
        lane = (session_id, rec.model)
        state = self.lane_threads.get(lane)
        identity = _identity(fps)
        new_thread, interleaved, parent_facts, forgotten = False, False, None, False
        prior_latest = state.latest if state is not None else None
        prior_threads = len(state.threads) if state is not None else 0  # before this turn is added
        if state is not None:
            # Compare with the previous turn of this request's own conversation: the lane's latest
            # turn, unless another conversation interleaved (parallel subagents on one model).
            if stitched:
                parent = state.threads[state.latest]  # (its parent is named: stitched below)
            else:
                parent, interleaved, new_thread = _best_parent(state, identity, rec.compaction_event)
            prev, prev_done, parent_facts, _ = parent
            gap_seconds = max(0.0, started - prev_done)
            cache_age = _age(started, prev, prev_done)
            concurrent = started < prev_done - CLOCK_SKEW  # sent while the compared turn was still in flight
            # An earlier point of its own conversation: every message and tool result it carries
            # opens the compared turn, which goes on after them. Told by the blocks alone, never by
            # the clock: it is the record of an earlier turn delivered late (an edge's batch, a
            # retried delivery) when it was also sent before that turn was, and otherwise a rewind
            # to, or a replay of, an earlier turn.
            earlier = None if stitched else _earlier_point(prev.blocks, fps)
            parent_sent = getattr(prev, "sent_at", None)
            late = earlier is not None and bool(parent_sent) and started < parent_sent - CLOCK_SKEW
        else:
            # First turn on this model: FIRST_WRITE for a new session, else
            # MODEL_SWITCH (the classifier compares models first).
            prev = self.last_snapshot.get(session_id)
            # (a session still known whose latest turn was forgotten for the snapshot budget: nothing to compare)
            forgotten = (not stitched and not rec.thread_start_unseen and prev is None
                         and session_id in self.last_seen)
            gap_seconds = max(0.0, started - self.last_seen[session_id]) if session_id in self.last_seen else None
            cache_age = None  # another model's turn: no cache entry of this model to age
            concurrent = late = False
            earlier, parent_sent = None, None
        unknown_parent, concurrent_verdict = forgotten, False
        # An Anthropic thread's continue request whose thread this edge never saw start: its blocks are
        # only its new messages. Nothing about its history is judged, and it leaves no state behind.
        unseen_thread = bool(rec.thread_start_unseen)
        lifetime_evidence = None  # set below when this turn shows how long the cache held (prefixwise.lifetime)
        if stitched:
            stitched_fps, prior = self._stitch(str(rec.previous_response_id), fps)
            if stitched_fps is None:
                unknown_parent = True  # continues a turn this collector never saw
            else:
                fps, prev = stitched_fps, prior
                # Its conversation is its parent's: file it there, and time the gap from it.
                identity = _identity(fps)
                mine = state.threads.get(identity[0]) if state is not None else None
                if mine is not None:
                    gap_seconds, parent_facts = max(0.0, started - mine[1]), mine[2]
                # The age of what it could read is counted from the turn it continues, which need
                # not be the conversation's latest (two turns can continue one response).
                cache_age = _age(started, prior, mine[1] if mine is not None and mine[0] is prior else None)
        curr = RequestSnapshot(model=rec.model, provider=provider, blocks=fps,
                               prompt_tokens=prompt_tokens, cached_tokens=cached,
                               gap_seconds=gap_seconds, cache_age_seconds=cache_age,
                               compaction_event=rec.compaction_event,
                               params=dict(rec.params), has_breakpoint=rec.has_breakpoint,
                               ttl_seconds=rec.ttl_seconds, fork_parent_session_id=rec.fork_of,
                               session_id=session_id)
        curr.engine = rec.engine is not None
        if unknown_minimum(curr):  # (before any verdict: an earlier point of the conversation is judged with it too)
            curr.observed_read_step = self.read_steps.estimate(provider, rec.model)
        curr.engine_caches = rec.engine_caches
        curr.block_size = rec.engine_block
        # (Gemini: by the model that answered, `modelVersion`, where the response names one)
        curr.cache_reported = cache_reported(provider, usage, model=rec.response_model or rec.model)
        curr.answered_model = rec.response_model
        if provider == "gemini":
            curr.served_model = rec.response_model
            curr.continuation = rec.facts.continuation
        parts = breakdown(provider, usage)
        curr.cache_written = parts.writes
        curr.cache_written_12h = parts.cache_write_12h
        curr.write_reported = write_reported(provider, usage)
        curr.sent_at = started
        curr.new_thread, curr.interleaved = new_thread, interleaved
        curr.shared_session = rec.session_shared or rec.session_is_user
        facts = rec.facts
        curr.last_block_marked = last_block_marked(facts)
        curr.marked_tokens = marked_tokens(facts, rec.blocks, prompt_tokens)
        if rec.api == "responses" and facts.instructions:  # their block is the first system block (fps: stitched)
            curr.instructions_at = next((i for i, b in enumerate(fps) if b.role == "system"), None)
            if instructions_after_input(provider, _instructions_model(rec)):
                # never cached on this model: whether the prefix was read is judged without them
                curr.uncacheable_tokens = instructions_tokens(fps, curr.instructions_at, prompt_tokens) or 0
        curr.shared_breakpoint = not stitched and state is not None and shared_breakpoint(parent_facts, facts)
        if rec.engine_verdict is not None:
            verdict = rec.engine_verdict
            curr.evicted_blocks, curr.resident_blocks = verdict[0], verdict[1]
            curr.routed = tuple(verdict[2]) if len(verdict) > 2 and verdict[2] is not None else None
        # Only a verdict the join made on a hit counts as restored (engines.Restored, sent as a 4th
        # element): a miss's removed blocks on a turn the classifier calls a hit were never restored.
        restored = bool(rec.engine_verdict and len(rec.engine_verdict) > 3 and rec.engine_verdict[3] is True)
        early = None
        if earlier is not None and not rec.compaction_event and not unknown_parent:
            # (With a compaction event it is compared as always: a compaction is what it is.)
            # Its predecessor is the turn before this point, not the one at hand, which is a later
            # turn of the conversation: nothing in its conversation changed, and no change is
            # claimed there. The rules that compare nothing still apply (a compared turn too short
            # to cache), and so does the comparison of tools and system prompt, which stands against
            # any turn of the lane.
            point = f"an earlier point of this conversation (its {earlier[0]} blocks open the compared turn's {earlier[1]})"
            if late:
                why = (f"{point}: its record arrived late, after a later turn's; it was sent "
                       f"{parent_sent - started:.1f} s before that turn")
            elif parent_sent and started >= parent_sent:
                why = (f"{point}, sent {started - parent_sent:.1f} s after that turn: the conversation was rewound "
                       "to an earlier turn, or an earlier turn was sent again")
            elif parent_sent:
                why = f"{point}, sent within the clock allowance of that turn: a rewind, a replay or a late record"
            else:
                why = f"{point}: a rewind, a replay or a late record (when that turn was sent is not known)"
            early = classify(prev, curr, native_reason=native_reason, earlier_point=why)
        if unknown_parent:
            result = Classification(MissCause.UNKNOWN, None, UNSEEN_PARENT if stitched else FORGOTTEN_PARENT,
                                    native_reason=native_reason)
        elif unseen_thread:
            result = Classification(MissCause.UNKNOWN, None, UNSEEN_THREAD, native_reason=native_reason)
            # (compared with nothing: no gap, no age, no previous turn's figures)
            prev, parent_facts, gap_seconds, cache_age = None, None, None, None
        elif early is not None and early.own_read:
            # Tools and system as they were: judged by its own read. (Nothing was compared, so the
            # row says nothing of how long the cache lasts: no lifetime evidence.)
            result = early
        elif (concurrent and not stitched and not new_thread
              and curr.cached_tokens < 0.5 * (min(prev.prompt_tokens, prompt_tokens) if prev.prompt_tokens
                                             else prompt_tokens)):
            # (A new conversation was compared with another conversation's turn only to find its
            # lane: it has no previous turn of its own to have overlapped.)
            # It could not have read what the compared turn wrote (that was still being written), and
            # the record of an earlier turn may be the one that arrived late: no cause is claimed.
            concurrent_verdict = True
            result = Classification(MissCause.UNKNOWN, None,
                                    f"sent {prev_done - started:.1f} s before the previous turn of this conversation "
                                    "had finished: a parallel request, or its record arrived late; it could not have "
                                    "read that turn's cache write", native_reason=native_reason)
        else:
            learn = rec.ttl_seconds is None and rec.engine is None and provider != "anthropic"
            if learn:
                curr.observed_lifetime = self.lifetimes.estimate(provider, rec.model)
            # (An earlier point whose tools or system prompt changed: that change, weighed as always.)
            result = early if early is not None else classify(prev, curr, native_reason=native_reason)
            if learn and prev is not None and gap_seconds is not None and prompt_tokens > 0 and curr.cache_reported:
                lifetime_evidence = (1 if result.cause is MissCause.NONE else 0 if result.cold_unchanged else None)
            if interleaved:
                result.evidence = (f"{result.evidence}; compared with this conversation's last turn "
                                   "(another conversation in this session came between)")
        if rec.fallback_from and not unseen_thread:
            # Server-side fallback: the provider had another model write this response. Its turn is that
            # model's (rec.model), compared with that model's previous turn: a hit there (sticky routing
            # to the fallback model) is judged as any hit. A miss for the change of model is the
            # provider's doing, not the client's: expected.
            if result.cause is MissCause.MODEL_SWITCH:
                result.legit = True
                why = ("and each model has its own cache" if not cached else
                       f"and {cached} of its prompt tokens were billed as cache reads (fallback credit, or a "
                       "cache that model already held)")
                result.evidence = (f"the provider fell back from {rec.fallback_from} to {rec.model} (server-side "
                                   f"fallback), {why} ({result.evidence})")
            elif rec.model == rec.fallback_from and result.cause is not MissCause.NONE:
                # (the response names no model: the turn stayed in the requested model's lane)
                result = Classification(MissCause.MODEL_SWITCH, True,
                                        "a fallback model wrote this response (server-side fallback; the response "
                                        "does not name it), and its cache is its own "
                                        f"(classifier: {result.cause.value}, {result.evidence})",
                                        result.secondary + [result.cause], native_reason)
        was = getattr(prev, "answered_model", None) if prev is not None else None
        switched = bool(
            was and rec.response_model and not rec.fallback_from and prev.model == curr.model
            and not _same_answer(str(was), str(rec.response_model), rec.model)
            and result.cause not in (MissCause.NONE, MissCause.FIRST_WRITE, MissCause.FORK_BOUNDARY,
                                     MissCause.BELOW_MIN_PREFIX)
            and not (concurrent_verdict or unknown_parent or unseen_thread or new_thread or result.own_read))
        if switched:
            # The same model id, answered by another model than the compared turn (#259): the provider or a
            # gateway switched it (a deprecated id re-routed, a router's pick, a harness's forced upgrade), and
            # each model has its own cache. Not the client's doing, and not waste. The provider compared another
            # model's cache (score=False), and a cold read here says nothing of how long the cache holds.
            result = Classification(MissCause.MODEL_SWITCH, True,
                                    f"{rec.model} was answered by {was} before and by {rec.response_model} now: "
                                    "the provider or a gateway switched the model, not the request, and each model "
                                    f"has its own cache (classifier: {result.cause.value}, {result.evidence})",
                                    result.secondary + [result.cause], native_reason, score=False,
                                    detail=PROVIDER_SWITCHED)
            lifetime_evidence = None
        # The why behind the cause, where the evidence allows (prefixwise.details).
        prev_facts = parent_facts if state is not None else self.session_facts.get(session_id)
        if prev is None or stitched:
            prev_facts = None  # a stitched branch: the lane's latest request may be another branch
        # Whether the classifier judged an unchanged prompt that came back short (it says so itself:
        # a new conversation, a changed block, a request with no markers are not that). Read before
        # a detail can replace the verdict below.
        unchanged_prompt = result.cold_unchanged and not result.own_read
        # No detail on a turn left unjudged (in flight with its previous turn, or continuing one never
        # seen) or judged by its own read: its timing is not a gap, the facts at hand are another
        # turn's, and a detail could promote it to a cause.
        # (and none on a switch the provider made: its detail is provider_switched, and no other applies)
        undetailed = concurrent_verdict or unknown_parent or unseen_thread or result.own_read or switched
        new_cause, detail, why = (None, None, "") if undetailed else detail_for(result.cause.value, prev_facts, facts,
                                            prompt_tokens=prompt_tokens, cached_tokens=cached,
                                            evicted_blocks=curr.evicted_blocks if rec.engine_caches == 1 and restored else None,
                                            engine=rec.engine is not None,
                                            prompt_served=prev is not None and served_all(prev, curr))
        if detail is None:
            # The classifier's own, from the blocks alone (whitespace_only), when the facts name none:
            # one the facts name explains the miss better (markers ignored: nothing was cached at all).
            detail = result.detail
        if new_cause:
            cause_name, legit = new_cause
            result = Classification(MissCause(cause_name), legit,
                                    f"{why} (classifier: {result.cause.value}, {result.evidence})",
                                    result.secondary + [result.cause], native_reason)
        elif why:
            result.evidence = f"{result.evidence}; {why}"
        # Gemini: a model that does not cache implicitly (before Gemini 2.5, Gemma) and read nothing from
        # an explicit cache keeps no prefix for this request to read, like an engine with no prefix cache.
        no_cache_model = provider == "gemini" and not curr.cache_reported
        if (facts.no_prefix_cache or no_cache_model) and result.cause is not MissCause.NONE:
            # Nothing could have been read back: not an eviction, not routing, not the client's edit,
            # and no detail's advice (move a timestamp, stagger requests) would change that.
            detail = None
            served = rec.response_model or rec.model
            if no_cache_model and gemini_caches_implicitly(served) is None:
                # An id that names no Gemini version (and no -latest alias), with no modelVersion to place it:
                # whether it caches is not known, so a read of 0 is neither a hit nor a miss.
                result = Classification(MissCause.UNKNOWN, None,
                                        f"{served} names no Gemini version, so whether it caches implicitly is not "
                                        "known (Gemini 2.5 and later do), and it read nothing from an explicit cache; "
                                        f"no cause is claimed (classifier: {result.cause.value})", [], native_reason)
            else:
                why = (f"{served} does not cache implicitly (Gemini 2.5 and later do) and read nothing from an "
                       "explicit cache" if no_cache_model else
                       "the engine keeps no prefix cache (SGLang --disable-radix-cache)")
                result = Classification(MissCause.UNKNOWN, True,
                                        f"{why}, so every turn recomputes its prompt; no cause applies (classifier: "
                                        f"{result.cause.value})", [], native_reason)

        if rec.gateway_note and unchanged_prompt and parts.writes and result.cause is not MissCause.NONE:
            # The edge knows why an unchanged prompt may have been written again (a gateway's own bug): said
            # beside the verdict, which stands.
            result.evidence = f"{result.evidence}; {rec.gateway_note}"

        # (No "first changed" block on a row judged by its own read: nothing was compared.)
        div = (first_divergence(prev.blocks, curr.blocks, engine=curr.engine)
               if prev is not None and not result.own_read else None)
        # Priced as the model that answered, never as the one that was asked for: behind a gateway's
        # fallback routing they can be different models at different prices.
        # (On Bedrock the answer names the model only; the endpoint that was called sets the price. On
        # Google Cloud no id names it: the location the request was sent to does. On Azure, the zone its
        # deployment was declared in.)
        if azure_zone(rec.azure_zone) is not None:
            deployment = rec.azure_deployment or rec.model  # as sent
            declared = self._declared(rec)
            priced, passed, substituted, misnamed = azure_priced_as(
                rec.model, rec.response_model, rec.azure_zone, declared, self.prices, provider, deployment)
            priced_model = str(priced or rec.model)
            if passed and self._azure_warned.first(("passed over", deployment)):
                print(azure_passed_over_warning(deployment, declared, rec.response_model or rec.model), file=sys.stderr)
            if substituted and self._azure_warned.first(("same family", deployment)):
                print(azure_substitution_warning(deployment, rec.response_model or rec.model, declared,
                                                 priced=self.prices.rates_for(priced_model) is not None),
                      file=sys.stderr)
            if misnamed and self._azure_warned.first(("named like", deployment)):
                print(azure_misnamed_warning(deployment, misnamed, declared,
                                             priced=self.prices.rates_for(priced_model) is not None,
                                             named_priced=self.prices.has_rate(misnamed)),
                      file=sys.stderr)
        else:
            priced_model = str(priced_as(rec.model, rec.response_model, rec.vertex_location) or rec.model)
        held = held_for_turn(prev, result.cause.value, cached)
        entry = LedgerEntry(
            session_id=session_id, agent_id=rec.agent_id,
            provider=provider, model=rec.model, cause=result.cause.value,
            prompt_tokens=prompt_tokens, cached_tokens=cached,
            avoidable_tokens=avoidable_for_turn(result.legit, prompt_tokens, cached,
                                                prev.prompt_tokens if prev else None, held),
            avoidable_cost=None, legit=result.legit, native_reason=native_reason,
            **self.prices.cost_fields(priced_model, provider, usage),
            task_id=rec.task_id, request_id=rec.request_id,
            completion_tokens=completion_tokens_of(provider, usage),
            fixes=",".join(rec.fixes_applied) or None,
            cache_markers_from=rec.cache_markers_from, waited_on=rec.facts.waited_on, **rec.owner_and_edge(),
            status=rec.status, api=rec.api, stream=rec.stream,
            uncached_tokens=parts.uncached_input,
            cache_write_tokens=parts.writes,
            latency_ms=rec.latency_ms, gap_seconds=gap_seconds,
            evidence=result.evidence,
            secondary_causes=",".join(c.value for c in result.secondary) or None,
            divergence_role=div["role"] if div else None, divergence_index=div["index"] if div else None,
            divergence_offset=div.get("offset") if div else None, divergence_span=div.get("span") if div else None,
            detail=detail, cache_ttl_seconds=rec.ttl_seconds, overhead_ms=rec.overhead_ms,
            cache_age_seconds=cache_age,
            # on Azure, `model` is the deployment as sent: the id priced is kept for the report
            priced_model=priced_model if rec.azure_zone else None,
        )
        if rec.fallback_from and entry.cost is not None:
            # A server-side fallback's declined attempts that produced output are billed too, each at its
            # own model's rates (usage.iterations is the per-attempt record; the top-level usage is the
            # answering attempt's alone). One declined before any output is billed only in some refusal
            # categories, which the usage does not carry: not priced (the cost is then understated).
            for declined_model, attempt in _declined_attempts(usage):
                # (on a declared Azure deployment, in its zone too)
                declined_model = str(priced_as(declined_model, declined_model, azure_zone_of=rec.azure_zone)
                                     or declined_model)
                extra = self.prices.cost_fields(declined_model, provider, attempt)
                if extra["cost"] is None:  # a rate not known: the request's cost is not known
                    entry.cost = entry.cost_cache_read = entry.cost_input = None
                    entry.cost_cache_write = entry.cost_output = None
                    break
                for name in ("cost", "cost_cache_read", "cost_input", "cost_cache_write", "cost_output"):
                    setattr(entry, name, round((getattr(entry, name) or 0.0) + extra[name], 8))
        entry.avoidable_cost = self.prices.avoidable_cost(priced_model, entry.avoidable_tokens, prompt_tokens,
                                                          provider, usage)
        # What an expiry sent again: only for a prompt the classifier judged unchanged, a previous
        # turn whose usage reports what it wrote (so what it left is known, zero included), and a
        # request whose own usage does too (so what its markers cover is known).
        left = prev.cached_tokens + prev.cache_written if prev is not None and prev.write_reported else None
        entry.missed_tokens = missed_for_turn(entry.cause, result.legit, prompt_tokens, cached,
                                              prev.prompt_tokens if prev else None, left,
                                              unchanged=unchanged_prompt,
                                              covered_tokens=cached + entry.cache_write_tokens
                                              if write_reported(provider, usage) else None,
                                              marker_shared=last_marker_shared(prev_facts, rec.facts))
        if entry.missed_tokens is not None:
            entry.missed_cost = self.prices.missed_cost(priced_model, entry.missed_tokens, prompt_tokens,
                                                        provider, usage)
        note = "" if undetailed else self._instructions_uncached(entry, rec, prev, curr, priced_model, usage)
        if note:  # (a finding beside the verdict, which stays as it is)
            result.evidence = entry.evidence = f"{entry.evidence}; {note}"
        note = "" if undetailed else self._rebuild(entry, result, prev, curr, priced_model, usage)
        if note:  # (what the edit cost, beside the verdict)
            result.evidence = entry.evidence = f"{entry.evidence}; {note}"
        if entry.cost is None:  # no rates, or no usage: nothing about this request has a dollar figure
            entry.avoidable_cost = entry.missed_cost = entry.instructions_uncached_cost = None
            entry.rebuild_cost = entry.compaction_saving_cost = None
        # The previous turn's cache write, left unread: only when that turn is this conversation's
        # own: the same opening message, its own interleaved turn, or a compaction (which rewrites
        # the opening) while no other conversation shares the lane. Not another conversation this
        # request fell back to (a same-model side call), nor an edited opening message, which
        # identity alone cannot tell from one.
        own = state is not None and not new_thread and (
            interleaved or identity[0] == prior_latest
            or (rec.compaction_event and prior_threads <= 1))
        if own and prev_facts is not None and prev is not None and prompt_tokens > 0:
            w5, w1, cw, w12 = unread_write(result.cause.value, cached, prev_facts.write_5m, prev_facts.write_1h,
                                           prev_facts.cache_write, prev.cached_tokens, prev.cache_written_12h)
            if w5 or w1 or cw or w12:
                entry.unread_write_tokens = w5 + w1 + cw + w12
                entry.unread_write_cost = self.prices.write_surcharge(priced_model, prev.prompt_tokens, w5, w1, cw,
                                                                      write_12h=w12)
        if entry.cost is not None:
            entry.price_as_of = self.prices.as_of
        if lifetime_evidence == 0 and detail == "cache_key_changed":
            lifetime_evidence = None  # a changed cache key explains the cold read, not the cache's lifetime
        entry.lifetime_evidence = lifetime_evidence

        if write:  # the row first (queued): a row refused here leaves the state untouched for a redelivery
            self.ledger.record(entry, throttle=False)  # the caller applies backpressure outside the lock
            if lifetime_evidence is not None:  # only once written: a replay or a redelivery is not counted twice
                self.lifetimes.observe(provider, rec.model, gap_seconds, hit=bool(lifetime_evidence))
            if cached > 0 and not entry.error and unknown_minimum(curr):  # (likewise only once written)
                self.read_steps.observe(provider, rec.model, cached)
            self.metrics.observe(entry)
            self.stats["records"] += 1
            if concurrent_verdict:
                self.stats["concurrent"] += 1
            if result.score:  # a verdict overriding the compared pair is not an (dis)agreement
                self.scorer.record(result.cause, native_reason, provider)
        # Then the conversation state this turn leaves behind. (A record that arrived late is an
        # older turn: it must not become the conversation's latest, which the later one already is.
        # A later turn that continues its response must still find it.)
        if late:
            if response_id and rec.api == "responses":
                self.snapshot_by_response[response_id] = curr
        elif unseen_thread:
            pass  # its blocks are a fragment of a conversation not known here: no turn to compare the next with
        else:
            self.last_seen[session_id] = now
            self.session_facts[session_id] = facts
            self.last_snapshot[session_id] = curr
            if state is None:
                state = _Lane()
            state.threads[identity[0]] = (curr, now, facts, response_id)
            state.threads.move_to_end(identity[0])
            while len(state.threads) > LANE_THREADS or (
                    len(state.threads) > min(LANE_THREADS_FLOOR, LANE_THREADS)
                    and sum(len(t[0].blocks) for t in state.threads.values()) > LANE_BLOCKS):
                state.threads.popitem(last=False)
            state.latest = identity[0]
            self.lane_threads[lane] = state  # (re)assigning refreshes the lane in the LRU
            if response_id:
                self.last_response_id[session_id] = response_id
                if rec.api == "responses":
                    self.snapshot_by_response[response_id] = curr
        return {"request_id": rec.request_id, "status": rec.status, "cause": result.cause.value,
                "legit": result.legit, "native_reason": native_reason, "usage": usage,
                "prompt_tokens": prompt_tokens, "cached_tokens": cached,
                "avoidable_tokens": entry.avoidable_tokens, "fixes_applied": list(rec.fixes_applied),
                "cost": entry.cost, "avoidable_cost": entry.avoidable_cost, "evidence": result.evidence}, entry
