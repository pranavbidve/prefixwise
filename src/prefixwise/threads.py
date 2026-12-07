"""Anthropic message threads (beta `message-threads-2026-08-12`): the conversation a thread request stands for.

A request with ``"thread": {"type": "create"}`` carries the whole conversation. Each later request
(``"thread": {"type": "continue", "previous_message_id": ...}``) carries only the messages since
that response, and leaves ``system`` and ``tools`` out: the API keeps them, and the other fixed
fields, from the create request, and rebuilds the conversation before it calls the model. The
prompt the cache sees is that rebuilt conversation, so that is what Prefixwise judges.

The edge keeps, per response of a thread, its parent response, the messages its request added and
the assistant's reply; the create keeps the system prompt, the tools and the fixed fields that are
judged. A continue request is judged as the stored conversation plus its own messages. The request
itself goes upstream unchanged: Prefixwise never rewrites a thread request into a full one.

What is kept is prompt text and completions: the system prompt, the tools, every message and every
reply of the thread. It is held in this process's memory only, as compact JSON, and is never
written to the ledger or to disk, never put in a record (a record carries only hashes, so nothing of
it reaches a collector, a sink or a span), and never logged. Not kept: `mcp_servers` (their
authorization tokens) and `container`, which nothing judged reads. It is bounded three ways, per store
(one per edge instance: a process with several edges holds up to this much for each):

- a thread is dropped ``THREAD_SECONDS`` after its last use (one hour, the longest the API keeps a
  thread after its last use; one background sweep for the process drops it even when no request
  comes);
- at most ``THREADS`` threads, the least recently used dropped first;
- at most ``THREAD_BYTES`` bytes of JSON between them, the least recently used dropped first; a
  thread larger than that alone is not kept.

A continue request whose previous response is not here (another process saw it, a restart, a
dropped thread) cannot be expanded: it is judged as having no known history. Its own turn (its new
messages and its reply) is kept aside, as an orphan, for at most two minutes, and joined to its
thread if the previous response is recorded in that time, as when an edge records calls out of
order. Orphans take at most a sixteenth of the budget and are dropped before any thread.
"""

from __future__ import annotations

import json
import os
import threading
import time
import weakref
from collections import OrderedDict

# Threads remembered at once by an edge; the least recently used is dropped first.
THREADS = max(1, int(os.environ.get("PREFIXWISE_THREADS", "256")))
# ... the conversations they hold, in bytes of compact JSON between them (the text itself: the create
# request's system prompt, tools and messages, then each turn's new messages and reply). Held as
# that JSON, so the memory it takes is about this, plus about 300 bytes per turn. Past the budget the
# least recently used threads go; a thread that alone is larger than the budget is not kept.
THREAD_BYTES = max(0, int(os.environ.get("PREFIXWISE_THREAD_BYTES", str(256 * 1024 * 1024))))
# ... and for at most this long after a thread's last use (the API deletes a thread at most an hour
# after its last use, and it expires 5 minutes after its last request: nothing older can be continued).
THREAD_SECONDS = max(1.0, float(os.environ.get("PREFIXWISE_THREAD_SECONDS", "3600")))
# Continue requests whose previous response is not known yet (an orphan), kept to be joined to it when
# that response is recorded soon after (an edge's calls recorded out of order, within seconds): at most
# this many, for at most this long, in at most this share of the budget (1/16), and never at a live
# thread's expense. After a restart every continue of an old thread is one, and none will join.
ORPHANS = 64
ORPHAN_SECONDS = 120.0
ORPHAN_SHARE = 16

# Sent on the create request only, kept by the thread (a continue request that sends them is refused).
CREATE_ONLY = ("system", "tools")
# Fixed fields kept from the create request where a continue request leaves one out (the API refuses
# one that differs). Only those the judging reads: not `mcp_servers` (it carries authorization
# tokens) or `container`.
FIXED = ("model", "tool_choice", "thinking", "context_management", "output_config", "cache_control")


def thread_of(provider: str, body: dict) -> dict | None:
    """The request's `thread` field, when it is an Anthropic thread request; None otherwise."""
    thread = body.get("thread") if provider == "anthropic" and isinstance(body, dict) else None
    if isinstance(thread, dict) and thread.get("type") in ("create", "continue"):
        return thread
    return None


def fallback_entry(payload: dict) -> dict | None:
    """Server-side fallback (beta `server-side-fallback-2026-07-01`): a response written by a fallback
    model carries a `fallback_message` entry in `usage.iterations` (on a stream, in the final
    message_delta). The last one is the attempt that answered; None when there is none."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    iterations = usage.get("iterations") if isinstance(usage, dict) else None
    if not isinstance(iterations, list):
        return None
    served = [e for e in iterations if isinstance(e, dict) and e.get("type") == "fallback_message"]
    return served[-1] if served else None


def fallback_of(payload: dict) -> tuple[bool, str | None]:
    """(fell back, the model that answered: the entry's own `model`, else the response's top-level
    `model`, which names the model that produced the message)."""
    entry = fallback_entry(payload)
    if entry is None:
        return False, None
    model = entry.get("model") or payload.get("model")
    return True, (str(model) if model else None)


def reply_of(payload: dict) -> dict | None:
    """The assistant message a response adds to its thread's conversation; None when the response
    carries no content (a usage-only record)."""
    content = payload.get("content") if isinstance(payload, dict) else None
    if isinstance(content, (list, str)):
        return {"role": "assistant", "content": content}
    return None


def _dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


class _Thread:
    __slots__ = ("fixed", "last_used", "size", "turns")

    def __init__(self, fixed: str, now: float):
        self.fixed = fixed  # JSON of the kept fields
        self.turns: dict[str, tuple] = {}  # response id -> (parent id or None, added JSON, reply JSON or None, rebuilt)
        self.size = len(fixed)
        self.last_used = now


class ThreadStore:
    """Each thread's conversation, by response id. Thread-safe (its own lock); JSON is made and read
    outside it, so a large conversation does not hold up other requests."""

    def __init__(self, limit: int | None = None, max_bytes: int | None = None, ttl: float | None = None,
                 clock=time.monotonic):
        self.limit = THREADS if limit is None else max(1, limit)
        self.max_bytes = THREAD_BYTES if max_bytes is None else max(0, max_bytes)
        self.ttl = THREAD_SECONDS if ttl is None else ttl
        self.orphan_ttl = min(self.ttl, ORPHAN_SECONDS)
        self.orphan_bytes_max = self.max_bytes // ORPHAN_SHARE
        self.clock = clock
        self.threads: OrderedDict[str, _Thread] = OrderedDict()  # by the create response's id, least recent first
        self.root_of: dict[str, str] = {}  # response id -> its thread's create response id
        self.orphans: OrderedDict[str, tuple] = OrderedDict()  # previous id -> (id, added, reply, size, when)
        self.thread_bytes = 0
        self.orphan_bytes = 0
        self._lock = threading.RLock()
        self._closed = False

    @property
    def bytes(self) -> int:
        return self.thread_bytes + self.orphan_bytes

    def __len__(self) -> int:
        return len(self.threads)

    def __contains__(self, response_id) -> bool:
        with self._lock:
            self._prune()
            return str(response_id) in self.root_of

    def seen(self, response_id) -> bool:
        """Known here: a thread's response, or an orphan kept to be joined to its thread."""
        rid = str(response_id)
        with self._lock:
            self._prune()
            return rid in self.root_of or any(o[0] == rid for o in self.orphans.values())

    # -- reading -----------------------------------------------------------------------------

    def expand(self, previous_id: str, body: dict) -> tuple[dict, set] | None:
        """The full request a continue request stands for, and the positions in its messages of the
        replies the edge rebuilt from responses (compared as rendered, not by bytes: a client sends
        its own copy back with its block fields in its own order). The thread's system prompt, tools
        and kept fixed fields, its conversation up to and including `previous_id`'s reply, then this
        request's own messages; fields this request sends itself are its own. None when
        `previous_id` is unknown."""
        with self._lock:
            self._prune()
            root = self.root_of.get(str(previous_id))
            thread = self.threads.get(root) if root is not None else None
            if thread is None:
                return None
            chain, rid = [], str(previous_id)
            while rid is not None:
                turn = thread.turns.get(rid)
                if turn is None:  # (never: a thread is dropped whole)
                    return None
                chain.append(turn)
                rid = turn[0]
            thread.last_used = self.clock()
            self.threads.move_to_end(root)  # in use: the least recently used go first
            fixed = thread.fixed
        messages: list = []
        rebuilt: set = set()
        for _, added, reply, marked in reversed(chain):
            start = len(messages)
            messages.extend(json.loads(added))
            rebuilt.update(start + i for i in marked)
            if reply is not None:
                rebuilt.add(len(messages))
                messages.append(json.loads(reply))
        full = json.loads(fixed)
        full.update({k: v for k, v in body.items() if k not in ("thread", "messages", *CREATE_ONLY)})
        new = body.get("messages")
        full["messages"] = messages + (list(new) if isinstance(new, list) else [])
        return full, rebuilt

    # -- writing -----------------------------------------------------------------------------

    def remember(self, response_id: str, previous_id: str | None, body: dict, reply: dict | None,
                 rebuilt=()) -> None:
        """Keep a thread response: a create's (`previous_id` None; `body` is the full request, and
        `rebuilt` the positions of its messages that were rebuilt from responses, when the edge
        starts a thread again from a continue it expanded) or a continue's (`body` is the request
        as sent: only its messages are new). A continue whose previous response is not known here is
        kept aside, and joined to its thread if that response is recorded soon after."""
        response_id = str(response_id)
        msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
        added, answer = _dumps(msgs), (_dumps(reply) if reply is not None else None)
        fixed = _dumps({k: body[k] for k in (*CREATE_ONLY, *FIXED) if k in body}) if previous_id is None else None
        marks = tuple(sorted(i for i in rebuilt if 0 <= i < len(msgs)))
        size = len(added) + (len(answer) if answer is not None else 0)
        with self._lock:
            self._prune()
            now = self.clock()
            if previous_id is None:
                self._drop(response_id)
                thread, root = _Thread(fixed, now), response_id
                self.threads[root] = thread
                self.thread_bytes += thread.size
            else:
                root = self.root_of.get(str(previous_id))
                thread = self.threads.get(root) if root is not None else None
                if thread is None:
                    self._orphan(str(previous_id), response_id, added, answer, size, now)
                    return
                if response_id in thread.turns:  # the same response recorded twice: nothing new
                    return
            self._add(thread, root, response_id, None if previous_id is None else str(previous_id),
                      added, answer, marks, size, now)
            _watch(self)

    def _add(self, thread: _Thread, root: str, rid: str, parent: str | None, added: str, answer: str | None,
             marks: tuple, size: int, now: float) -> None:
        thread.turns[rid] = (parent, added, answer, marks)
        thread.size += size
        thread.last_used = now
        self.thread_bytes += size
        self.root_of[rid] = root
        self.threads.move_to_end(root)
        # A continue recorded before the response it continues (an edge's callbacks out of order).
        orphan = self.orphans.pop(rid, None)
        if orphan is not None:
            child, o_added, o_answer, o_size, _ = orphan
            self.orphan_bytes -= o_size
            if child not in thread.turns:
                self._add(thread, root, child, rid, o_added, o_answer, (), o_size, now)
                return  # (the recursion has evicted for the whole chain)
        if thread.size > self.max_bytes:  # larger than the whole budget by itself: not kept
            self._drop(root)
        while len(self.threads) > self.limit or self.bytes > self.max_bytes:
            if self.bytes > self.max_bytes and self.orphans:
                # Over the byte budget, orphans go first: a live thread is worth more than one that may
                # never join. (They are not counted among the threads: over the count, a thread goes.)
                self.orphan_bytes -= self.orphans.popitem(last=False)[1][3]
                continue
            oldest = next(iter(self.threads), None)
            if oldest is None or oldest == root:  # (this thread is the most recent: it goes last)
                break
            self._drop(oldest)

    def _orphan(self, parent: str, rid: str, added: str, answer: str | None, size: int, now: float) -> None:
        """Keep a continue whose previous response is not known: for at most `orphan_ttl` seconds, in at
        most a 1/ORPHAN_SHARE share of the budget, and never at a live thread's expense."""
        old = self.orphans.pop(parent, None)
        if old is not None:
            self.orphan_bytes -= old[3]
        if size > self.orphan_bytes_max:  # (not kept: and it must not push the others out first)
            return
        self.orphans[parent] = (rid, added, answer, size, now)
        self.orphan_bytes += size
        while self.orphans and (len(self.orphans) > ORPHANS or self.orphan_bytes > self.orphan_bytes_max
                                or self.bytes > self.max_bytes):
            self.orphan_bytes -= self.orphans.popitem(last=False)[1][3]
        _watch(self)

    def drop(self, root: str) -> None:
        with self._lock:
            self._drop(root)

    def _drop(self, root: str) -> None:
        thread = self.threads.pop(root, None)
        if thread is None:
            return
        self.thread_bytes -= thread.size
        for rid in thread.turns:
            if self.root_of.get(rid) == root:
                del self.root_of[rid]

    # -- the time limit ------------------------------------------------------------------------

    def prune(self) -> bool:
        """Drop the threads last used more than `ttl` seconds ago, and the orphans kept longer than
        `orphan_ttl`. True when nothing is left."""
        with self._lock:
            self._prune()
            return not self.threads and not self.orphans

    def _prune(self) -> None:
        now = self.clock()
        while self.threads:
            root, thread = next(iter(self.threads.items()))
            if thread.last_used > now - self.ttl:
                break
            self._drop(root)
        while self.orphans and next(iter(self.orphans.values()))[4] <= now - self.orphan_ttl:
            self.orphan_bytes -= self.orphans.popitem(last=False)[1][3]

    def close(self) -> None:
        """Let go of everything held, and stop being swept."""
        with self._lock:
            self._closed = True
            self.threads.clear()
            self.root_of.clear()
            self.orphans.clear()
            self.thread_bytes = self.orphan_bytes = 0
        _unwatch(self)


# One background sweep for every store of the process, while any holds something: a quiet edge drops
# its threads on time too. It holds the stores weakly, so a store no one uses any more (a Recorder per
# job) is let go with what it held, sweep or not.
_watched: "weakref.WeakSet[ThreadStore]" = weakref.WeakSet()
_watch_lock = threading.Lock()
_wake = threading.Event()
_sweeper: list = [None]


def _watch(store: ThreadStore) -> None:
    if store._closed:
        return
    with _watch_lock:
        new = store not in _watched
        _watched.add(store)
        if _sweeper[0] is None or not _sweeper[0].is_alive():
            _sweeper[0] = threading.Thread(target=_sweep, name="prefixwise-threads", daemon=True)
            _sweeper[0].start()
    if new:
        _wake.set()  # (its time limit may be shorter than the sweep's interval)


def _unwatch(store: ThreadStore) -> None:
    with _watch_lock:
        _watched.discard(store)


def _sweep() -> None:
    while True:
        with _watch_lock:
            stores = list(_watched)
            if not stores:
                _sweeper[0] = None
                return
        interval = min(min(60.0, max(0.05, s.orphan_ttl / 4)) for s in stores)
        for s in stores:
            with s._lock:  # (a store's lock, then the watch lock: the order remember() takes them in)
                s._prune()
                if not s.threads and not s.orphans:
                    with _watch_lock:
                        _watched.discard(s)
        del stores, s  # (no strong reference while waiting)
        _wake.wait(interval)
        _wake.clear()
