"""Anthropic message threads (beta `message-threads-2026-08-12`): the conversation a thread request stands for.

A request with ``"thread": {"type": "create"}`` carries the whole conversation. Each later request
(``"thread": {"type": "continue", "previous_message_id": ...}``) carries only the messages since
that response, and leaves ``system`` and ``tools`` out: the API keeps them, and the other fixed
fields, from the create request, and rebuilds the conversation before it calls the model. The
prompt the cache sees is that rebuilt conversation, so that is what Prefixwise judges.

The edge keeps, per response of a thread, its parent response, the messages its request added and
the assistant's reply; the create keeps the system prompt, the tools and the fixed fields. A
continue request is judged as the stored conversation plus its own messages. The request itself
goes upstream exactly as the client sent it: Prefixwise never rewrites a thread request into a
full one.

This is prompt text, held in memory on the edge only, for as long as the thread may be continued:
it is never written to the ledger and never sent to a collector (a record holds only hashes). It
is bounded: the least recently used threads are dropped past ``THREADS`` threads or ``THREAD_BYTES``
bytes of conversation. A continue request whose previous response is not here (another process
saw it, a restart, an evicted thread) cannot be expanded: it is judged as having no known history.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict

# Threads remembered at once by an edge; the least recently used is dropped first. A thread is
# remembered from its create request and for as long as it is continued.
THREADS = max(1, int(os.environ.get("PREFIXWISE_THREADS", "256")))
# ... and the conversations they hold, in bytes of JSON between them (the prompt text itself: the
# create request's system prompt, tools and messages, then each turn's new messages and reply).
# Past the budget the least recently used threads go, but never the one just used.
THREAD_BYTES = max(0, int(os.environ.get("PREFIXWISE_THREAD_BYTES", str(256 * 1024 * 1024))))

# Sent on the create request only, kept by the thread (a continue request that sends them is refused).
CREATE_ONLY = ("system", "tools")
# Sent on every request with the create request's values (a different value is refused with
# thread_fingerprint_mismatch). The thread's values stand in where a continue request leaves one out.
FIXED = ("model", "tool_choice", "thinking", "mcp_servers", "context_management", "output_config",
         "container", "cache_control")


def thread_of(provider: str, body: dict) -> dict | None:
    """The request's `thread` field, when it is an Anthropic thread request; None otherwise."""
    thread = body.get("thread") if provider == "anthropic" and isinstance(body, dict) else None
    if isinstance(thread, dict) and thread.get("type") in ("create", "continue"):
        return thread
    return None


def fallback_of(payload: dict) -> tuple[bool, str | None]:
    """Server-side fallback (beta `server-side-fallback-2026-07-01`): a response written by a fallback
    model carries a `fallback_message` entry in `usage.iterations` (on a stream, in the final
    message_delta). Returns (fell back, the model that answered: the entry's own `model`, else the
    response's top-level `model`, which names the model that produced the message)."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    iterations = usage.get("iterations") if isinstance(usage, dict) else None
    if not isinstance(iterations, list):
        return False, None
    served = [e for e in iterations if isinstance(e, dict) and e.get("type") == "fallback_message"]
    if not served:
        return False, None
    model = served[-1].get("model") or payload.get("model")  # the last one is the attempt that answered
    return True, (str(model) if model else None)


def reply_of(payload: dict) -> dict | None:
    """The assistant message a response adds to its thread's conversation, as a client would send it
    back; None when the response carries no content (a usage-only record)."""
    content = payload.get("content") if isinstance(payload, dict) else None
    if isinstance(content, (list, str)):
        return {"role": "assistant", "content": content}
    return None


def _size(value) -> int:
    try:
        return len(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return 0


class _Thread:
    __slots__ = ("fixed", "turns", "size")

    def __init__(self, fixed: dict):
        self.fixed = fixed
        self.turns: dict[str, tuple] = {}  # response id -> (parent response id or None, new messages, reply)
        self.size = _size(fixed)


class ThreadStore:
    """Each thread's conversation, by response id, bounded by LRU. Not thread-safe: the proxy holds
    its lock around every call."""

    def __init__(self, limit: int | None = None, max_bytes: int | None = None):
        self.limit = THREADS if limit is None else max(1, limit)
        self.max_bytes = THREAD_BYTES if max_bytes is None else max(0, max_bytes)
        self.threads: OrderedDict[str, _Thread] = OrderedDict()  # by the create response's id
        self.root_of: dict[str, str] = {}  # response id -> its thread's create response id
        self.bytes = 0

    def __len__(self) -> int:
        return len(self.threads)

    def __contains__(self, response_id) -> bool:
        return str(response_id) in self.root_of

    def expand(self, previous_id: str, body: dict) -> dict | None:
        """The full request a continue request stands for: the thread's system prompt, tools and fixed
        fields, its conversation up to and including `previous_id`'s reply, then this request's own
        messages. Fields this request sends itself are its own (the API refuses a fixed field that
        differs, so they agree when it answers). None when `previous_id` is not known here."""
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
        messages: list = []
        for _, added, reply in reversed(chain):
            messages.extend(added)
            if reply is not None:
                messages.append(reply)
        self.threads.move_to_end(root)
        full = dict(thread.fixed)
        full.update({k: v for k, v in body.items() if k not in ("thread", "messages", *CREATE_ONLY)})
        new = body.get("messages")
        full["messages"] = messages + (list(new) if isinstance(new, list) else [])
        return full

    def remember(self, response_id: str, previous_id: str | None, body: dict, reply: dict | None) -> None:
        """Keep a thread response: a create's (`previous_id` None; `body` is the full request) or a
        continue's (`body` is the request as sent: only its messages are new). A continue whose
        previous response is not known here is not kept: its conversation is not known either."""
        response_id = str(response_id)
        added = list(body.get("messages") or []) if isinstance(body.get("messages"), list) else []
        if previous_id is None:
            fixed = {k: body[k] for k in (*CREATE_ONLY, *FIXED) if k in body}
            self.drop(response_id)
            thread, root = _Thread(fixed), response_id
            self.threads[root] = thread
            self.bytes += thread.size
        else:
            root = self.root_of.get(str(previous_id))
            thread = self.threads.get(root) if root is not None else None
            if thread is None:
                return
            if response_id in thread.turns:  # the same response recorded twice: nothing new
                return
        size = _size(added) + (_size(reply) if reply is not None else 0)
        thread.turns[response_id] = (None if previous_id is None else str(previous_id), added, reply)
        thread.size += size
        self.bytes += size
        self.root_of[response_id] = root
        self.threads.move_to_end(root)
        while len(self.threads) > self.limit or (self.bytes > self.max_bytes and len(self.threads) > 1):
            oldest = next(iter(self.threads))
            self.drop(oldest)

    def drop(self, root: str) -> None:
        thread = self.threads.pop(root, None)
        if thread is None:
            return
        self.bytes -= thread.size
        for rid in thread.turns:
            if self.root_of.get(rid) == root:
                del self.root_of[rid]
