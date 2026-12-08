"""What a history edit cost: the rebuild overhang, and whether a compaction paid back.

A provider rebuilds its cache from the last cached point at or before the first changed block (the
last breakpoint there whose entry an earlier turn wrote, or one its lookback found), not from the
change itself. With breakpoints only on the system prompt and the last message, a compaction that
shortens one tool result in the middle of a long history rewrites everything after the system prompt.

On the turn whose cause is a history edit (`history_edit`, `compaction_rewrite`,
`tool_result_mutation`), `rebuild_for_turn` gives, from block sizes and the provider's usage only
(never prompt text):

- the rebuild overhang: tokens before the first changed block that were written again instead of
  read, because no cached point sat closer to the change. Only where the request carries breakpoints
  (cache_control): an automatic cache (OpenAI, Gemini) stops where Prefixwise cannot see, so there it
  is unknown;
- the rebuild: every token of what the previous turn had cached that was written again (the overhang,
  then the edited part as it now is);
- the shrink: how much smaller the prompt is after the edit, which every later turn reads less of.

Every one of them is an estimate: where the changed block starts, and the shrink, come from the
blocks' sizes. `basis` says what the rest stands on: `measured` (the provider's read and write counts),
`estimate` (a read count but no write count: what the previous turn held is taken to be its whole
prompt) or `unknown` (no read count: where the rebuild started is not known, and nothing is figured).

On a wasteful edit (`history_edit`, `tool_result_mutation`) the rebuild is also what the cause's
avoidable tokens count: the collector caps the overhang at them, and the report shows it as a part of
them, never added to them.

`settle` then weighs, over the later turns of the session, the saving per turn (shrink x read rate)
against the one-time premium (rebuild x (write rate - read rate)). An edit made after the cache had
expired costs no premium: everything was written again anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .classifier import RequestSnapshot, same_block
from .details import TEXT_BYTES_PER_TOKEN  # (more bytes a token means images or documents: no estimate)

EDIT_CAUSES = ("history_edit", "compaction_rewrite", "tool_result_mutation")
MEASURED, ESTIMATE, UNKNOWN = "measured", "estimate", "unknown"


@dataclass
class Rebuild:
    # None: unknown (no breakpoints visible, or no read count), or nothing rewritten for where a
    # breakpoint sat (`free`)
    overhang_tokens: int | None
    rebuild_tokens: int | None  # None: unknown (no read count)
    shrink_tokens: int
    basis: str
    free: bool = False  # the cache had expired before the edit: no overhang and no premium


def _first_changed(prev: list, curr: list) -> int | None:
    """The position, in prefix order, of the first block that is not the previous turn's."""
    for k, (a, b) in enumerate(zip(prev, curr)):
        if a.role != b.role or not same_block(a, b):
            return k
    return len(curr) if len(prev) > len(curr) else None


def _run(prev: list, curr: list, end: int, most: int) -> int:
    """How many of the previous turn's last blocks, in order, this request has just before `end`."""
    t = 0
    while t < most and prev[-1 - t].role == curr[end - 1 - t].role and same_block(prev[-1 - t], curr[end - 1 - t]):
        t += 1
    return t


def _old_end(prev: list, curr: list, k: int) -> int:
    """Where the previous turn's content ends in this request (the blocks after it are new): the place
    after the change where the longest run of the previous turn's last blocks ends, in their order (a
    message the harness repeats every turn, "continue", matches the new end too, but only as a run of one);
    the earliest such place on a tie. With none (the previous turn's last block was itself edited), as many
    blocks as the previous turn had."""
    best, at = 0, min(len(curr), len(prev))
    for end in range(k + 1, len(curr) + 1):
        t = _run(prev, curr, end, min(end - k, len(prev) - k))
        if t > best:
            best, at = t, end
    return at


def rebuild_for_turn(prev: RequestSnapshot | None, curr: RequestSnapshot, cause: str,
                     secondary: list[str]) -> Rebuild | None:
    """The rebuild figures of a history edit (module docstring), or None when the turn is no edit, a
    figure would not be true (no usage, bytes that are not text's), or nothing changed. `free`: the
    cache had expired before the edit (`ttl_expired` with the edit among the secondary causes)."""
    free = cause == "ttl_expired" and any(c in EDIT_CAUSES for c in secondary)
    if prev is None or not (cause in EDIT_CAUSES or free):
        return None
    if not curr.usage_known or curr.prompt_tokens <= 0 or prev.prompt_tokens <= 0:
        return None
    k = _first_changed(prev.blocks, curr.blocks)
    total = sum(b.byte_length for b in curr.blocks)
    if k is None or not 0 < total <= TEXT_BYTES_PER_TOKEN * curr.prompt_tokens:
        return None
    per_byte = curr.prompt_tokens / total
    end = _old_end(prev.blocks, curr.blocks, k)
    shrink = int((sum(b.byte_length for b in prev.blocks[k:]) - sum(b.byte_length for b in curr.blocks[k:end]))
                 * per_byte)
    if not (prev.cache_reported and curr.cache_reported):
        return Rebuild(None, None, shrink, UNKNOWN)
    measured = prev.write_reported and curr.write_reported
    basis = MEASURED if measured else ESTIMATE
    if free:
        return Rebuild(None, 0, shrink, basis, free=True)
    read = curr.cached_tokens
    held = prev.cached_tokens + prev.cache_written if measured else prev.prompt_tokens
    rebuild = max(0, held - max(0, shrink) - read)
    if measured:
        rebuild = min(rebuild, curr.cache_written)
    if not curr.has_breakpoint:
        return Rebuild(None, rebuild, shrink, basis)
    at = int(sum(b.byte_length for b in curr.blocks[:k]) * per_byte)  # where the changed block starts
    return Rebuild(min(max(0, at - read), rebuild), rebuild, shrink, basis)


def settle(edit: dict, later: list[dict], now: float, observed=None) -> dict:
    """Did the edit on row `edit` pay for itself? Weighed over `later`, the later rows of its session on its
    model in time order (each with cause, cached_tokens, recorded_at and cache_ttl_seconds): every later
    turn that read from the cache saves `compaction_saving_cost` (the shrink at the read rate), against the
    edit's one-time `rebuild_cost`. A premium of 0 is paid back at once (after 0 later turns).

    The run ends, and the account is settled, at the next history edit or expiry; or once the cache has
    expired after the last of those turns: past its stated lifetime (`cache_ttl_seconds`) before `now`, or,
    with none stated (OpenAI, Gemini), past the gap after which this ledger has seen it expire
    (`observed`, prefixwise.lifetime.Observed: `cold_from`). Within the lifetime stated, or the one seen
    to hold (`alive_up_to`), it is pending; otherwise whether it expired is not known.

    `status`: "free" (the cache had expired before the edit: no premium), "paid back" (after
    `paid_back_after` later turns), "not paid back" (settled short of it), "pending" (not settled yet),
    "unknown" (not known whether the cache has expired since; or no read count), "no shrink" (the edit did
    not shorten the prompt: nothing pays it back) or "unpriced". `break_even_turns`: the later turns the
    premium takes to pay back at the saving per turn; None when the saving is 0 (it never does)."""
    premium, saving = edit.get("rebuild_cost"), edit.get("compaction_saving_cost")
    free = edit.get("cause") == "ttl_expired"
    out = {"status": None, "later_turns": 0, "paid_back_after": None, "saved_usd": None,
           "break_even_turns": None}
    if edit.get("rebuild_basis") == UNKNOWN:
        out["status"] = UNKNOWN
        return out
    if (edit.get("compaction_shrink_tokens") or 0) <= 0:
        out["status"] = "no shrink"
        return out
    if premium is None or saving is None:
        out["status"] = "unpriced"
        return out
    if free or premium <= 0:
        out["break_even_turns"] = 0
    elif saving > 0:
        out["break_even_turns"] = math.ceil(premium / saving)
    if not free and premium <= 0:
        out["paid_back_after"] = 0
    saved, turns, settled = 0.0, 0, False
    last = edit
    for row in later:
        if row.get("cause") in EDIT_CAUSES or row.get("cause") == "ttl_expired":
            settled = True  # rebuilt again: what comes after is the next edit's, or no one's
            break
        last = row
        if (row.get("cached_tokens") or 0) <= 0:
            continue
        turns += 1
        saved += saving
        if not free and out["paid_back_after"] is None and saving > 0 and saved >= premium:
            out["paid_back_after"] = turns
    out["later_turns"], out["saved_usd"] = turns, round(saved, 8)
    expired = settled or _expired_since(last, now, observed)
    out["status"] = ("free" if free else "paid back" if out["paid_back_after"] is not None
                     else "not paid back" if expired else "pending" if expired is False else UNKNOWN)
    return out


def _expired_since(last: dict, now: float, observed) -> bool | None:
    """Has the cache expired since the row `last`? True, False, or None when that is not known."""
    at = last.get("recorded_at")
    if at is None:
        return None
    idle, ttl = now - at, last.get("cache_ttl_seconds")
    if ttl:
        return idle > ttl
    cold, alive = getattr(observed, "cold_from", None), getattr(observed, "alive_up_to", None)
    if cold is not None and idle >= cold:
        return True
    if alive is not None and idle <= alive:
        return False
    return None
