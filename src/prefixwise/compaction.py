"""What a history edit cost: the rebuild overhang, and whether a compaction paid back.

A provider rebuilds its cache from the last cached point at or before the first changed block (the
last breakpoint there whose entry an earlier turn wrote, or one its lookback found), not from the
change itself. With breakpoints only on the system prompt and the last message, a compaction that
shortens one tool result in the middle of a long history rewrites everything after the system prompt.

On the turn whose cause is a history edit (`history_edit`, `compaction_rewrite`,
`tool_result_mutation`), `rebuild_for_turn` gives, from block sizes and the provider's usage only
(never prompt text):

- the rebuild overhang: tokens before the first changed block that were written again instead of
  read, because no cached point sat closer to the change;
- the rebuild: every token of what the previous turn had cached that was written again (the overhang,
  then the edited part as it now is);
- the shrink: how much smaller the prompt is after the edit, which every later turn reads less of.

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
# How the figures were found: the read and write come from the provider's usage (what the cache held
# before is the previous turn's read plus write), or, without a write count, what it held is taken to be
# the previous turn's whole prompt. Where the changed block starts, and the shrink, are estimated from
# block sizes either way.
MEASURED, ESTIMATE = "measured", "estimate"


@dataclass
class Rebuild:
    overhang_tokens: int | None  # None when free: nothing was rewritten because of where breakpoints sat
    rebuild_tokens: int
    shrink_tokens: int
    basis: str
    free: bool = False


def _first_changed(prev: list, curr: list) -> int | None:
    """The position, in prefix order, of the first block that is not the previous turn's."""
    for k, (a, b) in enumerate(zip(prev, curr)):
        if a.role != b.role or not same_block(a, b):
            return k
    return len(curr) if len(prev) > len(curr) else None


def _old_end(prev: list, curr: list, k: int) -> int:
    """Where the previous turn's content ends in this request (the blocks after it are new): just after
    the previous turn's last block, where this request still has it after the change; otherwise as many
    blocks as the previous turn had (an edit that shortened blocks in place, the last one among them)."""
    last = prev[-1]
    for j in range(len(curr) - 1, k - 1, -1):
        if curr[j].role == last.role and same_block(curr[j], last):
            return j + 1
    return min(len(curr), len(prev))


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
    at = int(sum(b.byte_length for b in curr.blocks[:k]) * per_byte)  # where the changed block starts
    end = _old_end(prev.blocks, curr.blocks, k)
    shrink = int((sum(b.byte_length for b in prev.blocks[k:]) - sum(b.byte_length for b in curr.blocks[k:end]))
                 * per_byte)
    measured = prev.write_reported and curr.write_reported
    basis = MEASURED if measured else ESTIMATE
    if free:
        return Rebuild(None, 0, shrink, basis, free=True)
    read = curr.cached_tokens
    held = prev.cached_tokens + prev.cache_written if measured else prev.prompt_tokens
    rebuild = max(0, held - max(0, shrink) - read)
    if measured:
        rebuild = min(rebuild, curr.cache_written)
    overhang = min(max(0, at - read), rebuild)
    return Rebuild(overhang, rebuild, shrink, basis)


DEFAULT_TTL_SECONDS = 300.0  # a row that states no cache lifetime: Anthropic's default


def settle(edit: dict, later: list[dict], now: float) -> dict:
    """Did the edit on row `edit` pay for itself? Weighed over `later`, the later rows of its session on its
    model in time order (each with cause, cached_tokens, recorded_at and cache_ttl_seconds): every later
    turn that read from the cache saves `compaction_saving_cost` (the shrink at the read rate), against the
    edit's one-time `rebuild_cost`. The run ends, and the account is settled, at the next history edit or
    expiry, or once the cache has expired after the session's last turn (`now` past its lifetime).

    `status`: "free" (the cache had expired before the edit: no premium), "paid back" (after
    `paid_back_after` later turns), "not paid back" (settled short of it), "pending" (not settled yet),
    "no shrink" (the edit did not shorten the prompt: nothing pays it back) or "unpriced"."""
    premium, saving = edit.get("rebuild_cost"), edit.get("compaction_saving_cost")
    free = edit.get("cause") == "ttl_expired"
    out = {"status": None, "later_turns": 0, "paid_back_after": None, "saved_usd": None,
           "break_even_turns": None}
    if (edit.get("compaction_shrink_tokens") or 0) <= 0:
        out["status"] = "no shrink"
        return out
    if premium is None or saving is None:
        out["status"] = "unpriced"
        return out
    out["break_even_turns"] = 0 if free or not premium else math.ceil(premium / saving) if saving > 0 else None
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
        if out["paid_back_after"] is None and saved >= premium:
            out["paid_back_after"] = turns
    if not settled:
        ttl = last.get("cache_ttl_seconds") or DEFAULT_TTL_SECONDS
        settled = last.get("recorded_at") is not None and now - last["recorded_at"] > ttl
    out["later_turns"], out["saved_usd"] = turns, round(saved, 8)
    out["status"] = ("free" if free else "paid back" if out["paid_back_after"] is not None
                     else "not paid back" if settled else "pending")
    return out
