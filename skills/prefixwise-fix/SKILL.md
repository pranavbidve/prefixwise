---
name: prefixwise-fix
description: Fix the prompt-cache misses Prefixwise found in this repository's agent, prove the fix with `prefixwise check`, and open a pull request only after the user says yes. Use when the user runs /prefixwise-fix or asks to fix what a Prefixwise report found.
---

# Fix what Prefixwise found

A prompt cache matches a request from its start (tools, then the system prompt, then the messages) and stops at the first byte that differs from the previous request. Every fix below does one thing: it makes each request start exactly like the one before, so that a turn only adds to the end.

## 1. Read the findings

Ask which ledger to use if it is not clear. `prefixwise run` and `serve` write `./prefixwise.db` by default; `prefixwise import` writes `./prefixwise-<source>.db` (for example `prefixwise-gateway.db`). Then run:

```
prefixwise report --ledger <db> --json
```

Use the `findings` object:

- `findings.waste`: causes with avoidable tokens. Fix these, largest `avoidable_cost_usd` first (`avoidable_tokens` when there is no price).
- `details` on every entry of `findings.waste`, `findings.expected` and `findings.unexplained`: the why behind a cause, as `{"detail", "what", "requests"}`. Some details need a fix even under an expected cause: `sent_before_cache_written` appears under `first_write`, which is not waste.
- `findings.ttl`: an entry with `"pays": true` is the only reason to switch to the 1-hour cache.

`prefixwise fixes --ledger <db> --json` ranks the same causes by `predicted_savings_usd` and names any proxy fix.

If `findings.waste` is empty and no detail from step 2 appears, say the agent is clean, offer the CI step from step 4, and stop.

## 2. Find the code and fix it

Start where the request is sent (`messages.create`, `responses.create`, `chat.completions.create`, `generate_content`, or the HTTP call) and work back to where its tools, system prompt and messages are built. Fix one cause at a time. If you cannot find the code with confidence, say where you looked and stop.

### Causes

**`tool_reserialize`**: the same tools in another order or format. Look where the tool list is built: iteration over a dict or set, plugin discovery, `json.dumps` without a fixed key order. Sort the tools by name, build `required` and enum lists from sorted lists, and build the list once per session. Stopgap without a code change: `prefixwise serve --fix canonical_tools`.

**`volatile_system`**: a date, time or id in the system prompt (`datetime.now()`, `uuid4()`, a request id in an f-string). Keep the system prompt constant and put the value in the latest user message. Request ids belong in request metadata or headers, never in the prompt.

**`history_edit`**: earlier messages sent differently from the previous request. Look for code that rewrites, trims or rebuilds the history:

- The assistant's reply saved as text only, or thinking blocks removed from earlier turns. Save `response.content` exactly as it came back and resend it unchanged. On models that keep earlier thinking (Opus 4.5 and later, Sonnet 4.6 and later, Haiku 5.5, Fable) this is a history edit; Prefixwise names it with the detail `thinking_stripped`.
- A sliding window (`messages[-N:]`) or trimming on every turn. Let the history grow.
- A reminder added on one turn and removed on the next. Leave the earlier copies in place.
- Deliberate summarising (compaction). Ask the user before changing it. If they keep it, compact rarely (at a size limit or at the end of a task), and send the header `X-Prefixwise-Compaction-Event: 1` on the request after it, so the report counts it as planned.

**`tool_result_mutation`**: an earlier tool result rendered differently: a relative time ("2 min ago"), truncation that tightens as the context grows, ANSI codes stripped again, a file read again. Render each result once when it arrives, store that block, and resend it unchanged.

**`breakpoint_misplaced`** (Anthropic): the `cache_control` marker is missing, placed after something that changes, or left behind while the prompt grew. Simplest fix: top-level `cache_control={"type": "ephemeral"}` on `messages.create`, which marks the last block of every request. A request takes at most 4 markers. Stopgap: `prefixwise serve --fix auto_breakpoints`.

**`ttl_expired`**: the cache entry expired during a pause. Expected, not a bug. Only when `findings.ttl` has `"pays": true` for the model, add `"ttl": "1h"` to the markers.

### Details

**`lookback_exceeded`** (under `breakpoint_misplaced`): more than 20 blocks were added between two requests, and Anthropic looks back at most 20 blocks from a marker for an earlier cache entry. Add a marker in the middle of what each turn adds, about every 15 blocks.

**`sent_before_cache_written`** (under `first_write`): requests sharing a prefix were sent in parallel before the first had cached it. A cache entry can be read only once the first response starts streaming. Find the fan-out (`asyncio.gather`, a thread pool, subagents). Either send one request first and start the rest at its first streamed token, or warm the shared prefix before the fan-out:

```python
client.messages.create(
    model=MODEL, max_tokens=0,       # read and cache the prompt, generate nothing
    tools=TOOLS,                     # same tools, thinking and effort as the workers
    system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
    messages=[{"role": "user", "content": "warmup"}],
)
```

Put the marker on the last block the workers share (here the system prompt), not at the top level, which would mark the placeholder message that no worker sends. `max_tokens=0` cannot be combined with streaming, structured outputs, a forced `tool_choice`, or a batch. Keep the number of parallel workers as it was.

**`volatile_prefix_at_start`**: a value set once per session (a start time, a user id) in the system prompt, so each new session recomputes a prefix it could have shared. Same fix as `volatile_system`.

**`whitespace_only`**: only whitespace changed. Make the formatter or serializer that writes the text produce the same output every time.

**`markers_ignored`**: markers were sent and nothing was cached. Something between the agent and the provider, such as a gateway, removes `cache_control`. Report it; do not edit the agent.

Any other cause or detail: explain it with its `what` and the report's fix, and do not edit.

### Other providers

The causes above, except the marker ones, apply to every provider: keep the start of each request byte for byte the same. OpenAI caches without markers; send a stable `prompt_cache_key` per conversation (or try `prefixwise serve --fix cache_key`, recommended but not yet proven). Findings that come from a self-hosted engine rather than the agent (an eviction, a routing miss, a chat template) are not code in this repository: report them.

## 3. Prove it

```
prefixwise check -- <command that runs the agent's scenarios or tests>
```

`check` points the agent at a local mock through `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL` and makes no API calls. Exit 0 is a pass, 2 a cause found, 1 the command failed or nothing was checked. If the agent needs a key to start, give it a placeholder, such as `ANTHROPIC_API_KEY=prefixwise-check`; the mock ignores it. After a `history_edit` fix, add `--strict`. `check` does not simulate parallel timing or expiry: for `sent_before_cache_written` and `ttl_expired`, say the proof is the next `prefixwise run` or log import.

## 4. Show, then ask

Show the diff and, for each cause: what it was, its `avoidable_cost_usd` from the report, the files changed, and the `check` result. Commit, push or open a pull request only after the user says yes. In the pull request, include the before numbers and the `check` output, and add a CI step so the fix stays fixed:

```yaml
- uses: tejachavali/prefixwise@v0.13
  with:
    command: pytest tests/agent_scenarios
```

Add `strict: true` when a `history_edit` was fixed.
