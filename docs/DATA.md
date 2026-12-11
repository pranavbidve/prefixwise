# Data first: what Prefixwise records, how metrics are defined, how they get out

Design note, 2026-11-07, with the schema kept current (15).

## Principles

1. **Record facts; derive metrics on read.** The ledger stores what was observed for each
   request (token counts by kind, timings, status, the verdict and its evidence). Every
   metric is computed from those facts in one place, so a better definition, or a new
   price table, applies to the whole history. Stored derived values (cost, avoidable
   tokens) are kept only as "as computed then", with the price-table date.
2. **Record every request, failures included.** A ledger of successful requests only
   biases every rate (survivorship). Failed requests get a row with their status and no
   verdict: an upstream error (`error` holds its type, or `http_<status>`), an unreachable or
   broken-off upstream (502), a stream cut off by the upstream before the model finished
   (`upstream_dropped`) or ended by its error event (the event's type), a stream the client left
   (`client_disconnected`, status 499), and a request or response Prefixwise itself could not
   read or record (`not_recorded`: the client still got its answer). A response that arrived
   without usage is not a failure: it is a verdict row (`unknown`), streamed or not.
3. **One definition per metric.** Each metric has a name, formula, unit, valid groupings
   and caveats, in one module (`prefixwise.metrics`). The CLI, the HTTP API, exports and
   any future UI call it; none computes its own. The catalog is served by the API, so the
   data documents itself.
4. **Never a silently partial number.** A sum over a group where some rows lack the field
   (rows written before schema 3) is null, not a partial total. Dollars say how many requests
   were priced.
5. **Ratios are ratios of sums.** A cache hit rate over a group is
   `sum(cached) / sum(prompt)`, never a mean of per-request rates (which overweights
   small requests and can reverse across groups).
6. **Get the data out in standard shapes.** Raw rows as JSONL/CSV; operational metrics in
   Prometheus format; per-request telemetry as OpenTelemetry GenAI conventions, so it lands
   in the tools teams already run. Prefixwise is not a second observability platform; it
   is the part that knows *why* a cache missed.
7. **Never prompt text.** Rows hold counts, causes, hashes, the caller's own labels (session, task, agent, and the
   owner: team, org, project), the edge's name and version and, in `waited_on`, the name of a tool the conversation
   called (never its input or output).
   Exports never include block hashes.

## Facts per request (schema 15; a field says the schema it came with when later than 3)

Already recorded: session, agent, task, provider, model, cause, legit, prompt/cached/
completion tokens, avoidable tokens and cost, cost and price date, native reason, fixes
applied, classifier version, request id, time.

Added (observed today, previously dropped):

| field | why |
|---|---|
| `status`, `error` | failed requests are rows too: error rates, unbiased denominators |
| `api`, `stream` | chat / responses / messages / generate_content (Gemini); streamed or not |
| `uncached_tokens`, `cache_write_tokens` | the token breakdown behind cost and hit rate |
| `latency_ms`, `overhead_ms` | upstream time; Prefixwise's own processing time |
| `gap_seconds` | idle time: from the end of the turn this request was compared with to this request being sent. A stated TTL is compared with the entry's age instead (`cache_age_seconds`) |
| `evidence`, `secondary_causes` | why the verdict was given, in Prefixwise's own words |
| `divergence_role`, `divergence_index` | where the prompt first changed (system, tools, messages, ...) |
| `divergence_offset`, `divergence_span` (schema 11) | where inside that block, when it is a system prompt or a tool of 2 KB or more whose content changed: the byte offset and length of the first segment (a window of at most a grain of bytes, 64 or more by the block's length: a line, or a few short lines merged, or a piece of a long one, so not always the exact line; at most 256 per block) that differs, in the block's canonical JSON (the text in quotes, a line break as the two bytes `\n`). `prefixwise report --session` shows it as `system[0] @ 28,410–28,470 B`. Found from segment digests keyed with a random salt the edge makes when it starts and never writes or sends (the digests and a salt id travel in the turn record to a remote collector, inside a block's volatile kinds as `segments:...`, at most 256 a block; a collector up to 0.13.2 ignores them), so only when one edge process fingerprinted both turns; empty otherwise (never a guess), on other blocks, and on older rows. A sink row carries the keys only when they have a value |
| `schema_version` | rows say which schema wrote them |
| `cache_ttl_seconds` (schema 5) | the request's own cache lifetime: what its write was granted, or asked for (Anthropic 300 or 3,600; the `X-Prefixwise-Cache-Ttl` header; empty when unknown): what the 5-minute vs 1-hour advice reads |
| `unread_write_tokens`, `unread_write_cost` (schema 6) | a miss of the same conversation that replaced the prefix (or let it expire) and did not read back the previous turn's cache write, in whole or in part: a read that stops inside the stable system+tools prefix leaves the whole write unread. The tokens written and never read, and the surcharge paid to write them above sending them uncached (`prefixwise report`: "cache writes never read"; not part of avoidable cost) |
| `cache_age_seconds` (schema 9) | the age of the cache entry this request could read: seconds from when the turn it was compared with was sent (not when it ended: a provider counts an entry's lifetime from the request that wrote or read it) to when this request was sent. What a stated TTL is compared with, and what the 5-minute vs 1-hour advice reads (it falls back to `gap_seconds` on older rows). Empty on a first request and on a model switch |
| `missed_tokens`, `missed_cost` (schema 9) | what an expiry cost. On a `ttl_expired` row whose prompt had not changed (the classifier judged an unchanged prompt that came back short; in `import claude-code`, the same model, Claude Code version and system prompt across the gap, the same effort on models where effort is part of the prompt, and no diagnosis from Anthropic that names a change) and whose previous turn is known to have left something in the cache (its usage reports a cache-write count): the tokens that turn had left that this turn sent again (the shorter of the two prompts, no more than was left and no more than this request's own markers cover, which is what it read plus wrote, less what was read all the same; where its markers cover less than was left, only when its last marker is on a block the previous turn had marked too, which a log cannot show, so the import gives none there), and what they cost above reading them in USD (at what this request wrote, the 1-hour part first since it comes first in a prompt, and as plain input beyond what it wrote). Not waste, so never also in `avoidable_tokens`: nothing in the request was wrong, but it is on the bill. It is a gross figure: what was paid again, before the cost of anything that would have kept the entry (a 1-hour cache costs more to write, and no stated lifetime is longer than an hour). Empty on every other row: an expiry of a prompt that had also changed, a previous turn that left nothing, or usage on either turn that reports no write count (every provider but Anthropic today, and a compatible server that leaves the count out), an engine's eviction, a compaction, a new tool or another model, and rows from before 0.12.9 (0.12.8 was not published). Metrics: `missed_tokens`, `missed_cost_usd`, `requests_missed`, `requests_missed_priced` |
| `priced_model` (schema 10) | the id an Azure row was priced by, `azure/<zone>/<model>`: the model the response named, or the one declared behind the deployment, in the zone it was declared in. Its `model` is the deployment as sent, so the report's "priced at a related model's rate" note reads this. Empty on every other row, and on older rows; a sink row carries the key only when it has a value |
| `instructions_uncached_tokens`, `instructions_uncached_cost` (schema 12) | a finding beside the verdict, never a cause: OpenAI's Responses API on a model that appends top-level `instructions` after `input` (GPT-6.2 and later, by OpenAI's prompt-caching guide; on a declared Azure deployment, by the declared model only) bills them uncached on every request. On a row whose instructions were the compared turn's and that read something of its prefix, so a leading `developer` message would have been read from the cache: an estimate of the instructions' tokens (their block's share of the request's bytes times its prompt tokens; for a turn continuing a stored response, over the conversation it continues) and what they cost above a cache read in USD. Never more than the row's uncached tokens less its `avoidable_tokens`, so no token is counted twice (on these models the classifier compares the instructions where they are sent, before the input, so a miss's avoidable count can already hold them). Avoidable, but not in `avoidable_*`, which are the cause's: a hit keeps `cause` `none`. Empty on every other row, and on older rows; a sink row carries the keys only when they have a value. Metrics: `instructions_uncached_tokens`, `instructions_uncached_cost_usd`, `requests_instructions_uncached`, `requests_instructions_uncached_priced` |
| `rebuild_overhang_tokens`, `rebuild_tokens`, `rebuild_cost`, `compaction_shrink_tokens`, `compaction_saving_cost`, `rebuild_basis` (schema 13) | what a history edit cost, on the edit's own row (`history_edit`, `compaction_rewrite`, `tool_result_mutation`, or `ttl_expired` with one of them secondary: an edit made after the cache had expired). A provider rebuilds its cache from the last cached point at or before the first changed block, not from the change. `rebuild_overhang_tokens`: the unchanged tokens before the first changed block that were written again instead of read, because no cached point sat closer to the change; empty when it is not known (the request carries no `cache_control`, so where an automatic cache stops is not seen: OpenAI, Gemini; or no cached-token count) and on an edit after expiry. `rebuild_tokens`: every token of what the previous turn had cached that was written again (the overhang, then the edited part as it now is), and `rebuild_cost` what writing them cost above reading them, in USD at what the request wrote (0 after expiry). **These overlap `avoidable_*`:** on a wasteful edit (`history_edit`, `tool_result_mutation`) the avoidable tokens already count what was cached and not read, so the overhang, the rebuild and its cost are a part of them and of the avoidable cost, capped at them; never add them. On `compaction_rewrite` (legitimate, no avoidable tokens) they stand alone. `compaction_shrink_tokens`: how many fewer tokens every later turn reads (0 or less when the edit did not shorten the prompt), and `compaction_saving_cost` what that saves a later turn at the read rate. Every figure is an estimate: where the changed block starts and the shrink come from the blocks' share of the request's bytes. `rebuild_basis` says what the rest stands on: `measured` (the provider's read and write counts), `estimate` (a read count, no write count: what the previous turn held is taken as its whole prompt) or `unknown` (no read count: the other figures are empty). Hashes, sizes and usage only, never prompt text. The report weighs them over the later turns of the session (`history_edits` in `prefixwise report --json`: status paid back, not paid back, pending, free, unknown); the status is not a column, since it depends on the rows after the edit and on when the report is made, so `prefixwise export` carries the figures, not the status. Empty on every other row, and on older rows; a sink row carries the keys only when they have a value |
| `cache_markers_from` (schema 13) | who placed the request's cache markers, when not the client: `litellm` when the LiteLLM callback saw LiteLLM's cache-control hook named for the call (`cache_control_injection_points`), or markers in the body LiteLLM sent and none in the caller's request. The rebuild overhang's fix then names LiteLLM's injection points. Empty otherwise |
| `waited_on` (schema 14) | what the conversation was waiting on before this request, from what came in since its previous response: `tool:<name>` (tool results, named by the tool call the last one answers; `tool` alone when that call is not in the request or its name is not a plain identifier of at most 64 letters, digits, `_`, `.` or `-`), `message` (a user message: a person, another agent or a notice, which a request does not tell apart). From Claude Code's logs, which do: `person`, `parent_agent` (a parent agent's message to a subagent), `agent` (another agent's message, a subagent reporting back) or `background_task` (a background job's notification); a reminder Claude Code adds itself is not counted. A label or a tool's name, never text: the ledger now holds the names of the tools a conversation called (never their inputs or results; SECURITY.md). Live, on an OpenAI Responses request that continues a stored response (`previous_response_id`), the call is not in the request, so the label is `tool` alone. `report` groups the `ttl_expired` rows by it. Empty where nothing says, and on older rows |
| `team`, `org`, `project` (schema 15) | who the request belongs to (the owner, in GLOSSARY.md), as the edge knew it. Through the LiteLLM proxy: the virtual key's team (`user_api_key_team_alias`, else `user_api_key_team_id`), organization (`user_api_key_org_alias`, else `user_api_key_org_id`) and project (`user_api_key_project_alias`, else `user_api_key_project_id`), from the call's metadata; never the key, its hash or `user_api_key_alias`. Through `serve`, `wrap` and `import gateway`: the `X-Prefixwise-Team`, `X-Prefixwise-Org` and `X-Prefixwise-Project` headers (a gateway log entry's own `team`, `org` and `project` fields where its headers name none). Labels the customer chose, stored and sent as given, like session ids (SECURITY.md); one that is not a plain label (64 characters at most of letters, digits, `_`, `.`, `-`) is dropped, and a LiteLLM alias that is not one falls back to the id. Empty when nothing named one (`prefixwise report --by team` shows "(no team)"), and on older rows. A dimension and filter in `/api/v1`. A row recorded by a collector elsewhere carries them only when its record has blocks: a failure row sent from a remote edge has none |
| `edge` (schema 15) | the edge that recorded the request, with its version: `litellm/<version>` (the LiteLLM callback, LiteLLM's installed version), `prefixwise-proxy/<version>` (`serve`, `run`), `prefixwise-wrap/<version>` (`prefixwise.wrap` and `Recorder`), `prefixwise-asgi/<version>` (the vLLM middleware), `import-gateway`, `import-claude-code`, `import-codex`. Gateways do not log their own version, so the edge records it; grouped by day it shows whether caching changed when the edge did. Empty on older rows (and, like the owner, on a failure row sent from a remote edge). A dimension and filter in `/api/v1` |
| `lifetime_evidence` (schema 8) | on a provider that states no cache lifetime: 1 when this turn's unchanged prefix was still read after its idle gap, 0 when it came back short (under half, and not explained by a changed cache key); empty otherwise. What the observed cache lifetime per model is learned from (`prefixwise report`) |
| `cost_cache_read`, `cost_input`, `cost_cache_write`, `cost_output` (schema 7) | the request's cost split by what it paid for: tokens read from the cache, new uncached input, cache writes, output. They sum to `cost`; empty when unpriced, and on rows written before schema 7. The report's "Where the bill went" line, and the share that re-reads context already cached (a floor a better hit rate does not lower) |
| `detail` (schema 4) | the why behind the cause, where the evidence allows: `ttl_shortened`, `lookback_exceeded`, `markers_ignored`, `sent_before_cache_written`, `shared_prefix_not_reused`, `thinking_stripped`, `cache_key_changed`, `host_restored`, `output_rerendered`, `session_header_dropped`, `volatile_prefix_at_start`, `wait_tool_added`, `wait_outlasted_cache` (`prefixwise.details`), `whitespace_only` and `read_step_inferred` (`prefixwise.classifier`, from the blocks alone and from the smallest read seen) and `provider_switched` (`prefixwise.collector`, from the model each response names); a dimension and filter in `/api/v1` |

## Metrics (v1 catalog)

Defined once in `prefixwise.metrics`, groupable by cause, detail, session, agent, model, provider,
task, api, status, error, divergence, waited_on, team, org, project, edge, day/hour:

- requests, failed requests, error rate
- prompt, cached, uncached, cache-write, completion tokens
- cache hit rate = cached / prompt
- avoidable tokens, avoidable share = avoidable / prompt
- cost, avoidable cost, priced requests (dollars cover priced requests only, and say so)
- cost of cache re-reads, new input, cache writes and output (requests priced since schema 7)
- waste requests (verdict says the miss was avoidable)
- tokens per successful task, cost per successful task (the report's "Tasks" lines add what the failed tasks
  took of it, what was avoidable on those tasks and the cause that wasted most; `tasks` in `report --json`)
- latency p50/p95, Prefixwise overhead p50/p95 (requests with a verdict; exact, computed in
  SQLite, so a query never loads a whole column)
- native agreement (where a provider gives its own reason)

## Interfaces

- **Python:** `prefixwise.metrics.query(ledger, metrics, by=..., where=..., bucket=...)`.
- **HTTP (`/api/v1`, same token auth as the proxy), the main endpoints:** `summary`, `breakdown?by=`,
  `timeseries?bucket=`, `requests` (filter + paginate), `requests/{id}`, `sessions/{id}/turns`,
  `findings`, `fixes`, `prices`, `metrics` (the catalog), `POST explain`, `POST tasks`, `POST ingest`
  (all of them: [API.md](API.md)). Existing paths keep working.
- **CLI:** `report`, `fixes`, `prices`, `request` become renderers of the same calls;
  `prefixwise export --format jsonl|csv` for raw rows.
- **Prometheus / OpenTelemetry:** built; what each emits is in [prometheus.md](prometheus.md) and
  [opentelemetry.md](opentelemetry.md). There is no convention for cost or for a cache-miss cause:
  those are Prefixwise's own (`prefixwise.*`).

## What this is not

No dashboards beyond a report, no prompt storage, no streaming bus. Data leaves through
documented, versioned shapes.

## Reads never slow the proxy

Metrics, the API and exports read through their own read-only SQLite connection (WAL lets
readers and the writer run together), so a large query never holds the lock the proxy
records requests under.

An independent review of the first version found the task metrics defined twice (so the
report, the API and `/ledger` could disagree), percentiles that loaded every value under the
writer's lock, silently partial sums, and a response without usage counted two ways. All are
fixed above, each with a test that replays the case.

## Sinks (copies of the ledger)

`prefixwise collect --sink URL` (or `serve --sink`, or `PREFIXWISE_SINKS`) sends every committed row to a
sink as well: `file:///path/rows.jsonl` (one JSON object per line) or
`clickhouse://user:password@host:8123/db.table` (`clickhouses://` for TLS). The SQLite ledger stays the
store the report and the API read; a sink never delays a row and a failing sink is reported once. Rows
hold what the ledger holds, plus `recorded_at` (unix seconds). The ClickHouse table, created by you:

```sql
CREATE TABLE prefixwise.entries (
    session_id String, agent_id String, provider String, model String, cause Nullable(String),
    prompt_tokens Int64, cached_tokens Int64, avoidable_tokens Int64, avoidable_cost Nullable(Float64),
    task_success Nullable(UInt8), legit Nullable(UInt8), native_reason Nullable(String),
    classifier_version String, task_id Nullable(String), request_id Nullable(String),
    completion_tokens Int64, fixes Nullable(String), cost Nullable(Float64), price_as_of Nullable(String),
    status Int64, error Nullable(String), api Nullable(String), stream Nullable(UInt8),
    uncached_tokens Nullable(Int64), cache_write_tokens Nullable(Int64), latency_ms Nullable(Float64),
    overhead_ms Nullable(Float64), gap_seconds Nullable(Float64), evidence Nullable(String),
    secondary_causes Nullable(String), divergence_role Nullable(String), divergence_index Nullable(Int64),
    detail Nullable(String), cache_ttl_seconds Nullable(Float64), unread_write_tokens Nullable(Int64),
    unread_write_cost Nullable(Float64), cost_cache_read Nullable(Float64), cost_input Nullable(Float64),
    cost_cache_write Nullable(Float64), cost_output Nullable(Float64), lifetime_evidence Nullable(UInt8),
    cache_age_seconds Nullable(Float64), missed_tokens Nullable(Int64), missed_cost Nullable(Float64),
    priced_model Nullable(String), divergence_offset Nullable(Int64), divergence_span Nullable(Int64),
    instructions_uncached_tokens Nullable(Int64), instructions_uncached_cost Nullable(Float64),
    rebuild_overhang_tokens Nullable(Int64), rebuild_tokens Nullable(Int64), rebuild_cost Nullable(Float64),
    compaction_shrink_tokens Nullable(Int64), compaction_saving_cost Nullable(Float64),
    rebuild_basis Nullable(String), cache_markers_from Nullable(String), waited_on Nullable(String),
    team Nullable(String), org Nullable(String), project Nullable(String), edge Nullable(String),
    schema_version Int64, recorded_at Float64
) ENGINE = MergeTree ORDER BY (model, recorded_at);
```

**Older tables.** Every column of the first version of this statement (schema 6) is sent on every row, null when
empty. The columns added since are sent to ClickHouse only on a row that has a value for them. A row without one
has no key, and a table that has the column stores NULL there, its default (as in the statements above; a column
you gave a DEFAULT gets that default while `input_format_defaults_for_omitted_fields` is on, ClickHouse's default,
and NULL when it is off):

| column | schema | rows that have a value |
|---|---|---|
| `cost_cache_read`, `cost_input`, `cost_cache_write`, `cost_output` | 7 | every priced row: most rows |
| `lifetime_evidence` | 8 | almost every turn after a session's first on a provider that states no cache lifetime (OpenAI and others; never Anthropic): whether its unchanged prefix was still read after the gap |
| `cache_age_seconds` | 9 | every turn after a session's first on its model: most rows |
| `missed_tokens`, `missed_cost` | 9 | an expiry (`ttl_expired`) that gets a figure: Anthropic rows only today |
| `priced_model` | 10 | Azure rows of deployments declared in a Data Zone or with a model |
| `divergence_offset`, `divergence_span` | 11 | a change inside a system prompt or tool of 2 KB or more, located by the edge that saw both turns |
| `instructions_uncached_tokens`, `instructions_uncached_cost` | 12 | OpenAI Responses rows on GPT-6.2 and later whose top-level instructions were billed uncached beside a read prefix |
| `rebuild_overhang_tokens`, `rebuild_tokens`, `rebuild_cost`, `compaction_shrink_tokens`, `compaction_saving_cost`, `rebuild_basis` | 13 | a history edit's own row |
| `cache_markers_from` | 13 | rows recorded by the LiteLLM callback whose cache markers LiteLLM placed |
| `waited_on` | 14 | rows whose request (or Claude Code log) says what came in since the previous response |
| `team`, `org`, `project` | 15 | rows whose edge was told an owner: a LiteLLM proxy key's team, organization or project, or the `X-Prefixwise-Team`, `-Org` and `-Project` headers |
| `edge` | 15 | every row recorded since the upgrade, except a failure row sent from a remote edge |

So a table needs every column of the first version, and each later column before the first row with a value for
it arrives. What happens to a row that names a column the table lacks depends on ClickHouse's
`input_format_skip_unknown_fields`, which the sink does not set (yours applies; on by default since ClickHouse
22.6). On, ClickHouse skips that key and stores the rest of the row: the column stays empty for that row, also
after you add it. Off, ClickHouse refuses the whole insert (error 117, "Unknown field found while parsing
JSONEachRow format"), which the sink treats as a permanent error: it drops the batch and counts it (`dropped`),
every row in it, also those that had no such value. Those rows are still in the ledger (`prefixwise export`).

To bring a table from any earlier version of the statement to schema 15:

```sql
ALTER TABLE prefixwise.entries
    ADD COLUMN IF NOT EXISTS cost_cache_read Nullable(Float64), ADD COLUMN IF NOT EXISTS cost_input Nullable(Float64),
    ADD COLUMN IF NOT EXISTS cost_cache_write Nullable(Float64), ADD COLUMN IF NOT EXISTS cost_output Nullable(Float64),
    ADD COLUMN IF NOT EXISTS lifetime_evidence Nullable(UInt8),
    ADD COLUMN IF NOT EXISTS cache_age_seconds Nullable(Float64), ADD COLUMN IF NOT EXISTS missed_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS missed_cost Nullable(Float64),
    ADD COLUMN IF NOT EXISTS priced_model Nullable(String),
    ADD COLUMN IF NOT EXISTS divergence_offset Nullable(Int64), ADD COLUMN IF NOT EXISTS divergence_span Nullable(Int64),
    ADD COLUMN IF NOT EXISTS instructions_uncached_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS instructions_uncached_cost Nullable(Float64),
    ADD COLUMN IF NOT EXISTS rebuild_overhang_tokens Nullable(Int64), ADD COLUMN IF NOT EXISTS rebuild_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS rebuild_cost Nullable(Float64), ADD COLUMN IF NOT EXISTS compaction_shrink_tokens Nullable(Int64),
    ADD COLUMN IF NOT EXISTS compaction_saving_cost Nullable(Float64), ADD COLUMN IF NOT EXISTS rebuild_basis Nullable(String),
    ADD COLUMN IF NOT EXISTS cache_markers_from Nullable(String),
    ADD COLUMN IF NOT EXISTS waited_on Nullable(String),
    ADD COLUMN IF NOT EXISTS team Nullable(String), ADD COLUMN IF NOT EXISTS org Nullable(String),
    ADD COLUMN IF NOT EXISTS project Nullable(String), ADD COLUMN IF NOT EXISTS edge Nullable(String);
```

The JSONL sink writes every key on every line, null when empty, except `priced_model`, `divergence_offset`,
`divergence_span`, `instructions_uncached_tokens`, `instructions_uncached_cost`, the rebuild columns of schema 13, `waited_on` and schema 15's `team`, `org`, `project` and `edge`, which are written only with a value. A sink of your own (a `LedgerSink` passed to `Ledger.add_sink`) still receives every field of the
entry, the later columns included as None when empty, so if it inserts into a table it must handle the newer
columns itself: add them to the table, or leave them out of its rows while they are None.

In the rows the JSONL and ClickHouse sinks write, `cause` is null on a failure row (`status` >= 400 or `error` set)
and booleans arrive as 0/1; a sink of your own gets the entry's Python values. A sink receives rows
from the moment it is configured; earlier rows are in the ledger (`prefixwise export`). A ClickHouse error that
names a permanent cause (a schema mismatch) drops the batch and is counted, while a busy server is retried.

## Baseline (`prefixwise export --baseline`)

`.prefixwise-baseline.json`, for `prefixwise check`'s monthly projection: per model, `turns_per_month`,
`eligible_turns_per_month` (turns with a previous turn to reuse: first turns and model switches are not eligible) and
`mean_reusable_tokens` (what an eligible turn read from the cache, or could have), scaled from the
ledger's span (`window_days`, at least one day) to 30 days. Counts and means only: no ids, no text. The
projection is `affected eligible turns / eligible turns in the run x eligible_turns_per_month x
mean_reusable_tokens x (the rate a miss pays above a hit per token)`, and is labelled an estimate.
