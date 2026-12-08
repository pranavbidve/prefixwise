# How Prefixwise decides why a request missed the cache

This is the specification of the decision procedure: what Prefixwise compares, the order of its
rules, the evidence each rule needs, and the invariants that must hold. The code is the
implementation of this document (`src/prefixwise/classifier.py`, `details.py`, `collector.py`,
`engines.py`); `tests/test_invariants.py` checks the invariants on generated conversations. If
the two disagree, one of them has a bug.

The procedure is deterministic. It uses no statistics and no learned model: every verdict follows
from the two requests, the provider's usage report and, behind a self-hosted engine, the engine's
own KV-cache events. Where that evidence does not decide, the verdict is `unknown`.

## 1. What is compared

**A request** is the body the client sent, as the provider will render it. **A block** is one tool
definition, the system prompt (`system`, or each system or developer message that opens an OpenAI
chat conversation; the Responses API's `instructions`, and each system or developer item that opens
its input when the turn does not continue a stored response), one message, or one tool result. A system or
developer message sent later in a conversation (an agent's reminder) is a message where it was sent.
Cache markers (`cache_control`) are removed before fingerprinting: they say where to cache, not what
the prompt is. Equivalent encodings of one Anthropic prompt (string or text-block content) are
fingerprinted in one form.

**Prefix order** is the order in which the provider renders the prompt, so the order in which a
prefix cache matches it:

| Where | Order |
|---|---|
| Anthropic, OpenAI and OpenAI-compatible APIs | tools, system, conversation |
| A self-hosted engine (vLLM, SGLang) | system, tools, conversation (chat templates render the system prompt first) |
| Gemini (`generateContent`) | explicit cache, system instruction, tools, conversation: **assumed, not measured** (1.2) |

The conversation is the messages and tool results **in the order they were sent**.

**Each request is compared with one earlier request: its previous turn.** That is the latest request
of the same conversation, in the same session, on the same model (a *lane*). A conversation is known
by its opening message, so parallel subagents in one session and an agent's small side calls (titles,
summaries) each have their own previous turn. A lane remembers the latest turn of its last 64
conversations (`PREFIXWISE_LANE_THREADS`), each under its opening message; a request whose opening
is not among them adds one, and the 65th drops the one least recently used. A
request whose opening matches no remembered conversation is a new conversation when its system prompt
is not empty and differs beyond dates and ids, and it carries no compaction event; otherwise it is
compared with the lane's latest turn, which may be another conversation's (2.2 says when that makes
it a new conversation; section 7 says what it costs when it does not).
A model with no lane yet in the session is compared with the session's last turn on any model, which
makes it a `model_switch`. The session is named by the client (`X-Prefixwise-Session-Id`, a body
`session_id`, Codex's session headers, `x-session-id`) or, failing those, by an end-user id
(`metadata.user_id`, OpenAI `user`).

**A session that names no conversation** is one whose id did not come from the client as a
conversation id: an edge's default session (`prefixwise serve`, the middleware, an SDK recorder with
no session given), or an end-user id. It holds every conversation that named none. The default
session of `prefixwise run` (one per run) and of `prefixwise check` (one per scenario) is not such a
session: it names that run or scenario.

**Judged by its own read.** An earlier point of its own conversation (2.4) has no turn of its own to
be compared with, and no change is claimed in its conversation: the verdict is `none` if at least half
of its own prompt came from the cache, else `unknown`. Such a row carries no detail, no "first changed"
block and no evidence of how long the cache lasts, and the provider's own reason is not scored
against it.

**Each block has four hashes** (SHA-256 over the block as parsed and re-serialized, so whitespace
between JSON tokens and escaping in the original bytes are not seen; whitespace inside a string is
part of the prompt, and the raw, canonical and masked hashes see it). With a per-install key set (`PREFIXWISE_HMAC_KEY`),
every hash of every block is a keyed hash (HMAC) instead, so a short or predictable block cannot be
guessed from its hash. The other digests a record carries (of each message, of the tools and
system prompt together, of a `prompt_cache_key`, of each request parameter's value) are keyed the
same way. (Until 0.12.7 only blocks of 256 bytes or less were keyed. A length limit
cannot treat alike two blocks that are equal once canonical or masked but differ in raw length, so
they compared as different.) The four hashes:

| Hash | Over | Equal means |
|---|---|---|
| raw | the content as sent, serialized | the provider saw the same content in the same form |
| canonical | the content with keys sorted at every depth, fixed separators, NFC unicode, and JSON Schema set-arrays (`required`, a list `type`) sorted | the same content, possibly serialized differently |
| masked | the canonical form with dates, times, UUIDs, hex ids, numbers and any token containing a digit (`v2`, `gpt4`) replaced by placeholders; line breaks and tabs stay as they are | the same words on the same lines: only volatile values differ |
| unspaced | the canonical form with every Unicode whitespace character inside its strings removed (object keys included), whether written as the character or as a JSON escape (`\n`, `\r`, `\t`, `\f`, `\u000b`); an escaped backslash before an `n` is text and stays | at most the whitespace inside strings differs. It decides no cause (2.2) |

The unspaced hash is memoised with the masked one, by canonical hash, so a block resent unchanged
costs nothing more. On the wire (a remote collector or the record log) it travels as one more string
in the block's list of volatile kinds, `unspaced:<digest>`, not as a key of its own: a collector up to
0.13.0 refuses a record with a block key it does not know, and every block carries this hash, so every
record from a newer edge would be lost. It reads the volatile kinds as a list of strings and looks only
for the kinds it knows, so it accepts the record and ignores the entry; a newer collector takes the
entry out. A record without it (an edge up to 0.13.0) gives no `whitespace_only` detail, nothing else.

**Segment digests locate a change inside a large block.** A system prompt or a tool whose canonical
form is 2 KB (`SEGMENT_MIN_BYTES`) or more is also cut into segments: its lines (a line break is the
escape `\n` in the canonical JSON), a long line in pieces, short lines merged, each at most a grain
of bytes, a power of two chosen from the block's length so that it has at most about 256
(`SEGMENT_MAX`) segments. A cut depends only on the bytes before it, so two blocks that agree up to a
point are cut alike up to there. Each segment gets a 48-bit HMAC with a random salt the process makes
when it starts; the salt is never written or sent, so a digest of a short line cannot be guessed, with
or without `PREFIXWISE_HMAC_KEY` (which they do not use: the four hashes are unchanged). A random
salt id goes with the digests. When the first changed block (2.1) carries segment digests on both
turns under one salt id and one grain, the ledger records the offset and length of the first segment
that differs (`divergence_offset`, `divergence_span`), in bytes of the canonical JSON; otherwise none,
never a guess. Cutting is memoised by canonical hash, like masking. On the wire (a remote
collector, the record log) the digests travel as the unspaced hash does, one more string in the
block's list of volatile kinds, `segments:<salt id>/<grain>/<end>.<digest>,...`: a collector up to
0.13.2 accepts the record and ignores the entry (no range); a newer one takes it out, checks its form
(at most 256 segments: the entry is about 2.3 kB for a 30 kB system prompt and at most about 7 kB for
any block) and refuses a record whose entry is malformed. A remote edge's turns are compared segment
by segment when one edge process made both; an edge restart, or two edges, give no range. The salt
itself never leaves the edge's process.

**Cache markers are not part of a block.** A `cache_control` says where to cache, not what the prompt
is, and the usual pattern moves it to the newest message every turn, so it is left out of every hash.
A `cache_control` object is a marker wherever it sits in the request (the APIs and the gateways put
one on the request, a tool or its `function`, a system block, a message, a content block), except
inside the prompt's own data: a tool's schema (`input_schema`, `parameters`), a structured-output
schema (`json_schema`, `schema`), and a tool call's `input` or `arguments`. There it is content and
is hashed. Text that contains the word is not a marker. The same rule decides whether a request
carries a breakpoint at all and which lifetime its markers ask for. (A tool call in a format with
another field name, such as Bedrock's `toolUse.input`, is not recognised as data: a `cache_control`
object inside it still counts as a marker.)

No prompt text is kept (except an Anthropic message thread's conversation, held in memory on the edge
for at most an hour after the thread's last use, 1.1). The hashes live in memory for the lane's next turn; when a remote collector
(`--collector`) or a record log (Redis) is configured, they travel with the turn's record to it,
so set `PREFIXWISE_HMAC_KEY` on every edge (the same key, since hashes made with different keys never match) if blocks must not be guessable.

**Usage** is the provider's report: `prompt` tokens, `cached` tokens read from the cache, and,
where reported, tokens `written` to it. From these:

- **Reusable prefix** `R = min(prompt_prev, prompt_curr)` (this prompt when the previous turn has no
  usage). Where the previous turn's cache content is known (Anthropic, or any provider that reports
  writes) and is not zero, `R` is capped at what that turn left in the cache: `cached_prev +
  written_prev`. What was never cached cannot be expected back.
- **Served all**: `cached_curr >= R`, or short of `R` by less than one reporting unit (the read
  slack): reads are reported in whole blocks (an engine whose events showed its block size: that size
  plus 16 tokens of generation tail; any other provider but Anthropic: 128 tokens), never more than an
  eighth of `R`; Anthropic's counts are exact. Gemini 4 is the exception, provisionally (1.2): 2,178
  tokens, never more than half of `R`, on a turn that added under 2,050 tokens.
- **Half read**: where only usage decides between a hit and a miss (2.3), the test is
  `cached_curr >= min(prompt_prev, prompt_curr) / 2` (half of this prompt when the previous turn has
  no usage), without the cap on `R`. The engine join's own hit test uses half of this prompt
  (section 3).

### 1.1 Message threads and server-side fallback (Anthropic)

**A message thread** (beta `message-threads-2026-08-12`) sends the whole conversation once, in a
request with `"thread": {"type": "create"}`. Each later request carries only the messages since the
previous response, with `"thread": {"type": "continue", "previous_message_id": ...}`, and leaves the
system prompt and tools out: the API keeps them, and the other fixed fields (model, `tool_choice`,
`thinking`, `mcp_servers`, `context_management`, `output_config`, the skills in `container`, the
top-level `cache_control`), from the create request, and rebuilds the conversation before it calls the
model. The prompt the cache sees is that conversation, so that is the request compared:

- The edge keeps, per response of a thread, its parent response, the messages its request added and
  the assistant's reply (rebuilt from the events of a stream); the create keeps the system prompt, the
  tools and the fixed fields judged (not `mcp_servers`, whose authorization tokens it never keeps, nor
  `container`). A continue request is judged as that conversation plus its own messages, under the
  thread's fields (a fixed field the request sends itself is its own: the API refuses one that
  differs). Blocks, facts, parameters, the conversation it belongs to and its lane are all taken from
  it, so a thread gets the verdicts the same conversation sent in full would get.
- **A reply the edge rebuilt is compared as rendered.** Its bytes are the API's JSON; a client sends
  its own copy back (in a replay create after a 404, a fallback or a refusal, which the SDK's thread
  helper sends by itself) with each block's fields in its own order. In a conversation that uses a
  thread (one of its requests carried `thread` within the last hour; a conversation is known by its
  session, model and opening message), each assistant message gets a *rendered* hash: the
  keys of the message, of its blocks and of the API's other objects in one order, every value as given
  (no normalization), and a tool call's `input` exactly as written, its key order included, since that
  order is rendered into the prompt and a change to it breaks the cache. A rebuilt block, marked so in
  the record, is the same block as another when their rendered hashes are equal (2.2), so a client
  that sends a tool call's input back with its keys reordered is still named, as in full requests, on
  the edge that saw the thread. (With no rendered hash on the other side, it is compared by its
  canonical and masked hashes, which hides such a reorder: a request through another edge, or after
  this edge restarted, that the edge did not know belongs to a thread's conversation, such as the SDK
  helper's `continue_unthreaded` request.) The message digests the details compare are made the same
  way for those assistant messages. Every other conversation, of the same session included, is hashed
  as for any request.
- This is prompt text and completions, kept in memory on the edge only, as compact JSON, and never in
  a record, the ledger, a sink, a span or a log. A thread is dropped one hour after its last use
  (`PREFIXWISE_THREAD_SECONDS`; the API deletes a thread at most an hour after its last use, and it
  expires 5 minutes after its last request), by one background sweep for the process when no request comes. The least
  recently used threads are dropped past 256 threads (`PREFIXWISE_THREADS`) or 256 MB of that JSON
  between them (`PREFIXWISE_THREAD_BYTES`; the memory it takes is about that, plus about 300 bytes a
  turn). A thread that alone grows past the budget is dropped. One dropped while a continue request of
  it was in flight starts again from the conversation that request was judged as.
- A continue request whose previous response this edge never saw (another process saw it, a restart,
  a dropped thread) cannot be rebuilt. It is `unknown`, with nothing else: no change is claimed, no
  detail, no figure from another turn, and it leaves no lane state behind (2.4). Its own turn (new
  messages and reply) is kept aside for at most two minutes (an orphan): if the response it continues
  is recorded in that time (an edge that records calls out of order), it is joined to its thread and the
  next turn is judged; otherwise the thread's later turns are `unknown` too, until the client starts a
  new thread. Orphans take at most a sixteenth of the byte budget and are dropped before any thread.
  On the proxy a continue request waits for its previous response only when that response's stream
  has ended for the client and is still being recorded; the LiteLLM callback holds a continue for no
  other call. Neither waits for another conversation.
- The request goes upstream unchanged, create and continue alike: Prefixwise never rewrites a thread
  request into a full one, adds no field (so the provider's own miss reason is not asked for) and
  applies no fix. A create request's fields and markers are kept by the thread for every later turn,
  and a continue request carries no system prompt or tools to fix. (The proxy forwards the JSON it
  parsed, serialized again, as it does every request: the same content, not always the same bytes.)
- A thread is append-only, so a change takes a new thread: a create request with the full conversation
  and the new value, compared with the previous turn like any request.

**The same model id answered by another model** (#259). When the response names the model that answered, and the compared turn's response named another one for the same requested id, the miss is a `model_switch`, expected, with the detail `provider_switched`: the provider or a gateway switched the model, not the request (a deprecated id re-routed to a newer model, a router's pick, a harness's forced upgrade), and each model has its own cache. Not on a hit, a first write, a fork's first turn or a prompt below the minimum; not on a new conversation in the session or a verdict from the request's own read (nothing was compared); not when either response names no model; not on a fallback (below); and not on a turn left unjudged. The names are compared ignoring case, and the requested id and a dated or versioned snapshot of it (`gpt-x` and `gpt-x-2026-11-01`, `-20261101` or `-001`) are one model, but another model whose name starts with the id (`gpt-6-luna` for `gpt-6`) is not, since one edge can name either for the same model (a stream LiteLLM assembled names the id asked for). Such a turn gives no cache-lifetime evidence: its cold read is another model's cache, not an expiry.

**A response a fallback model wrote** (beta `server-side-fallback-2026-07-01`) carries a
`fallback_message` entry in `usage.iterations` (on a stream, in the final `message_delta`). The turn is
that model's: recorded under the model the entry names (else the response's `model`), counted from
that entry's token counts (after a decline mid-stream, `message_start` carries the declined attempt's),
priced at its rates, and compared with that model's previous turn in the session, since each model has
its own cache. With no such turn it is a `model_switch`, expected, its evidence saying the provider fell
back (and, when part of the prompt was billed as cache reads, that fallback credit or the fallback
model's own cache did so). A declined attempt that produced output is billed too, and is priced at its
own model's rates from its `message` entry; one that declined before any output is billed only in some
refusal categories, which the usage does not carry, and is not priced. After sticky routing, a turn the
same fallback model answers again is judged against its previous turn like any other; a turn the
requested model answers again is compared with that model's own previous turn. The API does not keep a
fallback model's turn in a thread, and neither does the edge.

### 1.2 Gemini (`generateContent`)

Gemini's own API is read (`src/prefixwise/gemini.py`) and priced under provider `gemini`, by the same
rules as every other provider. The proxy records it, in front of Google's Gemini hosts (the Gemini
API's and Vertex AI's `generateContent` and `streamGenerateContent`, with the model, and on Vertex AI the
location, from the URL: docs/GUIDE.md), and so does the LiteLLM callback, for every call whose body LiteLLM
sent as `generateContent`; `prefixwise.wrap` and the mock come in later steps of #173. The request and
response shapes are Google's REST reference (`GenerateContentRequest`, `GenerateContentResponse`), and both spellings of a
field are read (`systemInstruction` and `system_instruction`).

**Blocks.** The system instruction's parts are the system block (a string is one text part; the
`role` of a system instruction means nothing and is left out). Each function declaration is a tool
block, and so is each built-in tool (`googleSearch`, `codeExecution`, ...), so the same declarations
reordered are a `tool_reserialize` and one added, removed or edited is a `tool_catalog_change`; the
same declarations in the same order, regrouped into other `Tool` objects, are the same blocks. Each
Content of `contents` is a message, or a tool result when all its parts are `functionResponse` (or
`toolResponse`). `cachedContent`, the name of an explicit cache, is a block of its own at the front.
Gemini has no cache markers, so nothing is removed before hashing. `toolConfig` is a parameter, and so
are the fields of `generationConfig` that can change what the model is given (`thinkingConfig`,
`responseMimeType`, `responseSchema`, `responseJsonSchema`, `responseFormat`, `mediaResolution`);
sampling settings are not.

**Causes.** The tables of section 2 apply as they are, walking the head of the prompt in Gemini's
assumed order, and with no rule about markers: implicit caching is automatic, so a Gemini request is
never `breakpoint_misplaced`. The minimum and the read rounding are those of the model that answered, as the
response's `modelVersion` names it, falling back to the requested model: a deprecated id is served by
another model (below). Four rules are Gemini's own:

- A changed `cachedContent` (another cache named, or one named where the previous turn named none, or
  none where it named one) is a `system_edit`, legitimacy not counted, and the "first changed" block is
  the cache. A cache holds a system instruction, tools and contents of its own, and is the front of
  the prompt. It is compared by name only: a cache name holds an id, which the masked hash would
  hide, so it is never a `volatile_system`.
- The same explicit cache as the previous turn, read again at least as fully as on that turn, with
  less than half of `R` read: `unknown`. The cache served all it holds; whether Gemini's implicit
  caching also covers the contents after an explicit cache is not known (#170, step 6), so no miss
  of them, routing miss or expiry is claimed (2.3).
- A model that does not cache implicitly (Google's caching page: "Implicit caching is enabled by default for
  all Gemini 2.5 and newer models"; so not Gemini 2.0 or 1.5, or Gemma) and read nothing: its usage reports
  no cache (`cache_reported`), and any verdict but `none` becomes `unknown`, legitimate, with no detail, as
  behind an engine that keeps no prefix cache (2.4). The `-latest` aliases `gemini-flash-latest`,
  `gemini-flash-lite-latest` and `gemini-pro-latest` are taken to cache, as 2.5-or-later models (section 7); any
  other `-latest` id is not placed. Any other id that names no Gemini version (`gemini-exp-1206`, a
  tuned model) is not placed: with no `modelVersion` to place it, any verdict but `none` becomes `unknown`
  with its legitimacy left open, since whether it caches is not known. The model judged is the one the
  response names, else the one requested. A read above 0 (an explicit cache) is reported on any model.
- A request that resumes a generation that stopped (`continuationToken`) sends the same contents again, by
  the API's own rule: an identical request within the retry window is then `unknown`, never `retry_replay`.

**Usage.** `promptTokenCount` is the whole prompt and includes `cachedContentTokenCount`, the read (an
explicit cache's or an implicit hit). The API leaves a zero out of its JSON, so a response without
`cachedContentTokenCount` read 0: the cache is reported. Output is `candidatesTokenCount` plus
`thoughtsTokenCount` (the pricing page bills output "including thinking tokens"; the total adds them
apart). `toolUsePromptTokenCount` is apart from the prompt and billed at the input rate; it is not
part of `R`, of the long-context test, or of the ledger's uncached tokens, only of the cost. No cache
write is reported (implicit caching charges none; an explicit cache is written when it is created, by
another call), so the write is "not reported", never 0: `R` is not capped by what the previous turn
left, and no expiry figure is given. No lifetime is stated, so a Gemini cache's lifetime is learned
from the ledger (2.3).

**Prices.** The rows are the Gemini API's standard tier, checked against Vertex AI's page: Vertex's
Global endpoint charges the same, and its "Non-global" endpoints 1.1x where the page lists them
(`vertex_premium`, on an id that names a location). A request with no rate is not priced: another
service tier (`usageMetadata.serviceTier` flex or priority), or audio in the prompt of a model whose
audio input costs more than text. Explicit cache storage (per hour) is not modelled. A Gemini row prices
Gemini's own usage only: a Gemini call recorded in OpenAI's shape (Gemini through an OpenAI-compatible
endpoint) stays unpriced. A stable version
(`gemini-2.5-flash-001`) is priced at its model's row and reported as approximate.

**Rerouted ids.** From 2026-12-01, Gemini API requests to `gemini-2.5-pro` are served and billed as
`gemini-3.8-flash`, and to `gemini-2.5-flash` as `gemini-3.5-flash-lite` (the pricing and deprecations
pages; `gemini-3.7-flash` and `gemini-3.5-flash` are routed to 3.8 and 3.6 Flash, with no word on billing,
and have no rows). The plain 2.5 rows end on 2026-11-30; Vertex AI keeps the 2.5 prices, under rows of its
own (`publishers/google/models/<id>`, the longest key that matches a located id). A request is priced as
the model `modelVersion` names. Google does not say what `modelVersion` names on a routed request: if the
model that answered, the request is priced and judged as that model; if the 2.5 id, it is unpriced (not
priced at a rate no longer billed) and judged by the 2.5 model's minimum. #170 is to measure it.

**Provisional until the probe (#170) measures them.** Each is kept in one place, in
`src/prefixwise/gemini.py`, and nowhere else:

| Assumption | Where | Today |
|---|---|---|
| Prefix order | `PREFIX_ORDER` | explicit cache, then `systemInstruction`, then `tools`, then `contents`. Google does not state the order of the system instruction and the tools; Anthropic and OpenAI put tools first. It decides which change is named when both changed, and where the first changed block is said to be |
| Minimum cacheable prefix | `min_prefix(model)` | Google's caching page: 4,096 for Gemini 4 Carbon, Argon, Neon and Hydrogen, 3.8 Flash, 3.6 Flash and 3.1 Pro Preview; 2,048 for 2.5 Pro and 2.5 Flash; a model the page does not list gets the lowest, 2,048 |
| Read rounding | `read_slack(model, R, added, granularity)` | 128 tokens, at most an eighth of `R`, as for any provider whose reads are not exact; on Gemini 4, for a turn that added under 2,050 tokens to the previous prompt, 2,178 (the 2,050-token tail Google's caching page says such a turn re-processes, plus 128), at most half of `R`. A Gemini 4 turn that added 2,050 or more gets the general rule, since Google says the whole previous request is then cached |

## 2. The decision procedure

The rules are applied in this order; the first that matches decides.

### 2.1 Before any comparison

| Rule | Verdict | Why it is proof |
|---|---|---|
| No previous turn | `none` if at least half its cacheable prompt was read (an entry written before it: another session, an earlier run, a fork's parent, another client, an explicit cache), else `first_write` (or `fork_boundary` for a declared fork) | nothing of its own to reuse yet; the importers judge it the same way. `prefixwise check` does not count it as a turn with a previous turn |
| Another model | `model_switch` | each model has its own cache |
| A new conversation in the lane | `none` if at least half its prompt was read (a shared prefix served), else `first_write` | its own previous turn does not exist |
| The previous request was below the provider's minimum cacheable length, and nothing was read | `below_min_prefix` | nothing was cached to reuse |

### 2.2 The first change

Walk the blocks in prefix order: the tools and system section first (in the order the provider
renders them), then the conversation in the order it was sent. The previous turn's conversation
must be an unchanged prefix of this one's: blocks appended after it are new content, never a change.
**The first block that differs is where the cache stopped matching, and which hash differs names
the cause** (a message thread's reply that the edge rebuilt from a response is compared by its
rendered hash, 1.1):

| First difference | Cause | Waste? | Why it is proof |
|---|---|---|---|
| tools: raw differs, the multiset of canonical tool hashes is equal | `tool_reserialize` | yes | the same tools reached the provider in another order or other bytes |
| tools: the canonical multiset differs | `tool_catalog_change` | no | a tool was added, removed or edited |
| system: raw differs, masked equal | `volatile_system` | yes | every changed character was inside a date, time, id or number |
| system: masked differs | `system_edit` | not counted (a deliberate edit may or may not be worth its cost) | the wording changed |
| a message | `history_edit` (`compaction_rewrite` with a compaction event) | yes (no) | an earlier message was rewritten, not appended to |
| a tool result | `tool_result_mutation` (`compaction_rewrite` with a compaction event) | yes (no) | a tool's output was re-rendered or removed after it was sent |
| Gemini's explicit cache (`cachedContent`) | `system_edit` | not counted | the request reads another cache, or starts or stops reading one (1.2) |

**Whitespace only.** When everything that changed in the request changed only in whitespace inside
its strings, the verdict gets the detail `whitespace_only` and its evidence says "only whitespace
changed (a formatter or serializer re-formatting it?)". Everything means the whole request, not only
the part that names the cause: every part of the prompt (the tools, the system prompt, a dynamic
system block, the conversation up to the end of the previous turn's) is unchanged or has the same
blocks, paired by position, each either unchanged or with a different canonical hash and an equal
unspaced hash; and no prompt-affecting parameter changed. One real change anywhere (a word, a value, a
key order in another block, a block added or removed, tools reordered, a parameter) means no detail,
since "only whitespace changed" would not be true of the request. Key order or a schema set's order
inside the very block whose whitespace changed is ignored with it, as the canonical form ignores them.
The cause, and whether it is waste, are the table's: the model saw other bytes, so the cache missed
from there. `tool_reserialize` never gets it (its canonical hashes are equal). The detail stays only on
the verdict that names the change: a change the cache read past (`none`), one in a request too short to
cache, or one after the entry expired, carries none. A detail of 2.4 that applies takes the detail
column instead (`markers_ignored`: nothing was cached at all), and the note stays in the evidence.
Removing all whitespace makes joining or splitting words (`do not`, `donot`) count as whitespace too.
It may miss a change that is only whitespace in two cases: whitespace in an object key that changes the
keys' sorted order, and whitespace beside a combining mark that Unicode normalization then composes
differently.

One exception: **a new conversation is not an edit of the previous one.** It is decided only when the
walk reaches the conversation, so a change in the tools or the system prompt is named first, against
whichever turn of the lane the request was compared with (an earlier point of its conversation
included, 2.4). When the opening message differs and no compaction event came with the request
(with one, it is a `compaction_rewrite`, always):

| The request | Is |
|---|---|
| The previous request was a single message (an agent's side call, a one-shot classification) | a **new conversation** on the same tools and system prompt. The edit is kept as a secondary cause and the walk goes on to the tool results (a changed tool result is still named) |
| This request is a single message, in a session that names no conversation (section 1) | a **new conversation**. The previous conversation's tool results are not compared |
| Anything else: several messages after a request of several, or a single message in a session that names a conversation | `history_edit`: a history rewritten from its first message on. A sliding window that dropped the oldest messages, a summary with or without a kept tail, an edited first message; also another conversation's turn, when that conversation's own previous turn is not remembered (section 7) |

Every request, whatever the table says of it, is filed under its own opening message: a rewrite
with another opening adds a remembered conversation to the lane.

**A new conversation** is judged by 2.3 up to and including the first-marker rule: a hit is a hit, a
missing `cache_control` is still named. Below that it shares only the tools and system prompt before
its opening message with the compared turn, and one case is known to have been in the cache: on
Anthropic's own API (not behind a self-hosted engine), the previous turn carried `cache_control` on a
block of tools+system and read or wrote something, this request carries it on that same block (the
last such block of the previous turn), and nothing was read. That prefix is then judged by the rest
of 2.3 like any prefix that did not change (`ttl_expired`, `routing_miss`). In every other case the
size of the shared part, and whether it was cached, is not known: the turn is the conversation's
`first_write`, with its legitimacy left open (neither expected nor waste), never an inferred
`routing_miss` or expiry, and it is not evidence of how long the cache lasts.

A change is then weighed against what the cache actually did:

| Condition | Verdict |
|---|---|
| This request is below the provider's minimum and nothing was read | `below_min_prefix`: no version of it could have been read; the change cost nothing |
| The previous turn left nothing in the cache (below), and nothing was read | `below_min_prefix` or `unknown` (below): nothing was there to lose, or to expire; the change cost nothing |
| The entry's age exceeds the cache TTL and nothing was read | `ttl_expired`: the entry was gone; the change cost nothing more |
| The cache served all of `R` | `none`: the change came after the reusable prefix or never reached the rendered prompt |
| Otherwise | the change's cause |

In the first four the change is kept as a secondary cause, and the provider's own reason (if any)
is not scored against the verdict, since it answers another question.

**A previous turn that left nothing in the cache.** Claimed only where the provider's own counts say
so. All of these hold:

- Anthropic's own API, not behind a self-hosted engine;
- the previous turn's usage carried a cache-write count (`cache_creation_input_tokens`, or the
  `cache_creation` split): a server that leaves the field out says nothing by its 0;
- that turn carried `cache_control`, had a prompt, and read 0 and wrote 0 tokens;
- its last block was not marked. A marker there covers the whole prompt: one below the minimum is
  the rule of 2.1, and one at or above it that wrote nothing had its markers ignored;
- this request does not meet the conditions of the `markers_ignored` detail (2.4), which then stands
  with the cause the other rules give.

After such a turn a request that read nothing lost nothing: with a change it is the row above, and
with none it is the row of 2.3. So no waste verdict follows such a turn, except for a request that
carries no `cache_control` at all (2.3, section 5). Why nothing was left is named as far as it is
known, from an estimate of the tokens that turn's markers covered: everything up to and including
the block that carries its last marker (tools, then system, then conversation), as a share of the
request's bytes, times its prompt tokens. The estimate is a pair, at least and at most. The two are
equal where the bytes are known: a marker on a tool, or on the last block of the system prompt. A
marker on an earlier system block covers at least the tools and at most the tools and the whole
system prompt; one inside the conversation at least the tools and system prompt and at most the whole
request (the system prompt is kept as one size, and a message's content blocks are not sized one by
one). There is no estimate when the request's bytes are not text's: over 16 bytes a token, which
means images or documents in base64, whose bytes say nothing about their tokens. Tokens are not
bytes, so it is an estimate in every case.

| The estimate | Verdict |
|---|---|
| At least twice the model's minimum cacheable size | `unknown`: the markers were not honoured (a gateway that strips them, or a server that fills the write count with 0). The evidence gives the estimate and the minimum |
| At most under twice the minimum | `below_min_prefix`: the marked part was below the minimum, or not clearly above it |
| No estimate, or one whose two numbers lie on either side of twice the minimum | `below_min_prefix`, in words that claim neither: the marked part "was below the minimum cacheable size, or was not cached" |

Neither is scored against the provider's own reason when a change is kept as a secondary cause, and
`unknown` never is.

**Age, not idle time.** A stated TTL is compared with the cache entry's age: the time since the
previous turn was *sent*. A provider counts an entry's lifetime from the request that wrote or read
it, so that turn's own generation time is part of the age (measured on Anthropic: two 5-minute entries
read nothing 318 s after the request that wrote them, 153 s and 292 s after its response ended). The
ledger's `gap_seconds` stays the idle time (from the previous turn's end), which the retry rule and
the observed lifetimes use; when the two differ, the evidence gives both.

On Anthropic (not behind a self-hosted engine, which caches without markers), when a change is named
in a prompt that carries no `cache_control`, nothing was read, and the previous turn read 0 and wrote
0 tokens, the evidence says so and `breakpoint_misplaced` is added as a secondary cause: the change
is the first thing to fix (a marker on a prefix that changes every turn buys writes nobody reads),
and nothing is cached until the markers are there too.

### 2.3 The prompt did not change

| Rule (in order) | Verdict |
|---|---|
| The cache served all of `R` | `none`, except on Anthropic when the cache served everything the previous turn held and a stable part of that turn, at least the minimum cacheable size, lay after its last breakpoint and was sent uncached again: `breakpoint_misplaced` |
| A prompt-affecting parameter changed (thinking, tool choice, reasoning, output format, chat-template arguments, LoRA adapter, multimodal processing options, RAG documents) | `param_rendered` |
| Below the provider's minimum cacheable length | `below_min_prefix` |
| Anthropic with no `cache_control` anywhere, the entry's age past 1 hour (the longest a marker can ask for, whatever lifetime the edge recorded for the request: with no marker that is only the 5-minute default), and nothing read | `ttl_expired`: no marker would have kept it; `breakpoint_misplaced` is kept as a secondary cause |
| A breakpoint after a volatile block (a fact the classifier has a rule for, but the proxy never sets today), the entry's age past the request's own TTL, and nothing read | `ttl_expired`, likewise |
| Anthropic with no `cache_control` anywhere, or a breakpoint after a volatile block | `breakpoint_misplaced` |
| No usage at all | `unknown` |
| The server reports no cached-token count (Ollama, most llama.cpp builds), and no engine evidence | `unknown` |
| Half read (section 1) | `none` |
| Gemini: the same explicit cache as the previous turn, read again at least as fully as then (1.2) | `unknown` |
| Anthropic: this is the first turn carrying a breakpoint and less than half was read | `first_write` |
| A new conversation (2.2) whose shared tools and system prompt are not known to have been cached and missed | `first_write`, legitimacy left open |
| The previous turn left nothing in the cache (2.2), and nothing was read | `below_min_prefix`, or `unknown` when its markers covered clearly more than the minimum (2.2): there was nothing for a router to miss, nothing to expire, and nothing a retry could have read |
| Engine evidence: the block where the read stopped was removed | `evicted`, confirmed |
| Engine evidence: another cache served this request while the previous one still held the prefix | `routing_miss`, confirmed |
| An OpenAI-compatible API that is not OpenAI, prompt under 1,024 tokens | `unknown` (its minimum is not known) |
| An OpenAI-compatible API that is not OpenAI, the previous prompt under 1,024 tokens, and nothing read | `unknown`: the previous request may have been below the API's minimum, so nothing may have been cached for this one |
| An OpenAI-compatible API that is not OpenAI, every read seen on the model a multiple of one step (the greatest common divisor of at least 3 reads, with two different values), the previous prompt shorter than one step, and nothing read | `below_min_prefix`, detail `read_step_inferred`: a cache that stores whole blocks of that step held none of it. Learned per provider and model by the collector, from the most recent 20,000 ledger rows at start and live after, like observed lifetimes. Not the smallest read: that is only an upper bound on the minimum (an app whose prompts are all long reads large amounts from a provider whose minimum is small), and equal reads say nothing of the step. Never applied to a change (section 2.2). Seen in a validation run (2026-12-08): a provider that read only 2,112 or 4,224 tokens, after prompts of 1,420 and 1,656 tokens |
| Identical bytes within 60 seconds, less than half read | `retry_replay` |
| Behind an engine, events show the stop block still resident in the cache that served it | `unknown`: not an eviction (the token prefix changed, e.g. template rendering) |
| Behind several caches without deciding events | `unknown` |
| Behind one engine | `evicted`, inferred |
| The entry's age exceeds the TTL | `ttl_expired` |
| No TTL known (not Anthropic, not behind an engine), and this ledger has seen the cache on this provider and model still read an unchanged prefix at least 5 times after idle gaps of *A* or longer (each more than a minute): less than half read within *A* | `routing_miss`, inferred, naming the observed lifetime |
| No TTL known, at least 5 such idle hits seen, and less than half read after a gap at least *C*: the shortest gap, longer than every gap that was read and than 5 minutes, after which at least 5 unchanged prefixes read less than half (a changed cache key excluded) | `ttl_expired`, inferred, naming the observed lifetime |
| Less than half of the reusable prefix read (nothing, or only part), the entry's age within the TTL (or within the shortest provider TTL, 5 minutes, when none is known): too soon to have expired. On Anthropic a part read counts only within 5 minutes: a 1-hour breakpoint early in the prompt can still read after a later 5-minute one expired | `routing_miss`, inferred |
| Otherwise | `unknown` |

### 2.4 Facts outside the two requests

Four facts about the turn at hand are checked before the comparison, in this order. The first two and
the fourth replace 2.1 to 2.3 altogether. The third replaces only what 2.2 and 2.3 say about the
conversation: 2.1 and the comparison of tools and system prompt (2.2) come first. No detail is
attached to their verdicts:

| Fact | Verdict |
|---|---|
| `previous_response_id` names a response this proxy never saw | `unknown`: the prefix cannot be reconstructed |
| A message thread's continue request names a response this edge never saw (1.1) | `unknown`: the thread's start was not seen. No gap, age, detail or first changed block, and no state for the next turn |
| **An earlier point of its own conversation.** The request's conversation blocks (messages and tool results, in order) are a proper prefix of the compared turn's: every block it carries opens that turn, which goes on after them. It carries no compaction event, and is not a stitched Responses turn | 2.1 still applies (a compared turn below the minimum is `below_min_prefix`), and so does the comparison of tools and system prompt: a change there is named and weighed as in 2.2, and the request is then subject to the in-flight rule below like any other. With tools and system unchanged, nothing it sent changed, and its predecessor is the turn before that point, not the one at hand: it is judged by its own read (section 1), and is also `none` when the cache served all of `R`, since the turn at hand is its own conversation's and what that turn left is what it could read |
| The request was sent more than the clock skew (1 s, `PREFIXWISE_CLOCK_SKEW`) before the turn it is compared with finished, it is not a new conversation in the lane (2.1) or a stitched Responses turn, and it read less than half of the shorter of the two prompts | `unknown`: it could not have read that turn's write |

An earlier point is told by the blocks alone, never by the clock. What the clock then decides is only
what the record leaves behind. Sent more than the clock skew before the compared turn was sent, it is
the record of an earlier turn delivered late: it does not become the conversation's latest turn (the
later one stays), though a Responses turn that continues it by `previous_response_id` still finds it.
Otherwise it is a rewind to, or a replay of, an earlier turn, and becomes the latest turn like any
other. The evidence says which.

Two details can change the cause 2.1 to 2.3 gave:

| Fact | Effect |
|---|---|
| Anthropic, cause `ttl_expired`, `routing_miss` or `unknown`, less than a tenth of the prompt read, the entry's age (since the previous request was sent) over 5 minutes; the previous request asked for a 1-hour cache on every breakpoint, used no server tools, and its write was kept for 5 minutes | `ttl_expired`, detail `ttl_shortened` |
| Anthropic, cause `routing_miss` or `unknown`, less than a tenth read, the entry's age at most 5 minutes, the previous turn wrote, the conversation was appended to, and the nearest breakpoint is at least 22 positions past the previous write (Anthropic looks back 20; a run of tool-use or tool-result blocks counts as one position) | `breakpoint_misplaced`, detail `lookback_exceeded` |

Applied last: when the engine keeps no prefix cache (SGLang `--disable-radix-cache`), any miss becomes
`unknown`, legitimate, with no detail.

Every other **detail** (for example `markers_ignored`, `thinking_stripped`, `sent_before_cache_written`,
`volatile_prefix_at_start`, `output_rerendered`, `host_restored`, `session_header_dropped`, and
`whitespace_only` from 2.2) explains a cause without changing it, and is claimed only from facts in hand. The full list is in the guide.
`markers_ignored`: Anthropic, `cache_control` on the last block, a prompt of at least 8,192 tokens,
nothing read and nothing written, on any cause but `none` and `below_min_prefix`. The windows of the
details that look at another session's request (`shared_prefix_not_reused`, `volatile_prefix_at_start`)
are counted from when that request was sent.

## 3. Engine evidence

Behind vLLM or SGLang with KV events on, Prefixwise subscribes to the engine's event stream (blocks
stored and removed, with hashes, the parent block, the memory tier and, for blocks the request stored,
its session id) and keeps, per session, the chain of blocks the previous request stored. When the
response arrives, the join locates the block where the cache read stopped
(`cached_tokens / block size`):

| Join's judgement | Becomes |
|---|---|
| The read was a hit (at least half this prompt): blocks the read covered had been removed from the GPU, the offload tier's own stores have been seen, no other session stored them meanwhile, one cache, no concurrent request in the session, a clean stream | a `Restored` verdict: the hit gets the detail `host_restored` |
| A miss, and the stop block was removed | evidence for `evicted`, confirmed (a removal seen is a removal, whatever else was in flight) |
| A miss, the stop block still resident, the removals settled, no concurrent request, a clean stream, a full-attention model | evidence for "not an eviction" |
| Several caches: another cache served this request while the first still held the stop block | evidence for `routing_miss`, confirmed |
| Anything else (an overflowed index, a cut stream, an unplaced or ambiguous chain, or a negative claim the conditions above do not allow) | nothing: the classifier keeps its inference |

On a model with sliding-window or Mamba layers, which engines free without events, "not an eviction"
is never claimed; a confirmed eviction still is.

Only a `Restored` verdict can become `host_restored`. The join and the classifier use different hit
thresholds (the join: half of this prompt; the classifier: half of the shorter prompt, section 1), so a
turn the classifier calls a hit may be one the join judged a miss; its removed blocks were never
restored and must not be labelled so.

## 4. Evidence tiers

Every verdict is one of:

- **confirmed**: named from direct evidence: the hashes of both requests, the provider's own usage,
  or the engine's events (`evicted`, `routing_miss` from events; the evidence text says "confirmed").
- **inferred**: the evidence fits one cause best, and the evidence text begins "inferred"
  (`evicted` behind one engine without events, `routing_miss` on a hosted API).
- **unknown**: the evidence does not decide. Prefixwise never guesses.

The tier is in the evidence text; it is not a separate field.

## 5. What a miss costs

- **Avoidable tokens** (waste only): `max(0, R - cached_curr)`. Appended content is never counted, a
  partial hit counts only what was not read, and where the previous turn's cache content is known and
  is not zero, nothing beyond it. Legitimate misses and undecided ones count zero. A previous turn
  known to have left nothing (2.2) needs no cap of zero: a request that read nothing after it gets no
  waste verdict. Where the previous turn held nothing for any other reason (it carried no
  `cache_control`, its markers were ignored, the server reports no writes), `R` is not capped: what a
  marked, stable prompt would have reused stands, whichever of the two turns lacked the marker. One
  exception: an Anthropic
  breakpoint left early (2.3) counts the stable part it left uncached, `min(prompt_prev, prompt_curr)
  - cached_curr`, since that part is exactly what a later breakpoint would have cached.
- **A finding beside the verdict, `instructions_uncached`** (never a cause; the verdict and its
  avoidable tokens stay as they are). OpenAI's Responses API on a model that appends top-level
  `instructions` after `input` (GPT-6.2 and later, by OpenAI's prompt-caching guide, read 2026-12-07:
  `classifier.INSTRUCTIONS_AFTER_INPUT`; on a declared Azure deployment, the declared model only) bills
  them uncached on every request. When the request's instructions block is the same as the compared
  turn's and the request read something of its prefix (so a leading `developer` message would have
  been read), the collector records an estimate of their tokens in `instructions_uncached_tokens`:
  their block's share of the request's bytes times its prompt tokens (over the stitched conversation
  for a turn that continues a stored response; no estimate over `TEXT_BYTES_PER_TOKEN` bytes a token,
  as for the marked part in 2.2), capped at `prompt_curr - cached_curr - avoidable`, so no token is
  counted twice: on these models the instructions are compared where they are sent, before the
  input, and a miss's `R` can already hold them. The evidence names the finding and says the figure
  is an estimate. On the wire a record marks the instructions' block, the first system block, with
  one more string in its volatile kinds, `instructions:top-level` (the size is that block's byte
  length), the way the unspaced hash travels (section 1): a collector up to 0.13.2 accepts the record
  and ignores the marker. Never the text. The same estimate, on these models, is left out of both
  prompts wherever the classifier asks whether the prefix was read (`R`, the half-read rule, a turn
  judged by its own read: `RequestSnapshot.uncacheable_tokens`), whether or not the instructions
  changed: the provider never caches them, so a full read of the input is a hit however large they are.
- **What a history edit cost: the rebuild overhang and the payback** (`prefixwise.compaction`; its own
  columns). A provider rebuilds its cache from the last cached point at or before the first changed
  block (the last breakpoint there whose entry an earlier turn wrote, or one its lookback found:
  Anthropic's prompt-caching page (platform.claude.com, read 2026-12-08): "The lookback window is 20 blocks. The system checks at most 20 positions for each breakpoint, counting the breakpoint itself as the first", a run of consecutive `tool_use` or `tool_result` blocks counting as one position, and "The lookback can only find entries that earlier requests already wrote"), not from the change. On a row whose cause is `history_edit`, `compaction_rewrite` or
  `tool_result_mutation`, with usage:
  - `E`, where the first changed block starts: the share of this request's bytes before it (blocks in
    prefix order, compared as the classifier compares them) times its prompt tokens. An estimate, as
    the marked part in 2.2 is (none over `TEXT_BYTES_PER_TOKEN` bytes a token).
  - the read `r = cached_curr`: where the rebuild started, measured. With no cached-token count on
    either turn, nothing below is figured (`rebuild_basis` `unknown`). An estimate from the breakpoint
    positions the request carried is not made: the record counts them in lookback positions, not
    blocks, and Prefixwise knows of no provider that takes breakpoints and reports no read count.
  - `H`, what the previous turn held: its read plus its write where its usage and this request's report
    a write count (`rebuild_basis` `measured`); otherwise its whole prompt (`estimate`).
  - the shrink `s`: the bytes of the previous turn's blocks from the change on, less those of the same
    part of this request, times this request's tokens per byte. An estimate. The same part ends where
    the longest run of the previous turn's last blocks ends in this request, in order (the earliest on a
    tie), so a message the harness repeats every turn ("continue") is not taken for the end; with no
    such run, after as many blocks as the previous turn had.
  - the rebuild `B = min(H - max(s, 0) - r, write_curr)` (no cap without a write count): every token of
    what was cached that was written again. The overhang `min(max(0, E - r), B)`, only where the request
    carries `cache_control` (elsewhere an automatic cache stops where Prefixwise cannot see: unknown):
    the unchanged tokens before the change that were written again because no cached point sat closer.
    Its premium, `rebuild_cost`: `B` at what the request wrote above the read rate (as `missed_cost`);
    the saving per later turn, `compaction_saving_cost`: `s` at the read rate.
  - **Overlap with the avoidable tokens.** On a wasteful cause (`history_edit`, `tool_result_mutation`)
    the avoidable tokens already count what the previous turn held and this one did not read, so `B` is
    within them: the overhang and the rebuild are capped at them, the premium at the avoidable cost,
    and they are shown as a part of them, never added to a total. On `compaction_rewrite` (legitimate, no avoidable tokens) they
    stand alone.
  - An edit after the cache had expired (`ttl_expired` with the edit secondary) is free: no overhang
    and no premium (`B = 0`); the shrink and its saving stand.

  Every figure but the read and the count of later turns is an estimate; the report's JSON labels each.
  The report settles each edit over the later rows of its session on its model, in time order: each
  that read from the cache adds the saving; it has paid back once they reach the premium (at once, after
  0 turns, when the premium is 0; never when the saving is 0). The account closes at the next history
  edit or expiry, or once the cache has expired after the last of those rows: past its stated lifetime
  (`cache_ttl_seconds`), or with none stated, past the shortest gap after which this ledger has seen the
  cache expire (`prefixwise.lifetime`, `cold_from`). Short of the premium it is then "not paid back";
  within the lifetime stated, or seen to hold, "pending"; otherwise "unknown". An edit that did not
  shorten the prompt has nothing to pay it back ("no shrink"); a row with no session id has no later
  turns known to be its own ("unknown"). Known limits: another conversation of the session on the same
  model (a subagent) counts as a later turn; the turns are counted, not the tokens each would have read.
- **Avoidable dollars**: those tokens at the difference between the rate actually paid for them and
  the cache-read rate, from a dated price table (the input rate when the request's usage does not say
  what was paid). With no usage on the previous turn, nothing is avoidable: how much was reusable is
  not known.
- **The bill** of every priced request is split into cache reads, new input, cache writes and output.
- The prediction is checked: when a fix is turned on, the saving realised is measured against the
  saving predicted (97.5% on vLLM and 99.9% on Claude for `canonical_tools`; 106.8% for
  `auto_breakpoints`; experiments/e4).

## 6. Invariants

These must hold for every well-formed request (a valid Anthropic, OpenAI Chat or Responses body;
roles the wire formats do not define are not compared); `tests/test_invariants.py` checks them on
generated conversations
(Anthropic and OpenAI request shapes, hosted and engine prefix orders, real tool schemas and tool
results):

1. **One change is named exactly.** A single change of each kind (tools reordered, keys reordered, a
   schema's `required` reordered, a tool added, removed or edited, a timestamp in the system prompt,
   a reworded system prompt, an edited earlier message, an edited tool result) produces its cause and
   its legitimacy when nothing was read, and when half was read.
2. **A full read is never a miss.** For a turn of a known conversation (not a new one, not a first
   write), when the cache served all of `R`, the verdict is `none` (or the Anthropic early-breakpoint
   case), and any change is kept as a secondary cause.
3. **Appending is never a change.** A turn that only appends (including a system or developer reminder
   mid-conversation) never yields a change cause, primary or secondary.
4. **The earliest change wins.** With two changes, the cause is the one in the block earliest in
   prefix order.
5. **Where and why agree.** The ledger's "first changed" block lies in the section the cause names, in
   the hosted and the engine prefix order, with one change or two.
6. **Avoidable is bounded.** `0 <= avoidable <= min(prompt_prev, prompt_curr) - cached`, and no more than
   the previous turn's known cache content (where it is not zero) minus what was read; it is positive
   exactly when the verdict is waste and less than `R` was read. So there is no waste verdict with
   nothing avoidable: after a turn known to have left nothing (2.2), a request that read nothing is
   never waste, whatever changed. The test computes avoidable tokens with the cap the collector
   uses. (The early-breakpoint case in section 5 is the one waste that is bounded by the shorter
   prompt and not by `R`.)
7. **Engine evidence decides only an unchanged prompt.** An eviction or a routing miss from events
   never replaces a cause named by a changed block.
8. **Model switch and first turn win** over every rule of 2.1 to 2.3 (2.4's two in-flight facts can
   still leave a turn unjudged, and an engine that keeps no prefix cache still turns a miss into
   `unknown`).
9. **Deterministic.** The same two requests and usage give the same verdict.
10. **Served-all is monotonic.** If a read counts as full, every larger read does.
11. **The hashes ignore exactly what they should.** Key order at any depth leaves canonical and masked
    equal; any content change changes canonical and raw; volatile values leave masked equal; a word
    change does not. Whitespace inside a string changes canonical and raw (and masked, unless it sits
    inside a masked value) and leaves unspaced equal. A whitespace-only edit of one block alone gets
    `whitespace_only`; beside any other change elsewhere in the request it never does
    (`test_whitespace_only_is_named_alone_and_never_beside_another_change`).

Elsewhere in the suite: only a `Restored` verdict becomes `host_restored`
(`tests/test_host_restored.py`); Prefixwise forwards the fields routers and gateways route by
(`tests/test_routing_headers.py`, `tests/test_openrouter_session.py`); a gateway log with start and end
times (or latency) replayed with `prefixwise import gateway` gives the live proxy's verdict on every
request (without them, requests are replayed one after another and none is taken as in flight), and a parallel subagent of
another type is a new conversation, not an unjudged one (`tests/test_gateway_import.py`).

Not covered by the generated cases yet: the Responses API request shape, the engine order with
Anthropic's request shape, and the Anthropic early-breakpoint case (each has hand-written tests).

## 7. Known limits

- **Observed lifetimes are per conversation, not per cache entry.** The idle gap is measured within a
  conversation. Where many conversations share a long prefix (one system prompt across a fleet), others
  can keep it warm, so a hit after a long gap can overstate how long an unused entry lasts. The window
  uses the 5th-longest idle hit, not the longest, to limit that, and it is shown as observed, never as
  the provider's TTL.
- **Per block, then per segment, not per token.** A change inside a system prompt or a tool of 2 KB or
  more is located to the first changed segment (a window of at most a grain of bytes: a line, a few
  short lines merged or a piece of a long one, so not always the exact line; at most 256 per block), shown as `system[0] @ 28,410–28,470 B`: bytes of the block's canonical JSON,
  not tokens. Only when one edge process fingerprinted both turns (in one process, or a remote edge
  whose records carry the digests): segment digests are keyed with a random salt the edge makes at
  start and never writes or sends, and turns under different salts get no range (an edge restart, two
  edges, an edge up to 0.13.2). A message block is
  located per block only. The avoidable count comes from usage, so it is exact either way.
- **Masking is broad.** Any token containing a digit is treated as volatile, so a system prompt that
  changes `v2` to `v3` reads as `volatile_system`, not `system_edit`. Dates with and without a year
  (`Nov 12`, `12. November`) are masked; without a year only a capitalized month and a day of 1 to 31
  count, so `Step 2 May fail` still reads as a date (rare) while `Rule 1 may be skipped` does not. Text is serialized unescaped (`café` stays `café`), but a
  control character is escaped (`\u001b`) and that escape is masked, so a change inside a terminal
  colour code is not seen as wording.
- **Thresholds.** "At least half of `R` read" separates a hit from a miss where the evidence is only
  usage; the read slack absorbs block rounding. A read between the two is a partial hit.
- **Inferred causes can be wrong.** `routing_miss` on a hosted API and `evicted` behind one engine
  without events are the best fit, marked inferred; events or diagnostics confirm them. So is a
  `below_min_prefix` with the detail `read_step_inferred`: the step is what the reads seen share, which a
  provider whose reads happened to share a larger divisor would overstate (more reads shrink it).
- **A conversation is known by its opening message, and a lane remembers 64 of them.** A request
  finds its previous turn by its opening message, per session and model. When it finds none, and its
  system prompt is the lane's, it is compared with the lane's latest turn:
  - A request of several messages then reads as `history_edit`, though it may be another
    conversation's turn. That happens beyond 64 remembered conversations in a session and model
    (the least recently used is dropped; `PREFIXWISE_LANE_THREADS` raises the limit), sooner when
    the remembered turns are long (together they hold at most 16,000 blocks, `PREFIXWISE_LANE_BLOCKS`,
    about 12 MB; the 8 most recent conversations are kept whatever their size), and when a
    conversation's earlier turns were never seen: a restart of the collector, traffic that began
    before the proxy, earlier turns sent through another collector.
  - A second conversation that starts with several messages (few-shot examples, a restored
    history) reads as a `history_edit` of the first, with or without a session id; one that starts
    with a single message is a new conversation only in a session that names no conversation.
  - An agent that trims its history (a sliding window, a summary) adds a remembered conversation
    with every trimmed turn, since each has a new opening: 64 trimmed turns fill a lane, and other
    conversations of that session and model are then dropped as above.
  - Conversations that open with the identical message are treated as one.
  - In a session that names no conversation, a compaction into a single message, sent with no
    compaction event, is not reported: it reads as a new conversation. Send the event
    (`X-Prefixwise-Compaction-Event: 1`) or a session id.
- **How much a marker covered is an estimate.** After a turn that left nothing in the cache, the
  choice between `below_min_prefix` and `unknown` rests on the marked blocks' share of the request's
  bytes. Neither is waste, so the estimate never changes what is counted, only the cause named. A
  request with a small image among much text (under 16 bytes a token overall) is still estimated.
- **Judged by its own read means half of its own prompt.** An earlier point of its conversation
  (2.4) is a hit when at least half of its prompt came from the cache, or all the compared turn
  left. One that read only a large system prompt is then a hit though its own history was not read;
  a rewind that read part of what was cached is `unknown`, where main counted the rest as waste.
- **A new conversation's shared prefix is sized in one case only** (2.2: Anthropic, the same marked
  block of tools+system in both requests, the previous turn read or wrote something). Elsewhere a new
  conversation that read less than half of the shorter of the two prompts is a `first_write` with its
  legitimacy left open, even if the tools and system prompt it shares with the previous conversation
  were cached and were not read: on OpenAI and other automatic caches that miss is never claimed. In
  the one case, the marked part is taken to have been cached because the previous turn read or wrote
  something; if that part was itself below the model's minimum and the write came from a later
  marker, a `routing_miss` or `ttl_expired` (neither is waste) is named for an entry that never was.
- **An Anthropic request with no `cache_control` is `breakpoint_misplaced` even when it is a one-shot.**
  Independent requests that share only a short system prompt (a classifier with a different document
  each time) are each waste, with the shorter of the two prompts counted as avoidable, though a
  marker would have cached only the shared part. The rule is older than the new-conversation rule
  and comes before it.
- **Gemini is judged on assumptions until #170 measures them** (1.2): the prefix order, the minimum
  and the read rounding. Two more are open. A change in the contents after an explicit cache that was
  read in full is named as for any change (a `history_edit` is waste), though whether Gemini caches
  those contents behind an explicit cache is not known. Declarations regrouped into other `Tool`
  objects, in the same order, are the same blocks, so if Gemini renders the grouping, such a change
  is not seen. Thought parts in the history are compared as sent. What `modelVersion` names on a
  rerouted id is not documented (1.2). Of the `-latest` aliases only `gemini-flash-latest`,
  `gemini-flash-lite-latest` and `gemini-pro-latest` are taken to cache, as 2.5-or-later models: Google's
  models page documents the alias pattern but not which version an alias points to.
- **"Recorded before the price table had a row" is told by time.** The report says it when every
  unpriced request of a model was recorded before its row's `priced_since` (or has no recorded time, a
  row from before 0.3.1), within the report's window; a row with no `priced_since` gets the neutral
  wording. An imported request is stamped with the time in its log, not the time of the import, so an old
  request imported today, left unpriced by today's table for another reason (a rate it does not price),
  and dated before its model's `priced_since`, reads "recorded before" though it was not. No built-in row
  allows this today: every row with a `priced_since` has every rate its provider's usage reports.
- **Not measured at scale yet.** Accuracy is measured on injected causes (120 of 120 on vLLM, LMCache
  and SGLang), against Anthropic's own reasons (32 of 32) and by realised savings, not yet on large
  volumes of real agent traffic.
