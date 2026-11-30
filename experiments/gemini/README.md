# Gemini: the prompt cache, measured on the live API (#170)

Prefixwise can't judge Gemini's own API until it knows Gemini's cache rules, so this probe measures them from the
API itself, as was done for DeepSeek (`experiments/litellm/anthropic_compat_probe.py`). The results set the block
order, the minimum, the rounding and the lifetime for Gemini support (#173).

`probe.py` uses only the standard library (`urllib`), with no SDK, so every request body is exactly what the
script built. It writes one run record, `runs/<UTC time>-<quick|full>.json`, with every request's summary and raw
`usageMetadata` (or OpenAI `usage`), and a short `.md` summary beside it.

**The key:**
- The probe reads it from `GEMINI_API_KEY` and checks its shape before anything is sent. A key with whitespace or
  a control character in it, or an implausible length, is refused with a message that doesn't quote it.
- It is sent only as a header: `x-goog-api-key`, or `Authorization: Bearer` on the OpenAI-compatible endpoint.
  It never goes in a URL, is never printed, and is never sent on a redirect, because redirects are not followed.
- Every string the probe writes or prints is scrubbed of the key and of GCP project numbers, which some error
  bodies carry.
- `tests/test_gemini_probe.py` runs against a fake that echoes the key and a project number in its error
  bodies, and checks that neither reaches a file or the output.

## What Google documents, and what this checks

Google's caching page (`https://ai.google.dev/gemini-api/docs/caching`, read 2026-11-30) says:
- **Minimum:** the minimum input for implicit caching is 4,096 tokens for Gemini 4 (Carbon, Argon, Neon,
  Hydrogen), 3.8 Flash, 3.6 Flash and 3.1 Pro Preview, and 2,048 for 2.5 Flash and Pro. 3.5 Flash-Lite isn't in
  the table.
- **Gemini 4's 2,050 tokens:** "Multi-turn and agent loops on Gemini 4: Gemini caches the full previous request
  only if the new request adds at least 2,050 tokens. Model output, thought, and function results all count toward
  this total. For smaller additions, Gemini re-processes the last 2,050 tokens of the previous request at the
  standard input rate. Most agent turns exceed this threshold."
- **No explicit caching on Gemini 4:** "Explicit caching is not supported for Gemini 4 models."

The probe takes none of this on trust:
- `bigstep` adds ~4.1k, ~1.9k, ~2.2k and ~2.2k tokens in one conversation, then ~2.2k in a second, on both sides
  of 2,050.
  - The ~4.1k, the ~1.9k, the second ~2.2k and the second session's ~2.2k additions follow prompts ~1.0k above a
    multiple of 4,096. So a 2,050-token tail, or the lack of one, moves the read by a whole block even if reads
    are also rounded to 4,096-token blocks, as they seemed to be on 2026-11-24.
  - The ~1.9k addition follows a prompt of ~9.2k, so even with the tail its read stays above the 4,096 minimum.
  - Under 4,096-token blocks the threshold is therefore bracketed between ~1.9k and ~2.2k. The upper side rests on
    three reads under blocks (the two aligned ~2.2k additions and the ~4.1k), and four under exact reads (~2.2k
    three times, and ~4.1k).
  - A bracket with fewer than 2 distinct reads on either side is marked tentative, since one routing miss there
    would move it.
- How the summary fits the reads:
  - The reads of every session are fitted to a model: the whole previous prompt, or the prompt less a fixed
    tail. Either may be rounded down to blocks, or not.
  - It reports the tail it measured, and the additions on either side of where the tail goes away, with how many
    distinct reads support each side.
  - Reads the fit does not explain are listed as outliers. Block sizes the reads can't tell apart are named
    together ("1024 or 2048").
  - Repeats of one request count once. A tail is reported only when the reads it is reported for follow at least
    two different previous prompts, so repeats can't fake one.
  - A tail must also explain at least 2 more distinct reads than the best fit without one, so a stray read or two
    can't outvote repeats that agree. On the quick plan, with 20% of reads a random number of blocks short, this
    leaves 1 false tail in 400 seeded runs, against 17 without it (a test).
  - With fewer than 6 distinct reads that fit, the summary says "too few reads to state a rule" and gives the best
    fit only as tentative.
- `minimum` brackets 4,096.

Two notes from Google's other guides:
- **Model turns:** the thought-signature guide (`…/docs/thought-signatures`) enforces signatures only on function
  calls, and a text part's signature "is not strictly enforced". So the probe's model turns are fixed text, with no
  signature. The preflight's two-turn call checks this per model.
- **Output cap:** the thinking guide (`…/docs/thinking`) says `maxOutputTokens` caps the response "including
  thought tokens", so the 64-token cap bounds the output that is billed.

## Run it in Colab (for Muse)

Use a key from a project with billing on (the paid tier):
- The first run, on 2026-11-24, used a free-tier key, and most of its calls got 429 or 503.
- The pricing page lists context caching as not available on the free tier for `gemini-3.5-flash-lite`, so a
  free key may measure nothing there.
- `gemini-4-argon` isn't on the free tier at all.

If only a free key is available, add `--pause 6` and expect retries. The free tier costs nothing.

**Keep the key out of the notebook.** Put it only in Colab's Secrets panel, or type it at a `getpass` prompt.
Never paste it into a cell, never print it, and never commit it or a notebook that holds it.

1. In Colab's **Secrets** panel (the key icon on the left), add `GEMINI_API_KEY` and turn on notebook access.
2. Get the repository. Nothing needs installing; the probe uses only the standard library.
   ```
   !git clone https://github.com/tejachavali/prefixwise
   %cd prefixwise
   !git checkout gemini-probe-2   # the branch with this probe, until it is merged (then: skip this line)
   ```
3. Set the key. This cell prints nothing:
   ```python
   import os
   from google.colab import userdata
   os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
   # or, without Secrets: from getpass import getpass; os.environ["GEMINI_API_KEY"] = getpass("Gemini key: ")
   ```
4. Look at the plan and its cost. Without `--yes` the probe sends nothing:
   ```
   !python experiments/gemini/probe.py --quick
   ```
5. Run the quick run, about 17 minutes:
   ```
   !python experiments/gemini/probe.py --quick --yes
   ```
   It ends by printing the summary. Some failures are expected, and the full run should still go ahead:
   - `gemini-4-hydrogen`: `explicit failed`. Gemini 4 has no explicit caching.
   - `v1 partial`, if `/v1` refused the first body and the contents-only fallback ran.
   - `preflight partial`, if a model refused one of its tiny calls (for example, a thinking level) and the next
     form was used.
   - `rerouted failed`, if Google no longer serves `gemini-3.7-flash` at all.

   Stop and send the JSON back only if most experiments of a model failed: for example, every call returned 403
   or 429.
6. Run the full run, about 56 minutes. It is the same, with idle gaps of 1, 3, 5, 10 and 20 minutes. Keep the
   tab open.
   ```
   !python experiments/gemini/probe.py --full --yes
   ```
   The full run repeats every experiment of the quick run, which gives a second sample of each. If money is
   tight, `!python experiments/gemini/probe.py --full --only idle --yes` sends only the long idle gaps and the preflight (30 requests,
   ~154k prompt tokens, about $0.14 at most).
7. Before sending a run back, check that the JSON holds no GCP project number. This cell should print nothing.
   The probe already scrubs the forms Google's error bodies use: "project 123…" in a message,
   `?project=123…` in a URL, `projects/123…` (as in `consumer`), and `containerInfo`, `projectNumber`,
   `project_number` and `projectId` values.
   ```
   !grep -nEi 'projects/[0-9]{5,}|project[ =:#]+[0-9]{5,}|(containerinfo|project_?number|projectid)[^0-9]{0,6}[0-9]{5,}' experiments/gemini/runs/*Z-*.json
   ```
8. Download both runs' files:
   ```python
   import glob
   from google.colab import files
   for f in sorted(glob.glob("experiments/gemini/runs/*Z-*")):
       files.download(f)
   ```
   If the browser blocks the second download, allow multiple downloads for the page, or download from the file
   panel.

**What to send back:** the run JSON files (`…Z-quick.json` and `…Z-full.json`), as they are. The `.md` summaries
are welcome too, but the JSON is the record. Please don't paste them into a PDF or a document: the first run had to
be rebuilt from a PDF's appendix. If a run stops partway, send its JSON anyway. It is rewritten after every
experiment, so it keeps everything measured up to that point. An interrupted run marks the experiment it stopped
in as `interrupted`, and exits with 130.

## Cost and time

| Run | Requests | Prompt tokens (est.) | Upper bound, all uncached | Likely, with reads at the cached price | Time |
|---|---|---|---|---|---|
| `quick`, the three default models | 188 | ~1,452k | $1.29 | about $0.76 | about 17 min |
| `full`, the three default models | 200 | ~1,555k | $1.38 | about $0.77 | about 56 min |
| quick, adding `gemini-4-argon` | +62 | +484k | +$2.01 | about +$1.17 | +5 min |

The totals include `rerouted`: 2 requests and ~28 prompt tokens per run. Per model, a quick run is 62 requests and
~484k prompt tokens, and a full run is 66 and ~518k. Of the three defaults, `gemini-4-hydrogen` costs the most: $0.75
at most in a quick run, about $0.44 likely. Its `explicit` experiment is expected to fail, because Gemini 4 caches
implicitly only. That failure is recorded, and the estimate still counts its tokens.

The probe prints this plan, with the requests, tokens and stopping point per model, before it sends anything, and
it sends only with `--yes`.
- **Upper bound:** every prompt token priced as uncached. `minimum` is counted in full, though it stops at the
  first size that reads.
- **Likely:** assumes a repeated prefix is read in 4,096-token blocks, as on 2026-11-24, and billed at the
  context-cache price, a tenth of the input price for these models. Changed prefixes are counted as unread.
- **Output:** capped at 64 tokens a call, thinking included (see above). Both columns include it at that cap. The
  probe asks for `thinkingLevel: LOW`, the REST enum, then tries the guide's `low`, then none if a model refuses.
  It records `thoughtsTokenCount`.
- **Explicit cache storage:** about 8.4k tokens for at most 10 minutes. At $0.50 to $1.00 per 1M tokens per hour,
  that is under $0.001.
- **Hard stop, per model:** each model stops sending once its own prompt tokens reach 1.25 times its estimate.
  So a model that tokenizes above the estimate can't use up another's share, and `idle`, which runs last, isn't
  starved. `--max-prompt-tokens N` sets the stop per model.
  - The stop counts the `promptTokenCount` each response reports.
  - A request that timed out (status 0) counts as 0 tokens, but it may still be billed. It is retried at most
    `--retries` times.

The record's `cost` gives what the run actually used, at the prices below.

## Models and prices

The defaults and prices are from Google's pricing page, as read on 2026-11-30:
`https://ai.google.dev/gemini-api/docs/pricing`, which redirects to `https://aistudio.google.com/docs/pricing`.
The figures are the Standard paid tier, per 1M text tokens. The three defaults are the current Flash and
Flash-Lite models on the page and the cheapest Gemini 4 model, so that #173 covers Gemini 4 too. The probe's first
step checks each model with `GET /v1beta/models/<id>`, which is free. A model that isn't there is skipped and
recorded, and the other models still run.

| Model | Role | Input / cache read / output, USD per 1M | From the pricing page |
|---|---|---|---|
| `gemini-3.8-flash` | default | 0.75 / 0.075 / 3.75 | "Our most intelligent Flash model". Prices through 2026-12-31, then 1.50 / 0.15 / 7.50. Cache storage $0.50 per 1M tokens per hour, then $1.00. Free tier available |
| `gemini-3.5-flash-lite` | default | 0.30 / 0.03 / 2.50 | Cache storage $1.00 per 1M tokens per hour. On the free tier, context caching is listed as not available |
| `gemini-4-hydrogen` | default | 1.50 / 0.075 / 7.50 | The cheapest Gemini 4 model, and on the free tier. Implicit caching only ("explicit caching is not supported"), so expect `explicit` to fail |
| `gemini-4-argon` | `--models` | 4.00 / 0.20 / 20.00 | From 2026-12-01; half that through 2026-11-30. Implicit caching only. Not on the free tier |
| `gemini-3.7-flash` | `rerouted` only | priced as 3.8 Flash | Not on the page. Google serves it as 3.8 Flash |

Also listed, and priced in the probe: `gemini-4-carbon` (as Argon), `gemini-4-neon` (3.00 / 0.15 / 15.00, implicit
only), `gemini-3.6-flash` (as 3.8 Flash, "previous generation"), `gemini-3.1-flash-lite` (0.25 / 0.025 / 1.50),
`gemini-3.1-pro-preview` (2.00 / 0.20 / 12.00 up to 200k tokens) and `gemini-3-flash-preview` (0.50 / 0.05 / 3.00,
"legacy", the model of the 2026-11-24 run). From 2026-12-01, the page says requests to `gemini-2.5-pro` and
`gemini-2.5-flash` are routed to `gemini-3.8-flash` and `gemini-3.5-flash-lite` and billed at their rates.

The Gemini 4 models cache implicitly only, and caching rules may differ between model generations. That is why
one of them is a default. To add another, for example Argon:
`--models gemini-3.8-flash,gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-4-argon`. A model with no price in the
probe is estimated at $4.00 / $0.40 / $20.00, more than any listed model.

## What each experiment sends

Each experiment opens a session whose prompt starts with a fresh nonce (`[probe 1a2b3c4d] …`). No earlier run, and
no other experiment, can share its prefix. The text is random words from a fixed list, at about 1.2 tokens a word
(measured on 2026-11-24). Every request records:
- its `path` and its `api` (`v1beta`, `v1` or `openai`);
- the time since that session's previous request (`gap_s`);
- any retries;
- a `request` summary: the size, sha256 and first characters of each of `systemInstruction`, `tools` and
  `contents`, without the text.

With `--seed` (default 7), the same words come back on a rerun.

### The quick run, per model

The quick run sends 62 requests and about 484k prompt tokens per model, plus `rerouted` once per run.

<!-- quick-plan -->
| Experiment | Requests | Prompt tokens (est.) | What it sends |
|---|---|---|---|
| `preflight` | 4 | ~120 | `GET models/<id>` (free). A 10-token `generateContent` with `thinkingLevel: LOW`, then `low`, then none if refused. A tiny two-turn call with a fixed model turn: if it is refused, `growth`, `stream`, `bigstep` and `idle` are skipped for the model. A 10-token OpenAI-compatible call with `reasoning_effort`, sent again without it if refused |
| `growth` | 8 | ~66,544 | One conversation, never edited: a ~3.4k-token `systemInstruction`, then a ~1.1k-token user turn added each turn, with a fixed one-line model reply in between. ~4.4k to ~12k tokens, so it crosses 8,192. On Gemini 4 each turn adds under 2,050 tokens |
| `stream` | 4 | ~24,456 | The first 4 turns of the same words (new nonce), on `streamGenerateContent?alt=sse`; the usage is the last chunk's |
| `bigstep` | 7 | ~74,873 | One conversation: a ~5.0k-token `systemInstruction` and a short first turn (~5.1k), then turns that add ~4.1k, ~1.9k, ~2.2k and ~2.2k tokens, on both sides of Gemini 4's 2,050, to ~15.6k. Then a second, two-turn conversation: ~9.2k, then ~2.2k more. The ~4.1k, the ~1.9k, the second ~2.2k and the second conversation's ~2.2k additions follow prompts of ~5.1k, ~9.2k, ~13.3k and ~9.2k: each ~1.0k above a multiple of 4,096, so the tail shows even under 4,096-token blocks, and each side of the threshold has at least two reads. The first ~2.2k addition brings the prompt back to such a place |
| `order` | 6 | ~94,292 | `systemInstruction` ~7k tokens, 6 `tools` ~8.4k, `contents` ~0.3k (both large parts are over 4,096 + 2,050). Sent unchanged twice. Then with only the first tool's description changed at its start, twice with different markers (`CHANGED-A`, `CHANGED-B`). Then with only the `systemInstruction` changed at its start, twice the same way |
| `minimum` | 15 | ~89,905 | Prefixes of ~2.2k, 3.8k, 4.4k, 5.0k and 6.5k tokens (around 4,096). Each is sent once, then twice extended by a different ~2.4k-token turn, so that Gemini 4's rule can't cut the read. Stops after the first size that reads (15 is the most). Without multi-turn, each prefix is repeated instead |
| `short` | 6 | ~49,818 | One ~8.3k-token request sent 6 times, with 1, 2, 3, 4 and 5 s between them |
| `explicit` | 5 | ~25,765 | `POST cachedContents` (~8.4k tokens, ttl 600 s); 2 `generateContent` calls with `cachedContent` and ~180 tokens of new `contents` each; `GET` the entry; `DELETE` it. An entry left behind, by a failed delete or Ctrl-C, is deleted at the end |
| `openai` | 3 | ~24,942 | `POST /v1beta/openai/chat/completions`: an ~8.3k-token system message and "Say ok.", twice, then once streamed with `stream_options.include_usage` |
| `v1` | 2 | ~16,606 | The same kind of ~8.3k-token request on `/v1/models/<id>:generateContent`, twice. If `/v1` refuses the body (400), the same words are sent twice as `contents` only, without `systemInstruction` or `thinkingConfig` (4 requests) |
| `idle` | 2 | ~16,768 | One ~8.3k-token conversation: a first turn, then a turn after 1 minute idle. All models' idle sessions run side by side, so the gaps pass once |
| `rerouted` | 2 | ~28 | Once per run, not per model: `GET models/gemini-3.7-flash` (free), then one short `generateContent` to it. Google serves this retired id as 3.8 Flash. The record keeps the response's `modelVersion` and the full usage, to show whether a rerouted response names the model that served it. A refusal is recorded and the run goes on |
<!-- /quick-plan -->

**The full run** is the same, except that `idle` sends a turn after each of 1, 3, 5, 10 and 20 minutes idle (6
requests and ~51k tokens per model). That makes 66 requests and ~518k tokens per model, and about 39 minutes
of waiting.

**One sample per gap.** `short` and `idle` send one request per gap, per model.
- A 0 at 1 s in `short` may be a cache not yet written, not a miss.
- A 0 in `idle` may be a routing miss, not expiry. The summary flags a 0 that comes before a read at a longer gap.
- The full run after the quick run gives a second sample of `short`, and of the 1-minute gap.

To run part of it: `--only order,explicit`. Other flags:
- `--pause`: seconds between requests (default 2).
- `--retries`: default 4.
- `--max-wait`: the longest wait before a retry (default 60 s).
- `--thinking-level none` / `--reasoning-effort none`: send neither field.
- `--out-dir`.
- `--base`: a local fake, which the tests use.

**Failures:**
- A 429, a 5xx or a dropped connection is retried up to `--retries` times, waiting what the API asks (its
  `RetryInfo.retryDelay`, or `Retry-After`), else 5, 10, 20, 40 s. Every request records its retries.
- A request that still fails is recorded with its status and error body, and the experiment carries on.
- An experiment that raises an error is marked `failed`, and the next one runs.
- A model that is missing is skipped.

## How each measurement maps to a decision in #173

| Measurement | Field in the summary | What #173 takes from it |
|---|---|---|
| `order` | `order` | **Block order.** If only the tools change and a read remains, while only the `systemInstruction` changing leaves none, the `systemInstruction` comes first, and vice versa. Each change is sampled twice, and the larger read counts. Where `contents` sits is not tested: they are under one block. Prefixwise orders its blocks this way to say where a change broke the prefix |
| `minimum`, and the smallest read anywhere | `minimum` | **Minimum.** The smallest prefix that was read, and the largest that never was. Below the minimum, a miss is "too short to cache", not a cause to name. Taken per model |
| `growth`, `stream`, `bigstep`, `short`, `idle` | `read pattern`, `reads`, `same as not streamed` | **Rounding and Gemini 4's tail.** For each read, the probe records how far short of the previous prompt it stops, and how much the request added. All of a model's reads are fitted together, repeats of one request counting once. A read is either the whole previous prompt, or the prompt less a fixed tail (what size, and between which additions it goes away, with how many reads on each side). Either way it may also be rounded down to blocks (of what size; sizes the reads can't tell apart are named together). Reads that don't fit are listed as outliers, and each experiment's line shows which of its turns fit which way. With fewer than 6 distinct reads that fit, no rule is stated. Prefixwise must not call an unread tail a miss when that tail is the rule. `stream` says whether a streamed call can be judged the same way |
| `idle` | `idle` | **Lifetime.** The longest gap that still read, and the shortest that read 0. This is an observed lifetime, not a promise; it sets when Prefixwise says `ttl_expired` (#172). One sample per gap |
| `short` | `short` | How often an unchanged prefix reads nothing or part of itself seconds apart: the rate of the short reads that #171 classifies (`routing_miss`) |
| `explicit` | `explicit` | Whether `promptTokenCount` includes `cachedContentTokenCount` (the SDK says it does). That decides whether the uncached part is `prompt − cached` |
| `openai` | `openai` | Whether Prefixwise can read cached tokens behind Gemini's OpenAI-compatible endpoint (`prompt_tokens_details.cached_tokens`) |
| `v1` | `v1` | google-genai 3.0 defaults to `/v1`: whether it takes the same body and reports the same reads |
| `rerouted` | `rerouted` (run level) | Whether a response to a rerouted model id names the model that served it in `modelVersion`. If it does, Prefixwise can price and judge it as that model. From 2026-12-01 the same applies to 2.5 Pro and 2.5 Flash |
| every call | `usage fields seen` | Which usage fields come back. On 2026-11-24, `cachedContentTokenCount` was left out, not 0, when nothing was read |

## Earlier run

[`runs/2026-11-24-probe1.md`](runs/2026-11-24-probe1.md) covers the first run, with an earlier script on the free
tier. It was mostly rate-limited. Its 15 successful calls on `gemini-3-flash-preview` suggested reads in steps of
about 4,096 tokens, with nothing read below ~4k. Its raw calls are in `runs/2026-11-24-probe1/`. This probe's sizes
are set so that each question can still be answered if that step size holds.
