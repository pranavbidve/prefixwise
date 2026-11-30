# Gemini: the prompt cache, measured on the live API (#170)

Prefixwise can't judge Gemini's own API until it knows Gemini's cache rules, so this probe measures them from the
API itself, as was done for DeepSeek (`experiments/litellm/anthropic_compat_probe.py`). The results set the block
order, the minimum, the rounding and the lifetime for Gemini support (#173).

`probe.py` uses only the standard library (`urllib`), with no SDK, so every request body is exactly what the
script built. It writes one run record, `runs/<UTC time>-<quick|full>.json`, with every request's summary and raw
`usageMetadata` (or OpenAI `usage`), and a short `.md` summary beside it.

**The key:** the probe reads it from `GEMINI_API_KEY` and sends it only as a header (`x-goog-api-key`, or
`Authorization: Bearer` on the OpenAI-compatible endpoint). It never goes in a URL and is never printed. Every
string the probe writes is also checked for the key and scrubbed. `tests/test_gemini_probe.py` checks that the key
appears in no output file.

## Run it in Colab (for Muse)

Use a key from a project with billing on (the paid tier):
- The first run, on 2026-11-24, used a free-tier key, and most of its calls got 429 or 503.
- The pricing page lists context caching as not available on the free tier for `gemini-3.5-flash-lite`, so a
  free key may measure nothing there.
- `gemini-4-argon` isn't on the free tier at all.

If only a free key is available, add `--pause 6` and expect retries. The free tier costs nothing.

1. In Colab's **Secrets** panel (the key icon on the left), add `GEMINI_API_KEY` and turn on notebook access.
2. Get the repository. Nothing needs installing; the probe uses only the standard library.
   ```
   !git clone https://github.com/tejachavali/prefixwise
   %cd prefixwise
   !git checkout gemini-probe-2   # the branch with this probe, until it is merged
   ```
3. Set the key. This cell prints nothing:
   ```python
   import os
   from google.colab import userdata
   os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
   ```
4. Look at the plan and its cost. Without `--yes` the probe sends nothing:
   ```
   !python experiments/gemini/probe.py --quick
   ```
5. Run the quick run, about 13 minutes:
   ```
   !python experiments/gemini/probe.py --quick --yes
   ```
   It ends by printing the summary. If every experiment says `ok` (or `partial`), do the full run.
6. Run the full run, about 52 minutes. It is the same, with idle gaps of 1, 3, 5, 10 and 20 minutes. Keep the
   tab open.
   ```
   !python experiments/gemini/probe.py --full --yes
   ```
7. Download both runs' files:
   ```python
   import glob
   from google.colab import files
   for f in sorted(glob.glob("experiments/gemini/runs/*Z-*")):
       files.download(f)
   ```

**What to send back:** the run JSON files (`…Z-quick.json` and `…Z-full.json`), as they are. The `.md` summaries
are welcome too, but the JSON is the record. Please don't paste them into a PDF or a document: the first run had to
be rebuilt from a PDF's appendix. If a run stops partway, send its JSON anyway. It is rewritten after every
experiment, so it keeps everything measured up to that point.

## Cost and time

| Run | Requests | Prompt tokens (est.) | Upper bound, all uncached | Likely, with reads at the cached price | Time |
|---|---|---|---|---|---|
| `quick`, the three default models | 147 | ~971k | $0.86 | about $0.49 | about 13 min |
| `full`, the three default models | 159 | ~1,074k | $0.96 | about $0.50 | about 52 min |
| quick, adding `gemini-4-argon` | +49 | +324k | +$1.35 | about +$0.74 | +5 min |

Per model, a quick run is 49 requests and ~324k prompt tokens, and a full run 53 and ~358k. Of the three
defaults, `gemini-4-hydrogen` costs the most: $0.51 at most in a quick run, about $0.28 likely. Its `explicit`
experiment is expected to fail, because Gemini 4 caches implicitly only. That failure is recorded, and the
estimate still counts its tokens.

The probe prints this plan, with the requests and tokens per model, before it sends anything, and it sends only
with `--yes`.
- **Upper bound:** every prompt token priced as uncached.
- **Likely:** assumes a repeated prefix is read in 4,096-token blocks, as on 2026-11-24, and billed at the
  context-cache price, a tenth of the input price for these models.
- **Output:** capped at 64 tokens a call; both columns include it at that cap. On the first run, with a 16-token
  cap, thinking used 11 or 12 tokens a call, which suggests thinking counts inside the cap. The probe also asks for
  `thinkingLevel: low` and records `thoughtsTokenCount`.
- **Explicit cache storage:** about 8.4k tokens for at most 10 minutes. At $0.50 to $1.00 per 1M tokens per hour,
  that is under $0.001.
- **Hard stop:** the run stops sending once its prompt tokens reach 1.25 times the estimate (change it with
  `--max-prompt-tokens`).

The record's `cost` gives what the run actually used, at the prices below.

## Models and prices

The defaults and prices are from Google's pricing page, as read on 2026-11-30:
`https://ai.google.dev/gemini-api/docs/pricing`, which redirects to `https://aistudio.google.com/docs/pricing`.
The figures are the Standard paid tier, per 1M text tokens. The three defaults are the current Flash and
Flash-Lite models on the page and the cheapest Gemini 4 model, so that #173 covers Gemini 4 too. The probe's first step checks each model with `GET /v1beta/models/<id>`, which is free. A model
that isn't there is skipped and recorded, and the other models still run.

| Model | Role | Input / cache read / output, USD per 1M | From the pricing page |
|---|---|---|---|
| `gemini-3.8-flash` | default | 0.75 / 0.075 / 3.75 | "Our most intelligent Flash model". Prices through 2026-12-31, then 1.50 / 0.15 / 7.50. Cache storage $0.50 per 1M tokens per hour, then $1.00. Free tier available |
| `gemini-3.5-flash-lite` | default | 0.30 / 0.03 / 2.50 | Cache storage $1.00 per 1M tokens per hour. On the free tier, context caching is listed as not available |
| `gemini-4-hydrogen` | default | 1.50 / 0.075 / 7.50 | The cheapest Gemini 4 model, and on the free tier. Implicit caching only ("explicit caching is not supported"), so expect `explicit` to fail |
| `gemini-4-argon` | `--models` | 4.00 / 0.20 / 20.00 | From 2026-12-01; half that through 2026-11-30. Implicit caching only. Not on the free tier |

Also listed, and priced in the probe: `gemini-4-carbon` (as Argon), `gemini-4-neon` (3.00 / 0.15 / 15.00, implicit
only), `gemini-3.6-flash` (as 3.8 Flash, "previous generation"), `gemini-3.1-flash-lite` (0.25 / 0.025 / 1.50),
`gemini-3.1-pro-preview` (2.00 / 0.20 / 12.00 up to 200k tokens) and `gemini-3-flash-preview` (0.50 / 0.05 / 3.00,
"legacy", the model of the 2026-11-24 run). From 2026-12-01, the page says requests to `gemini-2.5-pro` and
`gemini-2.5-flash` are routed to `gemini-3.8-flash` and `gemini-3.5-flash-lite` and billed at their rates.

The Gemini 4 models cache implicitly only, and caching rules may differ between model generations. That is why
one of them is a default. To add another, for example Argon:
`--models gemini-3.8-flash,gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-4-argon`. A model with no price in the probe is estimated at $4.00 / $0.40 / $20.00, more than any listed model.

## What each experiment sends

Each experiment opens a session whose prompt starts with a fresh nonce (`[probe 1a2b3c4d] …`). No earlier run, and
no other experiment, can share its prefix. The text is random words from a fixed list, at about 1.2 tokens a word
(measured on 2026-11-24). Every request records its `path`, its `api` (`v1beta`, `v1`, `openai`), the time since
that session's previous request (`gap_s`), any retries, and a `request` summary. The summary gives the size,
sha256 and first characters of each of `systemInstruction`, `tools` and `contents`, without the text. With
`--seed` (default 7), the same words come back on a rerun.

### The quick run, per model

The quick run sends 49 requests and about 324k prompt tokens per model.

<!-- quick-plan -->
| Experiment | Requests | Prompt tokens (est.) | What it sends |
|---|---|---|---|
| `preflight` | 3 | ~66 | `GET models/<id>` (free); a 10-token `generateContent` with `thinkingConfig` (sent once more without it if refused); a 10-token OpenAI-compatible call with `reasoning_effort` (the same) |
| `growth` | 8 | ~66,544 | One conversation, never edited: a ~3.4k-token `systemInstruction`, then a ~1.1k-token user turn added each turn, with a fixed one-line model reply in between. ~4.4k to ~12k tokens, so it crosses 8,192 |
| `stream` | 4 | ~24,456 | The first 4 turns of the same words (new nonce), on `streamGenerateContent?alt=sse`; the usage is the last chunk's |
| `order` | 4 | ~57,298 | `systemInstruction` ~4.7k tokens, 8 `tools` ~9.3k, `contents` ~0.3k. Sent unchanged twice, then with only the first tool's description changed at its start, then with only the `systemInstruction` changed at its start |
| `minimum` | 12 | ~41,316 | Prompts of ~1.1k, 2.2k, 4.2k and 6.2k tokens, each sent 3 times; stops after the first size that reads (12 is the most) |
| `short` | 6 | ~49,818 | One ~8.3k-token request sent 6 times, with 1, 2, 3, 4 and 5 s between them |
| `explicit` | 5 | ~25,765 | `POST cachedContents` (~8.4k tokens, ttl 600 s); 2 `generateContent` calls with `cachedContent` and ~180 tokens of new `contents` each; `GET` the entry; `DELETE` it. An entry left behind by a failure is deleted at the end |
| `openai` | 3 | ~24,942 | `POST /v1beta/openai/chat/completions`: an ~8.3k-token system message and "Say ok.", twice, then once streamed with `stream_options.include_usage` |
| `v1` | 2 | ~16,606 | The same kind of ~8.3k-token request on `/v1/models/<id>:generateContent`, twice. If `/v1` refuses the body (400), the same words are sent twice as `contents` only, without `systemInstruction` or `thinkingConfig` (4 requests) |
| `idle` | 2 | ~16,768 | One ~8.3k-token conversation: a first turn, then a turn after 1 minute idle. All models' idle sessions run side by side, so the gaps pass once |
<!-- /quick-plan -->

**The full run** is the same, except that `idle` sends a turn after each of 1, 3, 5, 10 and 20 minutes idle (6
requests and ~51k tokens per model). That makes 53 requests and ~358k tokens per model, and about 39 minutes
of waiting.

To run part of it: `--only order,explicit`. Other flags: `--pause` (seconds between requests, default 2),
`--retries` (default 4), `--max-wait` (the longest wait before a retry, default 60 s), `--thinking-level none` /
`--reasoning-effort none` (send neither field), `--out-dir`, and `--base` (a local fake, which the tests use).

**Failures:** a 429, a 5xx or a dropped connection is retried up to `--retries` times, waiting what the API asks
(its `RetryInfo.retryDelay`, or `Retry-After`), else 5, 10, 20, 40 s. Every request records its retries. A request
that still fails is recorded with its status and error body, and the experiment carries on. An experiment that
raises an error is marked `failed`, and the next one runs. A model that is missing is skipped.

## How each measurement maps to a decision in #173

| Measurement | Field in the summary | What #173 takes from it |
|---|---|---|
| `order` | `order` | **Block order.** If only the tools change and the read stops after the `systemInstruction`, the prefix is `systemInstruction, tools, contents`. If only the `systemInstruction` changes and the read stops after the tools, it is `tools, systemInstruction, contents`. Prefixwise orders its blocks this way to say where a change broke the prefix |
| `minimum`, and the smallest read anywhere | `minimum` | **Minimum.** Below it, a miss is "too short to cache", not a cause to name. Taken per model |
| `growth`, `stream` | `rounding`, `same as not streamed` | **Rounding.** The read is either the whole previous prompt or that prompt rounded down to a block (whose size this gives). Prefixwise must not call an unread tail under one block a miss. `stream` says whether a streamed call can be judged the same way |
| `idle` | `idle` | **Lifetime.** The longest gap that still read, and the shortest that read 0. This is an observed lifetime, not a promise; it sets when Prefixwise says `ttl_expired` (#172) |
| `short` | `short` | How often an unchanged prefix reads nothing or part of itself seconds apart: the rate of the short reads that #171 classifies (`routing_miss`) |
| `explicit` | `explicit` | Whether `promptTokenCount` includes `cachedContentTokenCount` (the SDK says it does). That decides whether the uncached part is `prompt − cached` |
| `openai` | `openai` | Whether Prefixwise can read cached tokens behind Gemini's OpenAI-compatible endpoint (`prompt_tokens_details.cached_tokens`) |
| `v1` | `v1` | google-genai 3.0 defaults to `/v1`: whether it takes the same body and reports the same reads |
| every call | `usage fields seen` | Which usage fields come back. On 2026-11-24, `cachedContentTokenCount` was left out, not 0, when nothing was read |

## Earlier run

[`runs/2026-11-24-probe1.md`](runs/2026-11-24-probe1.md) covers the first run, with an earlier script on the free
tier. It was mostly rate-limited. Its 15 successful calls on `gemini-3-flash-preview` suggested reads in steps of
about 4,096 tokens, with nothing read below ~4k. Its raw calls are in `runs/2026-11-24-probe1/`. This probe's sizes
are set so that each question can still be answered if that step size holds.
