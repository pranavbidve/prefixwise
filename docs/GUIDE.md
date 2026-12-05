# Prefixwise: the full guide

Everything the README held before it was shortened (2026-11-10), kept whole: every result with its
record, every way in, every cause and detail, the command and environment reference, self-hosted
engines, production notes and limits. The [README](../README.md) is the short version.

**Your agent resends its whole conversation every turn, and one changed byte near the top means the provider charges full price for everything after it. Prefixwise tells you which block changed, what it cost, and what to change.**

```bash
pip install prefixwise
prefixwise demo                      # no key, no network: three misses named, priced and fixed on a built-in mock
prefixwise run -- claude             # any agent with an API key: claude, codex, opencode, your own
prefixwise report --share            # a block you can paste

prefixwise import claude-code        # Claude Code on a subscription: reads ~/.claude/projects, nothing leaves your machine
prefixwise report --ledger prefixwise-claude-code.db --share   # an import keeps its own ledger file
```

```
8 requests, 16,000 prompt tokens, 0% served from cache. Cost $0.1002.
Avoidable: 14,000 tokens ($0.0805), 87.5% of prompt tokens. Fix these, biggest first:
  1. The same tools were sent in a different order or format (7 requests, 14,000 tokens, $0.0805).
     Fix: Send tools in a fixed order with deterministic serialization (or let the proxy do it: prefixwise serve --fix canonical_tools).
     Prefixwise can do it for you: prefixwise run --fix canonical_tools (proven)
Expected misses (not waste): 1 x first request of a session or a new conversation: nothing of its own to reuse yet.
Cache writes never read: 14,000 tokens were written to the cache, and the next turn of the same conversation replaced the prefix before reading them (7 requests); the write surcharge on them cost $0.0175 above sending them uncached. Fixing the misses above saves this too; it is not counted twice.
```

That is the real output of `prefixwise run --mock` on an eight-turn agent that rebuilds its tool list
from a set each turn (the mock provider answers with synthetic usage, so the counts are illustrative;
your run prints your own). On real traffic the same report also prices each cause in dollars and,
per Anthropic model, says whether the 1-hour cache would have paid.

Every turn of an agent resends the conversation. The provider charges a tenth for the part it
cached and full price for the rest, and one changed byte early in the prompt (a timestamp in the
system prompt, tools in a new order, an edited earlier message) means everything after it is paid
for again. Providers and engines report *how many* tokens missed, not *why*. Prefixwise names the
cause of every miss, says whether it was waste or a legitimate change, prices it, and tells you the
fix. It stores hashes and counts, never your prompts.

It runs in front of Claude, OpenAI, or your own vLLM or SGLang, inside vLLM as middleware, inside
your Python, under LiteLLM, or over the logs Claude Code and Codex already keep. On vLLM and SGLang
it reads the engine's own KV events to tell an eviction from everything else.

## Results

Every number below is from a live run against real models; each links to its record.

| What was tested | Setup | Result |
|---|---|---|
| Agrees with Anthropic's own miss reason | Claude Haiku 5.5, 7 kinds of miss, Anthropic's diagnostics chained | **32 of 32** misses Anthropic named, across 6 kinds; on 5 parameter changes Anthropic answered `unavailable` (no verdict) and Prefixwise named the parameter ([1](../experiments/e1_hosted/runs/2026-11-06-anthropic-claude-haiku-5-5.md), [2](../experiments/e1_hosted/runs/2026-11-06-round4.md)) |
| Names injected changes at scale | 5,994 requests: 150 real Claude Code trajectories (`nvidia/Open-SWE-Traces`) and 150 generated conversations on each of vLLM 0.33 and SGLang 0.5.23 (Qwen3-4B, KV events joined), six kinds of change injected at random turns | all **1,772** changes seen: **1,746** named as the primary cause, **26** edits to the latest tool result seen as a secondary cause with nothing lost (they fall in the uncached last block); **0** named as another cause; **0** false alarms on 3,622 turns that only appended ([records](../experiments/e5_scale/runs/)) |
| Names injected causes on open models | 120 turns, 9 causes, Qwen3-4B on vLLM 0.33, vLLM + LMCache, SGLang 0.5.23 | **120 of 120** on each ([vLLM](../experiments/e1_open/runs/2026-11-06-colab-l4-qwen3-4b.md), [LMCache and SGLang](../experiments/e_evict/runs/2026-11-07-colab-l4.md)) |
| Tells engine eviction from everything else | GPU KV cache flooded 3x; vLLM, SGLang, with and without LMCache / HiCache | evictions **5 of 5**, confirmed from the KV events of vLLM and of SGLang; prefixes restored from CPU counted as hits **5 of 5** ([record](../experiments/e_evict/runs/2026-11-07-colab-l4.md), [SGLang events](../experiments/e_evict/runs/2026-11-07-colab-l4-sglang-events.md)) |
| A fix pays what it predicts | `--fix canonical_tools` on 60 paired requests with tool-order drift; `--fix auto_breakpoints` on 60 paired requests from a client with no `cache_control` | `canonical_tools`: **99.9%** (Claude) and **97.5%** (vLLM) of predicted savings realised, task success unchanged ([record](../experiments/e4/runs/2026-11-06-live.md)). `auto_breakpoints`: **106.8%** realised (Claude Haiku 5.5), prompt-side cost down **85.6%** with the write surcharge included, task success unchanged ([record](../experiments/e4/runs/2026-11-09-auto-breakpoints-live.md)) |
| Works with real agents | `prefixwise run` with Claude Code, Codex CLI, opencode, Anthropic and OpenAI SDKs | all five ([record](../experiments/compat/2026-11-07.md), [opencode through `run`](../experiments/compat/2026-11-09-opencode-run.md)); opencode building a small CLI: 92% cached, 0 avoidable tokens ([record](../experiments/dogfood/2026-11-07-opencode-2.md)) |
| Tells a template's cost from an eviction | multi-turn sessions on Qwen3-4B (vLLM 0.33 and SGLang 0.5.23), a DeepSeek-R1 distill and Qwen2.5 (vLLM), KV events on, plus opencode and Claude Code against vLLM | "not an eviction" **0 of 108** requests; the previous answer recomputed on **47 of 50** Qwen3 turns (25-36% of prompt tokens) and **25 of 25** DeepSeek turns (57%), named `output_rerendered`; reused in full on **25 of 25** Qwen2.5 turns, no detail ([Qwen3](../experiments/e_template/runs/2026-11-09-colab-l4-rerun.md), [three templates](../experiments/e_template/runs/2026-11-09-colab-l4-models.md)) |
| Costs almost nothing | proxy overhead and throughput, measured on a 4-CPU container, version 0.12.1 | **2 to 4 ms** per request at 2k tokens, 12 to 23 ms at 120k (streamed to unstreamed); about 100 requests/s per process; a 300 s soak of 33,358 requests with 0 errors ([record](../benchmarks/runs/2026-11-14-vm.md); [0.3.0 run](../benchmarks/runs/2026-11-07-vm.md)) |

Not yet measured live: agreement with OpenAI's own miss reason (its diagnostics returned
`unavailable` on every call we made), and TTL expiry and routing misses in real agent traffic.
[Limits](#limits) has the full list.

### Turning on a fix: what Prefixwise predicted, and what it saved

An agent sent the same tools in a drifting order, so every reorder re-paid the whole prefix.
Prefixwise named the cause (`tool_reserialize`) and predicted the saving; turning on
`--fix canonical_tools` then realised almost exactly that, with task success unchanged.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/fix-dark.svg">
  <img alt="Share of prompt tokens served from cache with the fix off and on: Claude Haiku 5.5 from 51% to 97%, Qwen3-4B on vLLM from 88% to 97%" src="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/fix-light.svg" width="720">
</picture>

| | cached, fix off | cached, fix on | predicted saving | realised |
|---|---:|---:|---:|---:|
| Claude Haiku 5.5 | 114,835 of 225,395 (51%) | 219,451 (97%) | 104,732 tokens | 104,616 (**99.9%**) |
| Qwen3-4B on vLLM | 138,928 of 157,706 (88%) | 152,800 (97%) | 14,229 tokens | 13,872 (**97.5%**) |

The saving is larger on Claude because Anthropic puts tools first in the prompt, so a reorder
loses everything after them; Qwen3's template puts tools after the system prompt
([record](../experiments/e4/runs/2026-11-06-live.md)). Charts are drawn from the records by
[`docs/figures/make_figures.py`](figures/make_figures.py).

## Why Prefixwise

- **The cause, not the count.** 19 causes, one per miss: the first thing, in prompt order,
  that broke reuse. Each comes with whether it was waste and what to change.
- **Priced.** Avoidable tokens and dollars, from the provider's own usage and a dated price
  table. Join requests to tasks and the report says what **a successful task cost**, failed ones
  included, and how much of that was avoidable.
- **Evidence, not guesses.** Where the provider explains a miss (Anthropic), Prefixwise checks
  itself against it. Behind vLLM or SGLang it reads the engine's KV-cache events to confirm an
  eviction, or rule it out. When the evidence is missing it says `unknown`.
- **Zero setup.** `prefixwise run -- <your agent>` and read the report when it exits. Or change
  one base URL; responses come back unchanged.
- **Data first.** Every request is a row of facts: an HTTP API (`/api/v1`), JSONL or CSV export,
  and the same numbers in the CLI ([docs/DATA.md](DATA.md)).
- **Private and light.** Hashes are stored, never prompts. Standard library only; Python 3.10+.

## Quickstart

Ways in; all write the same kind of ledger and the same report. An import keeps its own ledger file (`prefixwise-<source>.db`), read with `--ledger`.

| You have | Do this | Prompts leave your machine? |
|---|---|---|
| An agent you run from a terminal (Claude Code, Codex, opencode, your own) | `prefixwise run -- <your command>` | unchanged: the agent still calls its provider |
| A service, several agents, or a gateway | `prefixwise serve --upstream https://api.anthropic.com` and point clients at it | unchanged |
| Your own vLLM server | `pip install "prefixwise[engines]"`, then `vllm serve <model> ... --middleware prefixwise.PrefixwiseMiddleware`: no proxy, no port change ([docs/VLLM.md](VLLM.md)) | nothing leaves the server |
| Your own Python code | `client = prefixwise.wrap(Anthropic())` (or OpenAI, `AnthropicVertex`, `AzureOpenAI`, `AnthropicFoundry`, or `boto3.client("bedrock-runtime")`) | unchanged: calls go straight to the provider |
| Azure OpenAI, or Claude in Microsoft Foundry | `prefixwise serve --upstream https://<resource>.openai.azure.com` (Foundry: `https://<resource>.services.ai.azure.com`), with each deployment's zone in `PREFIXWISE_AZURE_DEPLOYMENTS` ([Azure](#azure-openai-and-claude-in-microsoft-foundry)) | unchanged: the body is forwarded as received, except that a Chat Completions stream is asked for its usage where Azure documents the field (`prefixwise.wrap` asks on every one) |
| LiteLLM (SDK or proxy server) | `litellm.callbacks = [PrefixwiseCallback()]` | unchanged |
| Claude Code or Codex on a subscription (no API key) | `prefixwise import claude-code` / `prefixwise import codex` | nothing is sent anywhere: reads the local logs |
| Your CI | `prefixwise check -- pytest tests/agent_scenarios` (or the GitHub Action) | nothing is sent anywhere: a local mock answers |

In every case Prefixwise stores hashes and counts, never the prompt.

```bash
pip install prefixwise
prefixwise run -- claude                     # or any agent: your command after the --
```

`prefixwise run` starts the proxy, points the agent at it (`ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`; the agent keeps its own API key), and when the agent exits prints what that run's cache did, in plain English. If a base URL is a vLLM or SGLang server of your own, it recognises it and reads its KV events, as `serve` does. This is the real output of `prefixwise report` on a ledger from the mock provider (20 requests from four scripted sessions: a date in the system prompt on every turn, tools shuffled on every turn, a well-behaved one, and a Haiku side call before a main thread; the mock answers every request with 2,000 prompt tokens and, like a provider's cache with a breakpoint on the last message, reads all of them when the request continues the previous one with the same tools, system prompt and parameters (on Anthropic, with a cache breakpoint), and on Anthropic writes all of them when it does not, so the token counts are flat and the verdicts, prices and fixes are the real ones):

```
20 requests, 40,000 prompt tokens, 30% served from cache. Cost $0.0666.
Avoidable: 18,000 tokens ($0.0432), 45.0% of prompt tokens. Fix these, biggest first:
  1. The system prompt changed only in a date, time or id (5 requests, 10,000 tokens, $0.0240).
     Fix: Move dates, times and ids out of the system prompt, to the end of the prompt or the latest user message.
  2. The same tools were sent in a different order or format (4 requests, 8,000 tokens, $0.0192).
     Fix: Send tools in a fixed order with deterministic serialization (or let the proxy do it: prefixwise serve --fix canonical_tools).
     Prefixwise can do it for you: prefixwise serve --fix canonical_tools (proven)
Expected misses (not waste): 4 x first request of a session or a new conversation: nothing of its own to reuse yet; 1 x switched model: each model has its own cache.
Cache writes never read: 18,000 tokens were written to the cache, and the next turn of the same conversation replaced the prefix before reading them (9 requests); the write surcharge on them cost $0.0090 above sending them uncached. Fixing the misses above saves this too; it is not counted twice.

Details: prefixwise report --detail   Fixes: prefixwise fixes   Data: prefixwise export
```

`prefixwise report --detail` adds the table behind it:

```
cause             requests  prompt  cached  avoidable  waste reqs  tokens/success     cost  avoidable $
----------------  --------  ------  ------  ---------  ----------  --------------  -------  -----------
volatile_system          5  10,000    0.0%     10,000           5               -  $0.0250      $0.0240
tool_reserialize         4   8,000    0.0%      8,000           4               -  $0.0200      $0.0192
none                     6  12,000  100.0%          0           0               -  $0.0013      $0.0000
first_write              4   8,000    0.0%          0           0               -  $0.0153      $0.0000
model_switch             1   2,000    0.0%          0           0               -  $0.0050      $0.0000
```

On real traffic the same report also says, per Anthropic model, whether the 1-hour cache would have paid. (`prefixwise run --mock -- <agent>` tries it with synthetic responses and no API calls.)

**On a Claude Pro or Max plan?** A proxy cannot sit in front of a subscription login, but Claude Code keeps a log of every session. Read those instead, no setup and nothing sent anywhere:

```bash
prefixwise import claude-code                # reads ~/.claude/projects (subagents included), read-only
```

It reports the same way, plus a line per agent (the main conversation, each subagent type), so subagent cost is visible. The logs record each response's usage (cache reads, and writes kept for 5 minutes or 1 hour), not the prompt itself, so a cause is named only from what the log shows changed in the cached prefix: a model switch, a compaction, an expired cache (`ttl_shortened` when 1 hour was asked and 5 minutes kept), Anthropic's own diagnosis when present, or a changed system prompt, an effort change or a Claude Code upgrade. Each request is compared with the previous one on the same model, since caches are per model. One that read what that request left in the cache is a hit. One that read less, after a compaction, an expiry or a model switch, gets that cause even if it still read most of its prompt: the system prompt and tools at the front can be kept in the cache from outside the conversation, so a short or just-compacted conversation can lose all of its own history and still read more than half. A changed system prompt, effort or version is at the front of the prompt, so it is named only when under half was read. A request that read at least half, with nothing in the log to explain the rest, is still a hit. Checked call by call on a real session of 10,517 calls ([record](../experiments/dogfood/2026-11-26-claude-code-logs.md)). Rows imported by an earlier version keep their verdicts; the import says how many, and a new ledger (`--ledger new.db`) classifies them again. What Claude Code appends mid-conversation (deferred tools, MCP and skill updates, the date) does not break the cache and is never blamed. Anything else is `unknown`, and says so. Dollars are API prices, what the usage is worth. Rows go to `prefixwise-claude-code.db` (apart from any proxy ledger, so nothing counts twice); run it again later and it adds only new requests.

**Codex, signed in with ChatGPT?** The same, from Codex's own logs: `prefixwise import codex` (reads `~/.codex`). It names a model switch, a compaction, a changed tool catalog, and the same tools sent in another order (waste, priced); OpenAI's cache lifetime is not a fixed number, so other misses stay `unknown`. Checked on real Codex 0.167 logs.

**A gateway's or a provider's request log?** `prefixwise import gateway --path requests.jsonl` (a file, or a folder of them) replays it through the proxy's own pipeline on the log's clock, so every request gets the verdict the live proxy would have given: nothing changes in production. One request per line: the request body (`request`, `request_body` or `body`, an object or a JSON string), the response with its usage (`response` or `response_body`), when it started (`start_time`, `timestamp`, `ts`, ... in epoch s, ms, us, ns or ISO 8601) and ended (`end_time`, or `latency_ms` / `duration_ms`), and optionally its headers (`request_headers` or `headers`, for the session id) and `status`. A start time is required (a line without one is skipped and counted). With an end time or a duration too, requests that overlapped still overlap; without one they are replayed one after another and none is taken as in flight. `--engine vllm|sglang` for a self-hosted engine's log, `--prices FILE` for your own rates, `--since 24h` for a window (the earlier log is still replayed, so the window's first turns are compared with their earlier turns), `--append` to add to an existing ledger (a log is never counted twice otherwise). Prompt text is read to fingerprint it and never stored. Checked against the live proxy: the same cause, detail, avoidable tokens and cost on every request of 40 generated traffics.

Ctrl-C goes to the agent as usual. If you already set `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL` (a gateway), Prefixwise forwards there, so the agent reaches the same place. It works with agents that use an **API key**; an agent signed in with a subscription instead cannot be routed through a proxy, and the report says so if the provider rejects it. **opencode** reads `ANTHROPIC_BASE_URL`, so `prefixwise run -- opencode run "..."` needs nothing else (opencode 1.19.5, [record](../experiments/compat/2026-11-09-opencode-run.md): 3 requests, a Haiku call then Sonnet, 98.8% cached on the Sonnet turn that followed); it also runs against `prefixwise serve` with the proxy's URL as its provider base URL, without `/v1`. Afterwards: `prefixwise report --session latest`. **Codex** ignores `OPENAI_BASE_URL`, so `prefixwise run -- codex ...` adds `-c` settings that point it at the proxy as a custom provider (plain HTTP, the key from `OPENAI_API_KEY`, no sign-in screen, nothing written to `~/.codex`).

### Gate it in CI

```bash
prefixwise check -- pytest tests/agent_scenarios      # exit 2 on a cache regression, 0 otherwise
                                                      # exit 1 if the command fails, or if no request got a verdict
```

A scenario is any test that runs your agent's loop and lets the SDK take its base URL from the environment: `prefixwise check` puts the mock's address in `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL`. [`examples/agent_scenarios/test_refactor.py`](../examples/agent_scenarios/test_refactor.py) is one in thirty lines, with a tool list that changes order each turn:

```
$ prefixwise check -- pytest examples/agent_scenarios
FAIL  tool_reserialize  scenario=examples/agent_scenarios/test_refactor.py::test_refactor  turn=2  first changed block: tools[0]
      tool multiset of canonical hashes equal; sequence or raw bytes differ
      fix: Send tools in a fixed order with deterministic serialization (or let the proxy do it: prefixwise serve --fix canonical_tools). [proven]
FAIL: 2 findings in 1 scenario, 2 eligible of 3 requests (mock usage: token counts are synthetic; the causes are real)
```

(The second finding, turn 3, and the token line are left out.) A run in which no request got a verdict is not a pass: an agent with its base URL written into the code would pass the gate for ever. It prints `NOTHING CHECKED` and exits 1; `--allow-empty` turns that back into a pass for a job that may legitimately run no scenario. `--bodies FILE...` judges saved request bodies instead of running a command: each file is one scenario, so the turns to compare go in one JSON Lines file (`prefixwise explain A.json B.json` is different: there the two files are the two turns).

The costly regressions are code changes that pass every functional test: a tool list built from a set (its order drifts), a timestamp added to the system prompt, a `cache_control` marker moved or dropped, an earlier tool result re-rendered. `prefixwise check` runs your agent's scenarios against a local mock provider (no API calls, nothing leaves the machine), compares each turn with its conversation's previous turn exactly as in production, and fails on `tool_reserialize`, `volatile_system`, `breakpoint_misplaced` and `tool_result_mutation` (`--strict` adds `history_edit`, `system_edit`, `param_rendered`; `--fail-on` names any set). The mock answers a turn that offers tools with a tool call (placeholder arguments the agent must accept; `tool_choice` honoured; never two in a row, so no loop), so an agent's loop runs a second turn, the one the gate judges; it holds each conversation's first response for a second so a per-second timestamp changes between turns, and warns about a date or time it sees in a system prompt that did not change within the run. Under pytest, each test's node id is the scenario name (a bundled plugin), so a finding reads `scenario=tests/test_agent.py::test_refactor`, and `--allow FILE` passes known findings by (scenario, cause, first changed block) while you fix them. With a baseline from production (`prefixwise export --baseline`, read from `.prefixwise-baseline.json`), each finding gets a monthly projection, labelled as the estimate it is; without one, tokens. `--bodies FILE...` judges saved request bodies instead (`prefixwise explain`'s format). As a GitHub Action:

```yaml
- uses: tejachavali/prefixwise@v0.13
  with:
    command: pytest tests/agent_scenarios
```

### Fix it with a coding agent

[`skills/prefixwise-fix/SKILL.md`](../skills/prefixwise-fix/SKILL.md) tells a coding agent how to act on your ledger: it reads `prefixwise report --json`, finds the code behind each cause in your agent's repository, fixes it, proves the fix with `prefixwise check`, and opens a pull request only after you say yes. In Claude Code, copy it into the agent's repository as a skill and run `/prefixwise-fix` there:

```bash
mkdir -p .claude/skills/prefixwise-fix
curl -fsSL https://raw.githubusercontent.com/tejachavali/prefixwise/main/skills/prefixwise-fix/SKILL.md \
  -o .claude/skills/prefixwise-fix/SKILL.md
```

With another agent (Codex, Cursor, opencode), save the file anywhere in the repository and ask the agent to follow it, or name it in the repository's `AGENTS.md`. Either way, the agent edits only what it can trace to a line of code and explains everything else; it asks before changing compaction; and for `sent_before_cache_written` and `ttl_expired`, which `check` cannot simulate, it says the proof is the next live run.

### Running the proxy yourself

For a long-running proxy, start it and point any OpenAI- or Anthropic-compatible client at it:

```bash
prefixwise serve --mock                      # no API key, synthetic responses; try it first
```


```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-...",
                default_headers={"X-Prefixwise-Task-Id": "fix-bug-42", "X-Prefixwise-Session-Id": "fix-bug-42"})
raw = client.chat.completions.with_raw_response.create(model="gpt-5.6", messages=[...])
print(raw.headers["x-prefixwise-cause"], raw.headers["x-prefixwise-avoidable-tokens"])
```

Then:

```bash
prefixwise task fix-bug-42 --success         # when the task ends (or POST /tasks)
prefixwise report                            # what the cache did, and what to fix (--detail for tables)
prefixwise report --by agent_id              # compare agent / prompt versions per successful task
prefixwise report --compare long short       # two tasks side by side, with the difference (one long session vs several short ones)
prefixwise explain examples/session.jsonl    # offline: diagnose a saved session (examples/ is in this repo)
```

For real traffic, drop `--mock` and name the upstream; your client's own API key is passed through:

```bash
prefixwise serve --upstream https://api.openai.com       # OpenAI: /v1/chat/completions, /v1/responses
prefixwise serve --upstream https://api.anthropic.com    # Anthropic: /v1/messages
prefixwise serve --upstream http://127.0.0.1:8000        # vLLM / any OpenAI-compatible server
docker build -t prefixwise . && docker run -p 127.0.0.1:8080:8080 -v pw:/data prefixwise   # mock in Docker
```

Anthropic's message threads (beta `message-threads-2026-08-12`) are judged as the whole conversation each continue request stands for (the edge holds that conversation in memory, at most an hour after the thread's last use: [SECURITY.md](../SECURITY.md)), and forwarded unchanged; a response from a server-side fallback model is recorded and priced as that model's ([ALGORITHM.md](ALGORITHM.md), 1.1).

### Azure OpenAI and Claude in Microsoft Foundry

Give the proxy the resource's host as its upstream, with no path, and point the client at the proxy in place of the resource (the client sends `/openai/...` or `/anthropic/...` itself, and the proxy forwards it to the same path; an upstream given as `.../openai/v1` or `.../anthropic` would get those paths twice, `/openai/v1/openai/v1/...`, and Azure would answer 404). An upstream that ends in the base path (`https://<resource>.openai.azure.com/openai/v1`, `https://<resource>.services.ai.azure.com/anthropic`) is for clients that send the usual paths (`/v1/chat/completions`, `/v1/messages`), as an `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL` would be:

```bash
PREFIXWISE_AZURE_DEPLOYMENTS="my-gpt=eu,my-claude=us,mini=gpt-6.2-sol@apac,*=global" \
  prefixwise serve --upstream https://my-resource.openai.azure.com    # Claude in Foundry: https://my-resource.services.ai.azure.com
```

```python
client = AzureOpenAI(azure_endpoint="http://localhost:8080", api_version="2024-09-01-preview", api_key=...)
client = OpenAI(base_url="http://localhost:8080/openai/v1/", api_key=...)       # Azure OpenAI's v1 API
client = AnthropicFoundry(base_url="http://localhost:8080/anthropic/", api_key=...)
```

What follows applies only when the upstream is an Azure host: `*.openai.azure.com`, `*.services.ai.azure.com` or `*.cognitiveservices.azure.com`, or their `.azure.us` (Azure Government) and `.azure.cn` (Azure China) forms. An `/openai/...` or `/anthropic/...` path to any other upstream (Groq, DeepSeek, a gateway such as API Management or LiteLLM) is handled as on any other upstream.

- **Recorded**, streamed or not, and forwarded to the same path with its query string (`?api-version=...`): `/openai/v1/chat/completions` and `/openai/v1/responses`, `/openai/deployments/<deployment>/chat/completions`, `/openai/responses` (where `AzureOpenAI` sends Responses) and `/anthropic/v1/messages`. A client that sends the usual paths (`/v1/chat/completions`, `/v1/messages`) to an Azure upstream is handled the same way. count_tokens, embeddings and Azure's other paths pass through unrecorded.
- **The body goes as received.** Prefixwise adds no field and applies no fix, `--optimize` included, since Azure answers 400 to `prompt_cache_options` on models before GPT-5.6. Prefixwise's own fields are removed, as always.
- **The one exception is usage on a Chat Completions stream**, which a stream reports only when asked. When the client does not ask, Prefixwise asks (`stream_options.include_usage`), but only where Azure documents the field: the v1 API (`/openai/v1/...`), and the deployment path with an `api-version` from `2024-09-01-preview` on (Azure's API version changelog lists "stream_options & include_usage added" in 2024-09-01-preview). No GA version has it in Azure's specs (Azure's OpenAPI spec (Azure/azure-rest-api-specs, `specification/cognitiveservices/data-plane/AzureOpenAI/inference/stable/2024-10-21/inference.json`) has no `stream_options` on the chat request, where `preview/2024-09-01-preview` adds it), so with a GA version (`2024-10-21`, say) the stream is forwarded as received (a live service might accept the field anyway; that was not tested): ask for usage in the request (`stream_options={"include_usage": True}`), or the row has no usage and no cost. Either way the client's stream is the one it asked for. If Azure refuses the field with a 400 that names it, the request is sent again exactly as the client sent it, and after two such refusals the field is no longer added; any other error is returned as Azure sent it.
- **Credentials.** With `PREFIXWISE_API_KEY` set, it replaces the client's credentials, as on every upstream, and goes to an Azure host as `api-key`, the header Azure OpenAI's v1 and deployment paths and Claude in Foundry all take. Without it, the client's own `api-key`, `x-api-key` and `Authorization` (an Entra token) are passed. A client's `api-key` goes to no other upstream unless `PREFIXWISE_PASS_HEADERS` names it. There is one `PREFIXWISE_API_KEY` for the proxy, and it goes to every upstream: with mixed upstreams (`prefixwise run` with `OPENAI_BASE_URL` on Azure and Anthropic's own API for Claude, say) the same key goes to Azure as `api-key` and to Anthropic as `x-api-key`, so set it only when one key is right for every upstream, and leave it unset to pass each client's own. The startup probe for a self-hosted engine, and the engine readers, skip Azure's hosts.

**Pricing.** A deployment's type (Global, or a Data Zone and which one) is chosen when the deployment is created, and is in no request or response, so declare it in `PREFIXWISE_AZURE_DEPLOYMENTS`: a comma-separated list of `<deployment>=<zone>` or `<deployment>=<model>@<zone>`, where the zone is `global`, `us`, `eu` or `apac`, and `*` stands for every deployment not named. `<model>` must resolve to a row of the price table (`prefixwise prices`, or a row of your own price file); a dated id such as `gpt-6-sol-2026-11-01` or `claude-haiku-4-5-20251001`, or a cloud-prefixed one, resolves to its model's row. A model the table has no row for is refused, even one of a family it lists (`claude-haiku-3` is not priced as Haiku 4.5). A Google Cloud id with `@` (`claude-opus-5-5@20261001`) cannot be declared, since `@` comes before the zone: write the date with a dash (`claude-opus-5-5-20261001`), which names the same row. A collector checks a record's declared model against its own price table the same way, and ignores one its table does not name (the zone still applies), once per deployment with a warning. Anything else stops `serve`, `run`, `prefixwise.wrap` and the other edges when they start, with an error naming the entry; `prefixwise collect` and `prefixwise check` do not read the setting.

- The deployment is the one in the URL on `/openai/deployments/<deployment>/...`, and the request's `model` everywhere else, which on Azure is the deployment's name. The row's model is the id the client sent.
- An undeclared deployment, and one declared `global` with no model, are priced at the Global rate, as for any other provider.
- The model priced, in this order (whether Azure's response names the model behind the deployment or the deployment itself has not been confirmed):
  1. **The response echoes the deployment's name** (the name as sent, compared trimmed and in any case): the declared `<model>`, when there is one. A response that names no model counts as an echo when the request's model is the deployment's name, since the request's model stands in for it. If that name is itself a model the table names (exactly, or by a dated or cloud id), of the provider the deployment is called as, and a different one from the declared `<model>`, the price is still the declared one, but the declaration is likely a mistake, so Prefixwise warns once per deployment (per name as sent): `deployment 'gpt-6-sol' is named like the model 'gpt-6-sol' but declared as 'gpt-6.2-sol'; a response that echoes the name, or names no model, is priced as declared. If the deployment runs 'gpt-6-sol', correct the declaration.` If the model the name matches has no rate today (a promotional price that ended), the warning adds that its requests would then be unpriced. There is no warning when the name is the declared model; or a dated spelling of it, unless your price file gives that dated spelling a row of its own; or no model of the table (`my-gpt`, or `claude-haiku-5`, which has no row of its own); or a model of the other provider (an Azure OpenAI deployment named `claude-haiku-4-5`, or a Foundry one named `gpt-6-sol`), which that deployment could not be declared as, since a declared model must be the provider's own (below). The check is made as each request is priced, not when the setting is read: a `*=` entry learns the deployment's name only from a request, a collector sees the declaration only in the records it receives, and the warning holds only for a response that echoes the name or names no model (a response that names a model is priced as rule 2 says). Like the other warnings here, it is printed by the collector, and also by an edge whose collector is remote.
  2. **A model the table names** (exactly, or by a dated or cloud id): that model, unpriced when its row has no rate today (a promotional price that has ended).
  3. **A model of a family the table lists but has no row for** (`claude-haiku-5`): the declared `<model>`'s price when it is of that same family and at the response's version or newer (`claude-haiku-5-5`, say), else the family's nearest row, which the report flags. The direction matters. A response that names an older version than the one declared, or the same version written another way, is most likely your deployment's model under another name. A response that names a newer version (`claude-haiku-6` on a deployment declared `claude-haiku-4-5`, or under `*=claude-haiku-4-5@us`) is most likely a newer model than the one you declared, and one the table does not list yet; a model the table lacks cannot be declared. It is priced at the family's nearest row, usually the newest one, and the proxy says the declaration was passed over (unless that nearest row is the declared model itself). A family here is the one the table already prices by when a model has no row of its own: Claude's Opus, Sonnet, Haiku, Fable and Mythos, by a bare id (a dated, cloud-prefixed or versioned id counts; a variant such as `-fast` does not). OpenAI's models have no families in this sense, so an unknown GPT id goes to 4.
  4. **Nothing the table can place:** the declared `<model>`.

  0.12.9 and earlier always took the family's nearest row in 3, so `claude-haiku-5` on a deployment declared `claude-haiku-5-5` was priced as Haiku 4.5, about 9 times Haiku 5.5's rate in the `us` zone. A response of another family is still priced by its own family: an Opus answer on a deployment declared `claude-sonnet-5` is priced at the nearest Opus row. When a declared model is passed over for a different model the response names (2, or 3 with a declared model of another family or an older version), the proxy says so once per deployment. A declared model priced in 3 is not passed over; instead the proxy names the substitution once per deployment (`deployment 'my-claude': the response names 'claude-haiku-5', which the price table has no row for; priced as the declared model 'claude-haiku-5-5', of the same family`). If the declared model's row has no rate today (a promotional price that ended), the request is not priced, as in 1 and 4, and the warning says so. The warning is printed where the request is priced: by the collector, and also by an edge whose collector is remote. That edge's warning describes what this version's pricing does with the edge's price table. The edge cannot tell which version the collector is, so with an older collector, or one with another price table, the stored price can differ: a 0.12.9 collector prices the row at the family's nearest row and prints that the declaration was passed over. **Limitation:** the report's "priced at a related model's rate" note does not list these rows. The price used is the declared model's exact row, and the ledger does not keep the model the response named, so the report cannot tell them from rows the response named exactly. That one-time warning is the only place the substitution shows. A declared model is used only when it is the provider's own: an OpenAI row for Azure OpenAI, an Anthropic row for Claude in Foundry. One of the other provider's (`*=claude-opus-5-5@us` reaching an Azure OpenAI deployment, say) is not used, and the proxy says so once per deployment.
- In a Data Zone, every rate (the >272K tier, Haiku 5.5's >100K tier and the 12-hour cache write included) is: for GPT-6, 6.1 and 6.2, 1.1x Global in `us` and 1.2x in `eu`, and 1.2x in `apac` for GPT-6 Astra, GPT-6.2 Astra and GPT-6.2 Sol (the only ones with an APAC Data Zone price); for GPT-5.6, 1.1x in `us` and `eu`; for Claude Opus 5.5, Opus 5, Opus 4.8, Sonnet 5.5, Sonnet 5 and Haiku 5.5, 1.1x in `us`. A zone a model has no factor for (GPT-6 Sol and Luna, GPT-6.1 and GPT-5.6 in `apac`, Claude in `eu` or `apac`, Claude Haiku 4.5 in any zone) is priced at the model's own rate. A server-side fallback's declined attempts are priced in the same zone.

**`prefixwise.wrap`** records `AzureOpenAI`, `AsyncAzureOpenAI`, `AnthropicFoundry` and `AsyncAnthropicFoundry` (and a plain `OpenAI` or `Anthropic` client whose base URL is an Azure host), streamed or not, priced by the same setting. The deployment is the client's `azure_deployment` on Chat Completions, else the call's `model` (`AzureOpenAI` sends Responses by the body's `model`, whatever its `azure_deployment`). Unlike the proxy, it asks for usage on every Chat Completions stream, whatever the `api_version`, as it always has: if Azure refuses the field with an error that names it, the call is made again without it and that client is not asked again, so asking costs at most one refused request per client. The proxy asks only where Azure documents the field, since it forwards the client's request as received.

**Not covered.** Azure support has not been run against a live Azure resource: it was tested against a local server standing in for one, with dummy keys. Not modelled: Regional, Flex, Priority, Batch and Provisioned (PTU) prices, and older Azure OpenAI models that are not in the price table (gpt-4.1, gpt-4o and the like are unpriced until you add their rates; `<model>` can name one you added). Priced at the Global rate, since no zone reaches them: LiteLLM's `azure/` route (the callback), imports, and `prefixwise report`'s 1-hour-cache advice. A gateway in front of Azure (API Management, for one) is not an Azure host: it is handled as any other upstream.

### Gemini: the Gemini API and Vertex AI

Google's own models, through `generateContent`. Give the proxy the Google host as its upstream, with no path, and point the client's base URL at the proxy; the client sends its usual paths, and the proxy forwards each one to the same path on that host:

```bash
prefixwise serve --upstream https://generativelanguage.googleapis.com     # the Gemini API (Google AI Studio keys)
prefixwise serve --upstream https://us-central1-aiplatform.googleapis.com  # Vertex AI in one region
prefixwise serve --upstream https://aiplatform.googleapis.com              # Vertex AI's global endpoint
```

```python
from google import genai
client = genai.Client(api_key=..., http_options={"base_url": "http://localhost:8080"})
client = genai.Client(vertexai=True, project="my-project", location="us-central1",
                      http_options={"base_url": "http://localhost:8080"})
```

or, without an SDK, `curl http://localhost:8080/v1beta/models/gemini-3.8-flash:generateContent -H "x-goog-api-key: $GEMINI_API_KEY" -d @request.json`. A client's base URL must be the proxy's alone: the SDK adds the version (`/v1beta`, `/v1`, `/v1beta1`) and the rest. An upstream given with a path (`.../v1beta`) would get it twice.

What follows applies only when the upstream is one of Google's Gemini hosts: `generativelanguage.googleapis.com`, `aiplatform.googleapis.com`, `<location>-aiplatform.googleapis.com`, or the multi-regional `aiplatform.us.rep.googleapis.com` and `aiplatform.eu.rep.googleapis.com` (any spelling of the name: case, a trailing dot). A Gemini path to any other upstream (an OpenAI-compatible gateway, a mock server) passes through unrecorded, as it always has. `prefixwise serve --mock` answers it with a 404.

- **Recorded**, streamed or not: the Gemini API's `POST /v1beta/models/<model>:generateContent` and `:streamGenerateContent?alt=sse` (the same under `/v1/models/...`), and Vertex AI's `POST /v1/projects/<project>/locations/<location>/publishers/google/models/<model>:generateContent` and `:streamGenerateContent` (and under `/v1beta1/...`, where the google-genai SDK sends Vertex AI's calls; no other version). A stream is told by its path, and relayed byte for byte. A `streamGenerateContent` without `alt=sse`, which Google answers with one JSON array of chunks, is read too.
- **What a row holds.** The model is the one in the URL, as the client named it. The request is read as Gemini's blocks ([ALGORITHM.md](ALGORITHM.md), 1.2). The usage is the response's `usageMetadata`; on a stream, it is that of the last chunk that carries one, since each chunk carries the counts so far. The model that answered, the response's `modelVersion`, is the one priced and the one whose minimum and read rounding the turn is judged by, since Google serves some ids with another model (on the Gemini API, `gemini-2.5-pro` as `gemini-3.8-flash` from 1 December 2026; Vertex AI does not reroute them). On Vertex AI the location in the URL sets the price: the global endpoint costs what the Gemini API does, and a multi-region or a region 1.1x for the models whose "Non-global" price Google lists that way. The Gemini API's own requests have no location, and are priced at its rates. A Google error, a cut-off stream and an error mid-stream (a `data:` event, or raw JSON inside the stream) are each a failure row, labelled with Google's `status` (`INVALID_ARGUMENT`, `UNAVAILABLE`, ...) when its error body has one, else `http_<status>`, streamed or not. An answer Prefixwise could not use (an upstream not reached, a body cut off, a reply that is not JSON, such as an HTML error page) is `prefixwise_proxy_error`, as on every provider.
- **The body goes as received.** Prefixwise adds no field and applies no fix, even with `--fix` or `--optimize` (`canonical_tools` would re-sort the function declarations' schemas, which changes the prompt Gemini caches). Prefixwise's own fields (`session_id`, `agent_id`, `task_id`) are removed, as for every request. Name the conversation with `X-Prefixwise-Session-Id`. The query string is forwarded as sent, and the client's `x-goog-*` headers (`x-goog-api-client`, `x-goog-user-project`, ...) go with the request.
- **Credentials.** The client's own are passed as it sent them: on the Gemini API, the `x-goog-api-key` header or a `?key=` in the URL (the SDK uses the header); on Vertex AI, `Authorization: Bearer <Google access token>`. `PREFIXWISE_API_KEY` is never sent to a Google host: not on these paths, not on Gemini's other paths, and not when the client sent no credentials at all, which Google then refuses itself: it is not used for Gemini's requests at all. A key in the URL is not written to the ledger, to records or to the proxy's log, and is not repeated in an error of Prefixwise's own (a path it names shows `key=...`). The header is still the better place for it: a URL is what other proxies and load balancers log.
- **Passed through unrecorded:** `countTokens`, `embedContent` and `batchEmbedContents`, `batchGenerateContent`, `cachedContents` (creating, listing, updating and deleting an explicit cache), file uploads (`/upload/v1beta/files`), tuned models and Vertex AI's own endpoints (`/endpoints/...`), Vertex AI express mode (`/v1/publishers/google/models/...`, with no project in the path), and Gemini's other paths, as other providers' side paths are. So is Gemini's OpenAI-compatible endpoint (`/v1beta/openai/chat/completions`): with the upstream at the Google host and the client's base URL at `http://localhost:8080/v1beta/openai/`, its requests pass through, with the client's own key and never the proxy's, and are not recorded. An upstream of `https://generativelanguage.googleapis.com/v1beta/openai` with a client on `/v1` does not work: the proxy would read the requests as OpenAI's and send them to `.../v1beta/openai/v1/chat/completions`, which Google does not serve.

- **OpenTelemetry** (`--otel`): a Gemini call's span follows the GenAI conventions as other providers' do, with the values the GenAI registry gives Google: span name `generate_content {model}`, `gen_ai.operation.name` `generate_content`, and `gen_ai.provider.name` `gcp.gemini` on the Gemini API's paths and `gcp.vertex_ai` on Vertex AI's. `gen_ai.usage.input_tokens` is the whole input, `promptTokenCount` (the cached part included) plus `toolUsePromptTokenCount` (a built-in tool's results, which Google reports apart), as the GenAI registry's reference google-genai instrumentation counts it; the ledger's prompt tokens are `promptTokenCount` alone, which is what the cache is judged on. `gen_ai.usage.cache_read.input_tokens` is `cachedContentTokenCount`, `gen_ai.usage.output_tokens` is `candidatesTokenCount` plus `thoughtsTokenCount`, and `gen_ai.usage.reasoning.output_tokens` is `thoughtsTokenCount` when the response reports it; no cache write is set, since Gemini reports none. `gen_ai.response.model`, `.id` and `.finish_reasons` are `modelVersion`, `responseId` and the candidates' `finishReason` (`STOP`, `MAX_TOKENS`, ... as Google writes them, in the candidates' order, a stream's too), and `gen_ai.request.max_tokens`, `.seed` and `.choice.count` come from `generationConfig`. Not set: the per-modality counts (`promptTokensDetails`).

**Provisional cache rules (#170).** Three of the rules a Gemini turn is judged by are Google's documents read, not measured, until the live probe (#170) reports: the prefix order (an explicit cache, then `systemInstruction`, then `tools`, then `contents`: Google does not say whether the tools or the system instruction come first, so a turn that changed both names the system instruction), the minimum cacheable prefix per model (4,096 or 2,048 tokens, from Google's caching page), and how far short of the previous prompt a read may be and still count as the whole of it (on Gemini 4, the 2,050-token tail Google says a short turn re-processes). Implicit caching is taken to be on for Gemini 2.5 and later only; an earlier model's turns, and Gemma's, name no miss. Whether implicit caching also covers the contents after an explicit cache is not known, so such a turn is `unknown`. The storage an explicit cache is billed by the hour is not priced. The rules, and where each lives in the code, are in [ALGORITHM.md](ALGORITHM.md), 1.2.

**Not covered yet.** Tested against a local server that serves Google's REST response shapes, and with the google-genai SDK pointed at the proxy with a dummy key and token; not run against Google's live API. The LiteLLM callback records Gemini too (see [In your own code, or behind LiteLLM](#in-your-own-code-or-behind-litellm-no-proxy)); it was tested with LiteLLM 1.108 and 1.111 against the same kind of local server. `prefixwise.wrap(genai.Client(...))` and the mock come in later steps of #173.

### In your own code, or behind LiteLLM: no proxy

Wrap the SDK client you already have. Calls go straight to the provider, unchanged; each completed call is classified and recorded exactly as the proxy would:

```python
import prefixwise
from anthropic import Anthropic                       # or OpenAI(), AsyncOpenAI(), AsyncAnthropic()

client = prefixwise.wrap(Anthropic())                 # ledger: ./prefixwise.db (or PREFIXWISE_LEDGER_PATH)
with prefixwise.session("fix-bug-42", task_id="fix-bug-42"):
    client.messages.create(...)                       # then `prefixwise report`, as above
```

Claude on **Amazon Bedrock**, through boto3: wrap the runtime client. `converse` and `invoke_model` calls to Claude, and their streams (`converse_stream`, `invoke_model_with_response_stream`), are recorded and judged by Anthropic's caching rules (a Converse `cachePoint` is a breakpoint on the block before it), a prompt router by the model it chose; other models and provisioned throughput pass through unrecorded. Details and limits: [`bedrock.py`](../src/prefixwise/bedrock.py).

```python
import boto3
client = prefixwise.wrap(boto3.client("bedrock-runtime"))
client.converse(modelId="us.anthropic.claude-sonnet-4-5-20250929-v1:0", system=[...], messages=[...])
```

Claude on **Google Cloud**, through the anthropic SDK: wrap the Vertex client. Its calls are recorded as `Anthropic()`'s are, streamed or not, under the model id the client sent (`claude-sonnet-4-5@20250929`), and priced in the client's `region`: for Claude 4.5 and later, a multi-region (`us`, `eu`) or a region (`us-east5`) costs 1.1x the `global` endpoint, as on Google's price page (and, for the Mythos models, which that page does not list, Anthropic's). Through the proxy, point the client's base URL at it (`ANTHROPIC_VERTEX_BASE_URL=http://localhost:8080/v1`) and its upstream at the host the client's region calls (`prefixwise serve --upstream https://aiplatform.googleapis.com` for `global`, `https://aiplatform.us.rep.googleapis.com` for `us`, `https://us-east5-aiplatform.googleapis.com` for `us-east5`): `:rawPredict` and `:streamRawPredict` are read as Anthropic's Messages API, with the model and the location taken from the URL, and forwarded to the same path with the body as received (nothing added, no fix; Prefixwise's own fields removed, as always) and the client's own Google token and `x-goog-*` headers (a quota project, for one); count-tokens and other Google paths pass through unrecorded. Anthropic's own endpoint on Google Cloud (`claude.googleapis.com`, the Claude API with Google credentials) is priced as the Claude API: give `--upstream https://claude.googleapis.com/v1/projects/P/locations/global/workspaces/W/invoke` and send `/v1/messages`, or `--upstream https://claude.googleapis.com` and send the full `.../invoke/v1/messages` path. No Anthropic key is ever sent to a Google host: not `PREFIXWISE_API_KEY`, not a client's own `x-api-key`, and not in the startup probe for a self-hosted engine, which skips Google's hosts. Google's own Gemini models, through the proxy: see [Gemini](#gemini-the-gemini-api-and-vertex-ai).

```python
from anthropic import AnthropicVertex
client = prefixwise.wrap(AnthropicVertex(region="us-east5", project_id="my-project"))
client.messages.create(model="claude-sonnet-4-5@20250929", max_tokens=1024, messages=[...])
```

Azure's clients (`AzureOpenAI`, `AsyncAzureOpenAI`, `AnthropicFoundry`, `AsyncAnthropicFoundry`) are wrapped the same way, each call priced in its deployment's declared zone: see [Azure OpenAI and Claude in Microsoft Foundry](#azure-openai-and-claude-in-microsoft-foundry).

Every call through **LiteLLM** (the SDK or its proxy server), with no change to your calls:

```python
import litellm
from prefixwise.litellm_callback import PrefixwiseCallback
litellm.callbacks = [PrefixwiseCallback()]
```

```yaml
# LiteLLM proxy server, config.yaml
litellm_settings:
  callbacks: prefixwise.litellm_callback.prefixwise_callback
```

Both of LiteLLM's APIs are recorded: chat completions, and its Anthropic Messages API (`litellm.anthropic.messages`, and the proxy server's `/v1/messages`, the route Claude Code uses through LiteLLM, where the proxy server makes Claude Code's `x-claude-code-session-id` header the session). Through the Messages API, each call is classified from the body LiteLLM sent: Claude by Anthropic's rules whether LiteLLM sent it in Anthropic's format, on to Bedrock Converse (its cachePoints read as breakpoints) or as a chat completion with its `cache_control` markers (OpenRouter, for example); OpenAI's models as the Responses API calls LiteLLM makes of them; another model when LiteLLM sent it a chat completion (vLLM, for example); DeepSeek's own Anthropic-compatible API as the automatic prefix cache it is there (it ignores `cache_control` markers and reports no cache writes), its body converted to a chat completion (text the same whether sent as a string or as blocks; the order of text against tool calls within one assistant message not compared) and its `cache_read_input_tokens` taken as the cached tokens. Not recorded: another provider's own Anthropic-compatible API (MiniMax's), whose cache rules are not known; another model in Anthropic's format on a passthrough deployment or on Bedrock Converse (Nova, Llama); and Claude whose model id does not say so (a Bedrock inference profile ARN on Converse). Chat completions on Bedrock follow the same rule: Claude is known by its model id, Anthropic's body or LiteLLM's `base_model` (set it in `model_info` for an inference profile's ARN), and another Bedrock model is not recorded. The SDK's sync `litellm.anthropic.messages.create` reaches the callback as another call type: as a chat completion it is classified as one, as a Responses API call (OpenAI's models) it is not recorded; the async SDK and the proxy server's `/v1/messages` are classified as above. Anthropic's `metadata.user_id` names the session of a Messages API call that has none. Sessions come from LiteLLM's `litellm_session_id`, else `metadata={"session_id": ..., "task_id": ..., "agent_id": ...}`, else the run of a LiteLLM `agent_eval` (its run is the session, its task the task and its target the agent, the eval's judge recorded apart as `agent_eval_judge`, so `prefixwise report --by task_id` and `--by agent_id` line up with the eval's scorecard), else `user`. Through the LiteLLM proxy server the eval's labels arrive in `spend_logs_metadata`; called directly, LiteLLM's tool loop does not yet pass them to the agent's model calls, so its runs share one session: run the eval through the proxy server to separate them. What is classified is the request LiteLLM actually sent the provider, after its translation and with the cache breakpoints it injects; Claude through Anthropic, Vertex AI or Bedrock is judged by Anthropic's rules and prices. Answers from LiteLLM's own response cache reached no provider and are not recorded. `wrap` covers `create` and `parse` (and `with_raw_response`), Anthropic's `beta.messages` too, and records streamed calls: `stream=True` and the `.stream()` helpers, sync and async. A stream is recorded once, when it ends, and one left before its end is a failure row, as the proxy records a client that hangs up. On OpenAI Chat Completions, `wrap` asks for `stream_options.include_usage` when the caller has not set it, and keeps the extra usage-only chunk out of the caller's stream. The LiteLLM callback records streams too, once LiteLLM has assembled them, with the usage the provider reported: Claude streams always carry it; an OpenAI-format stream carries it when asked for, which the LiteLLM proxy server does by default (`always_include_stream_usage`) and an SDK caller does with `stream_options={"include_usage": True}`. Where no usage came back, LiteLLM fills in its own estimate with nothing cached; such a stream is not recorded, with one warning saying so, since it would read as a miss that never happened. Two cases are judged without counting, so nothing is fetched: a prompt with a high-detail image by URL is not recorded when its usage carries no details, and a Llama or Cohere model's usage without details is believed only when it was asked for (so with vLLM's `--enable-force-include-usage`, ask for it too). Neither changes the prompt (fixes are a proxy feature; the one field `wrap` adds is `include_usage`, above), and neither can break a call: a recording failure is reported once and ignored.

**Gemini through LiteLLM** (`gemini/...`, Google AI Studio's API, and `vertex_ai/gemini-...`, Vertex AI), by chat completions or the Messages API (Claude Code through LiteLLM to a Gemini model), streamed or not. Whenever the body LiteLLM sent is Gemini's own `generateContent` request, the call is recorded as the proxy records Gemini ([Gemini](#gemini-the-gemini-api-and-vertex-ai)): provider `gemini`, judged by Gemini's rules (with their [provisional parts](#gemini-the-gemini-api-and-vertex-ai)), priced, with the OpenTelemetry span the proxy makes (`generate_content {model}`, `gcp.gemini` or `gcp.vertex_ai`). Gemma sent the same way is judged by the same rules, which take it not to cache implicitly. Claude on Vertex AI, Vertex AI's other partner models (Llama, Mistral and others), and Gemini through an OpenAI-compatible endpoint (LiteLLM's `openai/` provider pointed at Google's) are recorded as before, by the format LiteLLM sent them in.
- **The request** is the body LiteLLM sent, with the model of the URL it called (`gemini-2.5-flash`, without LiteLLM's `gemini/` or `vertex_ai/` prefix).
- **The location**, on Vertex AI, is the one in that URL, which is where LiteLLM resolved it: the `vertex_location` you passed, else `VERTEXAI_LOCATION`, else its default, `us-central1` (LiteLLM's model list can also move a model to the first region it lists for it). The URL is the only place LiteLLM's choice shows. A call to an `api_base` whose path names no location (`https://gateway.example/vertex`, to which LiteLLM adds only `:generateContent`) is priced at the global rate, which for most Gemini models is less than a region or multi-region costs (1.1x). The Gemini API has no location.
- **The usage** of a call that was not streamed is Google's `usageMetadata`, from the response as LiteLLM logged it on arrival, with the model that answered (`modelVersion`) and the response's id. A stream's chunks are not kept by LiteLLM, so its `usageMetadata` is rebuilt from LiteLLM's usage: `promptTokenCount` is LiteLLM's `prompt_tokens` less what LiteLLM adds to it (`toolUsePromptTokenCount`, and the tokens of an explicit cache it created for the call), `cachedContentTokenCount` its `cached_tokens`, `thoughtsTokenCount` its reasoning tokens, and `candidatesTokenCount` its completion tokens less those. Of the per-modality counts, only the audio and image ones are kept, as LiteLLM passes them on unchanged (an audio prompt can make a call unpriced); LiteLLM keeps none for the tools' prompt. One case comes out differently from the proxy. Google documents `totalTokenCount` as the prompt, the candidates, the tools' prompt and the thoughts added up; where a response's total leaves the thoughts out, LiteLLM takes the candidates to include them and does not add them, so a stream's output is priced as `candidatesTokenCount` alone, while the proxy and a call that was not streamed, which read Google's own fields, price candidates plus thoughts as documented. Which of the two Google bills in that case is not known. The model that answered is the one priced and judged, as on the proxy (on the Gemini API, `gemini-2.5-pro` is served as `gemini-3.8-flash` from 1 December 2026); on a stream it is the one LiteLLM keeps for its own pricing (`provider_response_model`). Where Google named none, the call is priced, and judged, as the model asked for. A call that Google's `x-gemini-service-tier` header puts on another tier than standard (flex, priority) is not priced.
- **Not recorded:** a stream that ended without Google's usage (LiteLLM then leaves its counts at 0, 1.108, or counts the prompt itself, 1.111: neither is Google's); an answer LiteLLM continued over several requests (its "long decode" of a `CONTINUATION` finish), streamed or not, whose usage LiteLLM reports summed; a Gemini call whose request body LiteLLM passed on to no callback; and a stream that reports a tools' prompt (`toolUsePromptTokenCount`) and may have been grounded with Google Search or Maps, that is, whose usage counts grounding requests, whose request offered any tool but function declarations, code execution or URL context, or whose request used an explicit cache (`cachedContent`), since the cache's tools are not in the request (with `cache_control`, LiteLLM moves the request's tools into the cache it creates). LiteLLM leaves a grounded answer's tools' prompt out of `prompt_tokens`, but decides it chunk by chunk from each chunk's candidates, and the stream it assembles does not say which chunk its count came from: in tests with both LiteLLM versions against a local server, the same usage came out as the prompt, the prompt plus the tools' prompt, or the prompt less it, by where the grounding sat in the stream. A wrong prompt would misjudge the cache as well as the price, so such a stream is left out. A grounded stream with no tools' prompt, and any call that was not streamed (Search and Maps grounding alike), are recorded. Each of these prints one warning, the first time.
- **Explicit caching:** with `cache_control` on a Gemini call, LiteLLM creates a `cachedContents` cache of the marked messages (a request of its own, which is no row), then sends `cachedContent` with the messages left. That second request is what is recorded and judged; the cache's creation is not priced (LiteLLM adds its tokens to `prompt_tokens`; Google's usage, recorded, does not count them), as the proxy, which passes a `cachedContents` create through unrecorded, does not.

**More: [docs/USE_CASES.md](USE_CASES.md)** walks through eight concrete scenarios: a bill that jumped, a CI gate on prompt changes, A/B-testing prompt versions per successful task, Anthropic TTL choice, self-hosted vLLM, and more.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/architecture-dark.svg">
  <img alt="How a request flows through Prefixwise: four ways in (the proxy, prefixwise.wrap, LiteLLM, agent logs); an edge reads, forwards and fingerprints the request where it is and joins the engine's KV-cache events; a turn record of hashes and counts crosses to a collector, in one process or over HTTP or a Redis Stream partitioned by session, which names one cause and writes one SQLite ledger row; six ways out (Prometheus from the collector, OpenTelemetry from the edge, report, API, export, sinks)" src="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/architecture-light.svg">
</picture>

A request comes in one of four ways (the proxy, `prefixwise.wrap`, the LiteLLM callback, or an agent's own logs). The **edge**, wherever the request is, forwards it as sent (the proxy; only an opted-in `--fix` or the engine join's session tag changes a body) or does not touch it at all (the others), fingerprints its blocks and reads the provider's usage into a **turn record**: hashes, positions and counts, never text. For a self-hosted engine, the edge also joins the request with the engine's KV-cache events and puts the verdict in the record. The **collector** compares the record with the previous turn of its own conversation, names one cause with its evidence, and writes one row to a SQLite ledger. In one process the edge calls the collector directly; in a fleet the record crosses HTTP to `prefixwise collect`, or a Redis Stream partitioned by session so one collector owns each conversation. Six ways out: `prefixwise report`, the HTTP API and `prefixwise export` from the ledger; Prometheus counters from the collector's rows; OpenTelemetry spans from the edge (with the verdict when edge and collector are one process); and sinks that copy every row to JSONL or ClickHouse. The whole flow, part by part: [docs/ARCHITECTURE.md](ARCHITECTURE.md).

## What it tells you

One cause per request: the first thing, in prefix order, that broke reuse. Each request is compared with the previous turn of **its own conversation, on the same model**, in its session: an agent's small-model side calls (titles, summaries) never mask its main thread, and parallel subagents in one session are each compared with their own earlier turns, not with each other. Waste is avoidable; legitimate changes cost tokens but are not waste.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/decision-dark.svg">
  <img alt="How Prefixwise names a cache miss: a flowchart of the classifier's checks in order, from first turn and changed prompt parts to a hit, engine evidence, retry, expiry, routing, and unknown" src="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/decision-light.svg">
</picture>

| Cause | Meaning | Waste? | Typical fix |
|---|---|---|---|
| `none` | Prefix reused; only new content was uncached | no | - |
| `first_write` | First request of a session, or of a new conversation in it. For a new conversation, whether it missed a prefix it shares with the previous one is left open unless that is known ([ALGORITHM.md](ALGORITHM.md), 2.2) | no | - |
| `volatile_system` | Only dates, times, ids or numbers changed in the system prompt (a timestamp in any common format, whatever its format last turn) | **yes** | Move volatile values to the end of the prompt, in one fixed format; the evidence names which kinds the prompt carries, and whether it also carries a file path, which other sessions cannot share |
| `system_edit` | The system prompt's wording changed | depends | Batch prompt edits; avoid per-turn rewording |
| `tool_reserialize` | Same tools, different order or bytes (key order at any depth, or a schema's `required` or `type` list in another order) | **yes** | Sort tools; serialize deterministically; build `required` from a list, not a set |
| `tool_catalog_change` | A tool was added or removed | no | Mask tools instead of removing them, if frequent |
| `history_edit` | Earlier messages were rewritten without a compaction | **yes** | Append, do not rewrite history |
| `tool_result_mutation` | An earlier tool result was re-rendered or removed | **yes** | Freeze tool output once sent |
| `compaction_rewrite` | Context was compacted (send `X-Prefixwise-Compaction-Event: 1`) | no | Compact at task boundaries, not per turn |
| `param_rendered` | Blocks equal, but tool_choice / thinking / reasoning / format / chat_template_kwargs changed | depends | Keep those params stable within a session |
| `model_switch` | First call to a different model in the session | no | - |
| `retry_replay` | Identical request within 60 s with nothing cached | **yes** | Check retry logic |
| `breakpoint_misplaced` | Anthropic: no `cache_control` breakpoint, or one that stays early while the stable prompt grows past it (the tail after it is paid uncached every turn) | **yes** | Add `cache_control` after the stable prefix |
| `below_min_prefix` | Prompt below the provider's minimum cacheable length (Anthropic per model; OpenAI's 1,024 for OpenAI model ids only; Gemini). Not claimed for other OpenAI-compatible APIs or self-hosted engines. Also, on Anthropic's own API: the previous turn carried `cache_control` on a part estimated to be below the minimum, or not clearly above it, and read and wrote nothing, so there was nothing to read. (When the marked part was clearly above the minimum and still nothing was written, the cause is `unknown`: the markers were not honoured) | depends | Mark a prefix at least as long as the model's minimum |
| `ttl_expired` | The cache entry was older than the cache TTL. With a stated TTL the age counts from when the previous turn was sent, so the time that turn took to answer is part of it; where the provider states no TTL, the lifetime observed in your ledger is used, in idle gaps (`report` shows it per model). On Anthropic with no `cache_control` at all, only past 1 hour, the longest a marker can ask for | no | Longer TTL (e.g. Anthropic `ttl: "1h"`) if gaps are common |
| `routing_miss` | Prompt and timing fine, still nothing cached | no | Set a stable `prompt_cache_key` / session affinity |
| `fork_boundary` | First turn of a forked session (`X-Prefixwise-Fork-Of`) | no | - |
| `evicted` | Engine evicted this session's blocks | depends | More KV cache memory |
| `unknown` | Not enough evidence; never guessed | - | Send TTL / session headers, or check engine events. Where the evidence says the previous turn's `cache_control` was not honoured (nothing read, nothing written, a marked part well above the minimum): check that no gateway strips the markers and that the endpoint caches |

Avoidable tokens for a waste turn = the part of the previous turn's prompt that could have been read from cache but was not: a partial hit counts only the part not read, appended content is never counted, and on Anthropic no more than the previous turn left in the cache (what it read plus what it wrote, up to its last breakpoint) is counted, so a tail that was never cached is not blamed on the change. A change the cache absorbed anyway (it still served the whole reusable prefix) is `none`; one in a request too short to cache, after a turn whose marked prefix was too small to cache, or after the entry had expired, is `below_min_prefix` or `ttl_expired`. The change is kept as a secondary cause either way.

### How it knows, without keeping a prompt

Each block of the request (every tool, the system prompt, every message) gets four hashes, computed in the proxy and kept in memory for the session's next turn ([`fingerprint.py`](../src/prefixwise/fingerprint.py)). Blocks are hashed from the parsed request, so whitespace between its JSON tokens (a pretty-printed body) is never seen; whitespace inside a string is part of the prompt, and every hash but `unspaced` sees it:

| hash | over | equal between two turns means |
|---|---|---|
| `raw` | the bytes as sent | the block is byte-identical: the provider saw the same thing |
| `canonical` | the same content with sorted keys, fixed separators, NFC unicode | the same content, possibly serialized differently |
| `masked` | the canonical form with dates, times, UUIDs, hex ids and numbers replaced by placeholders | the same words; only volatile values differ |
| `unspaced` | the canonical form with every whitespace character inside its strings removed | at most the whitespace differs. It names no cause; it gives a changed block the `whitespace_only` detail |

The verdict is the first block, in the provider's prefix order (tools, then system, then messages for Anthropic and OpenAI; system first for a self-hosted engine, whose chat template renders it first), whose hashes disagree, and which of them disagree says why:

| what differs | verdict | why it is proof |
|---|---|---|
| tools: `raw` differs, the multiset of `canonical` hashes is equal | `tool_reserialize` | the same tools reached the provider in different bytes or order; nothing else could have produced that pattern. The canonical hash sorts keys at every depth, and the JSON Schema arrays that are sets (`required`, a list `type`); `enum`, `anyOf` and every other array keep their order, and `--fix canonical_tools` sorts exactly the same |
| tools: the multiset of `canonical` hashes differs | `tool_catalog_change` | a tool was added, removed or edited |
| system: `raw` differs, `masked` equal | `volatile_system` | every character that changed was inside a date, time, id or number |
| system: `masked` differs | `system_edit` | the wording changed |
| messages: the previous turn's blocks are not a prefix of this turn's | `history_edit` (or `compaction_rewrite` with a compaction event) | earlier messages were rewritten, not appended to. A new conversation is not an edit: a request after a single-message request, or a single message in a session with no conversation id, is judged by what the cache read. An earlier point of its own conversation (a rewind, a record delivered late) is judged by its own read. Any other request with another first message is an edit: a sliding window, a summary, and also another conversation's turn when that conversation's previous turn is not remembered ([ALGORITHM.md](ALGORITHM.md), 2.2, 2.4 and Known limits) |
| tool results: an earlier one differs or is gone | `tool_result_mutation` (or `compaction_rewrite`) | a tool's output was re-rendered or removed after it was sent |

A short or predictable block (a four-word user message, a boilerplate system line) would be guessable from a bare hash, so with a per-install key (`PREFIXWISE_HMAC_KEY`) every hash is a keyed hash (HMAC) instead. The ledger stores the verdict, the role and index of the first changed block, counts and prices; no hash leaves the process, and exports never include them.


**The why behind the cause.** Where the evidence allows, a miss also gets a detail, for the ways agents break the cache in practice (from Claude Code, Codex, opencode and LiteLLM issue reports in 2026). Each is claimed only from facts in hand: the request bodies, the provider's usage, what this proxy saw in flight.

| Detail | Under | What happened | What to do |
|---|---|---|---|
| `ttl_shortened` | `ttl_expired` | Every breakpoint asked for a 1-hour cache; Anthropic's usage shows the write was kept for 5 minutes, and this request was sent more than 5 minutes after that one was sent | Check what downgrades the TTL (client version, settings, gateway) |
| `lookback_exceeded` | `breakpoint_misplaced` | Prompt provably unchanged, sent within 5 minutes of the previous request being sent, but the previous write is 22+ positions back (Anthropic checks 20; a run of tool calls or results is one) | Add a breakpoint at the start of each turn |
| `markers_ignored` | any miss | `cache_control` on the last block, prompt of 8,192+ tokens, yet nothing written or read | Check that no gateway strips the markers, and that the endpoint caches |
| `sent_before_cache_written` | first request | Sent within a second of another request (same model, key, tools, system) still waiting for its response | Stagger parallel requests (subagents, fan-outs) or warm the prefix first |
| `volatile_prefix_at_start` | first request | Another session (a restart, or another user of the same prompt) sent a request, since answered, less than 5 minutes earlier with the same model, key and tools and a system prompt that differs only in a date, time or id (a timestamp set at session start, a per-user id): it recomputed a prefix it could have shared. Says which kind differed. Any provider | Move the per-session value out of the system prompt to the end of the prompt; a timestamp can also be set once per day |
| `shared_prefix_not_reused` | first request | Anthropic: another session's request, sent less than 5 minutes earlier, wrote an entry for the same model, key, tools and system prompt, within reach of a breakpoint here, yet little was read | Check cache keys, TTLs and breakpoint placement between the two |
| `thinking_stripped` | `history_edit` | On a model that keeps earlier thinking (Opus 4.5+, Sonnet 4.6+, Haiku 5.5, Fable, Mythos), the only change is removed thinking blocks | Keep thinking blocks in history (client or gateway setting) |
| `cache_key_changed` | routing, expiry | OpenAI `prompt_cache_key` changed between turns | Keep one key per conversation |
| `host_restored` | `none` (a hit) | Behind one self-hosted engine with `--kv-events`: blocks of the previous request were evicted from the GPU, yet this request read them (vLLM CPU offload, LMCache, SGLang HiCache restored them without recomputing) | A hit that cost a restore: the GPU cache alone is too small for the session; size it, or keep the offload tier |
| `session_header_dropped` | `evicted` | SGLang with `--enable-session-radix-cache` (from `/server_info`): the client sent `x-session-id` but no body `session_id`, and SGLang reads the session from the body only (sglang#47763), so this conversation's KV was held by no session and was evicted first. Live, SGLang 0.5.23 after a flood: 4,000 of 4,012 cached with a body `session_id`, 3 without ([record](../experiments/e_route/runs/2026-11-10-colab-l4-sglang-session-header.md)) | Send the id as a body `session_id` too: it passes sgl-router, which forwards only allowlisted headers. SGLang PR #45620 would read the header; not merged |
| `whitespace_only` | `system_edit`, `volatile_system`, `tool_catalog_change`, `history_edit`, `compaction_rewrite`, `tool_result_mutation` | Everything that changed in the request, in any part of the prompt, is the same once the whitespace inside its strings is removed (Unicode whitespace: spaces, tabs, line breaks, CRLF), and no prompt parameter changed. A real change anywhere else in the request means no detail. Typical cases: a JSON document carried as a string re-indented, a trailing newline added, tabs for spaces, a re-indented system prompt. Joining or splitting words counts as whitespace too, and a key-order change inside the same block is ignored along with it (that is a serializer too). The cause stays what the change is, and so does whether it counts as waste: the model saw other bytes, so the cache missed from there. Needs an edge and a collector from after 0.13.0; the Claude Code importer says it of a logged system prompt, the Codex importer of a tool list, judged only on what those logs record | Keep the formatting stable: send each text exactly as first sent (the same indentation, line endings and trailing newline), or make the formatter or serializer that writes it produce the same output every time |
| `provider_switched` | `model_switch` | The same model id was answered by another model than on the turn compared (the response's model, or Gemini's `modelVersion`): the provider or a gateway switched it (a deprecated id re-routed, a router's pick), not the request. Each model has its own cache; expected, not waste. Not claimed when either response names no model, or on a hit. |
| `output_rerendered` | `none` (a hit) | Behind a self-hosted engine (vLLM, SGLang): the read covered the previous prompt and stopped there, so none of the previous turn's output (160+ tokens) was reused, although the earlier messages are unchanged. The chat template renders history differently from how it was generated (Qwen3 drops reasoning), or the client did not resend it. Live: on a DeepSeek-R1 distill, all 25 turns (the previous answer 57% of prompt tokens); on Qwen3, the output was recomputed on 47 of 50 turns (25-36%) and the detail, added after that run, would have named 29; on Qwen2.5, whose template keeps history as generated, none ([Qwen3](../experiments/e_template/runs/2026-11-09-colab-l4-rerun.md), [three templates](../experiments/e_template/runs/2026-11-09-colab-l4-models.md)) | The template's cost, not the client's: choose a model whose template keeps history as generated, or budget for it |

Each detail is claimed only when all of its conditions hold; otherwise there is none. `prefixwise report` lists them under each cause; `/api/v1/breakdown?by=detail` and `?detail=` slice by them.

### How a breakpoint finds an earlier entry (`lookback_exceeded`)

A `cache_control` marker (a breakpoint) does two things. It **writes**: it saves an entry for the prompt up to that block. It **reads**: it looks backward from its own block, at most 20 blocks, for an entry that an *earlier request* saved and that matches the start of this prompt. It cannot read an entry written by another marker in the same request, and it does not search further back than 20.

Turn 1 has 10 blocks, with a marker on block 10, so an entry for blocks 1-10 is saved. Turn 2 adds 100 blocks (110 in all):

- **Only a marker on the last block (110):** it looks back to block 90 and finds nothing. Blocks 1-10 are identical, but they are paid in full again.
- **One more marker at block 25** (15 blocks after the previous request ended): it looks back to block 5, reaches the entry at 10 and reads blocks 1-10 from the cache. The marker on block 110 saves a new entry for turn 3.

Blocks 11-110 are new in turn 2 and cost full price either way; the extra marker only keeps the already-cached part from being paid for twice. One marker within 20 blocks of the previous entry is enough, whether the turn added 30 blocks or 300, because the distance that matters is from the old entry, not from the new end. Fifteen leaves a margin under 20. A turn that adds fewer than about 20 blocks needs nothing extra: the marker on the last block already reaches the previous entry. A request takes at most 4 markers, and this one uses about three (after tools and system, near the previous end, on the last block).

The example counts plain blocks. Prefixwise counts positions, where a run of tool calls or results is one, and flags `lookback_exceeded` at 22+ positions (see the table above). `--fix auto_breakpoints` places this marker for a client that has none (on the previous user turn once the history has grown past the lookback).

### The six fixes at a glance

Every fix does one thing: each request starts byte for byte like the one before it, so a turn only adds to the end. The snippets are illustrations of what two consecutive requests carried, not Prefixwise output; `prefixwise report` names the cause for your own traffic.

**1. Tools in a different order** (`tool_reserialize`)

Symptom: the same tools reach the provider in another order or format, so the cache stops matching at the first tool.

```bash
# turn 1 tools: search, read_file, write_file
# turn 2 tools: read_file, search, write_file     # same tools, new order: miss
```

Fix: sort the tools by name (and build `required` and enum lists from sorted lists) once per session, and send them in that order every turn. Without a code change: `prefixwise serve --fix canonical_tools`.

**2. Volatile values: a date, time or id in the system prompt** (`volatile_system`)

Symptom: something in the system prompt changes on every request.

```bash
# turn 1 system: "You are a coding agent. Time: 10:01:07"
# turn 2 system: "You are a coding agent. Time: 10:01:42"   # first bytes differ: miss
```

Fix: keep the system prompt constant and put the value at the end, in the latest user message. Request ids belong in request metadata or headers, not in the prompt.

**3. Earlier messages changed: reminders, windows, summaries** (`history_edit`)

Symptom: the code adds extra context for one turn (a reminder, retrieved documents, a state snapshot, the time), trims old messages, or summarises them, so the saved history is no longer a prefix of the next request.

```bash
# turn 5 sends: m1 m2 m3 m4 [REMINDER] m5
# turn 6 sends: m1 m2 m3 m4 m5 m6                  # reminder gone: match stops at m4
```

Fix: only append. Save what you send (and the model's reply, exactly as it came back) into the history and resend it unchanged; if the note must be said again, add a new copy at the end. Do not slide a window over the history. Summarise rarely (at a size limit or the end of a task) and send `X-Prefixwise-Compaction-Event: 1` on the next request so it counts as planned.

**4. The same tool result, rendered differently** (`tool_result_mutation`)

Symptom: an earlier tool result comes back with different text on a later turn.

```bash
# turn 3 result: "build finished 2 min ago"
# turn 4 result: "build finished 3 min ago"       # same result, new text: miss
```

Fix: render each tool result once, when it arrives, store that exact block, and resend it unchanged every turn.

**5. Cache markers in the wrong place** (`breakpoint_misplaced`)

Symptom: the marker is missing, sits after something that changes, or was left on the system prompt while the conversation grew, so the growing history is paid for in full each turn.

```bash
# turn 1: [system*] [m1]                           # * = cache_control marker
# turn 5: [system*] [m1] [m2] [m3] [m4] [m5]       # only the system prompt is cached
```

Fix: put a marker on the last block of every request, so each turn reads everything before it. Set `cache_control={"type": "ephemeral"}` at the top level of `messages.create` (the API marks the last block for you), or use `prefixwise serve --fix auto_breakpoints`. When a turn adds more than about 20 blocks, a marker on the last block cannot reach the previous entry, so add one about 15 blocks after where the previous request ended (see the lookback section above). A request takes at most 4 markers.

**6. Parallel requests sent before the first is saved** (`sent_before_cache_written`)

Symptom: requests that share a prefix go out together, before the first one has written the cache, so each pays to write the same prefix.

```bash
# t=0.0s  worker A sends [tools][system][task A]   # no entry exists yet
# t=0.0s  worker B sends [tools][system][task B]   # B cannot read what A has not written
```

Fix: send one request first and start the rest once its response begins streaming, or warm the shared prefix once with `max_tokens=0` before the fan-out. Keep the same number of workers. This is about requests sent together, not about retries: for a retry that replays an identical request within seconds, check the retry logic instead.

## Reference

**CLI**

| Command | |
|---|---|
| `prefixwise serve [--upstream URL] [--mock] [--optimize] [--fix canonical_tools\|auto_breakpoints\|cache_key] [--engine vllm\|sglang\|none] [--kv-events ENDPOINT\|auto] [--full-attention] [--collector URL] [--sink URL] [--pass-header NAME] [--prices FILE] [--allow-unauthenticated] [--otel] [--host H] [--port P] [--ledger FILE]` | Run the proxy. `--allow-unauthenticated` lets it listen beyond localhost with `PREFIXWISE_API_KEY` set and no `PREFIXWISE_AUTH_TOKEN`, which it otherwise refuses: anyone who reaches the port can spend the key. `--engine`/`--kv-events`/`--full-attention`: see Self-hosted engines (detected from `--upstream` when not given; `none` for a router or a hosted API). `--collector`, `--sink`: [docs/ARCHITECTURE.md](ARCHITECTURE.md). Ledger defaults to `./prefixwise.db`. `--optimize` applies every proven fix; `--fix` applies one by name, opt-in and reversible (see below). |
| `prefixwise run [--mock] [--optimize] [--fix NAME] [--engine vllm\|sglang\|none] [--full-attention] [--ledger FILE] [--port P] [--otel] -- <agent>` | Run an agent through Prefixwise and report on that run when it exits. A vLLM or SGLang behind the agent's base URL is detected (its KV events too); `--engine` says it explicitly. |
| `prefixwise check [--fail-on CAUSES] [--strict] [--allow FILE] [--allow-empty] [--baseline FILE] [--json] [--json-file FILE] [--first-turn-delay S] -- <command>` / `check --bodies FILE...` | CI gate: run the agent's scenarios through a local mock and exit 2 on a cache regression that is a code bug (tool order, a timestamp in the system prompt, a dropped breakpoint, a mutated tool result). `prefixwise export --baseline` writes the production baseline for its monthly projection. |
| `prefixwise demo [--step] [--live] [--provider anthropic\|openai] [--keep DIR]` | A scripted agent breaks the cache three ways against a built-in mock (no key, no network), each miss is named and priced, and the agent runs again fixed. `--step` waits for Enter between acts; `--live` uses your API key and real calls. |
| `prefixwise import claude-code\|codex\|gateway [--path P] [--since 7d] [--ledger FILE]` | Read logs already on disk (Claude Code, Codex, or a gateway's JSON Lines request log) into their own ledger, `prefixwise-<source>.db`, and report. No proxy, no key. |
| `prefixwise collect [--host H] [--port P] [--ledger FILE] [--log URL] [--partitions SPEC] [--sink URL] [--prices FILE] [--allow-unauthenticated]` | One ledger for several edges: proxies started with `--collector URL`, and `wrap` or LiteLLM with `PREFIXWISE_COLLECTOR`. `--log` also reads a Redis record log, and `--partitions` names the ones this collector owns ([specs/hyperscale.md](specs/hyperscale.md)). `--allow-unauthenticated` lets it listen beyond localhost with no `PREFIXWISE_AUTH_TOKEN`: anyone who reaches the port can write records. |
| `prefixwise prices [--json]` | The dated price table behind dollar costs, and where each rate came from. |
| `prefixwise prune --older-than 30d` | Delete ledger entries older than that (retention). Add `--include-undated` to also drop rows written before 0.3.1. |
| `prefixwise export [--format jsonl\|csv] [--since 7d] [--where session=s1] [--baseline]` | Every ledger row (facts, never prompt text) for a spreadsheet, notebook or warehouse. |
| `prefixwise fixes [--json]` | The fixes that would save the most, ranked by the avoidable tokens your own ledger attributes to each cause. |
| `prefixwise report [--by cause\|session_id\|agent_id\|model\|provider\|task_id] [--session ID\|latest] [--compare TASK TASK] [--share] [--json]` | Totals and a breakdown, most avoidable first. `--compare`: two tasks side by side (requests, prompt tokens, share from cache, output tokens, avoidable tokens, cost, outcome) with the change from the first to the second; cost only for a task whose every request is priced. `--session`: one session turn by turn: prompt and cached tokens, hit rate, the cause and detail, the block where the prompt first changed, as role[position in the whole prompt: tools, then system, then the conversation] (`tools[0]`, `messages[9]`), the request's cost, avoidable tokens and dollars. Hashes and counts only. |
| `prefixwise task ID --success\|--failure` | Record a task outcome (safe while the proxy runs). |
| `prefixwise request REQUEST_ID [--json]` | One request's ledger entry (from `X-Prefixwise-Request-Id`). |
| `prefixwise explain A.json B.json` / `explain SESSION.jsonl [--json] [--fail-on-waste] [--diff]` | Offline diagnosis of saved request bodies, or `{"request": ..., "usage": ..., "session_id": ..., "gap_seconds": ...}` records. |

**HTTP endpoints:** `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages` (streaming supported on all three; the same paths without `/v1` also work, and query strings are forwarded). When the upstream is theirs, Gemini's `generateContent`, Google Cloud's `rawPredict` and Azure's paths are recorded too (above: Gemini, Azure, and Google Cloud in the paragraph on wrapping the Vertex client). Any other path, such as `GET /v1/models` or `count_tokens`, passes through to the upstream unchanged and is not recorded. Also: `POST /tasks {"task_id", "success"}`, `GET /requests/<id>`, `GET /engine` (the KV-event stream's health), `GET /ledger`, `GET /metrics` (Prometheus), `GET /health`, and the `/api/v1` API ([docs/API.md](API.md)).

**Request headers** (all optional; stripped before forwarding):

| Header | Effect |
|---|---|
| `X-Prefixwise-Session-Id` | Groups turns into a session (also: `session_id` body field; Claude Code's `X-Claude-Code-Session-Id`, or the `session_id` inside the JSON Claude Code sends as `metadata.user_id`, whose device and account ids are never kept; the client's own `x-session-id`; or an end-user id: a plain Anthropic `metadata.user_id`, OpenAI `user`). Without any of them, all traffic is one session. A gateway that knows its own conversation or customer key can send it here. A client's `x-session-id` is forwarded unchanged, since routers with session affinity route on it; Prefixwise never sends one of its own. |
| `X-Prefixwise-Task-Id` | Joins the request to a task for tokens per successful task (also: `task_id` body field). |
| `X-Prefixwise-Agent-Id` | Labels the agent or prompt version, for `report --by agent_id`. |
| `X-Prefixwise-Compaction-Event: 1` | This turn follows a context compaction. |
| `X-Prefixwise-Fork-Of: <session>` | This session was forked from another. |
| `X-Prefixwise-Cache-Ttl: <seconds>` | The cache lifetime, when known. |

**Response headers:** `X-Prefixwise-Request-Id` always; `X-Prefixwise-Cause`, `X-Prefixwise-Legit`, `X-Prefixwise-Avoidable-Tokens` on non-streaming responses; `X-Prefixwise-Fixes` when a fix rewrote the request. Streamed requests are classified when the stream ends: read them from `GET /requests/<id>`.

**Environment** (the proxy; the middleware's own variables are in [docs/VLLM.md](VLLM.md)): `PREFIXWISE_UPSTREAM_URL`, `PREFIXWISE_API_KEY` (overrides client auth; `x-api-key` for Anthropic, `api-key` to an Azure host; never sent to Google Cloud), `PREFIXWISE_LEDGER_PATH`, `PREFIXWISE_HMAC_KEY` (any long random string: every hash and digest of prompt content is keyed with it, so a short message cannot be guessed from one; read by every edge: `serve`, `run`, the vLLM middleware, `prefixwise.wrap` and the LiteLLM callback), `PREFIXWISE_MAX_SESSIONS` (default 10,000), `PREFIXWISE_FIXES` (e.g. `canonical_tools`, or `optimize` for every proven fix), `PREFIXWISE_AUTH_TOKEN` (require `X-Prefixwise-Token`), `PREFIXWISE_MAX_BODY_BYTES`, `PREFIXWISE_PRICES` (your own rates file), `PREFIXWISE_AZURE_DEPLOYMENTS` (each Azure deployment's zone, which sets its price: `my-gpt=eu,*=global`; see Azure above), `PREFIXWISE_PASS_HEADERS` (more request headers to pass upstream, comma-separated: a router's own session header; the routing keys of sgl-router, SGLang Model Gateway, Dynamo, vLLM and SGLang pass already), `PREFIXWISE_CLIENT_TIMEOUT` (default 120 s), `PREFIXWISE_DRAIN_SECONDS` (default 8), `PORT`.

Less often needed: `PREFIXWISE_HOST` (the address `serve` and `collect` listen on; default `127.0.0.1`), `PREFIXWISE_MOCK_UPSTREAM=1` (answer with synthetic responses even when an upstream is set, as `--mock` does), `PREFIXWISE_FORWARD_SESSION_ID=1` (leave a body `session_id` in the forwarded request for a gateway that reads it; by default it is removed for every upstream but OpenRouter, since most APIs reject unknown fields), `PREFIXWISE_LANE_THREADS` (how many interleaved conversations are remembered per session and model; default 64, each costing about 0.75 kB per message of its latest turn) and `PREFIXWISE_LANE_BLOCKS` (the most blocks those remembered turns hold between them; default 16,000, about 12 MB; the 8 most recent conversations are kept whatever their size), `PREFIXWISE_THREADS`, `PREFIXWISE_THREAD_BYTES` and `PREFIXWISE_THREAD_SECONDS` (how many Anthropic message threads an edge holds in memory, so a continue request can be judged as its conversation, the most bytes of their conversations' JSON between them, and how long after its last use a thread is dropped; default 256 threads, 256 MB and one hour, the least recently used dropped first), and `PREFIXWISE_ASGI_WORKERS` (threads the vLLM middleware classifies and writes on; default 32). With a Redis record log between edges and collectors: `PREFIXWISE_LOG` (its `redis://` URL for `collect`; an edge is pointed at the log with `PREFIXWISE_COLLECTOR`, and the vLLM middleware reads `PREFIXWISE_LOG` too), `PREFIXWISE_LOG_PARTITIONS` (default 16; edges and collectors must agree), `PREFIXWISE_LOG_MAXLEN` (records kept per partition; default 1,000,000), `PREFIXWISE_LOG_REPLAY_SECONDS` (how far back a starting collector reads the log to rebuild its conversations; default 24 hours) and `PREFIXWISE_LOG_SKIP_VERSION_CHECK=1` (skip the check for Redis 7.0 or later, for a compatible server that reports an older version). `prefixwise run` and `prefixwise check` set `PREFIXWISE_URL` (the proxy's address) for the command they start, and `check` sets `PREFIXWISE_CHECK=1`; the bundled pytest plugin does nothing unless both are set.

**Dollar costs.** Each request is priced from the provider's own usage breakdown (uncached input, cache reads, cache writes by TTL, output), using a dated price table: `prefixwise prices` shows it. *Avoidable cost* is the avoidable tokens times (the rate the request paid for its uncached prompt tokens − the cache-read price): on a miss those tokens are usually written to the cache again, at the cache-write rate (Anthropic: 1.25x input for 5 minutes, 2x for 1 hour), and a hit would have read them. `prefixwise report` also says, per Anthropic model, whether the 1-hour cache would have paid on your traffic. A model with no rates shows `-`. Two cases are priced at a listed model's rate, and `prefixwise report` names them when the request's model is the one approximated ("priced at a related model's rate: X as Y"): a Claude id newer than the table is priced at the nearest version of its family (on an Azure deployment declared with a model of that family at that version or newer, the declared model is priced instead, and the report does not name it: see Azure above), and an OpenAI dated snapshot (`gpt-5.6-terra-2026-10-15`) at its alias's rate. An Anthropic dated id (`claude-haiku-4-5-20251001`) is the model itself. The model that answered is the one priced, never the one that was asked for, so a request a gateway routed to a model outside the table has no cost. On Amazon Bedrock the endpoint the model id names sets the price too (an application inference profile or a prompt router names none, and is priced at the global rate): for Claude 4.5 and later, a regional or geographic endpoint costs 1.1x the global one and GovCloud 1.2x, and Google Cloud's `claude-...@date` ids are priced as their model. On Google Cloud the location the request was sent to sets the price, since no model id names it (`prefixwise.wrap` reads it from the Vertex client's region, the proxy from the URL, the LiteLLM callback, for a Gemini call, from the URL LiteLLM called): for Claude 4.5 and later, a multi-region (`us`, `eu`) or a region (`us-east5`) costs 1.1x `global`; a call whose location is not known (an import, Claude through the LiteLLM callback, a Gemini call LiteLLM sent to an `api_base` whose path names no location) is priced at the global rate. On Azure the zone a deployment is declared in (`PREFIXWISE_AZURE_DEPLOYMENTS`) sets the price, since no request or response says it: a Data Zone costs 1.1x Global in `us` for GPT-6, 6.1, 6.2 and GPT-5.6 and for Claude 4.6 and later hosted on Azure, 1.2x in `eu` for GPT-6, 6.1 and 6.2 and in `apac` for GPT-6 Astra, GPT-6.2 Astra and GPT-6.2 Sol, and 1.1x in `eu` for GPT-5.6; a zone a model has no factor for, and an undeclared deployment, are priced at the model's own rate. A response that reports no usage has no cost either, and the report says so. Stored costs are kept as computed when recorded: a request priced before its model had its own row keeps that cost, and the report says how many there are. To add other models or your negotiated rates, write a JSON file in the same format (`prefixwise prices --json` prints one) and set `PREFIXWISE_PRICES=/path/prices.json`. Your entries override the built-in ones. `prefixwise report` and `prefixwise fixes` then show dollars, and say how many requests were priced.

**Fixes the proxy can apply.** `canonical_tools` sorts tools by name and sorts each tool's keys before forwarding, so a tool list that drifts between turns (plugin reload, dict rebuild) stops breaking the cache. It is off by default; with it off, requests pass through unchanged. `--optimize` (also `PREFIXWISE_OPTIMIZE=1` for the vLLM middleware) turns on every proven fix at once, so a new one joins without a flag change. `auto_breakpoints` (Anthropic) adds `cache_control` markers to a request that has none, at the end of tools and system, on the last message, and on the previous user turn when the history has grown past Anthropic's 20-block lookback, only once the same prefix was seen within the cache window, so a one-shot request never pays for a write nobody reads; a client's own markers are never touched, nothing is placed for a self-hosted engine, and a request the upstream rejects with the markers is resent as the client sent it. It changes the bill (a write costs 1.25x), so it had to show the writes pay before joining `--optimize`: in [E4](../experiments/e4/runs/2026-11-09-auto-breakpoints-live.md) on a client with no markers it realised 106.8% of the predicted savings and cut the prompt-side cost by 85.6%, surcharge included, with task success flat (Anthropic Haiku 5.5, multi-turn sessions). `prefixwise fixes` says whether the markers it placed have paid for themselves on your traffic. Prefixwise classifies the request the provider actually received. Fixes that would change what the model reads, like moving a timestamp out of the system prompt, are advice only: `prefixwise fixes` lists them. `canonical_tools` is **proven**: in [E4](../experiments/e4/runs/2026-11-06-live.md), turning it on realised 99.9% (Anthropic Haiku 5.5) and 97.5% (vLLM Qwen3-4B) of the savings Prefixwise predicted, with task success flat.

`cache_key` (OpenAI's own models, recommended) adds a `prompt_cache_key` to a request that has none: a hash of the conversation's session id (keyed with `PREFIXWISE_HMAC_KEY` when set; changing that secret changes every key, so each live conversation misses once, named `cache_key_changed`), the same on every turn, so the id itself never reaches OpenAI. What was measured (live, not yet an E4 run): without the key, OpenAI's Responses API read under half of the cached prefix (or reported no usage) on 93 of 132 turns replaying four real Claude Code conversations through LiteLLM on gpt-4.1-mini (5 of 116 on Chat Completions), and in a probe of one conversation on its own it read nothing on most turns even seconds apart; with the key, the prefix was read on 3 of 3 turns. Why: OpenAI documents that it routes a request to a cache machine by the start of its prompt, combined with this key when set; conversations that open alike (every conversation of a coding agent) can then crowd one machine, and the key keeps each conversation's requests together. The key goes only where a conversation id reaches the proxy (`X-Prefixwise-Session-Id`, a body `session_id`, Claude Code's `X-Claude-Code-Session-Id` or the `session_id` in its `metadata.user_id`, Codex's headers, `x-session-id`). With only an end-user id (OpenAI's `user`), no key is sent: one person's parallel conversations and subagents would share one key, pinned to one cache slot, which LiteLLM also declines to do. It is not sent to other models (another server may refuse the field), without any id, or over a key the client set (Codex sets its own), and an upstream that rejects the field gets the request without it. `--optimize` leaves it off until an E4 run measures the savings.

## Data and API

Every number Prefixwise shows is also data. Each request leaves a row of facts (verdict and its evidence, token breakdown, cost, latency, status; failed requests too), and every metric is defined once and served three ways: `prefixwise report`, the HTTP API at `/api/v1` (summary, breakdowns by cause, session, model, day..., request rows, fixes, prices, explain; [docs/API.md](API.md)), and `prefixwise export`. `GET /api/v1/metrics` lists every metric and what it means. Design: [docs/DATA.md](DATA.md).

**Prometheus and Grafana:** `GET /metrics` exports requests, tokens, avoidable tokens and dollars by provider, model and miss cause, plus Prefixwise's own latency and the KV-event stream's health. Import the Grafana dashboard ([`deploy/grafana/prefixwise.json`](../deploy/grafana/prefixwise.json)) and the alert rules (hit rate below 80%, avoidable share above 10%, failures, lost KV events: [`deploy/prometheus/prefixwise-rules.yml`](../deploy/prometheus/prefixwise-rules.yml)). Setup and queries: [docs/prometheus.md](prometheus.md).

**OpenTelemetry:** `PREFIXWISE_OTEL=1` (or `prefixwise serve --otel`) exports a span per request, following OpenTelemetry's GenAI semantic conventions (`chat {model}`, `gen_ai.usage.cache_read.input_tokens` and `cache_write.input_tokens`), with Prefixwise's verdict on it: `prefixwise.cache.cause`, `.detail`, `.avoidable_tokens`, `.avoidable_cost_usd`. Works the same from the proxy, `prefixwise.wrap` and the LiteLLM callback; a Gemini call through the proxy is a `generate_content {model}` span from `gcp.gemini` or `gcp.vertex_ai` ([Gemini](#gemini-the-gemini-api-and-vertex-ai)). Inside your app, spans go to the tracer provider your app sets up (Prefixwise never installs one there); `serve` and `run` export OTLP themselves, configured by the standard `OTEL_*` variables (`pip install 'prefixwise[otel]'`). Through the proxy, a `traceparent` header puts the span in the caller's trace and is passed on upstream. Already tracing your LLM calls? `PREFIXWISE_OTEL=cause` emits a separate span with only Prefixwise's attributes, so tokens are not counted twice. Details: [docs/opentelemetry.md](opentelemetry.md).

## Security

- **What it stores:** the ledger keeps fingerprints of prompt blocks (hashes), token counts, causes, and your session, task and agent labels. It never stores prompt text or API keys. The ledger file is created readable by its owner only. Set `PREFIXWISE_HMAC_KEY` so the hashes are keyed and a short, guessable block cannot be recovered from one.
- **Where it listens:** `127.0.0.1` by default. To listen beyond localhost (a team server, or Docker with a published port), set `PREFIXWISE_AUTH_TOKEN`; clients then send it as `X-Prefixwise-Token`, and every endpoint but `/health` requires it. With `PREFIXWISE_API_KEY` set and an upstream to forward to, the proxy refuses to listen beyond localhost without a token, because anyone who reached the port could spend your key. (With no upstream it is a mock: the key goes nowhere, and the banner warns that it is set but unused.) Publish Docker ports on `127.0.0.1` (`-p 127.0.0.1:8080:8080`).
- **Keys:** the client's own auth headers pass through to the upstream untouched and are never logged. `X-Prefixwise-*` headers are never forwarded.
- **Limits:** request bodies over 32 MiB (`PREFIXWISE_MAX_BODY_BYTES`) get a 413, and malformed requests get a 400 naming the field.

Found a vulnerability? See [SECURITY.md](../SECURITY.md).

## Self-hosted engines: vLLM, SGLang, LMCache

Inside vLLM itself, with no proxy: `vllm serve <model> ... --middleware prefixwise.PrefixwiseMiddleware` loads Prefixwise as ASGI middleware in vLLM's own API server (KV events found from the engine, with the `engines` extra installed; `PREFIXWISE_LEDGER`, `PREFIXWISE_ENGINE`, `PREFIXWISE_KV_EVENTS`, `PREFIXWISE_FIX`, `PREFIXWISE_FULL_ATTENTION`, `PREFIXWISE_COLLECTOR` to configure; [docs/VLLM.md](VLLM.md)).

Step-by-step guides, with what each verdict means and the live numbers: **[docs/VLLM.md](VLLM.md)** (vLLM, KV events, several caches), **[docs/LMCACHE.md](LMCACHE.md)** (vLLM with an offload tier: which hits LMCache rescued, which misses were the agent's), **[docs/SGLANG.md](SGLANG.md)** (SGLang, HiCache, data-parallel ranks).

Prefixwise reads the engine's `cached_tokens` like any provider's: start vLLM with `--enable-prompt-tokens-details`, SGLang with `--enable-cache-report`. It recognises the engine behind `--upstream` at startup (vLLM's `/version`, SGLang's `/server_info`) and, when the engine publishes KV events and the `engines` extra is installed (`pip install "prefixwise[engines]"`), subscribes to them (`--kv-events auto`); `--engine` and `--kv-events` are the explicit form, and `--engine none` says a URL is a router, not one engine:

```bash
prefixwise serve --upstream http://127.0.0.1:8000                    # detected: vLLM or SGLang, KV events if published
prefixwise serve --upstream http://127.0.0.1:8000 --engine vllm      # or --engine sglang, said explicitly
```

One engine means one cache and no routing, so a request whose prefix is unchanged but was not reused is named `evicted` (the engine ran out of GPU memory). That verdict is **inferred**, and the evidence says so: a chat template that renders history differently, or data-parallel routing, looks the same.

**What a chat template costs, model by model.** The same 30-turn harness (5 variants x 6 turns, KV events on) on four templates, Colab L4 ([Qwen3](../experiments/e_template/runs/2026-11-09-colab-l4-rerun.md), [the other three](../experiments/e_template/runs/2026-11-09-colab-l4-models.md)):

| model | template keeps history as generated? | reuse on the 25 later turns | previous answer prefilled again | Prefixwise |
|---|---|---|---|---|
| Qwen3-4B, vLLM 0.33 | no: drops `<think>` from earlier turns | prompt-only 23, full 2 (after truncated thinking) | 25% of prompt tokens | `none`; `output_rerendered` on 14 (the floor leaves short answers out) |
| Qwen3-4B, SGLang 0.5.23 | no | prompt-only 24, full 1 | 36% | `none`; `output_rerendered` on 15 |
| DeepSeek-R1-Distill-Qwen-1.5B, vLLM | no: drops everything up to `</think>` | prompt-only 25 | 57% (17,987 tokens) | `none` with `output_rerendered` on all 25, live |
| Qwen2.5-3B-Instruct, vLLM | yes | full 25 | 0 | `none`, no detail |
| Llama-3.2-3B-Instruct | yes (template alone: vLLM did not fit its 131k context on the L4) | full, by template | 0 | the date in its system header changes the prefix once a day |

"Not an eviction" (a prefix that changed although the request did not): 0 on every model, 108 requests judged. A truncated answer (no closing `</think>`) is kept whole as history by both reasoning templates and paid for on every later turn.

**vLLM: confirm it with KV events.** vLLM can tag the blocks each request uses with a session, so Prefixwise can check the block where the cache read stopped: removed means a confirmed eviction, still on the GPU means the prompt's tokens changed there:

```bash
pip install "prefixwise[engines]"     # pyzmq + msgspec; the core stays stdlib-only
vllm serve MODEL --enable-prefix-caching --enable-prompt-tokens-details \
  --kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557"}'
prefixwise serve --upstream http://127.0.0.1:8000 --engine vllm --kv-events tcp://127.0.0.1:5557
```

The verdict becomes `evicted` **confirmed** ("the engine removed N of this session's blocks"), or `unknown` with "not an eviction: the engine still holds this session's blocks" when the cause lies elsewhere. `GET /engine` shows the event stream's health.

How the join works ([`engines.py`](../src/prefixwise/engines.py)): the events name each stored and removed KV block by the engine's own block hash, tagged with the request's session. When a session's request is forwarded, Prefixwise freezes the block chain its previous request used; at the response it finds the block where the cache read stopped (`cached_tokens / block_size` into that chain) and asks the events what happened to it. Removed before the response: a confirmed eviction. Still resident: not an eviction. Events arrive on their own socket, so before any negative claim Prefixwise waits (up to 50 ms) until the event stream has caught up with the response time, follows the publisher's sequence numbers (a gap means a removal may have been missed, so nothing is claimed; a restart means an empty cache), and judges nothing for concurrent requests of one session. With several caches, the events also say which cache served each request, which is how a routing miss is confirmed: served by B while A, which served the previous turn, still held the very block this turn needed.

**Several caches (vLLM data-parallel ranks, or replicas behind a router): routing misses, confirmed.** Each rank and each replica has its own cache, so a session whose turns land on different ones misses although nothing changed. `--kv-events auto` subscribes to every data-parallel rank (from vLLM's `/kv_event_sources`); behind a router, list each replica's stream: `--kv-events tcp://replica-a:5557,tcp://replica-b:5557`. The events themselves show which cache served each request, so the router only has to pass the request body through: llm-d, production-stack, AIBrix and the current SGLang model gateway do; Dynamo and the older SGLang gateway copy do not ([details](ENGINES.md#several-kv-caches-vllm-data-parallel-ranks-replicas-behind-a-router)). A turn served by another cache while the previous one still held the very block it needed is a **confirmed** `routing_miss`; with several caches known, an eviction is never just inferred. How, and when nothing is claimed: [docs/ENGINES.md](ENGINES.md#several-kv-caches-vllm-data-parallel-ranks-replicas-behind-a-router). Live on two vLLM 0.33.0 replicas behind a router that never says which one it used (Colab L4): routing misses confirmed 5/5, and 5/5 hits with sticky routing, no false claim ([record](../experiments/e_route/runs/2026-11-08-colab-l4.md)).

**SGLang (0.5.20 or later): the same.** SGLang also writes a request's `session_id` on the blocks it stores, so Prefixwise rebuilds each session's chain from SGLang's events:

```bash
python -m sglang.launch_server --model-path MODEL --enable-cache-report \
  --kv-events-config '{"publisher": "zmq", "endpoint": "tcp://*:5557"}'
prefixwise serve --upstream http://127.0.0.1:30000 --engine sglang --kv-events tcp://127.0.0.1:5557 --full-attention
```

Live on SGLang 0.5.23 (Qwen3-4B, L4): evictions confirmed 5 of 5 ([record](../experiments/e_evict/runs/2026-11-07-colab-l4-sglang-events.md)).

`--full-attention` says the model has no sliding-window or Mamba layers (Qwen3, Llama, most dense models). SGLang frees those layers without an event, so without the flag a missing block still confirms an eviction, but Prefixwise never says "not an eviction". At startup Prefixwise reads SGLang's `/server_info` (with `PREFIXWISE_API_KEY` if SGLang has `--api-key`) and judges only when it is safe: SGLang 0.5.20 or later, events on, no `--enable-session-radix-cache`; otherwise it says why and keeps the inference. With several data-parallel ranks, `--kv-events auto` follows every rank (from `/server_info`), and with `--full-attention` a turn sent to another rank while the previous one still held the very block it needed is a confirmed `routing_miss`, as on vLLM (not with prefill/decode disaggregation, or ranks across several nodes). Memory: about 80 bytes per token in SGLang's GPU cache at its default `--page-size 1` (80 MB per million tokens; `--page-size 16` cuts it 16-fold).

**LMCache and HiCache need nothing extra.** A prefix restored from CPU memory counts as a hit (vLLM's `cached_tokens` includes tokens loaded from LMCache), so only prefixes lost from every tier are evictions; with `--kv-events` such a hit carries the detail `host_restored` (the GPU copy was evicted and the tier loaded it back), so rescued turns are one query apart from GPU hits: live 5/5 on LMCache 0.5.7 and on SGLang HiCache ([record](../experiments/e_evict/runs/2026-11-08-colab-l4-host-restored.md); [docs/LMCACHE.md](LMCACHE.md), [docs/SGLANG.md](SGLANG.md)). Why it works this way, the alternatives considered and the known limits (several replicas, lost events): [docs/ENGINES.md](ENGINES.md).


**What it looks like on real engines.** A session's prefix, after flooding the GPU's KV cache
with three times its capacity ([record](../experiments/e_evict/runs/2026-11-07-colab-l4.md)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/evict-dark.svg">
  <img alt="Prefix served from cache after a GPU flood: vLLM 0% (evicted, confirmed from KV events), vLLM + LMCache 98% (hit, restored from CPU), SGLang 0% (evicted, confirmed from KV events), SGLang + HiCache 99% (hit, restored from host memory)" src="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/evict-light.svg" width="720">
</picture>

| engine | prefix cached after the flood | correct cause | Prefixwise |
|---|---:|---|---|
| vLLM | 0 of 3,404 | evicted | `evicted` 5 of 5; with KV events, confirmed ("211 of the previous request's KV blocks removed") |
| vLLM + LMCache | 3,328 of 3,404 | none (restored from CPU) | `none` 5 of 5 |
| SGLang | 3 of 3,404 | evicted | `evicted` 5 of 5 (inferred); with KV events, confirmed ("3,382 of the previous request's KV blocks removed", [record](../experiments/e_evict/runs/2026-11-07-colab-l4-sglang-events.md)) |
| SGLang + HiCache | 3,382 of 3,404 | none (restored from host memory) | `none` 5 of 5 |

## Running in production

Measured by [`benchmarks/bench.py`](../benchmarks/README.md) (results in [`benchmarks/runs/`](../benchmarks/runs/)); rerun it on your own hardware.

- **Added latency** (version 0.12.1, [record](../benchmarks/runs/2026-11-14-vm.md)): about 3 ms per request at a 2k-token prompt, 8 ms at 30k, 22 ms at 120k, not streamed (p50; p95 under 33 ms); streamed requests cost about half, and streaming adds the same to time to first byte. A model call takes seconds, so this is well under 1%. The per-request work has grown since the 0.3.0 run (3 ms, 6 ms, 13 ms): three fingerprints per block, keyed hashes, the detail rules.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/overhead-dark.svg">
  <img alt="Latency Prefixwise adds per request: median 3.4 ms at 2k prompt tokens, 8.1 ms at 30k, 22.1 ms at 120k; p95 4.5, 12.8 and 32.6 ms" src="https://raw.githubusercontent.com/tejachavali/prefixwise/main/docs/figures/overhead-light.svg" width="720">
</picture>

  | prompt | added p50 | added p95 | added p99 |
  |---|---:|---:|---:|
  | 2k tokens | 3.4 ms | 4.5 ms | 7.2 ms |
  | 30k tokens | 8.1 ms | 12.8 ms | 29.0 ms |
  | 120k tokens | 22.1 ms | 32.6 ms | 107.1 ms |

  OpenAI request shape, not streamed; the cost grows with the prompt because each block is hashed.
- **Live, against real providers** (records: [Anthropic](../benchmarks/runs/2026-11-07-live-anthropic.md), [OpenAI](../benchmarks/runs/2026-11-07-live-openai.md)): 20 pairs each, direct vs. through the proxy, from Colab. Cache hit share identical both ways (Anthropic Haiku 5.5: 98.1% and 98.1%; OpenAI GPT-5.6 Luna: 97.9% and 97.9%), every request recorded. Median added latency +29 ms and +43 ms on ~1 s calls, which is within the network variance between two separate calls; the proxy's own cost is 3-6 ms.
- **Capacity:** one proxy process handles about 100 requests/s of agent-sized traffic on 4 CPUs before CPU-bound (185 requests/s on the 0.3.0 run, before the per-request work grew), with no errors up to 128 concurrent clients. An agent sends roughly one request every few seconds, so one process serves hundreds of agents at once. Session state lives in the process: to run several, route each session to the same instance (e.g. hash `X-Prefixwise-Session-Id`). Fleet-scale deployment (pods, ledgers, KV events): [docs/specs/hyperscale.md](specs/hyperscale.md).
- **Memory:** what bounds it, and what it was in practice. Conversation state lives where the collector runs (the proxy, or `prefixwise collect`); message threads and the block-hash cache live on the proxy. The bounds:
  - **Conversations:** up to `PREFIXWISE_MAX_SESSIONS` session-and-model pairs (default 10,000), each keeping up to `PREFIXWISE_LANE_THREADS` conversations (64) within `PREFIXWISE_LANE_BLOCKS` blocks (16,000, about 10 to 12 MB; the 8 most recent conversations are kept whatever their size). There is no budget across pairs, so the ceiling is the pairs held times what each holds: at the defaults, at least 10,000 × about 12 MB, over 100 GB, far more than a light workload uses. Lowering the two lane settings trades memory for telling interleaved conversations apart; lowering `PREFIXWISE_MAX_SESSIONS` means a session forgotten sooner has no previous turn to compare its next one with.
  - **Responses API turns:** up to `PREFIXWISE_MAX_SESSIONS` turns are kept by response id (so a later `previous_response_id` can be judged), with no block budget. A client that resends its whole input each turn stores a copy each time: one 300-turn conversation took about 42 MB here (measured in-process with tracemalloc). Turns that continue from an earlier response share its blocks and cost little.
  - **Anthropic message threads:** up to `PREFIXWISE_THREADS` threads (256) and `PREFIXWISE_THREAD_BYTES` of their conversations (256 MB), each dropped `PREFIXWISE_THREAD_SECONDS` after its last use (an hour).
  - **Block hashes:** a bounded cache, about 13 MB when full.
  - **Request ids** (`prefixwise collect` only, for records from edges): the last 200,000, about 34 MB.

  In practice, with light traffic: about 17 KB per tracked session on 0.12.1 (11 KB on 0.3.0), measured before the per-pair conversation budget and the thread memory were added. In a 5-minute soak on 0.12.1 (33,358 requests, 0 errors) RSS went 50 to 75 MB, and in a 15-minute soak on 0.3.0 (148,000 requests, 0 errors) 60 to 74 MB; Python-level memory is flat once the caches fill (tracemalloc: 16.2 MB at both 2,400 and 4,800 sessions), so the remainder is the allocator keeping freed request buffers.
- **It fails open.** If the ledger cannot be written (disk full, locked) or classification fails, the client still gets the upstream response, with `X-Prefixwise-Error: not recorded`; the proxy logs why to stderr. The same holds before the request is sent: a request Prefixwise cannot read is forwarded as it was received (its own body fields removed, nothing added) and recorded as a failure row (`not_recorded`). A stream the upstream cuts before the model finished is one failure row (`upstream_dropped`), and nothing is written into the stream after its last line; one that ends with an error event is a failure row with the upstream's error type; one that ends after the model finished, with or without its terminal event, is a response. Upstream errors (429, 500, ...) reach the client unchanged, with `retry-after`, `x-should-retry`, rate-limit headers and the provider's request id, so SDK retries behave as without the proxy. An unreachable or broken upstream is a 502.
- **Streams:** usage is recorded for streamed responses too. For OpenAI and vLLM the proxy adds `stream_options.include_usage` when the client did not, and strips the extra usage chunk before it reaches that client. Anthropic's `message_start` and `message_delta` usage are merged. A stream the client cancels is recorded as a failure (status 499, `client_disconnected`) with no verdict, and the session's history is left as it was, so the next turn is compared with the last complete one.
- **Timeouts:** a client connection idle for `PREFIXWISE_CLIENT_TIMEOUT` seconds (default 120) is closed, so idle or half-sent connections cannot pin threads. Upstream calls time out after 600 s (long generations stream for minutes).
- **Shutdown:** on SIGTERM (`docker stop`, systemd, Kubernetes) the proxy stops accepting connections, lets in-flight requests and streams finish for up to `PREFIXWISE_DRAIN_SECONDS` (default 8), then exits 0.
- **Ledger growth and retention:** about 450 bytes per request (a million requests is about 450 MB); `prefixwise report` takes about 2 s at a million rows. Delete old rows with `prefixwise prune --older-than 30d`, e.g. from a daily cron. Back it up while the proxy runs with `sqlite3 prefixwise.db ".backup backup.db"`.
- **Several proxies, one ledger:** run the control plane once, `prefixwise collect --port 8081` (set `PREFIXWISE_AUTH_TOKEN`), and start each proxy as an edge: `prefixwise serve --collector http://collector:8081` with `PREFIXWISE_COLLECTOR_TOKEN`. An edge hashes requests where they are and sends one small record per turn (hashes, positions and counts, never text) to the collector, which compares each turn with its conversation's previous one and writes the one ledger `prefixwise report` and `/api/v1` read. The collector holds the conversation state, so matching needs no session affinity at the ingress; for a conversation's turns to arrive in order, let them take the same edge (an edge sends in order; across edges a backed-up sender can deliver a turn late, which the collector then names `unknown` rather than mis-classifying), and keep the edges' clocks in sync (`PREFIXWISE_CLOCK_SKEW`, default 1 s, is the tolerance). The same two variables turn `prefixwise.wrap` and the LiteLLM callback into edges. The sender never delays a request: a collector that is down is retried, then records are dropped and counted (`/health`, `prefixwise_records_dropped_total`); the queue holds 10,000 records, about a minute of one busy edge's traffic, so an outage longer than that loses records, visibly. Scripts using `prefixwise.wrap` flush their last records at exit (`Recorder.close`). **Several collectors:** put a Redis Stream between them, `prefixwise collect --log redis://redis:6379/0 --partitions 0-7` (and `8-15` on another), with edges started as `PREFIXWISE_COLLECTOR=redis://redis:6379/0` (`pip install 'prefixwise[log]'`). Records are partitioned by session, so all of a conversation's turns reach the one collector that owns it, in the order they reached the log; a collector that restarts takes over what a dead predecessor left unfinished, replays the last day to find its state again, and writes no row twice and loses none (stop the old collector before the new one starts: `strategy: Recreate`). Needs Redis 7.0 or later. **Warehouse:** `--sink clickhouse://user:pass@host:8123/db.table` or `--sink file:///path/rows.jsonl` gives a copy of every row (`docs/DATA.md` has the table). Design: [docs/specs/hyperscale.md](specs/hyperscale.md).
- **Not built yet:** request logging (the proxy logs only errors; metrics: `GET /metrics`, traces: OpenTelemetry, above).

## Limits

- **Not verified yet:**
  - **OpenAI native agreement.** OpenAI's `prompt_cache_diagnostics` returned `unavailable` for every comparison on gpt-5.6, -luna and -sol. That held with turn delays of 1 s, 30 s and 120 s, and on a minimal standalone call with a completed baseline. OpenAI's dashboard shows 0 diagnosed responses. Prefixwise still classifies OpenAI traffic; only the cross-check against OpenAI's own verdict is missing.
  - **Causes E1 does not inject:** TTL expiry and tool-result mutation (eviction and routing misses are verified live, below).
  - **Real agent traffic at scale.** opencode and Claude Code have run through it ([compat](../experiments/compat/2026-11-07.md), [against vLLM](../experiments/e_template/runs/2026-11-09-colab-l4-rerun.md)); long sessions and many agents at once have not.
- **Self-hosted engines:** with `--engine`, an engine eviction is inferred from one cache and no routing; on vLLM and SGLang, `--kv-events` confirms it or rules it out. Validated live on vLLM 0.33 and SGLang 0.5.23 (Colab L4): evictions named 5/5, confirmed with KV events on both ([vLLM](../experiments/e_evict/runs/2026-11-07-colab-l4.md), [SGLang](../experiments/e_evict/runs/2026-11-07-colab-l4-sglang-events.md)), LMCache and HiCache restores counted as hits 5/5 ([record](../experiments/e_evict/runs/2026-11-07-colab-l4.md)). Token-level divergence measured live: 0 "not an eviction" in 108 requests (Qwen3-4B on vLLM and SGLang, a DeepSeek-R1 distill and Qwen2.5 on vLLM, opencode and Claude Code against vLLM); what the runs did show is the previous answer prefilled again every turn on reasoning templates (`output_rerendered`; [Qwen3](../experiments/e_template/runs/2026-11-09-colab-l4-rerun.md), [three templates](../experiments/e_template/runs/2026-11-09-colab-l4-models.md)). Several vLLM caches (ranks, replicas behind a router): routing misses confirmed from KV events, live 5/5 on two vLLM replicas ([record](../experiments/e_route/runs/2026-11-08-colab-l4.md)); data-parallel ranks inside one server (vLLM and SGLang, `--kv-events auto`) not yet run live.
- **Divergence is located per block, not per token.** An edit at the very end of a long system prompt is reported as `system_edit`, even if the provider could have reused everything before it (a design for locating it inside the block: [docs/specs/hyperscale.md](specs/hyperscale.md#21-chunk-sketches-designed-not-built)). In one live OpenAI call, appending three words to 2,100 tokens of instructions gave 0 cached tokens, which looks more like routing than the edit itself.
- One proxy process keeps session state in memory: run one instance per agent fleet, or send all of a session's turns to the same instance.
- OpenAI's default in-memory cache TTL is not a fixed number, so after a long gap a cold OpenAI cache is `unknown` unless you send `X-Prefixwise-Cache-Ttl`.
- **Dollar costs:** only models in the dated price table are priced (`prefixwise prices` lists them: Anthropic's current models from its pricing page as read on 2026-11-26, and Claude Opus 4 and Sonnet 4 as read on 2026-11-28, OpenAI's GPT-6 family and GPT-5.6 Luna, Terra and Sol from OpenAI's page as read on 2026-11-29, with its long-context rates above 272K input tokens; Sol's promotional price expires after 2026-11-30). Anything else shows `-` until you add rates with `PREFIXWISE_PRICES`, with the two approximations described under Dollar costs. OpenAI cache writes are priced at the 30-minute rate, and those its usage reports as written for 12 hours (the Responses API's `input_tokens_details.cache_write_tokens_details.ttl_12h_tokens`) at the 12-hour rate. Through LiteLLM's Messages API to the Responses API, LiteLLM 1.111 passes that split on (as `prompt_tokens_details.cache_creation_token_details`) and it is priced; LiteLLM 1.108 drops it, so there those writes are priced at the 30-minute rate. Claude behind an OpenAI-compatible gateway (OpenRouter) reports its cache writes as one count without their TTL: they are priced at the 5-minute rate, Anthropic's default, even when the request's markers asked for the 1-hour TTL (which is then underpriced), and so is a single write count on any price-file row with `cache_write_5m` but no `cache_write`. OpenRouter's own Claude ids (`anthropic/claude-haiku-5.5`) are priced at the row of that version (`claude-haiku-5-5`). A price-file row without `cache_write_12h` prices 12-hour writes at its `cache_write` rate, and a row whose `long_prompt` sets `cache_write` but not `cache_write_12h` takes the short tier's 12-hour rate for long prompts. Batch and fast-mode multipliers are not modelled; of data-residency prices, only Bedrock's regional and GovCloud endpoints, Google Cloud's multi-region and regional ones, and Azure's Data Zone deployments (as declared in `PREFIXWISE_AZURE_DEPLOYMENTS`) are; Azure's Regional, Flex, Priority, Batch and Provisioned prices are not.

## Working on Prefixwise

Agents and people working on this repo: read [`WORKLOG.md`](WORKLOG.md) first. It has the current goal, why, what to run, and what happens with each result. Run records under `experiments/*/runs/` and the CHANGELOG record outcomes.

The flowcharts are drawn by code: when the request flow or the classifier's order changes, update `docs/figures/make_architecture.py`, run it, look at the result, and commit the SVGs. CI fails if a committed figure differs from what its script draws, or if the decision flowchart leaves out a cause the classifier can return (`tests/test_figures.py`).

## Development

```bash
pip install -e ".[dev]"
python -m pytest tests -q                              # about 4,300 tests, 8 min
python experiments/e1_open/e1_open.py --mock           # harness smoke test
```

## Design notes

How it is built today (parts, request flow, how a cause is decided, data, rules): [docs/ARCHITECTURE.md](ARCHITECTURE.md).
The original research and architecture, kept as written: [docs/DESIGN.md](DESIGN.md).
Current designs: [docs/DATA.md](DATA.md) (data and metrics), [docs/API.md](API.md),
[docs/ENGINES.md](ENGINES.md) (vLLM and SGLang engine join).

## License

MIT. See LICENSE.
