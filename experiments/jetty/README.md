# Prefixwise on Jetty: real Claude Code runs, with and without the fixes

**Status: not yet run.** Nothing in this folder has been run against Jetty, and the image has not
been built. The kit is tested offline (`tests/test_jetty_benchmark.py`): the task, the checks, the
wrapper, the report collector on a synthetic Claude Code log, the runner against a fake Jetty and
local HTTP servers, and the analysis on fixture results. Every Jetty detail below comes from
Jetty's docs (pages under `https://jetty.io/docs/`, read 2026-12-01) and says which page; what the
docs do not say is marked **to confirm with Jetty**.

## What it measures, and why

[E4](../e4/README.md) showed, on replayed sessions, that the proxy's proven fixes save what
Prefixwise predicts. This kit asks the same question of a real agent doing real work: Claude Code
fixing failing tests in a small Python project, many times, on [Jetty](https://jetty.io), which runs
each attempt in a fresh sandbox and grades it.

The arms run the same task with the same runbook (`arms.json`):

- **A, baseline.** Claude Code as Jetty runs it, on the default snapshot. After the work, Prefixwise
  reads Claude Code's own session logs in the sandbox (`prefixwise import claude-code`) and writes
  `prefixwise report --json` and `prefixwise report --share` to `/app/results/prefixwise/`, which
  Jetty keeps with the run. No proxy.
- **A_observe, fixes off.** The benchmark image, Claude Code's traffic through `prefixwise run` with
  no fixes. Its proxy ledger sees whole requests, so it can name the causes the fixes address
  (`tool_reserialize`, `breakpoint_misplaced`), which the log import cannot (the log holds usage, not
  the prompt). That is E4's prediction, and the baseline for B.
- **B, fixes on.** The same image and proxy with `prefixwise run --optimize`, so `canonical_tools`
  and `auto_breakpoints` apply live. Against A_observe only the fixes differ.

Per arm, over N runs: the cache-read share of prompt tokens, the cost, the avoidable tokens and cost
with the top causes, whether the tests passed (and Jetty's overall verdict beside it), and **cost per
successful run**. Then, as E4 does, the predicted saving (what A_observe's fixes-off ledger puts on
the causes the fixes address) against the realised one (A_observe's cost minus B's). A against
A_observe is shown separately: what the image and the proxy cost on their own.

What to expect, before anyone runs it: Claude Code sets its own `cache_control` markers, and
`auto_breakpoints` never touches a request that has markers (`src/prefixwise/fixes.py`), so on
Claude Code that fix should do nothing. `canonical_tools` changes something only if Claude Code's tool
list changes order between requests. So B may well cost what A_observe costs, and the prediction may
be zero. That would be a real result: Claude Code on Jetty has little for these two fixes to save.
Arm A's avoidable cost, and its top causes, say what else could be saved and by whom.

## Is arm B possible on Jetty?

What the docs say:

- A run can use your own Docker image: pass `image` with an empty `snapshot` in the run's
  `init_params` ([sandboxes](https://jetty.io/docs/ai-workloads/sandboxes), "Running on your own Docker image").
- Jetty "installs or pins the agent CLI" while setting up every sandbox, and "If the CLI in the image
  is not the version Jetty pins, Jetty installs the pinned one" (sandboxes). The claude-code runtime
  "Runs `claude -p` with a fixed tool allowlist", and "Versions are pinned and bumped deliberately"
  ([runtime-configuration/claude-code](https://jetty.io/docs/ai-workloads/runtime-configuration/claude-code)).
- `agent_env` is a run parameter for "Non-secret knobs of the agent CLI", applied last, overriding
  the provider's own variables, and saved with the run's parameters
  ([secrets-and-environment-variables](https://jetty.io/docs/ai-workloads/secrets-and-environment-variables)).
- Sandboxes have outbound network access with no allow-list (sandboxes).
- "Bring your own agent" ([integrations/bring-your-own-agent](https://jetty.io/docs/integrations/bring-your-own-agent))
  is the Jetty plugin, skills and MCP server for driving Jetty *from* your agent. It does not run a
  different agent command in the sandbox, so it is no route to arm B.

So arm B has two routes. Neither is verified.

**Route 1 (arms `A_observe` and `B`): a custom image whose `claude` is a wrapper.** `image/Dockerfile`
follows Jetty's documented example and adds Prefixwise 0.13.0, pytest and `image/claude-wrapper.sh`,
installed as `/opt/prefixwise/bin/claude`, first on `PATH`. For a session (`-p`) the wrapper finds
the real CLI further down `PATH`, runs it under `prefixwise run` (`agent_env` sets
`PREFIXWISE_MODE` to `observe` or `optimize`), and after it exits runs the Prefixwise import itself.
If Jetty's reinstall of the pinned CLI goes to npm's bin, it lands after the wrapper on `PATH` and
does not replace it; how and where Jetty reinstalls is **to confirm with Jetty**, as is the question
that decides whether this route works at all: whether Jetty starts the agent as `claude` through the
image's `PATH`, or by an absolute path, or with a `PATH` of its own. The wrapper leaves evidence
either way (`prefixwise/wrapper.json`, and the proxy's own report), and `analyze.py` counts an
A_observe or B run only when the wrapper ran in that arm's mode and the proxy saw at least half the
requests the log shows. The wrapper never stops the agent: if Prefixwise is missing, or
`prefixwise run` exits without starting the CLI, the CLI runs plainly and `wrapper.json` says so.

**Route 2 (arm `B_hosted`): your own hosted proxy, chosen with `agent_env`.** Run
`prefixwise serve --optimize --upstream <the provider>` on a public HTTPS address you control, and
send `agent_env: {"ANTHROPIC_BASE_URL": "https://your-proxy"}` with the run. What it relies on is
documented (agent_env overrides the provider's variables, outbound network), and Jetty's own
`model_provider: vllm` is documented as any endpoint "that speaks the Anthropic Messages API"
(claude-code page), a second way to point at it. The costs: you host and secure the proxy (beyond
localhost it needs `PREFIXWISE_AUTH_TOKEN`, and clients then send `X-Prefixwise-Token`). The
claude-code page lists `ANTHROPIC_CUSTOM_HEADERS` as an `agent_env` knob, but `agent_env` is recorded
with the run, so a token must not go there; it would have to be a runbook `secrets:` entry, which
changes the runbook text for that arm, so its instruction would no longer match the other arms'. The
model key passes through your server, and the proxy's ledger is on your server: nothing in the run
shows the requests went through it, so `analyze.py` leaves B_hosted runs out unless you pass
`--trust-hosted`, and then marks them unverified.

The fallback, in all cases: arm A works with nothing but the default snapshot.

## The free plan (Jetty's "Scoop")

The free plan allows 12 runs a month, with no card ([pricing](https://jetty.io/pricing)). It
probably cannot use your own provider key (the pricing page: own keys "on every paid plan"; **to
confirm**). What the docs say about running without one
([runtime-configuration](https://jetty.io/docs/ai-workloads/runtime-configuration)): "Jetty uses an
OpenRouter compatible gateway by default"; the default provider is `openrouter`, with model ids
vendor-namespaced (`anthropic/claude-sonnet-5`); "Opus-class models are blocked on the free trial";
"Anything else in the OpenRouter model directory works too, with `model_provider: openrouter`". Trial
keys come from Jetty's own secret manager for a workspace with an active trial
(secrets-and-environment-variables), and are applied with no flag (machine-instructions).

So the kit's default is the free plan's: **`model_provider: openrouter`, `model:
anthropic/claude-haiku-5.5`** (in `RUNBOOK.md`'s frontmatter, and `--provider openrouter`). The
Haiku 5.5 slug is the one the Jetty skill's model list gives for OpenRouter; the docs' own table names
`anthropic/claude-sonnet-5` and `anthropic/claude-sonnet-4.6`, so whether the trial serves Haiku 5.5
is **to confirm** on the first run (if not: `--model anthropic/claude-sonnet-4.6`). With your own
Anthropic key instead: `--provider anthropic` (`claude-haiku-5-5`).

**The plan for 12 runs** (`run_benchmark.py --plan ...`): 10 runs, 2 spare.

1. `--plan free-smoke`: **1 run of A, on the default snapshot.** It needs no image and no wrapper:
   its last step and its `prefixwise-summary` check install Prefixwise with `uvx` or `pip`. One run
   answers most of what every later run depends on: whether deploy (with `runbook_evals_version: 2`)
   gives a verdict, whether the trial serves `anthropic/claude-haiku-5.5`, where the zip is
   extracted, where Claude Code's logs are and whether the checks still see them, which model id and
   usage fields the gateway returns and whether the aliases price them, the telemetry field names,
   the storage layout, whether `code_checks.json` comes back and where the `tests-pass` entry is, and
   whether checks have network. (Questions 3, 5 to 10 below.)
2. Build the image and make it public ("The image", below). Then `--plan observe-smoke --image <ref>`:
   **1 run of A_observe.** It answers what is left: does the free plan accept `image`, does Jetty pull
   it, does Jetty start the wrapper (`wrapper.json`), and does the proxy see the requests (questions 1,
   2, 4, 8).
3. If it did: `--plan free --image <ref>`: **4 A_observe + 4 B**, interleaved. This is the comparison
   that isolates the fixes (same image, same proxy, same gateway) and carries E4's prediction. It does
   not measure A against A_observe (the proxy's own cost); the two spare runs could start that.
4. If the wrapper did not run (Jetty bypassed it), A_observe and B are not possible by route 1, and no
   plan on this route can measure the fixes. `--plan free-baseline`: **5 runs of A** give Prefixwise's
   report on Claude Code as Jetty runs it, and keep the rest for after Jetty answers the questions.

`run` refuses `observe-smoke` and `free`, before sending anything, until `--image` names the image,
and says so.

**Does Prefixwise price traffic through an OpenRouter-compatible gateway correctly?** In part:

- **Model names.** The gateway's model id is dotted (`anthropic/claude-haiku-5.5`). Prefixwise 0.13.0's
  table has `claude-haiku-5-5` and does not match the dotted form, so on its own it would leave every
  request unpriced (tested). `pw_collect.py` and the wrapper therefore run Prefixwise with a price file
  of aliases (`price-aliases.json`: each dotted id gets its dashed row, unchanged), and requests are
  priced at Anthropic's list price. Which id the gateway writes into the response, and so into Claude
  Code's log, is **to confirm**; both spellings are covered.
- **Usage fields.** Prefixwise reads Anthropic's usage fields from Claude Code's log (cache reads,
  cache writes, and the 5-minute and 1-hour split). Whether the gateway passes all of them through is
  **to confirm**. If it does not report the write split, every write is priced as a 5-minute
  write (tested), which understates 1-hour writes (1.6 times the price on Haiku 5.5); if it reports no
  cache fields at all, the cache-read share reads as zero and the misses cannot be explained.
- **What is not modelled.** The gateway's own fees or credits, and its routing (OpenRouter can send a
  Claude model to Anthropic, Bedrock or Vertex, whose caches are separate; a miss caused by a route
  change shows as unexplained). On the trial, Jetty pays: the dollar figures are what the same tokens
  would cost at Anthropic's list price, not what you are billed.
- Jetty's own estimated cost is kept beside Prefixwise's in every run's record and in the table.

## The kit

| File | What it is |
|---|---|
| `RUNBOOK.md` | The task, in Jetty's runbook format: frontmatter, steps, code checks, checklist, report. One runbook for every arm, so the instruction is byte-identical; arms differ only in `init_params` |
| `task/ledgerlite/` | The project the agent fixes: a tiny personal-ledger library (5 modules, 23 tests, 14 failing as shipped, 8 bugs in 5 files). Original code, standard library only |
| `image/Dockerfile` | The sandbox image for arms A_observe, B and A_image |
| `image/claude-wrapper.sh` | The `claude` wrapper in the image |
| `image/pw_collect.py` | Finds Prefixwise and Claude Code's logs, imports, writes the reports; never fails its caller |
| `arms.json` | Each arm's `init_params`, and its role |
| `run_benchmark.py` | Read-only preflight, deploys the task, starts N runs per arm, polls, downloads results. Standard library only |
| `../../.github/workflows/jetty-image.yml` | A manual GitHub workflow that builds the image and pushes it to GHCR |
| `analyze.py` | Turns a results folder into the comparison table |

How the Prefixwise report gets written, so no number depends on the agent remembering:

1. **The runbook's last step** (all arms): the agent runs `pw_collect.py --writer agent-step`. Its
   own last few requests are not in the log yet, so this report is marked partial.
2. **The wrapper** (image arms): runs it again after the CLI exits, so the report covers the whole
   session, before Jetty collects `/app/results`.
3. **A Jetty check, `prefixwise-summary`** (all arms): Jetty runs checks after the agent exits, in the
   same sandbox ([agent-evaluations](https://jetty.io/docs/ai-workloads/agent-evaluations),
   [code-checks](https://jetty.io/docs/ai-workloads/agent-evaluations/code-checks)). Results are
   collected *before* checks run (sandboxes, "The life of a sandbox"), so a file it wrote would be
   lost; instead it prints one `PREFIXWISE_SUMMARY {...}` line, which Jetty keeps in
   `code_checks.json` (up to 16 KB of output per check). A check that times out is an `error`, which
   fails the verdict, so this one is bounded twice: the collector stops itself after 150 seconds and
   the command is wrapped in `timeout 200`, both inside the 300-second check timeout, and it exits 0
   either way. On the snapshot (arm A) it has to fetch Prefixwise with `uvx` or `pip`; without network
   in the check (**to confirm**) it prints the reason instead of numbers.

`analyze.py` takes the wrapper's report first, then the check's line, then the agent's own, and flags
a report that recorded errors.

**Passed** is the `tests-pass` check's own result: it copies the agent's `ledgerlite/` next to the
**original** tests from the attachment (Jetty restores attachments from its own copy before checks)
and runs `pytest` when the image has it, else `unittest`. Editing a test changes nothing. It is not a
security boundary: Jetty's checks run in the sandbox the agent had (code-checks), so an agent could
still tamper with the environment. Jetty's overall verdict is shown beside it: it also fails on any
other failed check or checklist item, which is not what this benchmark compares.

Where Claude Code keeps its logs in the sandbox: Prefixwise's importer reads
`~/.claude/projects/<project>/<session>.jsonl` by default (`src/prefixwise/importers.py`). Jetty keeps
"the agent CLI's log, session and transcript" in `/logs/agent` (sandboxes, "Where things are"), which
suggests the runtime may set `CLAUDE_CONFIG_DIR` there. **To confirm with Jetty.** `pw_collect.py`
looks in `$CLAUDE_CONFIG_DIR/projects`, `~/.claude/projects`, `/root/.claude/projects` and any
`projects` folder under `/logs/agent`, and imports each with an explicit `--path`. The command line
and output paths are tested on a synthetic log in the importer's own test format.

## Setup

1. **A Jetty workspace** (sign up at jetty.io). On the free plan, the trial's keys serve the runs
   (above). With a paid plan and your own key: put `ANTHROPIC_API_KEY` in Settings → Bring Your Own
   Key, use `--provider anthropic`, and make it a key in an Anthropic workspace with a spend limit:
   that limit is the only hard stop on model spend.
2. **A Jetty API token** in your local environment (Settings → API keys), never in a file in the repo:
   `read -rs JETTY_API_TOKEN && export JETTY_API_TOKEN`. The scripts read it from that variable only,
   never print or write it, and send it only to Jetty's API host: a redirect to another host (a
   presigned download, say) goes without it.

   **When a network proxy injects the key** (the real key is a network secret, added to requests to
   `flows-api.jetty.io` on the way out), the scripts only need a non-empty variable:
   `export JETTY_API_TOKEN=proxy-injected-placeholder`. They cannot know the real key, so they redact
   by pattern: anything shaped like `Bearer ...` or `mlc_...` is replaced in everything they print or
   save (errors, `manifest.json`, `run.json`, `trajectory.json`, downloaded result text). A token's own
   value is also replaced when it is at least 16 characters and not a placeholder, so a short value
   cannot mangle ordinary text.

## The image

Needed for arms A_observe, B and A_image, and it must exist, public, **before** any of their runs.
Nobody has built it yet. Whoever runs the benchmark builds and pushes it, under their own GitHub
account or organization, to `ghcr.io/<owner>/prefixwise-jetty:<tag>` (a version tag, not `latest`:
Jetty's advice). Either way:

- **On a machine with Docker**, logged in to GHCR (`docker login ghcr.io`, with a token that may write
  packages):
  ```bash
  docker build -t ghcr.io/<owner>/prefixwise-jetty:0.13.0-1 experiments/jetty/image
  docker push ghcr.io/<owner>/prefixwise-jetty:0.13.0-1
  ```
- **Or on GitHub Actions**: the manual workflow `.github/workflows/jetty-image.yml` ("Jetty benchmark
  image", Run workflow, with a tag) builds the same folder and pushes
  `ghcr.io/<repository owner>/prefixwise-jetty:<tag>` with the workflow's own token, and writes the
  pushed digest to the run's summary. It runs only from the default branch (where GitHub offers "Run
  workflow" anyway), so the image Jetty pulls is built from reviewed code. The base image and the
  Claude Code CLI inside are not pinned, so the tag does not pin the contents: `--image` also takes
  the digest, `ghcr.io/<owner>/prefixwise-jetty@sha256:...`, which does.

**Then make the package public.** A package's first push to GHCR is private, and Jetty pulls without
logging in ("Pullable without credentials", sandboxes): on GitHub, open the package (your profile or
organization, Packages, `prefixwise-jetty`), Package settings, Change visibility, Public. Check it
from a machine that is not logged in: `docker pull ghcr.io/<owner>/prefixwise-jetty:0.13.0-1`.

Give the reference to `run` with `--image` (or put it in `arms.json` in place of `REPLACE_ME`).
Whether a free workspace may use a custom image is **to confirm**. If Jetty tells you the Claude Code
version it pins, build with `--build-arg CLAUDE_CODE_VERSION=<it>` to skip the reinstall on every run.

## Run it

```bash
export JETTY_API_TOKEN=proxy-injected-placeholder   # or your real token (setup, step 2)

# 1. Read-only checks: the trial's runs left, whether the model is in Jetty's catalog, the task.
#    GETs only, never the workspace environment (it returns secrets).
python3 -I experiments/jetty/run_benchmark.py preflight --workspace <ws>

# 2. See every request first. Sends nothing, writes nothing.
python3 -I experiments/jetty/run_benchmark.py deploy --workspace <ws> --dry-run
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --plan free-smoke --dry-run

# 3. Create the task from RUNBOOK.md (once, and after any change to it); preflight shows it.
python3 -I experiments/jetty/run_benchmark.py deploy --workspace <ws>
python3 -I experiments/jetty/run_benchmark.py preflight --workspace <ws>

# 4. The first run: 1 x A on the default snapshot (no image needed). Then read its files and
#    settle the "to confirm" items.
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --plan free-smoke

# 5. Only once the image is built and public ("The image"): 1 x A_observe, then 4 + 4.
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --plan observe-smoke --image ghcr.io/<owner>/prefixwise-jetty:0.13.0-1
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --plan free --image ghcr.io/<owner>/prefixwise-jetty:0.13.0-1

# 6. The table, for each results folder.
python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date> --write
```

Any plan's values can be overridden: `--arms A,A_observe,B -n 4 --max-runs 12`, `--provider`,
`--model`. Results go to `experiments/jetty/runs/<date>/` (ignored by git): `manifest.json` (the plan,
every run's id and status), and per run `<arm>/<n>-<id>/` with `run.json` (status, verdict, Jetty's
telemetry and the field each value was read from, the result paths Jetty listed), `trajectory.json`,
and `files/` (`validation_report.json`, `code_checks.json`, `fixes.md`, `summary.md`,
`prefixwise/*`). Which files are downloaded is read from each path's own layout (what follows its
`results` segment, else the run's id), never from the workspace or task name; the storage layout is
**to confirm**, and the paths are kept in `run.json` either way. Run ids and paths from Jetty are
checked before they name a folder: anything that is not a plain id, or would leave the run's folder,
is skipped with a warning.

## Cost, caps, and how to stop

**Model cost, estimated, not measured.** Assume a run makes about 20 model requests, Claude Code's
prompt starts near 18k tokens (system prompt and tools; **to confirm** on the first run) and grows
to about 40k, so about 560k prompt tokens a run, about 88% read from cache, 65k written, and 8k
output tokens. At the list prices in Prefixwise's price table:

| Model | Typical run | Ten runs | Assumed ceiling per run | Bounded only by the 15-minute timeout |
|---|---|---|---|---|
| Haiku 5.5 (the default) | about $0.02 | about $0.20 | $2.25 | about $84 |
| Sonnet 5 | about $0.35 to $0.45 | about $4 | $9.00 | about $336 |

The assumed ceiling is 2M prompt tokens and 100k output tokens, all at the model's highest rate in
`src/prefixwise/prices.json` (read from it: Haiku 5.5's long-prompt 1-hour write, $1.00 a million, and
long-prompt output, $2.50). The last column is what the timeout alone allows if a request went out
every 3 seconds at 200k prompt tokens and 32k output (assumptions, not Jetty or Claude Code limits).
On the free plan the trial pays; Jetty's paid plan is $599 a month with unlimited runs (pricing).

**Caps, and what they do not bound.** `--max-runs` (default 8, or the plan's) bounds the runs started, failed and
unanswered launches included. `--max-usd` (default 25) bounds what the script commits to: `run`
refuses, before sending anything, a plan whose runs times the assumed ceiling is over it, and while it
runs it starts a run only if Jetty's reported cost for finished runs, plus the ceiling for each run not
finished and for the next one, stays under it. Neither stops a run in progress, and one run can cost
more than the ceiling. The hard stops are outside this kit: the provider key's spend limit (or, on the
free plan, the trial's), the runbook's `timeout_sec: 900`, and Jetty's monthly run quota.

**How to stop.**
- Ctrl-C: no new runs start. Runs already started keep going on Jetty; `fetch` collects them later.
- A launch whose answer was lost (a network error, a server error) may still have started. The
  script records it before sending, holds it at the ceiling, never relaunches it, and stops starting
  new runs. `fetch --run-dir <folder>` then lists the task's runs on Jetty that the folder does not
  know, and `fetch --adopt ARM:INDEX=ID` attaches one. Check that list before running again: a new
  `run` would start another run, not find the lost one.
- `python3 -I experiments/jetty/run_benchmark.py cancel --run-dir experiments/jetty/runs/<date>`
  asks Jetty to cancel the unfinished runs (an endpoint from Jetty's skill, not the docs pages:
  **to confirm** that it stops the sandbox, not only the record).
- Anything else: remove the model key from the workspace, or hit the provider's spend limit.

## Reading the results

`analyze.py` prints one column per arm, every run of the manifest counted:

- **runs: finished / running / failed to finish / missing**. Running: not finished when last polled
  (`fetch` collects it). Failed to finish: no verdict (`failed`, `cancelled`, a refused launch).
  Missing: a launch with no answer, or a finished run whose results were not downloaded. All but the
  finished count as not passed, with no cost, so cost per successful run becomes a lower bound.
- **passed (tests-pass) / finished**, and **Jetty's overall verdict** on the next row.
- **cache-read share of prompt tokens**: tokens read from cache over all prompt tokens, from
  Prefixwise's import of Claude Code's own log (the same method in every arm).
- **cost per run**: Prefixwise's priced total from the log (list prices, dated); Jetty's estimate
  when there is no Prefixwise report. The row above it counts the runs priced each way and says
  "mixed" when an arm has both.
- **avoidable tokens and cost, top causes**: what Prefixwise says could have been saved, and why.
- **cost per successful run**: every run's cost, failed ones included, over the runs that passed.

Then **the fixes** (A_observe to B, or `--baseline`/`--treatment`): predicted is what the baseline's
fixes-off proxy ledger puts on `tool_reserialize` and `breakpoint_misplaced`, per run, as in E4. With
no observe arm there is no prediction, and the table says so: the log import cannot see those causes.
Realised is the baseline's mean cost per run minus the treatment's. Unlike E4, that is a difference
between unpaired agent runs, not a paired cached-token difference: a difference inside the
min-to-max spread is noise. The table warns when the two arms differ in more than the fixes.
And **the proxy itself** (A to A_observe), when both ran: the image and the proxy, no fixes.

## Limits

- **Not yet run.** No number here is a result. The first runs will settle the "to confirm" items.
- **Small N, variable agents.** Ten runs show large effects only. Turn counts differ run to run.
- **Shared cache between runs.** Runs on the same provider account share its cache within the TTL,
  so a run can read a prefix another run wrote. Arms are interleaved so this hits them alike. If
  Claude Code's tools are not already in name order, B's sorted tools give it a different prefix, and
  B runs then share with B runs only.
- **The fixes may not apply to Claude Code** (see "What to expect"). A null result is a result.
- **The agent-step report is partial**, missing the session's last requests; the wrapper and the
  check are complete.
- **Jetty's telemetry fields and storage layout are not in the docs**; the runner searches for the
  fields, records where each value came from, and keeps the raw result paths.
- **Arm B depends on Jetty starting `claude` through the image's PATH** (route 1) or on hosting a
  proxy (route 2). Both are unverified.

## Questions for Jetty

1. How does the claude-code runtime start the CLI on a custom image: as `claude` through the image's
   `PATH` (from its `ENV`), by an absolute path, or with a `PATH` of its own?
2. Which Claude Code version is pinned now, how is it installed (npm global, the native installer,
   where to), and how is "the version in the image" detected? Is the install skipped when they match?
3. Where does Claude Code write its session logs in the sandbox: is `CLAUDE_CONFIG_DIR` set (to
   `/logs/agent`?), or `~/.claude/projects` for root? Are they still there when Jetty's checks run, or
   removed with the credential files?
4. Does an `ANTHROPIC_BASE_URL` in `agent_env` reach Claude Code and override Jetty's setting (with
   `anthropic`, and with `openrouter`)? Does the run's usage telemetry still record?
5. Which fields of the trajectory JSON hold the telemetry (tokens in and out, cache read and creation
   tokens, API calls, estimated cost), and which read endpoint is current: `/api/v1/db/trajectory/...`
   or `/api/v1/trajectory/...`?
6. What is the layout of a result file's storage path (does it contain `results/` and the run id)? Is
   `code_checks.json` among a run's `results_files`, and does it keep a check's stdout? Does
   `GET /api/v1/file/...` redirect to storage?
7. Is `pytest` in the `python312-uv` snapshot? Do Jetty's checks have outbound network access?
8. On the free plan: can a workspace use its own Anthropic key, or only the trial's? May it use a
   custom `image`? Does the trial serve `anthropic/claude-haiku-5.5` through the gateway?
9. Through the gateway, which model id does the response carry, and does its usage include
   `cache_read_input_tokens`, `cache_creation_input_tokens` and the 5-minute / 1-hour split?
10. Where is an attached zip extracted under `/app/assets`, and is it renamed?
11. Does `POST /api/v1/trajectory/{ws}/{task}/statuses` with `cancelled` stop the sandbox?
12. On the agent timeout, does the agent get SIGTERM (and time to finish) before SIGKILL?
13. Does Jetty pass any other flags to `claude -p` (a turn limit, an output format) or read its stdout?
14. Does `is_chat_flow` matter for a task deployed through the API? (The create-runbook skill sends
    `true`; so does this kit.)
15. Can a list of a task's runs be filtered by creation time, so a launch whose answer was lost can be
    found without guessing?
