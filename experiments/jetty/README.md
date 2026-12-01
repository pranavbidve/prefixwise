# Prefixwise on Jetty: real Claude Code runs, with and without the fixes

**Status: not yet run.** Nothing in this folder has been run against Jetty. The kit is tested
offline (`tests/test_jetty_benchmark.py`): the task, the checks, the wrapper, the report collector
on a synthetic Claude Code log, the runner against a fake Jetty, and the analysis on fixture
results. Every Jetty detail below comes from Jetty's docs (pages under `https://jetty.io/docs/`,
read 2026-12-01) and says which page; what the docs do not say is marked **to confirm with Jetty**.

## What it measures, and why

[E4](../e4/README.md) showed, on replayed sessions, that the proxy's proven fixes save what
Prefixwise predicts. This kit asks the same question of a real agent doing real work: Claude Code
fixing failing tests in a small Python project, many times, on [Jetty](https://jetty.io), which runs
each attempt in a fresh sandbox and grades it.

Two arms run the same task with the same runbook:

- **Arm A, baseline.** Claude Code as Jetty runs it. After the work, Prefixwise reads Claude Code's
  own session logs in the sandbox (`prefixwise import claude-code`) and writes
  `prefixwise report --json` and `prefixwise report --share` to `/app/results/prefixwise/`, which
  Jetty keeps with the run. No proxy.
- **Arm B, fixes on.** The same task, with Claude Code's traffic going through
  `prefixwise run --optimize`, so `canonical_tools` and `auto_breakpoints` apply live.

For each arm, over N runs: the cache-read share of prompt tokens, the cost, the avoidable tokens and
cost with the top causes, Jetty's pass/fail verdict, and **cost per successful run**. Then, as E4
does, the predicted saving (arm A's avoidable cost) against the realised one (A's cost minus B's).

What to expect, before anyone runs it: Claude Code sets its own `cache_control` markers, and
`auto_breakpoints` never touches a request that has markers (`src/prefixwise/fixes.py`), so on
Claude Code that fix should do nothing. `canonical_tools` changes something only if Claude Code's tool
list changes order between requests. So arm B may well cost the same as arm A. That would be a real
result: it says Claude Code on Jetty has little for these two fixes to save, and it is worth knowing
before anyone claims otherwise. Arm A's avoidable cost, and its top causes, say what else could be
saved and by whom.

## Is arm B possible on Jetty?

What the docs say:

- A run can use your own Docker image: pass `image` with an empty `snapshot` in the run's
  `init_params` ([sandboxes](https://jetty.io/docs/ai-workloads/sandboxes), "Running on your own Docker image").
- Jetty "installs or pins the agent CLI" while setting up every sandbox, and "If the CLI in the image
  is not the version Jetty pins, Jetty installs the pinned one" (sandboxes). The claude-code runtime
  "Runs `claude -p` with a fixed tool allowlist", and "Versions are pinned and bumped deliberately"
  ([runtime-configuration/claude-code](https://jetty.io/docs/ai-workloads/runtime-configuration/claude-code)).
- `agent_env` is a run parameter for "Non-secret knobs of the agent CLI", applied last, overriding
  the provider's own variables ([secrets-and-environment-variables](https://jetty.io/docs/ai-workloads/secrets-and-environment-variables)).
- Sandboxes have outbound network access with no allow-list (sandboxes).
- "Bring your own agent" ([integrations/bring-your-own-agent](https://jetty.io/docs/integrations/bring-your-own-agent))
  is the Jetty plugin, skills and MCP server for driving Jetty *from* your agent. It does not run a
  different agent command in the sandbox, so it is no route to arm B.

So arm B has two routes. Neither is verified.

**Route 1 (the default arm `B`): a custom image whose `claude` is a wrapper.** `image/Dockerfile`
follows Jetty's documented example and adds Prefixwise 0.13.0 and `image/claude-wrapper.sh`,
installed as `/opt/prefixwise/bin/claude`, first on `PATH`. For a session (`-p`) the wrapper finds
the real CLI further down `PATH`, runs it under `prefixwise run --optimize` (when
`agent_env` sets `PREFIXWISE_MODE=optimize`), and after it exits runs the Prefixwise import itself.
A reinstall of the pinned CLI goes to npm's bin, later on `PATH`, so it does not replace the wrapper.
What the docs do not say, and decides whether this works: whether Jetty starts the agent as `claude`
through the image's `PATH`, or by an absolute path, or with a `PATH` of its own. The wrapper leaves
evidence either way (`prefixwise/wrapper.json`, and the proxy's own report), and `analyze.py` counts
a B run as "fixes on" only when both show the requests went through the proxy.

**Route 2 (arm `B_hosted`): your own hosted proxy, chosen with `agent_env`.** Run
`prefixwise serve --optimize --upstream https://api.anthropic.com` on a public HTTPS address you
control, and send `agent_env: {"ANTHROPIC_BASE_URL": "https://your-proxy"}` with the run. Everything
it relies on is documented (agent_env overrides, outbound network), and Jetty's own
`model_provider: vllm` is documented as any endpoint "that speaks the Anthropic Messages API"
(claude-code page), a second way to point at it. The costs: you host and secure a proxy (beyond
localhost, set `PREFIXWISE_AUTH_TOKEN`; clients must then send `X-Prefixwise-Token`, which Claude Code
can add from `ANTHROPIC_CUSTOM_HEADERS` declared as a runbook secret, never in `agent_env`, which Jetty
records), the model key passes through your server, and the proxy's ledger is on your server, not in
the run. The per-run numbers still come from the in-sandbox import, as for every arm.

The fallback, in all cases: arm A works with nothing but the default snapshot, and the runbook,
the checks and `analyze.py` treat a B run whose fixes did not apply as exactly that.

## The kit

| File | What it is |
|---|---|
| `RUNBOOK.md` | The task, in Jetty's runbook format: frontmatter, steps, code checks, checklist, report. One runbook for every arm, so the instruction is byte-identical; arms differ only in `init_params` |
| `task/ledgerlite/` | The project the agent fixes: a tiny personal-ledger library (5 modules, 23 tests, 14 failing as shipped, 8 bugs in 5 files). Original code, standard library only |
| `image/Dockerfile` | The sandbox image for arms B, A_image and A_observe |
| `image/claude-wrapper.sh` | The `claude` wrapper in the image |
| `image/pw_collect.py` | Finds Prefixwise and Claude Code's logs, imports, writes the reports; never fails its caller |
| `arms.json` | Each arm's `init_params` |
| `run_benchmark.py` | Deploys the task, starts N runs per arm, polls, downloads results. Standard library only |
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
   `code_checks.json` (up to 16 KB of output per check). It always exits 0, so it never changes the
   verdict.

`analyze.py` takes the wrapper's report first, then the check's line, then the agent's own.

The pass/fail verdict is Jetty's `tests-pass` check: it copies the agent's `ledgerlite/` next to the
**original** tests from the attachment (Jetty restores attachments from its own copy before checks)
and runs `pytest` when the image has it, else `unittest`. Editing a test changes nothing.

Where Claude Code keeps its logs in the sandbox: Prefixwise's importer reads
`~/.claude/projects/<project>/<session>.jsonl` by default (`src/prefixwise/importers.py`). Jetty keeps
"the agent CLI's log, session and transcript" in `/logs/agent` (sandboxes, "Where things are"), which
suggests the runtime may set `CLAUDE_CONFIG_DIR` there. **To confirm with Jetty.** `pw_collect.py`
looks in `$CLAUDE_CONFIG_DIR/projects`, `~/.claude/projects`, `/root/.claude/projects` and any
`projects` folder under `/logs/agent`, and imports each with an explicit `--path`. The command line
and output paths are tested on a synthetic log in the importer's own test format.

## Setup

1. **A Jetty workspace** (sign up at jetty.io). The free plan allows 12 runs a month
   ([pricing](https://jetty.io/pricing)); the default plan below uses 10.
2. **A model key in Jetty's "Bring Your Own Key"** (Settings → Bring Your Own Key): `ANTHROPIC_API_KEY`
   for `model_provider: anthropic` ([runtime-configuration](https://jetty.io/docs/ai-workloads/runtime-configuration)).
   Use a key made for this, in an Anthropic workspace with a spend limit: that limit is the only hard
   stop on model spend that does not depend on this kit. The pricing page says own keys work "on every
   paid plan"; whether a free workspace can use one is **to confirm with Jetty**.
3. **A Jetty API token** in your local environment (Settings → API keys), never in a file in the repo:
   `export JETTY_API_TOKEN=...` (read it in without echoing, e.g. `read -rs JETTY_API_TOKEN && export JETTY_API_TOKEN`).
   The scripts read it from that variable only and never print or write it.
4. **For arm B (route 1)**: build and push the image somewhere Jetty can pull without logging in
   (Jetty takes no registry login: sandboxes), then put its name in `arms.json` in place of
   `REPLACE_ME`:
   ```bash
   docker build -t ghcr.io/<you>/prefixwise-jetty:0.13.0-1 experiments/jetty/image
   docker push ghcr.io/<you>/prefixwise-jetty:0.13.0-1
   ```
   If Jetty tells you the Claude Code version it pins, build with
   `--build-arg CLAUDE_CODE_VERSION=<it>` to skip the reinstall on every run.

## Run it

```bash
# 1. See every request first. Sends nothing, needs no token, writes nothing.
python3 -I experiments/jetty/run_benchmark.py deploy --workspace <ws> --dry-run
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --arms A,B -n 5 --dry-run

# 2. Create the task from RUNBOOK.md (once, and after any change to it).
python3 -I experiments/jetty/run_benchmark.py deploy --workspace <ws>

# 3. One run of arm A, alone, to check the plumbing: then read its files and settle the
#    "to confirm" fields (telemetry names, where the logs were, whether code_checks.json came back).
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --arms A -n 1

# 4. The benchmark: 5 runs per arm, interleaved A, B, A, B, ..., two at a time.
python3 -I experiments/jetty/run_benchmark.py run --workspace <ws> --arms A,B -n 5

# 5. The table.
python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date> --write
```

Results go to `experiments/jetty/runs/<date>/`: `manifest.json` (the plan, every run's id and
status), and per run `<arm>/<n>-<id>/` with `run.json` (status, verdict, Jetty's telemetry and the
field each value was read from), `trajectory.json`, and `files/` (`validation_report.json`,
`code_checks.json`, `fixes.md`, `summary.md`, `prefixwise/*`).

Other arms in `arms.json`, for a cleaner comparison once route 1 works: `A_image` (the image with the
wrapper off: B minus the proxy, so the image itself is not a second difference) and `A_observe` (the
proxy with no fixes: its ledger sees full requests, so it can name `tool_reserialize` and
`breakpoint_misplaced`, which the log import cannot, and gives E4's own prediction).
For example `--arms A_image,B` or `--arms A_observe,B`, then `analyze.py --baseline A_image`.

## Cost, caps, and how to stop

**Model cost, estimated, not measured.** Assume a run makes about 20 model requests, Claude Code's
prompt starts near 18k tokens (system prompt and tools; **to confirm** on the first run) and grows
to about 40k, so about 560k prompt tokens a run, about 88% read from cache, 65k written, and 8k
output tokens. At the list prices in Prefixwise's price table:

| Model | Typical run | Ten runs | Ceiling per run (no caching at all: 2M prompt + 100k output tokens) |
|---|---|---|---|
| `claude-haiku-5-5` (the runbook's default) | about $0.02 | about $0.20 | $0.25 |
| `claude-sonnet-5` (`--model claude-sonnet-5`) | about $0.35 to $0.45 | about $4 | $5.00 |

Jetty itself: the free plan's 12 runs a month cover the default 10; the paid plan is $599 a month
with unlimited runs (pricing page). Model usage on your own key is billed by the provider.

**Caps.** `--max-runs` (default 10) and `--max-usd` (default 3) are hard: `run` refuses, before
sending anything, a plan whose runs times the per-run ceiling exceeds `--max-usd`, and while it runs
it starts a run only if Jetty's reported cost so far, plus the ceiling for each run still going and
for the next one, stays within `--max-usd`. The ceiling is a worst case for the model
(`--usd-per-run` sets your own; an unknown model needs one). For Sonnet 5, ten runs need
`--max-usd 50`, or a lower `--usd-per-run` you are willing to trust. Each run is also stopped by Jetty
at the runbook's `timeout_sec: 900` (15 minutes).

**How to stop.**
- Ctrl-C: no new runs start. Runs already started keep going on Jetty; `fetch` collects them later.
- `python3 -I experiments/jetty/run_benchmark.py cancel --run-dir experiments/jetty/runs/<date>`
  asks Jetty to cancel the unfinished runs (an endpoint from Jetty's skill, not the docs pages:
  **to confirm** that it stops the sandbox, not only the record).
- Anything else: remove the model key from the workspace, or hit the provider's spend limit.

## Reading the results

`analyze.py` prints one column per arm:

- **runs passed / counted**: Jetty's verdict, `pass` only when the `tests-pass` check passed.
  Runs that did not complete (no verdict) and launches that failed count as not passed.
- **cache-read share of prompt tokens**: tokens read from cache over all prompt tokens, from
  Prefixwise's import of Claude Code's own log (the same method in every arm).
- **cost per run**: Prefixwise's priced total from the log (list prices, dated); Jetty's estimate
  when there is no Prefixwise report. Jetty's own estimate has its own row, as a cross-check.
- **avoidable tokens and cost, top causes**: what Prefixwise says could have been saved, and why.
- **cost per successful run**: every run's cost, failed ones included, over the runs that passed.
  "at least" when some runs have no cost.

Then **predicted against realised**: predicted is arm A's avoidable cost per run (and the part of it
whose cause the `--optimize` fixes address; from the log import that part is zero by construction,
since the log holds usage and not the prompt, so it comes from an `A_observe` arm's proxy ledger when
there is one). Realised is A's mean cost per run minus B's. As in E4, realised well below predicted
means the prediction overstated what the fixes can do; but here each run is a different agent path,
so a difference inside the min-to-max spread is noise, not a saving.

## Limits

- **Not yet run.** No number here is a result. The first runs will settle the "to confirm" items.
- **Small N, variable agents.** Ten runs show large effects only. Turn counts differ run to run.
- **Shared cache between runs.** Runs that use the same Anthropic workspace share its cache within
  the TTL, so a run can read a prefix another run wrote. Arms are interleaved so this hits both alike.
  If Claude Code's tools are not already in name order, arm B's sorted tools give it a different
  prefix from arm A's, and B runs then share with B runs only.
- **The fixes may not apply to Claude Code** (see "What to expect"). A null result is a result.
- **The agent-step report is partial**, missing the session's last requests; the wrapper and the
  check are complete.
- **Jetty's telemetry fields are not named in the docs**; `run_benchmark.py` searches for them and
  records where each value came from.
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
4. With `model_provider: anthropic`, does an `ANTHROPIC_BASE_URL` in `agent_env` reach Claude Code
   and override Jetty's setting? Does the run's usage telemetry still record?
5. Which fields of the trajectory JSON hold the telemetry (tokens in and out, cache read and creation
   tokens, API calls, estimated cost), and which read endpoint is current: `/api/v1/db/trajectory/...`
   or `/api/v1/trajectory/...`?
6. Is `code_checks.json` among a run's `results_files`, and does it keep a check's stdout?
7. Is `pytest` in the `python312-uv` snapshot? Do Jetty's checks have outbound network access?
8. Can a free (Scoop) workspace use its own Anthropic key, or only the trial keys?
9. Is `claude-haiku-5-5` accepted as the model with `model_provider: anthropic`?
10. Where is an attached zip extracted under `/app/assets`, and is it renamed?
11. Does `POST /api/v1/trajectory/{ws}/{task}/statuses` with `cancelled` stop the sandbox?
12. On the agent timeout, does the agent get SIGTERM (and time to finish) before SIGKILL?
13. Does Jetty pass any other flags to `claude -p` (a turn limit, an output format) or read its stdout?
