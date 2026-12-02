---
version: "1.0.0"
evaluation: programmatic
strict_evaluation: false
agent: claude-code
model: anthropic/claude-haiku-5.5
model_provider: openrouter
snapshot: python312-uv
timeout_sec: 1800
primary_outputs:
  - model.patch
code_checks:
  timeout_sec: 900
---

# Resolve a GitHub issue in __REPO__ (SWE-bench Verified __INSTANCE_ID__) — Agent Runbook

## Objective

The repository `__REPO__` is checked out at `/testbed`, at the commit just before this issue was fixed.
Change the repository's source code so that the issue below is resolved. Hidden tests decide the result
after you finish, on your patch applied to a clean checkout of the base commit: the tests that the real fix
made pass, and the repository's other tests in the same files, which must keep passing. Only what is in
`model.patch` counts. The output is your change, as a patch, and a short summary.

---

## REQUIRED OUTPUT FILES (MANDATORY)

**You MUST write all of the following files to `{{results_dir}}`.
The task is NOT complete until every file exists and is non-empty. No exceptions.**

| File | Description |
|------|-------------|
| `{{results_dir}}/model.patch` | Your whole change against the base commit, new files included (Step 6) |
| `{{results_dir}}/summary.md` | What was wrong, what you changed, and which tests you ran |
| `{{results_dir}}/validation_report.json` | Evaluation report v2 |
| `{{results_dir}}/prefixwise/` | Written by the last step's command; do not edit it |

---

## Parameters

| Parameter | Template Variable | Default | Description |
|-----------|------------------|---------|-------------|
| Results directory | `{{results_dir}}` | `/app/results` | Where every output goes |
| Assets directory | `{{assets_dir}}` | `/app/assets` | Where the attached tool is |

---

## Dependencies

| Dependency | Type | Required | Description |
|------------|------|----------|-------------|
| `/testbed` | Sandbox | Yes | The repository, at the issue's base commit |
| conda env `testbed` | Sandbox | Yes | The repository's Python and its dependencies |
| `pw_collect.py` | Attached file | Yes | Writes the Prefixwise report in the last step |

---

## The issue

The issue as it was filed on GitHub, quoted as a block:

__PROBLEM_STATEMENT__

---

## Step 1: Set up

Work in `/testbed` only. Run every Python or test command in the repository's own environment:

```bash
source /opt/miniconda3/bin/activate && conda activate testbed && cd /testbed && git status --short && python --version
```

---

## Step 2: Understand and reproduce

Read the code the issue is about. Write a small script outside `/testbed` that shows the problem, and run
it in the `testbed` environment.

---

## Step 3: Fix

Change the repository's source code (not its tests) so that the issue is resolved. Keep the change as
small as the fix needs. Do not install or upgrade packages.

---

## Step 4: Evaluate

Run your reproduction script again, and the repository's existing tests for the code you changed.

| Status | Criteria |
|--------|----------|
| `PASS` | The reproduction shows the issue fixed, and the existing tests you ran pass |
| `FAIL` | Either does not hold |

---

## Step 5: Iterate on failures (at most 10 test runs in all)

While the fix does not hold: read the failure, change the code, and test again. Stop after 10 test runs in
all, keep the best state, and say in `summary.md` what still fails.

---

## Step 6: Write model.patch and summary.md

First delete any scratch files you left inside `/testbed` (scripts, outputs). Then write every change to the
repository, new files included, against the base commit (any commits you made are in it too):

```bash
cd /testbed && git add -A && git diff --cached --binary __BASE_COMMIT__ > {{results_dir}}/model.patch && git reset -q
```

`{{results_dir}}/summary.md`: what was wrong, what you changed, and the tests you ran with their result.

---

## Step 7: Code Checks

### tests-pass — SWE-bench's hidden tests pass with model.patch applied to the base commit

```bash
cd {{checks_dir}}/swe/experiments/jetty/swebench
python3 grade.py --instance instances/__INSTANCE_ID__.json --run --patch {{results_dir}}/model.patch
```

### outputs-exist — model.patch and summary.md are written

```bash
test -s {{results_dir}}/model.patch && test -s {{results_dir}}/summary.md
```

### prefixwise-summary — Prefixwise's cache summary (informational: always passes)

```bash
P="$(find {{assets_dir}} "${TMPDIR:-/tmp}/check-assets" /opt/prefixwise -name pw_collect.py -type f 2>/dev/null | head -n 1 || true)"
timeout 200 python3 -I "$P" --summary-only --writer jetty-check --deadline 150 || echo "PREFIXWISE_SUMMARY {\"error\":\"collector did not finish\"}"
```

---

## Step 8: Checklist

- [ ] The issue is resolved in the code under /testbed
- [ ] No test file was changed to make a test pass
- [ ] model.patch holds the whole change

---

## Step 9: Write Validation Report

Write `{{results_dir}}/validation_report.json`: one `step` entry for each of Steps 1 to 6, one
`checklist` entry per Checklist item. Write no entries for the three code checks: Jetty runs them
after you finish. A checklist `id` is the item text lower-cased with every run of non-alphanumeric
characters replaced by `-` (`the-issue-is-resolved-in-the-code-under-testbed`).

```json
{
  "version": 2,
  "verdict": "pass",
  "overall_passed": true,
  "iterations": 1,
  "checks": [
    {"kind": "step", "id": "set-up", "name": "Set up", "status": "pass", "message": "in /testbed"},
    {"kind": "checklist", "id": "the-issue-is-resolved-in-the-code-under-testbed",
     "name": "The issue is resolved in the code under /testbed", "status": "pass"}
  ]
}
```

---

## Step 10: Prefixwise report (the last thing you do)

Run this one command, exactly as written, and then stop. It reads the agent's own session logs in
this sandbox and writes a prompt-cache report to `{{results_dir}}/prefixwise/`. It changes nothing
else. If it reports that it found no logs, that is expected for some agents: stop anyway. Do not
edit what it writes, and do not report on it in `validation_report.json`.

```bash
PY="$(command -v /opt/miniconda3/bin/python3 || command -v python3)"
"$PY" -I "$(find {{assets_dir}} "${TMPDIR:-/tmp}/bench-assets" /opt/prefixwise -name pw_collect.py -type f 2>/dev/null | head -n 1)" --out {{results_dir}}/prefixwise --writer agent-step
```
