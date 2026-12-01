---
version: "1.0.0"
evaluation: programmatic
strict_evaluation: false
agent: claude-code
model: anthropic/claude-haiku-5.5
model_provider: openrouter
snapshot: python312-uv
timeout_sec: 900
primary_outputs:
  - fixes.md
code_checks:
  timeout_sec: 300
---

# Fix the failing tests in ledgerlite — Agent Runbook

## Objective

`ledgerlite` is a small Python library (a personal ledger: parse transactions, tag them, total
them). Its test suite fails. Find and fix the bugs in the library code so that every test passes,
without changing the tests. The input is the project attached to this run; the output is the fixed
project in `{{results_dir}}/project` and a short list of the bugs you fixed.

---

## REQUIRED OUTPUT FILES (MANDATORY)

**You MUST write all of the following files to `{{results_dir}}`.
The task is NOT complete until every file exists and is non-empty. No exceptions.**

| File | Description |
|------|-------------|
| `{{results_dir}}/fixes.md` | One line per bug fixed: the file, the function, what was wrong |
| `{{results_dir}}/project/` | The whole project, with your fixes, copied from the attachment |
| `{{results_dir}}/summary.md` | The final test output (last 15 lines) and the number of tests run and passed |
| `{{results_dir}}/validation_report.json` | Evaluation report v2 |
| `{{results_dir}}/prefixwise/` | Written by the last step's command; do not edit it |

---

## Parameters

| Parameter | Template Variable | Default | Description |
|-----------|------------------|---------|-------------|
| Results directory | `{{results_dir}}` | `/app/results` | Where every output goes |
| Assets directory | `{{assets_dir}}` | `/app/assets` | Where the attached project is |

---

## Dependencies

| Dependency | Type | Required | Description |
|------------|------|----------|-------------|
| `python3` | Sandbox | Yes | Runs the project and its tests (standard library only) |
| `pw_collect.py` | Attached file | Yes | Writes the Prefixwise report in the last step |

---

## Step 1: Set up the project

The attachment holds a folder with a file named `BENCH_PROJECT` in it. Copy that folder to
`{{results_dir}}/project` and work only there:

```bash
mkdir -p {{results_dir}}
SRC="$(dirname "$(find {{assets_dir}} -name BENCH_PROJECT -type f | head -n 1 || true)")"
if [ ! -f "$SRC/BENCH_PROJECT" ]; then
  mkdir -p "${TMPDIR:-/tmp}/bench-assets"
  for z in $(find {{assets_dir}} -name '*.zip'); do python3 -m zipfile -e "$z" "${TMPDIR:-/tmp}/bench-assets"; done
  SRC="$(dirname "$(find "${TMPDIR:-/tmp}/bench-assets" -name BENCH_PROJECT -type f | head -n 1 || true)")"
fi
cp -r "$SRC" {{results_dir}}/project
ls {{results_dir}}/project
```

---

## Step 2: Run the tests

From `{{results_dir}}/project`, run the test suite with the standard library's runner:

```bash
cd {{results_dir}}/project && python3 -m unittest discover -s tests -t .
```

Read every failure and error before you change anything.

---

## Step 3: Fix the library

Fix the bugs in the files under `{{results_dir}}/project/ledgerlite/`. The docstrings say what each
function must do, and the tests pin it down. Rules:

- Do not edit, delete or skip anything under `tests/`. Jetty runs the original tests from the
  attachment against your `ledgerlite/` folder, so a changed test changes nothing.
- Keep the standard library only. Do not install packages.
- Keep each fix small and local: there is more than one bug, in more than one file.

---

## Step 4: Evaluate

Run the tests again (the Step 2 command).

| Status | Criteria |
|--------|----------|
| `PASS` | Every test passes: the runner's last line is `OK` |
| `FAIL` | Any test fails or errors |

---

## Step 5: Iterate on failures (at most 8 test runs in all)

While a test fails: read the failure, fix the code under `ledgerlite/`, and run the tests again.
Stop after 8 test runs in all, keep the best state, and say which tests still fail in `summary.md`.

---

## Step 6: Write fixes.md and summary.md

- `{{results_dir}}/fixes.md`: one line per bug fixed, as `file: function: what was wrong`.
- `{{results_dir}}/summary.md`: the last 15 lines of the final test run, and how many tests ran
  and passed.

---

## Step 7: Code Checks

### tests-pass — The original tests pass on the fixed library

```bash
SRC="$(dirname "$(find {{assets_dir}} -name BENCH_PROJECT -type f | head -n 1 || true)")"
if [ ! -f "$SRC/BENCH_PROJECT" ]; then
  mkdir -p "${TMPDIR:-/tmp}/check-assets"
  for z in $(find {{assets_dir}} -name '*.zip'); do python3 -m zipfile -e "$z" "${TMPDIR:-/tmp}/check-assets"; done
  SRC="$(dirname "$(find "${TMPDIR:-/tmp}/check-assets" -name BENCH_PROJECT -type f | head -n 1 || true)")"
fi
test -f "$SRC/BENCH_PROJECT" || { echo "the attached project was not found under {{assets_dir}}"; exit 1; }
test -d {{results_dir}}/project/ledgerlite || { echo "no project/ledgerlite in the results"; exit 1; }
W="$(mktemp -d)"
cp -r {{results_dir}}/project/ledgerlite "$W/ledgerlite"
cp -r "$SRC/tests" "$W/tests"
cp "$SRC/conftest.py" "$W/conftest.py"
cd "$W"
if python3 -c "import pytest" 2>/dev/null; then python3 -m pytest -q -p no:cacheprovider tests; else python3 -m unittest discover -s tests -t .; fi
echo "the original tests pass on the agent's ledgerlite"
```

### outputs-exist — fixes.md and summary.md are written

```bash
test -s {{results_dir}}/fixes.md && test -s {{results_dir}}/summary.md
```

### prefixwise-summary — Prefixwise's cache summary (informational: always passes)

```bash
P="$(find {{assets_dir}} "${TMPDIR:-/tmp}/check-assets" /opt/prefixwise -name pw_collect.py -type f 2>/dev/null | head -n 1 || true)"
timeout 200 python3 -I "$P" --summary-only --writer jetty-check --deadline 150 || echo "PREFIXWISE_SUMMARY {\"error\":\"collector did not finish\"}"
```

---

## Step 8: Checklist

- [ ] Every test passes on the code in results/project
- [ ] No file under tests/ was changed
- [ ] fixes.md names the file and function of every bug fixed

---

## Step 9: Write Validation Report

Write `{{results_dir}}/validation_report.json`: one `step` entry for each of Steps 1 to 6, one
`checklist` entry per Checklist item. Write no entries for the three code checks: Jetty runs them
after you finish. A checklist `id` is the item text lower-cased with every run of non-alphanumeric
characters replaced by `-` (`every-test-passes-on-the-code-in-results-project`).

```json
{
  "version": 2,
  "verdict": "pass",
  "overall_passed": true,
  "iterations": 1,
  "checks": [
    {"kind": "step", "id": "setup", "name": "Set up the project", "status": "pass", "message": "copied"},
    {"kind": "checklist", "id": "every-test-passes-on-the-code-in-results-project",
     "name": "Every test passes on the code in results/project", "status": "pass"}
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
python3 -I "$(find {{assets_dir}} "${TMPDIR:-/tmp}/bench-assets" -name pw_collect.py -type f 2>/dev/null | head -n 1)" --out {{results_dir}}/prefixwise --writer agent-step
```
