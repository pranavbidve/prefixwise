#!/usr/bin/env python3
"""Grade a SWE-bench Verified task in the sandbox the agent left, the way SWE-bench grades it.

    python3 grade.py --instance instances/X.json --run --patch /app/results/model.patch  # as the check runs it
    python3 grade.py --instance instances/X.json --log FILE                             # grade an existing log

`--run` runs the task's `eval_script` (SWE-bench's own, from swebench 4.1.0's harness: it resets the test
files to the base commit, applies the hidden test patch, runs the tests) with bash, stdout and stderr
interleaved as `docker exec` gives them to SWE-bench, and grades that log. With `--patch`, it first puts
the repository back to the task's base commit (`git reset --hard`, then `git clean -fd`: files git ignores,
such as build outputs, stay) and applies the patch, so what is graded is the agent's patch, as SWE-bench
grades it, not whatever else the agent left in the sandbox. Unlike SWE-bench's fresh container, packages
the agent installed into the environment stay. The grading is SWE-bench's, copied here so the check needs
nothing but the standard library (swebench is MIT licensed; https://github.com/SWE-bench/SWE-bench):

- the log parsers for the repos used here (`parse_log_pytest`, `parse_log_sympy` in
  swebench/harness/log_parsers/python.py);
- `get_logs_eval`: no verdict when the log holds a harness error marker or lacks the test-output
  markers; the parser runs on the text between the markers, else on the whole log;
- `test_passed` (PASSED or XFAIL) and `test_failed` (missing, FAILED or ERROR); a test that is neither
  (SKIPPED, say) counts for neither, as in `get_eval_tests_report`;
- `get_resolution_status`: RESOLVED_FULL when every FAIL_TO_PASS and every PASS_TO_PASS test passes.

The last two lines: `SWEBENCH_RESULT {json}`, then a one-line verdict. Exit 0 only when RESOLVED_FULL.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

APPLY_PATCH_FAIL = ">>>>> Patch Apply Failed"
RESET_FAILED = ">>>>> Reset Failed"
TESTS_ERROR = ">>>>> Tests Errored"
TESTS_TIMEOUT = ">>>>> Tests Timed Out"
START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"
STATUSES = ("FAILED", "PASSED", "SKIPPED", "ERROR", "XFAIL")


def parse_log_pytest(log: str) -> dict[str, str]:
    status = {}
    for line in log.split("\n"):
        if any(line.startswith(s) for s in STATUSES):
            if line.startswith("FAILED"):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) <= 1:
                continue
            status[parts[1]] = parts[0]
    return status


def parse_log_sympy(log: str) -> dict[str, str]:
    status = {}
    for m in re.findall(r"(_*) (.*)\.py:(.*) (_*)", log):
        status[f"{m[1]}.py:{m[2]}"] = "FAILED"
    for line in log.split("\n"):
        line = line.strip()
        if line.startswith("test_"):
            if line.endswith(" E"):
                status[line.split()[0]] = "ERROR"
            if line.endswith(" F"):
                status[line.split()[0]] = "FAILED"
            if line.endswith(" ok"):
                status[line.split()[0]] = "PASSED"
    return status


PARSERS = {"sympy/sympy": parse_log_sympy, "pytest-dev/pytest": parse_log_pytest}


def logs_eval(repo: str, log: str) -> tuple[dict[str, str], bool]:
    if any(code in log for code in (APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT)):
        return {}, False
    if not (START_TEST_OUTPUT in log and END_TEST_OUTPUT in log):
        return {}, False
    parser = PARSERS[repo]
    status = parser(log.split(START_TEST_OUTPUT)[1].split(END_TEST_OUTPUT)[0])
    return (status or parser(log)), True


def passed(case: str, sm: dict[str, str]) -> bool:
    return case in sm and sm[case] in ("PASSED", "XFAIL")


def failed(case: str, sm: dict[str, str]) -> bool:
    return case not in sm or sm[case] in ("FAILED", "ERROR")


def grade(inst: dict, log: str) -> dict:
    """SWE-bench's verdict: per group, a test that passed is a success, one that failed (or is missing) a
    failure, anything else neither; a group's rate is successes over both (1 with neither); FULL when both
    rates are 1, PARTIAL when FAIL_TO_PASS is strictly between 0 and 1 and PASS_TO_PASS is 1."""
    sm, found = logs_eval(inst["repo"], log)
    res = {"instance_id": inst["instance_id"], "log_ok": found}
    rate = {}
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        ok = [t for t in inst[key] if passed(t, sm)]
        bad = [t for t in inst[key] if not passed(t, sm) and failed(t, sm)]
        res[key] = {"passed": len(ok), "failed": len(bad), "total": len(inst[key]), "failing": bad[:10]}
        rate[key] = len(ok) / (len(ok) + len(bad)) if ok or bad else 1
    if not found:  # SWE-bench reports no verdict: not resolved
        res["status"] = "RESOLVED_NO"
    elif rate["FAIL_TO_PASS"] == 1 and rate["PASS_TO_PASS"] == 1:
        res["status"] = "RESOLVED_FULL"
    elif 0 < rate["FAIL_TO_PASS"] < 1 and rate["PASS_TO_PASS"] == 1:
        res["status"] = "RESOLVED_PARTIAL"
    else:
        res["status"] = "RESOLVED_NO"
    return res


def apply_patch(inst: dict, patch: Path, testbed: str) -> str | None:
    """The repository at the base commit with the patch applied, as SWE-bench builds it; an error, or None."""
    base = inst.get("base_commit")
    if not re.fullmatch(r"[0-9a-f]{40}", base or ""):
        return "no base commit in the instance"
    # safe.directory: the check may run as another user than the one who owns /testbed
    git = ["git", "-c", f"safe.directory={testbed}", "-C", testbed]
    steps = [git + ["reset", "--hard", base], git + ["clean", "-fd"]]
    if patch.is_file() and patch.read_text(errors="replace").strip():
        steps.append(git + ["apply", "-v", str(patch.resolve())])
    for cmd in steps:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if r.returncode != 0:
            return f"{' '.join(cmd[5:7])} failed: {(r.stderr or r.stdout).strip()[-300:]}"
    return None


def run_eval(script: str, timeout: int) -> str:
    """The eval script under bash, stdout and stderr interleaved; on a timeout the whole process group goes."""
    p = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return out.decode(errors="replace")
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        out, _ = p.communicate()
        return out.decode(errors="replace") + "\n" + TESTS_TIMEOUT + "\n"


def load_instance(arg: str) -> dict:
    p = Path(arg)
    if not p.is_file():
        p = Path(__file__).resolve().parent / "instances" / f"{arg}.json"
    inst = json.loads(p.read_text())
    if inst.get("repo") not in PARSERS:
        raise SystemExit(f"no log parser here for {inst.get('repo')!r} (have: {', '.join(PARSERS)})")
    return inst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instance", required=True, help="an instances/<id>.json file, or its instance id")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", action="store_true", help="run the task's eval script with bash, then grade")
    src.add_argument("--log", help="grade this log instead")
    ap.add_argument("--patch", help="with --run: grade this patch on the base commit, not the tree as it is")
    ap.add_argument("--testbed", default="/testbed", help="with --patch: the repository (default /testbed)")
    ap.add_argument("--log-out", help="with --run: also write the log here")
    ap.add_argument("--timeout", type=int, default=780, help="with --run: seconds for the eval script")
    a = ap.parse_args(argv)
    inst = load_instance(a.instance)
    if a.run:
        err = apply_patch(inst, Path(a.patch), a.testbed) if a.patch else None
        log = (APPLY_PATCH_FAIL + "\n" + err + "\n") if err else run_eval(inst["eval_script"], a.timeout)
        if a.log_out:
            Path(a.log_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.log_out).write_text(log)
    else:
        log = Path(a.log).read_text(errors="replace")
    res = grade(inst, log)
    f2p, p2p = res["FAIL_TO_PASS"], res["PASS_TO_PASS"]
    print("SWEBENCH_RESULT " + json.dumps(res, separators=(",", ":"), sort_keys=True))
    no_patch = bool(a.patch) and not (Path(a.patch).is_file() and Path(a.patch).read_text(errors="replace").strip())
    why = (" (no model.patch: the base commit was graded)" if no_patch and res["log_ok"] else "" if res["log_ok"] else " (the patch did not apply: " + log.split("\n", 2)[1] + ")"
           if log.startswith(APPLY_PATCH_FAIL) else " (no test output: the eval script did not run to the end)")
    print(f"{res['status']}: FAIL_TO_PASS {f2p['passed']}/{f2p['total']}, PASS_TO_PASS {p2p['passed']}/{p2p['total']}"
          + why)
    return 0 if res["status"] == "RESOLVED_FULL" else 1


if __name__ == "__main__":
    sys.exit(main())
