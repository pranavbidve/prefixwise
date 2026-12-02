#!/usr/bin/env python3
"""Grade a SWE-bench Verified task in the sandbox the agent left, the way SWE-bench grades it.

    python3 grade.py --instance instances/sympy__sympy-14248.json --run     # run the task's eval script, grade
    python3 grade.py --instance instances/sympy__sympy-14248.json --log FILE  # grade an existing log

`--run` runs the task's `eval_script` (SWE-bench's own, from swebench 4.1.0's harness: it resets the test
files to the base commit, applies the hidden test patch, runs the tests) with bash, stdout and stderr
together, and grades that log. The grading is SWE-bench's, copied here so the check needs nothing but
the standard library (swebench is MIT licensed; https://github.com/SWE-bench/SWE-bench):

- the log parsers for the repos used here (`parse_log_pytest`, `parse_log_sympy` in
  swebench/harness/log_parsers/python.py);
- `get_logs_eval`: no verdict when the log holds a harness error marker or lacks the test-output
  markers; the parser runs on the text between the markers, else on the whole log;
- `test_passed` (PASSED or XFAIL) and `test_failed` (missing, FAILED or ERROR);
- `get_resolution_status`: RESOLVED_FULL when every FAIL_TO_PASS and every PASS_TO_PASS test passes.

The last two lines: `SWEBENCH_RESULT {json}`, then a one-line verdict. Exit 0 only when RESOLVED_FULL.
"""

from __future__ import annotations

import argparse
import json
import re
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


def grade(inst: dict, log: str) -> dict:
    sm, found = logs_eval(inst["repo"], log)
    res = {"instance_id": inst["instance_id"], "log_ok": found}
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        ok = [t for t in inst[key] if found and passed(t, sm)]
        res[key] = {"passed": len(ok), "total": len(inst[key]),
                    "failed": [t for t in inst[key] if t not in ok][:10]}
    full = found and all(res[k]["passed"] == res[k]["total"] for k in ("FAIL_TO_PASS", "PASS_TO_PASS"))
    f2p = res["FAIL_TO_PASS"]
    partial = found and not full and 0 < f2p["passed"] < f2p["total"] and \
        res["PASS_TO_PASS"]["passed"] == res["PASS_TO_PASS"]["total"]
    res["status"] = "RESOLVED_FULL" if full else ("RESOLVED_PARTIAL" if partial else "RESOLVED_NO")
    return res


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
    ap.add_argument("--log-out", help="with --run: also write the log here")
    ap.add_argument("--timeout", type=int, default=840, help="with --run: seconds for the eval script")
    a = ap.parse_args(argv)
    inst = load_instance(a.instance)
    if a.run:
        try:
            p = subprocess.run(["bash", "-c", inst["eval_script"]], capture_output=True, text=True,
                               timeout=a.timeout, check=False)
            log = (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            log = out + "\n" + TESTS_TIMEOUT + "\n"
        if a.log_out:
            Path(a.log_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.log_out).write_text(log)
    else:
        log = Path(a.log).read_text(errors="replace")
    res = grade(inst, log)
    f2p, p2p = res["FAIL_TO_PASS"], res["PASS_TO_PASS"]
    print("SWEBENCH_RESULT " + json.dumps(res, separators=(",", ":"), sort_keys=True))
    print(f"{res['status']}: FAIL_TO_PASS {f2p['passed']}/{f2p['total']}, PASS_TO_PASS {p2p['passed']}/{p2p['total']}"
          + ("" if res["log_ok"] else " (no test output: the eval script did not run to the end)"))
    return 0 if res["status"] == "RESOLVED_FULL" else 1


if __name__ == "__main__":
    sys.exit(main())
