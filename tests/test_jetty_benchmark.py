"""experiments/jetty: the Jetty benchmark kit, without Jetty.

Nothing here calls Jetty: the runner is driven through a fake transport, the wrapper through
fake `claude` and `prefixwise` commands, and the collector against a synthetic Claude Code log
in the format the importer's own tests use (tests/test_import_claude_code.py).
"""

import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "experiments" / "jetty"
TOKEN = "mlc_test_" + "9f3c2a7e5d1b4c8a"  # a fake value; the tests check it never shows


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _load("jetty_run_benchmark", KIT / "run_benchmark.py")
an = _load("jetty_analyze", KIT / "analyze.py")


# -- the task project --------------------------------------------------------------------------

# The reference fixes, kept here and not in the attachment: one small change per bug.
FIXES = {
    "money.py": [
        ('    s = text.strip().replace("$", "").replace(",", "")\n',
         '    s = text.strip().replace("$", "").replace(",", "")\n'
         '    if s.startswith("(") and s.endswith(")"):\n        s = "-" + s[1:-1]\n'),
        ("from decimal import Decimal, InvalidOperation", "from decimal import ROUND_HALF_UP, Decimal, InvalidOperation"),
        ('    return f"{round(float(value), 2):,.2f}"', '    return f"{value.quantize(CENT, rounding=ROUND_HALF_UP):,.2f}"'),
    ],
    "parser.py": [
        ("from dataclasses import dataclass\n", "import csv\nimport io\nfrom dataclasses import dataclass\n"),
        ("    lines = [line for line in text.splitlines() if line.strip()]\n",
         "    lines = [r for r in csv.reader(io.StringIO(text)) if any(f.strip() for f in r)]\n"),
        ('[h.strip().lower() for h in lines[0].split(",")]', "[h.strip().lower() for h in lines[0]]"),
        ('dict(zip(header, line.split(",")))', "dict(zip(header, line))"),
    ],
    "rules.py": [
        ("    found = default\n    for pattern, category in rules:\n        if pattern in description:\n"
         "            found = category\n    return found\n",
         "    for pattern, category in rules:\n        if pattern.lower() in description.lower():\n"
         "            return category\n    return default\n"),
    ],
    "summary.py": [('f"{d.year}-{d.month}"', 'f"{d.year}-{d.month:02d}"'),
                   ("key=lambda kv: kv[1])", "key=lambda kv: (-kv[1], kv[0]))")],
    "budget.py": [("limit + spent.get", "limit - spent.get")],
}


def fixed_copy(dst: Path) -> Path:
    shutil.copytree(KIT / "task" / "ledgerlite", dst, ignore=shutil.ignore_patterns("__pycache__"))
    for name, pairs in FIXES.items():
        p = dst / "ledgerlite" / name
        text = p.read_text()
        for old, new in pairs:
            assert text.count(old) == 1, (name, old)
            text = text.replace(old, new)
        p.write_text(text)
    return dst


def unittest_run(project: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                          cwd=project, capture_output=True, text=True, timeout=120)


def test_task_fails_as_shipped_and_passes_with_the_reference_fixes(tmp_path):
    shipped = tmp_path / "shipped"
    shutil.copytree(KIT / "task" / "ledgerlite", shipped, ignore=shutil.ignore_patterns("__pycache__"))
    r = unittest_run(shipped)
    assert r.returncode != 0
    counts = re.search(r"FAILED \(failures=(\d+)(?:, errors=(\d+))?\)", r.stderr)
    broken = int(counts.group(1)) + int(counts.group(2) or 0)
    assert broken >= 8  # several bugs in several files: a multi-turn task, not a one-line fix
    assert {"money", "parser", "rules", "summary", "budget"} <= set(re.findall(r"tests\.test_(\w+)\.", r.stderr))
    fixed = unittest_run(fixed_copy(tmp_path / "fixed"))
    assert fixed.returncode == 0 and "Ran 23 tests" in fixed.stderr


def fence(runbook: str, check_id: str) -> str:
    m = re.search(rf"### {re.escape(check_id)} .*?\n```bash\n(.*?)\n```", runbook, re.S)
    assert m, check_id
    return m.group(1)


def run_check(script: str, assets: Path, results: Path, cwd: Path) -> subprocess.CompletedProcess:
    script = script.replace("{{assets_dir}}", str(assets)).replace("{{results_dir}}", str(results))
    # Jetty runs an inline check "from /app in bash with -e and pipefail set" (code-checks)
    return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script], cwd=cwd, capture_output=True,
                          text=True, timeout=180,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(cwd)})


def test_the_tests_pass_check_judges_the_agents_code_with_the_original_tests(tmp_path):
    runbook = (KIT / "RUNBOOK.md").read_text()
    assets = tmp_path / "assets"
    with zipfile.ZipFile(io.BytesIO(rb.build_zip())) as z:  # the attachment, extracted as Jetty does
        z.extractall(assets / "run.00")
    results = tmp_path / "results"
    shutil.copytree(KIT / "task" / "ledgerlite", results / "project", ignore=shutil.ignore_patterns("__pycache__"))
    check = fence(runbook, "tests-pass")
    assert run_check(check, assets, results, tmp_path).returncode != 0  # shipped code fails
    shutil.rmtree(results / "project")
    fixed_copy(results / "project")
    # an agent that "fixes" a test changes nothing: the check copies the tests from the attachment
    (results / "project" / "tests" / "test_budget.py").write_text("raise SystemExit(1)\n")
    ok = run_check(check, assets, results, tmp_path)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "the original tests pass" in ok.stdout
    # the same check on a zip Jetty did not extract
    (tmp_path / "zipped").mkdir()
    (tmp_path / "zipped" / "a.zip").write_bytes(rb.build_zip())
    assert run_check(check, tmp_path / "zipped", results, tmp_path).returncode == 0


def test_the_prefixwise_summary_check_never_fails_the_verdict(tmp_path):
    check = fence((KIT / "RUNBOOK.md").read_text(), "prefixwise-summary")
    (tmp_path / "empty").mkdir()
    r = run_check(check, tmp_path / "empty", tmp_path / "results", tmp_path)  # no collector anywhere
    assert r.returncode == 0 and "PREFIXWISE_SUMMARY" in r.stdout


def test_attachment_is_deterministic_and_complete():
    a, b = rb.build_zip(), rb.build_zip()
    assert a == b
    names = zipfile.ZipFile(io.BytesIO(a)).namelist()
    assert "ledgerlite/BENCH_PROJECT" in names and "tools/pw_collect.py" in names
    assert "ledgerlite/tests/test_money.py" in names and "ledgerlite/conftest.py" in names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)


def test_task_workflow_from_the_runbook():
    text = (KIT / "RUNBOOK.md").read_text()
    wf = rb.task_workflow(text)
    init, run = wf["init_params"], wf["step_configs"]["run"]
    assert init["instruction"] == text and init["agent"] == "claude-code"
    assert init["model"] == "claude-haiku-5-5" and init["model_provider"] == "anthropic"
    assert init["snapshot"] == "python312-uv" and init["runbook_evals_version"] == 2
    assert init["code_checks"] == {"sources": [], "timeout_sec": 300} and init["strict_evaluation"] is False
    assert run["activity"] == "runbook" and run["timeout_sec"] == 900 and wf["steps"] == ["run"]


# -- the collector on a Claude Code log --------------------------------------------------------

def synthetic_log(root: Path) -> Path:
    from test_import_claude_code import Log, usage
    lg = Log(ids="j")
    lg.user(0)
    lg.reply(4, usage(w5=18000), model="claude-haiku-5-5", ttl="5m")
    for i in range(1, 12):
        lg.user(10 * i)
        lg.reply(10 * i + 3, usage(read=18000 + 800 * i, w5=800), model="claude-haiku-5-5", ttl="5m")
    projects = root / "projects"
    lg.write(projects / "-app" / "0b6c1f7e-4d1a-4c55-9a77-3f0e2b1c9d10.jsonl")  # Claude Code's layout
    return projects


def collector_env() -> dict:
    return {**os.environ, "PW_COLLECT_PREFIXWISE": f"{sys.executable} -m prefixwise",
            "PYTHONPATH": str(ROOT / "src")}


def test_collector_imports_a_claude_code_log_into_the_results_folder(tmp_path):
    projects = synthetic_log(tmp_path / "claude")
    out = tmp_path / "app" / "results" / "prefixwise"
    r = subprocess.run([sys.executable, "-I", str(KIT / "image" / "pw_collect.py"), "--out", str(out),
                        "--writer", "wrapper", "--logs", str(projects), "--only-given"],
                       capture_output=True, text=True, timeout=180, env=collector_env())
    assert r.returncode == 0, r.stderr
    for name in ("report.json", "share.txt", "summary.json", "meta.json", "import.json", "claude-code.db"):
        assert (out / name).exists(), name
    report = json.loads((out / "report.json").read_text())  # exactly `prefixwise report --json`
    s = report["findings"]["summary"]
    assert s["requests"] == 12 and s["prompt_tokens"] > 0 and s["cost_usd"] > 0
    assert "from cache" in (out / "share.txt").read_text()  # `prefixwise report --share`
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cached_tokens"] == s["cached_tokens"] and summary["writer"] == "wrapper"
    assert json.loads((out / "meta.json").read_text())["log_roots"] == [str(projects)]
    line = an.summary_lines(r.stdout)
    assert line and line[0]["prompt_tokens"] == s["prompt_tokens"]


def test_collector_summary_only_writes_nothing_and_never_fails(tmp_path):
    projects = synthetic_log(tmp_path / "claude")
    out = tmp_path / "results"
    r = subprocess.run([sys.executable, "-I", str(KIT / "image" / "pw_collect.py"), "--out", str(out),
                        "--summary-only", "--writer", "jetty-check", "--logs", str(projects), "--only-given"],
                       capture_output=True, text=True, timeout=180, env=collector_env())
    assert r.returncode == 0 and not out.exists()
    assert an.summary_lines(r.stdout)[-1]["requests"] == 12
    # no Prefixwise to be found and no logs: still exit 0, with the reason
    env = {**collector_env(), "PW_COLLECT_PREFIXWISE": "/nonexistent/prefixwise"}
    bad = subprocess.run([sys.executable, "-I", str(KIT / "image" / "pw_collect.py"), "--out", str(out),
                          "--writer", "jetty-check", "--only-given"], capture_output=True, text=True,
                         timeout=60, env=env)
    assert bad.returncode == 0 and "PREFIXWISE_SUMMARY" in bad.stdout


# -- the wrapper -------------------------------------------------------------------------------

def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def wrapper_env(tmp_path):
    bin_real, bin_pw, bin_wrap = tmp_path / "npm-bin", tmp_path / "pw-bin", tmp_path / "opt-bin"
    for d in (bin_real, bin_pw, bin_wrap):
        d.mkdir()
    log = tmp_path / "calls.log"
    _exe(bin_real / "claude", f'#!/usr/bin/env bash\nif [ "$1" = --version ]; then echo "2.9.9 (Claude Code)"; '
                              f'exit 0; fi\necho "claude $* base=${{ANTHROPIC_BASE_URL:-none}}" >> {log}\n'
                              'echo agent-stdout\nexit 3\n')
    # a stand-in for `prefixwise run`: records how it was called, then runs the command after --
    _exe(bin_pw / "prefixwise", f'#!/usr/bin/env bash\necho "prefixwise $*" >> {log}\n'
                                'while [ "$1" != -- ]; do shift; done; shift\n'
                                'ANTHROPIC_BASE_URL=http://127.0.0.1:9 "$@"\n')
    collector = tmp_path / "collect.py"
    collector.write_text(f"import sys\nopen({str(log)!r}, 'a').write('collect ' + ' '.join(sys.argv[1:]) + '\\n')\n")
    shutil.copy(KIT / "image" / "claude-wrapper.sh", bin_wrap / "claude")
    (bin_wrap / "claude").chmod(0o755)
    out = tmp_path / "results" / "prefixwise"
    env = {"PATH": f"{bin_wrap}:{bin_pw}:{bin_real}:/usr/bin:/bin", "PREFIXWISE_OUT": str(out),
           "PREFIXWISE_COLLECT": str(collector), "HOME": str(tmp_path)}
    return {"env": env, "log": log, "out": out, "wrapper": bin_wrap / "claude", "pw_bin": bin_pw}


def _wrap(w, *args, **env):
    return subprocess.run([str(w["wrapper"]), *args], env={**w["env"], **env}, capture_output=True,
                          text=True, timeout=60)


def test_wrapper_passes_non_session_calls_straight_through(wrapper_env):
    r = _wrap(wrapper_env, "--version", PREFIXWISE_MODE="optimize")
    assert r.returncode == 0 and r.stdout.strip() == "2.9.9 (Claude Code)"
    assert not wrapper_env["log"].exists()  # no proxy, no import


def test_wrapper_optimize_runs_the_cli_under_prefixwise_then_imports(wrapper_env):
    r = _wrap(wrapper_env, "-p", "fix the tests", "--allowedTools", "Bash", PREFIXWISE_MODE="optimize")
    assert r.returncode == 3  # the CLI's own exit code
    assert r.stdout == "agent-stdout\n"  # stdout is the agent's alone
    calls = wrapper_env["log"].read_text().splitlines()
    out = wrapper_env["out"]
    real = str(Path(wrapper_env["env"]["PATH"].split(":")[2]) / "claude")
    assert calls[0] == f"prefixwise run --optimize --ledger {out}/proxy.db -- {real} -p fix the tests --allowedTools Bash"
    assert calls[1] == "claude -p fix the tests --allowedTools Bash base=http://127.0.0.1:9"
    assert calls[2] == f"collect --out {out} --writer wrapper --mode optimize --proxy-ledger {out}/proxy.db"
    w = json.loads((out / "wrapper.json").read_text())
    assert w["mode"] == "optimize" and w["real_claude"] == real and w["claude_version"] == "2.9.9 (Claude Code)"


def test_wrapper_off_runs_the_cli_plainly_and_still_imports(wrapper_env):
    r = _wrap(wrapper_env, "-p", "x")
    assert r.returncode == 3
    calls = wrapper_env["log"].read_text().splitlines()
    assert calls == ["claude -p x base=none", f"collect --out {wrapper_env['out']} --writer wrapper --mode off"]


def test_wrapper_without_prefixwise_never_blocks_the_agent(wrapper_env):
    env_path = wrapper_env["env"]["PATH"].replace(f"{wrapper_env['pw_bin']}:", "")
    r = _wrap(wrapper_env, "-p", "x", PREFIXWISE_MODE="optimize", PATH=env_path)
    assert r.returncode == 3 and "prefixwise not on PATH" in r.stderr
    w = json.loads((wrapper_env["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and w["asked"] == "optimize"


# -- the runner, with no network ---------------------------------------------------------------

class FakeJetty:
    """Answers the runner's calls like Jetty would, and records them."""

    def __init__(self, cost=0.01, polls_until_done=1, echo_token_in_errors=False):
        self.calls = []
        self.cost = cost
        self.polls_until_done = polls_until_done
        self.echo = echo_token_in_errors
        self.started = 0
        self.polled: dict = {}

    def __call__(self, method, url, headers, data):
        self.calls.append((method, url, dict(headers), data))
        assert headers.get("Authorization") == "Bearer " + TOKEN  # the token is used, on the wire only
        path = url.split("flows-api.jetty.io", 1)[1]
        if path == "/api/v1/sandbox/upload":
            return 200, json.dumps({"upload_id": "u1", "file_paths": ["ws/_sandbox_uploads/u1/ledgerlite-task.zip"],
                                    "count": 1}).encode()
        if path.startswith("/api/v1/run/"):
            self.started += 1
            return 200, json.dumps({"workflow_id": f"ws-task--t{self.started:04d}", "metadata": {}}).encode()
        if path.endswith("/labels"):
            return 200, b"{}"
        if "/trajectory/" in path:
            tid = path.rsplit("/", 1)[1]
            self.polled[tid] = self.polled.get(tid, 0) + 1
            if self.echo and self.polled[tid] == 1:  # a server that echoes the request headers in its error
                return 500, f"busy; you sent Authorization: Bearer {TOKEN}".encode()
            if self.polled[tid] < self.polls_until_done:
                return 200, json.dumps({"status": "running"}).encode()
            return 200, json.dumps({
                "status": "completed", "attributes": {"verdict": "pass"},
                "steps": {"run": {"outputs": {"success": True, "usage": {"estimated_cost_usd": self.cost},
                                              "results_files": [
                                                  {"path": f"ws/task/0000/{tid}/results/prefixwise/summary.json"},
                                                  {"path": f"ws/task/0000/{tid}/results/project/x.py"}]}}},
            }).encode()
        if path.startswith("/api/v1/file/"):
            return 200, json.dumps({"writer": "wrapper", "prompt_tokens": 100, "cached_tokens": 90,
                                    "cost_usd": self.cost}).encode()
        return 404, b"not found"


def run_main(argv, send, tmp_path, monkeypatch, token=TOKEN):
    monkeypatch.setattr(rb, "RUNS", tmp_path / "runs")
    if token:
        monkeypatch.setenv("JETTY_API_TOKEN", token)
    else:
        monkeypatch.delenv("JETTY_API_TOKEN", raising=False)
    clock = {"t": 1_000_000.0}

    def sleep(s):
        clock["t"] += max(s, 1)

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = rb.main(argv, send=send, sleep=sleep, now=lambda: clock["t"])
    return code, out.getvalue(), err.getvalue()


def _never(*a):
    raise AssertionError("a dry run sent a request")


def test_dry_run_prints_every_request_and_sends_nothing(tmp_path, monkeypatch):
    code, out, err = run_main(["run", "--workspace", "ws", "--arms", "A,B", "-n", "2", "--dry-run"], _never,
                              tmp_path, monkeypatch)
    assert code == 0, err
    assert "POST https://flows-api.jetty.io/api/v1/sandbox/upload" in out
    assert out.count("POST https://flows-api.jetty.io/api/v1/run/ws/prefixwise-cache-bench") == 4
    assert out.index("# A #1") < out.index("# B #1") < out.index("# A #2")  # interleaved
    assert '"PREFIXWISE_MODE": "optimize"' in out and '"image": "ghcr.io/REPLACE_ME' in out
    assert "GET https://flows-api.jetty.io/api/v1/db/trajectory/ws/prefixwise-cache-bench/<trajectory_id>" in out
    assert "a real run refuses it" in out
    assert TOKEN not in out + err and "<JETTY_API_TOKEN, not shown>" in out
    assert not (tmp_path / "runs").exists()  # nothing written


def test_dry_run_needs_no_token_and_a_real_run_does(tmp_path, monkeypatch):
    code, out, _ = run_main(["deploy", "--workspace", "ws", "--dry-run"], _never, tmp_path, monkeypatch, token=None)
    assert code == 0 and "PUT https://flows-api.jetty.io/api/v1/tasks/ws/prefixwise-cache-bench" in out
    assert '"runbook_evals_version": 2' in out
    code, _, err = run_main(["run", "--workspace", "ws", "--arms", "A", "-n", "1"], _never, tmp_path, monkeypatch,
                            token=None)
    assert code == 2 and "JETTY_API_TOKEN" in err


def arms_file(tmp_path) -> Path:
    p = tmp_path / "arms.json"
    p.write_text(json.dumps({"A": {"label": "a", "init_params": {}},
                             "B": {"label": "b", "fixes_on": True,
                                   "init_params": {"snapshot": "", "image": "ghcr.io/me/img:1",
                                                   "agent_env": {"PREFIXWISE_MODE": "optimize"}}}}))
    return p


def test_a_run_saves_records_and_never_prints_or_writes_the_token(tmp_path, monkeypatch):
    jetty = FakeJetty(polls_until_done=3, echo_token_in_errors=True)
    out_dir = tmp_path / "out"
    code, out, err = run_main(["run", "--workspace", "ws", "--task", "task", "--arms", "A,B", "-n", "1",
                               "--arms-file", str(arms_file(tmp_path)), "--out", str(out_dir),
                               "--poll-seconds", "1"], jetty, tmp_path, monkeypatch)
    assert code == 0, err
    m = json.loads((out_dir / "manifest.json").read_text())
    assert [r["status"] for r in m["runs"]] == ["completed", "completed"]
    rec = json.loads((out_dir / "B" / "01-t0002" / "run.json").read_text())
    assert rec["verdict"] == "pass" and rec["telemetry"]["estimated_cost_usd"] == 0.01
    assert rec["telemetry"]["_paths"]["estimated_cost_usd"] == "steps.run.outputs.usage.estimated_cost_usd"
    assert rec["files"] == ["prefixwise/summary.json"]  # the project's own files are not downloaded
    run_body = json.loads([c for c in jetty.calls if "/api/v1/run/" in c[1]][1][3])
    assert run_body["init_params"]["image"] == "ghcr.io/me/img:1"
    assert run_body["init_params"]["file_paths"] == ["ws/_sandbox_uploads/u1/ledgerlite-task.zip"]
    written = "".join(p.read_text() for p in out_dir.rglob("*") if p.is_file())
    assert TOKEN not in out + err + written
    assert "Bearer <JETTY_API_TOKEN>" in written  # the server's echo was kept, with the value scrubbed


def test_caps_refuse_a_plan_that_does_not_fit(tmp_path, monkeypatch):
    jetty = FakeJetty()
    base = ["run", "--workspace", "ws", "--arms", "A,B", "--arms-file", str(arms_file(tmp_path)),
            "--out", str(tmp_path / "o")]
    code, _, err = run_main(base + ["-n", "6", "--max-runs", "10"], jetty, tmp_path, monkeypatch)
    assert code == 2 and "--max-runs is 10" in err
    code, _, err = run_main(base + ["-n", "2", "--usd-per-run", "1.0", "--max-usd", "3.5"], jetty, tmp_path,
                            monkeypatch)
    assert code == 2 and "over --max-usd 3.50" in err
    code, _, err = run_main(base + ["-n", "1", "--model", "some-unpriced-model"], jetty, tmp_path, monkeypatch)
    assert code == 2 and "--usd-per-run" in err
    assert jetty.calls == []  # nothing sent for a plan that does not fit
    assert rb.ceiling_usd("claude-haiku-5-5") == 0.25 and rb.ceiling_usd("anthropic/claude-sonnet-5") == 5.0


def test_cost_cap_stops_new_runs_when_jetty_reports_more_than_expected(tmp_path, monkeypatch):
    jetty = FakeJetty(cost=1.0)  # each run costs twice the ceiling below
    code, out, err = run_main(["run", "--workspace", "ws", "--arms", "A,B", "-n", "2", "--arms-file",
                               str(arms_file(tmp_path)), "--out", str(tmp_path / "o"), "--usd-per-run", "0.5",
                               "--max-usd", "2.0", "--concurrency", "1"], jetty, tmp_path, monkeypatch)
    assert code == 0, err
    assert jetty.started == 2  # $1 + $1 spent; a third run could take it past $2
    assert "Not starting the 2 remaining run(s): --max-usd 2.00" in out
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert len(m["runs"]) == 2 and m["stopped"].startswith("--max-usd")


def test_failed_launches_count_toward_max_runs(tmp_path, monkeypatch):
    def failing(method, url, headers, data):
        if "/sandbox/upload" in url:
            return 200, json.dumps({"file_paths": ["p"]}).encode()
        return 503, b"busy"
    calls = []

    def send(*a):
        calls.append(a)
        return failing(*a)

    code, out, _ = run_main(["run", "--workspace", "ws", "--arms", "A,B", "-n", "3", "--arms-file",
                               str(arms_file(tmp_path)), "--out", str(tmp_path / "o")], send, tmp_path, monkeypatch)
    assert code == 0
    assert sum("/api/v1/run/" in c[1] for c in calls) == 3  # stops after three failures in a row
    assert "three launches in a row failed" in out


# -- analyze -----------------------------------------------------------------------------------

def _summary(writer, prompt, cached, cost, avoidable, causes=(), proxy=None):
    s = {"writer": writer, "requests": 20, "prompt_tokens": prompt, "cached_tokens": cached, "cost_usd": cost,
         "avoidable_tokens": int(avoidable * 1e6), "avoidable_cost_usd": avoidable,
         "causes": [{"cause": c, "requests": 1, "avoidable_tokens": 1000, "avoidable_cost_usd": v,
                     "proxy_fix": fx} for c, v, fx in causes]}
    if proxy is not None:
        s["proxy"] = proxy
    return s


def _run(root, arm, i, status="completed", verdict="pass", jetty_cost=None, files=None, check_line=None):
    d = root / arm / f"{i:02d}-t{arm}{i}"
    (d / "files" / "prefixwise").mkdir(parents=True)
    rec = {"arm": arm, "index": i, "trajectory_id": f"t{arm}{i}", "status": status, "verdict": verdict,
           "step_success": status == "completed", "telemetry": {"estimated_cost_usd": jetty_cost, "_paths": {}}}
    (d / "run.json").write_text(json.dumps(rec))
    traj = {"status": status}
    if check_line is not None:  # how Jetty keeps check output: inside JSON strings
        (d / "files" / "code_checks.json").write_text(json.dumps(
            {"checks": [{"id": "prefixwise-summary", "output": "collecting...\n" + check_line + "\n"}]}))
    (d / "trajectory.json").write_text(json.dumps(traj))
    for name, data in (files or {}).items():
        (d / "files" / "prefixwise" / name).write_text(json.dumps(data))
    return d


def fixture_runs(root: Path) -> Path:
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({
        "workspace": "ws", "task": "task", "arms": ["A", "B"], "model": "claude-haiku-5-5",
        "arm_config": {"A": {"label": "baseline"}, "B": {"label": "fixes on", "fixes_on": True}},
        "runs": [{"arm": "A", "index": 5, "status": "launch_failed", "error": "HTTP 503"}]}))
    ttl = ("ttl_expired", 0.001, None)
    tools = ("tool_reserialize", 0.004, "canonical_tools")
    line = "PREFIXWISE_SUMMARY " + json.dumps(_summary("jetty-check", 1000, 800, 0.05, 0.006, [tools, ttl]))
    # A1: passed; the check's summary line (complete) wins over the agent's own (partial) report
    _run(root, "A", 1, check_line=line,
         files={"summary.json": _summary("agent-step", 900, 700, 0.04, 0.001)})
    # A2: completed, verdict fail; only the agent's own report
    _run(root, "A", 2, verdict="fail", files={"summary.json": _summary("agent-step", 1000, 600, 0.07, 0.002, [ttl])})
    # A3: the run failed (no verdict, no files)
    _run(root, "A", 3, status="failed", verdict=None)
    # A4: passed, no Prefixwise output at all: Jetty's estimate only
    _run(root, "A", 4, jetty_cost=0.06)
    proxy = {"requests": 20, "prompt_tokens": 1000, "cached_tokens": 900, "causes": []}
    opt = {"wrapper": "prefixwise-jetty", "mode": "optimize"}
    _run(root, "B", 1, files={"summary.json": _summary("wrapper", 1000, 950, 0.03, 0.0, proxy=proxy),
                              "wrapper.json": opt})
    _run(root, "B", 2, files={"summary.json": _summary("wrapper", 1000, 950, 0.03, 0.0, proxy=proxy),
                              "wrapper.json": opt})
    # B3: Jetty bypassed the wrapper: no wrapper.json, so it is not a "fixes on" run
    _run(root, "B", 3, files={"summary.json": _summary("agent-step", 1000, 500, 0.09, 0.004)})
    return root


def test_analyze_compares_arms_with_failed_and_unreported_runs(tmp_path, capsys):
    root = fixture_runs(tmp_path / "runs")
    runs = an.load_runs(root)
    assert {(r["arm"], r["index"]): r["pw_source"] for r in runs}[("A", 1)] == "jetty-check"
    text, data = an.render(root, runs, None, None)
    a, b = data["arms"]["A"], data["arms"]["B"]
    assert (a["runs"], a["passed"], a["run_failed"]) == (5, 2, 2)  # A3 failed, A5 never launched
    assert a["with_pw"] == 2 and a["sources"] == {"wrapper": 0, "jetty-check": 1, "agent-step": 1}
    assert a["cache_read_share"] == pytest.approx(1400 / 2000)
    assert a["cost_mean"] == pytest.approx((0.05 + 0.07 + 0.06) / 3)  # A4 priced by Jetty's estimate
    assert a["unknown_cost"] == 2 and a["cost_per_success"] == pytest.approx(0.18 / 2)
    assert a["avoidable_cost_mean"] == pytest.approx(0.004)
    assert a["addressable_cost_mean"] == pytest.approx(0.002)  # only tool_reserialize has a proxy fix
    assert a["causes"][0][0] == "tool_reserialize"
    assert (b["runs"], b["passed"]) == (2, 2) and b["cost_mean"] == pytest.approx(0.03)
    c = data["comparison"]
    assert c["predicted_per_run"] == pytest.approx(0.004)
    assert c["realised_per_run"] == pytest.approx(0.06 - 0.03)
    assert "B #3 (tB3) left out: the wrapper did not run" in text
    assert "at least $0.0900" in text  # unknown costs make cost per success a lower bound
    assert "| cache-read share of prompt tokens | 70.0% | 95.0% |" in text
    assert an.main([str(root), "--write"]) == 0
    assert (root / "comparison.md").read_text() == text
    assert "Predicted against realised (A to B)" in capsys.readouterr().out


def test_analyze_reads_the_line_the_collector_really_prints(tmp_path):
    projects = synthetic_log(tmp_path / "claude")
    r = subprocess.run([sys.executable, "-I", str(KIT / "image" / "pw_collect.py"), "--summary-only",
                        "--writer", "jetty-check", "--logs", str(projects), "--only-given"],
                       capture_output=True, text=True, timeout=180, env=collector_env())
    root = tmp_path / "runs"
    root.mkdir()
    _run(root, "A", 1, check_line=r.stdout.strip().splitlines()[-1])
    (run,) = an.load_runs(root)
    assert run["pw_source"] == "jetty-check" and run["pw"]["requests"] == 12 and run["cost"] > 0


def test_analyze_without_runs_says_so(tmp_path, capsys):
    assert an.main([str(tmp_path)]) == 1
    assert "No runs" in capsys.readouterr().err
