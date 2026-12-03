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

def test_the_summary_check_is_bounded_well_inside_the_check_timeout():
    runbook = (KIT / "RUNBOOK.md").read_text()
    check = fence(runbook, "prefixwise-summary")
    outer = int(re.search(r"\btimeout (\d+) python3", check).group(1))
    deadline = int(re.search(r"--deadline (\d+)", check).group(1))
    assert deadline < outer < rb.frontmatter(runbook)["code_checks_timeout_sec"]


def test_task_workflow_from_the_runbook():
    text = (KIT / "RUNBOOK.md").read_text()
    wf = rb.task_workflow(text)
    init, run = wf["init_params"], wf["step_configs"]["run"]
    assert init["instruction"] == text and init["agent"] == "claude-code"
    # the free plan's default: Jetty's OpenRouter-compatible gateway, a Haiku model through it
    assert init["model"] == "anthropic/claude-haiku-5.5" and init["model_provider"] == "openrouter"
    assert init["snapshot"] == "python312-uv" and init["runbook_evals_version"] == 2
    assert init["code_checks"] == {"sources": [], "timeout_sec": 300} and init["strict_evaluation"] is False
    assert run["activity"] == "runbook" and run["timeout_sec"] == 900 and wf["steps"] == ["run"]


# -- the collector on a Claude Code log --------------------------------------------------------

def synthetic_log(root: Path, model="claude-haiku-5-5") -> Path:
    from test_import_claude_code import Log, usage
    lg = Log(ids="j")
    lg.user(0)
    lg.reply(4, usage(w5=18000), model=model, ttl="5m")
    for i in range(1, 12):
        lg.user(10 * i)
        lg.reply(10 * i + 3, usage(read=18000 + 800 * i, w5=800), model=model, ttl="5m")
    projects = root / "projects"
    lg.write(projects / "-app" / "0b6c1f7e-4d1a-4c55-9a77-3f0e2b1c9d10.jsonl")  # Claude Code's layout
    return projects


def collector_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PREFIXWISE_PRICES"}
    return {**env, "PW_COLLECT_PREFIXWISE": f"{sys.executable} -m prefixwise", "PYTHONPATH": str(ROOT / "src")}


def collect(*args, env=None, timeout=180):
    return subprocess.run([sys.executable, "-I", str(KIT / "image" / "pw_collect.py"), *args],
                          capture_output=True, text=True, timeout=timeout, env=env or collector_env(), check=False)


def test_collector_imports_a_claude_code_log_into_the_results_folder(tmp_path):
    projects = synthetic_log(tmp_path / "claude")
    out = tmp_path / "app" / "results" / "prefixwise"
    r = collect("--out", str(out), "--writer", "wrapper", "--logs", str(projects), "--only-given")
    assert r.returncode == 0, r.stderr
    for name in ("report.json", "share.txt", "summary.json", "meta.json", "import.json", "claude-code.db"):
        assert (out / name).exists(), name
    report = json.loads((out / "report.json").read_text())  # exactly `prefixwise report --json`
    s = report["findings"]["summary"]
    assert s["requests"] == 12 and s["prompt_tokens"] > 0 and s["cost_usd"] > 0
    assert "from cache" in (out / "share.txt").read_text()  # `prefixwise report --share`
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cached_tokens"] == s["cached_tokens"] and summary["writer"] == "wrapper"
    assert summary["errors"] == 0 and summary["fix_addressable"] == {"tokens": 0, "cost_usd": 0}
    assert json.loads((out / "meta.json").read_text())["log_roots"] == [str(projects)]
    line = an.summary_lines(r.stdout)
    assert line and line[0]["prompt_tokens"] == s["prompt_tokens"]


def test_openrouter_model_ids_are_priced_through_aliases(tmp_path):
    """Through Jetty's OpenRouter-compatible gateway the model id is anthropic/claude-haiku-5.5 (dotted).
    Prefixwise 0.13.1's table has claude-haiku-5-5 only, so the kit (pinned to it) needs the aliases. The
    table after #248 reads the dotted id itself, and the aliases give the same cost."""
    from prefixwise.importers import import_claude_code
    from prefixwise.ledger import Ledger
    from prefixwise.pricing import PriceTable
    dotted = synthetic_log(tmp_path / "or", model="anthropic/claude-haiku-5.5")
    led = Ledger(str(tmp_path / "bare.db"))
    import_claude_code(dotted, led, prices=PriceTable.load(""))
    with led.reader() as c:
        assert c.execute("SELECT COUNT(*) FROM entries WHERE cost IS NULL").fetchone()[0] == 0  # no gap (#248)
        bare = c.execute("SELECT SUM(cost) FROM entries").fetchone()[0]
    dashed = synthetic_log(tmp_path / "direct")
    a = collect("--out", str(tmp_path / "a"), "--writer", "wrapper", "--logs", str(dotted), "--only-given")
    b = collect("--out", str(tmp_path / "b"), "--writer", "wrapper", "--logs", str(dashed), "--only-given")
    sa, sb = an.summary_lines(a.stdout)[-1], an.summary_lines(b.stdout)[-1]
    assert sa["cost_usd"] == pytest.approx(sb["cost_usd"]) and sa["cost_usd"] > 0
    assert sa["requests_priced"] == 12 and sa["unpriced_models"] == []
    assert sa["cost_usd"] == pytest.approx(bare, abs=1e-6)  # the table alone, and through the aliases
    aliases = json.loads((tmp_path / "a" / "price-aliases.json").read_text())["models"]
    assert aliases["claude-haiku-5.5"]["input"] == 0.1


def test_collector_summary_only_writes_nothing_and_never_fails(tmp_path):
    projects = synthetic_log(tmp_path / "claude")
    out = tmp_path / "results"
    r = collect("--out", str(out), "--summary-only", "--writer", "jetty-check", "--logs", str(projects), "--only-given")
    assert r.returncode == 0 and not out.exists()
    assert an.summary_lines(r.stdout)[-1]["requests"] == 12
    # no Prefixwise to be found and no logs: still exit 0, with the reason
    bad = collect("--out", str(out), "--writer", "jetty-check", "--only-given",
                  env={**collector_env(), "PW_COLLECT_PREFIXWISE": "/nonexistent/prefixwise"}, timeout=60)
    assert bad.returncode == 0 and "PREFIXWISE_SUMMARY" in bad.stdout


def test_collector_keeps_to_its_deadline(tmp_path):
    slow = tmp_path / "slow-prefixwise"
    slow.write_text("#!/usr/bin/env bash\nsleep 60\n")
    slow.chmod(0o755)
    projects = synthetic_log(tmp_path / "claude")
    import time
    t0 = time.monotonic()
    r = collect("--summary-only", "--writer", "jetty-check", "--deadline", "3", "--logs", str(projects),
                "--only-given", env={**collector_env(), "PW_COLLECT_PREFIXWISE": str(slow)}, timeout=60)
    assert time.monotonic() - t0 < 20 and r.returncode == 0
    line = an.summary_lines(r.stdout)[-1]
    assert line["errors"] >= 1 and "Timeout" in line["first_error"]


# -- the wrapper -------------------------------------------------------------------------------

def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def wrapper_env(tmp_path):
    bin_real, bin_pw, bin_wrap = tmp_path / 'npm "bin\\x', tmp_path / "pw-bin", tmp_path / "opt-bin"
    for d in (bin_real, bin_pw, bin_wrap):
        d.mkdir()
    log = tmp_path / "calls.log"
    _exe(bin_real / "claude", f'''#!/usr/bin/env bash
if [ "$1" = --version ]; then echo "2.9.9 (Claude Code)"; exit 0; fi
cat > {tmp_path}/stdin.txt
echo "claude $* base=${{ANTHROPIC_BASE_URL:-none}}" >> {log}
if [ -n "${{FAKE_SLEEP:-}}" ]; then
  trap 'kill $! 2>/dev/null; echo term >> {log}; exit 143' TERM
  echo started >> {log}
  sleep 30 >/dev/null 2>&1 & wait  # (its own output closed, so it holds no pipe open)
fi
echo agent-stdout
exit 3
''')
    # a stand-in for `prefixwise run`: records how it was called, then runs the command after --
    _exe(bin_pw / "prefixwise", f'''#!/usr/bin/env bash
echo "prefixwise $*" >> {log}
if [ -n "${{FAKE_PW_REFUSE:-}}" ]; then echo "refused" >&2; exit 2; fi
while [ "$1" != -- ]; do shift; done; shift
ANTHROPIC_BASE_URL=http://127.0.0.1:9 "$@"
''')
    collector = tmp_path / "collect.py"
    collector.write_text(f"import sys\nopen({str(log)!r}, 'a').write('collect ' + ' '.join(sys.argv[1:]) + '\\n')\n")
    shutil.copy(KIT / "image" / "claude-wrapper.sh", bin_wrap / "claude")
    (bin_wrap / "claude").chmod(0o755)
    out = tmp_path / "results" / "prefixwise"
    env = {"PATH": f"{bin_wrap}:{bin_pw}:{bin_real}:/usr/bin:/bin", "PREFIXWISE_OUT": str(out),
           "PREFIXWISE_COLLECT": str(collector), "HOME": str(tmp_path)}
    return {"env": env, "log": log, "out": out, "wrapper": bin_wrap / "claude", "pw_bin": bin_pw,
            "real": str(bin_real / "claude"), "tmp": tmp_path}


def _wrap(w, *args, stdin="", **env):
    return subprocess.run([str(w["wrapper"]), *args], env={**w["env"], **env}, capture_output=True,
                          text=True, timeout=60, input=stdin, check=False)


def test_wrapper_passes_non_session_calls_straight_through(wrapper_env):
    r = _wrap(wrapper_env, "--version", PREFIXWISE_MODE="optimize")
    assert r.returncode == 0 and r.stdout.strip() == "2.9.9 (Claude Code)"
    assert not wrapper_env["log"].exists()  # no proxy, no import


def test_wrapper_optimize_runs_the_cli_under_prefixwise_then_imports(wrapper_env):
    r = _wrap(wrapper_env, "-p", "fix the tests", "--allowedTools", "Bash", PREFIXWISE_MODE="optimize")
    assert r.returncode == 3  # the CLI's own exit code
    assert r.stdout == "agent-stdout\n"  # stdout is the agent's alone
    calls = wrapper_env["log"].read_text().splitlines()
    out, real = wrapper_env["out"], wrapper_env["real"]
    assert calls[0] == f"collect --write-price-aliases {out}/price-aliases.json"
    assert calls[1].startswith(f"prefixwise run --optimize --ledger {out}/proxy.db -- bash -c ")
    assert calls[1].endswith(f"{real} -p fix the tests --allowedTools Bash")
    assert calls[2] == "claude -p fix the tests --allowedTools Bash base=http://127.0.0.1:9"
    assert calls[3] == f"collect --out {out} --writer wrapper --mode optimize --deadline 240 --proxy-ledger {out}/proxy.db"
    w = json.loads((out / "wrapper.json").read_text())  # escaped: the path has a quote and a backslash
    assert w["mode"] == "optimize" and w["real_claude"] == real and w["claude_version"] == "2.9.9 (Claude Code)"
    assert w["exit_code"] == 3 and not (out / ".cli-started").exists()


def test_wrapper_off_runs_the_cli_plainly_and_still_imports(wrapper_env):
    r = _wrap(wrapper_env, "-p", "x")
    assert r.returncode == 3
    calls = wrapper_env["log"].read_text().splitlines()
    assert calls == ["claude -p x base=none", f"collect --out {wrapper_env['out']} --writer wrapper --mode off --deadline 240"]


def test_wrapper_keeps_stdin_for_the_cli(wrapper_env):
    _wrap(wrapper_env, "-p", "x", stdin="the prompt on stdin\n", PREFIXWISE_MODE="optimize")
    assert (wrapper_env["tmp"] / "stdin.txt").read_text() == "the prompt on stdin\n"
    _wrap(wrapper_env, "-p", "y", stdin="again\n")
    assert (wrapper_env["tmp"] / "stdin.txt").read_text() == "again\n"


def test_wrapper_passes_a_term_on_and_still_imports(wrapper_env):
    import signal
    import time
    p = subprocess.Popen([str(wrapper_env["wrapper"]), "-p", "x"], env={**wrapper_env["env"], "FAKE_SLEEP": "1"},
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    log = wrapper_env["log"]
    deadline = time.monotonic() + 60  # generous: under load the fake CLI can take a while to start
    while not (log.exists() and "started" in log.read_text()):
        assert time.monotonic() < deadline and p.poll() is None, "the fake CLI never started"
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=30)
    calls = log.read_text().splitlines()
    assert "term" in calls  # the CLI got the TERM
    assert calls[-1].startswith("collect --out")  # and the import still ran
    assert p.returncode == 143


def test_wrapper_without_prefixwise_never_blocks_the_agent(wrapper_env):
    env_path = wrapper_env["env"]["PATH"].replace(f"{wrapper_env['pw_bin']}:", "")
    r = _wrap(wrapper_env, "-p", "x", PREFIXWISE_MODE="optimize", PATH=env_path)
    assert r.returncode == 3 and "prefixwise not on PATH" in r.stderr
    w = json.loads((wrapper_env["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and w["asked"] == "optimize"


def test_wrapper_runs_the_cli_plainly_when_prefixwise_run_refuses(wrapper_env):
    r = _wrap(wrapper_env, "-p", "x", PREFIXWISE_MODE="observe", FAKE_PW_REFUSE="1")
    assert r.returncode == 3 and "exited 2 without starting the CLI" in r.stderr
    calls = wrapper_env["log"].read_text().splitlines()
    assert "claude -p x base=none" in calls
    w = json.loads((wrapper_env["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and w["asked"] == "observe" and "without starting" in w["note"]


# -- the runner, with no network ---------------------------------------------------------------

class FakeJetty:
    """Answers the runner's calls like Jetty would, and records them."""

    def __init__(self, cost=0.01, polls_until_done=1, echo_token_in_errors=False, workflow=None, extra_paths=(),
                 prefix="ws/task", token=TOKEN, leak=None, flat=False, honour_agent=True):
        self.token = token
        self.flat = flat  # the storage layout the first live run showed: <id>.runbook.<n>.app--results--<file>
        self.honour_agent = honour_agent  # whether a run's agent override takes
        self.bodies: dict = {}
        self.leak = leak  # a "real" key a proxy injected, which a careless server echoes everywhere
        self.calls = []
        self.cost = cost
        self.polls_until_done = polls_until_done
        self.echo = echo_token_in_errors
        self.workflow = workflow
        self.extra_paths = list(extra_paths)
        self.prefix = prefix
        self.started = 0
        self.polled: dict = {}

    def __call__(self, method, url, headers, data):
        self.calls.append((method, url, dict(headers), data))
        assert headers.get("Authorization") == "Bearer " + self.token  # the token is used, on the wire only
        path = url.split("flows-api.jetty.io", 1)[1]
        if path == "/api/v1/sandbox/upload":
            return 200, json.dumps({"upload_id": "u1", "file_paths": ["ws/_sandbox_uploads/u1/ledgerlite-task.zip"],
                                    "count": 1}).encode()
        if path.startswith("/api/v1/run/"):
            self.started += 1
            wid = self.workflow(self.started) if self.workflow else f"ws-task--t{self.started:04d}"
            self.bodies[wid.rsplit("--", 1)[-1]] = json.loads(data)["init_params"]
            return 200, json.dumps({"workflow_id": wid, "metadata": {}}).encode()
        if path.endswith("/labels"):
            return 200, b"{}"
        if path.startswith("/api/v1/db/trajectories/"):
            return 200, json.dumps({"trajectories": [{"trajectory_id": "abc123", "status": "running"},
                                                     {"trajectory_id": "../../x"}], "total": 2}).encode()
        if "/trajectory/" in path:
            tid = path.rsplit("/", 1)[1]
            self.polled[tid] = self.polled.get(tid, 0) + 1
            if self.echo and self.polled[tid] == 1:  # a server that echoes the request headers in its error
                return 500, f"busy; you sent Authorization: Bearer {self.leak or TOKEN}".encode()
            if self.polled[tid] < self.polls_until_done:
                return 200, json.dumps({"status": "running"}).encode()
            if self.flat:
                names = ["agent--config.toml", "app--results--code_checks.json", "app--assets--tools--pw_collect.py",
                         "app--results--prefixwise--summary.json", "app--results--project--ledgerlite--__init__.py"]
                files = [{"path": f"{self.prefix}/0000/{tid}.runbook.{n:04d}.{name}"} for n, name in enumerate(names)]
            else:
                base = f"{self.prefix}/0000/{tid}/results"
                files = [{"path": f"{base}/prefixwise/summary.json"},
                         {"path": f"{base}/project/ledgerlite/__init__.py"}, {"path": f"{base}/code_checks.json"}]
            files += [{"path": p} for p in self.extra_paths]
            sent = self.bodies.get(tid, {}) if self.honour_agent else {}
            runtime = {"agent": sent.get("agent", "claude-code"),
                       "model": sent.get("model", "anthropic/claude-haiku-5.5"),
                       "model_provider": sent.get("model_provider", "openrouter"), "snapshot": "python312-uv"}
            return 200, json.dumps({
                "status": "completed", "attributes": {"verdict": "pass", "runtime": runtime},
                "debug": f"key {self.leak or ''}",
                "steps": {"run": {"outputs": {"success": True, "usage": {"estimated_cost_usd": self.cost},
                                              "runtime": runtime, "results_files": files}}},
            }).encode()
        if path.startswith("/api/v1/file/"):
            return 200, json.dumps({"writer": "wrapper", "prompt_tokens": 100, "cached_tokens": 90,
                                    "cost_usd": self.cost, "note": f"Authorization: Bearer {self.leak or 'x'}"}).encode()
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
    assert "a real run would refuse" in out and "via openrouter" in out
    assert TOKEN not in out + err and "<JETTY_API_TOKEN, not shown>" in out
    assert not (tmp_path / "runs").exists()  # nothing written


def test_free_plan_and_provider_settings(tmp_path, monkeypatch):
    code, out, _ = run_main(["run", "--workspace", "ws", "--plan", "free", "--dry-run"], _never, tmp_path, monkeypatch)
    assert code == 0 and "Plan: 8 runs (A_observe, B x 4)" in out and "--max-runs 8" in out
    code, out, _ = run_main(["run", "--workspace", "ws", "--plan", "free-smoke", "--dry-run"], _never, tmp_path,
                            monkeypatch)
    assert code == 0 and "Plan: 1 runs (A x 1)" in out  # the first run needs no image
    assert '"image"' not in out and "would refuse" not in out
    code, out, _ = run_main(["run", "--workspace", "ws", "--plan", "observe-smoke", "--dry-run"], _never, tmp_path,
                            monkeypatch)
    assert code == 0 and "Plan: 1 runs (A_observe x 1)" in out
    code, out, _ = run_main(["run", "--workspace", "ws", "--plan", "free", "--arms", "A", "--provider", "anthropic",
                             "--dry-run"], _never, tmp_path, monkeypatch)
    assert code == 0 and "Plan: 4 runs (A x 4)" in out and "model claude-haiku-5-5 via anthropic" in out
    assert '"model_provider": "anthropic"' in out and '"model": "claude-haiku-5-5"' in out


def test_dry_run_needs_no_token_and_a_real_run_does(tmp_path, monkeypatch):
    code, out, _ = run_main(["deploy", "--workspace", "ws", "--dry-run"], _never, tmp_path, monkeypatch, token=None)
    assert code == 0 and "PUT https://flows-api.jetty.io/api/v1/tasks/ws/prefixwise-cache-bench" in out
    assert '"runbook_evals_version": 2' in out and '"is_chat_flow": true' in out
    code, _, err = run_main(["run", "--workspace", "ws", "--arms", "A", "-n", "1"], _never, tmp_path, monkeypatch,
                            token=None)
    assert code == 2 and "JETTY_API_TOKEN" in err


@pytest.mark.parametrize("plan", ["free", "observe-smoke"])
def test_image_plans_refuse_until_an_image_is_given(tmp_path, monkeypatch, plan):
    code, _, err = run_main(["run", "--workspace", "ws", "--plan", plan, "--out", str(tmp_path / "o")], _never,
                            tmp_path, monkeypatch)
    assert code == 2 and "Refusing, nothing sent" in err and "--image ghcr.io/<owner>/prefixwise-jetty:<tag>" in err
    assert "A_observe" in err and "make the package public" in err
    code, _, err = run_main(["run", "--workspace", "ws", "--plan", plan, "--image", "ghcr.io/me/img:latest",
                             "--out", str(tmp_path / "o")], _never, tmp_path, monkeypatch)
    assert code == 2 and "not latest" in err
    jetty = FakeJetty()
    code, _, err = run_main(["run", "--workspace", "ws", "--task", "task", "--plan", plan, "--image",
                             "ghcr.io/me/prefixwise-jetty:0.13.0-1", "--out", str(tmp_path / "o"), "--poll-seconds", "1"],
                            jetty, tmp_path, monkeypatch)
    assert code == 0, err
    body = json.loads([c for c in jetty.calls if "/api/v1/run/" in c[1]][0][3])
    assert body["init_params"]["image"] == "ghcr.io/me/prefixwise-jetty:0.13.0-1"
    assert body["init_params"]["snapshot"] == ""


def test_free_smoke_runs_arm_a_with_no_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # outside the repo: the hint names analyze.py by its full path
    jetty = FakeJetty()
    code, out, err = run_main(["run", "--workspace", "ws", "--task", "task", "--plan", "free-smoke", "--out",
                             str(tmp_path / "o"), "--poll-seconds", "1"], jetty, tmp_path, monkeypatch)
    assert code == 0, err
    runs = [json.loads(c[3]) for c in jetty.calls if "/api/v1/run/" in c[1]]
    assert len(runs) == 1 and "image" not in runs[0]["init_params"]
    assert f"Next: python3 -I {rb.HERE / 'analyze.py'} " in out and "../" not in out


def test_the_image_workflow_is_manual_hardened_and_injection_free():
    wf = (ROOT / ".github" / "workflows" / "jetty-image.yml").read_text()
    assert "on:\n  workflow_dispatch:" in wf and "pull_request" not in wf and "push:" not in wf
    assert "if: github.ref == format('refs/heads/{0}', github.event.repository.default_branch)" in wf
    assert "persist-credentials: false" in wf and "timeout-minutes: 45" in wf  # a SWE-bench base is ~4 GB
    assert "permissions:\n  contents: read\n  packages: write" in wf
    assert wf.index("docker build") < wf.index("docker login")  # no credential during the build
    assert "RepoDigests" in wf and "GITHUB_STEP_SUMMARY" in wf
    # expressions only as env values (or the job's if), never pasted into a script
    for line in wf.splitlines():
        if "${{" in line:
            assert re.match(r"^\s+[A-Z]+: \$\{\{ [A-Za-z_.]+ \}\}$", line), line


def arms_file(tmp_path) -> Path:
    p = tmp_path / "arms.json"
    p.write_text(json.dumps({"A": {"label": "a", "init_params": {}},
                             "B": {"label": "b", "fixes_on": True,
                                   "init_params": {"snapshot": "", "image": "ghcr.io/me/img:1",
                                                   "agent_env": {"PREFIXWISE_MODE": "optimize"}}}}))
    return p


def _run_args(tmp_path, *extra, out="o"):
    return ["run", "--workspace", "ws", "--task", "task", "--arms-file", str(arms_file(tmp_path)),
            "--out", str(tmp_path / out), "--poll-seconds", "1", *extra]


def test_a_run_saves_records_and_never_prints_or_writes_the_token(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    jetty = FakeJetty(polls_until_done=3, echo_token_in_errors=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()  # an existing folder without a benchmark is fine
    code, out, err = run_main(_run_args(tmp_path, "--arms", "A,B", "-n", "1", out="out"), jetty, tmp_path, monkeypatch)
    assert code == 0, err
    assert f"Next: python3 -I experiments/jetty/analyze.py {out_dir}" in out  # a short hint
    m = json.loads((out_dir / "manifest.json").read_text())
    assert [r["status"] for r in m["runs"]] == ["completed", "completed"]
    rec = json.loads((out_dir / "B" / "01-t0002" / "run.json").read_text())
    assert rec["verdict"] == "pass" and rec["telemetry"]["estimated_cost_usd"] == 0.01
    assert rec["telemetry"]["_paths"]["estimated_cost_usd"] == "steps.run.outputs.usage.estimated_cost_usd"
    assert rec["files"] == ["prefixwise/summary.json", "code_checks.json"]  # not the agent's project
    run_body = json.loads([c for c in jetty.calls if "/api/v1/run/" in c[1]][1][3])
    assert run_body["init_params"]["image"] == "ghcr.io/me/img:1"
    assert run_body["init_params"]["file_paths"] == ["ws/_sandbox_uploads/u1/ledgerlite-task.zip"]
    written = "".join(p.read_text() for p in out_dir.rglob("*") if p.is_file())
    assert TOKEN not in out + err + written
    assert "Bearer <JETTY_API_TOKEN>" in written  # the server's echo was kept, with the value scrubbed
    code, _, err = run_main(_run_args(tmp_path, "--arms", "A", "-n", "1", out="out"), jetty, tmp_path, monkeypatch)
    assert code == 2 and "already holds a benchmark" in err


def test_scrub_redacts_by_pattern_and_leaves_text_alone_with_a_placeholder(monkeypatch):
    for placeholder in ("x", "proxy-injected-placeholder", "placeholder"):
        monkeypatch.setenv("JETTY_API_TOKEN", placeholder)
        text = "experiments --0x1f placeholder proxy-injected-placeholder"
        assert rb.scrub(text) == text  # a short or placeholder value is not hunted in ordinary text
    leaked = "Authorization: Bearer mlc_live_9Qz7Kk2Lm4Np6Rt8 and again mlc_live_9Qz7Kk2Lm4Np6Rt8"
    out = rb.scrub(leaked)
    assert "9Qz7Kk2Lm4Np6Rt8" not in out and "Bearer <redacted>" in out and "mlc_<redacted>" in out
    assert rb.scrub('{"auth": "bearer abc.def-ghi"}') == '{"auth": "bearer <redacted>"}'
    assert rb.scrub("Authorization: Bearer <JETTY_API_TOKEN, not shown>") == \
        "Authorization: Bearer <JETTY_API_TOKEN, not shown>"  # the dry run's own line
    monkeypatch.setenv("JETTY_API_TOKEN", "a-real-looking-token-1234567890")
    assert rb.scrub("x a-real-looking-token-1234567890 y") == "x <JETTY_API_TOKEN> y"


def test_a_key_echoed_by_jetty_is_never_printed_or_saved_with_a_placeholder_token(tmp_path, monkeypatch):
    real = "mlc_" + "realkey" + "A1b2C3d4E5f6G7h8"  # what a proxy injected; the kit never knows it
    jetty = FakeJetty(token="proxy-injected-placeholder", echo_token_in_errors=True, polls_until_done=3, leak=real)
    code, out, err = run_main(_run_args(tmp_path, "--arms", "A", "-n", "1"), jetty, tmp_path, monkeypatch,
                              token="proxy-injected-placeholder")
    assert code == 0, err
    written = "".join(p.read_text(errors="replace") for p in (tmp_path / "o").rglob("*") if p.is_file())
    assert real not in out + err + written and "realkey" not in written
    assert "Bearer <redacted>" in written and "mlc_<redacted>" in written
    assert "experiments" in written or "prefixwise" in written  # ordinary text is intact

    def echoing(method, url, headers, data):  # a launch refused with the headers echoed back
        if "/sandbox/upload" in url:
            return 200, json.dumps({"file_paths": ["p"]}).encode()
        return 400, f"bad request; headers were {{'Authorization': 'Bearer {real}'}}".encode()

    code, out, err = run_main(_run_args(tmp_path, "--arms", "A", "-n", "1", out="o2"), echoing, tmp_path,
                              monkeypatch, token="proxy-injected-placeholder")
    saved = (tmp_path / "o2" / "manifest.json").read_text()
    assert real not in out + err + saved and "Bearer <redacted>" in saved


CURL = 'curl -fsS -H "Authorization: Bearer $JETTY_API_TOKEN" https://example.invalid exited 22'


def test_saved_json_stays_valid_with_secrets_inside_strings(tmp_path, monkeypatch):
    monkeypatch.setenv("JETTY_API_TOKEN", "proxy-injected-placeholder")
    data = {"log": CURL, "note": 'key "mlc_live_AbC123xyz" in quotes', "mlc_live_KeyAsName": [CURL, 'say "Bearer abc\\"']}
    path = tmp_path / "x.json"
    rb.write_json(path, data)
    back = json.loads(path.read_text())  # valid JSON
    assert back["log"] == CURL.replace("$JETTY_API_TOKEN", "<redacted>")
    assert back["note"] == 'key "mlc_<redacted>" in quotes' and "mlc_<redacted>" in back
    assert "AbC123xyz" not in path.read_text() and "KeyAsName" not in path.read_text()
    assert back["mlc_<redacted>"][1] == 'say "Bearer <redacted>\\"'  # the backslash is kept
    raw = json.dumps({"checks": [{"id": "tests-pass", "status": "pass", "output": CURL}]}).encode()
    assert json.loads(rb.scrubbed_download(raw))["checks"][0]["output"] == CURL.replace("$JETTY_API_TOKEN", "<redacted>")
    assert rb.scrubbed_download(b"\xff\xfe binary") == b"\xff\xfe binary"
    # whitespace that JSON escapes (a tab, a newline) is only whitespace once decoded: scrubbing the
    # serialised text would miss these
    rb.write_json(path, {"h": "Authorization: Bearer\tsk-or-v1-TabSecret"})
    assert "TabSecret" not in path.read_text() and json.loads(path.read_text())["h"] == "Authorization: Bearer\t<redacted>"
    raw = json.dumps({"log": "Authorization: Bearer\nsk-or-v1-NewlineSecret"}).encode()
    assert b"NewlineSecret" not in rb.scrubbed_download(raw)
    assert rb.scrub('echo "Bearer abc\\" done') == 'echo "Bearer <redacted>\\" done'  # plain text too


def test_fetch_cancel_and_analyze_work_on_runs_whose_records_quote_a_bearer_header(tmp_path, monkeypatch):
    jetty = FakeJetty(token="proxy-injected-placeholder", polls_until_done=2)

    def send(method, url, headers, data):
        status, body = jetty(method, url, headers, data)
        path = url.split("flows-api.jetty.io", 1)[1]
        if "/trajectory/" in path and status == 200 and b"completed" in body:
            traj = json.loads(body)
            traj.update(error=CURL, log=[CURL, "mlc_live_AbC123xyz"])
            body = json.dumps(traj).encode()
        if path.startswith("/api/v1/file/") and path.endswith("code_checks.json"):
            body = json.dumps({"checks": [{"id": "tests-pass", "status": "pass", "output": CURL}]}).encode()
        return status, body

    code, _, err = run_main(_run_args(tmp_path, "--arms", "A,B", "-n", "1", "--concurrency", "1"), send, tmp_path,
                            monkeypatch, token="proxy-injected-placeholder")
    assert code == 0, err
    d = tmp_path / "o"
    for f in d.rglob("*.json"):
        json.loads(f.read_text())  # every saved file is valid JSON
    assert "AbC123xyz" not in "".join(f.read_text() for f in d.rglob("*.json"))
    m = json.loads((d / "manifest.json").read_text())
    assert m["runs"][0]["error"] == CURL.replace("$JETTY_API_TOKEN", "<redacted>")
    m["runs"][1]["status"] = "running"  # one unfinished, for fetch and cancel to act on
    rb.write_json(d / "manifest.json", m)
    code, _, err = run_main(["fetch", "--run-dir", str(d)], jetty, tmp_path, monkeypatch,
                            token="proxy-injected-placeholder")
    assert code == 0, err
    code, out, err = run_main(["cancel", "--run-dir", str(d)], jetty, tmp_path, monkeypatch,
                              token="proxy-injected-placeholder")
    assert code == 0, err
    (run,) = [r for r in an.load_runs(d) if r["arm"] == "A"]
    assert run["tests_pass"] == "pass" and run["passed"]


def test_workspace_and_task_must_be_plain_ids(tmp_path, monkeypatch):
    for bad in (["--workspace", "../x"], ["--workspace", "ws", "--task", "a/b"], ["--workspace", "ws", "--task", ".."]):
        with pytest.raises(SystemExit):
            run_main(["preflight", *bad, "--dry-run"], _never, tmp_path, monkeypatch)


def test_inside_refuses_what_resolves_outside(tmp_path):
    base = tmp_path / "run"
    base.mkdir()
    assert rb.inside(base, base / "files" / "prefixwise" / "a.json")
    assert not rb.inside(base, base / ".." / "evil.json")
    (tmp_path / "elsewhere").mkdir()
    (base / "link").symlink_to(tmp_path / "elsewhere")
    assert not rb.inside(base, base / "link" / "x.json")


class _AnyServer:
    """A local fake Jetty for preflight: answers GETs, records every request whatever its method."""

    def __init__(self, routes):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        outer = self
        self.seen = []

        class H(BaseHTTPRequestHandler):
            def _any(self):
                outer.seen.append((self.command, self.path))
                body = routes.get(self.path) if self.command == "GET" else None
                code = 200 if body is not None else 404
                data = json.dumps(body if body is not None else {"detail": "not found"}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _any

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_port}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def test_preflight_only_reads_and_never_prints_secrets(tmp_path, monkeypatch, no_proxy):
    monkeypatch.setenv("JETTY_API_TOKEN", "proxy-injected-placeholder")
    secret = "sk-or-" + "v1-trialkey" + "Zz9Yy8Xx7"  # not mlc_-shaped: only the named-field rule hides it
    routes = {
        "/api/v1/trial/prefixwise": {"active": True, "runs_used": 0, "runs_limit": 12, "runs_remaining": 12,
                                     "openrouter_key": secret},
        "/api/v1/models/catalog": {"models": [{"id": "anthropic/claude-haiku-5.5", "providers": ["openrouter"]},
                                              {"id": "anthropic/claude-sonnet-5"}]},
        "/api/v1/tasks/prefixwise/prefixwise-cache-bench": {"workflow": {"init_params": {
            "agent": "claude-code", "model": "anthropic/claude-haiku-5.5", "model_provider": "openrouter",
            "snapshot": "python312-uv", "runbook_evals_version": 2, "instruction": rb.RUNBOOK.read_text()}}},
        "/api/v1/tasks/prefixwise/prefixwise-cache-bench/init-params-schema": {
            "properties": {"agent": {}, "model": {}, "image": {}, "agent_env": {}, "vars": {}}},
    }
    srv = _AnyServer(routes)
    try:
        a = rb.parser().parse_args(["preflight", "--workspace", "prefixwise"])
        out = io.StringIO()
        with redirect_stdout(out):
            assert rb.cmd_preflight(a, rb.Api("proxy-injected-placeholder", base=srv.base)) == 0
        text = out.getvalue()
        assert {m for m, _ in srv.seen} == {"GET"} and len(srv.seen) == 4
        assert not any("environment" in path for _, path in srv.seen)
        assert "trial: active=True, runs_used=0, runs_limit=12, runs_remaining=12" in text
        assert "anthropic/claude-haiku-5.5 is offered" in text
        assert "instruction matches RUNBOOK.md: yes" in text and "runbook_evals_version=2" in text
        assert "image declared, agent_env declared" in text
        assert secret not in text and "trialkey" not in text
        # not deployed yet: said plainly, and still no write
        srv.seen.clear()
        b = rb.parser().parse_args(["preflight", "--workspace", "prefixwise", "--task", "other",
                                    "--model", "anthropic/claude-opus-9"])
        out = io.StringIO()
        with redirect_stdout(out):
            rb.cmd_preflight(b, rb.Api("proxy-injected-placeholder", base=srv.base))
        assert "not deployed yet" in out.getvalue() and "is NOT listed" in out.getvalue()
        assert {m for m, _ in srv.seen} == {"GET"}
    finally:
        srv.close()


def test_downloads_follow_the_runs_layout_not_the_workspace_name(tmp_path, monkeypatch):
    jetty = FakeJetty(prefix="prefixwise/prefixwise")  # a workspace and a task both named prefixwise
    code, _, err = run_main(["run", "--workspace", "prefixwise", "--task", "prefixwise", "--arms-file",
                             str(arms_file(tmp_path)), "--out", str(tmp_path / "o"), "--arms", "A", "-n", "1"],
                            jetty, tmp_path, monkeypatch)
    assert code == 0, err
    (d,) = (tmp_path / "o" / "A").iterdir()
    assert json.loads((d / "run.json").read_text())["files"] == ["prefixwise/summary.json", "code_checks.json"]
    assert sorted(p.name for p in (d / "files" / "prefixwise").iterdir()) == ["summary.json"]
    assert rb.local_name("prefixwise/prefixwise/0000/t1/results/project/ledgerlite/__init__.py") is None
    assert rb.local_name("prefixwise/prefixwise/0000/t1/results/code_checks.json") == ["code_checks.json"]
    assert rb.local_name("ws/task/0000/t1/code_checks.json", "t1") == ["code_checks.json"]
    assert rb.local_name("prefixwise/summary.json") is None  # no results/ and no run id: not guessed


def test_server_supplied_ids_and_paths_never_leave_the_run_folder(tmp_path, monkeypatch):
    for p in ("ws/t/0000/x/results/prefixwise/..", "ws/t/results/prefixwise/.", "ws/t/results/prefixwise/",
              "ws/t/results/../../../etc/summary.md", "ws/t/results/prefixwise/a\\b", "/abs/results/prefixwise/c:d"):
        assert rb.local_name(p, "x") is None, p
    assert rb.trajectory_id_of({"workflow_id": "ws-task--../../../../escaped"}) is None
    assert rb.trajectory_id_of({"workflow_id": "ws-task--/etc"}) is None
    assert rb.trajectory_id_of({"workflow_id": "ws-task--aa7e4430"}) == "aa7e4430"
    # a whole run: a bad id is not used at all, bad result paths are skipped, nothing crashes
    root = tmp_path / "runs-root"
    jetty = FakeJetty(workflow=lambda n: "ws-task--../../../../escaped" if n == 1 else f"ws-task--t{n}",
                      extra_paths=["ws/task/0000/t2/results/prefixwise/..", "ws/task/0000/t2/results/x/../../evil"])
    code, out, err = run_main(["run", "--workspace", "ws", "--task", "task", "--arms-file", str(arms_file(tmp_path)),
                               "--out", str(root / "2026-12-01"), "--arms", "A,B", "-n", "1"], jetty, tmp_path,
                              monkeypatch)
    assert code == 0
    assert sorted(p.relative_to(root).parts[0] for p in root.rglob("*")) == ["2026-12-01"] * len(list(root.rglob("*")))
    m = json.loads((root / "2026-12-01" / "manifest.json").read_text())
    assert m["runs"][0]["status"] == "launch_unknown" and "trajectory_id" not in m["runs"][0]
    assert not (tmp_path / "escaped").exists() and not (tmp_path / "evil").exists()
    # fetch: a hostile id in the manifest or in Jetty's list is never used
    m["runs"][0]["trajectory_id"] = "../../x"
    m["runs"][0]["status"] = "running"
    (root / "2026-12-01" / "manifest.json").write_text(json.dumps(m))
    before = len(jetty.calls)
    code, out, _ = run_main(["fetch", "--run-dir", str(root / "2026-12-01")], jetty, tmp_path, monkeypatch)
    assert code == 0 and not [c for c in jetty.calls[before:] if "trajectory/" in c[1] and "labels" not in c[1]]


def test_a_hostile_run_id_in_a_record_never_names_a_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("JETTY_API_TOKEN", TOKEN)
    out = tmp_path / "runs" / "2026-12-01"
    out.mkdir(parents=True)
    a = rb.parser().parse_args(_run_args(tmp_path))
    rb.resolve(a)
    runner = rb.Runner(rb.Api(TOKEN, send=FakeJetty()), a, {}, out)
    rec = {"arm": "A", "index": 1, "trajectory_id": "../../../escaped", "status": "running"}
    with redirect_stderr(io.StringIO()):
        runner.finish(rec, {"status": "completed", "steps": {"run": {"outputs": {"results_files": [
            {"path": "ws/t/0000/x/results/prefixwise/summary.json"}]}}}})
    assert "unsafe" in rec["error"]
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "arms.json", "runs", "runs/2026-12-01"]  # nothing written anywhere


def test_caps_refuse_a_plan_that_does_not_fit(tmp_path, monkeypatch):
    jetty = FakeJetty()
    base = _run_args(tmp_path, "--arms", "A,B")
    code, _, err = run_main(base + ["-n", "6", "--max-runs", "10"], jetty, tmp_path, monkeypatch)
    assert code == 2 and "--max-runs is 10" in err
    code, _, err = run_main(base + ["-n", "2", "--usd-per-run", "1.0", "--max-usd", "3.5"], jetty, tmp_path,
                            monkeypatch)
    assert code == 2 and "over --max-usd 3.50" in err
    code, _, err = run_main(base + ["-n", "1", "--model", "some-unpriced-model"], jetty, tmp_path, monkeypatch)
    assert code == 2 and "--usd-per-run" in err
    for bad in (["--usd-per-run", "0"], ["--usd-per-run", "-1"], ["--concurrency", "0"], ["-n", "0"],
                ["--max-runs", "0"], ["--max-usd", "0"], ["--wait-minutes", "0"]):
        with pytest.raises(SystemExit):  # refused by the parser (--dry-run: a miss fails, it cannot hang)
            run_main(base + bad + ["--dry-run"], _never, tmp_path, monkeypatch)
    assert jetty.calls == []  # nothing sent for a plan that does not fit


def test_the_assumed_ceiling_uses_the_highest_rates_in_the_price_table():
    # Haiku 5.5: 2M tokens at the long-prompt 1-hour write rate ($1.00/M), 100k at the long-prompt output ($2.50/M)
    assert rb.ceiling_usd("claude-haiku-5-5") == 2.25 and rb.ceiling_usd("anthropic/claude-haiku-5.5") == 2.25
    # Sonnet 5 (no long-prompt rates): the 1-hour write ($4.00/M) and output ($10/M)
    assert rb.ceiling_usd("anthropic/claude-sonnet-5") == 9.0
    rows = json.loads(rb.PRICES.read_text())["models"]
    assert rb._rates(rows["claude-haiku-5-5"]) == (1.0, 2.5)  # read from prices.json, not copied
    assert rb.bounded_worst_usd("claude-haiku-5-5", 900) > 10 * rb.ceiling_usd("claude-haiku-5-5")


def test_cost_cap_stops_new_runs_when_jetty_reports_more_than_expected(tmp_path, monkeypatch):
    jetty = FakeJetty(cost=1.0)  # each run costs twice the ceiling below
    code, out, err = run_main(_run_args(tmp_path, "--arms", "A,B", "-n", "2", "--usd-per-run", "0.5",
                                        "--max-usd", "2.0", "--concurrency", "1"), jetty, tmp_path, monkeypatch)
    assert code == 0, err
    assert jetty.started == 2  # $1 + $1 spent; a third run could take it past $2
    assert "Not starting the 2 remaining run(s): --max-usd 2.00" in out
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert len(m["runs"]) == 2 and m["stopped"].startswith("--max-usd")


def test_max_runs_is_enforced_while_running(tmp_path, monkeypatch):
    """The plan check refuses a plan over --max-runs; the runner enforces it again on its own."""
    monkeypatch.setenv("JETTY_API_TOKEN", TOKEN)
    jetty = FakeJetty()
    a = rb.parser().parse_args(_run_args(tmp_path, "--max-runs", "2", "--concurrency", "1"))
    rb.resolve(a)
    (tmp_path / "o").mkdir()
    runner = rb.Runner(rb.Api(TOKEN, send=jetty), a, json.loads(arms_file(tmp_path).read_text()), tmp_path / "o",
                       sleep=lambda s: None)
    with redirect_stdout(io.StringIO()):
        assert runner.run(["p"], {"A": 0.01, "B": 0.01}, [("A", 1), ("B", 1), ("A", 2), ("B", 2)]) == 0
    assert jetty.started == 2 and runner.meta["stopped"] == "--max-runs 2 reached"


def test_refused_launches_count_and_stop_after_three(tmp_path, monkeypatch):
    calls = []

    def send(method, url, headers, data):
        calls.append(url)
        if "/sandbox/upload" in url:
            return 200, json.dumps({"file_paths": ["p"]}).encode()
        return 400, b"bad request"

    code, out, _ = run_main(_run_args(tmp_path, "--arms", "A,B", "-n", "3"), send, tmp_path, monkeypatch)
    assert code == 0
    assert sum("/api/v1/run/" in c for c in calls) == 3  # stops after three refusals in a row
    assert "three launches in a row failed" in out


@pytest.mark.parametrize("answer", ["network", "503"])
def test_an_unanswered_launch_is_held_and_never_relaunched(tmp_path, monkeypatch, answer):
    calls = []

    def send(method, url, headers, data):
        calls.append(url)
        if "/sandbox/upload" in url:
            return 200, json.dumps({"file_paths": ["p"]}).encode()
        if answer == "network":
            raise rb.ApiError(0, "network error (RemoteDisconnected): Remote end closed connection")
        return 503, b"busy"

    code, out, err = run_main(_run_args(tmp_path, "--arms", "A,B", "-n", "2"), send, tmp_path, monkeypatch)
    assert code == 0
    assert sum("/api/v1/run/" in c for c in calls) == 1  # no second launch while the first is unknown
    assert "It may have started" in err and "fetch" in err
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert m["runs"][0]["status"] == "launch_unknown"


def test_fetch_lists_unknown_launches_and_adopts_one(tmp_path, monkeypatch):
    d = tmp_path / "o"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"workspace": "ws", "task": "task", "arms": ["A"],
                                                 "arm_config": {"A": {}}, "runs": [
                                                     {"arm": "A", "index": 1, "status": "launch_unknown"}]}))
    jetty = FakeJetty()
    code, out, _ = run_main(["fetch", "--run-dir", str(d)], jetty, tmp_path, monkeypatch)
    assert code == 0 and "abc123  running" in out and "--adopt" in out and "../../x" not in out
    code, out, _ = run_main(["fetch", "--run-dir", str(d), "--adopt", "A:1=abc123"], jetty, tmp_path, monkeypatch)
    assert code == 0
    rec = json.loads((d / "manifest.json").read_text())["runs"][0]
    assert rec["trajectory_id"] == "abc123" and rec["status"] == "completed" and rec["adopted"]


def test_a_poll_that_fails_on_the_network_does_not_stop_the_run(tmp_path, monkeypatch):
    jetty = FakeJetty()
    state = {"n": 0}

    def send(method, url, headers, data):
        if "/trajectory/" in url and state["n"] == 0:
            state["n"] += 1
            raise rb.ApiError(0, "network error (TimeoutError): timed out")
        return jetty(method, url, headers, data)

    code, _, err = run_main(_run_args(tmp_path, "--arms", "A", "-n", "1"), send, tmp_path, monkeypatch)
    assert code == 0, err
    assert json.loads((tmp_path / "o" / "manifest.json").read_text())["runs"][0]["status"] == "completed"


# -- the HTTP layer, against local servers -------------------------------------------------------

class _Server:
    def __init__(self, handler):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        outer = self
        self.seen = []

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.seen.append((self.path, dict(self.headers)))
                handler(self)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_port
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def no_proxy(monkeypatch):
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)


def _reply(h, code, body=b"", headers=()):
    h.send_response(code)
    for k, v in headers:
        h.send_header(k, v)
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


def test_the_token_never_follows_a_redirect_to_another_host(no_proxy):
    storage = _Server(lambda h: _reply(h, 200, b"artifact bytes"))
    api_srv = _Server(lambda h: _reply(h, 302, headers=[
        ("Location", f"http://localhost:{storage.port}/bucket/obj?X-Amz-Signature=abc")]))
    try:
        api = rb.Api(TOKEN, base=f"http://127.0.0.1:{api_srv.port}")
        assert api.call("file", storage_path="ws/t/results/prefixwise/summary.json", raw=True) == b"artifact bytes"
        assert api_srv.seen[0][1]["Authorization"] == "Bearer " + TOKEN
        assert storage.seen and "Authorization" not in storage.seen[0][1]  # presigned download, no token
    finally:
        storage.close()
        api_srv.close()


def test_a_same_origin_redirect_keeps_the_token(no_proxy):
    srv = _Server(lambda h: _reply(h, 200, b"ok") if h.path == "/b" else _reply(h, 302, headers=[("Location", "/b")]))
    try:
        status, body = rb.urllib_send("GET", f"http://127.0.0.1:{srv.port}/a", {"Authorization": "Bearer t"}, None)
        assert (status, body) == (200, b"ok") and srv.seen[1][1].get("Authorization") == "Bearer t"
    finally:
        srv.close()


def test_network_failures_become_api_errors(no_proxy):
    import time
    dropped = _Server(lambda h: h.connection.close())  # RemoteDisconnected
    slow = _Server(lambda h: (time.sleep(2), _reply(h, 200, b"late")))
    try:
        for url, timeout in ((f"http://127.0.0.1:{dropped.port}/x", 5), (f"http://127.0.0.1:{slow.port}/x", 0.3),
                             ("http://127.0.0.1:1/x", 5)):
            with pytest.raises(rb.ApiError) as exc:
                rb.urllib_send("GET", url, {}, None, timeout=timeout)
            assert exc.value.status == 0 and "network error" in str(exc.value)
    finally:
        dropped.close()
        slow.close()


# -- analyze -----------------------------------------------------------------------------------

def _summary(writer, prompt, cached, cost, avoidable, causes=(), proxy=None, errors=0):
    s = {"writer": writer, "requests": 20, "prompt_tokens": prompt, "cached_tokens": cached, "cost_usd": cost,
         "avoidable_tokens": int(avoidable * 1e6), "avoidable_cost_usd": avoidable, "errors": errors,
         "causes": [{"cause": c, "requests": 1, "avoidable_tokens": 1000, "avoidable_cost_usd": v,
                     "proxy_fix": fx} for c, v, fx in causes]}
    if proxy is not None:
        s["proxy"] = proxy
    return s


def _run(root, arm, i, status="completed", verdict="pass", tests="pass", jetty_cost=None, files=None,
         check_line=None):
    d = root / arm / f"{i:02d}-t{arm}{i}"
    (d / "files" / "prefixwise").mkdir(parents=True)
    rec = {"arm": arm, "index": i, "trajectory_id": f"t{arm}{i}", "status": status, "verdict": verdict,
           "step_success": status == "completed", "telemetry": {"estimated_cost_usd": jetty_cost, "_paths": {}}}
    (d / "run.json").write_text(json.dumps(rec))
    checks = [{"kind": "code_check", "id": "tests-pass", "status": tests}] if tests else []
    traj = {"status": status, "steps": {"run": {"outputs": {"evaluation": {"checks": checks}}}}}
    if check_line is not None:  # how Jetty keeps check output: inside JSON strings
        (d / "files" / "code_checks.json").write_text(json.dumps(
            {"checks": [{"id": "prefixwise-summary", "output": "collecting...\n" + check_line + "\n"}]}))
    (d / "trajectory.json").write_text(json.dumps(traj))
    for name, data in (files or {}).items():
        (d / "files" / "prefixwise" / name).write_text(json.dumps(data))
    return rec


IMG = {"snapshot": "", "image": "ghcr.io/me/img:1"}


def fixture_runs(root: Path, arms=("A", "A_observe", "B")) -> Path:
    root.mkdir()
    recs = []
    ttl = ("ttl_expired", 0.002, None)
    tools = ("compaction_rewrite", 0.004, None)
    line = "PREFIXWISE_SUMMARY " + json.dumps(_summary("jetty-check", 1000, 800, 0.05, 0.006, [tools, ttl]))
    # A1: tests pass but the overall verdict failed (a checklist item): passed is the tests-pass check
    recs.append(_run(root, "A", 1, verdict="fail", check_line=line,
                     files={"summary.json": _summary("agent-step", 900, 700, 0.04, 0.001)}))
    # A2: tests fail; only the agent's own report, which had errors
    recs.append(_run(root, "A", 2, verdict="fail", tests="fail",
                     files={"summary.json": _summary("agent-step", 1000, 600, 0.07, 0.002, [ttl], errors=2)}))
    # A3: the run failed (no verdict)
    recs.append(_run(root, "A", 3, status="failed", verdict=None, tests=None))
    # A4: passed, no Prefixwise output at all: Jetty's estimate only (a second cost source)
    recs.append(_run(root, "A", 4, jetty_cost=0.06))
    # A5 still running, A6 a launch with no answer: in the manifest only
    recs += [{"arm": "A", "index": 5, "trajectory_id": "tA5", "status": "still_running_when_we_stopped_waiting"},
             {"arm": "A", "index": 6, "status": "launch_unknown"}]
    obs = {"wrapper": "prefixwise-jetty", "mode": "observe"}
    opt = {"wrapper": "prefixwise-jetty", "mode": "optimize"}
    fixable = {"requests": 20, "prompt_tokens": 1000, "cached_tokens": 600, "causes": [],
               "fix_addressable": {"tokens": 5000, "cost_usd": 0.004}}
    clean = {"requests": 20, "prompt_tokens": 1000, "cached_tokens": 950, "causes": [],
             "fix_addressable": {"tokens": 0, "cost_usd": 0.0}}
    for i in (1, 2):
        recs.append(_run(root, "A_observe", i, files={"summary.json": _summary("wrapper", 1000, 900, 0.04, 0.004,
                                                                                 proxy=fixable), "wrapper.json": obs}))
        recs.append(_run(root, "B", i, files={"summary.json": _summary("wrapper", 1000, 950, 0.03, 0.0, proxy=clean),
                                              "wrapper.json": opt}))
    # B3: Jetty bypassed the wrapper: not a "fixes on" run
    recs.append(_run(root, "B", 3, files={"summary.json": _summary("agent-step", 1000, 500, 0.09, 0.004)}))
    # B4: the wrapper ran, but the proxy saw almost none of the requests
    recs.append(_run(root, "B", 4, files={"summary.json": _summary("wrapper", 1000, 950, 0.03, 0.0,
                                                                   proxy={**clean, "requests": 2}),
                                          "wrapper.json": opt}))
    cfg = {"A": {"label": "baseline", "init_params": {}},
           "A_observe": {"role": "observe", "init_params": {**IMG, "agent_env": {"PREFIXWISE_MODE": "observe"}}},
           "B": {"fixes_on": True, "init_params": {**IMG, "agent_env": {"PREFIXWISE_MODE": "optimize"}}}}
    (root / "manifest.json").write_text(json.dumps({
        "workspace": "ws", "task": "task", "arms": list(arms), "model": "anthropic/claude-haiku-5.5",
        "arm_config": {a: cfg[a] for a in arms}, "runs": [r for r in recs if r["arm"] in arms]}))
    return root


def test_analyze_counts_every_run_and_compares_as_e4_does(tmp_path, capsys):
    root = fixture_runs(tmp_path / "runs")
    runs = an.load_runs(root)
    assert {(r["arm"], r["index"]): r["pw_source"] for r in runs}[("A", 1)] == "jetty-check"
    text, data = an.render(root, runs, None, None)
    a, o, b = data["arms"]["A"], data["arms"]["A_observe"], data["arms"]["B"]
    assert a["states"] == {"finished": 3, "running": 1, "failed to finish": 1, "missing": 1}
    assert (a["passed"], a["verdict_pass"]) == (2, 1)  # A1 passed tests-pass with a failed verdict
    assert "| runs: finished / running / failed to finish / missing | 3 / 1 / 1 / 1 |" in text
    assert "| passed (tests-pass) / finished | 2 / 3 |" in text
    assert a["cache_read_share"] == pytest.approx(1400 / 2000)
    assert a["cost_mean"] == pytest.approx((0.05 + 0.07 + 0.06) / 3)
    assert a["cost_sources"] == {"prefixwise": 2, "jetty": 1}
    assert "| cost source: Prefixwise / Jetty's estimate | 2 / 1 (mixed) | 2 / 0 | 2 / 0 |" in text
    assert "| cost per run at list price, mean (min to max) | $0.0600 ($0.0500 to $0.0700) mixed sources |" in text
    assert "Costs are at the model vendor's list price (Anthropic's, OpenAI's), not your bill" in text
    assert a["unknown_cost"] == 3 and a["cost_per_success"] == pytest.approx(0.18 / 2)
    assert "at least $0.0900" in text
    assert "A #2: its Prefixwise report has 2 error(s)" in text
    assert (b["runs"], b["passed"]) == (2, 2) and b["cost_mean"] == pytest.approx(0.03)
    assert "B #3 (tB3) left out: the wrapper did not run" in text
    assert "B #4 (tB4) left out: the proxy saw 2 of the 20 requests" in text
    c = data["comparison"]
    assert (c["baseline"], c["treatment"]) == ("A_observe", "B")  # only the fixes differ
    assert c["predicted_per_run"] == pytest.approx(0.004) and c["predicted_tokens_per_run"] == 5000
    assert c["realised_per_run"] == pytest.approx(0.01) and c["realised_over_predicted"] == pytest.approx(2.5)
    assert "Caution" not in text.split("## The fixes")[1].split("## The proxy")[0]
    assert data["proxy"]["extra_cost_per_run"] == pytest.approx(0.04 - 0.06)
    assert "## The proxy itself: A to A_observe" in text
    assert o["proxied_runs"] == 2
    assert an.main([str(root), "--write"]) == 0
    assert (root / "comparison.md").read_text() == text
    assert "## The fixes: A_observe to B" in capsys.readouterr().out


def test_analyze_without_an_observe_arm_makes_no_prediction(tmp_path):
    root = fixture_runs(tmp_path / "runs", arms=("A", "B"))
    text, data = an.render(root, an.load_runs(root), None, None)
    c = data["comparison"]
    assert (c["baseline"], c["treatment"]) == ("A", "B")
    assert c["predicted_per_run"] is None and c["realised_over_predicted"] is None
    assert "no prediction: A has no fixes-off proxy ledger" in text
    assert "Caution: A and B also differ in image, snapshot" in text


def test_analyze_counts_a_hosted_arm_only_with_trust(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    rec = _run(root, "B_hosted", 1, files={"summary.json": _summary("wrapper", 1000, 950, 0.03, 0.0)})
    (root / "manifest.json").write_text(json.dumps({"arms": ["B_hosted"], "runs": [rec], "arm_config": {
        "B_hosted": {"fixes_on": True, "hosted_proxy": True, "init_params": {}}}}))
    text, data = an.render(root, an.load_runs(root), None, None)
    assert data["arms"]["B_hosted"]["runs"] == 0 and "no evidence in the run" in text
    text, data = an.render(root, an.load_runs(root, trust_hosted=True), None, None)
    assert data["arms"]["B_hosted"]["runs"] == 1 and "unverified" in text


def test_analyze_reads_the_line_the_collector_really_prints(tmp_path):
    projects = synthetic_log(tmp_path / "claude")
    r = collect("--summary-only", "--writer", "jetty-check", "--logs", str(projects), "--only-given")
    root = tmp_path / "runs"
    root.mkdir()
    _run(root, "A", 1, check_line=r.stdout.strip().splitlines()[-1])
    (run,) = an.load_runs(root)
    assert run["pw_source"] == "jetty-check" and run["pw"]["requests"] == 12 and run["cost"] > 0


def test_analyze_without_runs_says_so(tmp_path, capsys):
    assert an.main([str(tmp_path)]) == 1
    assert "No runs" in capsys.readouterr().err


def test_writes_without_a_ttl_split_are_priced_as_five_minute_writes():
    """What the README says happens when a gateway reports cache writes without the 5m/1h split."""
    from prefixwise.pricing import PriceTable
    t = PriceTable.load("")
    bare = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 50_000}  # under the long-prompt line
    one_hour = {**bare, "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 50_000}}
    assert t.cost_fields("claude-haiku-5-5", "anthropic", bare)["cost"] == pytest.approx(0.05 * 0.125)
    assert t.cost_fields("claude-haiku-5-5", "anthropic", one_hour)["cost"] == pytest.approx(0.05 * 0.2)


def test_every_request_sends_a_user_agent_of_its_own(no_proxy):
    """Jetty's API sits behind Cloudflare, which refuses urllib's default "Python-urllib/3.x" (error 1010)."""
    srv = _Server(lambda h: _reply(h, 200, b"{}"))
    try:
        api = rb.Api(TOKEN, base=f"http://127.0.0.1:{srv.port}")
        api.call("file", storage_path="ws/t/results/prefixwise/summary.json", raw=True)
        agent = srv.seen[0][1].get("User-Agent", "")
        assert agent == rb.USER_AGENT and not agent.startswith("Python-urllib")
    finally:
        srv.close()
