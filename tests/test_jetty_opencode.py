"""experiments/jetty: opencode through the Prefixwise proxy (arms O_observe and O_fixes), without Jetty.

opencode writes no log Prefixwise imports, so the image's `opencode` wrapper runs it under
`prefixwise run` and points it at the proxy with OPENCODE_CONFIG_CONTENT (opencode 1.19.6 takes a
provider's base URL only from its config). Nothing here runs opencode or calls Jetty: the CLI and
`prefixwise run` are stand-ins that record how they were called; the collector runs on a real proxy
ledger written by `prefixwise run --mock`.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from test_jetty_benchmark import (
    KIT,
    ROOT,
    _load,
    an,
    collect,
    collector_env,
    rb,
    synthetic_log,
)

ROUTE = KIT / "image" / "opencode_route.py"


@pytest.fixture
def route(monkeypatch, tmp_path):
    for k in ("OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return _load("jetty_opencode_route", ROUTE)


def _cfg(path: Path, base: str | None = None, text: str | None = None, **extra) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(extra)
    if base:
        data["provider"] = {"openrouter": {"options": {"baseURL": base}}}
    path.write_text(text if text is not None else json.dumps(data))
    return path


# -- where opencode sends a provider's requests ---------------------------------------------------

def test_the_base_url_follows_opencodes_config_precedence(route, tmp_path, monkeypatch):
    app = tmp_path / "app" / "sub"
    app.mkdir(parents=True)
    assert route.upstream("openrouter", app) == "https://openrouter.ai/api/v1"  # nothing set: OpenRouter's own
    assert route.upstream("someprovider", app) is None
    _cfg(tmp_path / "xdg" / "opencode" / "opencode.json", "https://global.example/v1")
    assert route.upstream("openrouter", app) == "https://global.example/v1"
    monkeypatch.setenv("OPENCODE_CONFIG", str(_cfg(tmp_path / "custom.json", "https://custom.example/v1")))
    assert route.upstream("openrouter", app) == "https://custom.example/v1"
    _cfg(tmp_path / "app" / "opencode.json", "https://outer.example/v1")
    assert route.upstream("openrouter", app) == "https://outer.example/v1"
    _cfg(app / ".opencode" / "opencode.jsonc", text='{\n // Jetty\'s gateway\n "provider": {"openrouter": '
         '{"options": {"baseURL": "https://inner.example/api/v1",},},},\n}')
    assert route.upstream("openrouter", app) == "https://inner.example/api/v1"  # the nearest folder wins
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps({"provider": {"openrouter": {"options": {
        "baseURL": "https://inline.example/v1"}}}}))
    assert route.upstream("openrouter", app) == "https://inline.example/v1"  # inline config wins (checked on 1.19.6)


def test_jsonc_comments_and_trailing_commas_but_not_inside_strings(route):
    text = '{"a": "http://x//y", /* c */ "b": [1, 2,], // end\n "c": "a,}"}'
    assert json.loads(route.strip_jsonc(text)) == {"a": "http://x//y", "b": [1, 2], "c": "a,}"}


def test_the_sessions_provider_from_the_model_flag_or_the_config(route, tmp_path):
    assert route.provider_of(["run", "-m", "openrouter/anthropic/claude-haiku-5.5", "fix it"], tmp_path) == "openrouter"
    assert route.provider_of(["run", "--model=anthropic/claude-haiku-5-5", "x"], tmp_path) == "anthropic"
    assert route.provider_of(["run", "x"], tmp_path) is None
    _cfg(tmp_path / "opencode.json", model="openrouter/openai/gpt-5.6-luna")
    assert route.provider_of(["run", "x"], tmp_path) == "openrouter"


def test_the_inline_config_keeps_whatever_else_it_had(route, monkeypatch):
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps({"permission": "allow", "provider": {
        "openrouter": {"options": {"baseURL": "https://gw.example/v1", "headers": {"x": "1"}}}}}))
    merged = json.loads(route.with_base_url("openrouter", "http://127.0.0.1:9/v1"))
    assert merged == {"permission": "allow", "provider": {"openrouter": {"options": {
        "baseURL": "http://127.0.0.1:9/v1", "headers": {"x": "1"}}}}}
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", "not json")
    assert json.loads(route.with_base_url("openrouter", "http://p/v1")) == {
        "provider": {"openrouter": {"options": {"baseURL": "http://p/v1"}}}}


# -- the wrapper ------------------------------------------------------------------------------------

def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def oc(tmp_path):
    bin_real, bin_pw, bin_wrap, app = (tmp_path / "npm-bin", tmp_path / "pw-bin", tmp_path / "opt-bin",
                                       tmp_path / "app")
    for d in (bin_real, bin_pw, bin_wrap, app):
        d.mkdir()
    log = tmp_path / "calls.log"
    _exe(bin_real / "opencode", f'''#!/usr/bin/env bash
if [ "$1" = --version ]; then echo "1.19.6"; exit 0; fi
echo "opencode $* | config=${{OPENCODE_CONFIG_CONTENT:-none}} | openai=${{OPENAI_BASE_URL:-none}}" >> {log}
echo agent-stdout
exit 3
''')
    # a stand-in for `prefixwise run`: records how it was called and what it would forward to, then
    # runs the command after -- the way `prefixwise run` does (its own URLs in the child's environment)
    _exe(bin_pw / "prefixwise", f'''#!/usr/bin/env bash
echo "prefixwise $* | upstream=${{OPENAI_BASE_URL:-none}} | pass=${{PREFIXWISE_PASS_HEADERS:-none}}" >> {log}
if [ -n "${{FAKE_PW_REFUSE:-}}" ]; then echo "refused" >&2; exit 2; fi
while [ "$1" != -- ]; do shift; done; shift
OPENAI_BASE_URL=http://127.0.0.1:9/v1 ANTHROPIC_BASE_URL=http://127.0.0.1:9 "$@"
''')
    collector = tmp_path / "collect.py"
    collector.write_text(f"import sys\nopen({str(log)!r}, 'a').write('collect ' + ' '.join(sys.argv[1:]) + '\\n')\n")
    shutil.copy(KIT / "image" / "opencode-wrapper.sh", bin_wrap / "opencode")
    (bin_wrap / "opencode").chmod(0o755)
    out = tmp_path / "results" / "prefixwise"
    env = {"PATH": f"{bin_wrap}:{bin_pw}:{bin_real}:/usr/bin:/bin", "PREFIXWISE_OUT": str(out),
           "PREFIXWISE_COLLECT": str(collector), "PREFIXWISE_OPENCODE_ROUTE": str(ROUTE), "HOME": str(tmp_path),
           "XDG_CONFIG_HOME": str(tmp_path / "xdg")}
    return {"env": env, "log": log, "out": out, "wrapper": bin_wrap / "opencode", "pw_bin": bin_pw, "app": app,
            "real": str(bin_real / "opencode")}


def _wrap(w, *args, **env):
    return subprocess.run([str(w["wrapper"]), *args], env={**w["env"], **env}, cwd=w["app"], capture_output=True,
                          text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)


HAIKU = "openrouter/anthropic/claude-haiku-5.5"


def test_non_session_calls_go_straight_to_the_cli(oc):
    r = _wrap(oc, "--version", PREFIXWISE_MODE="observe")
    assert r.returncode == 0 and r.stdout.strip() == "1.19.6"
    r = _wrap(oc, "models", PREFIXWISE_MODE="observe")
    assert r.returncode == 3 and oc["log"].read_text().splitlines() == ["opencode models | config=none | openai=none"]


def test_observe_routes_openrouter_through_the_proxy_to_jettys_gateway(oc):
    gateway = "https://gateway.example/openrouter/api/v1"  # as Jetty's config might set it
    _cfg(oc["app"] / "opencode.json", gateway, permission="allow")
    r = _wrap(oc, "run", "-m", HAIKU, "fix the tests", PREFIXWISE_MODE="observe",
              PREFIXWISE_PASS_HEADERS="x-mine")
    assert r.returncode == 3 and r.stdout == "agent-stdout\n"  # the CLI's exit code; stdout is the agent's alone
    calls = oc["log"].read_text().splitlines()
    out = oc["out"]
    assert calls[0] == f"collect --write-price-aliases {out}/price-aliases.json"
    # the proxy forwards to the gateway opencode would have used, OpenRouter's headers passed through
    assert calls[1].startswith(f"prefixwise run --ledger {out}/proxy.db -- bash -c ")
    assert calls[1].endswith(f"| upstream={gateway} | pass=x-mine,http-referer,x-title")
    # opencode itself goes to the proxy: its inline config overrides the file's baseURL
    agent, config, _openai = calls[2].split(" | ")
    assert agent == f"opencode run -m {HAIKU} fix the tests"
    assert json.loads(config.removeprefix("config=")) == {
        "provider": {"openrouter": {"options": {"baseURL": "http://127.0.0.1:9/v1"}}}}
    assert calls[3] == (f"collect --out {out} --writer wrapper --mode observe --agent opencode --deadline 240 "
                        f"--proxy-ledger {out}/proxy.db")
    w = json.loads((out / "wrapper.json").read_text())
    assert w["wrapper"] == "prefixwise-jetty-opencode" and w["mode"] == "observe" and w["provider"] == "openrouter"
    assert w["upstream"] == gateway and w["opencode_version"] == "1.19.6" and w["exit_code"] == 3


def test_optimize_with_no_gateway_set_goes_to_openrouter_itself(oc):
    r = _wrap(oc, "run", "--model", HAIKU, "x", PREFIXWISE_MODE="optimize")
    assert r.returncode == 3
    calls = oc["log"].read_text().splitlines()
    assert calls[1].startswith(f"prefixwise run --optimize --ledger {oc['out']}/proxy.db -- ")
    assert "| upstream=https://openrouter.ai/api/v1 |" in calls[1]


def test_the_anthropic_provider_needs_only_the_proxys_environment(oc):
    r = _wrap(oc, "run", "-m", "anthropic/claude-haiku-5-5", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3
    calls = oc["log"].read_text().splitlines()
    assert "| upstream=none |" in calls[1]  # prefixwise run's own default
    assert calls[2] == "opencode run -m anthropic/claude-haiku-5-5 x | config=none | openai=http://127.0.0.1:9/v1"


def test_a_provider_it_cannot_route_runs_plainly_and_says_so(oc):
    r = _wrap(oc, "run", "-m", "bedrock/claude", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3 and "provider 'bedrock' is not one the wrapper routes" in r.stderr
    calls = oc["log"].read_text().splitlines()
    assert calls[0] == "opencode run -m bedrock/claude x | config=none | openai=none"
    assert calls[1] == f"collect --out {oc['out']} --writer wrapper --mode off --agent opencode --deadline 240"
    w = json.loads((oc["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and w["asked"] == "observe" and "bedrock" in w["note"]


def test_off_runs_the_cli_plainly(oc):
    r = _wrap(oc, "run", "-m", HAIKU, "x")
    assert r.returncode == 3
    assert oc["log"].read_text().splitlines() == [
        f"opencode run -m {HAIKU} x | config=none | openai=none",
        f"collect --out {oc['out']} --writer wrapper --mode off --agent opencode --deadline 240"]


def test_when_prefixwise_run_refuses_the_cli_runs_plainly_with_its_own_environment(oc):
    r = _wrap(oc, "run", "-m", HAIKU, "x", PREFIXWISE_MODE="observe", FAKE_PW_REFUSE="1",
              OPENAI_BASE_URL="https://the-agents-own.example/v1")
    assert r.returncode == 3 and "exited 2 without starting the CLI" in r.stderr
    calls = oc["log"].read_text().splitlines()
    assert f"opencode run -m {HAIKU} x | config=none | openai=https://the-agents-own.example/v1" in calls
    w = json.loads((oc["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and "without starting" in w["note"]


def test_without_prefixwise_the_agent_is_never_blocked(oc):
    path = oc["env"]["PATH"].replace(f"{oc['pw_bin']}:", "")
    r = _wrap(oc, "run", "-m", HAIKU, "x", PREFIXWISE_MODE="observe", PATH=path)
    assert r.returncode == 3 and "prefixwise not on PATH" in r.stderr


# -- the collector: the proxy's ledger is the record ------------------------------------------------

CLIENT = r'''
import json, os, urllib.request
base = os.environ["OPENAI_BASE_URL"]
msgs = [{"role": "system", "content": "you fix tests " * 300}, {"role": "user", "content": "fix them"}]
for turn in range(3):
    body = {"model": "anthropic/claude-haiku-5.5", "messages": msgs}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "authorization": "Bearer k",
                                          "x-prefixwise-session-id": "s1"})
    reply = json.load(urllib.request.urlopen(req, timeout=30))["choices"][0]["message"]
    msgs += [{"role": "assistant", "content": reply.get("content") or "ok"}, {"role": "user", "content": f"go {turn}"}]
'''


def _proxy_ledger(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    env = {**collector_env(), "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "prefixwise", "run", "--mock", "--ledger", str(path), "--",
                        sys.executable, "-c", CLIENT], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    return path


def test_with_no_logs_the_proxys_ledger_is_the_summary(tmp_path):
    out = tmp_path / "results" / "prefixwise"
    _proxy_ledger(out / "proxy.db")
    (out / "wrapper.json").write_text(json.dumps({"wrapper": "prefixwise-jetty-opencode", "mode": "observe"}))
    claude = synthetic_log(tmp_path / "claude")  # another agent's log on the machine: never this run's record
    r = collect("--out", str(out), "--writer", "wrapper", "--agent", "opencode", "--proxy-ledger",
                str(out / "proxy.db"), "--logs", str(claude), "--only-given")
    assert r.returncode == 0, r.stderr
    s = json.loads((out / "summary.json").read_text())
    assert s["agent"] == "opencode" and s["source"] == "proxy" and s["log_roots"] == 0 and s["errors"] == 0
    assert s["requests"] == 3 and s["prompt_tokens"] > 0 and s["proxy"]["requests"] == 3
    assert not (out / "claude-code.db").exists()
    # the Jetty check: no --agent, no --proxy-ledger; both come from the wrapper's files in --out
    line = an.summary_lines(collect("--out", str(out), "--summary-only", "--writer", "jetty-check").stdout)[-1]
    assert line["agent"] == "opencode" and line["source"] == "proxy" and line["requests"] == 3
    # an agent with logs keeps its logs as the record, the proxy beside them (arm B)
    r = collect("--out", str(tmp_path / "b"), "--writer", "wrapper", "--logs", str(claude), "--only-given",
                "--proxy-ledger", str(out / "proxy.db"))
    b = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert b["agent"] == "claude-code" and b["source"] == "logs" and b["requests"] == 12 and b["proxy"]["requests"] == 3


# -- the arms and the analysis ----------------------------------------------------------------------

def test_the_opencode_arms_run_on_the_image_with_the_proxy_on():
    arms = json.loads(rb.ARMS.read_text())
    for name, mode in (("O_observe", "observe"), ("O_fixes", "optimize")):
        p = arms[name]["init_params"]
        assert p["agent"] == "opencode" and p["model_provider"] == "openrouter" and p["snapshot"] == ""
        assert "REPLACE_ME" in p["image"] and p["agent_env"] == {"PREFIXWISE_MODE": mode}
    assert arms["O_observe"]["role"] == "observe" and arms["O_fixes"]["fixes_on"] is True
    assert not arms["O_observe"].get("telemetry_only") and not arms["O_fixes"].get("telemetry_only")
    assert rb.PLANS["opencode-smoke"]["arms"] == "O_observe" and rb.PLANS["opencode"]["arms"] == "O_observe,O_fixes"
    # opencode with the proxy is measured; without it, Jetty's telemetry only
    assert an.telemetry_only(arms["O_observe"], "opencode") is False
    assert an.telemetry_only(arms["O_fixes"], "opencode") is False
    assert an.telemetry_only(arms["O"], "opencode") is True
    assert an.telemetry_only({}, "opencode") is True and an.telemetry_only({}, "codex") is False
    assert an.telemetry_only({"role": "observe", "hosted_proxy": True}, "opencode") is True


def test_the_image_installs_opencode_behind_its_wrapper():
    text = (KIT / "image" / "Dockerfile").read_text()
    assert 'npm install -g "opencode-ai' in text
    assert "COPY opencode-wrapper.sh /opt/prefixwise/bin/opencode" in text
    assert "COPY opencode_route.py /opt/prefixwise/opencode_route.py" in text
    assert os.access(KIT / "image" / "opencode-wrapper.sh", os.X_OK)
