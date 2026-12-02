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
    _cfg(app / "opencode.json", "https://project-file.example/v1")
    assert route.upstream("openrouter", app) == "https://inner.example/api/v1"  # .opencode/ comes after the files
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps({"provider": {"openrouter": {"options": {
        "baseURL": "https://inline.example/v1"}}}}))
    assert route.upstream("openrouter", app) == "https://inline.example/v1"  # inline config wins (checked on 1.19.6)


def test_the_project_walk_stops_at_the_git_worktree(route, tmp_path):
    _cfg(tmp_path / "opencode.json", "https://above-the-repo.example/v1")
    src = tmp_path / "repo" / "src"
    src.mkdir(parents=True)
    (tmp_path / "repo" / ".git").mkdir()
    assert route.upstream("openrouter", src) == "https://openrouter.ai/api/v1"  # not read: outside the repo
    _cfg(tmp_path / "repo" / "opencode.json", "https://in-the-repo.example/v1")
    assert route.upstream("openrouter", src) == "https://in-the-repo.example/v1"


def test_env_and_file_substitution_as_opencode_does(route, tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY", "https://gw.example")
    (tmp_path / "key.txt").write_text('a "quoted" key\n')
    _cfg(tmp_path / "opencode.json", text='{"provider": {"openrouter": {"options": {"baseURL": "{env:GATEWAY}/api/v1",'
         ' "apiKey": "{file:key.txt}"}}, "jetty": {"npm": "@ai-sdk/openai-compatible", "options": '
         '{"baseURL": "{env:UNSET_VAR}x"}}}}')
    assert route.upstream("openrouter", tmp_path) == "https://gw.example/api/v1"
    assert route._provider_entry("openrouter", tmp_path)["options"]["apiKey"] == 'a "quoted" key'
    assert route.upstream("jetty", tmp_path) == "x"


def test_which_providers_the_proxy_can_sit_in_front_of(route, tmp_path):
    _cfg(tmp_path / "opencode.json", text=json.dumps({"provider": {
        "jetty": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "https://gw.example/v1"}},
        "vertex": {"npm": "@ai-sdk/google-vertex", "options": {"baseURL": "https://v.example"}},
        "mygw": {"npm": "@ai-sdk/anthropic", "options": {"baseURL": "https://a.example/v1"}}}}))
    assert route.kind("openrouter", tmp_path) == "openai"  # OpenRouter's own URL by default
    assert route.kind("jetty", tmp_path) == "openai"
    assert route.kind("anthropic", tmp_path) == "anthropic" and route.kind("mygw", tmp_path) == "anthropic"
    assert route.kind("vertex", tmp_path) is None  # another API: not routed
    assert route.kind("openai", tmp_path) is None  # no base URL known
    _cfg(tmp_path / "opencode.json", text=json.dumps({"provider": {"google": {"options": {"baseURL": "https://g/v1beta"}},
                                                                    "openai": {"options": {"baseURL": "https://o/v1"}}}}))
    assert route.kind("google", tmp_path) is None  # a built-in that is not OpenAI's API, with no package named
    assert route.kind("openai", tmp_path) == "openai"


def test_jsonc_comments_and_trailing_commas_but_not_inside_strings(route):
    text = '{"a": "http://x//y", /* c */ "b": [1, 2,], // end\n "c": "a,}"}'
    assert json.loads(route.strip_jsonc(text)) == {"a": "http://x//y", "b": [1, 2], "c": "a,}"}


def test_the_sessions_provider_from_the_model_flag_or_the_config(route, tmp_path):
    assert route.provider_of(["run", "-m", "openrouter/anthropic/claude-haiku-5.5", "fix it"], tmp_path) == "openrouter"
    assert route.provider_of(["run", "--model=anthropic/claude-haiku-5-5", "x"], tmp_path) == "anthropic"
    assert route.provider_of(["run", "-m=jetty/anthropic/claude-haiku-5.5", "x"], tmp_path) == "jetty"
    assert route.provider_of(["run", "x", "-m"], tmp_path) is None  # a flag with nothing after it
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
echo "env anthropic=${{ANTHROPIC_BASE_URL:-none}} pass=${{PREFIXWISE_PASS_HEADERS:-none}}" >> {log}
echo agent-stdout
exit 3
''')
    # a stand-in for `prefixwise run`: records how it was called and what it would forward to, then
    # runs the command after -- the way `prefixwise run` does (its own URLs in the child's environment)
    _exe(bin_pw / "prefixwise", f'''#!/usr/bin/env bash
echo "prefixwise $* | upstream=${{OPENAI_BASE_URL:-none}} | pass=${{PREFIXWISE_PASS_HEADERS:-none}} | anthropic=${{ANTHROPIC_BASE_URL:-none}}" >> {log}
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


def _calls(w, kind: str) -> list[str]:
    """The log's lines from one stand-in: "opencode", "env" (the agent's environment), "prefixwise", "collect"."""
    return [x for x in w["log"].read_text().splitlines() if x.split(" ", 1)[0] == kind]


def test_non_session_calls_go_straight_to_the_cli(oc):
    r = _wrap(oc, "--version", PREFIXWISE_MODE="observe")
    assert r.returncode == 0 and r.stdout.strip() == "1.19.6"
    r = _wrap(oc, "models", PREFIXWISE_MODE="observe")
    assert r.returncode == 3 and _calls(oc, "opencode") == ["opencode models | config=none | openai=none"]
    assert not _calls(oc, "prefixwise") and not (oc["out"] / "wrapper.json").exists()


def test_a_session_is_found_after_global_options(oc):
    r = _wrap(oc, "--log-level", "DEBUG", "--print-logs", "run", "-m", HAIKU, "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3 and len(_calls(oc, "prefixwise")) == 1
    assert json.loads((oc["out"] / "wrapper.json").read_text())["mode"] == "observe"
    r = _wrap(oc, "-m", HAIKU, "run", "y", PREFIXWISE_MODE="observe")  # a model before `run` is no subcommand
    assert r.returncode == 3 and len(_calls(oc, "prefixwise")) == 2


def test_observe_routes_openrouter_through_the_proxy_to_jettys_gateway(oc):
    gateway = "https://gateway.example/openrouter/api/v1"  # as Jetty's config might set it
    _cfg(oc["app"] / "opencode.json", gateway, permission="allow")
    r = _wrap(oc, "run", "-m", HAIKU, "fix the tests", PREFIXWISE_MODE="observe",
              PREFIXWISE_PASS_HEADERS="x-mine")
    assert r.returncode == 3 and r.stdout == "agent-stdout\n"  # the CLI's exit code; stdout is the agent's alone
    out = oc["out"]
    assert _calls(oc, "collect")[0] == f"collect --write-price-aliases {out}/price-aliases.json"
    # the proxy forwards to the gateway opencode would have used, OpenRouter's headers passed through
    (pw,) = _calls(oc, "prefixwise")
    assert pw.startswith(f"prefixwise run --ledger {out}/proxy.db -- bash -c ")
    assert pw.endswith(f"| upstream={gateway} | pass=x-mine,http-referer,x-title | anthropic=none")
    # opencode itself goes to the proxy, once: its inline config overrides the file's baseURL
    (agent_line,) = _calls(oc, "opencode")
    agent, config, _openai = agent_line.split(" | ")
    assert agent == f"opencode run -m {HAIKU} fix the tests"
    assert json.loads(config.removeprefix("config=")) == {
        "provider": {"openrouter": {"options": {"baseURL": "http://127.0.0.1:9/v1"}}}}
    assert _calls(oc, "collect")[1] == (f"collect --out {out} --writer wrapper --mode observe --agent opencode "
                                        f"--deadline 240 --proxy-ledger {out}/proxy.db")
    w = json.loads((out / "wrapper.json").read_text())
    assert w["wrapper"] == "prefixwise-jetty-opencode" and w["mode"] == "observe" and w["provider"] == "openrouter"
    assert w["kind"] == "openai" and w["upstream"] == gateway and w["opencode_version"] == "1.19.6"
    assert w["exit_code"] == 3


def test_optimize_with_no_gateway_set_goes_to_openrouter_itself(oc):
    r = _wrap(oc, "run", "--model", HAIKU, "x", PREFIXWISE_MODE="optimize")
    assert r.returncode == 3
    (pw,) = _calls(oc, "prefixwise")
    assert pw.startswith(f"prefixwise run --optimize --ledger {oc['out']}/proxy.db -- ")
    assert "| upstream=https://openrouter.ai/api/v1 |" in pw


def test_a_custom_openai_compatible_gateway_is_routed_too(oc):
    _cfg(oc["app"] / "opencode.json", text=json.dumps({"provider": {"jetty": {
        "npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "https://gw.example/v1"}}}}))
    r = _wrap(oc, "run", "-m", "jetty/anthropic/claude-haiku-5.5", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3
    assert "| upstream=https://gw.example/v1 |" in _calls(oc, "prefixwise")[0]
    config = _calls(oc, "opencode")[0].split(" | ")[1].removeprefix("config=")
    assert json.loads(config) == {"provider": {"jetty": {"options": {"baseURL": "http://127.0.0.1:9/v1"}}}}


def test_the_anthropic_provider_needs_only_the_proxys_environment(oc):
    r = _wrap(oc, "run", "-m", "anthropic/claude-haiku-5-5", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3
    assert _calls(oc, "prefixwise")[0].endswith("| upstream=none | pass=none | anthropic=none")  # run's defaults
    assert _calls(oc, "opencode") == [("opencode run -m anthropic/claude-haiku-5-5 x | config=none | "
                                      "openai=http://127.0.0.1:9/v1")]
    assert _calls(oc, "env") == ["env anthropic=http://127.0.0.1:9 pass=none"]


def test_an_anthropic_gateway_in_the_config_is_kept_behind_the_proxy(oc):
    _cfg(oc["app"] / "opencode.json", text=json.dumps({"provider": {"anthropic": {
        "options": {"baseURL": "https://anthropic-gw.example/v1"}}}}))
    r = _wrap(oc, "run", "-m", "anthropic/claude-haiku-5-5", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3
    assert _calls(oc, "prefixwise")[0].endswith("| anthropic=https://anthropic-gw.example")  # the upstream, no /v1
    config = _calls(oc, "opencode")[0].split(" | ")[1].removeprefix("config=")
    assert json.loads(config) == {"provider": {"anthropic": {"options": {"baseURL": "http://127.0.0.1:9/v1"}}}}


def test_an_anthropic_gateway_without_v1_runs_plainly_rather_than_break_the_path(oc):
    _cfg(oc["app"] / "opencode.json", text=json.dumps({"provider": {"anthropic": {
        "options": {"baseURL": "https://gw.example/anthropic"}}}}))
    r = _wrap(oc, "run", "-m", "anthropic/claude-haiku-5-5", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3 and "does not end in /v1" in r.stderr
    assert not _calls(oc, "prefixwise") and _calls(oc, "env") == ["env anthropic=none pass=none"]
    assert json.loads((oc["out"] / "wrapper.json").read_text())["mode"] == "off"


def test_a_provider_it_cannot_route_runs_plainly_and_says_so(oc):
    r = _wrap(oc, "run", "-m", "bedrock/claude", "x", PREFIXWISE_MODE="observe")
    assert r.returncode == 3 and "provider 'bedrock' is not one the wrapper routes" in r.stderr
    assert _calls(oc, "opencode") == ["opencode run -m bedrock/claude x | config=none | openai=none"]
    assert _calls(oc, "collect") == [(f"collect --out {oc['out']} --writer wrapper --mode off --agent opencode "
                                     "--deadline 240")]
    assert not _calls(oc, "prefixwise")
    w = json.loads((oc["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and w["asked"] == "observe" and "bedrock" in w["note"]


def test_off_runs_the_cli_plainly(oc):
    r = _wrap(oc, "run", "-m", HAIKU, "x")
    assert r.returncode == 3
    assert _calls(oc, "opencode") == [f"opencode run -m {HAIKU} x | config=none | openai=none"]
    assert _calls(oc, "env") == ["env anthropic=none pass=none"]
    assert _calls(oc, "collect") == [(f"collect --out {oc['out']} --writer wrapper --mode off --agent opencode "
                                     "--deadline 240")]


def test_when_prefixwise_run_refuses_the_cli_runs_once_with_its_own_environment(oc):
    r = _wrap(oc, "run", "-m", HAIKU, "x", PREFIXWISE_MODE="observe", FAKE_PW_REFUSE="1",
              OPENAI_BASE_URL="https://the-agents-own.example/v1")
    assert r.returncode == 3 and "exited 2 without starting the CLI" in r.stderr
    assert _calls(oc, "opencode") == [(f"opencode run -m {HAIKU} x | config=none | "
                                      "openai=https://the-agents-own.example/v1")]
    assert _calls(oc, "env") == ["env anthropic=none pass=none"]  # the pass-through headers were put back too
    w = json.loads((oc["out"] / "wrapper.json").read_text())
    assert w["mode"] == "off" and "without starting" in w["note"]


def test_when_the_launcher_cannot_write_opencodes_config_the_cli_runs_once_plainly(oc, tmp_path):
    broken = tmp_path / "route.py"  # answers like the real helper, but cannot write the config
    broken.write_text(f"import runpy, sys\nif sys.argv[1:2] == ['config']: sys.exit(1)\n"
                      f"sys.argv[0] = {str(ROUTE)!r}\nrunpy.run_path({str(ROUTE)!r}, run_name='__main__')\n")
    r = _wrap(oc, "run", "-m", HAIKU, "x", PREFIXWISE_MODE="observe", PREFIXWISE_OPENCODE_ROUTE=str(broken))
    assert r.returncode == 3 and "without starting the CLI" in r.stderr
    assert _calls(oc, "opencode") == [f"opencode run -m {HAIKU} x | config=none | openai=none"]
    assert _calls(oc, "collect")[-1] == (f"collect --out {oc['out']} --writer wrapper --mode off --agent opencode "
                                         "--deadline 240")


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


def test_claude_code_with_no_logs_stays_an_error_whatever_the_proxy_saw(tmp_path):
    out = tmp_path / "results" / "prefixwise"
    _proxy_ledger(out / "proxy.db")
    (out / "wrapper.json").write_text(json.dumps({"wrapper": "prefixwise-jetty", "mode": "observe"}))  # the claude one
    r = collect("--out", str(out), "--writer", "wrapper", "--mode", "observe", "--proxy-ledger", str(out / "proxy.db"),
                "--logs", str(tmp_path / "nothing-here"), "--only-given")
    s = json.loads((out / "summary.json").read_text())
    assert r.returncode == 0 and s.get("source") != "proxy" and s.get("requests") is None
    assert s["errors"] >= 1 and s["first_error"].startswith("no Claude Code or Codex logs found")
    assert s["proxy"]["requests"] == 3  # still reported beside, as in arm B


def test_an_empty_proxy_ledger_is_an_error_and_a_plain_run_does_not_pick_one_up(tmp_path):
    out = tmp_path / "results" / "prefixwise"
    out.mkdir(parents=True)
    import sqlite3
    _proxy_ledger(tmp_path / "empty-src.db")  # a real ledger, emptied: what a proxy no request reached leaves
    shutil.copy(tmp_path / "empty-src.db", out / "proxy.db")
    con = sqlite3.connect(out / "proxy.db")
    con.execute("delete from entries")
    con.commit()
    con.close()
    r = collect("--out", str(out), "--writer", "jetty-check", "--agent", "opencode", "--summary-only")
    line = an.summary_lines(r.stdout)[-1]
    assert line["source"] == "proxy" and line["errors"] >= 1 and "recorded no requests" in line["first_error"]
    # the wrapper ran opencode without the proxy (mode off): the ledger is not this run's record
    r = collect("--out", str(out), "--writer", "wrapper", "--mode", "off", "--agent", "opencode")
    s = json.loads((out / "summary.json").read_text())
    assert "proxy" not in s and s.get("source") is None


def _o_run(root, arm, i, summary, wrapper, jetty_cost=0.03):
    from test_jetty_benchmark import _run
    rec = _run(root, arm, i, jetty_cost=jetty_cost, files={"summary.json": summary, "wrapper.json": wrapper})
    rec["runtime"] = {"agent": "opencode", "model": "anthropic/claude-haiku-5.5", "model_provider": "openrouter"}
    (root / arm / f"{i:02d}-t{arm}{i}" / "run.json").write_text(json.dumps(rec))
    return rec


def test_analyze_measures_opencode_through_the_proxy_and_pairs_arms_by_agent(tmp_path):
    from test_jetty_benchmark import _summary
    root = tmp_path / "runs"
    root.mkdir()
    proxied = {**_summary("wrapper", 700000, 600000, 0.02, 0.0), "agent": "opencode", "source": "proxy"}
    proxied["proxy"] = dict(proxied)
    recs = [
        _o_run(root, "O", 1, {"writer": "agent-step", "log_roots": 0, "errors": 1}, {}, jetty_cost=0.04),
        _o_run(root, "O_observe", 1, proxied, {"wrapper": "prefixwise-jetty-opencode", "mode": "observe"}),
        # the wrapper fell back to a plain run: left out of the arm
        _o_run(root, "O_observe", 2, {"writer": "wrapper", "agent": "opencode", "errors": 0},
               {"wrapper": "prefixwise-jetty-opencode", "mode": "off", "note": "prefixwise run exited 2"}),
    ]
    arms = json.loads(rb.ARMS.read_text())
    fm = rb.frontmatter((KIT / "RUNBOOK.md").read_text())
    names = ["A", "O", "O_observe"]
    (root / "manifest.json").write_text(json.dumps({
        "workspace": "w", "task": "t", "arms": names, "model": "anthropic/claude-haiku-5.5",
        "model_provider": "openrouter", "arm_config": {a: arms[a] for a in names},
        "arm_runtime": {a: rb.arm_runtime(arms[a], None, None, fm) for a in names}, "runs": recs}))
    runs = an.load_runs(root)
    ev = {(r["arm"], r["index"]): (r["evidence"], r["evidence_note"]) for r in runs}
    assert ev[("O_observe", 1)] == (True, "wrapper in observe mode; the proxy is the only record (20 requests)")
    assert ev[("O_observe", 2)][0] is False and "mode 'off'" in ev[("O_observe", 2)][1]
    text, data = an.render(root, runs, None, None)
    assert "Prefixwise, from the proxy in front of the agent; Jetty's telemetry beside it" in text
    assert data["arms"]["O_observe"]["cache_read_share"] == pytest.approx(600000 / 700000)
    # the proxy's own cost is opencode against opencode, never Claude Code (arm A) against opencode
    assert data["proxy"]["baseline"] == "O" and data["proxy"]["treatment"] == "O_observe"
    assert "## The proxy itself: O to O_observe" in text and "two different counts" in text
