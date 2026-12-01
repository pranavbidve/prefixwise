"""experiments/jetty with other agents: Codex (arm C) and opencode (arm O), without Jetty.

Nothing here calls Jetty. The collector runs on synthetic Codex logs in the format the importer's own
tests use (tests/test_import_codex.py); the runner talks to the fake Jetty of test_jetty_benchmark;
the trajectory and storage paths have the shape of the kit's first live run (arm A, 2026-12-01).
"""

import json
import re
from pathlib import Path

import pytest

from test_jetty_benchmark import (KIT, TOKEN, FakeJetty, _load, _never, _run, _run_args, _summary, an, arms_file,
                                  collect, fence, rb, run_main)


# -- the collector on Codex's logs ----------------------------------------------------------------

def synthetic_codex_home(root: Path, model="openai/gpt-5.6-luna") -> Path:
    """A CODEX_HOME in the rollout format of tests/test_import_codex.py: a current log
    (token_usage_record) and an older one (event_msg token_count)."""
    from test_import_codex import line, record, usage, write_log
    new = [line(0, "session_meta", {"id": "th1", "cwd": "/app"}), line(1, "turn_context", {"model": model})]
    for i in range(8):
        new.append(record(5 + 10 * i, f"resp_{i}", 12000 + 700 * i, 0 if i == 0 else 11500 + 600 * i,
                          12000 if i == 0 else 0))
    write_log(root / "sessions" / "2026" / "12" / "01" / "rollout-2026-12-01T09-00-00-th1.jsonl", new)
    old = [line(0, "session_meta", {"id": "th2"}), line(1, "turn_context", {"model": model}),
           line(5, "event_msg", {"type": "token_count", "info": {"last_token_usage": usage(8000, 0),
                                                                  "total_token_usage": usage(8000, 0)}}),
           line(9, "event_msg", {"type": "token_count", "info": {"last_token_usage": usage(8400, 7900),
                                                                  "total_token_usage": usage(16400, 7900)}})]
    write_log(root / "archived_sessions" / "rollout-2026-11-30T09-00-00-th2.jsonl", old)
    return root


# (input with cached and written tokens included, cached, written, output) of each request above
CODEX_REQUESTS = [(12000, 0, 12000, 10)] + [(12000 + 700 * i, 11500 + 600 * i, 0, 10) for i in range(1, 8)] + \
    [(8000, 0, 0, 10), (8400, 7900, 0, 10)]


def _luna_cost_by_hand(reqs) -> float:
    """GPT-5.6 Luna at prices.json's rates. OpenAI's input count includes the cached and written tokens."""
    row = json.loads(rb.PRICES.read_text())["models"]["gpt-5.6-luna"]
    return sum(((i - c - w) * row["input"] + c * row["cache_read"] + w * row["cache_write"] + o * row["output"]) / 1e6
               for i, c, w, o in reqs)


def test_collector_imports_codex_logs_and_names_the_agent(tmp_path):
    home = synthetic_codex_home(tmp_path / "codex")
    out = tmp_path / "app" / "results" / "prefixwise"
    r = collect("--out", str(out), "--writer", "wrapper", "--codex-logs", str(home), "--only-given")
    assert r.returncode == 0, r.stderr
    for name in ("report.json", "share.txt", "summary.json", "meta.json", "import.json", "codex.db"):
        assert (out / name).exists(), name
    assert not (out / "claude-code.db").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["agent"] == "codex" and summary["errors"] == 0 and summary["log_roots"] == 1
    assert [i["agent"] for i in json.loads((out / "import.json").read_text())] == ["codex"]
    assert json.loads((out / "meta.json").read_text())["log_agents"] == ["codex"]
    # Every usage field Codex logs carry is read, in both log formats: input (cached and written included),
    # cached input, cache writes, output.
    reqs = CODEX_REQUESTS
    assert summary["requests"] == 10 and summary["requests_priced"] == 10 and summary["unpriced_models"] == []
    assert summary["prompt_tokens"] == sum(r[0] for r in reqs) and summary["cached_tokens"] == sum(r[1] for r in reqs)
    assert summary["cost_usd"] == pytest.approx(_luna_cost_by_hand(reqs))
    assert summary["cache_hit_rate"] == pytest.approx(sum(r[1] for r in reqs) / sum(r[0] for r in reqs))
    line = an.summary_lines(r.stdout)[-1]
    assert line["agent"] == "codex" and line["requests"] == 10


def test_collector_finds_codex_home_once_and_says_when_there_are_no_logs(tmp_path, monkeypatch):
    pw = _load("jetty_pw_collect", KIT / "image" / "pw_collect.py")
    home = synthetic_codex_home(tmp_path / "logs" / "agent" / "sessions")
    monkeypatch.setenv("CODEX_HOME", str(home))
    # a folder above CODEX_HOME holds the same logs: imported once, from the folder given first
    roots = pw.codex_roots([str(tmp_path / "logs")], only_given=False)
    assert roots[0] == tmp_path / "logs" and home not in roots
    assert pw.codex_roots([], only_given=False)[0] == home
    assert pw.codex_roots([str(tmp_path / "logs")], only_given=True) == [tmp_path / "logs"]
    # opencode's sandbox: no logs Prefixwise can read. Still exit 0, with the reason.
    (tmp_path / "empty").mkdir()
    r = collect("--summary-only", "--writer", "jetty-check", "--codex-logs", str(tmp_path / "empty"), "--only-given")
    line = an.summary_lines(r.stdout)[-1]
    assert r.returncode == 0 and line["agent"] is None and line["log_roots"] == 0
    assert "no Claude Code or Codex logs found" in line["first_error"] and "opencode" in line["first_error"]


def test_openai_and_anthropic_ids_are_priced_under_openrouters_prefixed_ids(tmp_path):
    from prefixwise.pricing import PriceTable
    rows = json.loads(rb.PRICES.read_text())["models"]
    r = collect("--write-price-aliases", str(tmp_path / "aliases.json"))
    assert r.returncode == 0, r.stderr
    aliases = json.loads((tmp_path / "aliases.json").read_text())["models"]
    luna = {k: v for k, v in rows["gpt-5.6-luna"].items() if k != "priced_since"}
    assert aliases["openai/gpt-5.6-luna"] == luna and aliases["openai/gpt-5.6-terra"]["input"] == 2.0
    assert aliases["anthropic/claude-haiku-5.5"]["input"] == 0.1 == aliases["anthropic/claude-haiku-5-5"]["input"]
    assert aliases["claude-haiku-5.5"]["input"] == 0.1  # the dotted alias, as before
    assert not any(k.startswith(("openai/claude", "anthropic/gpt")) for k in aliases)
    # Prefixwise prices the prefixed id by its own alias row, at the bare row's rates
    table = PriceTable.load(str(tmp_path / "aliases.json"))
    assert table.resolve("openai/gpt-5.6-luna")[0] == "openai/gpt-5.6-luna"
    usage = {"input_tokens": 50_000, "output_tokens": 900,
             "input_tokens_details": {"cached_tokens": 40_000, "cache_write_tokens": 2_000}}
    prefixed = table.cost_fields("openai/gpt-5.6-luna", "openai", usage)["cost"]
    assert prefixed == pytest.approx(table.cost_fields("gpt-5.6-luna", "openai", usage)["cost"]) and prefixed > 0
    # and a Codex log through OpenRouter costs what the same log with the bare id costs
    a = collect("--summary-only", "--writer", "jetty-check", "--codex-logs",
                str(synthetic_codex_home(tmp_path / "or")), "--only-given")
    b = collect("--summary-only", "--writer", "jetty-check", "--codex-logs",
                str(synthetic_codex_home(tmp_path / "direct", model="gpt-5.6-luna")), "--only-given")
    sa, sb = an.summary_lines(a.stdout)[-1], an.summary_lines(b.stdout)[-1]
    assert sa["cost_usd"] == pytest.approx(sb["cost_usd"]) and sa["requests_priced"] == 10


# -- the runner: arms C and O, the agents-smoke plan ------------------------------------------------

def test_the_assumed_ceiling_for_gpt_5_6_luna_and_haiku_comes_from_prices_json():
    rows = json.loads(rb.PRICES.read_text())["models"]
    # Luna: 2M tokens at its highest prompt-side rate, the long-prompt 12-hour write ($1.00/M), and 100k at
    # the long-prompt output ($1.80/M)
    assert rb._rates(rows["gpt-5.6-luna"]) == (1.0, 1.8)
    assert rb.ceiling_usd("openai/gpt-5.6-luna") == 2.18 == rb.ceiling_usd("gpt-5.6-luna")
    assert rb.ceiling_usd("anthropic/claude-haiku-5.5") == 2.25
    assert rb.price_row("openai/gpt-5.6-luna") == rows["gpt-5.6-luna"]
    assert rb.bounded_worst_usd("openai/gpt-5.6-luna", 900) > 10 * rb.ceiling_usd("openai/gpt-5.6-luna")


def test_arms_c_and_o_name_their_agent_and_model():
    arms = json.loads(rb.ARMS.read_text())
    for name, agent in (("C", "codex"), ("O", "opencode")):
        p = arms[name]["init_params"]
        assert p == {"agent": agent, **rb.AGENT_DEFAULTS[agent]} and "image" not in p and "snapshot" not in p
        assert p["model_provider"] == "openrouter"
    assert arms["C"]["init_params"]["model"] == "openai/gpt-5.6-luna"
    assert arms["O"]["init_params"]["model"] == "anthropic/claude-haiku-5.5"
    assert arms["O"]["telemetry_only"] is True and not arms["C"].get("telemetry_only")
    assert rb.PLANS["agents-smoke"] == {"arms": "C,O", "n": 2, "max_runs": 4}


def _dry_run_bodies(out: str) -> list[tuple[str, str, dict]]:
    """(arm, index, the run's JSON body) for each launch a dry run prints."""
    found = []
    for arm, i, block in re.findall(r"(?m)^# (\w+) #(\d+)\n\nPOST \S+/api/v1/run/\S+\n  Authorization: [^\n]*\n"
                                    r"  Content-Type: application/json\n((?:  .*\n)+)", out):
        found.append((arm, i, json.loads("\n".join(x[2:] for x in block.splitlines()))))
    return found


def test_the_agents_smoke_plan_dry_run_sends_each_agent_with_its_own_model(tmp_path, monkeypatch):
    argv = ["run", "--workspace", "prefixwise", "--plan", "agents-smoke", "--dry-run"]
    code, out, err = run_main(argv, _never, tmp_path, monkeypatch, token="proxy-injected-placeholder")
    assert code == 0, err
    assert "Plan: 4 runs (C, O x 2), at most 2 at a time." in out and "--max-runs 4" in out
    assert "  C: codex, model openai/gpt-5.6-luna via openrouter; assumed to cost at most $2.18 a run" in out
    assert "  O: opencode, model anthropic/claude-haiku-5.5 via openrouter; assumed to cost at most $2.25 a run" in out
    bodies = _dry_run_bodies(out)
    assert [(a, i) for a, i, _ in bodies] == [("C", "1"), ("O", "1"), ("C", "2"), ("O", "2")]  # interleaved
    want = {"C": {"agent": "codex", "model": "openai/gpt-5.6-luna", "model_provider": "openrouter"},
            "O": {"agent": "opencode", "model": "anthropic/claude-haiku-5.5", "model_provider": "openrouter"}}
    for arm, _, body in bodies:  # no image, no snapshot: the default snapshot
        assert body == {"init_params": {**want[arm], "file_paths": ["<storage path from the upload>"]}}
    assert out.count("POST https://flows-api.jetty.io/api/v1/run/prefixwise/prefixwise-cache-bench\n") == 4
    assert "would refuse" not in out and "<JETTY_API_TOKEN, not shown>" in out
    assert not (tmp_path / "runs").exists()
    # --provider and --model are for the arms without a model of their own: C and O keep theirs
    code, out, _ = run_main(argv + ["--provider", "anthropic", "--arms", "A,C,O", "-n", "1"], _never, tmp_path,
                            monkeypatch)
    by_arm = {a: b["init_params"] for a, _, b in _dry_run_bodies(out)}
    assert code == 0 and by_arm["A"]["model"] == "claude-haiku-5-5" and by_arm["A"]["model_provider"] == "anthropic"
    assert by_arm["C"]["model"] == "openai/gpt-5.6-luna" and by_arm["O"]["model_provider"] == "openrouter"
    assert "(C, O keep the model set in arms.json" in out
    # the cap adds up each arm's own ceiling: 2 x $2.18 + 2 x $2.25 = $8.86
    code, _, err = run_main(argv[:-1] + ["--max-usd", "8", "--out", str(tmp_path / "o")], _never, tmp_path,
                            monkeypatch)
    assert code == 2 and "add up to $8.86, over --max-usd 8.00" in err


def test_an_agents_run_records_the_agent_jetty_ran_and_analyze_drops_an_override_that_did_not_take(
        tmp_path, monkeypatch):
    for honour, name in ((True, "took"), (False, "ignored")):
        jetty = FakeJetty(flat=True, honour_agent=honour, prefix="prefixwise/prefixwise-cache-bench")
        code, out, err = run_main(["run", "--workspace", "prefixwise", "--plan", "agents-smoke", "--out",
                                   str(tmp_path / name), "--poll-seconds", "1"], jetty, tmp_path, monkeypatch)
        assert code == 0, err
        m = json.loads((tmp_path / name / "manifest.json").read_text())
        assert m["arm_runtime"]["C"] == {"agent": "codex", "model": "openai/gpt-5.6-luna",
                                         "model_provider": "openrouter"}
        assert m["ceiling_usd"] == {"C": 2.18, "O": 2.25}
        rec = json.loads((tmp_path / name / "C" / "01-t0001" / "run.json").read_text())
        assert rec["runtime"]["agent"] == ("codex" if honour else "claude-code")
        assert ("ran codex on openai/gpt-5.6-luna" in out) == honour
        text, data = an.render(tmp_path / name, an.load_runs(tmp_path / name), None, None)
        if honour:
            assert data["arms"]["C"]["runs"] == 2 and data["arms"]["O"]["runs"] == 2
        else:
            assert data["arms"]["C"]["runs"] == 0 and data["arms"]["O"]["runs"] == 0
            assert ("C #1 (t0001) left out: Jetty ran claude-code, not codex (the arm's agent override did not "
                    "take)") in text
            assert "but Jetty ran claude-code, anthropic/claude-haiku-5.5 in 2 run(s)" in text  # in the agent row


def test_deploy_agent_makes_a_separate_task_with_that_agent_in_the_frontmatter(tmp_path, monkeypatch):
    code, out, err = run_main(["deploy", "--workspace", "prefixwise", "--agent", "codex", "--dry-run"], _never,
                              tmp_path, monkeypatch, token=None)
    assert code == 0, err
    assert "PUT https://flows-api.jetty.io/api/v1/tasks/prefixwise/prefixwise-cache-bench-codex\n" in out
    block = out.split("Content-Type: application/json\n", 1)[1].split("\n\nPOST", 1)[0]
    init = json.loads("\n".join(x[2:] for x in block.splitlines()))["workflow"]["init_params"]
    assert (init["agent"], init["model"], init["model_provider"]) == ("codex", "openai/gpt-5.6-luna", "openrouter")
    text = (KIT / "RUNBOOK.md").read_text()
    variant = init["instruction"]
    assert variant.split("\n---", 1)[1] == text.split("\n---", 1)[1]  # the same task, steps and checks
    changed = [(a, b) for a, b in zip(text.splitlines(), variant.splitlines()) if a != b]
    assert changed == [("agent: claude-code", "agent: codex"),
                       ("model: anthropic/claude-haiku-5.5", "model: openai/gpt-5.6-luna")]
    # without --agent: the one task every arm shares, from RUNBOOK.md as it is
    code, out, _ = run_main(["deploy", "--workspace", "prefixwise", "--dry-run"], _never, tmp_path, monkeypatch,
                            token=None)
    assert code == 0 and "/api/v1/tasks/prefixwise/prefixwise-cache-bench\n" in out
    block = out.split("Content-Type: application/json\n", 1)[1].split("\n\nPOST", 1)[0]
    assert json.loads("\n".join(x[2:] for x in block.splitlines()))["workflow"]["init_params"]["instruction"] == text


def test_the_runbook_is_agent_neutral():
    body = (KIT / "RUNBOOK.md").read_text().split("\n---", 1)[1]
    assert "Claude" not in body and "the agent's own session logs" in body
    assert "found no logs, that is expected for some agents" in body


# -- downloads: Jetty's flat storage layout ---------------------------------------------------------

RUN_PATH = "prefixwise/prefixwise-cache-bench/0000/5cb9c3c9.runbook."  # as on the first live run


def test_downloads_read_jettys_flat_storage_layout(tmp_path, monkeypatch):
    """The first live run's result paths (2026-12-01): the Step 10 report was there, as
    <id>.runbook.<n>.app--results--prefixwise--<file>, and the filter looked for a `results/` folder or
    the run id as a path segment, found neither, and saved nothing."""
    tid = "5cb9c3c9"
    want = {
        "0003.app--results--code_checks.json": ["code_checks.json"],
        "0004.app--results--validation_report.json": ["validation_report.json"],
        "0005.app--results--fixes.md": ["fixes.md"],
        "0006.app--results--summary.md": ["summary.md"],
        "0023.app--results--prefixwise--summary.json": ["prefixwise", "summary.json"],
        "0024.app--results--prefixwise--meta.json": ["prefixwise", "meta.json"],
        "0028.app--results--prefixwise--claude-code.db": ["prefixwise", "claude-code.db"],
        "0029.app--results--prefixwise--price-aliases.json": ["prefixwise", "price-aliases.json"],
        # not the agent's project, the attachment or the agent's own files
        "0030.app--results--project--BENCH_PROJECT": None,
        "0034.app--results--project--ledgerlite--budget.py": None,
        "0010.app--assets--tools--pw_collect.py": None,
        "0000.agent--config.toml": None,
        "0048.agent--sessions--projects---app--5ef77ddb-38c6-4528-8922-1fb08267dc65.jsonl": None,
    }
    for name, parts in want.items():
        assert rb.local_name(RUN_PATH + name, tid) == parts, name
    # another run's file, a part that climbs or is empty, a results folder not under /app: never saved
    assert rb.local_name(RUN_PATH.replace(tid, "ffff0000") + "0023.app--results--prefixwise--summary.json", tid) is None
    for bad in ("0023.app--results--prefixwise--..", "0023.app--results--prefixwise--", "0023.app--results--..",
                "0023.app--results--prefixwise--a--b", "0023.logs--app--results--fixes.md",
                "0023.app--results--prefixwise--c:d"):
        assert rb.local_name(RUN_PATH + bad, tid) is None, bad
    # a whole run on that layout saves the report
    jetty = FakeJetty(flat=True, prefix="prefixwise/prefixwise-cache-bench")
    code, _, err = run_main(["run", "--workspace", "prefixwise", "--arms-file", str(arms_file(tmp_path)), "--out",
                             str(tmp_path / "o"), "--arms", "A", "-n", "1"], jetty, tmp_path, monkeypatch)
    assert code == 0, err
    rec = json.loads((tmp_path / "o" / "A" / "01-t0001" / "run.json").read_text())
    assert rec["files"] == ["code_checks.json", "prefixwise/summary.json"]
    assert (tmp_path / "o" / "A" / "01-t0001" / "files" / "prefixwise" / "summary.json").exists()


def test_fetch_refetch_downloads_a_completed_run_that_has_no_files(tmp_path, monkeypatch):
    d = tmp_path / "o"
    d.mkdir()
    rec = {"arm": "A", "index": 1, "trajectory_id": "t0001", "status": "completed", "verdict": "pass", "files": []}
    (d / "manifest.json").write_text(json.dumps({"workspace": "prefixwise", "task": "prefixwise-cache-bench",
                                                 "arms": ["A"], "arm_config": {"A": {}}, "runs": [rec]}))
    jetty = FakeJetty(flat=True, prefix="prefixwise/prefixwise-cache-bench")
    code, _, _ = run_main(["fetch", "--run-dir", str(d)], jetty, tmp_path, monkeypatch)
    assert code == 0 and not [c for c in jetty.calls if "/trajectory/" in c[1]]  # a finished run is left alone
    code, out, _ = run_main(["fetch", "--run-dir", str(d), "--refetch"], jetty, tmp_path, monkeypatch)
    assert code == 0 and "A #1: completed, verdict pass" in out
    saved = json.loads((d / "manifest.json").read_text())["runs"][0]["files"]
    assert saved == ["code_checks.json", "prefixwise/summary.json"]
    assert (d / "A" / "01-t0001" / "files" / "prefixwise" / "summary.json").exists()
    before = len(jetty.calls)
    run_main(["fetch", "--run-dir", str(d), "--refetch"], jetty, tmp_path, monkeypatch)
    assert len(jetty.calls) == before  # once it has files, --refetch leaves it alone too


# -- the summary line: the check's own output, never the runbook's fallback ------------------------

REAL_LINE = ('PREFIXWISE_SUMMARY {"avoidable_cost_usd":0.0,"avoidable_tokens":0,"cache_hit_rate":0.8908716009662957,'
             '"cached_tokens":805780,"causes":[],"cost_usd":0.0256875,"errors":0,"fix_addressable":{"cost_usd":0,'
             '"tokens":0},"log_roots":1,"missed_cost_usd":null,"mode":null,"prompt_tokens":904485,"requests":10,'
             '"requests_priced":10,"unexplained_requests":0,"unpriced_models":[],"writer":"jetty-check"}')


def real_shape_trajectory(stdout: str = REAL_LINE + "\n", runbook: str | None = None, tid="5cb9c3c9") -> dict:
    """A trajectory shaped like the first live run's (arm A, 2026-12-01): the runbook, with the check's
    fallback `echo "PREFIXWISE_SUMMARY {...}"`, is copied in four places and the check's command in a
    fifth; the check's output is in its details.stdout_tail, and its last line in message."""
    runbook = (KIT / "RUNBOOK.md").read_text() if runbook is None else runbook
    command = fence(runbook, "prefixwise-summary").replace("{{assets_dir}}", "/app/assets") \
        .replace("{{results_dir}}", "/app/results")
    params = {"vars": {}, "agent": "claude-code", "model": "anthropic/claude-haiku-5.5", "snapshot": "python312-uv",
              "file_paths": ["prefixwise/_sandbox_uploads/u1/ledgerlite-task.zip"],
              "code_checks": {"sources": [], "timeout_sec": 300}, "instruction": runbook,
              "model_provider": "openrouter", "strict_evaluation": False, "runbook_evals_version": 2}
    runtime = {"cpus": 4, "agent": "claude-code", "model": "anthropic/claude-haiku-5.5", "memory": "8G",
               "skills": [], "snapshot": "python312-uv", "mcp_servers": [], "model_provider": "openrouter",
               "secrets_declared": []}
    last = stdout.strip().splitlines()[-1] if stdout.strip() else None
    checks = [{"id": "tests-pass", "kind": "code_check", "status": "pass",
               "details": {"command": fence(runbook, "tests-pass"), "exit_code": 0, "stdout_tail": "OK\n"}},
              {"id": "prefixwise-summary", "kind": "code_check",
               "name": "Prefixwise's cache summary (informational: always passes)", "score": None, "status": "pass",
               "details": {"runner": "jetty", "source": "inline", "command": command, "exit_code": 0,
                           "stdout_tail": stdout, "duration_seconds": 1.083},
               "message": last, "max_score": None, "threshold": None}]
    usage = {"model": "anthropic/claude-haiku-5.5", "cost_usd": 0.02568748, "api_calls": 1, "prompt_tokens": 18,
             "completion_tokens": 10584, "cache_read_input_tokens": 805780, "cache_creation_input_tokens": 98687}
    files = [{"path": f"{RUN_PATH}0023.app--results--prefixwise--summary.json"}]
    return {"trajectory_id": tid, "status": "completed", "error": None,
            "attributes": {"params": params, "verdict": "pass", "runtime": runtime,
                           "evaluation": {"verdict": "pass", "counts": {}}},
            "steps": {"run": {"inputs": {**params, "image": None, "agent_env": {}}, "duration_seconds": 73.287,
                              "outputs": {"agent": "claude-code", "usage": usage, "runtime": runtime, "success": True,
                                          "evaluation": {"checks": checks, "verdict": "pass"},
                                          "results_files": files}}},
            "init_params": params}


def test_the_summary_line_is_the_checks_last_output_line_never_the_runbooks_fallback(tmp_path, monkeypatch):
    t = real_shape_trajectory()
    # as on the live run: the runbook three times (attributes.params, the step's inputs, init_params) and the
    # check's command once, each with the fallback line
    assert json.dumps(t).count("collector did not finish") == 4
    for read in (rb.check_summary, an.check_summary):
        s = read(t)
        assert s["prompt_tokens"] == 904485 and s["cost_usd"] == 0.0256875 and s["writer"] == "jetty-check"
    # the last line the check printed, when it printed more than one
    twice = real_shape_trajectory(REAL_LINE.replace('"requests":10', '"requests":9') + "\n" + REAL_LINE + "\n")
    assert rb.check_summary(twice)["requests"] == 10 == an.check_summary(twice)["requests"]
    # The collector really did not finish: the check printed its fallback. A line with numbers in the
    # runbook (an example, say) must not stand in for it.
    example = 'Example: PREFIXWISE_SUMMARY {"prompt_tokens":1,"cached_tokens":1,"cost_usd":9.0,"writer":"jetty-check"}'
    runbook = (KIT / "RUNBOOK.md").read_text().replace("## Step 10:", example + "\n\n## Step 10:")
    fell = real_shape_trajectory('PREFIXWISE_SUMMARY {"error":"collector did not finish"}\n', runbook=runbook)
    assert rb.check_summary(fell) == {"error": "collector did not finish"} == an.check_summary(fell)
    # analyze then takes the agent's own report, and says the check printed none
    root = tmp_path / "runs"
    root.mkdir()
    _run(root, "A", 1, files={"summary.json": _summary("agent-step", 900, 700, 0.04, 0.001)})
    (root / "A" / "01-tA1" / "trajectory.json").write_text(json.dumps(fell))
    (run,) = an.load_runs(root)
    assert run["pw_source"] == "agent-step" and run["pw"]["cost_usd"] == 0.04
    text, _ = an.render(root, [run], None, None)
    assert "A #1: the prefixwise-summary check printed no numbers (collector did not finish)." in text
    # fetch keeps the real line in run.json, and says what Jetty ran
    monkeypatch.setenv("JETTY_API_TOKEN", TOKEN)
    a = rb.parser().parse_args(_run_args(tmp_path))
    rb.resolve(a)
    out = tmp_path / "fetched"
    out.mkdir()
    runner = rb.Runner(rb.Api(TOKEN, send=FakeJetty()), a, {}, out)
    runner.finish({"arm": "A", "index": 1, "trajectory_id": "5cb9c3c9", "status": "running"}, t)
    saved = json.loads((out / "A" / "01-5cb9c3c9" / "run.json").read_text())
    assert saved["prefixwise_check"]["prompt_tokens"] == 904485 and saved["runtime"]["agent"] == "claude-code"
    assert rb.finished_note(saved) == ("; ran claude-code on anthropic/claude-haiku-5.5; Prefixwise (log): "
                                       "10 requests, 89.1% cache reads")


# -- analyze: arms A, C and O side by side ----------------------------------------------------------

def _agent_run(root, arm, i, agent, model, telemetry, files=None, check_line=None):
    rec = _run(root, arm, i, files=files, check_line=check_line)
    rec["telemetry"] = {**telemetry, "_paths": {}}
    rec["runtime"] = {"agent": agent, "model": model, "model_provider": "openrouter", "snapshot": "python312-uv"}
    (root / arm / f"{i:02d}-t{arm}{i}" / "run.json").write_text(json.dumps(rec))
    return rec


def test_analyze_sets_claude_code_codex_and_opencode_side_by_side(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    haiku, luna = "anthropic/claude-haiku-5.5", "openai/gpt-5.6-luna"
    a_line = "PREFIXWISE_SUMMARY " + json.dumps({**_summary("jetty-check", 904485, 805780, 0.0256875, 0.0),
                                                 "agent": "claude-code"})
    c_line = "PREFIXWISE_SUMMARY " + json.dumps({**_summary("jetty-check", 120000, 100000, 0.0062, 0.0004,
                                                            [("tool_catalog_change", 0.0004, None)]), "agent": "codex"})
    no_logs = {"writer": "agent-step", "agent": None, "log_roots": 0, "errors": 1,
               "first_error": "no Claude Code or Codex logs found"}
    recs = [
        _agent_run(root, "A", 1, "claude-code", haiku, {"estimated_cost_usd": 0.02568748, "input_tokens": 18,
                                                        "cache_read_tokens": 805780, "cache_write_tokens": 98687},
                   check_line=a_line),
        _agent_run(root, "C", 1, "codex", luna, {"estimated_cost_usd": 0.0065, "input_tokens": 20000,
                                                 "cache_read_tokens": 100000, "cache_write_tokens": 0},
                   check_line=c_line),
        # C2: Jetty ran Claude Code anyway (the override did not take): left out of C
        _agent_run(root, "C", 2, "claude-code", haiku, {"estimated_cost_usd": 0.03}, check_line=a_line),
        _agent_run(root, "O", 1, "opencode", haiku, {"estimated_cost_usd": 0.03, "input_tokens": 50,
                                                     "cache_read_tokens": 600000, "cache_write_tokens": 100000},
                   files={"summary.json": no_logs}),
        # O2: opencode's usage is best-effort: a cost and no token counts
        _agent_run(root, "O", 2, "opencode", haiku, {"estimated_cost_usd": 0.04}, files={"summary.json": no_logs}),
    ]
    arms = json.loads(rb.ARMS.read_text())
    fm = rb.frontmatter((KIT / "RUNBOOK.md").read_text())
    (root / "manifest.json").write_text(json.dumps({
        "workspace": "prefixwise", "task": "prefixwise-cache-bench", "arms": ["A", "C", "O"],
        "model": haiku, "model_provider": "openrouter", "arm_config": {a: arms[a] for a in "ACO"},
        "arm_runtime": {a: rb.arm_runtime(arms[a], None, None, fm) for a in "ACO"}, "runs": recs}))
    text, data = an.render(root, an.load_runs(root), None, None)
    a, c, o = data["arms"]["A"], data["arms"]["C"], data["arms"]["O"]
    assert ("| agent, model (provider) | claude-code, anthropic/claude-haiku-5.5 (openrouter) | "
            "codex, openai/gpt-5.6-luna (openrouter); but Jetty ran claude-code, anthropic/claude-haiku-5.5 in 1 "
            "run(s) | "
            "opencode, anthropic/claude-haiku-5.5 (openrouter) |") in text
    assert ("| measured by | Prefixwise, from the agent's own log; Jetty's telemetry beside it | Prefixwise, from the "
            "agent's own log; Jetty's telemetry beside it | Jetty's telemetry only |") in text
    none = "no cause analysis (Prefixwise can't read opencode's logs)"
    for name in ("avoidable tokens per run", "avoidable cost per run", "top avoidable causes (over all runs)",
                 "cache-read share of prompt tokens (Prefixwise)",
                 "Prefixwise report from wrapper / check / agent step"):
        assert re.search(rf"\| {re.escape(name)} \| [^|]+ \| [^|]+ \| {re.escape(none)} \|", text), name
    assert "| top avoidable causes (over all runs) | none | tool_catalog_change $0.0004 (1,000 tokens) | " in text
    # A and C: Prefixwise from the agent's own log; O: Jetty's telemetry only
    assert a["cache_read_share"] == pytest.approx(805780 / 904485) and c["cache_read_share"] == pytest.approx(100 / 120)
    assert a["jetty_cache_read_share"] == pytest.approx(805780 / 904485)
    assert o["cache_read_share"] is None and o["jetty_cache_read_share"] == pytest.approx(600000 / 700050)
    assert o["cost_sources"] == {"prefixwise": 0, "jetty": 2} and o["cost_mean"] == pytest.approx(0.035)
    assert "| cache-read share of prompt tokens (Jetty's telemetry) | 89.1% | 83.3% | 85.7% |" in text
    assert (c["runs"], c["states"]["finished"]) == (1, 1)
    assert "C #2 (tC2) left out: Jetty ran claude-code, not codex (the arm's agent override did not take)" in text
    assert f"- O: {none}. Its hit rate and cost are Jetty's telemetry" in text
    # Prefixwise's cost against Jetty's, per run
    assert "| A #1 (tA1) | claude-code | $0.02568750 | $0.02568748 | +$0.00000002 (+0.00%) |" in text
    assert "| C #1 (tC1) | codex | $0.00620000 | $0.00650000 | -$0.00030000 (-4.62%) |" in text
    assert "| C #2 (tC2) | claude-code | $0.02568750 | $0.03000000 | -$0.00431250 (-14.38%) (left out above) |" in text
    assert f"| O #1 (tO1) | opencode | n/a: {none} | $0.03000000 | n/a |" in text
    assert [p["difference"] is None for p in data["cost_per_run"]] == [False, False, False, True, True]
    assert "Costs are at the model vendor's list price (Anthropic's, OpenAI's), not your bill" in text
    assert "The arms run different agents (claude-code, codex, opencode)" in text
    assert data["comparison"] is None  # no fixes arm: nothing is called a saving


def test_a_log_folder_that_cannot_be_read_is_skipped_not_fatal(monkeypatch, tmp_path):
    """A non-root user (CI, or a sandbox that isn't root) can't look inside /root: probing /root/.codex or
    /root/.claude/projects raises PermissionError there, which must read as "no logs here"."""
    import pathlib
    real_is_dir = pathlib.Path.is_dir

    def is_dir(self, *a, **k):
        if str(self).startswith("/root"):
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "is_dir", is_dir)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    pw = _load("jetty_pw_collect", KIT / "image" / "pw_collect.py")
    assert pw.codex_roots([], False) == []
    assert pw.log_roots([], False) == []
