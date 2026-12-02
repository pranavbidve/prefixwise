#!/usr/bin/env python3
"""Turn a folder of Jetty benchmark runs into the comparison table (markdown).

    python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date>
    python3 -I experiments/jetty/analyze.py <dir> --baseline A_observe --treatment B --write

Every run in the folder's manifest is in the table, finished or not: per arm, the agent and model
it ran, how many runs finished, are still running, failed to finish (no verdict), or are missing (a
launch with no answer, or results never downloaded). Then, over the finished runs: passed (the
`tests-pass` check's own result, with Jetty's overall verdict beside it), the cache-read share of
prompt tokens (Prefixwise's, from the agent's log, and Jetty's, from its telemetry), cost per run,
avoidable tokens and cost with the top causes, and cost per successful run. Last, per run,
Prefixwise's cost beside Jetty's estimate and the difference.

Agents. Prefixwise reads Claude Code's and Codex's logs. An arm whose agent it cannot read (opencode;
`telemetry_only` in arms.json) has Jetty's telemetry only: hit rate and cost, no causes, and the
table says so. A run where Jetty ran another agent than its arm asked for (an override that did not
take) is left out, with the reason.

Two comparisons, when the arms are there:
  the fixes        A_observe (the image and the proxy, fixes off) against B (the same, fixes on):
                   only the fixes differ. Predicted, as in experiments/e4: what A_observe's proxy
                   ledger attributes to the causes the fixes address (tool_reserialize,
                   breakpoint_misplaced). Realised: A_observe's mean cost per run minus B's. The
                   log import cannot see those causes, so with no A_observe runs there is no
                   prediction, and the table says so.
  the proxy itself A against A_observe: what the image and the proxy cost on their own.

Where each run's Prefixwise numbers come from, best first:
  wrapper      files/prefixwise/summary.json written by the image's wrapper after the CLI exited
  jetty-check  the last PREFIXWISE_SUMMARY line the prefixwise-summary check printed (its output in
               code_checks.json, or its entry in the trajectory), also after the agent exited. Only
               the check's output is read: the runbook, copied into the trajectory, and the check's
               own command hold a fallback line that the check prints only if the collector fails
  agent-step   files/prefixwise/summary.json from the runbook's last step: the agent ran it, so
               the session's last few requests are missing (marked "partial")
A finished run with none of them still counts for pass/fail; its cost falls back to Jetty's estimate.

An arm with the proxy on (role observe, or fixes_on) counts a run only when the wrapper ran in that
mode and the proxy saw at least half the requests the log shows. A hosted-proxy arm has no such
evidence in the run: its runs are left out unless --trust-hosted, and then marked unverified.

Standard library only; run it with `python3 -I`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SUMMARY_TAG = "PREFIXWISE_SUMMARY"
SUMMARY_CHECK = "prefixwise-summary"
FIX_CAUSES = ("tool_reserialize", "breakpoint_misplaced")  # what --optimize addresses (Prefixwise 0.13.0)
TERMINAL = {"completed", "failed", "cancelled"}
FAILED = {"failed", "cancelled", "launch_failed"}
MISSING = {"launch_unknown", "launching"}
READABLE_AGENTS = ("claude-code", "codex")  # whose logs Prefixwise 0.13.0 imports
# A check's output, as Jetty keeps it (the trajectory's details.stdout_tail and message, seen on the first
# live run; code_checks.json). Never a command or the runbook: both hold the check's fallback echo line.
CHECK_OUTPUT_KEYS = ("stdout_tail", "stdout", "output", "message")
NOT_OUTPUT_KEYS = {"command", "instruction", "script", "source"}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def summary_lines(text: str) -> list[dict]:
    """Every `PREFIXWISE_SUMMARY {...}` line in a text, in order."""
    out = []
    for line in str(text).splitlines():
        at = line.find(SUMMARY_TAG + " ")
        if at < 0:
            continue
        try:
            found = json.loads(line[at + len(SUMMARY_TAG) + 1:].strip())
        except ValueError:
            continue
        if isinstance(found, dict):
            out.append(found)
    return out


def _output_strings(node):
    """Every string of a JSON value except under a key that holds a script or the runbook."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            if k not in NOT_OUTPUT_KEYS:
                yield from _output_strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _output_strings(v)


def _dicts(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _dicts(v)
    elif isinstance(node, list):
        for v in node:
            yield from _dicts(v)


def check_summary(doc) -> dict | None:
    """The last summary line in the prefixwise-summary check's output; without that check's entry, the
    last jetty-check line in any output string. (The same rule as run_benchmark.check_summary.)"""
    for d in _dicts(doc):
        if SUMMARY_CHECK not in (d.get("id"), d.get("check_id"), d.get("name")):
            continue
        details = d.get("details") if isinstance(d.get("details"), dict) else {}
        for src in (details, d):
            for key in CHECK_OUTPUT_KEYS:
                found = summary_lines(src.get(key)) if isinstance(src.get(key), str) else []
                if found:
                    return found[-1]
    found = [s for text in _output_strings(doc) for s in summary_lines(text) if s.get("writer") == "jetty-check"]
    return found[-1] if found else None


def _from_check(run_dir: Path) -> dict | None:
    """The check's summary line, from code_checks.json (Jetty keeps 16 KB of each check's output) or
    from the check's entry in the trajectory (the last 2 KB)."""
    for name in ("files/code_checks.json", "trajectory.json"):
        doc = _read_json(run_dir / name)
        found = check_summary(doc) if doc is not None else None
        if found:
            return found
    return None


def run_runtime(run_dir: Path | None, rec: dict) -> dict:
    """The agent and model Jetty ran: run.json's runtime, else the trajectory's (attributes.runtime,
    steps.run.outputs.runtime), for runs fetched before run.json kept it."""
    if isinstance(rec.get("runtime"), dict) and rec["runtime"].get("agent"):
        return rec["runtime"]
    traj = _read_json(run_dir / "trajectory.json") if run_dir is not None else None
    if not isinstance(traj, dict):
        return {}
    step = ((traj.get("steps") or {}).get("run") or {}) if isinstance(traj.get("steps"), dict) else {}
    for src in ((step.get("outputs") or {}).get("runtime"), (traj.get("attributes") or {}).get("runtime")):
        if isinstance(src, dict) and isinstance(src.get("agent"), str):
            return {k: src.get(k) for k in ("agent", "model", "model_provider") if isinstance(src.get(k), str)}
    return {}


def arm_runtime(manifest: dict, arm: str) -> dict:
    """What an arm asked Jetty for: the manifest's arm_runtime, else its init_params over the manifest's
    model and the runbook's default agent (claude-code)."""
    rt = (manifest.get("arm_runtime") or {}).get(arm)
    if isinstance(rt, dict) and rt.get("agent"):
        return rt
    p = ((manifest.get("arm_config") or {}).get(arm) or {}).get("init_params") or {}
    return {"agent": p.get("agent") or "claude-code", "model": p.get("model") or manifest.get("model"),
            "model_provider": p.get("model_provider") or manifest.get("model_provider")}


def telemetry_only(cfg: dict, agent: str | None) -> bool:
    """No Prefixwise numbers for this run: the arm says so, or the agent writes no log Prefixwise reads
    and the arm does not put the image's proxy in front of it (opencode through the wrapper is measured
    by the proxy: O_observe)."""
    if cfg.get("telemetry_only"):
        return True
    proxied = (cfg.get("role") == "observe" or bool(cfg.get("fixes_on"))) and not cfg.get("hosted_proxy")
    return agent is not None and agent not in READABLE_AGENTS and not proxied


def jetty_tokens(rec: dict) -> dict | None:
    """Jetty's token counts for a run, when all three are there: prompt (not read from or written to
    the cache: 18 beside 805,780 cache reads on the first live run, as Anthropic counts), cache reads,
    cache writes."""
    t = rec.get("telemetry") or {}
    vals = {k: t.get(k) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals.values()):
        return None
    return vals


def tests_pass(run_dir: Path) -> str | None:
    """The `tests-pass` check's own status (pass, fail, error), wherever Jetty put it: the run step's
    outputs.evaluation.checks (agent-evaluations, "Where to read them"), validation_report.json,
    code_checks.json."""
    for name in ("trajectory.json", "files/validation_report.json", "files/code_checks.json"):
        doc = _read_json(run_dir / name)
        for d in _dicts(doc):
            if (d.get("id") or d.get("check_id")) == "tests-pass" and isinstance(d.get("status"), str):
                return d["status"]
    return None


def prefixwise_numbers(run_dir: Path) -> tuple[dict | None, str | None]:
    files = run_dir / "files" / "prefixwise"
    summary = _read_json(files / "summary.json")
    writer = (summary or {}).get("writer")
    if summary and writer == "wrapper" and summary.get("prompt_tokens"):
        return summary, "wrapper"
    check = _from_check(run_dir)
    if check and check.get("prompt_tokens"):
        return check, "jetty-check"
    if summary and summary.get("prompt_tokens"):
        return summary, writer or "agent-step"
    return None, None


def proxy_evidence(run_dir: Path, pw: dict | None, cfg: dict, trust_hosted: bool) -> tuple[bool | None, str | None]:
    """For an arm with the proxy on: did this run's requests go through it, in the arm's mode?"""
    want = "optimize" if cfg.get("fixes_on") else ("observe" if cfg.get("role") == "observe" else None)
    if want is None:
        return None, None
    if cfg.get("hosted_proxy"):
        if trust_hosted:
            return True, "hosted proxy: unverified (counted because of --trust-hosted)"
        return False, "hosted proxy: no evidence in the run that requests went through it (--trust-hosted counts it)"
    w = _read_json(run_dir / "files" / "prefixwise" / "wrapper.json")
    if not w:
        return False, "the wrapper did not run (no wrapper.json): Jetty may have bypassed it"
    if w.get("mode") != want:
        return False, f"the wrapper ran in mode {w.get('mode')!r}, not {want!r}" + (f" ({w['note']})" if w.get("note") else "")
    proxy = (pw or {}).get("proxy") or ((_read_json(run_dir / "files" / "prefixwise" / "summary.json") or {}).get("proxy"))
    seen = (proxy or {}).get("requests") or 0
    logged = (pw or {}).get("requests") or 0
    if not seen:
        return False, "the proxy saw no requests"
    if (pw or {}).get("source") == "proxy":  # no log to hold it against (opencode): the proxy is the record
        return True, f"wrapper in {want} mode; the proxy is the only record ({seen} requests)"
    if logged and seen < 0.5 * logged:
        return False, f"the proxy saw {seen} of the {logged} requests in the log"
    return True, f"wrapper in {want} mode; the proxy saw the requests"


def _state(status: str | None, has_dir: bool, step_ok) -> str:
    if status in MISSING:
        return "missing"
    if status in FAILED or (status == "completed" and step_ok is False):
        return "failed to finish"
    if status == "completed":
        return "finished" if has_dir else "missing"
    return "running"


def load_runs(root: Path, trust_hosted: bool = False) -> list[dict]:
    manifest = _read_json(root / "manifest.json") or {}
    arm_config = manifest.get("arm_config") or {}
    dirs = {}
    for rj in sorted(root.glob("*/*/run.json")):
        rec = _read_json(rj)
        if isinstance(rec, dict):
            dirs[(rec.get("arm"), rec.get("index"))] = (rj.parent, rec)
    records = manifest.get("runs")
    if not isinstance(records, list):  # no manifest: the folders are all there is
        records = [rec for _, rec in dirs.values()]
    runs = []
    for m in records:
        key = (m.get("arm"), m.get("index"))
        d, rec = dirs.get(key, (None, m))
        status = rec.get("status") if d is not None else m.get("status")
        state = _state(status, d is not None, rec.get("step_success"))
        cfg = arm_config.get(key[0], {})
        want = arm_runtime(manifest, key[0])
        run = {"arm": key[0], "index": key[1], "trajectory_id": rec.get("trajectory_id"), "status": status,
               "state": state, "verdict": rec.get("verdict") if state == "finished" else None, "tests_pass": None,
               "passed": False, "pw": None, "pw_source": None, "cost": None, "cost_source": None,
               "jetty_cost": None, "jetty_tokens": None, "evidence": None, "evidence_note": None,
               "report_errors": 0, "unpriced": [], "runtime": {}, "want": want, "check_error": None,
               "telemetry_only": telemetry_only(cfg, want.get("agent"))}
        if state == "finished":
            runtime = run_runtime(d, rec)
            tonly = telemetry_only(cfg, runtime.get("agent") or want.get("agent"))
            pw, source = (None, None) if tonly else prefixwise_numbers(d)
            check = None if tonly else _from_check(d)
            tp = tests_pass(d)
            jetty_cost = (rec.get("telemetry") or {}).get("estimated_cost_usd")
            jetty_cost = jetty_cost if isinstance(jetty_cost, (int, float)) else None
            cost = (pw or {}).get("cost_usd")
            cost = cost if isinstance(cost, (int, float)) else None
            ev, note = proxy_evidence(d, pw, cfg, trust_hosted)
            if runtime.get("agent") and want.get("agent") and runtime["agent"] != want["agent"]:
                ev, note = False, (f"Jetty ran {runtime['agent']}, not {want['agent']} (the arm's agent override "
                                   "did not take)")
            run.update(pw=pw, pw_source=source, tests_pass=tp, passed=tp == "pass", jetty_cost=jetty_cost,
                       jetty_tokens=jetty_tokens(rec), runtime=runtime, telemetry_only=tonly,
                       cost=cost if cost is not None else jetty_cost,
                       cost_source="prefixwise" if cost is not None else ("jetty" if jetty_cost is not None else None),
                       evidence=ev, evidence_note=note, report_errors=(pw or {}).get("errors") or 0,
                       unpriced=(pw or {}).get("unpriced_models") or [],
                       check_error=(check.get("error") or check.get("first_error") or "no numbers")
                       if check and not check.get("prompt_tokens") else None)
        runs.append(run)
    return runs


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def arm_stats(runs: list[dict]) -> dict:
    excluded = [r for r in runs if r["evidence"] is False]
    counted = [r for r in runs if r["evidence"] is not False]
    done = [r for r in counted if r["state"] == "finished"]
    with_pw = [r for r in done if r["pw"]]
    prompt = sum(r["pw"].get("prompt_tokens") or 0 for r in with_pw)
    cached = sum(r["pw"].get("cached_tokens") or 0 for r in with_pw)
    costs = [r["cost"] for r in done if r["cost"] is not None]
    causes: dict[str, dict] = {}
    for r in with_pw:
        for c in r["pw"].get("causes") or []:
            agg = causes.setdefault(c["cause"], {"cost": 0.0, "tokens": 0, "requests": 0})
            agg["cost"] += c.get("avoidable_cost_usd") or 0
            agg["tokens"] += c.get("avoidable_tokens") or 0
            agg["requests"] += c.get("requests") or 0
    proxies = [r["pw"]["proxy"] for r in with_pw if isinstance(r["pw"].get("proxy"), dict)]
    fix = [p.get("fix_addressable") or {} for p in proxies]
    states = {s: sum(r["state"] == s for r in counted) for s in ("finished", "running", "failed to finish", "missing")}
    passed = sum(r["passed"] for r in done)
    jt = [r["jetty_tokens"] for r in done if r["jetty_tokens"]]
    j_read = sum(t["cache_read_tokens"] for t in jt)
    j_all = sum(t["input_tokens"] + t["cache_read_tokens"] + t["cache_write_tokens"] for t in jt)
    ran: dict[str, int] = {}  # what Jetty ran, over the finished runs (left-out ones included)
    for r in runs:
        if r["state"] == "finished" and r["runtime"].get("agent"):
            label = f"{r['runtime'].get('agent')}, {r['runtime'].get('model')}"
            ran[label] = ran.get(label, 0) + 1
    return {
        "telemetry_only": any(r["telemetry_only"] for r in runs),
        # opencode through the image's wrapper: Prefixwise's numbers are the proxy's, not a log's
        "from_proxy": any((r["pw"] or {}).get("source") == "proxy" for r in runs),
        "agent": runs[0]["want"].get("agent") if runs else None,
        "want": runs[0]["want"] if runs else {},
        "ran": ran,
        "jetty_cache_read_share": j_read / j_all if j_all else None,
        "jetty_runs_with_tokens": len(jt),
        "jetty_prompt_per_run": _mean([t["input_tokens"] for t in jt]),
        "jetty_read_per_run": _mean([t["cache_read_tokens"] for t in jt]),
        "jetty_write_per_run": _mean([t["cache_write_tokens"] for t in jt]),
        "check_errors": [r for r in done if r["check_error"]],
        "runs": len(counted), "excluded": excluded, "states": states, "passed": passed,
        "verdict_pass": sum(r["verdict"] == "pass" for r in done),
        "no_tests_result": sum(r["tests_pass"] is None for r in done),
        "unverified": sum(1 for r in counted if r["evidence"] and "unverified" in (r["evidence_note"] or "")),
        "with_pw": len(with_pw),
        "sources": {s: sum(r["pw_source"] == s for r in with_pw) for s in ("wrapper", "jetty-check", "agent-step")},
        "cost_sources": {s: sum(r["cost_source"] == s for r in done) for s in ("prefixwise", "jetty")},
        "report_errors": [r for r in done if r["report_errors"]],
        "unpriced": sorted({m for r in done for m in r["unpriced"]}),
        "cache_read_share": cached / prompt if prompt else None,
        "prompt_tokens_per_run": prompt / len(with_pw) if with_pw else None,
        "cost_mean": _mean(costs), "cost_min": min(costs) if costs else None,
        "cost_max": max(costs) if costs else None, "cost_total": sum(costs),
        "unknown_cost": len(counted) - len(costs),
        "jetty_cost_mean": _mean([r["jetty_cost"] for r in done]),
        "avoidable_tokens_mean": _mean([r["pw"].get("avoidable_tokens") for r in with_pw]),
        "avoidable_cost_mean": _mean([r["pw"].get("avoidable_cost_usd") for r in with_pw]),
        "fix_tokens_mean": _mean([f.get("tokens") for f in fix]) if proxies else None,
        "fix_cost_mean": _mean([f.get("cost_usd") for f in fix]) if proxies else None,
        "proxied_runs": len(proxies),
        "causes": sorted(causes.items(), key=lambda kv: (-kv[1]["cost"], -kv[1]["tokens"])),
        "cost_per_success": (sum(costs) / passed) if passed and costs else None,
    }


def usd(x, lower_bound=False) -> str:
    if x is None:
        return "n/a"
    s = f"${x:,.4f}" if abs(x) < 1 else f"${x:,.2f}"
    return ("at least " + s) if lower_bound else s


def pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def num(x) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def _norm(arm: dict) -> dict:
    p = json.loads(json.dumps(arm.get("init_params") or {}))
    env = p.pop("agent_env", None) or {}
    env.pop("PREFIXWISE_MODE", None)
    if env:
        p["agent_env"] = env
    return p


def _differs(a: dict, b: dict) -> list[str]:
    """What differs between two arms' init_params, other than the wrapper's mode."""
    pa, pb = _norm(a), _norm(b)
    return sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))


def render(root: Path, runs: list[dict], baseline: str | None, treatment: str | None) -> tuple[str, dict]:
    manifest = _read_json(root / "manifest.json") or {}
    order = manifest.get("arms") or sorted({r["arm"] for r in runs})
    cfg = manifest.get("arm_config") or {}
    stats = {a: arm_stats([r for r in runs if r["arm"] == a]) for a in order}
    lines = [f"# Prefixwise on Jetty: {root.name}", ""]
    lines.append(f"Workspace/task: {manifest.get('workspace', '?')}/{manifest.get('task', '?')}; "
                 f"model: {manifest.get('model') or 'the runbook default'} via "
                 f"{manifest.get('model_provider') or 'the runbook default'}; {len(runs)} runs in the manifest.")
    for a in order:
        if cfg.get(a, {}).get("label"):
            lines.append(f"- **{a}**: {cfg[a]['label']}")
    lines += ["", "| | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(stats[a]) for a in order) + " |")

    def no_causes(s) -> str:
        return f"no cause analysis (Prefixwise can't read {s['agent'] or 'this agent'}'s logs)"

    def pw_row(name, fn):
        """A row only Prefixwise's import of the agent's log can fill."""
        row(name, lambda s: no_causes(s) if s["telemetry_only"] else fn(s))

    def agent_cell(s) -> str:
        w = s["want"]
        cell = f"{w.get('agent')}, {w.get('model') or 'the runbook default'} ({w.get('model_provider') or '?'})"
        asked = f"{w.get('agent')}, {w.get('model')}"
        other = [f"{x} in {n} run(s)" for x, n in sorted(s["ran"].items()) if x != asked]
        return cell + (f"; but Jetty ran {'; '.join(other)}" if other else "")

    row("agent, model (provider)", agent_cell)
    row("measured by", lambda s: "Jetty's telemetry only" if s["telemetry_only"] else
        "Prefixwise, from the proxy in front of the agent; Jetty's telemetry beside it" if s.get("from_proxy") else
        "Prefixwise, from the agent's own log; Jetty's telemetry beside it")
    row("runs: finished / running / failed to finish / missing",
        lambda s: " / ".join(str(s["states"][k]) for k in ("finished", "running", "failed to finish", "missing")))
    row("passed (tests-pass) / finished", lambda s: f"{s['passed']} / {s['states']['finished']}"
        + (f" ({s['no_tests_result']} with no tests-pass result)" if s["no_tests_result"] else ""))
    row("Jetty's overall verdict pass / finished", lambda s: f"{s['verdict_pass']} / {s['states']['finished']}")
    pw_row("Prefixwise report from wrapper / check / agent step",
           lambda s: f"{s['sources']['wrapper']} / {s['sources']['jetty-check']} / {s['sources']['agent-step']}"
           + (f"; {len(s['report_errors'])} with errors" if s["report_errors"] else ""))
    pw_row("cache-read share of prompt tokens (Prefixwise)", lambda s: pct(s["cache_read_share"]))
    row("cache-read share of prompt tokens (Jetty's telemetry)", lambda s: pct(s["jetty_cache_read_share"]))
    pw_row("prompt tokens per run (Prefixwise)", lambda s: num(s["prompt_tokens_per_run"]))
    row("Jetty's tokens per run: uncached prompt / cache read / cache write",
        lambda s: (f"{num(s['jetty_prompt_per_run'])} / {num(s['jetty_read_per_run'])} / "
                   f"{num(s['jetty_write_per_run'])}") if s["jetty_runs_with_tokens"] else "n/a")
    row("cost source: Prefixwise / Jetty's estimate",
        lambda s: f"{s['cost_sources']['prefixwise']} / {s['cost_sources']['jetty']}"
        + (" (mixed)" if s["cost_sources"]["prefixwise"] and s["cost_sources"]["jetty"] else ""))
    row("cost per run at list price, mean (min to max)",
        lambda s: (f"{usd(s['cost_mean'])} ({usd(s['cost_min'])} to {usd(s['cost_max'])})"
                   + (" mixed sources" if s["cost_sources"]["prefixwise"] and s["cost_sources"]["jetty"] else ""))
        if s["cost_mean"] is not None else "n/a")
    row("Jetty's estimated cost per run", lambda s: usd(s["jetty_cost_mean"]))
    pw_row("avoidable tokens per run", lambda s: num(s["avoidable_tokens_mean"]))
    pw_row("avoidable cost per run", lambda s: usd(s["avoidable_cost_mean"]))
    pw_row("top avoidable causes (over all runs)",
           lambda s: "; ".join(f"{c} {usd(v['cost'])} ({v['tokens']:,} tokens)" for c, v in s["causes"][:3]) or "none")
    row("cost per successful run (list price, not your bill)",
        lambda s: usd(s["cost_per_success"], lower_bound=s["unknown_cost"] > 0) if s["passed"] else "no run passed")
    lines += ["", "Costs are at the model vendor's list price (Anthropic's, OpenAI's), not your bill: Prefixwise prices each request from its dated price table (a gateway's model ids through price aliases); what the trial, a gateway or your provider charges can differ. Jetty's own estimate has its own row, and is the only cost for an arm measured by Jetty's telemetry only."]
    lines += ["", "Jetty's cache-read share is cache reads over uncached prompt, cache-read and cache-write tokens "
              "together, which assumes Jetty's prompt count leaves the cached tokens out (it did on the first "
              "Claude Code run: 18 prompt tokens beside 805,780 cache reads). If an agent's telemetry counts "
              "them inside the prompt instead, this share is too low."]
    agents = {stats[a]["agent"] for a in order}
    if len(agents) > 1:
        lines += ["", f"The arms run different agents ({', '.join(sorted(str(x) for x in agents))}), with their own "
                  "models, prompts and tools: read them side by side, not as the effect of caching alone."]
    lines.append("")
    for a in order:
        s = stats[a]
        st = s["states"]
        if s["telemetry_only"]:
            lines.append(f"- {a}: {no_causes(s)}. Its hit rate and cost are Jetty's telemetry, which Jetty calls "
                         f"best-effort for {s['agent']}: a run with no token counts has no share and only Jetty's "
                         "cost estimate, if any.")
        for r in s["check_errors"]:
            lines.append(f"- {a} #{r['index']}: the prefixwise-summary check printed no numbers ({r['check_error']}).")
        if st["running"] or st["missing"]:
            lines.append(f"- {a}: {st['running']} run(s) not finished and {st['missing']} missing are counted as "
                         "not passed with no cost: run `run_benchmark.py fetch` to collect them.")
        if s["unknown_cost"]:
            lines.append(f"- {a}: {s['unknown_cost']} run(s) with no cost are left out of the cost figures, so its "
                         "cost per successful run is a lower bound.")
        for r in s["excluded"]:
            lines.append(f"- {a} #{r['index']} ({r['trajectory_id']}) left out: {r['evidence_note']}.")
        if s["unverified"]:
            lines.append(f"- {a}: {s['unverified']} run(s) counted as going through a hosted proxy, unverified.")
        for r in s["report_errors"]:
            lines.append(f"- {a} #{r['index']}: its Prefixwise report has {r['report_errors']} error(s) "
                         "(files/prefixwise/meta.json): its numbers may be partial.")
        if s["unpriced"]:
            lines.append(f"- {a}: no price for {', '.join(s['unpriced'])}: those requests have no Prefixwise cost.")
        if s["sources"]["agent-step"]:
            lines.append(f"- {a}: {s['sources']['agent-step']} run(s) have only the agent's own report, which "
                         "misses the session's last requests.")
        if s["no_tests_result"]:
            lines.append(f"- {a}: {s['no_tests_result']} finished run(s) have no tests-pass result in the files: "
                         "counted as not passed.")

    observe = [a for a in order if cfg.get(a, {}).get("role") == "observe"]
    fixes = [a for a in order if cfg.get(a, {}).get("fixes_on")]
    plain = [a for a in order if a not in observe and a not in fixes and not cfg.get(a, {}).get("hosted_proxy")]

    def same_agent(arm: str, among: list[str]) -> list[str]:  # never compare one agent with another
        return [x for x in among if x != arm and stats.get(x, {}).get("agent") == stats.get(arm, {}).get("agent")]

    treat = treatment or (fixes[0] if fixes else None)
    if baseline:
        base = baseline
    elif treat in stats:
        pick = same_agent(treat, observe) or same_agent(treat, plain)
        base = pick[0] if pick else None
    else:
        base = observe[0] if observe else ("A" if "A" in stats else None)
    comparison = None
    if base in stats and treat in stats and base != treat:
        b, t = stats[base], stats[treat]
        is_observe = cfg.get(base, {}).get("role") == "observe" and b["proxied_runs"] > 0
        predicted = b["fix_cost_mean"] if is_observe else None
        realised = (b["cost_mean"] - t["cost_mean"]) if b["cost_mean"] is not None and t["cost_mean"] is not None \
            else None
        ratio = realised / predicted if realised is not None and predicted else None
        comparison = {"baseline": base, "treatment": treat, "predicted_per_run": predicted,
                      "predicted_tokens_per_run": b["fix_tokens_mean"] if is_observe else None,
                      "realised_per_run": realised, "realised_over_predicted": ratio}
        lines += ["", f"## The fixes: {base} to {treat}", "", "| | per run |", "|---|---|"]
        if is_observe:
            lines.append(f"| predicted saving: what {base}'s proxy ledger (fixes off) puts on "
                         f"{', '.join(FIX_CAUSES)} | {usd(predicted)} ({num(b['fix_tokens_mean'])} tokens) |")
        else:
            lines.append(f"| predicted saving | no prediction: {base} has no fixes-off proxy ledger (an A_observe "
                         "arm); the log import cannot see the causes the fixes address |")
        lines += [f"| realised: {base}'s mean cost minus {treat}'s | {usd(realised)} |",
                  "| realised / predicted | " + (pct(ratio) if ratio is not None else
                                                 ("n/a: nothing predicted" if is_observe else "n/a")) + " |",
                  f"| cache-read share, {base} to {treat} | {pct(b['cache_read_share'])} to "
                  f"{pct(t['cache_read_share'])} |",
                  f"| cost per successful run at list price, {base} to {treat} | {usd(b['cost_per_success'])} to "
                  f"{usd(t['cost_per_success'])} |", ""]
        n = min(b["states"]["finished"], t["states"]["finished"])
        lines.append(f"Realised is a difference of mean cost between unpaired agent runs, not E4's paired "
                     f"cached-token difference: each run takes its own path, so with {n} finished run(s) per arm "
                     "a difference inside the min-to-max spread is not evidence of a saving.")
        diff = _differs(cfg.get(base, {}), cfg.get(treat, {}))
        if diff:
            lines.append(f"Caution: {base} and {treat} also differ in {', '.join(diff)}, so more than the fixes "
                         "changed between them.")
    proxy_cmp = None
    # the proxy's own cost: an observe arm against the same agent's arm with no proxy (A for A_observe,
    # O for O_observe), the default-snapshot one first
    pairs = [(p, o) for o in observe if o in stats
             for p in sorted(same_agent(o, plain), key=lambda x: bool((cfg.get(x, {}).get("init_params") or {})
                                                                      .get("image")))]
    if pairs:
        p0, o0 = pairs[0]
        a0, o = stats[p0], stats[o0]
        extra = (o["cost_mean"] - a0["cost_mean"]) if o["cost_mean"] is not None and a0["cost_mean"] is not None \
            else None
        proxy_cmp = {"baseline": p0, "treatment": o0, "extra_cost_per_run": extra}
        lines += ["", f"## The proxy itself: {p0} to {o0}", "", "| | per run |", "|---|---|",
                  f"| {o0}'s mean cost minus {p0}'s (the image and the proxy, no fixes) | {usd(extra)} |",
                  f"| cache-read share, {p0} to {o0} | {pct(a0['cache_read_share'])} to "
                  f"{pct(o['cache_read_share'])} |", ""]
        if not (cfg.get(p0, {}).get("init_params") or {}).get("image"):
            lines.append(f"This also includes the image ({p0} runs on the default snapshot); an arm on the image "
                         "with the wrapper off (A_image) separates the two.")
        if p0 == "O" or stats[p0].get("telemetry_only"):
            lines.append(f"{p0}'s numbers are Jetty's telemetry and {o0}'s the proxy's: two different counts.")
    per_run = cost_per_run(runs, order)
    lines += ["", "## Prefixwise's cost against Jetty's estimate, per run", "",
              "| run | agent | Prefixwise | Jetty's estimate | difference (Prefixwise minus Jetty) |",
              "|---|---|---|---|---|"]
    def fine(x) -> str:  # 8 places, as Jetty reports it: the two estimates can agree to the cent and not beyond
        return "n/a" if x is None else f"${x:,.8f}"

    for p in per_run:
        diff = (f"{'+' if p['difference'] >= 0 else '-'}{fine(abs(p['difference']))}"
                + (f" ({p['difference'] / p['jetty']:+.2%})" if p["jetty"] else "")) if p["difference"] is not None \
            else "n/a"
        lines.append(f"| {p['arm']} #{p['index']} ({p['trajectory_id']}) | {p['agent'] or '?'} | "
                     f"{fine(p['prefixwise']) if p['prefixwise'] is not None else p['why_none']} | "
                     f"{fine(p['jetty'])} | {diff}{'' if p['counted'] else ' (left out above)'} |")
    if not per_run:
        lines.append("| no finished run | | | | |")
    lines += ["", "Both are estimates at list price from token counts: Prefixwise's from the agent's log and its "
              "dated price table, Jetty's from its own telemetry. A difference says they counted or priced the "
              "tokens differently, not which one is your bill."]
    data = {"arms": {a: {k: v for k, v in s.items() if k not in ("excluded", "report_errors", "check_errors")}
                     for a, s in stats.items()},
            "comparison": comparison, "proxy": proxy_cmp, "cost_per_run": per_run}
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)) + "\n", data


def cost_per_run(runs: list[dict], order: list[str]) -> list[dict]:
    """Each finished run: Prefixwise's cost, Jetty's estimate, and Prefixwise's minus Jetty's."""
    out = []
    for r in sorted((r for r in runs if r["state"] == "finished"),
                    key=lambda r: (order.index(r["arm"]) if r["arm"] in order else len(order), r["index"] or 0)):
        pw = (r["pw"] or {}).get("cost_usd")
        pw = pw if isinstance(pw, (int, float)) else None
        agent = r["runtime"].get("agent") or r["want"].get("agent")
        why = (f"n/a: no cause analysis (Prefixwise can't read {agent}'s logs)" if r["telemetry_only"] else
               "n/a: no Prefixwise report" if not r["pw"] else "n/a: unpriced")
        out.append({"arm": r["arm"], "index": r["index"], "trajectory_id": r["trajectory_id"], "agent": agent,
                    "prefixwise": pw, "jetty": r["jetty_cost"], "why_none": why if pw is None else None,
                    "difference": pw - r["jetty_cost"] if pw is not None and r["jetty_cost"] is not None else None,
                    "counted": r["evidence"] is not False})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--baseline", help="the fixes-off arm (default: the observe arm, A_observe)")
    p.add_argument("--treatment", help="the fixes-on arm (default: B)")
    p.add_argument("--trust-hosted", action="store_true",
                   help="count a hosted-proxy arm's runs as fixes on without evidence (marked unverified)")
    p.add_argument("--json", action="store_true", help="print the numbers as JSON instead")
    p.add_argument("--write", action="store_true", help="also write comparison.md into the folder")
    a = p.parse_args(argv)
    root = Path(a.run_dir)
    runs = load_runs(root, a.trust_hosted)
    if not runs:
        print(f"No runs under {root} (expected manifest.json and <arm>/<n>-<id>/run.json from run_benchmark.py).",
              file=sys.stderr)
        return 1
    text, data = render(root, runs, a.baseline, a.treatment)
    print(json.dumps(data, indent=2, default=str) if a.json else text, end="" if not a.json else "\n")
    if a.write:
        (root / "comparison.md").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
