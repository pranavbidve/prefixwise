#!/usr/bin/env python3
"""Turn a folder of Jetty benchmark runs into the comparison table (markdown).

    python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date>
    python3 -I experiments/jetty/analyze.py <dir> --baseline A_observe --treatment B --write

Every run in the folder's manifest is in the table, finished or not: per arm, how many finished,
are still running, failed to finish (no verdict), or are missing (a launch with no answer, or
results never downloaded). Then, over the finished runs: passed (the `tests-pass` check's own
result, with Jetty's overall verdict beside it), the cache-read share of prompt tokens, cost per
run, avoidable tokens and cost with the top causes, and cost per successful run.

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
  jetty-check  the PREFIXWISE_SUMMARY line the prefixwise-summary check printed (code_checks.json,
               or the check entry in the trajectory), also after the agent exited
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
import sys
from pathlib import Path

SUMMARY_TAG = "PREFIXWISE_SUMMARY"
FIX_CAUSES = ("tool_reserialize", "breakpoint_misplaced")  # what --optimize addresses (Prefixwise 0.13.0)
TERMINAL = {"completed", "failed", "cancelled"}
FAILED = {"failed", "cancelled", "launch_failed"}
MISSING = {"launch_unknown", "launching"}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def summary_lines(text: str) -> list[dict]:
    """Every `PREFIXWISE_SUMMARY {...}` line in a text."""
    out = []
    for line in text.splitlines():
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


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _dicts(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _dicts(v)
    elif isinstance(node, list):
        for v in node:
            yield from _dicts(v)


def _from_check(run_dir: Path) -> dict | None:
    """The jetty-check summary line, from code_checks.json (Jetty keeps 16 KB of each check's output)
    or from the check's entry in the trajectory (the last 2 KB)."""
    for name in ("files/code_checks.json", "trajectory.json"):
        doc = _read_json(run_dir / name)
        if doc is None:
            continue
        found = [s for text in _strings(doc) for s in summary_lines(text) if s.get("writer") == "jetty-check"]
        good = [s for s in found if s.get("prompt_tokens")]
        if good or found:
            return (good or found)[-1]
    return None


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
        run = {"arm": key[0], "index": key[1], "trajectory_id": rec.get("trajectory_id"), "status": status,
               "state": state, "verdict": rec.get("verdict") if state == "finished" else None, "tests_pass": None,
               "passed": False, "pw": None, "pw_source": None, "cost": None, "cost_source": None,
               "jetty_cost": None, "evidence": None, "evidence_note": None, "report_errors": 0, "unpriced": []}
        if state == "finished":
            pw, source = prefixwise_numbers(d)
            tp = tests_pass(d)
            jetty_cost = (rec.get("telemetry") or {}).get("estimated_cost_usd")
            jetty_cost = jetty_cost if isinstance(jetty_cost, (int, float)) else None
            cost = (pw or {}).get("cost_usd")
            cost = cost if isinstance(cost, (int, float)) else None
            ev, note = proxy_evidence(d, pw, cfg, trust_hosted)
            run.update(pw=pw, pw_source=source, tests_pass=tp, passed=tp == "pass", jetty_cost=jetty_cost,
                       cost=cost if cost is not None else jetty_cost,
                       cost_source="prefixwise" if cost is not None else ("jetty" if jetty_cost is not None else None),
                       evidence=ev, evidence_note=note, report_errors=(pw or {}).get("errors") or 0,
                       unpriced=(pw or {}).get("unpriced_models") or [])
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
    return {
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

    row("runs: finished / running / failed to finish / missing",
        lambda s: " / ".join(str(s["states"][k]) for k in ("finished", "running", "failed to finish", "missing")))
    row("passed (tests-pass) / finished", lambda s: f"{s['passed']} / {s['states']['finished']}"
        + (f" ({s['no_tests_result']} with no tests-pass result)" if s["no_tests_result"] else ""))
    row("Jetty's overall verdict pass / finished", lambda s: f"{s['verdict_pass']} / {s['states']['finished']}")
    row("Prefixwise report from wrapper / check / agent step",
        lambda s: f"{s['sources']['wrapper']} / {s['sources']['jetty-check']} / {s['sources']['agent-step']}"
        + (f"; {len(s['report_errors'])} with errors" if s["report_errors"] else ""))
    row("cache-read share of prompt tokens", lambda s: pct(s["cache_read_share"]))
    row("prompt tokens per run", lambda s: num(s["prompt_tokens_per_run"]))
    row("cost source: Prefixwise / Jetty's estimate",
        lambda s: f"{s['cost_sources']['prefixwise']} / {s['cost_sources']['jetty']}"
        + (" (mixed)" if s["cost_sources"]["prefixwise"] and s["cost_sources"]["jetty"] else ""))
    row("cost per run at Anthropic list price, mean (min to max)",
        lambda s: (f"{usd(s['cost_mean'])} ({usd(s['cost_min'])} to {usd(s['cost_max'])})"
                   + (" mixed sources" if s["cost_sources"]["prefixwise"] and s["cost_sources"]["jetty"] else ""))
        if s["cost_mean"] is not None else "n/a")
    row("Jetty's estimated cost per run", lambda s: usd(s["jetty_cost_mean"]))
    row("avoidable tokens per run", lambda s: num(s["avoidable_tokens_mean"]))
    row("avoidable cost per run", lambda s: usd(s["avoidable_cost_mean"]))
    row("top avoidable causes (over all runs)",
        lambda s: "; ".join(f"{c} {usd(v['cost'])} ({v['tokens']:,} tokens)" for c, v in s["causes"][:3]) or "none")
    row("cost per successful run (list price, not your bill)",
        lambda s: usd(s["cost_per_success"], lower_bound=s["unknown_cost"] > 0) if s["passed"] else "no run passed")
    lines += ["", "Costs are at Anthropic's list price, not your bill: Prefixwise prices each request from its dated price table (a gateway's model ids through price aliases); what the trial, a gateway or your provider charges can differ. Jetty's own estimate has its own row.", ""]
    for a in order:
        s = stats[a]
        st = s["states"]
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
    base = baseline or (observe[0] if observe else ("A" if "A" in stats else None))
    treat = treatment or (fixes[0] if fixes else None)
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
    if "A" in stats and observe and observe[0] in stats:
        a0, o = stats["A"], stats[observe[0]]
        extra = (o["cost_mean"] - a0["cost_mean"]) if o["cost_mean"] is not None and a0["cost_mean"] is not None \
            else None
        proxy_cmp = {"baseline": "A", "treatment": observe[0], "extra_cost_per_run": extra}
        lines += ["", f"## The proxy itself: A to {observe[0]}", "", "| | per run |", "|---|---|",
                  f"| {observe[0]}'s mean cost minus A's (the image and the proxy, no fixes) | {usd(extra)} |",
                  f"| cache-read share, A to {observe[0]} | {pct(a0['cache_read_share'])} to "
                  f"{pct(o['cache_read_share'])} |", "",
                  "This also includes the image (A runs on the default snapshot); an A_image arm separates the two."]
    data = {"arms": {a: {k: v for k, v in s.items() if k not in ("excluded", "report_errors")}
                     for a, s in stats.items()},
            "comparison": comparison, "proxy": proxy_cmp}
    return "\n".join(lines) + "\n", data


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
