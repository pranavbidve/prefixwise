#!/usr/bin/env python3
"""Turn a folder of Jetty benchmark runs into the comparison table (markdown).

    python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date>
    python3 -I experiments/jetty/analyze.py <dir> --baseline A --treatment B --write

Reads every <arm>/<n>-<id>/run.json that run_benchmark.py saved, with the run's files. Per arm:
runs passed, the cache-read share of prompt tokens, cost per run, avoidable tokens and cost with
the top causes, and cost per successful run. Then, as experiments/e4 does, the predicted saving
(the baseline's avoidable cost) against the realised one (baseline cost minus treatment cost).

Where each run's Prefixwise numbers come from, best first:
  wrapper      files/prefixwise/summary.json written by the image's wrapper after the CLI exited
  jetty-check  the PREFIXWISE_SUMMARY line the prefixwise-summary check printed (code_checks.json,
               or the check entry in the trajectory), also after the agent exited
  agent-step   files/prefixwise/summary.json from the runbook's last step: the agent ran it, so
               the session's last few requests are missing (marked "partial")
A run with none of them still counts for pass/fail; its cost falls back to Jetty's estimate.

An arm marked "fixes_on" in the manifest counts a run only when the wrapper ran in optimize mode
and the proxy saw the requests (wrapper.json and proxy summary); other runs are listed, not mixed in.

Standard library only; run it with `python3 -I`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SUMMARY_TAG = "PREFIXWISE_SUMMARY"
OPTIMIZE_TOGGLES = ("canonical_tools", "auto_breakpoints")  # what --optimize applies in Prefixwise 0.13.0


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


def fix_evidence(run_dir: Path, pw: dict | None, arm_cfg: dict) -> tuple[bool, str]:
    """For an arm with the fixes on: did they apply on this run?"""
    if arm_cfg.get("hosted_proxy"):
        return True, "hosted proxy: not checked from inside the run"
    w = _read_json(run_dir / "files" / "prefixwise" / "wrapper.json")
    if not w:
        return False, "the wrapper did not run (no wrapper.json): Jetty may have bypassed it"
    if w.get("mode") != "optimize":
        return False, f"the wrapper ran in mode {w.get('mode')!r}" + (f" ({w['note']})" if w.get("note") else "")
    proxy = (pw or {}).get("proxy") or (_read_json(run_dir / "files" / "prefixwise" / "summary.json") or {}).get("proxy")
    if not proxy or not proxy.get("requests"):
        return False, "the proxy saw no requests"
    return True, "wrapper in optimize mode; the proxy saw the requests"


def load_runs(root: Path) -> list[dict]:
    manifest = _read_json(root / "manifest.json") or {}
    arm_config = manifest.get("arm_config") or {}
    runs = []
    for rj in sorted(root.glob("*/*/run.json")):
        rec = _read_json(rj)
        if not isinstance(rec, dict):
            continue
        d = rj.parent
        pw, source = prefixwise_numbers(d)
        cfg = arm_config.get(rec.get("arm"), {})
        applied, why = fix_evidence(d, pw, cfg) if cfg.get("fixes_on") else (None, None)
        jetty_cost = (rec.get("telemetry") or {}).get("estimated_cost_usd")
        cost = (pw or {}).get("cost_usd")
        runs.append({
            "arm": rec.get("arm"), "index": rec.get("index"), "trajectory_id": rec.get("trajectory_id"),
            "status": rec.get("status"), "verdict": rec.get("verdict"), "step_success": rec.get("step_success"),
            "passed": rec.get("verdict") == "pass" and rec.get("status") == "completed"
                      and rec.get("step_success") is not False,
            "pw": pw, "pw_source": source,
            "cost": cost if isinstance(cost, (int, float)) else
                    (jetty_cost if isinstance(jetty_cost, (int, float)) else None),
            "cost_source": "prefixwise" if isinstance(cost, (int, float)) else
                           ("jetty" if isinstance(jetty_cost, (int, float)) else None),
            "jetty_cost": jetty_cost if isinstance(jetty_cost, (int, float)) else None,
            "fix_applied": applied, "fix_note": why,
        })
    # runs that never got a run.json (launch failures) are in the manifest only
    seen = {(r["arm"], r["index"]) for r in runs}
    for rec in manifest.get("runs", []):
        if (rec.get("arm"), rec.get("index")) not in seen and rec.get("status") == "launch_failed":
            runs.append({"arm": rec.get("arm"), "index": rec.get("index"), "trajectory_id": None,
                         "status": "launch_failed", "verdict": None, "step_success": None, "passed": False,
                         "pw": None, "pw_source": None, "cost": None, "cost_source": None, "jetty_cost": None,
                         "fix_applied": None, "fix_note": None})
    return runs


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def arm_stats(runs: list[dict], fixes_on: bool) -> dict:
    excluded = [r for r in runs if fixes_on and r["fix_applied"] is False]
    counted = [r for r in runs if r not in excluded]
    with_pw = [r for r in counted if r["pw"]]
    prompt = sum(r["pw"]["prompt_tokens"] or 0 for r in with_pw)
    cached = sum(r["pw"]["cached_tokens"] or 0 for r in with_pw)
    costs = [r["cost"] for r in counted if r["cost"] is not None]
    passed = sum(r["passed"] for r in counted)
    causes: dict[str, dict] = {}
    for r in with_pw:
        for c in r["pw"].get("causes") or []:
            agg = causes.setdefault(c["cause"], {"cost": 0.0, "tokens": 0, "requests": 0,
                                                 "proxy_fix": c.get("proxy_fix")})
            agg["cost"] += c.get("avoidable_cost_usd") or 0
            agg["tokens"] += c.get("avoidable_tokens") or 0
            agg["requests"] += c.get("requests") or 0
    avoid_cost = [r["pw"].get("avoidable_cost_usd") for r in with_pw]
    addressable = [sum(c.get("avoidable_cost_usd") or 0 for c in r["pw"].get("causes") or []
                       if c.get("proxy_fix") in OPTIMIZE_TOGGLES) for r in with_pw]
    proxies = [r["pw"].get("proxy") for r in with_pw if r["pw"].get("proxy")]
    proxy_addressable = [sum(c.get("avoidable_cost_usd") or 0 for c in p.get("causes") or []
                             if c.get("proxy_fix") in OPTIMIZE_TOGGLES) for p in proxies]
    unknown_cost = len(counted) - len(costs)
    return {
        "runs": len(counted), "excluded": excluded, "passed": passed,
        "completed": sum(r["status"] == "completed" for r in counted),
        "run_failed": sum(r["status"] != "completed" for r in counted),
        "with_pw": len(with_pw), "sources": {s: sum(r["pw_source"] == s for r in with_pw)
                                             for s in ("wrapper", "jetty-check", "agent-step")},
        "cache_read_share": cached / prompt if prompt else None,
        "prompt_tokens_per_run": prompt / len(with_pw) if with_pw else None,
        "cost_mean": _mean(costs), "cost_min": min(costs) if costs else None,
        "cost_max": max(costs) if costs else None, "cost_total": sum(costs), "unknown_cost": unknown_cost,
        "jetty_cost_mean": _mean([r["jetty_cost"] for r in counted]),
        "avoidable_tokens_mean": _mean([r["pw"].get("avoidable_tokens") for r in with_pw]),
        "avoidable_cost_mean": _mean(avoid_cost),
        "addressable_cost_mean": _mean(addressable),
        "proxy_addressable_cost_mean": _mean(proxy_addressable) if proxies else None,
        "causes": sorted(causes.items(), key=lambda kv: -kv[1]["cost"]),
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


def render(root: Path, runs: list[dict], baseline: str | None, treatment: str | None) -> tuple[str, dict]:
    manifest = _read_json(root / "manifest.json") or {}
    order = manifest.get("arms") or sorted({r["arm"] for r in runs})
    arm_cfg = manifest.get("arm_config") or {}
    stats = {a: arm_stats([r for r in runs if r["arm"] == a], bool(arm_cfg.get(a, {}).get("fixes_on")))
             for a in order}
    lines = [f"# Prefixwise on Jetty: {root.name}", ""]
    lines.append(f"Workspace/task: {manifest.get('workspace', '?')}/{manifest.get('task', '?')}; "
                 f"model: {manifest.get('model') or 'the runbook default'}; "
                 f"{sum(s['runs'] for s in stats.values())} runs counted.")
    for a in order:
        if arm_cfg.get(a, {}).get("label"):
            lines.append(f"- **{a}**: {arm_cfg[a]['label']}")
    lines += ["", "| | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(stats[a]) for a in order) + " |")

    row("runs passed / counted", lambda s: f"{s['passed']} / {s['runs']}")
    row("runs that did not complete (no verdict)", lambda s: str(s["run_failed"]))
    row("runs with a Prefixwise report (wrapper / check / agent step)",
        lambda s: f"{s['with_pw']} ({s['sources']['wrapper']} / {s['sources']['jetty-check']} / "
                  f"{s['sources']['agent-step']})")
    row("cache-read share of prompt tokens", lambda s: pct(s["cache_read_share"]))
    row("prompt tokens per run", lambda s: num(s["prompt_tokens_per_run"]))
    row("cost per run, mean (min to max)",
        lambda s: f"{usd(s['cost_mean'])} ({usd(s['cost_min'])} to {usd(s['cost_max'])})"
        if s["cost_mean"] is not None else "n/a")
    row("Jetty's estimated cost per run", lambda s: usd(s["jetty_cost_mean"]))
    row("avoidable tokens per run", lambda s: num(s["avoidable_tokens_mean"]))
    row("avoidable cost per run", lambda s: usd(s["avoidable_cost_mean"]))
    row("top avoidable causes (cost over all runs)",
        lambda s: "; ".join(f"{c} {usd(v['cost'])}" for c, v in s["causes"][:3]) or "none")
    row("cost per successful run",
        lambda s: usd(s["cost_per_success"], lower_bound=s["unknown_cost"] > 0) if s["passed"] else "no run passed")
    lines.append("")
    for a in order:
        s = stats[a]
        if s["unknown_cost"]:
            lines.append(f"- {a}: {s['unknown_cost']} run(s) with no cost (no Prefixwise report and no Jetty "
                         "estimate) are left out of the cost figures, so its cost per successful run is a lower bound.")
        for r in s["excluded"]:
            lines.append(f"- {a} #{r['index']} ({r['trajectory_id']}) left out: {r['fix_note']}.")
        partial = s["sources"]["agent-step"]
        if partial:
            lines.append(f"- {a}: {partial} run(s) have only the agent's own report, which misses the session's "
                         "last requests.")

    comparison = None
    base = baseline or ("A" if "A" in stats else (order[0] if order else None))
    treat = treatment or ("B" if "B" in stats else (order[1] if len(order) > 1 else None))
    if base in stats and treat in stats and base != treat:
        b, t = stats[base], stats[treat]
        predicted = b["avoidable_cost_mean"]
        realised = (b["cost_mean"] - t["cost_mean"]) if b["cost_mean"] is not None and t["cost_mean"] is not None \
            else None
        ratio = realised / predicted if realised is not None and predicted else None
        comparison = {"baseline": base, "treatment": treat, "predicted_per_run": predicted,
                      "addressable_per_run": b["addressable_cost_mean"], "realised_per_run": realised,
                      "realised_over_predicted": ratio}
        lines += ["", f"## Predicted against realised ({base} to {treat})", "",
                  "| | per run |", "|---|---|",
                  f"| predicted saving: {base}'s avoidable cost | {usd(predicted)} |",
                  f"| of which the --optimize fixes address (canonical_tools, auto_breakpoints) "
                  f"| {usd(b['addressable_cost_mean'])} |"]
        observe = [a for a in order if stats[a]["proxy_addressable_cost_mean"] is not None and a != treat]
        for a in observe:
            lines.append(f"| E4-style prediction from {a}'s proxy ledger (fixes off) "
                         f"| {usd(stats[a]['proxy_addressable_cost_mean'])} |")
        lines += [f"| realised saving: {base} cost minus {treat} cost | {usd(realised)} |",
                  f"| realised / predicted | {pct(ratio)} |",
                  f"| cache-read share, {base} to {treat} | {pct(b['cache_read_share'])} to "
                  f"{pct(t['cache_read_share'])} |",
                  f"| cost per successful run, {base} to {treat} | {usd(b['cost_per_success'])} to "
                  f"{usd(t['cost_per_success'])} |", ""]
        n = min(b["runs"], t["runs"])
        lines.append(f"Each agent run takes its own path, so per-run cost varies (see min to max above). "
                     f"With {n} run(s) per arm, a difference inside that spread is not evidence of a saving. "
                     "Prefixwise's log import cannot name the causes the --optimize fixes address (the log "
                     "holds usage, not the prompt), so the addressable line comes from a proxy ledger when an "
                     "observe arm ran, and is otherwise zero by construction.")
    return "\n".join(lines) + "\n", {"arms": {a: {k: v for k, v in s.items() if k != "excluded"}
                                              for a, s in stats.items()},
                                     "comparison": comparison}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--baseline", help="arm whose avoidable cost is the prediction (default A)")
    p.add_argument("--treatment", help="arm with the fixes on (default B)")
    p.add_argument("--json", action="store_true", help="print the numbers as JSON instead")
    p.add_argument("--write", action="store_true", help="also write comparison.md into the folder")
    a = p.parse_args(argv)
    root = Path(a.run_dir)
    runs = load_runs(root)
    if not runs:
        print(f"No runs under {root} (expected <arm>/<n>-<id>/run.json from run_benchmark.py).", file=sys.stderr)
        return 1
    text, data = render(root, runs, a.baseline, a.treatment)
    if a.json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(text, end="")
    if a.write:
        (root / "comparison.md").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
