#!/usr/bin/env python3
"""Write Prefixwise's report on the Claude Code session logs in this sandbox.

Used three ways in the Jetty benchmark (experiments/jetty/README.md):

  agent-step   the runbook's last step: the agent runs it, so its own last few requests
               are not in the log yet
  wrapper      the image's `claude` wrapper runs it after the real CLI has exited:
               the whole session, written before Jetty collects /app/results
  jetty-check  a Jetty code check runs it with --summary-only after the agent has exited:
               Jetty keeps check output (code_checks.json), not files written then, so it
               prints one PREFIXWISE_SUMMARY line instead

Steps: find Prefixwise 0.13.0 (on PATH, else uvx, else pip into a private folder; it has
no dependencies), find Claude Code's logs ($CLAUDE_CONFIG_DIR/projects, ~/.claude/projects,
/root/.claude/projects, and any projects folder under /logs/agent), import them into a fresh
ledger with `prefixwise import claude-code`, then write `prefixwise report --json` and
`prefixwise report --share`. With --proxy-ledger, the same two reports on the proxy's ledger.

Standard library only; run it with `python3 -I`. It never fails the caller: every problem is
written to meta.json and the summary line, and the exit code is 0.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSION = "0.13.0"
SUMMARY_TAG = "PREFIXWISE_SUMMARY"
PROVEN_TOGGLES = ("canonical_tools", "auto_breakpoints")  # what `--optimize` applies in 0.13.0


def _run(cmd: list[str], env: dict | None = None, timeout: int = 240) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


def find_prefixwise(errors: list[str]) -> tuple[list[str], dict] | None:
    """The command that runs Prefixwise, and the environment it needs."""
    given = os.environ.get("PW_COLLECT_PREFIXWISE")  # e.g. "python3 -m prefixwise" (tests, or a pinned copy)
    if given:
        return shlex.split(given), {}
    exe = shutil.which("prefixwise")
    if exe:
        return [exe], {}
    uvx = shutil.which("uvx")
    if uvx:
        probe = _run([uvx, "--quiet", "--from", f"prefixwise=={VERSION}", "prefixwise", "--version"])
        if probe.returncode == 0:
            return [uvx, "--quiet", "--from", f"prefixwise=={VERSION}", "prefixwise"], {}
        errors.append(f"uvx could not run prefixwise=={VERSION}: {probe.stderr.strip()[-300:]}")
    target = Path(tempfile.gettempdir()) / f"prefixwise-{VERSION}"
    if not (target / "prefixwise").is_dir():
        pip = _run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "--target", str(target), f"prefixwise=={VERSION}"])
        if pip.returncode != 0:
            errors.append(f"pip could not install prefixwise=={VERSION}: {pip.stderr.strip()[-300:]}")
            return None
    return [sys.executable, "-m", "prefixwise"], {"PYTHONPATH": str(target)}


def _has_logs(root: Path) -> bool:
    try:
        return any(root.glob("*/*.jsonl"))
    except OSError:
        return False


def log_roots(given: list[str], only_given: bool) -> list[Path]:
    """Folders that hold Claude Code's `projects` layout (<project>/<session>.jsonl), each once."""
    cands = [Path(g) for g in given]
    if not only_given:
        cfg = os.environ.get("CLAUDE_CONFIG_DIR")
        if cfg:
            cands.append(Path(cfg) / "projects")
        cands += [Path.home() / ".claude" / "projects", Path("/root/.claude/projects")]
        base = Path("/logs/agent")  # Jetty keeps "the agent CLI's log, session and transcript" here
        if base.is_dir():
            for dirpath, dirnames, _ in os.walk(base):
                depth = len(Path(dirpath).relative_to(base).parts)
                if depth >= 4:
                    dirnames[:] = []
                if Path(dirpath).name == "projects":
                    cands.append(Path(dirpath))
    out, seen = [], set()
    for c in cands:
        try:
            key = c.resolve()
        except OSError:
            continue
        if key in seen or not c.is_dir() or not _has_logs(c):
            continue
        seen.add(key)
        out.append(c)
    return out


def summarize(report: dict | None) -> dict | None:
    """The few numbers the benchmark compares, from `prefixwise report --json`."""
    if not report:
        return None
    f = report.get("findings") or {}
    s = f.get("summary") or {}
    causes = sorted(f.get("waste") or [], key=lambda w: -(w.get("avoidable_cost_usd") or 0))
    return {
        "requests": s.get("requests"), "prompt_tokens": s.get("prompt_tokens"),
        "cached_tokens": s.get("cached_tokens"), "cache_hit_rate": s.get("cache_hit_rate"),
        "cost_usd": s.get("cost_usd"), "requests_priced": s.get("requests_priced"),
        "avoidable_tokens": s.get("avoidable_tokens"), "avoidable_cost_usd": s.get("avoidable_cost_usd"),
        "missed_cost_usd": s.get("missed_cost_usd"),
        "causes": [{"cause": w.get("cause"), "requests": w.get("requests"),
                    "avoidable_tokens": w.get("avoidable_tokens"),
                    "avoidable_cost_usd": w.get("avoidable_cost_usd"), "proxy_fix": w.get("proxy_fix")}
                   for w in causes[:5]],
        "unexplained_requests": sum(u.get("requests") or 0 for u in f.get("unexplained") or []),
    }


def _report(pw: list[str], env: dict, ledger: Path, out: Path, prefix: str, errors: list[str]) -> dict | None:
    rep = _run(pw + ["report", "--json", "--ledger", str(ledger)], env)
    data = None
    if rep.returncode == 0:
        try:
            data = json.loads(rep.stdout)
        except ValueError:
            errors.append(f"{prefix}report --json did not print JSON")
        (out / f"{prefix}report.json").write_text(rep.stdout)
    else:
        errors.append(f"{prefix}report --json exited {rep.returncode}: {rep.stderr.strip()[-300:]}")
    share = _run(pw + ["report", "--share", "--ledger", str(ledger)], env)
    (out / f"{prefix}share.txt").write_text(share.stdout if share.returncode == 0 else share.stderr)
    return data


def collect(out: Path, writer: str, mode: str | None, given: list[str], only_given: bool,
            proxy_ledger: str | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    meta: dict = {"writer": writer, "mode": mode, "written_at": time.time(), "prefixwise_wanted": VERSION,
                  "complete": writer != "agent-step", "errors": errors}
    found = find_prefixwise(errors)
    roots = log_roots(given, only_given)
    meta["log_roots"] = [str(r) for r in roots]
    summary: dict = {"writer": writer, "mode": mode, "log_roots": len(roots)}
    if found is None:
        summary["error"] = "prefixwise not available"
    else:
        pw, env = found
        meta["prefixwise_cmd"] = pw[:1] + (["..."] if len(pw) > 1 else [])
        ver = _run(pw + ["--version"], env)
        meta["prefixwise_version"] = (ver.stdout or ver.stderr).strip()
        ledger = out / "claude-code.db"
        if ledger.exists():
            ledger.unlink()  # a fresh import each time: the last writer's report covers the whole log
        imports = []
        for root in roots:
            r = _run(pw + ["import", "claude-code", "--path", str(root), "--ledger", str(ledger), "--json"], env)
            try:
                stats = json.loads(r.stdout) if r.returncode == 0 else None
            except ValueError:
                stats = None
            if stats is None:
                errors.append(f"import of {root} exited {r.returncode}: {r.stderr.strip()[-300:]}")
            imports.append({"root": str(root), "stats": stats})
        (out / "import.json").write_text(json.dumps(imports, indent=2))
        if not roots:
            errors.append("no Claude Code logs found (looked in $CLAUDE_CONFIG_DIR/projects, ~/.claude/projects, "
                          "/root/.claude/projects and /logs/agent)")
        if ledger.exists():
            summary.update(summarize(_report(pw, env, ledger, out, "", errors)) or {})
        if proxy_ledger and Path(proxy_ledger).exists():
            proxy = summarize(_report(pw, env, Path(proxy_ledger), out, "proxy-", errors))
            summary["proxy"] = proxy
    summary["errors"] = len(errors)
    meta["summary"] = summary
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="/app/results/prefixwise", help="where the reports go")
    p.add_argument("--writer", default="agent-step", choices=["agent-step", "wrapper", "jetty-check", "manual"])
    p.add_argument("--mode", default=os.environ.get("PREFIXWISE_MODE"), help="the arm's mode, recorded as given")
    p.add_argument("--logs", action="append", default=[], help="also look here for a Claude Code projects folder")
    p.add_argument("--only-given", action="store_true", help="look only in --logs folders")
    p.add_argument("--proxy-ledger", help="also report on this proxy ledger (arm B)")
    p.add_argument("--summary-only", action="store_true",
                   help="write the reports to a temporary folder and print only the summary line")
    a = p.parse_args(argv)
    try:
        if a.summary_only:
            with tempfile.TemporaryDirectory() as tmp:
                summary = collect(Path(tmp), a.writer, a.mode, a.logs, a.only_given, a.proxy_ledger)
        else:
            summary = collect(Path(a.out), a.writer, a.mode, a.logs, a.only_given, a.proxy_ledger)
    except Exception as exc:  # never fail the run or the check over a report
        summary = {"writer": a.writer, "error": f"{type(exc).__name__}: {exc}"[:300]}
    print(SUMMARY_TAG + " " + json.dumps(summary, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
