#!/usr/bin/env python3
"""Write Prefixwise's report on the agent's own session logs in this sandbox (Claude Code or Codex).

Used three ways in the Jetty benchmark (experiments/jetty/README.md):

  agent-step   the runbook's last step: the agent runs it, so its own last few requests
               are not in the log yet
  wrapper      the image's `claude` wrapper runs it after the real CLI has exited:
               the whole session, written before Jetty collects /app/results
  jetty-check  a Jetty code check runs it with --summary-only after the agent has exited:
               Jetty keeps check output (code_checks.json), not files written then, so it
               prints one PREFIXWISE_SUMMARY line instead

Steps: find Prefixwise 0.13.1 (on PATH, else uvx, else pip into a private folder; it has
no dependencies), find the agent's logs, import them into a fresh ledger, then write
`prefixwise report --json` and `prefixwise report --share`. With --proxy-ledger, the same two
reports on the proxy's ledger. The logs it looks for:

  Claude Code  $CLAUDE_CONFIG_DIR/projects, ~/.claude/projects, /root/.claude/projects, and any
               projects folder under /logs/agent; imported with `prefixwise import claude-code`
  Codex        $CODEX_HOME, ~/.codex, /root/.codex and /logs/agent, wherever they hold Codex's
               rollout-*.jsonl files; imported with `prefixwise import codex`
  opencode     Prefixwise has no importer for it. Through the image's `opencode` wrapper its requests
               go through the Prefixwise proxy instead, and the proxy's ledger is the run's record

Whichever exist are imported into one ledger named after the agent (claude-code.db, codex.db), and
the summary names the agent the logs came from ("agent"). For an agent whose logs Prefixwise cannot
read (--agent opencode, or the opencode wrapper's wrapper.json in --out), no logs are looked for and the
proxy's ledger is the record: its numbers are the summary's own and "source" says "proxy" (an empty
ledger is an error). Claude Code or Codex with no logs found stays an error, whatever the proxy saw. The proxy ledger is --proxy-ledger, else <--out>/proxy.db when it exists
(so the Jetty check finds the one the wrapper wrote).

Model ids through an OpenRouter-compatible gateway are written with a dot
(`anthropic/claude-haiku-5.5`), which Prefixwise 0.13.1's price table does not match (it has
`claude-haiku-5-5`). So the import runs with PREFIXWISE_PRICES pointing at a file of aliases: each
dotted id gets its dashed row's rates, unchanged, and every OpenAI and Anthropic row is also listed
under OpenRouter's vendor-prefixed id (`openai/gpt-5.6-luna`, `anthropic/claude-haiku-5.5`).
--write-price-aliases FILE writes only that file (the wrapper uses it for `prefixwise run`).

Standard library only; run it with `python3 -I`. It never fails its caller: every problem is
written to meta.json and the summary line, and the exit code is 0. --deadline bounds the whole
run (each Prefixwise call gets what is left of it).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSION = "0.13.1"
SUMMARY_TAG = "PREFIXWISE_SUMMARY"
# The causes the proxy's --optimize fixes address in 0.13.1 (src/prefixwise/fixes.py FIX_ADVICE)
FIX_CAUSES = ("tool_reserialize", "breakpoint_misplaced")
_DOTTED = re.compile(r"^(claude-[a-z]+-\d+)-(\d{1,2})$")
# The vendor prefix OpenRouter puts on a model id, by the price row's provider
VENDOR_PREFIX = {"openai": "openai", "anthropic": "anthropic"}
# The agents whose own logs Prefixwise imports; with --agent naming another, no logs are looked for
LOG_AGENTS = ("claude-code", "codex")


class Deadline:
    def __init__(self, seconds: float | None):
        self.end = time.monotonic() + seconds if seconds else None

    def left(self, cap: float = 240) -> float:
        if self.end is None:
            return cap
        return min(cap, self.end - time.monotonic())


def _run(cmd: list[str], env: dict | None, deadline: Deadline) -> subprocess.CompletedProcess:
    left = deadline.left()
    if left <= 1:
        raise TimeoutError("out of time (--deadline)")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=left, check=False,
                          env={**os.environ, **(env or {})})


def find_prefixwise(errors: list[str], deadline: Deadline) -> tuple[list[str], dict] | None:
    """The command that runs Prefixwise, and the environment it needs."""
    given = os.environ.get("PW_COLLECT_PREFIXWISE")  # e.g. "python3 -m prefixwise" (tests, or a pinned copy)
    if given:
        return shlex.split(given), {}
    exe = shutil.which("prefixwise")
    if exe:
        return [exe], {}
    uvx = shutil.which("uvx")
    if uvx:
        cmd = [uvx, "--quiet", "--from", f"prefixwise=={VERSION}", "prefixwise"]
        probe = _run(cmd + ["--version"], None, deadline)
        if probe.returncode == 0:
            return cmd, {}
        errors.append(f"uvx could not run prefixwise=={VERSION}: {probe.stderr.strip()[-300:]}")
    target = Path(tempfile.gettempdir()) / f"prefixwise-{VERSION}"
    if not (target / "prefixwise").is_dir():
        pip = _run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "--target", str(target), f"prefixwise=={VERSION}"], None, deadline)
        if pip.returncode != 0:
            errors.append(f"pip could not install prefixwise=={VERSION}: {pip.stderr.strip()[-300:]}")
            return None
    return [sys.executable, "-m", "prefixwise"], {"PYTHONPATH": str(target)}


def write_price_aliases(pw: list[str], env: dict, path: Path, deadline: Deadline, errors: list[str]) -> bool:
    """A price file giving each `claude-x-N.M` (an OpenRouter-style id) its `claude-x-N-M` row, each
    OpenAI and Anthropic row (and dotted id) its vendor-prefixed id too (`openai/gpt-5.6-luna`,
    `anthropic/claude-haiku-5.5`), plus the rows of a PREFIXWISE_PRICES file the caller already had."""
    out = _run(pw + ["prices", "--json"], env, deadline)
    try:
        models = json.loads(out.stdout)["models"]
    except (ValueError, KeyError, TypeError):
        errors.append(f"prices --json exited {out.returncode}: no price aliases")
        return False
    aliases = {}
    for key, row in models.items():
        if not isinstance(row, dict) or "/" in key:
            continue
        same = {k: v for k, v in row.items() if k != "priced_since"}  # the row's rates, unchanged
        m = _DOTTED.match(key)
        names = [f"{m.group(1)}.{m.group(2)}"] if m else []
        vendor = VENDOR_PREFIX.get(row.get("provider"))
        if vendor:
            names += [f"{vendor}/{n}" for n in [key] + names]
        for name in names:
            aliases[name] = same
    own = os.environ.get("PREFIXWISE_PRICES")
    if own and own != str(path):
        try:
            mine = json.loads(Path(own).read_text())
            aliases.update(mine.get("models", mine))
        except (OSError, ValueError, AttributeError) as exc:
            errors.append(f"could not read PREFIXWISE_PRICES ({type(exc).__name__}); aliases only")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": aliases}, indent=1))
    return True


def _is_dir(path: Path) -> bool:
    """A folder we may look in. Probing one we may not read (/root as a non-root user) raises
    PermissionError: that is "no logs here", never a reason to stop."""
    try:
        return path.is_dir()
    except OSError:
        return False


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
        if _is_dir(base):
            for dirpath, dirnames, _ in os.walk(base):
                if len(Path(dirpath).relative_to(base).parts) >= 4:
                    dirnames[:] = []
                if Path(dirpath).name == "projects":
                    cands.append(Path(dirpath))
    out, seen = [], set()
    for c in cands:
        try:
            key = c.resolve()
        except OSError:
            continue
        if key in seen or not _is_dir(c) or not _has_logs(c):
            continue
        seen.add(key)
        out.append(c)
    return out


CODEX_DEPTH = 7  # $CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl, under a folder or two of /logs/agent


def _rollouts(root: Path) -> set[Path]:
    """Codex's rollout-*.jsonl files under a folder, a few levels deep at most."""
    found: set[Path] = set()
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            if len(Path(dirpath).relative_to(root).parts) >= CODEX_DEPTH:
                dirnames[:] = []
            for name in filenames:
                if name.startswith("rollout-") and name.endswith(".jsonl"):
                    found.add((Path(dirpath) / name).resolve())
    except (OSError, ValueError):
        pass
    return found


def codex_roots(given: list[str], only_given: bool) -> list[Path]:
    """Folders that hold Codex rollout logs (`prefixwise import codex` reads a CODEX_HOME, or any
    folder above them). A folder whose logs are all under one already chosen is left out, so no log
    is imported twice."""
    cands = [Path(g) for g in given]
    if not only_given:
        home = os.environ.get("CODEX_HOME")
        if home:
            cands.append(Path(home))
        cands += [Path.home() / ".codex", Path("/root/.codex"), Path("/logs/agent")]
    out: list[Path] = []
    covered: set[Path] = set()
    for c in cands:
        if not _is_dir(c):
            continue
        files = _rollouts(c)
        if not files or files <= covered:
            continue
        covered |= files
        out.append(c)
    return out


def summarize(report: dict | None) -> dict | None:
    """The few numbers the benchmark compares, from `prefixwise report --json`."""
    if not report:
        return None
    f = report.get("findings") or {}
    s = f.get("summary") or {}
    waste = f.get("waste") or []
    fix = [w for w in waste if w.get("cause") in FIX_CAUSES]
    fix_costs = [w.get("avoidable_cost_usd") for w in fix]
    causes = sorted(waste, key=lambda w: (-(w.get("avoidable_cost_usd") or 0), -(w.get("avoidable_tokens") or 0)))
    return {
        "requests": s.get("requests"), "prompt_tokens": s.get("prompt_tokens"),
        "cached_tokens": s.get("cached_tokens"), "cache_hit_rate": s.get("cache_hit_rate"),
        "cost_usd": s.get("cost_usd"), "requests_priced": s.get("requests_priced"),
        "avoidable_tokens": s.get("avoidable_tokens"), "avoidable_cost_usd": s.get("avoidable_cost_usd"),
        "missed_cost_usd": s.get("missed_cost_usd"),
        # what the --optimize fixes could address, from this ledger (only a proxy ledger can name these)
        "fix_addressable": {"tokens": sum(w.get("avoidable_tokens") or 0 for w in fix),
                            "cost_usd": None if any(c is None for c in fix_costs) else sum(fix_costs)},
        "causes": [{"cause": w.get("cause"), "requests": w.get("requests"),
                    "avoidable_tokens": w.get("avoidable_tokens"),
                    "avoidable_cost_usd": w.get("avoidable_cost_usd"), "proxy_fix": w.get("proxy_fix")}
                   for w in causes[:5]],
        "unexplained_requests": sum(u.get("requests") or 0 for u in f.get("unexplained") or []),
        "unpriced_models": f.get("unpriced_models") or [],
    }


def _report(pw: list[str], env: dict, ledger: Path, out: Path, prefix: str, errors: list[str],
            deadline: Deadline) -> dict | None:
    rep = _run(pw + ["report", "--json", "--ledger", str(ledger)], env, deadline)
    data = None
    if rep.returncode == 0:
        try:
            data = json.loads(rep.stdout)
        except ValueError:
            errors.append(f"{prefix}report --json did not print JSON")
        (out / f"{prefix}report.json").write_text(rep.stdout)
    else:
        errors.append(f"{prefix}report --json exited {rep.returncode}: {rep.stderr.strip()[-300:]}")
    share = _run(pw + ["report", "--share", "--ledger", str(ledger)], env, deadline)
    (out / f"{prefix}share.txt").write_text(share.stdout if share.returncode == 0 else share.stderr)
    return data


def collect(out: Path, writer: str, mode: str | None, given: list[str], only_given: bool,
            proxy_ledger: str | None, deadline: Deadline, given_codex: list[str] | None = None,
            agent: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    meta: dict = {"writer": writer, "mode": mode, "written_at": time.time(), "prefixwise_wanted": VERSION,
                  "complete": writer != "agent-step", "errors": errors}
    summary: dict = {"writer": writer, "mode": mode, "agent": None}
    try:
        # an agent whose logs Prefixwise cannot read (opencode): its record is the proxy's, never
        # another agent's logs that happen to be on the machine
        logs_wanted = agent is None or agent in LOG_AGENTS
        found_logs = [("claude-code", r) for r in log_roots(given, only_given)] if logs_wanted else []
        found_logs += [("codex", r) for r in codex_roots(given_codex or [], only_given)] if logs_wanted else []
        roots = [r for _, r in found_logs]
        kinds = sorted({k for k, _ in found_logs})
        meta["log_roots"] = [str(r) for r in roots]
        meta["log_agents"] = [k for k, _ in found_logs]
        summary["log_roots"] = len(roots)
        summary["agent"] = "+".join(kinds) if kinds else None  # whose logs the numbers come from
        found = find_prefixwise(errors, deadline)
        if found is None:
            summary["error"] = "prefixwise not available"
        else:
            pw, env = found
            meta["prefixwise_cmd"] = pw[:1] + (["..."] if len(pw) > 1 else [])
            ver = _run(pw + ["--version"], env, deadline)
            meta["prefixwise_version"] = (ver.stdout or ver.stderr).strip()
            aliases = out / "price-aliases.json"
            if write_price_aliases(pw, env, aliases, deadline, errors):
                env = {**env, "PREFIXWISE_PRICES": str(aliases)}
            # one ledger, named after the agent (both kinds, in the odd sandbox that has both: agent-logs.db)
            ledger = out / f"{kinds[0] if len(kinds) == 1 else 'agent-logs'}.db"
            if ledger.exists():
                ledger.unlink()  # a fresh import each time: the last writer's report covers the whole log
            imports = []
            for kind, root in found_logs:
                r = _run(pw + ["import", kind, "--path", str(root), "--ledger", str(ledger), "--json"],
                         env, deadline)
                try:
                    stats = json.loads(r.stdout) if r.returncode == 0 else None
                except ValueError:
                    stats = None
                if stats is None:
                    errors.append(f"import of {root} ({kind}) exited {r.returncode}: {r.stderr.strip()[-300:]}")
                imports.append({"agent": kind, "root": str(root), "stats": stats})
            (out / "import.json").write_text(json.dumps(imports, indent=2))
            has_proxy = bool(proxy_ledger) and Path(proxy_ledger).exists()
            # the proxy's ledger is the record only for an agent whose logs Prefixwise cannot read (opencode
            # through its wrapper); Claude Code or Codex with no logs found is an error, whatever the proxy saw
            proxy_is_record = not roots and has_proxy and not logs_wanted
            if proxy_is_record:
                summary["agent"] = agent
                summary["source"] = "proxy"
            elif not roots:
                errors.append("no Claude Code or Codex logs found (Prefixwise cannot read other agents' logs, "
                              "opencode's say; looked in $CLAUDE_CONFIG_DIR/projects, ~/.claude/projects, "
                              "/root/.claude/projects, $CODEX_HOME, ~/.codex, /root/.codex and /logs/agent)")
            if roots:
                summary["source"] = "logs"
            if ledger.exists():
                summary.update(summarize(_report(pw, env, ledger, out, "", errors, deadline)) or {})
            if has_proxy:
                summary["proxy"] = summarize(_report(pw, env, Path(proxy_ledger), out, "proxy-", errors, deadline))
                if proxy_is_record:
                    summary.update(summary["proxy"] or {})
                    if not summary.get("requests"):
                        errors.append("the proxy recorded no requests: the agent did not go through it")
    except (OSError, subprocess.SubprocessError) as exc:  # a timeout, a missing command: say so, never fail
        errors.append(f"{type(exc).__name__}: {exc}"[:300])
    summary["errors"] = len(errors)
    if errors:
        summary["first_error"] = errors[0][:200]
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
    p.add_argument("--codex-logs", action="append", default=[],
                   help="also look here for Codex rollout logs (a CODEX_HOME, or any folder above them)")
    p.add_argument("--only-given", action="store_true", help="look only in --logs and --codex-logs folders")
    p.add_argument("--proxy-ledger", help="also report on this proxy ledger (default: <--out>/proxy.db if it exists)")
    p.add_argument("--agent", help="the agent, named in the summary when the proxy's ledger is its record")
    p.add_argument("--summary-only", action="store_true",
                   help="write the reports to a temporary folder and print only the summary line")
    p.add_argument("--deadline", type=float, help="seconds for the whole run (default: 150 with --summary-only)")
    p.add_argument("--write-price-aliases", metavar="FILE", help="only write the price-alias file, then exit")
    a = p.parse_args(argv)
    deadline = Deadline(a.deadline if a.deadline else (150 if a.summary_only else None))
    # the ledger a wrapper's proxy left in --out; not when the wrapper itself ran the agent without the proxy
    if not a.proxy_ledger and (Path(a.out) / "proxy.db").is_file() and not (a.writer == "wrapper" and a.mode == "off"):
        a.proxy_ledger = str(Path(a.out) / "proxy.db")
    if not a.agent:  # the Jetty check and the agent's own step: the opencode wrapper's record names it
        try:
            if json.loads((Path(a.out) / "wrapper.json").read_text()).get("wrapper") == "prefixwise-jetty-opencode":
                a.agent = "opencode"
        except (OSError, ValueError, AttributeError):
            pass
    if a.write_price_aliases:
        errors: list[str] = []
        try:
            found = find_prefixwise(errors, deadline)
            ok = bool(found) and write_price_aliases(found[0], found[1], Path(a.write_price_aliases), deadline, errors)
        except (OSError, subprocess.SubprocessError):
            ok = False
        return 0 if ok else 1
    try:
        if a.summary_only:
            with tempfile.TemporaryDirectory() as tmp:
                summary = collect(Path(tmp), a.writer, a.mode, a.logs, a.only_given, a.proxy_ledger, deadline,
                                  a.codex_logs, a.agent)
        else:
            summary = collect(Path(a.out), a.writer, a.mode, a.logs, a.only_given, a.proxy_ledger, deadline,
                              a.codex_logs, a.agent)
    except Exception as exc:  # noqa: BLE001 -- never fail the run or the check over a report
        summary = {"writer": a.writer, "error": f"{type(exc).__name__}: {exc}"[:300]}
    print(SUMMARY_TAG + " " + json.dumps(summary, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
