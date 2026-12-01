#!/usr/bin/env python3
"""Run the Prefixwise benchmark on Jetty: N runs of one Claude Code task per arm.

    python3 -I experiments/jetty/run_benchmark.py deploy --workspace WS
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --arms A,B -n 5 --dry-run
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --arms A,B -n 5
    python3 -I experiments/jetty/run_benchmark.py fetch  --run-dir experiments/jetty/runs/<date>
    python3 -I experiments/jetty/run_benchmark.py cancel --run-dir experiments/jetty/runs/<date>
    python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date>

deploy  creates or updates the task from RUNBOOK.md (one task serves every arm).
run     zips task/ledgerlite with image/pw_collect.py, uploads it once, starts the runs with
        each arm's init_params from arms.json (interleaved A, B, A, B, ... so the arms share
        conditions), at most --concurrency at a time, polls them, and saves each run's record,
        Jetty's telemetry and verdict, and its result files under runs/<date>/<arm>/<n>-<id>/.
fetch   polls the runs of a folder again and downloads what finished (after an interruption).
cancel  asks Jetty to cancel the runs of a folder that have not finished.

Caps, both hard: --max-runs (runs started, failed launches included) and --max-usd. Before
anything is sent, the plan must fit both: runs x the per-run ceiling (--usd-per-run, by default
a worst case for the model: 2M prompt tokens at the uncached input rate plus 100k output tokens)
must be at most --max-usd. While it runs, a run starts only if the cost so far (Jetty's estimate
for finished runs, the ceiling for runs without one and for runs still going) plus one more
ceiling stays within --max-usd. The cap is only as good as the ceiling: set a spend limit on the
provider key as well (README).

The Jetty API token is read from JETTY_API_TOKEN and nothing else. It is never printed or written;
--dry-run needs no token and sends nothing.

Standard library only; run it with `python3 -I`. Every Jetty endpoint and response field it
relies on is in the JETTY API block below, each marked with where the docs say it, or
"to confirm" where they do not.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "task" / "ledgerlite"
COLLECTOR = HERE / "image" / "pw_collect.py"
RUNBOOK = HERE / "RUNBOOK.md"
ARMS = HERE / "arms.json"
RUNS = HERE / "runs"
TOKEN_ENV = "JETTY_API_TOKEN"
DEFAULT_TASK = "prefixwise-cache-bench"
ZIP_NAME = "ledgerlite-task.zip"

# =====================================================================================
# JETTY API. Everything this script assumes about Jetty is in this block.
# Pages are under https://jetty.io/docs/. "docs:" = the page says so. "to confirm" = the
# docs do not say it, or say it two ways; check against a first live run.
# =====================================================================================
BASE_URL = "https://flows-api.jetty.io"  # docs: reference/api ("Base URL & auth")
ENDPOINTS = {
    # docs: reference/api/machine-instructions ("Creating tasks"): PUT is a partial update
    "task_put": ("PUT", "/api/v1/tasks/{workspace}/{task}"),
    "task_post": ("POST", "/api/v1/tasks/{workspace}"),
    # docs: machine-instructions ("Files in and out"): pre-stage with the upload endpoint and
    # pass the returned storage paths in init_params.file_paths; zips are auto-extracted.
    "upload": ("POST", "/api/v1/sandbox/upload"),
    # docs: reference/api: async, returns {workflow_id, metadata}
    "run": ("POST", "/api/v1/run/{workspace}/{task}"),
    # to confirm: machine-instructions lists both forms ("Reading runs" names /db/trajectory;
    # "Running runbooks" and the webhook payload name /trajectory). The first is tried first.
    "trajectory": ("GET", "/api/v1/db/trajectory/{workspace}/{task}/{trajectory_id}"),
    "trajectory_alt": ("GET", "/api/v1/trajectory/{workspace}/{task}/{trajectory_id}"),
    # docs: machine-instructions ("GET /api/v1/file/{storage_path}"; one artifact)
    "file": ("GET", "/api/v1/file/{storage_path}"),
    # to confirm: from the jetty skill (jettyio/jettyio-skills), not the docs pages
    "statuses": ("POST", "/api/v1/trajectory/{workspace}/{task}/statuses"),
    "label": ("POST", "/api/v1/trajectory/{workspace}/{task}/{trajectory_id}/labels"),
}
TERMINAL = {"completed", "failed", "cancelled"}  # docs: runs, agent-evaluations ("A run ends with a status")


def trajectory_id_of(start: dict) -> str | None:
    """docs: machine-instructions: workflow_id is "{workspace}-{task}--{trajectory_id}"."""
    wid = (start or {}).get("workflow_id") or ""
    return wid.rsplit("--", 1)[-1] if "--" in wid else (start or {}).get("trajectory_id")


def uploaded_paths(resp: dict) -> list[str]:
    """to confirm: the jetty skill shows {"upload_id", "file_paths": [...], "count"}."""
    paths = (resp or {}).get("file_paths")
    return [p for p in paths if isinstance(p, str)] if isinstance(paths, list) else []


def run_status(traj: dict) -> str | None:
    return (traj or {}).get("status")  # docs: agent-evaluations ("a run's record carries status and error")


def run_verdict(traj: dict) -> str | None:
    """docs: agent-evaluations: the verdict is attributes.verdict (pass, fail or unknown)."""
    attrs = (traj or {}).get("attributes") or {}
    return attrs.get("verdict") if isinstance(attrs, dict) else None


def run_step(traj: dict) -> dict:
    """docs: machine-instructions: steps are an object keyed by step name; the runbook step is "run"."""
    steps = (traj or {}).get("steps") or {}
    step = steps.get("run") if isinstance(steps, dict) else None
    return step if isinstance(step, dict) else {}


def step_success(traj: dict) -> bool | None:
    """docs: agent-evaluations: a run that failed inside the step can be stored as completed with
    outputs.success false and outputs.error saying why."""
    out = run_step(traj).get("outputs") or {}
    return out.get("success") if isinstance(out, dict) else None


def result_files(traj: dict) -> list[str]:
    """docs: machine-instructions: /app/results is persisted as results_files. to confirm: the
    shape (a list of {path}) is from the jetty skill."""
    out = run_step(traj).get("outputs") or {}
    files = out.get("results_files") if isinstance(out, dict) else None
    paths = []
    for f in files or []:
        p = f.get("path") if isinstance(f, dict) else f
        if isinstance(p, str):
            paths.append(p)
    return paths


# to confirm: the docs say a run records "duration, tokens in and out, API calls, and an estimated
# cost, recorded per step" (runs) and that claude-code usage includes cache read and creation tokens
# (runtime-configuration/claude-code), but name no fields. These are searched for, in the run step
# first, and the path each value came from is saved with it so a first live run can settle them.
TELEMETRY_KEYS = {
    "estimated_cost_usd": ("estimated_cost_usd", "estimated_cost", "cost_usd", "total_cost_usd", "total_cost", "cost"),
    "input_tokens": ("input_tokens", "tokens_in", "prompt_tokens"),
    "output_tokens": ("output_tokens", "tokens_out", "completion_tokens"),
    "cache_read_tokens": ("cache_read_input_tokens", "cache_read_tokens", "cached_tokens"),
    "cache_write_tokens": ("cache_creation_input_tokens", "cache_creation_tokens", "cache_write_tokens"),
    "api_calls": ("api_calls", "num_api_calls", "llm_calls", "requests"),
    "duration_seconds": ("duration_seconds", "duration_s", "duration"),
}
# =====================================================================================

# Worst-case rates per million tokens (input, output) for the per-run ceiling, from Prefixwise's
# dated price table (src/prefixwise/prices.json, Anthropic list prices checked 2026-11-26/28).
CEILING_RATES = {
    "claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5": (2.0, 10.0), "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5": (5.0, 25.0), "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-4-6": (3.0, 15.0),
}
CEILING_PROMPT_TOKENS = 2_000_000
CEILING_OUTPUT_TOKENS = 100_000


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def scrub(text: str) -> str:
    """The token's value is never shown, even inside an error a server echoed back."""
    token = os.environ.get(TOKEN_ENV)
    text = str(text)
    return text.replace(token, "<JETTY_API_TOKEN>") if token else text


def say(msg: str = "", file=None) -> None:
    print(scrub(msg), file=file or sys.stdout, flush=True)


def urllib_send(method: str, url: str, headers: dict, data: bytes | None, timeout: float = 120) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() or b""
    except urllib.error.URLError as exc:  # no response at all: DNS, TLS, refused, timed out
        raise ApiError(0, f"network error: {exc.reason}") from None


def multipart(field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = "pwbench-" + uuid.uuid4().hex
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/zip\r\n\r\n").encode()
    return head + content + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


class Api:
    """The few Jetty calls the benchmark makes. dry_run prints each request instead of sending it."""

    def __init__(self, token: str | None, send=urllib_send, dry_run: bool = False, base: str = BASE_URL):
        self._token = token
        self.send = send
        self.dry_run = dry_run
        self.base = base.rstrip("/")

    def url(self, name: str, **parts) -> tuple[str, str]:
        method, path = ENDPOINTS[name]
        safe = {k: str(v) if str(v).startswith("<") else  # a placeholder in a dry run, shown as is
                urllib.parse.quote(str(v), safe="/" if k == "storage_path" else "") for k, v in parts.items()}
        return method, self.base + path.format(**safe)

    def call(self, name: str, *, json_body=None, upload: tuple[str, bytes] | None = None, raw: bool = False,
             **parts):
        method, url = self.url(name, **parts)
        headers = {"Accept": "application/json"}
        data = None
        shown = ""
        if json_body is not None:
            data = json.dumps(json_body).encode()
            headers["Content-Type"] = "application/json"
            shown = json.dumps(json_body, indent=2)
        elif upload is not None:
            filename, content = upload
            data, headers["Content-Type"] = multipart("files", filename, content)
            shown = (f"multipart/form-data, field 'files': {filename} ({len(content):,} bytes, "
                     f"sha256 {hashlib.sha256(content).hexdigest()[:16]}...)")
        if self.dry_run:
            say(f"\n{method} {url}\n  Authorization: Bearer <{TOKEN_ENV}, not shown>")
            if json_body is not None:
                say("  Content-Type: application/json")
            if shown:
                say("  " + shown.replace("\n", "\n  "))
            return None
        if not self._token:
            raise ApiError(0, f"{TOKEN_ENV} is not set")
        headers["Authorization"] = "Bearer " + self._token
        status, body = self.send(method, url, headers, data)
        if status >= 400:
            raise ApiError(status, scrub(body[:300].decode("utf-8", "replace")))
        if raw:
            return body
        try:
            return json.loads(body.decode("utf-8")) if body else {}
        except ValueError:
            raise ApiError(status, "the response was not JSON") from None

    def trajectory(self, workspace: str, task: str, trajectory_id: str) -> dict:
        try:
            return self.call("trajectory", workspace=workspace, task=task, trajectory_id=trajectory_id)
        except ApiError as exc:
            if exc.status != 404:
                raise
            return self.call("trajectory_alt", workspace=workspace, task=task, trajectory_id=trajectory_id)


# -- the task, the asset, the plan ----------------------------------------------------------------

def frontmatter(text: str) -> dict:
    """Top-level `key: value` scalars of the runbook's YAML frontmatter, and code_checks.timeout_sec.
    (Standard library only: just enough YAML for this runbook.)"""
    if not text.startswith("---"):
        return {}
    block = text.split("\n---", 1)[0].splitlines()[1:]
    out: dict = {}
    parent = None
    for line in block:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indented = line.startswith((" ", "\t"))
        key, _, value = line.strip().partition(":")
        value = value.split(" #")[0].strip().strip('"')
        if not indented:
            parent = key
            if value:
                out[key] = {"true": True, "false": False}.get(value, int(value) if value.isdigit() else value)
        elif parent == "code_checks" and key == "timeout_sec" and value.isdigit():
            out["code_checks_timeout_sec"] = int(value)
    return out


def task_workflow(runbook_text: str) -> dict:
    """The runbook task's workflow: one `runbook` step reading its settings through init_params
    (docs: machine-instructions "Creating tasks"; sandboxes "Make it the task's default").
    runbook_evals_version 2 is what makes Jetty run the Code Checks and compute a verdict
    (to confirm: from the create-runbook skill, not the docs pages)."""
    fm = frontmatter(runbook_text)
    init = {
        "instruction": runbook_text, "agent": fm.get("agent", "claude-code"), "model": fm.get("model"),
        "model_provider": fm.get("model_provider"), "snapshot": fm.get("snapshot", "python312-uv"),
        "vars": {}, "file_paths": [], "strict_evaluation": bool(fm.get("strict_evaluation", False)),
        "code_checks": {"sources": [], "timeout_sec": fm.get("code_checks_timeout_sec", 300)},
        "runbook_evals_version": 2,
    }
    run = {
        "activity": "runbook", "agent_path": "init_params.agent", "model_path": "init_params.model",
        "model_provider_path": "init_params.model_provider", "snapshot_path": "init_params.snapshot",
        "instruction_path": "init_params.instruction", "template_variables_path": "init_params.vars",
        "files_path": "init_params.file_paths", "code_checks_path": "init_params.code_checks",
        "strict_evaluation_path": "init_params.strict_evaluation",
        "cpus": 4, "memory": "8G", "timeout_sec": int(fm.get("timeout_sec", 900)),
    }
    return {"init_params": init, "steps": ["run"], "step_configs": {"run": run}}


def build_zip() -> bytes:
    """The run's attachment: ledgerlite/ and pw_collect.py. Byte-identical on every build."""
    buf = io.BytesIO()
    files = sorted(p for p in PROJECT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                   and p.suffix not in (".pyc", ".pyo"))
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + [COLLECTOR]:
            name = ("ledgerlite/" + p.relative_to(PROJECT).as_posix()) if p != COLLECTOR else "tools/pw_collect.py"
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    return buf.getvalue()


def load_arms(path: Path, names: list[str]) -> dict:
    arms = json.loads(path.read_text())
    missing = [n for n in names if n not in arms or n.startswith("_")]
    if missing:
        raise SystemExit(f"no arm {', '.join(missing)} in {path} (have: "
                         f"{', '.join(k for k in arms if not k.startswith('_'))})")
    return {n: arms[n] for n in names}


def placeholders(arm: dict) -> bool:
    return "REPLACE_ME" in json.dumps(arm.get("init_params", {}))


def model_key(model: str | None) -> str:
    m = (model or "").split("/")[-1]
    return m.replace(".", "-")


def ceiling_usd(model: str | None) -> float | None:
    rates = CEILING_RATES.get(model_key(model))
    if not rates:
        return None
    return round(CEILING_PROMPT_TOKENS / 1e6 * rates[0] + CEILING_OUTPUT_TOKENS / 1e6 * rates[1], 4)


def plan(arms: list[str], n: int) -> list[tuple[str, int]]:
    """Interleaved, so every arm sees the same hours, load and cache conditions."""
    return [(arm, i) for i in range(1, n + 1) for arm in arms]


def run_init_params(arm: dict, file_paths: list[str], model: str | None, provider: str | None) -> dict:
    p = json.loads(json.dumps(arm.get("init_params", {})))
    p["file_paths"] = list(file_paths)
    if model:
        p["model"] = model
    if provider:
        p["model_provider"] = provider
    return p


def extract_telemetry(traj: dict) -> dict:
    """Jetty's telemetry for a run, wherever it is (see TELEMETRY_KEYS), with the path of each value."""
    found: dict = {}
    paths: dict = {}

    def walk(node, path, depth):
        if depth > 7:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                here = f"{path}.{k}" if path else k
                for name, keys in TELEMETRY_KEYS.items():
                    if name not in found and k in keys and isinstance(v, (int, float)) and not isinstance(v, bool):
                        found[name], paths[name] = v, here
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k, depth + 1)
        elif isinstance(node, list):
            for i, v in enumerate(node[:50]):
                walk(v, f"{path}[{i}]", depth + 1)

    walk(run_step(traj), "steps.run", 0)
    walk({k: v for k, v in (traj or {}).items() if k != "steps"}, "", 0)
    found["_paths"] = paths
    return found


WANTED_FILES = {"validation_report.json", "code_checks.json", "fixes.md", "summary.md"}


def local_name(storage_path: str) -> str | None:
    """Where a result file goes under files/: prefixwise/* keep their folder; a few others by name."""
    parts = storage_path.split("/")
    if "prefixwise" in parts[:-1]:
        return "prefixwise/" + parts[-1]
    return parts[-1] if parts[-1] in WANTED_FILES else None


# -- the runner -----------------------------------------------------------------------------------

class Runner:
    def __init__(self, api: Api, args, arms: dict, out: Path | None, sleep=time.sleep, now=time.time):
        self.api, self.a, self.arms, self.out, self.sleep, self.now = api, args, arms, out, sleep, now
        self.records: list[dict] = []

    # costs for the cap
    def spent(self, ceiling: float) -> float:
        total = 0.0
        for r in self.records:
            if r.get("status") == "launch_failed":
                continue
            cost = (r.get("telemetry") or {}).get("estimated_cost_usd") if r.get("status") in TERMINAL else None
            total += cost if isinstance(cost, (int, float)) else ceiling
        return total

    def save_manifest(self, extra: dict) -> None:
        if self.out is None:
            return
        manifest = {"workspace": self.a.workspace, "task": self.a.task, "arms": list(self.arms),
                    "arm_config": self.arms, "n_per_arm": self.a.n, "model": self.a.model,
                    "max_runs": self.a.max_runs, "max_usd": self.a.max_usd, **extra, "runs": self.records}
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def finish(self, rec: dict, traj: dict) -> None:
        rec.update(status=run_status(traj), verdict=run_verdict(traj), step_success=step_success(traj),
                   error=(traj or {}).get("error"), finished_at=self.now(), telemetry=extract_telemetry(traj))
        if self.out is None:
            return
        d = self.out / rec["arm"] / f"{rec['index']:02d}-{rec['trajectory_id']}"
        (d / "files").mkdir(parents=True, exist_ok=True)
        (d / "trajectory.json").write_text(json.dumps(traj, indent=2))
        saved = []
        for path in result_files(traj):
            name = local_name(path)
            if not name:
                continue
            try:
                body = self.api.call("file", storage_path=path, raw=True)
            except ApiError as exc:
                rec.setdefault("download_errors", []).append(f"{name}: {exc}")
                continue
            target = d / "files" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            saved.append(name)
        rec["files"] = saved
        rec["dir"] = str(d.relative_to(self.out))
        (d / "run.json").write_text(json.dumps(rec, indent=2))

    def poll(self, rec: dict) -> bool:
        """True when the run has ended (and its results are saved)."""
        try:
            traj = self.api.trajectory(self.a.workspace, self.a.task, rec["trajectory_id"])
        except ApiError as exc:
            rec["last_poll_error"] = str(exc)
            return False
        if run_status(traj) in TERMINAL:
            self.finish(rec, traj)
            return True
        rec["status"] = run_status(traj) or "running"
        return False

    def launch(self, arm: str, index: int, file_paths: list[str]) -> dict:
        body = {"init_params": run_init_params(self.arms[arm], file_paths, self.a.model, self.a.model_provider)}
        rec = {"arm": arm, "index": index, "launched_at": self.now(), "status": "launching"}
        self.records.append(rec)
        try:
            start = self.api.call("run", workspace=self.a.workspace, task=self.a.task, json_body=body)
        except ApiError as exc:
            rec.update(status="launch_failed", error=str(exc))
            return rec
        rec.update(workflow_id=(start or {}).get("workflow_id"), trajectory_id=trajectory_id_of(start),
                   status="running")
        if not rec["trajectory_id"]:
            rec.update(status="launch_failed", error="no workflow_id in the response")
            return rec
        try:  # a label so the runs can be told apart in Jetty's own run list; not needed here
            self.api.call("label", workspace=self.a.workspace, task=self.a.task,
                          trajectory_id=rec["trajectory_id"],
                          json_body={"key": "prefixwise.arm", "value": arm, "author": "run_benchmark.py"})
        except ApiError:
            pass
        return rec

    def run(self, file_paths: list[str], ceiling: float, todo: list[tuple[str, int]]) -> int:
        inflight: list[dict] = []
        launched = len(self.records)
        failures_in_a_row = 0
        stopped = None
        try:
            while todo or inflight:
                while todo and len(inflight) < self.a.concurrency and stopped is None:
                    if launched >= self.a.max_runs:
                        stopped = f"--max-runs {self.a.max_runs} reached"
                        break
                    if self.spent(ceiling) + ceiling > self.a.max_usd + 1e-9:
                        stopped = (f"--max-usd {self.a.max_usd:.2f}: ${self.spent(ceiling):.2f} spent or held "
                                   f"for runs going, and another run may cost up to ${ceiling:.2f}")
                        break
                    arm, index = todo.pop(0)
                    rec = self.launch(arm, index, file_paths)
                    launched += 1
                    if rec["status"] == "launch_failed":
                        failures_in_a_row += 1
                        say(f"  {arm} #{index}: launch failed: {rec['error']}", sys.stderr)
                        if failures_in_a_row >= 3:
                            stopped = "three launches in a row failed"
                    else:
                        failures_in_a_row = 0
                        inflight.append(rec)
                        say(f"  {arm} #{index}: started {rec['trajectory_id']}")
                    self.save_manifest({})
                if stopped and todo:
                    say(f"Not starting the {len(todo)} remaining run(s): {stopped}.")
                    todo = []
                if stopped and not inflight:
                    break
                if not inflight:
                    continue
                self.sleep(self.a.poll_seconds)
                for rec in list(inflight):
                    if self.poll(rec):
                        inflight.remove(rec)
                        say(f"  {rec['arm']} #{rec['index']}: {rec['status']}, verdict {rec.get('verdict')}")
                    elif self.now() - rec["launched_at"] > self.a.wait_minutes * 60:
                        inflight.remove(rec)
                        rec["status"] = "still_running_when_we_stopped_waiting"
                        say(f"  {rec['arm']} #{rec['index']}: still running after {self.a.wait_minutes} min; "
                            "`fetch` collects it later")
                self.save_manifest({})
        except KeyboardInterrupt:
            say("\nStopped: no new runs will start. Runs already started keep running on Jetty;\n"
                f"  collect them:  python3 -I {Path(__file__).name} fetch --run-dir <this folder>\n"
                f"  or cancel them: python3 -I {Path(__file__).name} cancel --run-dir <this folder>")
            self.save_manifest({"interrupted": True})
            return 130
        if stopped:
            say(f"Stopped early: {stopped}.")
        self.save_manifest({"stopped": stopped})
        return 0


# -- commands -------------------------------------------------------------------------------------

def out_dir(base: Path) -> Path:
    day = _dt.date.today().isoformat()
    d = base / day
    k = 2
    while d.exists():
        d = base / f"{day}-{k}"
        k += 1
    return d


def cmd_deploy(a, api: Api) -> int:
    text = RUNBOOK.read_text()
    wf = task_workflow(text)
    description = "Prefixwise benchmark: Claude Code fixes the failing tests in a small Python project"
    try:
        api.call("task_put", workspace=a.workspace, task=a.task,
                 json_body={"workflow": wf, "description": description, "has_file_uploads": True})
    except ApiError as exc:
        if exc.status != 404:
            say(f"deploy failed: {exc}", sys.stderr)
            return 1
        api.call("task_post", workspace=a.workspace,
                 json_body={"name": a.task, "description": description, "workflow": wf,
                            "is_private": True, "has_file_uploads": True})
    if not api.dry_run:
        say(f"Task {a.workspace}/{a.task} is deployed from {RUNBOOK.name}.")
    return 0


def cmd_run(a, api: Api, send_sleep=time.sleep, now=time.time) -> int:
    names = [n.strip() for n in a.arms.split(",") if n.strip()]
    arms = load_arms(Path(a.arms_file), names)
    todo = plan(names, a.n)
    model = a.model or frontmatter(RUNBOOK.read_text()).get("model")
    ceiling = a.usd_per_run if a.usd_per_run is not None else ceiling_usd(model)
    if ceiling is None:
        say(f"No price for {model!r} to bound a run's cost: pass --usd-per-run.", sys.stderr)
        return 2
    say(f"Plan: {len(todo)} runs ({', '.join(names)} x {a.n}), at most {a.concurrency} at a time, model {model}.")
    say(f"Caps: --max-runs {a.max_runs}, --max-usd {a.max_usd:.2f}; a run is held at ${ceiling:.2f} until "
        "Jetty reports its cost.")
    if len(todo) > a.max_runs:
        say(f"Refusing: {len(todo)} runs planned, --max-runs is {a.max_runs}. Lower -n or raise --max-runs.",
            sys.stderr)
        return 2
    if len(todo) * ceiling > a.max_usd + 1e-9:
        say(f"Refusing: {len(todo)} runs x ${ceiling:.2f} (the per-run ceiling) = ${len(todo) * ceiling:.2f}, "
            f"over --max-usd {a.max_usd:.2f}. Lower -n, raise --max-usd, or set --usd-per-run.", sys.stderr)
        return 2
    bad = [n for n in names if placeholders(arms[n])]
    if bad and not api.dry_run:
        say(f"Refusing: arm(s) {', '.join(bad)} still have REPLACE_ME in {a.arms_file} (an image or a URL "
            "of yours goes there).", sys.stderr)
        return 2
    for n in bad:
        say(f"(dry run) arm {n} still has REPLACE_ME in {a.arms_file}; a real run refuses it.")
    blob = build_zip()
    digest = hashlib.sha256(blob).hexdigest()
    if api.dry_run:
        say("\nDry run: nothing is sent. The requests, in order (the token is never shown):")
        api.call("upload", upload=(ZIP_NAME, blob))
        for arm, index in todo:
            body = {"init_params": run_init_params(arms[arm], ["<storage path from the upload>"],
                                                   a.model, a.model_provider)}
            say(f"\n# {arm} #{index}")
            api.call("run", workspace=a.workspace, task=a.task, json_body=body)
        say("\n# after each start, a label to tell the arms apart in Jetty's run list (a failure is ignored):")
        api.call("label", workspace=a.workspace, task=a.task, trajectory_id="<trajectory_id>",
                 json_body={"key": "prefixwise.arm", "value": "<arm>", "author": "run_benchmark.py"})
        say("\n# then, for each run, until its status is completed, failed or cancelled:")
        api.call("trajectory", workspace=a.workspace, task=a.task, trajectory_id="<trajectory_id>")
        api.call("file", storage_path="<each results_files path under prefixwise/, and the reports>")
        return 0
    out = Path(a.out) if a.out else out_dir(RUNS)
    out.mkdir(parents=True, exist_ok=False)
    runner = Runner(api, a, arms, out, sleep=send_sleep, now=now)
    runner.save_manifest({"zip_sha256": digest})
    try:
        uploaded = api.call("upload", upload=(ZIP_NAME, blob))
    except ApiError as exc:
        say(f"upload failed: {exc}", sys.stderr)
        return 1
    paths = uploaded_paths(uploaded)
    if not paths:
        say("upload returned no file_paths; nothing started (see uploaded_paths in run_benchmark.py)", sys.stderr)
        return 1
    runner.save_manifest({"zip_sha256": digest, "file_paths": paths})
    say(f"Results go to {out}")
    code = runner.run(paths, ceiling, todo)
    if code == 0:
        say(f"\nNext: python3 -I {os.path.relpath(HERE / 'analyze.py')} {out}")
    return code


def _manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def cmd_fetch(a, api: Api) -> int:
    run_dir = Path(a.run_dir)
    m = _manifest(run_dir)
    a.workspace, a.task = m["workspace"], m["task"]
    if api.dry_run:
        going = [r for r in m["runs"] if r.get("trajectory_id") and r.get("status") not in TERMINAL]
        for rec in going:
            api.call("trajectory", workspace=a.workspace, task=a.task, trajectory_id=rec["trajectory_id"])
        return 0
    runner = Runner(api, a, m.get("arm_config", {}), run_dir)
    runner.records = m["runs"]
    for rec in runner.records:
        if rec.get("trajectory_id") and rec.get("status") not in TERMINAL:
            done = runner.poll(rec)
            say(f"  {rec['arm']} #{rec['index']}: {rec.get('status')}"
                + (f", verdict {rec.get('verdict')}" if done else ""))
    m["runs"] = runner.records
    (run_dir / "manifest.json").write_text(json.dumps(m, indent=2))
    return 0


def cmd_cancel(a, api: Api) -> int:
    m = _manifest(Path(a.run_dir))
    going = [r["trajectory_id"] for r in m["runs"] if r.get("trajectory_id") and r.get("status") not in TERMINAL]
    if not going:
        say("No unfinished runs in that folder.")
        return 0
    api.call("statuses", workspace=m["workspace"], task=m["task"], json_body={t: "cancelled" for t in going})
    say(f"Asked Jetty to cancel {len(going)} run(s). (to confirm: that this stops the sandbox, not only the record)")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_benchmark.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    def common(s, workspace=True):
        if workspace:
            s.add_argument("--workspace", required=True, help="your Jetty workspace (the API calls it a collection)")
            s.add_argument("--task", default=DEFAULT_TASK, help=f"task name (default {DEFAULT_TASK})")
        s.add_argument("--dry-run", action="store_true", help="print the requests; send nothing, write nothing")

    common(sub.add_parser("deploy", help="create or update the task from RUNBOOK.md"))
    r = sub.add_parser("run", help="start N runs per arm, wait for them, save their results")
    common(r)
    r.add_argument("--arms", default="A,B", help="arms from arms.json, comma-separated (default A,B)")
    r.add_argument("--arms-file", default=str(ARMS))
    r.add_argument("-n", type=int, default=5, help="runs per arm (default 5)")
    r.add_argument("--concurrency", type=int, default=2, help="runs at a time (default 2)")
    r.add_argument("--max-runs", type=int, default=10, help="hard cap on runs started (default 10)")
    r.add_argument("--max-usd", type=float, default=3.0, help="hard cap on model spend, in dollars (default 3)")
    r.add_argument("--usd-per-run", type=float, help="the most one run may cost (default: a worst case for the model)")
    r.add_argument("--model", help="override the runbook's model for every run, e.g. claude-sonnet-5")
    r.add_argument("--model-provider", help="override model_provider for every run")
    r.add_argument("--poll-seconds", type=float, default=20)
    r.add_argument("--wait-minutes", type=float, default=45, help="stop waiting for a run after this long")
    r.add_argument("--out", help="results folder (default runs/<date>)")
    for name, help_ in (("fetch", "collect the runs of a folder that finished since"),
                        ("cancel", "ask Jetty to cancel the unfinished runs of a folder")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--run-dir", required=True)
        s.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None, send=urllib_send, sleep=time.sleep, now=time.time) -> int:
    a = parser().parse_args(argv)
    token = os.environ.get(TOKEN_ENV) or None
    if not token and not a.dry_run:
        say(f"Set {TOKEN_ENV} (Jetty: Settings -> API keys). It is read from the environment only.", sys.stderr)
        return 2
    api = Api(token, send=send, dry_run=a.dry_run)
    try:
        if a.command == "deploy":
            return cmd_deploy(a, api)
        if a.command == "run":
            return cmd_run(a, api, send_sleep=sleep, now=now)
        if a.command == "fetch":
            a.poll_seconds, a.wait_minutes = 0, 0
            return cmd_fetch(a, api)
        return cmd_cancel(a, api)
    except ApiError as exc:
        say(f"Jetty API error: {exc}", sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
