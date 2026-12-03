#!/usr/bin/env python3
"""Run the Prefixwise benchmark on Jetty: N runs of one coding task per arm (Claude Code, Codex, opencode).

    python3 -I experiments/jetty/run_benchmark.py preflight --workspace WS
    python3 -I experiments/jetty/run_benchmark.py deploy --workspace WS
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --plan free-smoke --dry-run
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --plan free-smoke
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --plan agents-smoke
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --plan observe-smoke --image REF
    python3 -I experiments/jetty/run_benchmark.py run --workspace WS --plan free --image REF
    python3 -I experiments/jetty/run_benchmark.py fetch  --run-dir experiments/jetty/runs/<date>
    python3 -I experiments/jetty/run_benchmark.py cancel --run-dir experiments/jetty/runs/<date>
    python3 -I experiments/jetty/analyze.py experiments/jetty/runs/<date>

preflight  read-only: the trial's status, whether the model is in Jetty's catalog, the deployed task
        and its init-params schema. GETs only; never the workspace environment (it holds secrets).
deploy  creates or updates the task from RUNBOOK.md (one task serves every arm: an arm that runs
        another agent names it in its init_params, which Jetty merges over the task's). --agent
        codex deploys a separate task for one agent instead (prefixwise-cache-bench-codex), the
        runbook with that agent in its frontmatter: the fallback if a run shows the override did
        not take (README, "Other agents").
run     zips task/ledgerlite with image/pw_collect.py, uploads it once, starts the runs with
        each arm's init_params from arms.json (interleaved, so the arms share conditions), at
        most --concurrency at a time, polls them, and saves each run's record, Jetty's telemetry,
        verdict and the agent and model Jetty ran, and its result files under
        runs/<date>/<arm>/<n>-<id>/.
fetch   polls the unfinished runs of a folder and downloads what finished; lists the task's runs
        the folder does not know (a launch whose answer was lost), and --adopt attaches one.
        --refetch also downloads again the results of completed runs that have none saved.
cancel  asks Jetty to cancel the runs of a folder that have not finished.

Caps. --max-runs bounds the runs started (failed and unanswered launches included). --max-usd
bounds what this script will commit to, not what a run can spend: before anything is sent,
the assumed per-run ceilings of the planned runs must add up to no more; while it runs, a run
starts only if Jetty's reported cost for finished runs, plus the ceiling for each run not finished
and for the next one, fits. The ceiling (--usd-per-run, or by default 2M prompt tokens and 100k
output tokens, all at the highest rate in Prefixwise's price table of the arm's model) is an
assumption: nothing stops one run from costing more. Only a spend limit on the provider key is a
hard stop (README).

The Jetty API token is read from JETTY_API_TOKEN and nothing else. It is sent only to the API
host: never on a redirect to another host (a presigned download, say). It is never printed or
written; --dry-run needs no token and sends nothing. When a network proxy injects the real key,
JETTY_API_TOKEN holds a placeholder (e.g. proxy-injected-placeholder): the script cannot know the
real value, so it also redacts anything shaped like `Bearer ...` or `mlc_...` in everything it prints
or saves.

Standard library only; run it with `python3 -I`. Every Jetty endpoint and response field it
relies on is in the JETTY API block below, each marked with where the docs say it, or
"to confirm" where they do not.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import http.client
import io
import json
import os
import re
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
PRICES = HERE.parents[1] / "src" / "prefixwise" / "prices.json"  # Prefixwise's dated price table
TOKEN_ENV = "JETTY_API_TOKEN"
DEFAULT_TASK = "prefixwise-cache-bench"
ZIP_NAME = "ledgerlite-task.zip"
# SWE-bench Verified tasks (README, "SWE-bench Verified"): one Jetty task per instance, from the template,
# graded by swebench/grade.py, which Jetty clones from this repository at --checks-ref after the agent exits.
SWEBENCH = HERE / "swebench"
SWEBENCH_TEMPLATE = SWEBENCH / "RUNBOOK.template.md"
SWEBENCH_ZIP_NAME = "prefixwise-tools.zip"
CHECKS_REPO_URL = "https://github.com/tejachavali/prefixwise"
SWEBENCH_IMAGE_SLOT = "{swebench_image}"  # an arm's image: SWE-bench's own image for the instance
_INSTANCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}__[A-Za-z0-9_.-]{1,100}")
_GIT_SHA = re.compile(r"[0-9a-f]{40}")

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
    # docs: machine-instructions ("Running runbooks"): async, 200 {workflow_id, metadata}
    "run": ("POST", "/api/v1/run/{workspace}/{task}"),
    # to confirm: machine-instructions lists both forms ("Reading runs" names /db/trajectory;
    # "Running runbooks" and the webhook payload name /trajectory). The first is tried first.
    "trajectory": ("GET", "/api/v1/db/trajectory/{workspace}/{task}/{trajectory_id}"),
    "trajectory_alt": ("GET", "/api/v1/trajectory/{workspace}/{task}/{trajectory_id}"),
    # docs: machine-instructions ("Reading runs"): {trajectories, total, page, limit, has_more}
    "trajectories": ("GET", "/api/v1/db/trajectories/{workspace}/{task}?limit=50"),
    # docs: machine-instructions ("GET /api/v1/file/{storage_path}"; one artifact)
    "file": ("GET", "/api/v1/file/{storage_path}"),
    # to confirm: from the jetty skill (jettyio/jettyio-skills), not the docs pages
    "statuses": ("POST", "/api/v1/trajectory/{workspace}/{task}/statuses"),
    "label": ("POST", "/api/v1/trajectory/{workspace}/{task}/{trajectory_id}/labels"),
    # preflight, GETs only. docs: machine-instructions (the task, its init-params-schema); to confirm:
    # the trial status and the model catalog are from the jetty skill. Never the workspace environment
    # endpoint: it returns the variables' values (secrets-and-environment-variables).
    "trial": ("GET", "/api/v1/trial/{workspace}"),
    "catalog": ("GET", "/api/v1/models/catalog"),
    "task_get": ("GET", "/api/v1/tasks/{workspace}/{task}"),
    "init_schema": ("GET", "/api/v1/tasks/{workspace}/{task}/init-params-schema"),
}
TERMINAL = {"completed", "failed", "cancelled"}  # docs: runs, agent-evaluations ("A run ends with a status")
# docs: machine-instructions calls the run id "the short hex suffix"; anything else is refused before
# it is used in a path or a URL.
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def safe_id(value) -> str | None:
    return value if isinstance(value, str) and SAFE_ID.fullmatch(value) else None


def trajectory_id_of(start: dict) -> str | None:
    """docs: machine-instructions: workflow_id is "{workspace}-{task}--{trajectory_id}"."""
    wid = (start or {}).get("workflow_id") or ""
    tid = wid.rsplit("--", 1)[-1] if isinstance(wid, str) and "--" in wid else (start or {}).get("trajectory_id")
    return safe_id(tid)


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
    for f in files if isinstance(files, list) else []:
        p = f.get("path") if isinstance(f, dict) else f
        if isinstance(p, str):
            paths.append(p)
    return paths


def run_runtime(traj: dict) -> dict:
    """The agent, model and provider Jetty ran. Seen on the first live run (2026-12-01), not in the
    docs: steps.run.outputs.runtime and attributes.runtime hold {agent, model, model_provider, ...};
    steps.run.inputs holds what the step was given."""
    step = run_step(traj)
    out = step.get("outputs") if isinstance(step.get("outputs"), dict) else {}
    attrs = (traj or {}).get("attributes") if isinstance((traj or {}).get("attributes"), dict) else {}
    for src in (out.get("runtime"), attrs.get("runtime"), step.get("inputs")):
        if isinstance(src, dict) and isinstance(src.get("agent"), str):
            return {k: src[k][:100] for k in ("agent", "model", "model_provider", "snapshot")
                    if isinstance(src.get(k), str)}
    return {}


SUMMARY_TAG = "PREFIXWISE_SUMMARY"
SUMMARY_CHECK = "prefixwise-summary"
# Where a check's output is, in the run step's evaluation (seen on the first live run: details.stdout_tail,
# and message) or in code_checks.json. Never its `command`: the check's own text holds the fallback
# `echo "PREFIXWISE_SUMMARY {...}"`, as does the runbook (the instruction) everywhere it is copied.
CHECK_OUTPUT_KEYS = ("stdout_tail", "stdout", "output", "message")
NOT_OUTPUT_KEYS = {"command", "instruction", "script", "source"}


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


def _dicts(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _dicts(v)
    elif isinstance(node, list):
        for v in node:
            yield from _dicts(v)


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


def check_summary(doc) -> dict | None:
    """The summary line the prefixwise-summary check printed: the last one in that check's output
    (the trajectory's evaluation entry, or code_checks.json). Without such an entry, the last
    jetty-check line in any output string. Never a line from a command or the runbook text. The line
    can be the check's own fallback ({"error": "collector did not finish"}) when that really ran."""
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


def listed_runs(resp: dict) -> list[dict]:
    """docs: machine-instructions: the list is wrapped as {trajectories, ...}. to confirm: the id and
    time field names of each entry."""
    items = (resp or {}).get("trajectories")
    out = []
    for t in items if isinstance(items, list) else []:
        if isinstance(t, dict):
            tid = safe_id(t.get("trajectory_id") or t.get("id"))
            if tid:
                out.append({"trajectory_id": tid, "status": t.get("status"),
                            "created": t.get("created_at") or t.get("created") or t.get("start_time")})
    return out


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

# Where the model calls go. docs: runtime-configuration: Jetty's default gateway is OpenRouter-
# compatible, trial keys serve a workspace with no key of its own, model ids there are vendor-
# namespaced. The Haiku 5.5 slugs are from the jetty skill's model list (anthropic/claude-haiku-5.5
# served the first live run through openrouter, 2026-12-01).
PROVIDERS = {
    "openrouter": {"model_provider": "openrouter", "model": "anthropic/claude-haiku-5.5"},  # free plan: trial keys
    "anthropic": {"model_provider": "anthropic", "model": "claude-haiku-5-5"},  # your own key (BYOK)
}
# The agents an arm can run, with the model each runs here. docs: runtime-configuration ("Agent
# Runtimes"): claude-code, codex and opencode are pre-installed in python312-uv; codex takes openai,
# openrouter, cloudflare or vllm and is never put on OpenRouter unless asked (runtime-configuration/
# codex); opencode takes any provider, with usage "best-effort". GPT-5.6 Luna is the docs' "Fast"
# OpenAI model (openai/gpt-5.6-luna). An arm names its agent and model in its init_params (arms.json),
# which Jetty merges over the task's ("Override it per run"); deploy --agent uses these for a
# separate task per agent.
AGENT_DEFAULTS = {
    "claude-code": {"model": "anthropic/claude-haiku-5.5", "model_provider": "openrouter"},
    "codex": {"model": "openai/gpt-5.6-luna", "model_provider": "openrouter"},
    "opencode": {"model": "anthropic/claude-haiku-5.5", "model_provider": "openrouter"},
}
# Ready plans (README, "The free plan"). Flags given explicitly win over a plan's values.
# The free plan's 12 runs (README): free-smoke 1 + observe-smoke 1 + free 8 = 10, two spare.
PLANS = {
    "free-smoke": {"arms": "A", "n": 1, "max_runs": 1},  # default snapshot: needs no image
    "observe-smoke": {"arms": "A_observe", "n": 1, "max_runs": 1},  # needs the image (--image)
    "free": {"arms": "A_observe,B", "n": 4, "max_runs": 8},  # needs the image (--image)
    "free-baseline": {"arms": "A", "n": 5, "max_runs": 5},  # if Jetty bypasses the wrapper
    "agents-smoke": {"arms": "C,O", "n": 2, "max_runs": 4},  # Codex and opencode, default snapshot, no image
    "opencode-smoke": {"arms": "O_observe", "n": 1, "max_runs": 1},  # opencode through the proxy (--image)
    "opencode": {"arms": "O_observe,O_fixes", "n": 2, "max_runs": 4},  # fixes off against on (--image)
    "swebench-smoke": {"arms": "S", "n": 1, "max_runs": 1},  # Claude Code on SWE-bench's image (--swebench)
    "swebench": {"arms": "S,SO", "n": 1, "max_runs": 2},  # and opencode through the proxy (--swebench, --image)
}
DEFAULTS = {"arms": "A_observe,B", "n": 4, "max_runs": 8}
IMAGE_REF = re.compile(r"[a-z0-9][a-z0-9._/-]*[a-z0-9](:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}(@sha256:[0-9a-f]{64})?"
                       r"|@sha256:[0-9a-f]{64})")

# The assumed ceiling for one run: this many tokens, all at the model's highest rate.
ASSUMED_PROMPT_TOKENS = 2_000_000
ASSUMED_OUTPUT_TOKENS = 100_000
# What bounds a run at all: Jetty stops the agent at timeout_sec. With at most one request per
# MIN_SECONDS_PER_REQUEST, each at most CONTEXT_TOKENS in and MAX_OUTPUT_TOKENS out (assumptions,
# not Jetty or Claude Code limits), this is printed as the bounded worst case.
MIN_SECONDS_PER_REQUEST = 3
CONTEXT_TOKENS = 200_000
MAX_OUTPUT_TOKENS = 32_000


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status


# A token may be injected by a network proxy, the environment holding only a placeholder, so the
# real key is unknown here: anything shaped like a bearer credential or a Jetty key is redacted by
# pattern, in everything printed or saved. (Jetty keys look like `mlc_...`: integrations/bring-your-own-agent.)
_BEARER = re.compile(r"(?i)\b(bearer)(\s+)(?!<)[^\s\"'\\,;}\]]+")
_JETTY_KEY = re.compile(r"mlc_[A-Za-z0-9_-]+")
_PLACEHOLDER = re.compile(r"(?i)placeholder|dummy|injected|changeme|redacted|example|^x+$")
MIN_SCRUB_LEN = 16  # a shorter value would mangle ordinary text ("x" in "experiments")


def scrub(text) -> str:
    """No credential is shown or saved: the token's own value (when it is long enough to be a real
    one, not a placeholder), then any `Bearer ...` and any `mlc_...` key, even inside an error a server
    echoed back."""
    text = str(text)
    token = os.environ.get(TOKEN_ENV) or ""
    if len(token) >= MIN_SCRUB_LEN and not _PLACEHOLDER.search(token):
        text = text.replace(token, "<JETTY_API_TOKEN>")
    text = _BEARER.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text)
    return _JETTY_KEY.sub("mlc_<redacted>", text)


def scrub_obj(node):
    """scrub() on every string of a decoded JSON value (dict keys and values, list items), so what is
    saved stays valid JSON: redacting the serialised text could eat an escaping backslash."""
    if isinstance(node, str):
        return scrub(node)
    if isinstance(node, dict):
        return {scrub(k) if isinstance(k, str) else k: scrub_obj(v) for k, v in node.items()}
    if isinstance(node, list):
        return [scrub_obj(v) for v in node]
    return node


def write_json(path: Path, data) -> None:
    """Every JSON file the runner saves has its strings scrubbed, then is serialised."""
    path.write_text(json.dumps(scrub_obj(data), indent=2))


def scrubbed_download(body: bytes) -> bytes:
    """A downloaded result file as it is saved: JSON with its strings scrubbed, other text scrubbed,
    anything else (a ledger) as it came."""
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return body
    try:
        return json.dumps(scrub_obj(json.loads(text)), indent=2).encode()
    except ValueError:
        return scrub(text).encode()


def say(msg: str = "", file=None) -> None:
    print(scrub(msg), file=file or sys.stdout, flush=True)


USER_AGENT = "jetty-bench/1.0"


def _origin(url: str) -> tuple:
    u = urllib.parse.urlsplit(url)
    return u.scheme.lower(), (u.hostname or "").lower(), u.port or {"https": 443, "http": 80}.get(u.scheme.lower())


class _AuthOnlyToSameOrigin(urllib.request.HTTPRedirectHandler):
    """urllib copies a request's headers onto a redirect, whatever its host. The token travels as an
    unredirected header (never copied), and is put back only for a redirect to the same origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        auth = req.unredirected_hdrs.get("Authorization")
        if new is not None and auth and _origin(req.full_url) == _origin(new.full_url):
            new.add_unredirected_header("Authorization", auth)
        return new


def urllib_send(method: str, url: str, headers: dict, data: bytes | None, timeout: float = 120) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in headers.items():
        if k.lower() == "authorization":
            req.add_unredirected_header("Authorization", v)
        else:
            req.add_header(k, v)
    opener = urllib.request.build_opener(_AuthOnlyToSameOrigin)
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read() or b""
        except (OSError, http.client.HTTPException):
            return exc.code, b""
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        # no answer, or an answer cut off: DNS, TLS, refused, reset, RemoteDisconnected, timed out
        reason = getattr(exc, "reason", None) or exc
        raise ApiError(0, f"network error ({type(exc).__name__}): {reason}") from None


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
        # Jetty's API sits behind Cloudflare, which refuses Python's default "Python-urllib/3.x"
        # signature (error 1010, HTTP 403). A plain client name of our own is accepted.
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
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


def load_instance(instance_id: str) -> dict:
    """A frozen SWE-bench Verified task, swebench/instances/<instance_id>.json (make_instances.py)."""
    if not _INSTANCE_ID.fullmatch(instance_id or ""):
        raise SystemExit(f"not a SWE-bench instance id: {instance_id!r}")
    path = SWEBENCH / "instances" / f"{instance_id}.json"
    if not path.is_file():
        have = sorted(p.stem for p in (SWEBENCH / "instances").glob("*.json"))
        raise SystemExit(f"no {path.relative_to(HERE)} (have: {', '.join(have) or 'none'}; make_instances.py adds one)")
    return json.loads(path.read_text())


def swebench_runbook(inst: dict) -> str:
    """The runbook for one SWE-bench instance: the template, with the issue quoted as an indented block (its own
    headings and code fences stay text, never runbook structure)."""
    issue = inst["problem_statement"].replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    quoted = "\n".join(("    " + line) if line.strip() else "" for line in issue.split("\n"))
    text = SWEBENCH_TEMPLATE.read_text()
    if "{{" in issue or "{%" in issue:  # Jetty substitutes {{name}} in the instruction
        raise SystemExit(f"{inst['instance_id']}: the issue holds '{{{{' or '{{%', which Jetty's template "
                         "substitution could change: pick another instance")
    if not re.fullmatch(r"[0-9a-f]{40}", inst.get("base_commit") or ""):
        raise SystemExit(f"{inst['instance_id']}: no base commit")
    for slot, value in (("__INSTANCE_ID__", inst["instance_id"]), ("__REPO__", inst["repo"]),
                        ("__BASE_COMMIT__", inst["base_commit"])):
        text = text.replace(slot, value)
    return text.replace("__PROBLEM_STATEMENT__", quoted)


def checks_file(ref: str, rel: str) -> bytes | None:
    """A file of this repository at `ref` on GitHub, as Jetty's check will clone it (rel: under
    experiments/jetty/swebench/); None when it is not there. Read anonymously, with no Jetty token."""
    url = f"https://raw.githubusercontent.com/tejachavali/prefixwise/{ref}/experiments/jetty/swebench/{rel}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise SystemExit(f"could not read {url}: HTTP {exc.code}")
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"could not read {url}: {exc}")


def swebench_task(instance_id: str) -> str:
    """The Jetty task for an instance: prefixwise-swe-<instance id, lower case, - for anything else>."""
    return "prefixwise-swe-" + re.sub(r"[^a-z0-9-]+", "-", instance_id.lower()).strip("-")


def task_workflow(runbook_text: str, sources: list[dict] | None = None) -> dict:
    """The runbook task's workflow: one `runbook` step reading its settings through init_params
    (docs: machine-instructions "Creating tasks"; sandboxes "Make it the task's default").
    runbook_evals_version 2 is what makes Jetty run the Code Checks and compute a verdict
    (to confirm: from the create-runbook skill, not the docs pages)."""
    fm = frontmatter(runbook_text)
    init = {
        "instruction": runbook_text, "agent": fm.get("agent", "claude-code"), "model": fm.get("model"),
        "model_provider": fm.get("model_provider"), "snapshot": fm.get("snapshot", "python312-uv"),
        "vars": {}, "file_paths": [], "strict_evaluation": bool(fm.get("strict_evaluation", False)),
        "code_checks": {"sources": sources or [], "timeout_sec": fm.get("code_checks_timeout_sec", 300)},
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


def variant_runbook(text: str, agent: str) -> str:
    """The runbook with its frontmatter's agent, model and model_provider set for another agent, and
    nothing else changed: the fallback task per agent (deploy --agent)."""
    if agent not in AGENT_DEFAULTS:
        raise SystemExit(f"--agent is one of {', '.join(AGENT_DEFAULTS)}")
    if not text.startswith("---"):
        raise SystemExit("RUNBOOK.md has no frontmatter")
    head, sep, body = text.partition("\n---")
    want = {"agent": agent, **AGENT_DEFAULTS[agent]}
    lines = []
    for line in head.splitlines():
        key = line.partition(":")[0]
        if key in want and not line.startswith((" ", "\t")):
            line = f"{key}: {want[key]}"
        lines.append(line)
    out = "\n".join(lines) + sep + body
    fm = frontmatter(out)
    assert all(fm.get(k) == v for k, v in want.items()), "the variant's frontmatter did not take"
    return out


def build_zip(with_project: bool = True) -> bytes:
    """The run's attachment: ledgerlite/ and pw_collect.py (a SWE-bench task: pw_collect.py only; its project
    is in the image). Byte-identical on every build."""
    buf = io.BytesIO()
    files = sorted(p for p in PROJECT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                   and p.suffix not in (".pyc", ".pyo")) if with_project else []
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
    bad = [n for n in names if not safe_id(n)]
    if bad:
        raise SystemExit(f"arm names are letters, digits, - and _ only (they name folders): {', '.join(bad)}")
    missing = [n for n in names if n not in arms or n.startswith("_")]
    if missing:
        raise SystemExit(f"no arm {', '.join(missing)} in {path} (have: "
                         f"{', '.join(k for k in arms if not k.startswith('_'))})")
    return {n: arms[n] for n in names}


def placeholders(arm: dict) -> bool:
    return "REPLACE_ME" in json.dumps(arm.get("init_params", {}))


def model_key(model: str | None) -> str:
    """claude-haiku-5-5 for claude-haiku-5-5, anthropic/claude-haiku-5-5 or anthropic/claude-haiku-5.5."""
    return (model or "").split("/")[-1].replace(".", "-")


def _rates(row: dict) -> tuple[float, float]:
    """(highest prompt-side rate, highest output rate) of a price row, per million tokens: input,
    cache reads and writes (Anthropic's 5-minute and 1-hour, OpenAI's 30-minute and 12-hour) and the
    long-prompt rates where there are some."""
    rows = [row] + ([row["long_prompt"]] if isinstance(row.get("long_prompt"), dict) else [])
    prompt = max(float(r[k]) for r in rows for k in ("input", "cache_read", "cache_write_5m", "cache_write_1h",
                                                       "cache_write", "cache_write_12h")
                 if isinstance(r.get(k), (int, float)))
    output = max(float(r["output"]) for r in rows if isinstance(r.get("output"), (int, float)))
    return prompt, output


def price_row(model: str | None, prices: Path = PRICES) -> dict | None:
    """The price row of a model id as a gateway writes it: the id itself, without its vendor prefix
    (openai/gpt-5.6-luna is gpt-5.6-luna), or with dots as dashes (anthropic/claude-haiku-5.5 is
    claude-haiku-5-5)."""
    try:
        rows = json.loads(prices.read_text())["models"]
    except (OSError, ValueError, KeyError):
        return None
    for key in (model or "", (model or "").split("/")[-1], model_key(model)):
        if isinstance(rows.get(key), dict):
            return rows[key]
    return None


def ceiling_usd(model: str | None) -> float | None:
    """The assumed per-run ceiling: ASSUMED_* tokens at the model's highest rates."""
    row = price_row(model)
    if not row:
        return None
    p, o = _rates(row)
    return round(ASSUMED_PROMPT_TOKENS / 1e6 * p + ASSUMED_OUTPUT_TOKENS / 1e6 * o, 2)


def bounded_worst_usd(model: str | None, timeout_sec: int) -> float | None:
    row = price_row(model)
    if not row:
        return None
    p, o = _rates(row)
    requests = timeout_sec // MIN_SECONDS_PER_REQUEST
    return round(requests * (CONTEXT_TOKENS / 1e6 * p + MAX_OUTPUT_TOKENS / 1e6 * o), 2)


def plan(arms: list[str], n: int) -> list[tuple[str, int]]:
    """Interleaved, so every arm sees the same hours, load and cache conditions."""
    return [(arm, i) for i in range(1, n + 1) for arm in arms]


def run_init_params(arm: dict, file_paths: list[str], model: str | None, provider: str | None) -> dict:
    """An arm's init_params for one run. --model and --provider apply to the arms that do not name
    their own model (an agent arm keeps the model it was set up with)."""
    p = json.loads(json.dumps(arm.get("init_params", {})))
    p["file_paths"] = list(file_paths)
    if "model" not in p and "model_provider" not in p:
        if model:
            p["model"] = model
        if provider:
            p["model_provider"] = provider
    return p


def arm_runtime(arm: dict, model: str | None, provider: str | None, fm: dict) -> dict:
    """The agent, model and provider an arm asks Jetty for: its own init_params, else --model and
    --provider, else the runbook's frontmatter (the task's defaults)."""
    p = run_init_params(arm, [], model, provider)
    return {"agent": p.get("agent") or fm.get("agent") or "claude-code",
            "model": p.get("model") or fm.get("model"),
            "model_provider": p.get("model_provider") or fm.get("model_provider")}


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


def _safe_part(p: str) -> bool:
    return (isinstance(p, str) and p not in ("", ".", "..") and len(p) <= 200
            and not any(c in p for c in "/\\\0:"))


# The storage layout seen on the first live run (2026-12-01): flat, the file's sandbox path with each
# "/" written as "--", after the run's id, the step's activity and a counter:
#   prefixwise/prefixwise-cache-bench/0000/5cb9c3c9.runbook.0023.app--results--prefixwise--summary.json
_FLAT = re.compile(r"(?P<tid>[A-Za-z0-9][A-Za-z0-9_-]{0,63})\.[a-z_]{1,32}\.\d{1,6}\.(?P<rest>.+)")


def local_name(storage_path: str, trajectory_id: str | None = None) -> list[str] | None:
    """Where a result file goes under files/, as path parts, or None to skip it. Read from the
    run's own result layout, never from the workspace or task name: in Jetty's flat layout, a file
    of this run (its id first) whose sandbox path is /app/results/...; else the parts after the last
    `results` segment, else after the run's id. prefixwise/<file> keeps its folder; a few other
    files by name; nothing else (not the agent's project, the attachment or the agent's logs)."""
    parts = storage_path.split("/")
    flat = _FLAT.fullmatch(parts[-1])
    if flat and (trajectory_id is None or flat.group("tid") == trajectory_id):
        seg = flat.group("rest").split("--")
        if seg[:2] != ["app", "results"]:
            return None
        rel = seg[2:]
    elif "results" in parts:
        rel = parts[len(parts) - 1 - parts[::-1].index("results") + 1:]
    elif trajectory_id and trajectory_id in parts:
        rel = parts[len(parts) - 1 - parts[::-1].index(trajectory_id) + 1:]
    else:
        return None
    if len(rel) == 2 and rel[0] == "prefixwise" and _safe_part(rel[1]):
        return rel
    if len(rel) == 1 and rel[0] in WANTED_FILES:
        return rel
    return None


def inside(base: Path, target: Path) -> bool:
    try:
        return target.resolve().is_relative_to(base.resolve())
    except (OSError, ValueError):
        return False


def finished_note(rec: dict) -> str:
    """What a finished run's line adds: the agent Jetty ran, and the check's summary line."""
    rt = rec.get("runtime") or {}
    note = f"; ran {rt.get('agent')} on {rt.get('model')}" if rt.get("agent") else ""
    s = rec.get("prefixwise_check") or {}
    if isinstance(s.get("requests"), int) and isinstance(s.get("cache_hit_rate"), (int, float)):
        note += (f"; Prefixwise ({s.get('agent') or 'log'}): {s['requests']} requests, "
                 f"{s['cache_hit_rate']:.1%} cache reads")
    elif s.get("error") or s.get("first_error"):
        note += f"; Prefixwise check: {str(s.get('error') or s.get('first_error'))[:120]}"
    return note


# -- the runner -----------------------------------------------------------------------------------

class Runner:
    def __init__(self, api: Api, args, arms: dict, out: Path | None, sleep=time.sleep, now=time.time):
        self.api, self.a, self.arms, self.out, self.sleep, self.now = api, args, arms, out, sleep, now
        self.records: list[dict] = []
        self.meta: dict = {}

    # costs for the cap
    def spent(self, ceilings: dict) -> float:
        """Jetty's estimate for a finished run that has one; its arm's ceiling for every other run that
        may have started (running, not waited for, a launch whose answer was lost)."""
        total = 0.0
        top = max(ceilings.values()) if ceilings else 0.0
        for r in self.records:
            if r.get("status") == "launch_failed":
                continue
            cost = (r.get("telemetry") or {}).get("estimated_cost_usd") if r.get("status") in TERMINAL else None
            total += cost if isinstance(cost, (int, float)) else ceilings.get(r.get("arm"), top)
        return total

    def save_manifest(self, extra: dict | None = None) -> None:
        if self.out is None:
            return
        self.meta.update(extra or {})
        manifest = {"workspace": self.a.workspace, "task": self.a.task, "arms": list(self.arms),
                    "arm_config": self.arms, "n_per_arm": getattr(self.a, "n", None),
                    "model": getattr(self.a, "model", None), "model_provider": getattr(self.a, "model_provider", None),
                    "max_runs": getattr(self.a, "max_runs", None), "max_usd": getattr(self.a, "max_usd", None),
                    **self.meta, "runs": self.records}
        write_json(self.out / "manifest.json", manifest)

    def finish(self, rec: dict, traj: dict) -> None:
        rec.update(status=run_status(traj), verdict=run_verdict(traj), step_success=step_success(traj),
                   error=(traj or {}).get("error"), finished_at=self.now(), telemetry=extract_telemetry(traj),
                   runtime=run_runtime(traj), prefixwise_check=check_summary(traj))
        if self.out is None:
            return
        tid = safe_id(rec.get("trajectory_id"))
        d = self.out / rec["arm"] / f"{int(rec['index']):02d}-{tid}"
        if not tid or not safe_id(rec["arm"]) or not inside(self.out, d):
            rec["error"] = "unsafe run folder name: results not saved"
            say(f"  warning: {rec['arm']} #{rec['index']}: refusing an unsafe run folder name", sys.stderr)
            return
        (d / "files").mkdir(parents=True, exist_ok=True)
        write_json(d / "trajectory.json", traj)
        saved, skipped = [], []
        paths = result_files(traj)
        rec["result_paths"] = paths[:200]
        for path in paths:
            parts = local_name(path, tid)
            if not parts:
                continue
            target = d.joinpath("files", *parts)
            if not inside(d / "files", target):
                skipped.append(path)
                continue
            try:
                body = self.api.call("file", storage_path=path, raw=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(scrubbed_download(body))
            except (ApiError, OSError) as exc:
                rec.setdefault("download_errors", []).append(f"{'/'.join(parts)}: {scrub(exc)}")
                continue
            saved.append("/".join(parts))
        if skipped:
            rec["skipped_paths"] = skipped
            say(f"  warning: {rec['arm']} #{rec['index']}: skipped {len(skipped)} result path(s) that would "
                "leave the run folder", sys.stderr)
        rec["files"] = saved
        rec["dir"] = str(d.relative_to(self.out))
        write_json(d / "run.json", rec)

    def poll(self, rec: dict) -> bool:
        """True when the run has ended (and its results are saved)."""
        tid = safe_id(rec.get("trajectory_id"))
        if not tid:
            return False
        try:
            traj = self.api.trajectory(self.a.workspace, self.a.task, tid)
        except ApiError as exc:
            rec["last_poll_error"] = str(exc)
            return False
        if not isinstance(traj, dict):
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
        self.save_manifest()  # before sending: an interrupted or unanswered launch leaves a trace
        try:
            start = self.api.call("run", workspace=self.a.workspace, task=self.a.task, json_body=body)
        except ApiError as exc:
            # Jetty refused it (4xx): nothing started. No answer, or a server error: it may have started.
            unknown = exc.status == 0 or exc.status >= 500
            rec.update(status="launch_unknown" if unknown else "launch_failed", error=str(exc))
            return rec
        tid = trajectory_id_of(start)
        rec["workflow_id"] = scrub(str((start or {}).get("workflow_id") or ""))[:200]
        if not tid:
            rec.update(status="launch_unknown", error="Jetty answered without a usable run id")
            return rec
        rec.update(trajectory_id=tid, status="running")
        try:  # a label so the runs can be told apart in Jetty's own run list; not needed here
            self.api.call("label", workspace=self.a.workspace, task=self.a.task, trajectory_id=tid,
                          json_body={"key": "prefixwise.arm", "value": arm, "author": "run_benchmark.py"})
        except ApiError:
            pass
        return rec

    def run(self, file_paths: list[str], ceilings: dict, todo: list[tuple[str, int]]) -> int:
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
                    nxt = ceilings[todo[0][0]]
                    if self.spent(ceilings) + nxt > self.a.max_usd + 1e-9:
                        stopped = (f"--max-usd {self.a.max_usd:.2f}: ${self.spent(ceilings):.2f} spent or held "
                                   f"for runs not finished, and another run is assumed to cost up to ${nxt:.2f}")
                        break
                    arm, index = todo.pop(0)
                    rec = self.launch(arm, index, file_paths)
                    launched += 1
                    if rec["status"] == "launch_unknown":
                        say(f"  {arm} #{index}: no usable answer to the launch ({rec['error']}). It may have "
                            "started: it is held at the ceiling, and nothing is relaunched for it. Run `fetch` "
                            "to find it in Jetty's run list before starting more runs.", sys.stderr)
                        stopped = "a launch got no usable answer (see above)"
                    elif rec["status"] == "launch_failed":
                        failures_in_a_row += 1
                        say(f"  {arm} #{index}: launch refused: {rec['error']}", sys.stderr)
                        if failures_in_a_row >= 3:
                            stopped = "three launches in a row failed"
                    else:
                        failures_in_a_row = 0
                        inflight.append(rec)
                        say(f"  {arm} #{index}: started {rec['trajectory_id']}")
                    self.save_manifest()
                if stopped and todo:
                    say(f"Not starting the {len(todo)} remaining run(s): {stopped}.")
                    todo = []
                if not inflight:
                    if stopped:
                        break
                    continue
                self.sleep(self.a.poll_seconds)
                for rec in list(inflight):
                    if self.poll(rec):
                        inflight.remove(rec)
                        say(f"  {rec['arm']} #{rec['index']}: {rec['status']}, verdict {rec.get('verdict')}"
                            + finished_note(rec))
                    elif self.now() - rec["launched_at"] > self.a.wait_minutes * 60:
                        inflight.remove(rec)
                        rec["status"] = "still_running_when_we_stopped_waiting"
                        say(f"  {rec['arm']} #{rec['index']}: still running after {self.a.wait_minutes:g} min; "
                            "`fetch` collects it later")
                self.save_manifest()
        except KeyboardInterrupt:
            say("\nStopped: no new runs will start. Runs already started keep running on Jetty;\n"
                f"  collect them:  python3 -I {Path(__file__).name} fetch --run-dir <this folder>\n"
                f"  or cancel them: python3 -I {Path(__file__).name} cancel --run-dir <this folder>\n"
                "A launch interrupted while waiting for its answer shows as `launching`: `fetch` lists the "
                "task's runs this folder does not know, so it can be found.")
            self.save_manifest({"interrupted": True})
            return 130
        if stopped:
            say(f"Stopped early: {stopped}.")
        self.save_manifest({"stopped": stopped})
        return 0


# -- commands -------------------------------------------------------------------------------------

def out_dir(base: Path) -> Path:
    day = _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    d = base / day
    k = 2
    while d.exists():
        d = base / f"{day}-{k}"
        k += 1
    return d


def deployed_runbook(a) -> str:
    """The runbook a task is deployed from: RUNBOOK.md, or its variant for --agent, or a SWE-bench
    instance's (--swebench)."""
    if getattr(a, "swebench", None):
        if getattr(a, "agent", None):
            raise SystemExit("--swebench takes no --agent: a run's agent override picks the agent")
        return swebench_runbook(load_instance(a.swebench))
    text = RUNBOOK.read_text()
    agent = getattr(a, "agent", None)
    return variant_runbook(text, agent) if agent and agent != frontmatter(text).get("agent") else text


def per_agent_task(a) -> None:
    """--agent codex, with the default task name: the task is prefixwise-cache-bench-codex; --swebench X:
    prefixwise-swe-<x>."""
    if getattr(a, "swebench", None):
        if a.task == DEFAULT_TASK:
            a.task = swebench_task(a.swebench)
        return
    agent = getattr(a, "agent", None)
    if agent and agent != frontmatter(RUNBOOK.read_text()).get("agent") and a.task == DEFAULT_TASK:
        a.task = f"{DEFAULT_TASK}-{agent}"


def cmd_deploy(a, api: Api) -> int:
    per_agent_task(a)
    text = deployed_runbook(a)
    sources = None
    if getattr(a, "swebench", None):
        if not _GIT_SHA.fullmatch(getattr(a, "checks_ref", None) or ""):
            say("--swebench needs --checks-ref: the full commit of this repository, on GitHub, whose "
                "experiments/jetty/swebench the checks run (git rev-parse origin/main)", sys.stderr)
            return 2
        # the grader reads the instance file at that commit: it must be the one this runbook was made from
        # and the grader the check runs must be this one (the runbook calls it with this one's options)
        for rel in (f"instances/{a.swebench}.json", "grade.py"):
            if not api.dry_run and checks_file(a.checks_ref, rel) != (SWEBENCH / rel).read_bytes():
                say(f"Refusing: experiments/jetty/swebench/{rel} at {a.checks_ref} on GitHub is missing or differs "
                    "from the local one the runbook is made from. Push it, then deploy with that commit.", sys.stderr)
                return 2
        # Jetty clones it to /app/checks/swe after the agent exits (code-checks: git sources)
        sources = [{"name": "swe", "type": "git", "url": CHECKS_REPO_URL, "ref": a.checks_ref}]
    wf = task_workflow(text, sources)
    description = (f"Prefixwise benchmark: an agent ({wf['init_params']['agent']} by default) fixes the failing "
                   "tests in a small Python project") if not sources else (
                   f"Prefixwise benchmark: SWE-bench Verified {a.swebench}, graded by its hidden tests")
    # is_chat_flow as the create-runbook skill sends it (to confirm with Jetty whether it matters here)
    flags = {"has_file_uploads": True, "is_chat_flow": True}
    try:
        api.call("task_put", workspace=a.workspace, task=a.task,
                 json_body={"workflow": wf, "description": description, **flags})
    except ApiError as exc:
        if exc.status != 404:
            say(f"deploy failed: {exc}", sys.stderr)
            return 1
        api.call("task_post", workspace=a.workspace,
                 json_body={"name": a.task, "description": description, "workflow": wf, "is_private": True, **flags})
    if not api.dry_run:
        say(f"Task {a.workspace}/{a.task} is deployed from "
            + (f"{SWEBENCH_TEMPLATE.name} for {a.swebench}, its checks from {CHECKS_REPO_URL} at {a.checks_ref}."
               if sources else RUNBOOK.name
               + (f", with {wf['init_params']['agent']} in its frontmatter." if text != RUNBOOK.read_text() else ".")))
    return 0


def resolve(a) -> None:
    """A plan's values, then the defaults, for whatever was not given explicitly; then the provider."""
    preset = PLANS.get(a.plan or "", {})
    for k, v in DEFAULTS.items():
        if getattr(a, k) is None:
            setattr(a, k, preset.get(k, v))
    if a.provider:
        a.model_provider = a.model_provider or PROVIDERS[a.provider]["model_provider"]
        a.model = a.model or PROVIDERS[a.provider]["model"]


def cmd_run(a, api: Api, send_sleep=time.sleep, now=time.time) -> int:
    resolve(a)
    per_agent_task(a)
    names = [n.strip() for n in a.arms.split(",") if n.strip()]
    arms = load_arms(Path(a.arms_file), names)
    swe = getattr(a, "swebench", None)
    mismatched = [n for n in names if bool(arms[n].get("swebench")) != bool(swe)]
    if mismatched:
        say(f"Refusing: arm(s) {', '.join(mismatched)} " + ("are not SWE-bench arms (S, SO)" if swe else
            "run a SWE-bench task: pass --swebench <instance id>"), sys.stderr)
        return 2
    inst = load_instance(swe) if swe else None
    if a.image:
        if not IMAGE_REF.fullmatch(a.image) or a.image.endswith(":latest"):
            say(f"Refusing --image {a.image!r}: give a pinned reference, e.g. "
                "ghcr.io/<owner>/prefixwise-jetty:0.13.1-1 (a version tag, not latest).", sys.stderr)
            return 2
        for arm in arms.values():
            if (arm.get("init_params") or {}).get("image") not in (None, SWEBENCH_IMAGE_SLOT):
                arm["init_params"]["image"] = a.image
    for name, arm in arms.items():
        image = (arm.get("init_params") or {}).get("image")
        if inst and image == SWEBENCH_IMAGE_SLOT:
            arm["init_params"]["image"] = inst["image"]
        elif inst and image and "REPLACE_ME" not in image and f"prefixwise-jetty-swebench:{swe}-" not in image.split("@")[0]:
            # SO's image is built for one task: another task's /testbed would grade as a silent failure
            say(f"Refusing: arm {name}'s image {image!r} is not the one built for {swe} "
                f"(ghcr.io/<owner>/prefixwise-jetty-swebench:{swe}-<tag>, optionally @sha256:<digest>).", sys.stderr)
            return 2
    todo = plan(names, a.n)
    fm = frontmatter(deployed_runbook(a))
    model = a.model or fm.get("model")
    provider = a.model_provider or fm.get("model_provider")
    runtimes = {n: arm_runtime(arms[n], a.model, a.model_provider, fm) for n in names}
    ceilings = {n: a.usd_per_run if a.usd_per_run is not None else ceiling_usd(runtimes[n]["model"]) for n in names}
    unpriced = sorted({runtimes[n]["model"] or "?" for n in names if ceilings[n] is None})
    if unpriced:
        say(f"No price for {', '.join(map(repr, unpriced))} in {PRICES.name} to assume a run's cost: pass "
            "--usd-per-run.", sys.stderr)
        return 2
    timeout = int(fm.get("timeout_sec", 900))
    worst = [w for w in (bounded_worst_usd(runtimes[n]["model"], timeout) for n in names) if w]
    say(f"Plan: {len(todo)} runs ({', '.join(names)} x {a.n}), at most {a.concurrency} at a time.")
    for n in names:
        rt = runtimes[n]
        say(f"  {n}: {rt['agent']}, model {rt['model']} via {rt['model_provider']}; assumed to cost at most "
            f"${ceilings[n]:.2f} a run")
    own = [n for n in names if "model" in (arms[n].get("init_params") or {})]
    if own and (a.model or a.model_provider):
        say(f"  ({', '.join(own)} keep the model set in {Path(a.arms_file).name}; --model and --provider apply "
            "to the other arms)")
    total = sum(ceilings[arm] for arm, _ in todo)
    say(f"Caps: --max-runs {a.max_runs}; --max-usd {a.max_usd:.2f} with each run assumed to cost at most its arm's "
        "ceiling until Jetty reports its cost. An assumption, not a stop"
        + (f" (bounded only by the {timeout} s timeout: about ${max(worst):,.0f} a run at most)" if worst else "")
        + "; the provider's spend limit is the hard stop.")
    if len(todo) > a.max_runs:
        say(f"Refusing: {len(todo)} runs planned, --max-runs is {a.max_runs}. Lower -n or raise --max-runs.",
            sys.stderr)
        return 2
    if total > a.max_usd + 1e-9:
        say(f"Refusing: {len(todo)} runs at the assumed per-run ceilings add up to ${total:.2f}, over --max-usd "
            f"{a.max_usd:.2f}. Lower -n, raise --max-usd, or set --usd-per-run.", sys.stderr)
        return 2
    bad = [n for n in names if placeholders(arms[n])]
    need_image = [n for n in bad if "REPLACE_ME" in str((arms[n].get("init_params") or {}).get("image", ""))]
    if bad:
        what = (f"arm(s) {', '.join(need_image)} run on the benchmark image, and no image was given: build and "
                "push it (README, \"The image\"), make the package public, then pass "
                "--image ghcr.io/<owner>/prefixwise-jetty:<tag>") if need_image else ""
        other = [n for n in bad if n not in need_image]
        if other:
            what += ("; " if what else "") + (f"arm(s) {', '.join(other)} still have REPLACE_ME in {a.arms_file} "
                                              "(a URL of yours goes there)")
        if not api.dry_run:
            say(f"Refusing, nothing sent: {what}.", sys.stderr)
            return 2
        say(f"(dry run) a real run would refuse: {what}.")
    blob = build_zip(with_project=not swe)
    zip_name = SWEBENCH_ZIP_NAME if swe else ZIP_NAME
    digest = hashlib.sha256(blob).hexdigest()
    if api.dry_run:
        say("\nDry run: nothing is sent. The requests, in order (the token is never shown):")
        api.call("upload", upload=(zip_name, blob))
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
        api.call("file", storage_path="<each results_files path under results/prefixwise/, and the reports>")
        return 0
    out = Path(a.out) if a.out else out_dir(RUNS)
    if (out / "manifest.json").exists():
        say(f"Refusing: {out} already holds a benchmark (manifest.json). Use `fetch` on it, or another --out.",
            sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(api, a, arms, out, sleep=send_sleep, now=now)
    runner.save_manifest({"zip_sha256": digest, "model": model, "model_provider": provider,
                          "arm_runtime": runtimes, "ceiling_usd": ceilings})
    try:
        uploaded = api.call("upload", upload=(zip_name, blob))
    except ApiError as exc:
        say(f"upload failed: {exc}", sys.stderr)
        return 1
    paths = uploaded_paths(uploaded)
    if not paths:
        say("upload returned no file_paths; nothing started (see uploaded_paths in run_benchmark.py)", sys.stderr)
        return 1
    runner.save_manifest({"file_paths": paths})
    say(f"Results go to {out}")
    code = runner.run(paths, ceilings, todo)
    if code == 0:
        rel = os.path.relpath(HERE / "analyze.py")
        say(f"\nNext: python3 -I {rel if not rel.startswith('..') else HERE / 'analyze.py'} {out}")
    return code


def _manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def cmd_fetch(a, api: Api) -> int:
    run_dir = Path(a.run_dir)
    m = _manifest(run_dir)
    a.workspace, a.task = m["workspace"], m["task"]
    runner = Runner(api, a, m.get("arm_config", {}), run_dir)
    runner.records = m["runs"]
    for spec in a.adopt or []:
        key, _, tid = spec.partition("=")
        arm, _, index = key.partition(":")
        rec = next((r for r in runner.records if r.get("arm") == arm and str(r.get("index")) == index), None)
        if rec is None or not safe_id(tid) or rec.get("trajectory_id"):
            say(f"--adopt {spec}: needs ARM:INDEX=ID for a launch with no run id, and a plain run id", sys.stderr)
            return 2
        rec.update(trajectory_id=tid, status="running", adopted=True)
    def wanted(rec) -> bool:
        """A run not finished; with --refetch, also a completed run with no result files saved (one
        fetched before the kit read Jetty's flat storage layout)."""
        return bool(safe_id(rec.get("trajectory_id"))) and (
            rec.get("status") not in TERMINAL
            or (getattr(a, "refetch", False) and rec.get("status") == "completed" and not rec.get("files")))

    if api.dry_run:
        for rec in runner.records:
            if wanted(rec):
                api.call("trajectory", workspace=a.workspace, task=a.task, trajectory_id=rec["trajectory_id"])
        api.call("trajectories", workspace=a.workspace, task=a.task)
        return 0
    for rec in runner.records:
        if wanted(rec):
            done = runner.poll(rec)
            say(f"  {rec['arm']} #{rec['index']}: {rec.get('status')}"
                + (f", verdict {rec.get('verdict')}{finished_note(rec)}" if done else ""))
    unknown = [r for r in runner.records if r.get("status") in ("launch_unknown", "launching")]
    if unknown:
        known = {r.get("trajectory_id") for r in runner.records}
        try:
            others = [t for t in listed_runs(api.call("trajectories", workspace=a.workspace, task=a.task))
                      if t["trajectory_id"] not in known]
        except ApiError as exc:
            others = []
            say(f"Could not list the task's runs: {exc}", sys.stderr)
        say(f"{len(unknown)} launch(es) got no usable answer: "
            + ", ".join(f"{r['arm']}:{r['index']}" for r in unknown) + ".")
        say("Runs of this task on Jetty that this folder does not know (another benchmark's, or one of these):"
            if others else "Jetty lists no run of this task that this folder does not know.")
        for t in others:
            say(f"  {t['trajectory_id']}  {t.get('status')}  {t.get('created') or ''}")
        if others:
            say("Attach one with: fetch --run-dir <folder> --adopt ARM:INDEX=ID (then fetch again).")
    m["runs"] = runner.records
    write_json(run_dir / "manifest.json", m)
    return 0


TRIAL_FIELDS = ("active", "status", "runs_used", "runs_limit", "runs_remaining", "expires_at")
_MODEL_ID = re.compile(r"((anthropic|openai)/)?(claude|gpt)-[a-z0-9][a-z0-9.-]*")


def _get(api: Api, name: str, **parts):
    try:
        return api.call(name, **parts), None
    except ApiError as exc:
        return None, exc


def _strings_in(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield str(k)
            yield from _strings_in(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings_in(v)


def cmd_preflight(a, api: Api) -> int:
    """Read-only checks before spending a run: GETs only, a short summary, no secret values (only
    named fields are printed, and everything printed goes through scrub())."""
    per_agent_task(a)
    runbook = deployed_runbook(a)
    fm = frontmatter(runbook)
    model = a.model or (PROVIDERS[a.provider]["model"] if a.provider else fm.get("model"))
    provider = a.model_provider or (PROVIDERS[a.provider]["model_provider"] if a.provider else fm.get("model_provider"))
    if api.dry_run:
        say("Dry run: the preflight's requests, all GETs (nothing is sent):")
        api.call("trial", workspace=a.workspace)
        api.call("catalog")
        api.call("task_get", workspace=a.workspace, task=a.task)
        api.call("init_schema", workspace=a.workspace, task=a.task)
        return 0
    say(f"Preflight for {a.workspace}/{a.task}: model {model} via {provider}. Read-only.")
    trial, err = _get(api, "trial", workspace=a.workspace)
    if err:
        say(f"- trial: could not read it ({err})")
    else:
        shown = {k: trial[k] for k in TRIAL_FIELDS if isinstance(trial, dict)
                 and isinstance(trial.get(k), (bool, int, float, str)) and len(str(trial[k])) <= 40}
        say("- trial: " + (", ".join(f"{k}={v}" for k, v in shown.items()) if shown else
                           "none of the expected fields (" + ", ".join(TRIAL_FIELDS) + ")"))
    catalog, err = _get(api, "catalog")
    if err:
        say(f"- model catalog: could not read it ({err})")
    else:
        ids = sorted({s for s in _strings_in(catalog) if _MODEL_ID.fullmatch(s)})
        want = {model, model_key(model), (model or "").split("/")[-1]}
        offered = sorted(set(ids) & want)
        # the family word: haiku in claude-haiku-5-5, luna in gpt-5-6-luna
        family = next((w for w in model_key(model).split("-") if w.isalpha() and w not in ("claude", "gpt")), "")
        near = [i for i in ids if family and family in i][:8]
        say(f"- model catalog: {model} " + ("is offered" if offered else "is NOT listed")
            + (f"; ids with '{family}': {', '.join(near)}" if near else ""))
    task, err = _get(api, "task_get", workspace=a.workspace, task=a.task)
    if err:
        say("- task: not deployed yet (run `deploy`)" if err.status == 404 else f"- task: could not read it ({err})")
    else:
        init = ((task.get("workflow") or {}).get("init_params") if isinstance(task, dict) else None) or \
            (task.get("init_params") if isinstance(task, dict) else None) or {}
        same = isinstance(init.get("instruction"), str) and init["instruction"] == runbook
        keys = ("agent", "model", "model_provider", "snapshot", "runbook_evals_version")
        say("- task: " + ", ".join(f"{k}={init.get(k)}" for k in keys)
            + "; instruction matches " + (f"the {a.swebench} runbook" if getattr(a, "swebench", None) else
                                          f"RUNBOOK.md{' (--agent variant)' if runbook != RUNBOOK.read_text() else ''}")
            + ": "
            + ("yes" if same else "no (run `deploy`)"))
        schema, err = _get(api, "init_schema", workspace=a.workspace, task=a.task)
        if err:
            say(f"- init-params-schema: could not read it ({err})")
        else:
            props = schema.get("properties") if isinstance(schema, dict) else None
            declared = sorted((props if isinstance(props, dict) else schema if isinstance(schema, dict) else {}).keys())
            say(f"- init-params-schema: {len(declared)} keys: {', '.join(declared[:30])}"
                + "; " + ", ".join(f"{k} " + ("declared" if k in declared else "not declared")
                                   for k in ("agent", "model", "model_provider", "image", "agent_env"))
                + " (a run's init_params merge over the task's whether declared or not, per the docs; only a "
                  "routine's overrides must be declared keys)")
    return 0


def cmd_cancel(a, api: Api) -> int:
    m = _manifest(Path(a.run_dir))
    going = [r["trajectory_id"] for r in m["runs"]
             if safe_id(r.get("trajectory_id")) and r.get("status") not in TERMINAL]
    if not going:
        say("No unfinished runs with a run id in that folder (`fetch` finds unanswered launches).")
        return 0
    api.call("statuses", workspace=m["workspace"], task=m["task"], json_body={t: "cancelled" for t in going})
    say(f"Asked Jetty to cancel {len(going)} run(s). (to confirm: that this stops the sandbox, not only the record)")
    return 0


def _positive(kind):
    def parse(text):
        v = kind(text)
        if v <= 0:
            raise argparse.ArgumentTypeError("must be more than 0")
        return v
    return parse


def _plain_id(text):
    if not safe_id(text):
        raise argparse.ArgumentTypeError("letters, digits, - and _ only")
    return text


def _not_negative(text):
    v = float(text)
    if v < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return v


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_benchmark.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    def common(s):
        s.add_argument("--workspace", required=True, type=_plain_id,
                       help="your Jetty workspace (the API calls it a collection)")
        s.add_argument("--task", default=DEFAULT_TASK, type=_plain_id, help=f"task name (default {DEFAULT_TASK})")
        s.add_argument("--dry-run", action="store_true", help="print the requests; send nothing, write nothing")

    agent_help = ("deploy a separate task for one agent (the default task name gets -<agent>): RUNBOOK.md with "
                  "that agent and its model in the frontmatter. Not needed when a run's agent override takes")
    swe_help = ("a SWE-bench Verified task from swebench/instances/ (its own task, prefixwise-swe-<id>, unless --task "
                "names one)")
    d = sub.add_parser("deploy", help="create or update the task from RUNBOOK.md")
    common(d)
    d.add_argument("--agent", choices=sorted(AGENT_DEFAULTS), help=agent_help)
    d.add_argument("--swebench", metavar="INSTANCE_ID", help=swe_help)
    d.add_argument("--checks-ref", help="with --swebench: the commit of this repository on GitHub the checks run from")
    pf = sub.add_parser("preflight", help="read-only checks (GETs only): the trial, the model catalog, the task")
    common(pf)
    pf.add_argument("--agent", choices=sorted(AGENT_DEFAULTS), help="check the --agent task deploy made")
    pf.add_argument("--swebench", metavar="INSTANCE_ID", help="check the SWE-bench task deploy made")
    pf.add_argument("--provider", choices=sorted(PROVIDERS))
    pf.add_argument("--model")
    pf.add_argument("--model-provider")
    r = sub.add_parser("run", help="start N runs per arm, wait for them, save their results")
    common(r)
    r.add_argument("--plan", choices=sorted(PLANS),
                   help="a ready plan (README): free-smoke, observe-smoke, free, free-baseline, agents-smoke, "
                        "opencode-smoke, opencode, swebench-smoke, swebench")
    r.add_argument("--image", help="the benchmark image for the arms that use one, e.g. "
                                   "ghcr.io/<owner>/prefixwise-jetty:0.13.1-1 (public, pinned)")
    r.add_argument("--arms", help=f"arms from arms.json, comma-separated (default {DEFAULTS['arms']})")
    r.add_argument("--arms-file", default=str(ARMS))
    r.add_argument("--swebench", metavar="INSTANCE_ID", help=swe_help + "; for arms S and SO")
    r.add_argument("-n", type=_positive(int), help=f"runs per arm (default {DEFAULTS['n']})")
    r.add_argument("--concurrency", type=_positive(int), default=2, help="runs at a time (default 2)")
    r.add_argument("--max-runs", type=_positive(int), help=f"runs started, at most (default {DEFAULTS['max_runs']})")
    r.add_argument("--max-usd", type=_positive(float), default=25.0,
                   help="what the script commits to, with each run at the assumed ceiling (default 25)")
    r.add_argument("--usd-per-run", type=_positive(float), help="the assumed ceiling for one run (default: "
                   f"{ASSUMED_PROMPT_TOKENS:,} prompt and {ASSUMED_OUTPUT_TOKENS:,} output tokens at the model's "
                   "highest rates)")
    r.add_argument("--provider", choices=sorted(PROVIDERS),
                   help="openrouter: Jetty's gateway (trial keys on the free plan); anthropic: your own key. "
                        "Sets model_provider and a Haiku model; default: the runbook's frontmatter")
    r.add_argument("--model", help="override the model for every arm that does not set its own (C and O do), "
                                   "e.g. anthropic/claude-sonnet-4.6")
    r.add_argument("--model-provider", help="override model_provider for every arm that does not set its own")
    r.add_argument("--poll-seconds", type=_not_negative, default=20)
    r.add_argument("--wait-minutes", type=_positive(float), default=45, help="stop waiting for a run after this long")
    r.add_argument("--out", help="results folder (default runs/<date>); an existing one without a benchmark is fine")
    f = sub.add_parser("fetch", help="collect the runs of a folder that finished since; find unanswered launches")
    f.add_argument("--run-dir", required=True)
    f.add_argument("--adopt", action="append", metavar="ARM:INDEX=ID", help="attach a run id to an unanswered launch")
    f.add_argument("--refetch", action="store_true",
                   help="also download again the results of completed runs that have no files saved")
    f.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("cancel", help="ask Jetty to cancel the unfinished runs of a folder")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--dry-run", action="store_true")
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
        if a.command == "preflight":
            return cmd_preflight(a, api)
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
