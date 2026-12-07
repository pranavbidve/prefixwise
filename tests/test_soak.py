"""Soak: long sessions and concurrent agents through a real `prefixwise collect` process.

Opt-in (marker `soak`, skipped by default): `pytest -m soak tests/test_soak.py`, or set
PREFIXWISE_TEST_SOAK=1. It takes about two minutes (PREFIXWISE_TEST_SOAK_ROUNDS, default 30, scales it).

In each round eight agents run at once, each a new scripted session of 58 turns: a main conversation of
44 turns and two subagents (another system prompt, another opening message) whose turns are interleaved
with it. Thirty rounds make 13,920 turns in 240 sessions, through one collector process. Two
edges (`PrefixwiseProxy` with `collector_url`, four agents each, the provider answered by a scripted
`_forward`) fingerprint the requests and send their records over HTTP to the collector process, as
remote edges do. Every turn's correct cause is known from the script: appends that read the whole
cached prefix are hits (`none`), two rewritten earlier messages are `history_edit`, and one idle gap of
400 s (the records' timestamps moved forward, since a test cannot wait five minutes) is `ttl_expired`.

Asserted: the ledger holds exactly one row per turn sent, every row's cause is the script's (no false
cause, none lost), nothing was dropped, unwritten or rejected, and the collector's resident memory stays
within a bound. Run twice: with default settings, where the collector keeps every session's state and
memory grows with the sessions held (under RSS_GROWTH_BOUND_MB from after a warm-up to the end); and
with session state capped at 16 sessions, where memory must stop growing (the second half of the
rounds peaks less than RSS_PLATEAU_BOUND_MB above the first half), so the growth is the state kept and
not a leak. The numbers are printed (`-s`) and recorded in docs/specs/hyperscale.md.
"""

import json
import os
import platform
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter

import pytest

from prefixwise.proxy import PrefixwiseProxy

pytestmark = pytest.mark.soak

AGENTS = 8
EDGES = 2
MAIN_TURNS = 44
SUB_A = range(5, 13)  # the first subagent's 8 turns follow these main turns
SUB_B = range(18, 24)  # the second subagent's 6 turns
TTL_GAP_AT = 36  # this main turn comes 400 s after the one before (a 5-minute cache)
ROUNDS = max(2, int(os.environ.get("PREFIXWISE_TEST_SOAK_ROUNDS", "30")))  # waves of AGENTS new sessions
TOKEN = "soak-token"
MODEL = "claude-haiku-5-5"
# Bounds on the collector's resident memory (RSS), from what this test measured (four runs of 30 rounds on
# a 4-CPU Linux container, Python 3.13; docs/specs/hyperscale.md), with about twice the headroom. Default
# settings keep every session's state: it grew 76-84 MB after the warm-up, about 18-20 MB in the first
# round and 2.0-2.6 MB a round (0.25-0.28 MB a session held) after it.
RSS_GROWTH_BOUND_MB = 40 + 4 * ROUNDS
# Session state capped at 16 sessions: the second half of the rounds peaked 4.3 MB below to 2.3 MB above
# the first half's peak (default settings: 18-26 MB above).
RSS_PLATEAU_BOUND_MB = 10


def _usage(read, write, fresh=20):
    return {"input_tokens": fresh, "output_tokens": 5, "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write,
            "cache_creation": {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0}}


class Conversation:
    """One conversation's prompt and what the provider holds of it; each method sends one turn and
    returns the cause the classifier must give it."""

    STEP = 120  # tokens each turn appends

    def __init__(self, system_text, opening, system_tokens):
        self.system = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]
        self.messages = [{"role": "user", "content": opening}]
        self.system_tokens = system_tokens
        self.cached = 0  # tokens the provider holds for this conversation
        self.turns = 0

    def body(self):
        return {"model": MODEL, "system": self.system, "messages": [dict(m) for m in self.messages], "max_tokens": 8}

    def _append(self):
        if self.turns:
            n = self.turns
            self.messages += [{"role": "assistant", "content": f"step {n} done: " + "result " * 40},
                              {"role": "user", "content": f"continue with step {n + 1}"}]
        self.turns += 1

    def first(self):
        self._append()
        self.cached = self.system_tokens + self.STEP
        return _usage(0, self.cached), "first_write"

    def hit(self):
        self._append()
        u = _usage(self.cached, self.STEP)
        self.cached += self.STEP
        return u, "none"

    def history_edit(self):
        self.messages[2] = {**self.messages[2], "content": self.messages[2]["content"] + " (rewritten)"}
        self._append()
        total = self.cached + self.STEP
        u = _usage(self.system_tokens, total - self.system_tokens)  # only the system prompt still matched
        self.cached = total
        return u, "history_edit"

    def after_ttl_gap(self):
        self._append()
        self.cached += self.STEP
        return _usage(0, self.cached), "ttl_expired"


def script(agent):
    """The agent's turns in order: (request body, usage, expected cause, seconds the clock jumps)."""
    main = Conversation(f"You are coding agent {agent}. Follow the repository's rules.\n" * 240,
                        f"agent {agent}: fix the failing build", 3000)
    sub_a = Conversation("You are an explorer subagent. Search the code; never edit it.\n" * 120,
                         f"agent {agent}: find where the config is loaded", 1500)
    sub_b = Conversation("You are a reviewer subagent. Read the diff and list problems.\n" * 120,
                         f"agent {agent}: review the patch", 1500)
    edits = {15 + agent % 3, 28 + agent % 4}
    turns = []
    for t in range(MAIN_TURNS):
        if t == 0:
            u, cause = main.first()
        elif t in edits:
            u, cause = main.history_edit()
        elif t == TTL_GAP_AT:
            u, cause = main.after_ttl_gap()
        else:
            u, cause = main.hit()
        turns.append((main.body(), u, cause, 400.0 if t == TTL_GAP_AT else 0.0))
        for sub, window in ((sub_a, SUB_A), (sub_b, SUB_B)):
            if t in window:
                u, cause = sub.first() if t == window[0] else sub.hit()
                turns.append((sub.body(), u, cause, 0.0))
    return turns


def _edge(url):
    """An edge whose provider answers each request with the usage queued for its session, and whose
    records carry each session's injected clock offset."""
    edge = PrefixwiseProxy(upstream_url="http://unused", api_key="k", collector_url=url, collector_token=TOKEN)
    pending, offset = {}, {}

    def forward(provider, body, request_id, session_id, client_headers, api="chat"):
        return 200, {"id": "msg_" + request_id[:12], "model": body["model"], "usage": pending.pop(session_id)}
    edge._forward = forward
    ingest = edge.collector.ingest

    def shifted(rec, *args, **kwargs):
        rec.sent_at += offset.get(rec.session_id, 0.0)
        rec.done_at += offset.get(rec.session_id, 0.0)
        return ingest(rec, *args, **kwargs)
    edge.collector.ingest = shifted
    return edge, pending, offset


def _run_agent(session, agent, edge, pending, offset, expected, errors):
    try:
        for body, usage, cause, jump in script(agent):
            offset[session] = offset.get(session, 0.0) + jump
            pending[session] = usage
            result = edge.handle("anthropic", body, {"x-prefixwise-session-id": session})[0]
            assert result["status"] == 200 and result["queued"], result
            expected[result["request_id"]] = (session, cause)
    except Exception as exc:  # noqa: BLE001 - reported by the test
        errors.append(f"{session}: {exc!r}")


def _rss_kb(pid, field="VmRSS"):
    with open(f"/proc/{pid}/status") as f:
        return int(re.search(rf"^{field}:\s+(\d+) kB", f.read(), re.M).group(1))


def _cpu_seconds(pid):
    """The process's user + system CPU time."""
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def _health(url):
    req = urllib.request.Request(url + "/health", headers={"X-Prefixwise-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def _wait_for_records(url, n, timeout=120.0):
    deadline = time.monotonic() + timeout
    while True:
        ingest = _health(url)["ingest"]
        if ingest["records"] >= n or time.monotonic() > deadline:
            return ingest
        time.sleep(0.05)


def _start_collector(tmp_path, ledger, **settings):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFIXWISE_")}
    env.update(PYTHONPATH=src, PYTHONUNBUFFERED="1", HOME=str(tmp_path), PREFIXWISE_AUTH_TOKEN=TOKEN, **settings)
    proc = subprocess.Popen([sys.executable, "-m", "prefixwise", "collect", "--port", "0", "--ledger", str(ledger)],
                            cwd=tmp_path, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    watchdog = threading.Timer(30, proc.kill)
    watchdog.start()
    seen = []
    try:
        for line in proc.stdout:
            seen.append(line)
            found = re.search(r"Prefixwise collector on (http://127\.0\.0\.1:\d+)", line)
            if found:
                threading.Thread(target=lambda: seen.extend(proc.stdout), daemon=True).start()
                return proc, found.group(1), seen
    finally:
        watchdog.cancel()
    proc.kill()
    raise AssertionError("no banner from prefixwise collect:\n" + "".join(seen))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the collector's RSS from /proc")
@pytest.mark.parametrize("settings", [{}, {"PREFIXWISE_MAX_SESSIONS": str(2 * AGENTS)}], ids=["default", "sessions_capped"])
def test_concurrent_long_sessions_through_collect(tmp_path, settings):
    ledger = tmp_path / "soak.db"
    proc, url, output = _start_collector(tmp_path, ledger, **settings)
    per_round = sum(len(script(a)) for a in range(AGENTS))
    expected, errors, rss_mb = {}, [], []
    try:
        rss_start = _rss_kb(proc.pid) / 1024
        # Warm-up: one short session, so the classifier's modules are loaded before memory is measured.
        warm, pending, _ = _edge(url)
        conv = Conversation("You are a warm-up agent.\n" * 200, "warm up", 1500)
        for usage, _cause in (conv.first(), conv.hit(), conv.hit()):
            pending["warm-up"] = usage
            warm.handle("anthropic", conv.body(), {"x-prefixwise-session-id": "warm-up"})
        warm.close()
        assert _wait_for_records(url, 3)["records"] == 3
        rss_mb.append(_rss_kb(proc.pid) / 1024)

        edges = [_edge(url) for _ in range(EDGES)]
        began, cpu_began = time.monotonic(), _cpu_seconds(proc.pid)
        for r in range(ROUNDS):  # each round: AGENTS new sessions at once, on the same edges and collector
            agents = [threading.Thread(target=_run_agent, args=(f"soak-{r}-{a}", a, *edges[a % EDGES], expected, errors))
                      for a in range(AGENTS)]
            for t in agents:
                t.start()
            for t in agents:
                t.join(300)
            assert not errors, errors
            assert _wait_for_records(url, 3 + per_round * (r + 1))["records"] == 3 + per_round * (r + 1)
            rss_mb.append(_rss_kb(proc.pid) / 1024)
        elapsed, cpu = time.monotonic() - began, _cpu_seconds(proc.pid) - cpu_began
        rss_peak = _rss_kb(proc.pid, "VmHWM") / 1024
        sent = per_round * ROUNDS
        assert len(expected) == sent
        for edge, _, _ in edges:
            edge.close()
            assert edge.collector.stats()["dropped"] == 0 and edge.collector.stats()["rejected"] == 0
        ingest = _health(url)["ingest"]
        assert ingest["records"] == sent + 3, ingest
        assert ingest.get("unwritten", 0) == 0 and ingest["rejected"] == 0 and ingest["errors"] == 0, ingest
        assert ingest["duplicates"] == 0 and ingest["concurrent"] == 0, ingest
    finally:
        proc.send_signal(signal.SIGTERM)  # a clean shutdown: the ledger's queue is drained
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    assert proc.returncode == 0, "".join(output)
    assert "Traceback" not in "".join(output), "".join(output)

    with sqlite3.connect(ledger) as db:
        rows = db.execute("SELECT request_id, session_id, cause FROM entries WHERE session_id LIKE 'soak-%'").fetchall()
    assert len(rows) == sent  # no row lost, none twice
    got = {rid: (session, cause) for rid, session, cause in rows}
    wrong = {rid: (want, got.get(rid)) for rid, want in expected.items() if got.get(rid) != want}
    assert not wrong, f"{len(wrong)} rows with another cause than the script's, e.g. {list(wrong.items())[:5]}"
    causes = Counter(cause for _, cause in expected.values())
    assert causes["history_edit"] == 2 * AGENTS * ROUNDS and causes["ttl_expired"] == AGENTS * ROUNDS
    assert causes["first_write"] == 3 * AGENTS * ROUNDS  # a main conversation and two subagents per agent

    growth = rss_mb[-1] - rss_mb[0]
    half = 1 + ROUNDS // 2
    late = max(rss_mb[half:]) - max(rss_mb[1:half])  # the second half's peak over the first half's
    print(f"\nsoak ({'default' if not settings else 'sessions capped at ' + settings['PREFIXWISE_MAX_SESSIONS']}): {platform.machine()} {os.cpu_count()} CPUs, Python {platform.python_version()}; "
          f"{ROUNDS} rounds of {AGENTS} agents x {per_round // AGENTS} turns = {sent} turns, {AGENTS * ROUNDS} sessions, "
          f"over {EDGES} edges in {elapsed:.1f} s ({sent / elapsed:.0f} rows/s end to end; the collector used {cpu:.1f} CPU s, "
          f"{1000 * cpu / sent:.2f} ms a row); collector RSS "
          f"{rss_start:.1f} MB at start, {rss_mb[0]:.1f} MB after warm-up, {rss_mb[-1]:.1f} MB at the end "
          f"(growth {growth:.1f} MB, peak {rss_peak:.1f} MB, second half's peak {late:+.1f} MB over the first's); "
          "after each round: "
          + " ".join(f"{m:.1f}" for m in rss_mb[1:]) + f" MB; causes {dict(causes)}")
    if not settings:  # every session's state is kept: memory grows with the sessions held, within a bound
        assert growth < RSS_GROWTH_BOUND_MB
    else:  # only the latest 16 sessions are kept: memory stops growing (no leak beyond the state kept)
        assert late < RSS_PLATEAU_BOUND_MB
