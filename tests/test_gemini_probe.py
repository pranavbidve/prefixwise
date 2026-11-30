"""The Gemini cache probe (experiments/gemini/probe.py) against a local fake Gemini API.

The fake caches like the probe expects a provider might: the cached prefix is systemInstruction, then tools,
then contents; a read is the longest prefix shared with an earlier request of the same model, rounded down
to 256-token blocks, and nothing under 512 tokens is read (one word is one token). It leaves
cachedContentTokenCount out when nothing is read, as Gemini does, refuses systemInstruction on /v1, answers the
first growth call with a 429, and refuses explicit caching for one model.
"""

import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "gemini"))

import probe  # noqa: E402

KEY = "AIzaFAKE-test-key-0123456789abcdef"
BLOCK, MINIMUM = 256, 512
MODELS = ("fake-flash", "fake-noexplicit")


def words_of(obj):
    return " ".join(probe.strings(obj)).split()


class Fake:
    def __init__(self):
        self.seen = {}        # model: earlier token lists
        self.caches = {}      # cachedContents name: (model, tokens)
        self.paths, self.bad_auth, self.throttled = [], 0, False
        self.lock = threading.Lock()

    def tokens(self, body):
        t = []
        if "systemInstruction" in body:
            t += ["<sys>"] + words_of(body["systemInstruction"])
        if "tools" in body:
            t += ["<tools>"] + words_of(body["tools"])
        for c in body.get("contents", []):
            t += [f"<{c.get('role')}>"] + words_of(c["parts"])
        for m in body.get("messages", []):
            t += [f"<{m['role']}>"] + m["content"].split()
        return t

    def read(self, model, toks):
        best = 0
        for prev in self.seen.get(model, []):
            n = 0
            for a, b in zip(prev, toks):
                if a != b:
                    break
                n += 1
            best = max(best, n)
        self.seen.setdefault(model, []).append(toks)
        best = best // BLOCK * BLOCK
        return best if best >= MINIMUM else 0


FAKE = Fake()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, status, obj, sse=None):
        raw = obj if isinstance(obj, str) else json.dumps(obj)
        self.send_response(status)
        self.send_header("content-type", "text/event-stream" if sse else "application/json")
        self.send_header("content-length", str(len(raw.encode())))
        self.end_headers()
        self.wfile.write(raw.encode())

    def authed(self):
        FAKE.paths.append(self.path)
        if "/openai/" in self.path:
            ok = self.headers.get("authorization") == "Bearer " + KEY
        else:
            ok = self.headers.get("x-goog-api-key") == KEY
        if not ok:
            FAKE.bad_auth += 1
            self.reply(401, {"error": {"code": 401, "message": "API key not valid"}})
        return ok

    def do_GET(self):
        if not self.authed():
            return
        m = re.fullmatch(r"/v1beta/models/([\w.-]+)", self.path)
        if m:
            if m.group(1) not in MODELS:
                return self.reply(404, {"error": {"code": 404, "message": "model not found"}})
            return self.reply(200, {"name": f"models/{m.group(1)}", "version": "001", "inputTokenLimit": 1048576,
                                    "supportedGenerationMethods": ["generateContent", "createCachedContent"]})
        name = self.path.removeprefix("/v1beta/")
        if name in FAKE.caches:
            return self.reply(200, {"name": name, "usageMetadata": {"totalTokenCount": len(FAKE.caches[name][1])}})
        self.reply(404, {"error": {"code": 404}})

    def do_DELETE(self):
        if not self.authed():
            return
        FAKE.caches.pop(self.path.removeprefix("/v1beta/"), None)
        self.reply(200, {})

    def do_POST(self):
        if not self.authed():
            return
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        with FAKE.lock:
            self.post(body)

    def post(self, body):
        path = self.path
        if path == "/v1beta/cachedContents":
            model = body["model"].removeprefix("models/")
            if "noexplicit" in model:
                return self.reply(400, {"error": {"code": 400, "message": "explicit caching is not supported"}})
            name = f"cachedContents/c{len(FAKE.caches)}"
            FAKE.caches[name] = (model, FAKE.tokens(body))
            return self.reply(200, {"name": name, "model": body["model"],
                                    "usageMetadata": {"totalTokenCount": len(FAKE.caches[name][1])}})
        if path == "/v1beta/openai/chat/completions":
            toks = FAKE.tokens(body)
            read = FAKE.read(body["model"], toks)
            usage = {"prompt_tokens": len(toks), "completion_tokens": 1, "total_tokens": len(toks) + 1}
            if read:
                usage["prompt_tokens_details"] = {"cached_tokens": read}
            if body.get("stream"):
                chunks = [{"choices": [{"delta": {"content": "ok"}}]}, {"choices": [], "usage": usage}]
                return self.reply(200, "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n",
                                  sse=True)
            return self.reply(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                    "usage": usage})
        m = re.fullmatch(r"/(v1|v1beta)/models/([\w.-]+):(generateContent|streamGenerateContent\?alt=sse)", path)
        if not m:
            return self.reply(404, {"error": {"code": 404}})
        api, model, verb = m.groups()
        if api == "v1" and "systemInstruction" in body:
            return self.reply(400, {"error": {"code": 400, "message": 'Unknown name "systemInstruction"'}})
        if len(words_of(body)) > 3000 and not FAKE.throttled:
            FAKE.throttled = True  # the first big call is rate-limited once
            return self.reply(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "0s"}]}})
        if body.get("cachedContent"):
            cmodel, ctoks = FAKE.caches[body["cachedContent"]]
            new = FAKE.tokens(body)
            usage = {"promptTokenCount": len(ctoks) + len(new), "cachedContentTokenCount": len(ctoks)}
        else:
            toks = FAKE.tokens(body)
            read = FAKE.read(model, toks)
            usage = {"promptTokenCount": len(toks)}
            if read:
                usage["cachedContentTokenCount"] = read
        usage.update(candidatesTokenCount=1, totalTokenCount=usage["promptTokenCount"] + 1)
        cand = {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        if verb.startswith("stream"):
            chunks = [{"candidates": [cand]}, {"candidates": [cand], "usageMetadata": usage, "modelVersion": model}]
            return self.reply(200, "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks), sse=True)
        self.reply(200, {"candidates": [cand], "usageMetadata": usage, "modelVersion": model, "responseId": "r1"})


@pytest.fixture()
def server():
    global FAKE
    FAKE = Fake()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def run(base, out, *extra):
    return probe.main(["--quick", "--yes", "--base", base, "--out-dir", str(out), "--pause", "0", "--gap-scale", "0",
                       "--max-wait", "0", "--models", ",".join(MODELS) + ",fake-missing", *extra])


def test_without_yes_nothing_is_sent(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert probe.main(["--quick", "--base", server, "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Nothing sent" in out and "prompt tokens (est.)" in out and "USD" in out
    assert FAKE.paths == [] and list(tmp_path.iterdir()) == []


def test_quick_run_against_the_fake(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert run(server, tmp_path) == 0
    printed = capsys.readouterr()
    files = sorted(tmp_path.iterdir())
    assert [f.suffix for f in files] == [".json", ".md"]

    # The key is never in a URL, a file or the output.
    assert FAKE.bad_auth == 0 and all("key=" not in p and KEY not in p for p in FAKE.paths)
    for f in files:
        assert KEY not in f.read_text()
    assert KEY not in printed.out and KEY not in printed.err

    rec = json.loads(files[0].read_text())
    assert {"probe", "mode", "started", "finished", "models", "base", "args", "prices_usd_per_1m", "estimate",
            "preflight", "experiments", "summary", "cost"} <= set(rec)
    assert rec["mode"] == "quick" and rec["args"]["idle_gaps_s"] == [60]
    assert rec["preflight"]["fake-missing"]["available"] is False
    status = {(e["model"], e["experiment"]): e["status"] for e in rec["experiments"]}
    for m in MODELS:
        for name in probe.EXPERIMENTS:
            if (m, name) != ("fake-noexplicit", "explicit"):
                assert status[(m, name)] in ("ok", "partial"), (m, name, status[(m, name)])
    # One failed experiment is recorded, and the ones after it still ran.
    assert status[("fake-noexplicit", "explicit")] == "failed"
    assert status[("fake-noexplicit", "openai")] == "ok"
    assert all(status[("fake-missing", n)] == "skipped" for n in probe.EXPERIMENTS)

    calls = [c for e in rec["experiments"] for c in e["calls"]]
    for c in calls:
        assert {"seq", "model", "experiment", "label", "api", "method", "path", "request", "status"} <= set(c)
        if c["method"] == "POST" and c["status"] == 200 and "cachedContents" not in c["path"]:
            assert c["usage"] and ("promptTokenCount" in c["usage"] or "prompt_tokens" in c["usage"])
    assert any(c["retries"] == 1 and c["retry_statuses"] == [429] for c in calls)
    # Raw usage is kept as sent: no read means no cachedContentTokenCount, not a 0.
    first = next(c for c in calls if c["experiment"] == "growth" and c["label"] == "turn 1")
    assert "cachedContentTokenCount" not in first["usage"]
    assert first["request"]["systemInstruction"]["head"].startswith("[probe ")

    s = rec["summary"]["fake-flash"]
    assert s["order"]["order"] == "systemInstruction, tools, contents"
    assert "blocks of about 256" in s["growth"]["rounding"]
    assert s["stream"]["same as not streamed"] == "yes, turn for turn"
    assert s["explicit"]["promptTokenCount includes the cache"] == "yes"
    assert s["openai"]["reports prompt_tokens_details.cached_tokens"] is True
    assert s["short"]["repeats that read nothing"] == 0 and s["short"]["of"] == probe.SHORT_REPEATS - 1
    assert s["minimum"]["smallest prompt that read (any experiment)"]["prompt"] >= MINIMUM
    assert [r["label"] for r in s["v1"]][:2] == ["v1 1", "v1 contents only 1"]
    assert s["idle"][-1]["read"] > 0
    assert not FAKE.caches  # the explicit cache was deleted


def test_quick_plan_matches_the_readme():
    readme = (ROOT / "experiments" / "gemini" / "README.md").read_text()
    table = readme.split("<!-- quick-plan -->")[1].split("<!-- /quick-plan -->")[0]
    rows = {m[0]: (int(m[1]), int(m[2].replace(",", ""))) for m in
            re.findall(r"^\| `(\w+)` \| (\d+)[^|]*\| ~?([\d,]+)", table, re.M)}
    per, n, _ = probe.plan("quick", ["gemini-3.8-flash"])
    got = per["gemini-3.8-flash"]
    assert set(rows) == set(got)
    for name, (requests, tokens) in rows.items():
        assert requests == got[name]["requests"], name
        assert abs(tokens - got[name]["prompt_tokens"]) <= max(100, 0.05 * got[name]["prompt_tokens"]), name
    total = re.search(r"quick run sends (\d+) requests and about ([\d,]+)k prompt tokens per model", readme)
    assert total and int(total[1]) == n
    assert abs(int(total[2].replace(",", "")) * 1000 - sum(e["prompt_tokens"] for e in got.values())) < 5000
    assert probe.IDLE_GAPS == {"quick": (60,), "full": (60, 180, 300, 600, 1200)}
    assert "1, 3, 5, 10 and 20 minutes" in readme

    # The cost table's rows for the default models are the probe's own totals.
    for mode in ("quick", "full"):
        row = re.search(rf"^\| `{mode}`, the (\w+) default models \| (\d+) \| ~([\d,]+)k \| \$([\d.]+) \|", readme, re.M)
        assert row, mode
        per, n, _ = probe.plan(mode, list(probe.DEFAULT_MODELS))
        assert row[1] == {2: "two", 3: "three", 4: "four"}[len(probe.DEFAULT_MODELS)]
        assert int(row[2]) == n, mode
        tokens = sum(e["prompt_tokens"] for m in per.values() for e in m.values())
        assert abs(int(row[3].replace(",", "")) * 1000 - tokens) < 1000, mode
        usd = sum(sum(e["prompt_tokens"] for e in m.values()) / 1e6 * probe.PRICES[name][0]
                  + sum(e["billed"] for e in m.values()) * probe.MAX_OUTPUT / 1e6 * probe.PRICES[name][2]
                  for name, m in per.items())
        assert abs(float(row[4]) - usd) < 0.006, mode


def test_block_guess():
    assert probe.block_guess([(4075, 6840), (4072, 7564), (8170, 10000)]).endswith("blocks of about 4096 tokens")
    assert probe.block_guess([(5000, 5010), (6100, 6105)]).startswith("each read is the whole previous prompt")
    assert probe.block_guess([]) == "no reads"
