"""The Gemini cache probe (experiments/gemini/probe.py) against a local fake Gemini API.

The fake caches as the probe expects a provider might. A word is a token, plus one more every fifth word (about
the 1.2 tokens a word the probe assumes). The cached prefix is systemInstruction, then tools, then contents.
- `fake-flash` reads the longest prefix shared with an earlier request, rounded down to 256-token blocks.
- `fake-g4` follows Google's documented Gemini 4 rule: when the whole previous request is a prefix, a request
  that adds 2,050 tokens or more reads all of it, and a smaller one reads all but its last 2,050 tokens. It
  refuses explicit caching, with an error body that names a GCP project number.
- `fake-nomulti` refuses any request with a model turn in it.
Nothing under 512 tokens is read. cachedContentTokenCount is left out when nothing is read, as Gemini does.
`/v1` refuses systemInstruction with an error that echoes the key it was sent. The first big call is answered
with a 429. `gemini-3.7-flash` is served with `modelVersion` "gemini-3.8-flash".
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
PROJECT = "987654321098"
BLOCK, MINIMUM, G4_STEP = 256, 512, 2050
MODELS = ("fake-flash", "fake-g4", "fake-nomulti")
SERVED = {"gemini-3.7-flash": "gemini-3.8-flash"}


def words_of(obj):
    return " ".join(probe.strings(obj)).split()


def expand(words):
    out = []
    for i, w in enumerate(words):
        out.append(w)
        if i % 5 == 4:
            out.append("+")
    return out


class Fake:
    def __init__(self):
        self.seen = {}        # model: earlier token lists
        self.caches = {}      # cachedContents name: (model, tokens)
        self.paths, self.bad_auth, self.throttled, self.fail_deletes = [], 0, False, 0
        self.lock = threading.Lock()

    def tokens(self, body):
        t = []
        if "systemInstruction" in body:
            t += ["<sys>"] + expand(words_of(body["systemInstruction"]))
        if "tools" in body:
            t += ["<tools>"] + expand(words_of(body["tools"]))
        for c in body.get("contents", []):
            t += [f"<{c.get('role')}>"] + expand(words_of(c["parts"]))
        for m in body.get("messages", []):
            t += [f"<{m['role']}>"] + expand(m["content"].split())
        return t

    def read(self, model, toks):
        best, best_prev = 0, None
        for prev in self.seen.get(model, []):
            n = 0
            for a, b in zip(prev, toks):
                if a != b:
                    break
                n += 1
            if n > best or (n == best and best_prev is not None and len(prev) < len(best_prev)):
                best, best_prev = n, prev
        self.seen.setdefault(model, []).append(toks)
        if "g4" in model:
            if best_prev is not None and best == len(best_prev):  # the whole previous request is a prefix
                read = best if len(toks) - best >= G4_STEP else best - G4_STEP
            else:
                read = best
        else:
            read = best // BLOCK * BLOCK
        return read if read >= MINIMUM else 0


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
            if m.group(1) not in MODELS and m.group(1) not in SERVED:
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
        if FAKE.fail_deletes:
            FAKE.fail_deletes -= 1
            return self.reply(500, {"error": {"code": 500, "message": "internal"}})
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
            if "g4" in model:
                return self.reply(400, {"error": {"code": 400, "message": "explicit caching is not supported",
                                                  "details": [{"metadata": {"consumer": f"projects/{PROJECT}"}}]}})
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
        if api == "v1" and "systemInstruction" in body:  # echoes the key, as no real error is known to
            return self.reply(400, {"error": {"code": 400, "message": 'Unknown name "systemInstruction" (key '
                                              f'{self.headers.get("x-goog-api-key")})'}})
        if "nomulti" in model and any(c.get("role") == "model" for c in body.get("contents", [])):
            return self.reply(400, {"error": {"code": 400, "message": "model turns are not accepted"}})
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
        version = SERVED.get(model, model)
        if verb.startswith("stream"):
            chunks = [{"candidates": [cand]}, {"candidates": [cand], "usageMetadata": usage, "modelVersion": version}]
            return self.reply(200, "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks), sse=True)
        self.reply(200, {"candidates": [cand], "usageMetadata": usage, "modelVersion": version, "responseId": "r1"})


def serve(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture()
def server():
    global FAKE
    FAKE = Fake()
    httpd, url = serve(Handler)
    yield url
    httpd.shutdown()


def run(base, out, *extra, models=MODELS + ("fake-missing",)):
    return probe.main(["--quick", "--yes", "--base", base, "--out-dir", str(out), "--pause", "0", "--gap-scale", "0",
                       "--max-wait", "0", "--models", ",".join(models), *extra])


def outputs(tmp_path, printed):
    return [f.read_text() for f in tmp_path.iterdir()] + [printed.out, printed.err]


def test_without_yes_nothing_is_sent(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert probe.main(["--quick", "--base", server, "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Nothing sent" in out and "prompt tokens (est.)" in out and "USD" in out
    assert FAKE.paths == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", ["AIzaFirst\nAIzaSecond0123456789abcdef", "AIza short", "abc", "AIza\x07" + "x" * 30])
def test_a_malformed_key_is_refused_unsent_and_unquoted(server, tmp_path, capsys, monkeypatch, bad):
    monkeypatch.setenv("GEMINI_API_KEY", bad)
    assert run(server, tmp_path) == 1
    printed = capsys.readouterr()
    assert FAKE.paths == [] and list(tmp_path.iterdir()) == []
    assert "does not look like an API key" in printed.err
    for part in [bad.strip()] + bad.strip().split():
        if len(part) >= 8:
            assert part not in printed.out + printed.err


def test_quick_run_against_the_fake(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert run(server, tmp_path) == 0
    printed = capsys.readouterr()
    files = sorted(tmp_path.iterdir())
    assert [f.suffix for f in files] == [".json", ".md"]

    # The key is never in a URL; the fake echoes it (and a project number) in error bodies, and neither reaches
    # a file or the output.
    assert FAKE.bad_auth == 0 and all("key=" not in p and KEY not in p for p in FAKE.paths)
    for text in outputs(tmp_path, printed):
        assert KEY not in text and PROJECT not in text
    rec = json.loads(files[0].read_text())
    v1 = [c for e in rec["experiments"] for c in e["calls"] if c["api"] == "v1" and c["status"] == 400]
    assert v1 and all("[REDACTED]" in c["error"] for c in v1)
    assert "[REDACTED]" in files[1].read_text() and "[REDACTED]" in printed.out

    assert {"probe", "mode", "started", "finished", "models", "base", "args", "prices_usd_per_1m", "estimate",
            "preflight", "experiments", "summary", "cost", "rerouted"} <= set(rec)
    assert rec["mode"] == "quick" and rec["args"]["idle_gaps_s"] == [60]
    assert rec["args"]["max_prompt_tokens_per_model"]["fake-flash"] > 0
    assert rec["preflight"]["fake-missing"]["available"] is False
    assert rec["preflight"]["fake-flash"]["thinking_level"] == "LOW"
    assert rec["preflight"]["fake-nomulti"]["multiturn"] is False
    status = {(e["model"], e["experiment"]): e["status"] for e in rec["experiments"]}
    per_model = [n for n in probe.EXPERIMENTS if n not in probe.PER_RUN]
    for m in ("fake-flash", "fake-g4"):
        for name in per_model:
            if (m, name) != ("fake-g4", "explicit"):
                assert status[(m, name)] in ("ok", "partial"), (m, name, status[(m, name)])
    # One failed experiment is recorded, and the ones after it still ran.
    assert status[("fake-g4", "explicit")] == "failed"
    assert status[("fake-g4", "openai")] == "ok"
    assert all(status[("fake-missing", n)] == "skipped" for n in per_model)
    # A refused two-turn preflight skips the multi-turn experiments only.
    for name in probe.MULTI_TURN:
        assert status[("fake-nomulti", name)] == "skipped"
    for name in ("order", "minimum", "short", "openai"):
        assert status[("fake-nomulti", name)] == "ok"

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
    assert first["request"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}

    s = rec["summary"]["fake-flash"]
    assert s["order"]["order"] == "systemInstruction before tools"
    assert s["order"]["contents"].startswith("not placed")
    assert "blocks of about 256" in s["growth"]["reads"]["text"]
    assert s["read pattern (growth, stream, bigstep, short, idle)"]["pattern"] == "blocks"
    assert s["stream"]["same as not streamed"] == "yes, turn for turn"
    assert s["explicit"]["promptTokenCount includes the cache"] == "yes"
    assert s["openai"]["reports prompt_tokens_details.cached_tokens"] is True
    assert s["short"]["repeats that read nothing"] == 0 and s["short"]["of"] == probe.SHORT_REPEATS - 1
    assert s["minimum"]["smallest prefix read"] >= MINIMUM
    assert [r["label"] for r in s["v1"]][:2] == ["v1 1", "v1 contents only 1"]
    assert s["idle"]["turns"][-1]["read"] > 0
    assert not FAKE.caches  # the explicit cache was deleted

    # Gemini 4's rule is recognised from what was measured: the tail, and a bracket around the threshold.
    g = rec["summary"]["fake-g4"]["read pattern (growth, stream, bigstep, short, idle)"]
    assert g["pattern"] == "fixed tail" and g["tail"] == G4_STEP
    lo, hi = g["threshold between"]
    assert lo < G4_STEP <= hi
    assert rec["summary"]["fake-g4"]["order"]["order"] == "systemInstruction before tools"
    assert rec["summary"]["fake-g4"]["minimum"]["smallest prefix read"] >= MINIMUM

    # The rerouted id is sent once, with what served it recorded.
    r = rec["rerouted"]
    assert r["requested"] == "gemini-3.7-flash" and r["modelVersion"] == "gemini-3.8-flash"
    assert r["names the serving model"] == "yes: gemini-3.8-flash" and r["usage"]["promptTokenCount"] > 0
    assert sum(1 for e in rec["experiments"] if e["experiment"] == "rerouted") == 1


def test_the_cap_stops_each_model(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    cap = 20000
    assert run(server, tmp_path, "--only", "growth,short", "--max-prompt-tokens", str(cap),
               models=("fake-flash",)) == 0
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    calls = [c for e in rec["experiments"] for c in e["calls"]]
    skipped = [c for c in calls if c.get("skipped")]
    spent = sum(probe.prompt_tokens(c["usage"]) or 0 for c in calls if c.get("usage"))
    assert skipped and spent <= cap
    assert "skipped: budget cap" in capsys.readouterr().out


def test_a_cache_the_experiment_could_not_delete_is_deleted_at_the_end(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    FAKE.fail_deletes = 5  # the in-experiment delete and its 4 retries
    assert run(server, tmp_path, "--only", "explicit", models=("fake-flash",)) == 0
    assert not FAKE.caches and "deleted leftover" in capsys.readouterr().out
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert rec["preflight"]["fake-flash"]["caches_left"] == []


def test_ctrl_c_mid_explicit_deletes_the_cache_and_exits_non_zero(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    send = probe.Runner.send

    def interrupting(self, call, ctx, exp):
        if call.label == "get cachedContents" and not self.dry:
            raise KeyboardInterrupt
        return send(self, call, ctx, exp)

    monkeypatch.setattr(probe.Runner, "send", interrupting)
    assert run(server, tmp_path, "--only", "explicit,openai", models=("fake-flash",)) == 130
    assert not FAKE.caches
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    status = {e["experiment"]: e["status"] for e in rec["experiments"]}
    assert status["explicit"] == "interrupted" and "openai" not in status and rec["interrupted"] is True


def test_a_redirect_is_not_followed_so_the_key_goes_nowhere_else():
    seen = []

    class Elsewhere(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append(dict(self.headers))
            self.send_response(200)
            self.end_headers()

    other, other_url = serve(Elsewhere)

    class Redirect(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", other_url + "/stolen")
            self.send_header("content-length", "0")
            self.end_headers()

    first, first_url = serve(Redirect)
    try:
        client = probe.Client(first_url, KEY, retries=0, max_wait=0)
        status, raw, _, _ = client.request(probe.Call("x", "GET", "/v1beta/models/m", billed=False))
        assert status == 302 and "not followed" in raw and seen == []
    finally:
        first.shutdown()
        other.shutdown()


def test_scrub_and_key_checks():
    assert probe.scrub({"a": [f"x {KEY} y"]}, KEY) == {"a": ["x [REDACTED] y"]}
    assert PROJECT not in probe.scrub(f'"consumer": "projects/{PROJECT}" and project={PROJECT}', KEY)
    assert probe.key_problem(KEY) is None
    assert probe.key_problem("AIza\nrest-of-a-long-enough-key") and probe.key_problem("x" * 10)


def test_quick_plan_matches_the_readme():
    readme = (ROOT / "experiments" / "gemini" / "README.md").read_text()
    table = readme.split("<!-- quick-plan -->")[1].split("<!-- /quick-plan -->")[0]
    rows = {m[0]: (int(m[1]), int(m[2].replace(",", ""))) for m in
            re.findall(r"^\| `(\w+)` \| (\d+)[^|]*\| ~?([\d,]+)", table, re.M)}
    per, n, _ = probe.plan("quick", ["gemini-3.8-flash"])
    got = {**per["gemini-3.8-flash"], **per[probe.REROUTED_MODEL]}
    assert set(rows) == set(got)
    for name, (requests, tokens) in rows.items():
        assert requests == got[name]["requests"], name
        assert abs(tokens - got[name]["prompt_tokens"]) <= max(100, 0.05 * got[name]["prompt_tokens"]), name
    one = per["gemini-3.8-flash"]
    total = re.search(r"quick run sends (\d+) requests and about ([\d,]+)k prompt tokens per model", readme)
    assert total and int(total[1]) == sum(e["requests"] for e in one.values())
    assert abs(int(total[2].replace(",", "")) * 1000 - sum(e["prompt_tokens"] for e in one.values())) < 5000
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


def test_read_patterns():
    assert probe.block_guess([(4075, 6840), (4072, 7564), (8170, 10000)]).endswith("blocks of about 4096 tokens")
    assert probe.block_guess([(5000, 5010), (6100, 6105)]).startswith("each read is the whole previous prompt")
    assert probe.block_guess([]) == "no reads"
    steps = [{"previous prompt": p, "added": a, "read": r} for p, a, r in
             [(6000, 1100, 3951), (7100, 1100, 5048), (8200, 2600, 8200), (10800, 1800, 8752), (12600, 0, 10549)]]
    got = probe.read_pattern(steps)
    assert got["pattern"] == "fixed tail" and 2045 <= got["tail"] <= 2055 and got["threshold between"] == [1800, 2600]
