"""The Gemini cache probe (experiments/gemini/probe.py) against a local fake Gemini API.

The fake caches as the probe expects a provider might. A word is a token, plus one more every fifth word (about
the 1.2 tokens a word the probe assumes). The cached prefix is systemInstruction, then tools, then contents.
- `fake-flash` reads the longest prefix shared with an earlier request, rounded down to 256-token blocks.
- `fake-g4` follows Google's documented Gemini 4 rule: when the whole previous request is a prefix, a request
  that adds 2,050 tokens or more reads all of it, and a smaller one reads all but its last 2,050 tokens. It
  refuses explicit caching with a 403 SERVICE_DISABLED body, which names a GCP project number five times.
- `fake-g4b` applies the same rule, then rounds the read down to 4,096-token blocks.
- `fake-nomulti` refuses any request with a model turn in it.
Nothing under 512 tokens is read. cachedContentTokenCount is left out when nothing is read, as Gemini does.
`/v1` refuses systemInstruction with an error that echoes the key it was sent. The first big call is answered
with a 429. `gemini-3.7-flash` is served with `modelVersion` "gemini-3.8-flash".
"""

import json
import random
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
MODELS = ("fake-flash", "fake-g4", "fake-g4b", "fake-nomulti")
SERVED = {"gemini-3.7-flash": "gemini-3.8-flash"}


def service_disabled(project):
    """A 403 SERVICE_DISABLED body, reconstructed from the shape Google's APIs return."""
    url = f"https://console.developers.google.com/apis/api/generativelanguage.googleapis.com/overview?project={project}"
    msg = (f"Generative Language API has not been used in project {project} before or it is disabled. Enable it by "
           f"visiting {url} then retry. If you enabled this API recently, wait a few minutes for the action to "
           "propagate to our systems and retry.")
    return {"error": {"code": 403, "message": msg, "status": "PERMISSION_DENIED", "details": [
        {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "SERVICE_DISABLED", "domain": "googleapis.com",
         "metadata": {"consumer": f"projects/{project}", "service": "generativelanguage.googleapis.com",
                      "activationUrl": url, "containerInfo": project, "serviceTitle": "Generative Language API"}},
        {"@type": "type.googleapis.com/google.rpc.LocalizedMessage", "locale": "en-US", "message": msg},
        {"@type": "type.googleapis.com/google.rpc.Help",
         "links": [{"description": "Google developers console API activation", "url": url}]}]}}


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
            if model.endswith("g4b"):
                read = max(read, 0) // 4096 * 4096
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
                return self.reply(403, service_disabled(PROJECT))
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
    for m in ("fake-flash", "fake-g4", "fake-g4b"):
        for name in per_model:
            if (m, name) not in (("fake-g4", "explicit"), ("fake-g4b", "explicit")):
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
    flash = s["read pattern (growth, stream, bigstep, short, idle)"]
    assert flash["pattern"] == "blocks" and flash["block"] == 256 and not flash["outliers"]
    assert s["growth"]["reads"].startswith("against the pooled fit (blocks, blocks 256)")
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
    assert g["pattern"] == "fixed tail" and g["tail"] == G4_STEP and not g["outliers"]
    lo, hi = g["threshold between"]
    assert lo < G4_STEP <= hi
    big = rec["summary"]["fake-g4"]["bigstep"]["reads"]
    assert ": tail" in big and ": whole" in big and "outlier" not in big
    # The same rule with 4,096-token blocks after it: bigstep's placement keeps the tail visible.
    gb = rec["summary"]["fake-g4b"]["read pattern (growth, stream, bigstep, short, idle)"]
    assert gb["pattern"] == "fixed tail, then blocks" and gb["block"] == 4096 and not gb["outliers"]
    assert gb["tail range"][0] <= G4_STEP <= gb["tail range"][1]
    lo, hi = gb["threshold between"]
    assert 1800 < lo < G4_STEP <= hi < 2300  # bigstep brackets it tightly even under blocks
    # Under blocks the upper side rests on the ~4.1k addition and the two aligned ~2.2k ones; exact, on four.
    assert gb["reads with the tail"] >= 2 and gb["reads whole above it"] == 3 and "threshold tentative" not in gb
    assert g["reads whole above it"] == 4 and "threshold tentative" not in g
    assert ": tail" in rec["summary"]["fake-g4b"]["bigstep"]["reads"]
    # Identical repeats alone cannot make a fit.
    assert rec["summary"]["fake-nomulti"]["read pattern (growth, stream, bigstep, short, idle)"]["pattern"] == "too few"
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


def test_the_cap_is_per_model_not_shared(server, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    cap = 20000
    assert run(server, tmp_path, "--only", "growth", "--max-prompt-tokens", str(cap),
               models=("fake-flash", "fake-g4")) == 0
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    spent, sent = {}, {}
    for e in rec["experiments"]:
        for c in e["calls"]:
            if c.get("usage"):
                spent[c["model"]] = spent.get(c["model"], 0) + (probe.prompt_tokens(c["usage"]) or 0)
            if e["experiment"] == "growth" and c.get("status") == 200:
                sent[c["model"]] = sent.get(c["model"], 0) + 1
    assert set(sent) == {"fake-flash", "fake-g4"}  # a shared cap would leave the second model nothing
    assert all(v <= cap for v in spent.values()) and sum(spent.values()) > cap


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
    kept = "promptTokenCount 123456 models/gemini-3.8-flash cachedContents/abc123456"
    assert probe.scrub(kept, KEY) == kept  # token counts and resource names are left alone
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
    steps = [{"previous prompt": p, "added": a, "read": r} for p, a, r in
             [(6000, 1100, 3951), (7100, 1100, 5048), (8200, 2600, 8200), (10800, 1800, 8752), (12600, 0, 10549),
              (14400, 2300, 14400)]]
    got = probe.fit_reads(steps)
    assert got["pattern"] == "fixed tail" and 2045 <= got["tail"] <= 2055 and got["threshold between"] == [1800, 2300]
    assert got["reads with the tail"] == 4 and got["reads whole above it"] == 2  # each side's support
    assert probe.fit_reads([])["pattern"] == "no reads"
    whole = [{"previous prompt": p, "added": 900, "read": p - 5} for p in WHOLE]
    assert probe.fit_reads(whole)["pattern"] == "whole"


def test_one_partial_read_is_an_outlier_not_a_failure():
    steps = [{"label": f"t{i}", "experiment": "growth", "previous prompt": p, "added": 1100, "read": p - 2050}
             for i, p in enumerate((6000, 7100, 8200, 9300, 10400))]
    steps += [{"label": "big", "experiment": "bigstep", "previous prompt": 9000, "added": 4100, "read": 9000}]
    steps += [{"label": "stray", "experiment": "short", "previous prompt": 12000, "added": 0, "read": 4096}]
    got = probe.fit_reads(steps)
    assert got["pattern"] == "fixed tail" and got["tail"] == 2050
    assert [o["label"] for o in got["outliers"]] == ["stray"] and got["threshold between"] == [1100, 4100]


def test_identical_repeats_under_blocks_are_not_a_tail():
    steps = [{"label": f"repeat {i}", "previous prompt": 8492, "added": 0, "read": 8192} for i in range(5)]
    got = probe.fit_reads(steps)
    assert got["pattern"] == "too few" and "all after the same previous prompt" in got["text"]


WHOLE = (5000, 7600, 10200, 12800, 15400, 18000)


def test_a_single_tail_read_is_not_a_tail():
    # One small addition read short; the larger ones read whole. One prompt cannot establish a tail.
    steps = [{"label": f"t{i}", "previous prompt": p, "added": 2600, "read": p} for i, p in enumerate(WHOLE)]
    steps += [{"label": "one", "previous prompt": 20600, "added": 900, "read": 20600 - 2050}]
    got = probe.fit_reads(steps)
    assert got["pattern"] == "whole" and [o["label"] for o in got["outliers"]] == ["one"]
    # Nor can three repeats of one prompt, beside reads that are whole.
    repeats = [{"label": f"r{i}", "previous prompt": 20600, "added": 0, "read": 20600 - 2050} for i in range(3)]
    got = probe.fit_reads(steps[:6] + repeats)
    assert got["pattern"] == "whole" and got["outliers"][0]["repeats"] == 3


def test_repeats_and_one_stray_do_not_make_a_tail():
    # The reviewer's case: growth in 4,096-token blocks with one stray read, and five short repeats of one prompt
    # that each read a block short. A tail would rest on one prompt (repeated) and one stray.
    growth = [{"label": f"turn {i + 2}", "experiment": "growth", "previous prompt": p, "added": 1085,
               "read": p // 4096 * 4096} for i, p in enumerate((6026, 7111, 8196, 9281, 10366, 11451, 12536))]
    growth[3]["read"] = 4096  # the stray: a block short after 9,281
    short = [{"label": f"repeat {i}", "experiment": "short", "previous prompt": 8296, "added": 0, "read": 4096}
             for i in range(2, 7)]
    got = probe.fit_reads(growth + short)
    assert not got["pattern"].startswith("fixed tail"), got["text"]
    assert got["pattern"] == "blocks" and got["block"] == 4096
    assert sorted(o["label"] for o in got["outliers"]) == ["repeat 2", "turn 5"]


def test_a_tail_seen_after_one_prompt_only_is_not_reported():
    # Three different small additions to one prompt all read short, and would clear the margin; but the tail they
    # show follows a single prompt, so it is not reported.
    whole = [{"label": f"w{i}", "previous prompt": p, "added": 2600, "read": p} for i, p in enumerate(WHOLE)]
    one_prompt = [{"label": f"s{a}", "previous prompt": 20600, "added": a, "read": 20600 - 2050} for a in (100, 200, 300)]
    got = probe.fit_reads(whole + one_prompt)
    assert got["pattern"] == "whole" and sorted(o["label"] for o in got["outliers"]) == ["s100", "s200", "s300"]


def test_two_strays_do_not_outvote_repeats_that_agree():
    # The reviewer's case: whole reads everywhere, but one short repeat and the idle turn read a block short.
    # Counted once, the four agreeing repeats are one read; a tail must still beat the no-tail fit by two.
    growth = [{"label": f"turn {i + 2}", "experiment": "growth", "previous prompt": p, "added": 1085, "read": p}
              for i, p in enumerate((6026, 7111, 8196, 9281, 10366, 11451, 12536))]
    short = [{"label": f"repeat {i}", "experiment": "short", "previous prompt": 8296, "added": 0, "read": 8296}
             for i in range(2, 6)]
    short.append({"label": "repeat 6", "experiment": "short", "previous prompt": 8296, "added": 0, "read": 8296 - 4096})
    idle = [{"label": "after 1 min idle", "experiment": "idle", "previous prompt": 8338, "added": 52,
             "read": 8338 - 4096}]
    got = probe.fit_reads(growth + short + idle)
    assert got["pattern"] == "whole", got["text"]
    assert sorted(o["label"] for o in got["outliers"]) == ["after 1 min idle", "repeat 6"]


def pooled_plan(mode="quick"):
    """The steps the probe's own plan gives one model's pooled fit (estimated prompts), without reads."""
    record = {"experiments": []}
    runner = probe.Runner(record, None, 0, 0, None, dry=True)
    probe.run_all(runner, ["m"], ("growth", "stream", "bigstep", "short", "idle"), mode, 7, "LOW", "low")
    steps, prev = [], {}
    for e in record["experiments"]:
        for c in e["calls"]:
            if c["method"] != "POST" or e["experiment"] == "preflight":
                continue
            p, s = c["request"]["est_prompt_tokens"], c["session"]
            if s in prev:
                steps.append({"experiment": e["experiment"], "label": c["label"], "previous prompt": prev[s],
                              "added": p - prev[s]})
            prev[s] = p
    return steps


def test_false_tails_stay_rare_under_routing_noise():
    # A plain 4,096-block model, with 20% of reads a random number of whole blocks short (routing misses), over
    # the probe's own quick plan. Seeded, so the count is fixed: 1 in 400 with the margin, 17 without it.
    plan, runs, wrong = pooled_plan(), 400, 0
    for seed in range(runs):
        rng = random.Random(seed)
        steps = []
        for x in plan:
            read = x["previous prompt"] // 4096 * 4096
            if read and rng.random() < 0.2:
                read -= 4096 * rng.randint(1, read // 4096)
            steps.append(dict(x, read=read))
        wrong += probe.fit_reads(steps)["pattern"].startswith("fixed tail")
    assert wrong <= 6, f"{wrong} false tails in {runs} runs"


def test_a_bracket_resting_on_one_read_is_tentative():
    below = [{"label": f"t{i}", "previous prompt": p, "added": 1100, "read": p - 2050}
             for i, p in enumerate((6000, 7100, 8200, 9300, 10400))]
    one_above = [{"label": "a", "previous prompt": 11500, "added": 2300, "read": 11500}]
    got = probe.fit_reads(below + one_above)
    assert got["pattern"] == "fixed tail" and got["threshold tentative"] is True
    assert "tentative: one distinct read above it" in got["text"]
    two_above = one_above + [{"label": "b", "previous prompt": 13800, "added": 2300, "read": 13800}]
    got = probe.fit_reads(below + two_above)
    assert got["threshold between"] == [1100, 2300] and "threshold tentative" not in got


def test_block_sizes_that_fit_equally_are_both_named():
    prompts = (4800, 6900, 9000, 11100, 13200, 15300)  # 700 to 1,000 above a multiple of 2,048
    steps = [{"label": str(p), "previous prompt": p, "added": 2100, "read": p // 2048 * 2048} for p in prompts]
    got = probe.fit_reads(steps)
    assert got["pattern"] == "blocks" and got["blocks that fit equally"] == [1024, 2048]
    assert "blocks of 1024 or 2048 tokens" in got["text"] and "cannot tell" in got["text"]


def test_reads_that_fit_no_rule_say_so():
    # Reads at unrelated fractions of the prompt: no block, tail or mix explains two thirds of them.
    shares = (0.37, 0.52, 0.81, 0.29, 0.66, 0.45, 0.93, 0.18)
    steps = [{"label": str(i), "previous prompt": 5000 + 1300 * i, "added": 1300, "read": round((5000 + 1300 * i) * f)}
             for i, f in enumerate(shares)]
    got = probe.fit_reads(steps)
    assert got["pattern"] == "other" and got["text"].startswith("no simple fit")
    assert len(got["outliers"]) > len(steps) / 3


def test_too_few_reads_give_no_rule():
    # The three reads of 2026-11-24 (~20 under multiples of 4,096) suggest 4,096-token blocks, but are too few.
    seen = [{"previous prompt": p, "added": a, "read": r} for p, a, r in ((6115, 725, 4075), (6840, 724, 4072),
                                                                           (9000, 1000, 8170))]
    got = probe.fit_reads(seen)
    assert got["pattern"] == "too few" and got["text"].startswith("too few reads to state a rule")
    assert got["tentative"]["pattern"] == "blocks" and got["block"] == 4096 and "fit" not in got


def test_blocks_and_a_tail_then_blocks_are_fitted():
    prompts = (4941, 6026, 7111, 8196, 9281, 10366, 11451, 12536)
    plain = [{"label": str(p), "previous prompt": p, "added": 1085, "read": p // 4096 * 4096} for p in prompts]
    got = probe.fit_reads(plain)
    assert got["pattern"] == "blocks" and got["block"] == 4096
    tailed = [{"label": str(p), "previous prompt": p, "added": 1085, "read": (p - 2050) // 4096 * 4096}
              for p in prompts]
    tailed += [{"label": "big", "previous prompt": 9043, "added": 4102, "read": 8192}]
    got = probe.fit_reads([x for x in tailed if x["read"] > 0])
    assert got["pattern"] == "fixed tail, then blocks" and got["block"] == 4096
    assert got["tail range"][0] <= 2050 <= got["tail range"][1] and got["threshold between"] == [1085, 4102]


def test_a_key_or_number_cut_by_truncation_leaves_no_fragment(tmp_path, capsys):
    class Stub:
        key = KEY

        def request(self, call):  # the print keeps 160 characters, the record 1,000: both cut through something
            body = "x" * 148 + f"project {PROJECT}"  # the number starts at 156
            return 400, body + "y" * (995 - len(body)) + KEY + "z" * 50, 0.1, []

    record = {"experiments": []}
    runner = probe.Runner(record, Stub(), 0, 0, None, out=tmp_path / "r.json", key=KEY)
    ctx = probe.Ctx("m", 7, None, None)
    exp = runner.start(ctx, "growth")
    runner.send(probe.Call("t", "POST", "/v1beta/models/m:generateContent", {"contents": []}), ctx, exp)
    runner.save()
    assert KEY[:5] not in (tmp_path / "r.json").read_text()
    assert PROJECT[:4] not in capsys.readouterr().out


def test_each_scrubbing_layer_holds_on_its_own(tmp_path, capsys, monkeypatch, server):
    # The record as saved, whatever reached it.
    runner = probe.Runner({"experiments": [], "note": f"{KEY} projects/{PROJECT}"}, None, 0, 0, None,
                          out=tmp_path / "r.json", key=KEY)
    runner.save()
    saved = (tmp_path / "r.json").read_text()
    assert KEY not in saved and PROJECT not in saved
    # Every print.
    runner.say(f"leak {KEY} project {PROJECT}")
    out = capsys.readouterr().out
    assert KEY not in out and PROJECT not in out
    # The .md summary, whatever the analysis wrote into it.
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setattr(probe, "summary_md", lambda record: f"# leak {KEY} project {PROJECT}\n")
    runs = tmp_path / "runs"
    assert run(server, runs, "--only", "rerouted", models=("fake-flash",)) == 0
    md = next(runs.glob("*.md")).read_text()
    assert KEY not in md and PROJECT not in md


def test_every_form_of_a_project_number_is_scrubbed_and_the_readme_grep_finds_them():
    body = service_disabled(PROJECT)
    raw = json.dumps(body)
    assert raw.count(PROJECT) >= 5
    assert PROJECT not in probe.scrub(raw, KEY)
    assert PROJECT not in json.dumps(probe.scrub(body, KEY))
    record = json.dumps({"error": raw})  # the run JSON holds an error body as a string, its quotes escaped
    assert PROJECT not in probe.scrub(record, KEY)
    readme = (ROOT / "experiments" / "gemini" / "README.md").read_text()
    grep = re.compile(re.search(r"grep -nEi '([^']+)' experiments/gemini/runs", readme)[1], re.IGNORECASE)
    forms = [f"project {PROJECT}", f"project={PROJECT}", f'containerInfo\\": \\"{PROJECT}', f"projects/{PROJECT}"]
    for form in forms:
        assert form in record, form
        assert grep.search(form), form
    assert not grep.search(json.dumps({"error": probe.scrub(raw, KEY)}))
    # Keys that hold a bare number, as a parsed body and as text in the record.
    keyed = {"projectNumber": PROJECT, "project_number": PROJECT, "projectId": PROJECT}
    as_text = json.dumps({"error": json.dumps(keyed)})
    for name in keyed:
        assert grep.search(f'{name}\\": \\"{PROJECT}'), name
    assert PROJECT not in json.dumps(probe.scrub(keyed, KEY)) and PROJECT not in probe.scrub(as_text, KEY)
    assert not grep.search(probe.scrub(as_text, KEY))
