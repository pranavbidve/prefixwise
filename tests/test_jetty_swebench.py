"""experiments/jetty with SWE-bench Verified tasks (arms S and SO), without Jetty or Docker.

The grader's verdicts are checked on real logs: SWE-bench's own eval script, run in SWE-bench's public image
for each task, once with the task's real fix applied (gold) and once with nothing changed (none). For both
logs of both tasks, swebench 4.1.0's own grader (get_logs_eval, get_eval_tests_report, get_resolution_status)
gave the verdict asserted here: gold RESOLVED_FULL, none RESOLVED_NO, with the counts below.
"""

import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from test_jetty_benchmark import KIT, _load, _never, rb, run_main

SWE = KIT / "swebench"
FIXTURES = Path(__file__).parent / "fixtures" / "swebench"
grade = _load("jetty_swebench_grade", SWE / "grade.py")
INSTANCES = ("sympy__sympy-14248", "pytest-dev__pytest-7490")
SHA = "0123456789abcdef0123456789abcdef01234567"


def _log(iid: str, which: str) -> str:
    return gzip.decompress((FIXTURES / f"{iid}.{which}.log.gz").read_bytes()).decode()


# -- the tasks ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("iid", INSTANCES)
def test_each_task_is_frozen_with_what_a_run_needs(iid):
    inst = rb.load_instance(iid)
    assert inst["instance_id"] == iid and inst["repo"] in grade.PARSERS and inst["FAIL_TO_PASS"]
    assert re.fullmatch(r"docker\.io/swebench/sweb\.eval\.x86_64\.[\w.-]+@sha256:[0-9a-f]{64}", inst["image"])
    assert iid.replace("__", "_1776_") in inst["image"]
    script = inst["eval_script"]  # SWE-bench's own: resets the test files, applies the hidden test patch, runs
    assert inst["base_commit"] in script and "conda activate testbed" in script
    assert ": '>>>>> Start Test Output'" in script and ": '>>>>> End Test Output'" in script
    assert "swebench 4.1.0" in inst["source"]
    with pytest.raises(SystemExit):
        rb.load_instance("not-an-instance")
    with pytest.raises(SystemExit, match="make_instances.py adds one"):
        rb.load_instance("psf__requests-1")


# -- the grader ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("iid,f2p,p2p", [("sympy__sympy-14248", 2, 433), ("pytest-dev__pytest-7490", 2, 78)])
def test_the_grader_agrees_with_swebench_on_real_logs(iid, f2p, p2p):
    inst = grade.load_instance(iid)
    gold_log = _log(iid, "gold")
    gold = grade.grade(inst, gold_log)
    assert gold["status"] == "RESOLVED_FULL" and gold["log_ok"]
    assert gold["FAIL_TO_PASS"] == {"passed": f2p, "failed": 0, "total": f2p, "failing": []}
    assert gold["PASS_TO_PASS"] == {"passed": p2p, "failed": 0, "total": p2p, "failing": []}
    none = grade.grade(inst, _log(iid, "none"))
    assert none["status"] == "RESOLVED_NO" and none["FAIL_TO_PASS"]["passed"] == 0
    assert none["PASS_TO_PASS"]["passed"] == p2p and none["FAIL_TO_PASS"]["failing"] == inst["FAIL_TO_PASS"]
    # the logs are as `grade.py --run` writes them, stdout and stderr interleaved: the test results sit
    # between SWE-bench's markers (its Docker path), not only somewhere in the whole log (its fallback)
    between = gold_log.split(grade.START_TEST_OUTPUT)[1].split(grade.END_TEST_OUTPUT)[0]
    assert len(grade.PARSERS[inst["repo"]](between)) >= f2p + p2p


def test_the_grader_follows_swebenchs_rules():
    inst = {"instance_id": "x__y-1", "repo": "pytest-dev/pytest", "FAIL_TO_PASS": ["t.py::a", "t.py::b"],
            "PASS_TO_PASS": ["t.py::c"]}
    wrap = lambda body: f"+ : '>>>>> Start Test Output'\n{body}\n+ : '>>>>> End Test Output'\n"
    assert grade.grade(inst, wrap("PASSED t.py::a\nXFAIL t.py::b\nPASSED t.py::c"))["status"] == "RESOLVED_FULL"
    assert grade.grade(inst, wrap("PASSED t.py::a\nFAILED t.py::b - boom\nPASSED t.py::c"))["status"] == \
        "RESOLVED_PARTIAL"
    assert grade.grade(inst, wrap("PASSED t.py::a\nPASSED t.py::b\nERROR t.py::c"))["status"] == "RESOLVED_NO"
    assert grade.grade(inst, wrap("PASSED t.py::a\nPASSED t.py::b"))["status"] == "RESOLVED_NO"  # c missing: failed
    # a test that neither passed nor failed (SKIPPED) counts for neither, as in SWE-bench's report
    skipped = grade.grade(inst, wrap("PASSED t.py::a\nPASSED t.py::b\nSKIPPED t.py::c"))
    assert skipped["status"] == "RESOLVED_FULL" and skipped["PASS_TO_PASS"] == {"passed": 0, "failed": 0, "total": 1,
                                                                                "failing": []}
    # a harness error marker, or no test-output markers: no verdict, so not resolved
    bad = grade.grade(inst, ">>>>> Patch Apply Failed\n" + wrap("PASSED t.py::a\nPASSED t.py::b\nPASSED t.py::c"))
    assert bad == {**bad, "status": "RESOLVED_NO", "log_ok": False}
    assert grade.grade(inst, "PASSED t.py::a\nPASSED t.py::b\nPASSED t.py::c")["log_ok"] is False


def _instance_file(tmp_path, script: str) -> Path:
    p = tmp_path / "x__y-1.json"
    p.write_text(json.dumps({"instance_id": "x__y-1", "repo": "pytest-dev/pytest", "FAIL_TO_PASS": ["t.py::a"],
                             "PASS_TO_PASS": [], "eval_script": script}))
    return p


def test_run_mode_runs_the_eval_script_and_exits_by_the_verdict(tmp_path):
    ok = _instance_file(tmp_path, "echo \": '>>>>> Start Test Output'\" >&2; echo 'PASSED t.py::a'; "
                                  "echo \": '>>>>> End Test Output'\" >&2")
    r = subprocess.run([sys.executable, str(SWE / "grade.py"), "--instance", str(ok), "--run", "--log-out",
                        str(tmp_path / "logs" / "eval.log")], capture_output=True, text=True, timeout=60, check=False)
    lines = r.stdout.strip().splitlines()
    assert r.returncode == 0 and lines[-1] == "RESOLVED_FULL: FAIL_TO_PASS 1/1, PASS_TO_PASS 0/0"
    assert json.loads(lines[-2].removeprefix("SWEBENCH_RESULT "))["status"] == "RESOLVED_FULL"
    assert "PASSED t.py::a" in (tmp_path / "logs" / "eval.log").read_text()  # stdout and stderr, together
    slow = _instance_file(tmp_path, "sleep 30")
    r = subprocess.run([sys.executable, str(SWE / "grade.py"), "--instance", str(slow), "--run", "--timeout", "1"],
                       capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 1 and "(no test output: the eval script did not run to the end)" in r.stdout


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True, text=True)


def test_with_a_patch_the_base_commit_plus_the_patch_is_graded_not_the_sandbox(tmp_path):
    repo = tmp_path / "testbed"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "lib.py").write_text("VALUE = 1\n")
    (repo / ".gitignore").write_text("build/\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    # the eval script: PASSED when lib.py says 2 and new.py exists, whatever else is in the tree
    script = (f"cd {repo}; echo \": '>>>>> Start Test Output'\"; "
              "if grep -q 'VALUE = 2' lib.py && test -f new.py && ! test -f junk.py; then echo 'PASSED t.py::a';"
              " else echo 'FAILED t.py::a'; fi; echo \": '>>>>> End Test Output'\"")
    inst = tmp_path / "x__y-1.json"
    inst.write_text(json.dumps({"instance_id": "x__y-1", "repo": "pytest-dev/pytest", "base_commit": base,
                                "FAIL_TO_PASS": ["t.py::a"], "PASS_TO_PASS": [], "eval_script": script}))
    # the agent's patch, against the base, with a new file and a binary one: as Step 6 writes it
    (repo / "lib.py").write_text("VALUE = 2\n")
    (repo / "new.py").write_text("X = 1\n")
    (repo / "plot.png").write_bytes(bytes(range(256)) * 4)
    _git(repo, "add", "-A")
    patch = tmp_path / "model.patch"
    patch.write_bytes(subprocess.run(["git", "-C", str(repo), "diff", "--cached", "--binary", base],
                                     capture_output=True, check=True).stdout)
    # then the agent commits, leaves junk, and an ignored build output stays
    _git(repo, "commit", "-qm", "wip")
    (repo / "junk.py").write_text("junk\n")
    (repo / "build").mkdir()
    (repo / "build" / "out.txt").write_text("kept\n")
    grade_py = [sys.executable, str(SWE / "grade.py"), "--instance", str(inst), "--run", "--testbed", str(repo)]
    r = subprocess.run(grade_py + ["--patch", str(patch)], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo / "build" / "out.txt").exists() and not (repo / "junk.py").exists()
    assert (repo / "plot.png").read_bytes() == bytes(range(256)) * 4
    # no patch (or an empty one): the base commit alone
    empty = tmp_path / "empty.patch"
    empty.write_text("")
    r = subprocess.run(grade_py + ["--patch", str(empty)], capture_output=True, text=True, timeout=60, check=False)
    last = r.stdout.strip().splitlines()[-1]
    assert r.returncode == 1 and last.startswith("RESOLVED_NO: FAIL_TO_PASS 0/1")
    assert last.endswith("(no model.patch: the base commit was graded)")
    # a patch that does not apply: not resolved, and the reason
    bad = tmp_path / "bad.patch"
    bad.write_text("--- a/nope.py\n+++ b/nope.py\n@@ -1 +1 @@\n-a\n+b\n")
    r = subprocess.run(grade_py + ["--patch", str(bad)], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 1 and "(the patch did not apply:" in r.stdout


# -- the runbook and the runner ----------------------------------------------------------------------------

def test_an_issue_jetty_would_template_is_refused():
    inst = {**rb.load_instance("sympy__sympy-14248"), "problem_statement": "use {{ var }} in a template"}
    with pytest.raises(SystemExit, match="template substitution"):
        rb.swebench_runbook(inst)


@pytest.mark.parametrize("iid", INSTANCES)
def test_the_runbook_quotes_the_issue_as_text_and_names_the_hidden_grader(iid):
    inst = rb.load_instance(iid)
    text = rb.swebench_runbook(inst)
    assert len(text.encode()) < 100_000  # Jetty: ~120 KB after substitution
    assert not re.search(r"__(INSTANCE_ID|REPO|PROBLEM_STATEMENT)__", text)
    fm = rb.frontmatter(text)
    assert fm["timeout_sec"] == 1800 and fm["code_checks_timeout_sec"] == 900 and fm["agent"] == "claude-code"
    issue = text.split("## The issue\n", 1)[1].split("\n---\n", 1)[0]
    body = [x for x in issue.splitlines()[2:] if x.strip()]
    assert body and all(x.startswith("    ") for x in body)  # an indented block: its headings and fences are text
    assert inst["problem_statement"].splitlines()[0].strip() in issue
    headings = [x for x in text.splitlines() if x.startswith("## ")]
    assert headings[:5] == ["## Objective", "## REQUIRED OUTPUT FILES (MANDATORY)", "## Parameters",
                            "## Dependencies", "## The issue"] and headings[-1].startswith("## Step 10")
    check = re.search(r"### tests-pass .*?\n```bash\n(.*?)\n```", text, re.DOTALL).group(1)
    assert check == ("cd {{checks_dir}}/swe/experiments/jetty/swebench\n"
                     f"python3 grade.py --instance instances/{iid}.json --run --patch {{{{results_dir}}}}/model.patch")
    assert f"git add -A && git diff --cached --binary {inst['base_commit']} > {{{{results_dir}}}}/model.patch" in text
    # nothing the agent reads holds the hidden tests
    for test in inst["FAIL_TO_PASS"]:
        assert test not in text


def _put_body(out: str) -> dict:
    block = re.search(r"(?m)^PUT \S+\n  Authorization: [^\n]*\n  Content-Type: application/json\n((?:  .*\n)+)", out)
    return json.loads("\n".join(x[2:] for x in block.group(1).splitlines()))


def test_deploy_makes_a_task_per_instance_with_its_checks_pinned_to_a_commit(tmp_path, monkeypatch):
    argv = ["deploy", "--workspace", "ws", "--swebench", "sympy__sympy-14248", "--dry-run"]
    code, _, err = run_main(argv, _never, tmp_path, monkeypatch)
    assert code == 2 and "--swebench needs --checks-ref" in err
    code, _, err = run_main(argv + ["--checks-ref", "main"], _never, tmp_path, monkeypatch)
    assert code == 2  # a branch moves: only a full commit
    code, out, err = run_main(argv + ["--checks-ref", SHA], _never, tmp_path, monkeypatch)
    assert code == 0, err
    assert "Refusing" not in err  # a dry run does not read GitHub
    assert "PUT https://flows-api.jetty.io/api/v1/tasks/ws/prefixwise-swe-sympy-sympy-14248\n" in out
    wf = _put_body(out)["workflow"]
    assert wf["init_params"]["code_checks"] == {"sources": [{"name": "swe", "type": "git", "url":
                                                             "https://github.com/tejachavali/prefixwise", "ref": SHA}],
                                                "timeout_sec": 900}
    assert wf["init_params"]["instruction"] == rb.swebench_runbook(rb.load_instance("sympy__sympy-14248"))
    assert wf["step_configs"]["run"]["timeout_sec"] == 1800
    # a real deploy first checks that the commit holds the instance file the runbook was made from
    real = [a for a in argv if a != "--dry-run"] + ["--checks-ref", SHA]
    seen = []
    monkeypatch.setattr(rb, "checks_file", lambda ref, rel: seen.append((ref, rel)))
    code, _, err = run_main(real, _never, tmp_path, monkeypatch)
    assert code == 2 and "missing or differs from the local one" in err
    assert seen == [(SHA, "instances/sympy__sympy-14248.json")]
    # the instance file matches but the grader at that commit is another one: refused too
    local = {rel: (rb.SWEBENCH / rel).read_bytes() for rel in ("instances/sympy__sympy-14248.json", "grade.py")}
    monkeypatch.setattr(rb, "checks_file", lambda ref, rel: local[rel] if rel != "grade.py" else b"old grader")
    code, _, err = run_main(real, _never, tmp_path, monkeypatch)
    assert code == 2 and "swebench/grade.py at" in err
    with pytest.raises(SystemExit, match="--swebench takes no --agent"):
        run_main(argv + ["--checks-ref", SHA, "--agent", "codex"], _never, tmp_path, monkeypatch)


def _dry_run_bodies(out: str) -> dict:
    found = {}
    for arm, block in re.findall(r"(?m)^# (\w+) #\d+\n\nPOST \S+/api/v1/run/\S+\n  Authorization: [^\n]*\n"
                                 r"  Content-Type: application/json\n((?:  .*\n)+)", out):
        found[arm] = json.loads("\n".join(x[2:] for x in block.splitlines()))["init_params"]
    return found


def test_run_sends_claude_code_on_swebenchs_image_and_opencode_on_ours(tmp_path, monkeypatch):
    image = "ghcr.io/me/prefixwise-jetty-swebench:sympy__sympy-14248-0.13.0-1"
    argv = ["run", "--workspace", "ws", "--plan", "swebench", "--swebench", "sympy__sympy-14248", "--dry-run"]
    code, out, err = run_main(argv + ["--image", image], _never, tmp_path, monkeypatch)
    assert code == 0, err
    assert out.count("POST https://flows-api.jetty.io/api/v1/run/ws/prefixwise-swe-sympy-sympy-14248\n") == 2
    assert "prefixwise-tools.zip" in out and "would refuse" not in out
    bodies = _dry_run_bodies(out)
    inst = rb.load_instance("sympy__sympy-14248")
    assert bodies["S"] == {"snapshot": "", "image": inst["image"], "file_paths": ["<storage path from the upload>"]}
    assert bodies["SO"]["image"] == image and bodies["SO"]["agent"] == "opencode"
    assert bodies["SO"]["agent_env"] == {"PREFIXWISE_MODE": "observe"} and bodies["SO"]["snapshot"] == ""
    # without --image, SO's image is a placeholder: a real run refuses, S alone is fine
    code, out, _ = run_main(argv, _never, tmp_path, monkeypatch)
    assert code == 0 and "a real run would refuse" in out
    code, out, _ = run_main(argv + ["--arms", "S", "--max-runs", "1"], _never, tmp_path, monkeypatch)
    assert code == 0 and "would refuse" not in out
    # SO's image is built for one task: another task's image is refused
    code, _, err = run_main(argv + ["--image", "ghcr.io/me/prefixwise-jetty-swebench:pytest-dev__pytest-7490-0.13.0-1"],
                            _never, tmp_path, monkeypatch)
    assert code == 2 and "is not the one built for sympy__sympy-14248" in err
    # the tag names the task and a digest pins the contents: accepted, as the workflow's summary prints it
    pinned = image + "@sha256:" + "a" * 64
    code, out, err = run_main(argv + ["--image", pinned], _never, tmp_path, monkeypatch)
    assert code == 0, err
    assert _dry_run_bodies(out)["SO"]["image"] == pinned
    code, _, err = run_main(argv + ["--image", "ghcr.io/me/prefixwise-jetty-swebench@sha256:" + "a" * 64], _never,
                            tmp_path, monkeypatch)
    assert code == 2 and "is not the one built for" in err  # a bare digest does not say which task
    # SWE-bench arms need --swebench, and --swebench takes only SWE-bench arms
    code, _, err = run_main(argv + ["--arms", "A,S"], _never, tmp_path, monkeypatch)
    assert code == 2 and "are not SWE-bench arms" in err
    code, _, err = run_main(["run", "--workspace", "ws", "--arms", "S", "--dry-run"], _never, tmp_path, monkeypatch)
    assert code == 2 and "pass --swebench" in err


def test_the_attachment_for_a_swebench_task_is_the_collector_alone():
    import io
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(rb.build_zip(with_project=False))).namelist()
    assert names == ["tools/pw_collect.py"]
    assert rb.build_zip(with_project=False) == rb.build_zip(with_project=False)  # byte-identical


def test_the_opencode_image_and_its_workflows():
    df = (KIT / "image" / "Dockerfile.swebench").read_text()
    assert "FROM ${BASE}" in df and 'npm install -g "opencode-ai@${OPENCODE_VERSION}"' in df
    assert "ARG OPENCODE_VERSION=1.19.6" in df and "nodejs.org/dist/v${NODE_VERSION}" in df
    assert "COPY opencode-wrapper.sh /opt/prefixwise/bin/opencode" in df and 'ENV PATH="/opt/prefixwise/bin:' in df
    wf = (KIT.parents[1] / ".github" / "workflows" / "jetty-image.yml").read_text()
    assert "swebench_instance:" in wf and "prefixwise-jetty-swebench:$INSTANCE-$TAG" in wf
    delete = (KIT.parents[1] / ".github" / "workflows" / "jetty-image-delete.yml").read_text()
    assert '[ "$PACKAGE" = "$CONFIRM" ]' in delete and "prefixwise-jetty-swebench" in delete
    for line in (wf + delete).splitlines():  # expressions only as env values, never pasted into a script
        if "${{" in line:
            assert re.match(r"^\s+[A-Z_]+: \$\{\{ [A-Za-z_.]+ \}\}$", line), line


def _delete_step() -> str:
    import yaml
    wf = yaml.safe_load((KIT.parents[1] / ".github" / "workflows" / "jetty-image-delete.yml").read_text())
    return next(st["run"] for st in wf["jobs"]["delete"]["steps"] if st.get("name") == "Delete")


@pytest.mark.parametrize("states,versions_ok,code,summary", [
    # (what GET answers before the delete, what DELETE answers, what GET answers after; "none": no answer at
    # all, as on a network error), whether the versions listing works: exit code, summary
    (("200", "204", "404"), True, 0, "Deleted package `ghcr.io/me/prefixwise-jetty-swebench` (tags: a-1 b-1)."),
    (("200", "204", "404"), False, 0, "Deleted package `ghcr.io/me/prefixwise-jetty-swebench` (tags: unknown)."),
    (("404", None, None), True, 0, "No package `prefixwise-jetty-swebench` (already deleted)."),
    (("403", None, None), True, 1, "Reading the package answered HTTP 403: nothing deleted."),
    (("none", None, None), True, 1, "Reading the package answered HTTP none: nothing deleted."),
    (("200", "403", "200"), True, 1, "GitHub did not delete `ghcr.io/me/prefixwise-jetty-swebench`"),
    (("200", "204", "200"), True, 1, "(HTTP 204), but the package still reads HTTP 200."),
])
def test_the_delete_workflow_reports_only_what_github_confirms(tmp_path, states, versions_ok, code, summary):
    pytest.importorskip("yaml")
    calls = tmp_path / "calls"
    # a stand-in for gh: GET and DELETE answer with HTTP status lines (with -i), as many lines as a real
    # response, and a non-zero exit for a 4xx, as gh does
    before, deleted, after = states
    # the versions listing: two tags, or an HTTP error, whose body gh prints even with --jq
    listing = "echo a-1; echo b-1; exit 0" if versions_ok else "echo '{\"message\": \"x\"}'; exit 1"
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(f"""#!/usr/bin/env bash
echo "$*" >> {calls}
case "$*" in
  "api /users/me --jq .type") echo User; exit 0 ;;
  *"versions?per_page=100"*) {listing} ;;
esac
if [[ "$*" == *"-X DELETE"* ]]; then s={deleted or "500"}; touch {tmp_path}/gone
elif [ -e {tmp_path}/gone ]; then s={after or "500"}; else s={before}; fi
[ "$s" = none ] && exit 1
echo "HTTP/2.0 $s Whatever"; for i in $(seq 1 3000); do echo "header-$i: x"; done
[ "$s" -lt 400 ]
""")
    gh.chmod(0o755)
    out = tmp_path / "summary.md"
    env = {"PATH": f"{gh.parent}:/usr/bin:/bin", "PACKAGE": "prefixwise-jetty-swebench",
           "CONFIRM": "prefixwise-jetty-swebench", "OWNER": "me", "GITHUB_STEP_SUMMARY": str(out)}
    r = subprocess.run(["bash", "-e", "-c", _delete_step()], env=env, capture_output=True, text=True, timeout=60,
                       check=False)
    assert r.returncode == code, r.stdout + r.stderr
    assert summary in out.read_text()
    assert ("-X DELETE" in calls.read_text()) == (before == "200")
    assert ("Deleted package" in out.read_text()) == (code == 0 and before == "200")
