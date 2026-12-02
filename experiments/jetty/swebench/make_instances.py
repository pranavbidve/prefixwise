#!/usr/bin/env python3
"""Freeze SWE-bench Verified tasks into experiments/jetty/swebench/instances/<instance_id>.json.

A maintainer tool, run by hand (it is not run by the benchmark or by CI):

    python3 -m venv /tmp/swe && /tmp/swe/bin/pip install "swebench==4.1.0" pyarrow
    /tmp/swe/bin/python experiments/jetty/swebench/make_instances.py --parquet verified.parquet \\
        sympy__sympy-14248 pytest-dev__pytest-7490

The parquet is SWE-bench Verified's test split
(https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified, data/test-00000-of-00001.parquet).
Each file holds what a run needs and nothing it has to fetch at run time: the issue text (all the agent
is given), the base commit, the tests that decide (FAIL_TO_PASS, PASS_TO_PASS), the grading script
SWE-bench's own harness (swebench 4.1.0, `make_test_spec(...).eval_script`) writes for the task, and
SWE-bench's public image for the task on Docker Hub, pinned by digest. The image digest is looked up
anonymously on Docker Hub's registry.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "instances"
REGISTRY = "https://registry-1.docker.io"
ACCEPT = ("application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,"
          "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json")


def image_name(instance_id: str) -> str:
    """SWE-bench's Docker Hub name for an instance: `__` becomes `_1776_` (swebench/sweb.eval.x86_64.<id>)."""
    return "swebench/sweb.eval.x86_64." + instance_id.replace("__", "_1776_")


def image_digest(name: str, tag: str = "latest") -> str:
    """The digest `latest` points at now (the multi-platform index, as Docker Hub serves it)."""
    with urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{name}:pull",
                                timeout=30) as r:
        token = json.load(r)["token"]
    req = urllib.request.Request(f"{REGISTRY}/v2/{name}/manifests/{tag}", method="HEAD",
                                 headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT})
    with urllib.request.urlopen(req, timeout=30) as r:
        digest = r.headers.get("Docker-Content-Digest")
    if not digest or not digest.startswith("sha256:"):
        raise SystemExit(f"no digest for {name}:{tag}")
    return digest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parquet", required=True)
    ap.add_argument("instance_ids", nargs="+")
    a = ap.parse_args()
    import pyarrow.parquet as pq  # maintainer-only dependencies
    import swebench
    from swebench.harness.test_spec.test_spec import make_test_spec
    rows = {r["instance_id"]: r for r in pq.read_table(a.parquet).to_pylist()}
    OUT.mkdir(parents=True, exist_ok=True)
    for iid in a.instance_ids:
        r = rows[iid]
        if "{{" in r["problem_statement"] or "{%" in r["problem_statement"]:
            raise SystemExit(f"{iid}: the issue holds '{{{{' or '{{%': Jetty's template substitution could change it")
        spec = make_test_spec(r)
        name = image_name(iid)
        doc = {
            "instance_id": iid, "repo": r["repo"], "version": r["version"], "base_commit": r["base_commit"],
            "difficulty": r["difficulty"], "created_at": str(r["created_at"]),
            "problem_statement": r["problem_statement"],
            "FAIL_TO_PASS": json.loads(r["FAIL_TO_PASS"]), "PASS_TO_PASS": json.loads(r["PASS_TO_PASS"]),
            "image": f"docker.io/{name}@{image_digest(name)}",
            "eval_script": spec.eval_script,
            "source": ("SWE-bench Verified (princeton-nlp/SWE-bench_Verified, test split); eval_script from "
                       f"swebench {swebench.__version__} make_test_spec(...).eval_script"),
        }
        (OUT / f"{iid}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print(iid, doc["image"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
