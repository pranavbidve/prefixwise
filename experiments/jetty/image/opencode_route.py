#!/usr/bin/env python3
"""Where opencode sends a provider's requests, and the config that points it at Prefixwise instead.

Used by the image's `opencode` wrapper (opencode-wrapper.sh; experiments/jetty/README.md).

opencode takes a provider's base URL only from its config (`provider.<id>.options.baseURL`):
opencode 1.19.6 ignores OPENROUTER_BASE_URL. Its config is merged from, lowest first: the global
file ($XDG_CONFIG_HOME/opencode/{config.json,opencode.json,opencode.jsonc}), the file OPENCODE_CONFIG
names, the project's files (opencode.json[c] and .opencode/opencode.json[c] from the working folder
up to the filesystem root, the nearest last), then OPENCODE_CONFIG_CONTENT, which wins. Checked
locally on 1.19.6: a project file's baseURL is overridden by OPENCODE_CONFIG_CONTENT's.

    provider ARGS...           the provider id of the session's model: from -m/--model, else the
                               config's "model", else nothing (exit 1)
    upstream --provider ID     the base URL opencode would use for ID: the config's, else the
                               provider's own default (OpenRouter: https://openrouter.ai/api/v1),
                               else nothing (exit 1)
    config --provider ID --base-url URL
                               OPENCODE_CONFIG_CONTENT as it is now, with ID's baseURL set to URL

Standard library only; run it with `python3 -I`. It prints nothing but its answer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_BASE = {"openrouter": "https://openrouter.ai/api/v1"}


def strip_jsonc(text: str) -> str:
    """JSON with comments and trailing commas (opencode.jsonc) as plain JSON."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        else:
            out.append(c)
        i += 1
    plain = "".join(out)
    # trailing commas before } or ], outside strings (strings were kept intact above)
    res, in_str, i = [], False, 0
    while i < len(plain):
        c = plain[i]
        if in_str:
            res.append(c)
            if c == "\\" and i + 1 < len(plain):
                res.append(plain[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            res.append(c)
        elif c == ",":
            j = i + 1
            while j < len(plain) and plain[j] in " \t\r\n":
                j += 1
            if j >= len(plain) or plain[j] not in "}]":
                res.append(c)
        else:
            res.append(c)
        i += 1
    return "".join(res)


def _load(path: Path) -> dict:
    try:
        data = json.loads(strip_jsonc(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _content() -> dict:
    raw = os.environ.get("OPENCODE_CONFIG_CONTENT")
    if not raw:
        return {}
    try:
        data = json.loads(strip_jsonc(raw))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def config_layers(cwd: Path | None = None) -> list[dict]:
    """opencode's config sources, lowest precedence first."""
    layers = []
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    for name in ("config.json", "opencode.json", "opencode.jsonc"):
        p = Path(xdg) / "opencode" / name
        if p.is_file():
            layers.append(_load(p))
    custom = os.environ.get("OPENCODE_CONFIG")
    if custom and Path(custom).is_file():
        layers.append(_load(Path(custom)))
    here = (cwd or Path.cwd()).resolve()
    project = []
    for d in [here, *here.parents]:
        for rel in ("opencode.json", "opencode.jsonc", ".opencode/opencode.json", ".opencode/opencode.jsonc"):
            p = d / rel
            if p.is_file():
                project.append(_load(p))
    layers.extend(reversed(project))  # the nearest folder last, so it wins
    layers.append(_content())
    return layers


def _base_url(layer: dict, provider: str) -> str | None:
    prov = layer.get("provider")
    if not isinstance(prov, dict):
        return None
    entry = prov.get(provider)
    if not isinstance(entry, dict):
        return None
    opts = entry.get("options")
    url = opts.get("baseURL") if isinstance(opts, dict) else None
    return url.strip() if isinstance(url, str) and url.strip() else None


def upstream(provider: str, cwd: Path | None = None) -> str | None:
    found = None
    for layer in config_layers(cwd):
        found = _base_url(layer, provider) or found
    return found or DEFAULT_BASE.get(provider)


def provider_of(args: list[str], cwd: Path | None = None) -> str | None:
    model = None
    for i, a in enumerate(args):
        if a in ("-m", "--model") and i + 1 < len(args):
            model = args[i + 1]
        elif a.startswith("--model="):
            model = a.split("=", 1)[1]
    if model is None:
        for layer in config_layers(cwd):
            m = layer.get("model")
            if isinstance(m, str) and m.strip():
                model = m.strip()
    if not model or "/" not in model:
        return None
    return model.split("/", 1)[0] or None


def with_base_url(provider: str, url: str) -> str:
    data = _content()
    prov = data.get("provider")
    if not isinstance(prov, dict):
        prov = data["provider"] = {}
    entry = prov.get(provider)
    if not isinstance(entry, dict):
        entry = prov[provider] = {}
    opts = entry.get("options")
    if not isinstance(opts, dict):
        opts = entry["options"] = {}
    opts["baseURL"] = url
    return json.dumps(data, separators=(",", ":"))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["provider"]:
        p = provider_of(argv[1:])
        if p:
            print(p)
        return 0 if p else 1
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("upstream")
    u.add_argument("--provider", required=True)
    c = sub.add_parser("config")
    c.add_argument("--provider", required=True)
    c.add_argument("--base-url", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "upstream":
        url = upstream(a.provider)
        if url:
            print(url)
        return 0 if url else 1
    print(with_base_url(a.provider, a.base_url))
    return 0


if __name__ == "__main__":
    sys.exit(main())
