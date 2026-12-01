#!/usr/bin/env bash
# The `claude` that Jetty finds on PATH in the benchmark image (installed as
# /opt/prefixwise/bin/claude, ahead of npm's bin on PATH). See experiments/jetty/README.md.
#
# Jetty's claude-code runtime runs `claude -p ...` (jetty.io/docs/ai-workloads/runtime-configuration/claude-code).
# Whether it starts it by that name through the image's PATH is NOT in the docs: to confirm with Jetty.
# For a session (-p / --print) this wrapper:
#   1. runs the real CLI, under `prefixwise run` when PREFIXWISE_MODE asks for it:
#        off       the real CLI, unchanged (the default)
#        observe   through the Prefixwise proxy, no fixes: the E4 "fix off" ledger
#        optimize  through the proxy with --optimize: canonical_tools and auto_breakpoints
#   2. after the CLI exits, imports Claude Code's own logs with pw_collect.py, so the report
#      in /app/results/prefixwise covers the whole session and does not depend on the agent.
# Anything else (--version, `claude mcp ...`) goes straight to the real CLI.
#
# It writes nothing to stdout of its own: stdout is the agent's. Its exit code is the CLI's.
# It never stops the agent over the measurement: if Prefixwise is missing, or `prefixwise run`
# exits without starting the CLI, the CLI runs plainly and wrapper.json says so.
# Set PREFIXWISE_MODE per run with Jetty's `agent_env` (secrets-and-environment-variables: applied last).

set -u

child=""
term=""
# Installed before anything is started, so a TERM from Jetty's timeout is never lost.
trap 'term=1; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null' TERM INT

self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/$(basename "${BASH_SOURCE[0]}")"
out="${PREFIXWISE_OUT:-/app/results/prefixwise}"
collector="${PREFIXWISE_COLLECT:-/opt/prefixwise/pw_collect.py}"

# The real CLI: PREFIXWISE_REAL_CLAUDE, else the first `claude` on PATH that is not this file.
# Jetty may reinstall or re-pin the CLI (sandboxes: "If the CLI in the image is not the version
# Jetty pins, Jetty installs the pinned one"). Where it installs it is not in the docs (to confirm
# with Jetty): an npm reinstall would land in npm's bin, later on PATH, which this finds.
real="${PREFIXWISE_REAL_CLAUDE:-}"
if [ -z "$real" ]; then
  me="$(readlink -f "$self" 2>/dev/null || echo "$self")"
  IFS=: read -r -a dirs <<< "${PATH:-}"
  for d in "${dirs[@]}"; do
    [ -n "$d" ] && [ -x "$d/claude" ] || continue
    if [ "$(readlink -f "$d/claude" 2>/dev/null || echo "$d/claude")" != "$me" ]; then
      real="$d/claude"
      break
    fi
  done
fi
if [ -z "$real" ]; then
  echo "prefixwise wrapper: no real claude found on PATH" >&2
  exit 127
fi

session=0
for a in "$@"; do
  case "$a" in -p|--print) session=1 ;; esac
done
if [ "$session" != 1 ] || [ -n "${PREFIXWISE_WRAPPED:-}" ]; then
  exec "$real" "$@"
fi
export PREFIXWISE_WRAPPED=1

asked="${PREFIXWISE_MODE:-off}"
mode="$asked"
case "$mode" in optimize|observe|off) ;; *) mode=off ;; esac
note=""
if [ "$mode" != off ] && ! command -v prefixwise >/dev/null 2>&1; then
  note="prefixwise not on PATH: ran without the proxy"
  echo "prefixwise wrapper: $note" >&2
  mode=off
fi
mkdir -p "$out" 2>/dev/null || true
started="$(date +%s)"
version="$("$real" --version 2>/dev/null | head -n 1)"

record() {  # wrapper.json, JSON-escaped by Python (read by analyze.py as the evidence of what ran)
  python3 -I -c 'import json, sys
a = sys.argv[1:]
d = dict(zip(a[1::2], a[2::2]))
d["started"] = int(d["started"])
d["exit_code"] = int(d["exit_code"]) if d.get("exit_code") else None
open(a[0], "w").write(json.dumps(d) + "\n")' "$out/wrapper.json" wrapper prefixwise-jetty mode "$mode" asked "$asked" \
    note "$note" real_claude "$real" claude_version "$version" started "$started" exit_code "${1:-}" \
    2>/dev/null || true
}
record

# Model ids through an OpenRouter-compatible gateway (anthropic/claude-haiku-5.5) need price aliases.
if [ "$mode" != off ] && python3 -I "$collector" --write-price-aliases "$out/price-aliases.json" >/dev/null 2>&1 \
    && [ -s "$out/price-aliases.json" ]; then
  export PREFIXWISE_PRICES="$out/price-aliases.json"
fi

marker="$out/.cli-started"
rm -f "$marker" 2>/dev/null
# `prefixwise run` runs this small launcher, which marks that the CLI really started.
launch=(bash -c 'touch "$1" 2>/dev/null; shift; exec "$@"' launcher "$marker" "$real" "$@")
case "$mode" in
  optimize) cmd=(prefixwise run --optimize --ledger "$out/proxy.db" -- "${launch[@]}") ;;
  observe)  cmd=(prefixwise run --ledger "$out/proxy.db" -- "${launch[@]}") ;;
  *)        cmd=("$real" "$@") ;;
esac

run_child() {  # as a child, stdin kept (a background job would get /dev/null), so a TERM reaches it
  "$@" 0<&0 &
  child=$!
  [ -n "$term" ] && kill -TERM "$child" 2>/dev/null
  wait "$child"
  code=$?
  while kill -0 "$child" 2>/dev/null; do
    wait "$child"
    code=$?
  done
  child=""
}

code=0
run_child "${cmd[@]}"
if [ "$mode" != off ] && [ ! -e "$marker" ] && [ -z "$term" ]; then
  # `prefixwise run` exited without starting the CLI (it refuses some setups): run the agent plainly.
  note="prefixwise run exited $code without starting the CLI: ran without the proxy"
  echo "prefixwise wrapper: $note" >&2
  mode=off
  run_child "$real" "$@"
fi
rm -f "$marker" 2>/dev/null
record "$code"

proxy_args=()
[ "$mode" != off ] && proxy_args=(--proxy-ledger "$out/proxy.db")
python3 -I "$collector" --out "$out" --writer wrapper --mode "$mode" --deadline 240 "${proxy_args[@]}" >&2 2>&1 || true
exit "$code"
