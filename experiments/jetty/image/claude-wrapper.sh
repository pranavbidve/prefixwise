#!/usr/bin/env bash
# The `claude` that Jetty finds on PATH in the benchmark image (installed as
# /opt/prefixwise/bin/claude, ahead of npm's bin on PATH). See experiments/jetty/README.md.
#
# Jetty's claude-code runtime runs `claude -p ...` (jetty.io/docs/ai-workloads/runtime-configuration/claude-code).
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
# Set PREFIXWISE_MODE per run with Jetty's `agent_env` (secrets-and-environment-variables: applied last).

set -u

self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/$(basename "${BASH_SOURCE[0]}")"
out="${PREFIXWISE_OUT:-/app/results/prefixwise}"
collector="${PREFIXWISE_COLLECT:-/opt/prefixwise/pw_collect.py}"

# The real CLI: PREFIXWISE_REAL_CLAUDE, else the first `claude` on PATH that is not this file.
# Jetty may reinstall or re-pin the CLI (sandboxes: "If the CLI in the image is not the version
# Jetty pins, Jetty installs the pinned one"); a reinstall lands in npm's bin, which this finds.
real="${PREFIXWISE_REAL_CLAUDE:-}"
if [ -z "$real" ]; then
  IFS=: read -r -a dirs <<< "${PATH:-}"
  for d in "${dirs[@]}"; do
    [ -n "$d" ] && [ -x "$d/claude" ] || continue
    cand="$(cd "$d" && pwd -P)/claude"
    if [ "$(readlink -f "$cand" 2>/dev/null || echo "$cand")" != "$(readlink -f "$self" 2>/dev/null || echo "$self")" ]; then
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

mode="${PREFIXWISE_MODE:-off}"
case "$mode" in optimize|observe|off) ;; *) mode=off ;; esac
note=""
if [ "$mode" != off ] && ! command -v prefixwise >/dev/null 2>&1; then
  # Never stop the agent over the measurement: run it plain and say so.
  note="prefixwise not on PATH: ran without the proxy"
  echo "prefixwise wrapper: $note" >&2
  mode=off
fi
mkdir -p "$out" 2>/dev/null || true
started="$(date +%s)"
version="$("$real" --version 2>/dev/null | head -n 1)"
# Evidence that this ran, read by analyze.py: arm B counts as "fixes on" only when this says optimize
# and the proxy's own report shows the requests went through it.
printf '{"wrapper":"prefixwise-jetty","mode":"%s","asked":"%s","note":"%s","real_claude":"%s","claude_version":"%s","started":%s}\n' \
  "$mode" "${PREFIXWISE_MODE:-off}" "$note" "$real" "${version//\"/}" "$started" > "$out/wrapper.json" 2>/dev/null || true

case "$mode" in
  optimize) cmd=(prefixwise run --optimize --ledger "$out/proxy.db" -- "$real" "$@") ;;
  observe)  cmd=(prefixwise run --ledger "$out/proxy.db" -- "$real" "$@") ;;
  *)        cmd=("$real" "$@") ;;
esac

# Run it as a child (stdin kept) so a TERM from Jetty's timeout reaches it and the import still runs.
"${cmd[@]}" 0<&0 &
child=$!
trap 'kill -TERM "$child" 2>/dev/null' TERM INT
wait "$child"
code=$?
while kill -0 "$child" 2>/dev/null; do
  wait "$child"
  code=$?
done
trap - TERM INT

proxy_args=()
[ "$mode" != off ] && proxy_args=(--proxy-ledger "$out/proxy.db")
python3 -I "$collector" --out "$out" --writer wrapper --mode "$mode" "${proxy_args[@]}" >&2 2>&1 || true
exit "$code"
