#!/usr/bin/env bash
# The `opencode` that Jetty finds on PATH in the benchmark image (installed as
# /opt/prefixwise/bin/opencode, ahead of npm's bin on PATH). See experiments/jetty/README.md.
#
# Jetty's opencode runtime runs `opencode run` (jetty.io/docs/ai-workloads/runtime-configuration/opencode).
# Whether it starts it by that name through the image's PATH is NOT in the docs: to confirm with Jetty.
# opencode writes no log Prefixwise can import, so its requests are measured through the proxy.
# For a session (`opencode run ...`) this wrapper:
#   1. finds the session's provider (-m/--model, else the config's "model") and where opencode
#      would send it (the provider's baseURL in opencode's config, else the provider's default),
#      using opencode_route.py;
#   2. runs the real CLI under `prefixwise run` when PREFIXWISE_MODE asks for it:
#        off       the real CLI, unchanged (the default)
#        observe   through the Prefixwise proxy, no fixes
#        optimize  through the proxy with --optimize (canonical_tools; auto_breakpoints applies to
#                  Anthropic's Messages API only, so not to opencode's OpenRouter requests)
#      `prefixwise run` forwards to that base URL (OPENAI_BASE_URL, so the request path is
#      appended exactly as opencode would append it), and opencode is pointed at the proxy with
#      OPENCODE_CONFIG_CONTENT, which overrides the baseURL from every config file. For the
#      anthropic provider, opencode reads ANTHROPIC_BASE_URL, which `prefixwise run` sets.
#   3. after the CLI exits, writes the report on the proxy's ledger with pw_collect.py.
# Anything else (--version, `opencode models`) goes straight to the real CLI.
#
# It writes nothing to stdout of its own: stdout is the agent's. Its exit code is the CLI's.
# It never stops the agent over the measurement: if Prefixwise is missing, the provider is not
# one it can route, or `prefixwise run` exits without starting the CLI, the CLI runs plainly and
# wrapper.json says so. Set PREFIXWISE_MODE per run with Jetty's `agent_env`.

set -u

child=""
term=""
trap 'term=1; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null' TERM INT

self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/$(basename "${BASH_SOURCE[0]}")"
here="$(dirname "$self")"
out="${PREFIXWISE_OUT:-/app/results/prefixwise}"
collector="${PREFIXWISE_COLLECT:-/opt/prefixwise/pw_collect.py}"
route="${PREFIXWISE_OPENCODE_ROUTE:-/opt/prefixwise/opencode_route.py}"
[ -f "$route" ] || route="$here/../opencode_route.py"

# The real CLI: PREFIXWISE_REAL_OPENCODE, else the first `opencode` on PATH that is not this file.
real="${PREFIXWISE_REAL_OPENCODE:-}"
if [ -z "$real" ]; then
  me="$(readlink -f "$self" 2>/dev/null || echo "$self")"
  IFS=: read -r -a dirs <<< "${PATH:-}"
  for d in "${dirs[@]}"; do
    [ -n "$d" ] && [ -x "$d/opencode" ] || continue
    if [ "$(readlink -f "$d/opencode" 2>/dev/null || echo "$d/opencode")" != "$me" ]; then
      real="$d/opencode"
      break
    fi
  done
fi
if [ -z "$real" ]; then
  echo "prefixwise wrapper: no real opencode found on PATH" >&2
  exit 127
fi

if [ "${1:-}" != run ] || [ -n "${PREFIXWISE_WRAPPED:-}" ]; then
  exec "$real" "$@"
fi
export PREFIXWISE_WRAPPED=1

asked="${PREFIXWISE_MODE:-off}"
mode="$asked"
case "$mode" in optimize|observe|off) ;; *) mode=off ;; esac
note=""
provider=""
upstream=""
if [ "$mode" != off ] && ! command -v prefixwise >/dev/null 2>&1; then
  note="prefixwise not on PATH: ran without the proxy"
  mode=off
fi
if [ "$mode" != off ]; then
  provider="$(python3 -I "$route" provider "$@" 2>/dev/null)"
  case "$provider" in
    anthropic) ;;
    openrouter)
      upstream="$(python3 -I "$route" upstream --provider openrouter 2>/dev/null)"
      [ -n "$upstream" ] || { note="no base URL found for openrouter: ran without the proxy"; mode=off; }
      ;;
    *) note="provider '${provider:-unknown}' is not one the wrapper routes (openrouter, anthropic): ran without the proxy"
       mode=off ;;
  esac
fi
[ -n "$note" ] && echo "prefixwise wrapper: $note" >&2
mkdir -p "$out" 2>/dev/null || true
started="$(date +%s)"
version="$("$real" --version 2>/dev/null | head -n 1)"

record() {  # wrapper.json, JSON-escaped by Python (read by analyze.py as the evidence of what ran)
  python3 -I -c 'import json, sys
a = sys.argv[1:]
d = dict(zip(a[1::2], a[2::2]))
d["started"] = int(d["started"])
d["exit_code"] = int(d["exit_code"]) if d.get("exit_code") else None
open(a[0], "w").write(json.dumps(d) + "\n")' "$out/wrapper.json" wrapper prefixwise-jetty-opencode mode "$mode" \
    asked "$asked" note "$note" real_opencode "$real" opencode_version "$version" provider "$provider" \
    upstream "$upstream" started "$started" exit_code "${1:-}" 2>/dev/null || true
}
record

# Model ids through an OpenRouter-compatible gateway (anthropic/claude-haiku-5.5) need price aliases.
if [ "$mode" != off ] && python3 -I "$collector" --write-price-aliases "$out/price-aliases.json" >/dev/null 2>&1 \
    && [ -s "$out/price-aliases.json" ]; then
  export PREFIXWISE_PRICES="$out/price-aliases.json"
fi

marker="$out/.cli-started"
rm -f "$marker" 2>/dev/null
had_openai="${OPENAI_BASE_URL+set}"
orig_openai="${OPENAI_BASE_URL-}"
if [ "$provider" = openrouter ]; then
  # `prefixwise run` forwards to OPENAI_BASE_URL as given (the path appended), and hands the child
  # its own proxy URL in OPENAI_BASE_URL: the launcher puts that into opencode's config.
  export OPENAI_BASE_URL="$upstream"
  # OpenRouter's optional attribution headers, as opencode sends them, go through unchanged.
  export PREFIXWISE_PASS_HEADERS="${PREFIXWISE_PASS_HEADERS:+$PREFIXWISE_PASS_HEADERS,}http-referer,x-title"
  launch=(bash -c 'cfg="$(python3 -I "$2" config --provider openrouter --base-url "$OPENAI_BASE_URL")" || exit 97; export OPENCODE_CONFIG_CONTENT="$cfg"; touch "$1" 2>/dev/null; shift 2; exec "$@"' \
    launcher "$marker" "$route" "$real" "$@")
else
  launch=(bash -c 'touch "$1" 2>/dev/null; shift; exec "$@"' launcher "$marker" "$real" "$@")
fi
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
  # `prefixwise run` (or the launcher) exited without starting the CLI: run the agent plainly.
  note="prefixwise run exited $code without starting the CLI: ran without the proxy"
  echo "prefixwise wrapper: $note" >&2
  mode=off
  if [ "$provider" = openrouter ]; then  # as the agent had it
    if [ -n "$had_openai" ]; then export OPENAI_BASE_URL="$orig_openai"; else unset OPENAI_BASE_URL; fi
  fi
  run_child "$real" "$@"
fi
rm -f "$marker" 2>/dev/null
record "$code"

proxy_args=()
[ "$mode" != off ] && proxy_args=(--proxy-ledger "$out/proxy.db")
python3 -I "$collector" --out "$out" --writer wrapper --mode "$mode" --agent opencode --deadline 240 \
  "${proxy_args[@]}" >&2 2>&1 || true
exit "$code"
