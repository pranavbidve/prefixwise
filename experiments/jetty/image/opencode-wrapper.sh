#!/usr/bin/env bash
# The `opencode` that Jetty finds on PATH in the benchmark image (installed as
# /opt/prefixwise/bin/opencode, ahead of npm's bin on PATH). See experiments/jetty/README.md.
#
# Jetty's opencode runtime runs `opencode run` (jetty.io/docs/ai-workloads/runtime-configuration/opencode).
# Whether it starts it by that name through the image's PATH is NOT in the docs: to confirm with Jetty.
# opencode writes no log Prefixwise can import, so its requests are measured through the proxy.
# For a session (`opencode run ...`) this wrapper:
#   1. finds the session's provider (-m/--model, else the config's "model"), the API it speaks and
#      where opencode would send it (the provider's baseURL in opencode's config, else the
#      provider's default), using opencode_route.py;
#   2. runs the real CLI under `prefixwise run` when PREFIXWISE_MODE asks for it:
#        off       the real CLI, unchanged (the default)
#        observe   through the Prefixwise proxy, no fixes
#        optimize  through the proxy with --optimize (canonical_tools; auto_breakpoints applies to
#                  Anthropic's Messages API only, so not to opencode's OpenRouter requests)
#      An OpenAI-compatible provider (openrouter, or a custom one with a baseURL): `prefixwise run`
#      forwards to that base URL (given as OPENAI_BASE_URL, so the request path is appended exactly
#      as opencode would append it), and opencode is pointed at the proxy with OPENCODE_CONFIG_CONTENT,
#      which overrides the baseURL from every config file. The anthropic provider: opencode reads
#      ANTHROPIC_BASE_URL, which `prefixwise run` sets; when its config names a baseURL (a gateway),
#      the proxy forwards there and the config is overridden the same way.
#      Inside opencode, OPENAI_BASE_URL (or ANTHROPIC_BASE_URL) is the proxy's, whose upstream is
#      the session's gateway: a tool that calls that API itself goes through it too.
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
# The Python for the wrapper's helpers: PREFIXWISE_PYTHON (the SWE-bench image sets conda's base Python, so a
# shell that activated the task's own env does not change it), else python3.
py="${PREFIXWISE_PYTHON:-python3}"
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

# A session: `run` is the first argument that is not an option (`opencode --log-level DEBUG run ...`).
sub=""
skip=""
for a in "$@"; do
  if [ -n "$skip" ]; then skip=""; continue; fi
  case "$a" in
    --log-level|--port|--hostname|-m|--model) skip=1 ;;
    -*) ;;
    *) sub="$a"; break ;;
  esac
done
if [ "$sub" != run ] || [ -n "${PREFIXWISE_WRAPPED:-}" ]; then
  exec "$real" "$@"
fi
export PREFIXWISE_WRAPPED=1

asked="${PREFIXWISE_MODE:-off}"
mode="$asked"
case "$mode" in optimize|observe|off) ;; *) mode=off ;; esac
note=""
provider=""
kind=""
upstream=""
if [ "$mode" != off ] && ! command -v prefixwise >/dev/null 2>&1; then
  note="prefixwise not on PATH: ran without the proxy"
  mode=off
fi
if [ "$mode" != off ]; then
  provider="$("$py" -I "$route" provider "$@" 2>/dev/null)"
  if [ -n "$provider" ]; then
    kind="$("$py" -I "$route" kind --provider "$provider" 2>/dev/null)"
    upstream="$("$py" -I "$route" upstream --provider "$provider" 2>/dev/null)"
  fi
  if [ -z "$kind" ]; then
    note="provider '${provider:-unknown}' is not one the wrapper routes (anthropic, or an OpenAI-compatible provider with a base URL): ran without the proxy"
    mode=off
  elif [ "$kind" = anthropic ] && [ -n "$upstream" ] && trimmed="${upstream%/}" && [ "$trimmed" = "${trimmed%/v1}" ]; then
    # Anthropic's SDK posts to <baseURL>/messages, the proxy to <upstream>/v1/messages: only a baseURL
    # ending in /v1 keeps the path the same, so any other runs plainly rather than break the agent.
    note="the anthropic baseURL in opencode's config does not end in /v1: ran without the proxy"
    mode=off
  fi
fi
[ -n "$note" ] && echo "prefixwise wrapper: $note" >&2
mkdir -p "$out" 2>/dev/null || true
started="$(date +%s)"
version="$("$real" --version 2>/dev/null | head -n 1)"

record() {  # wrapper.json, JSON-escaped by Python (read by analyze.py as the evidence of what ran)
  "$py" -I -c 'import json, sys
a = sys.argv[1:]
d = dict(zip(a[1::2], a[2::2]))
d["started"] = int(d["started"])
d["exit_code"] = int(d["exit_code"]) if d.get("exit_code") else None
open(a[0], "w").write(json.dumps(d) + "\n")' "$out/wrapper.json" wrapper prefixwise-jetty-opencode mode "$mode" \
    asked "$asked" note "$note" real_opencode "$real" opencode_version "$version" provider "$provider" kind "$kind" \
    upstream "$upstream" started "$started" exit_code "${1:-}" 2>/dev/null || true
}
record

# Model ids through an OpenRouter-compatible gateway (anthropic/claude-haiku-5.5) need price aliases.
if [ "$mode" != off ] && "$py" -I "$collector" --write-price-aliases "$out/price-aliases.json" >/dev/null 2>&1 \
    && [ -s "$out/price-aliases.json" ]; then
  export PREFIXWISE_PRICES="$out/price-aliases.json"
fi

marker="$out/.cli-started"
rm -f "$marker" 2>/dev/null
saved=()  # the variables changed for the proxy, restored if the agent ends up running plainly
for v in OPENAI_BASE_URL ANTHROPIC_BASE_URL PREFIXWISE_PASS_HEADERS; do
  if [ -n "${!v+set}" ]; then saved+=("$v=${!v}"); else saved+=("$v"); fi
done
restore() {
  local e
  for e in "${saved[@]}"; do
    if [ "${e#*=}" != "$e" ]; then export "${e%%=*}=${e#*=}"; else unset "$e"; fi
  done
}
# The launcher `prefixwise run` starts: it points opencode's config at the proxy URL `prefixwise run`
# gives it (in $3, plus $4: Anthropic's SDK takes the /v1 in its base URL), marks that the CLI started,
# and runs it. Exit 97: the config could not be written, so the CLI did not start.
cfg_launch='cfg="$("${PREFIXWISE_PYTHON:-python3}" -I "$2" config --provider "$3" --base-url "${!4}$5")" || exit 97; export OPENCODE_CONFIG_CONTENT="$cfg"; touch "$1" 2>/dev/null; shift 5; exec "$@"'
launch=(bash -c 'touch "$1" 2>/dev/null; shift; exec "$@"' launcher "$marker" "$real" "$@")
if [ "$mode" != off ] && [ "$kind" = openai ]; then
  # `prefixwise run` forwards to OPENAI_BASE_URL as given (the path appended), and hands the child its
  # own proxy URL in OPENAI_BASE_URL.
  export OPENAI_BASE_URL="$upstream"
  # OpenRouter's optional attribution headers, as opencode sends them, go through unchanged.
  export PREFIXWISE_PASS_HEADERS="${PREFIXWISE_PASS_HEADERS:+$PREFIXWISE_PASS_HEADERS,}http-referer,x-title"
  launch=(bash -c "$cfg_launch" launcher "$marker" "$route" "$provider" OPENAI_BASE_URL "" "$real" "$@")
elif [ "$mode" != off ] && [ -n "$upstream" ]; then  # anthropic, with a baseURL in its config
  base="${upstream%/}"
  export ANTHROPIC_BASE_URL="${base%/v1}"  # prefixwise run's Anthropic upstream has no /v1
  launch=(bash -c "$cfg_launch" launcher "$marker" "$route" "$provider" ANTHROPIC_BASE_URL /v1 "$real" "$@")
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
  restore  # the agent's own environment, as it had it
  run_child "$real" "$@"
fi
rm -f "$marker" 2>/dev/null
record "$code"

proxy_args=()
[ "$mode" != off ] && proxy_args=(--proxy-ledger "$out/proxy.db")
"$py" -I "$collector" --out "$out" --writer wrapper --mode "$mode" --agent opencode --deadline 240 \
  "${proxy_args[@]}" >&2 2>&1 || true
exit "$code"
