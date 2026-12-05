#!/usr/bin/env bash
# Start vLLM with LMCache CPU offload (LMCache multi-process mode).
#
# Usage:
#   MODEL=Qwen/Qwen3-4B ./experiments/e1_open/vllm_lmcache_server.sh
#   MODEL=Qwen/Qwen3-4B GPU_BLOCKS=2048 L1_GB=20 ./experiments/e1_open/vllm_lmcache_server.sh   # E-evict
#
# How it works (verified in LMCache docs/source/getting_started/quickstart.rst
# and vLLM source, 2026-11-07):
#   1. `lmcache server` runs as its own process (L1 = CPU memory, LRU).
#      LMCache dropped the old in-process mode and LMCACHE_* env vars.
#   2. vLLM connects to it with LMCacheMPConnector. On vLLM >= 0.20 the
#      LMCache-shipped connector (kv_connector_module_path) is preferred.
#   3. vLLM's usage.prompt_tokens_details.cached_tokens = local GPU prefix hits
#      + tokens loaded from LMCache (vllm/v1/metrics/stats.py PrefillStats), so
#      Prefixwise sees LMCache recoveries as ordinary cache hits.
#   LMCache stores whole chunks (default 256 tokens): a prefix shorter than one
#   chunk never hits LMCache, and the sub-chunk tail of a prompt is recomputed.
#
# Request transport (vLLM connector -> LMCache server), by LMCache version
# (LMCache#6714; checked in its v0.5.8 / v0.5.9 / dev sources, 2026-12-05):
#   <= 0.5.8  ZMQ by default; the connector's host is a bare address. Validated
#             live with 0.5.7 (experiments/e_evict/runs).
#   0.5.9     gRPC by default, ZMQ deprecated (LMCache#6857). Host grpc://...
#   dev       ZMQ removed (LMCache#6967, #6928); tcp:// is an alias for grpc://.
# The port (5555) and every other flag are unchanged. LMCACHE_TRANSPORT=zmq keeps
# ZMQ on 0.5.9 (deprecated); it is refused after that. Prefixwise's --kv-events
# reads vLLM's own ZMQ KV-event publisher, which this change does not touch.
#
# Ports: vLLM $PORT (8000), LMCache requests 5555, LMCache HTTP/metrics 8090
# (moved off its default 8080, which is Prefixwise's default port).
# GPU_BLOCKS sets --num-gpu-blocks-override with --block-size 16, so the GPU
# KV capacity is exactly GPU_BLOCKS * 16 tokens (E-evict needs it known).
# Check `lmcache server --help` and `vllm serve --help` if a flag is rejected.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-4B}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
L1_GB="${L1_GB:-20}"
python3 -c "import lmcache, vllm; print('LMCache', getattr(lmcache, '__version__', '?'), 'vLLM', vllm.__version__)" || {
  echo "Install first: pip install lmcache vllm"; exit 1; }

# gRPC from LMCache 0.5.9 on (an unknown or dev version counts as new); ZMQ before.
if [[ -z "${LMCACHE_TRANSPORT:-}" ]]; then
  LMCACHE_TRANSPORT=$(python3 - <<'PY'
from importlib.metadata import version
from packaging.version import Version
try:
    print("grpc" if Version(version("lmcache")) >= Version("0.5.9rc0") else "zmq")
except Exception:
    print("grpc")
PY
)
fi
SERVER_ARGS=()
case "$LMCACHE_TRANSPORT" in
  grpc) MP_HOST="grpc://127.0.0.1"; SERVER_ARGS+=(--transport grpc) ;;
  zmq)  MP_HOST="127.0.0.1"         # <= 0.5.8: the validated form; on 0.5.9 ZMQ needs tcp:// and --transport zmq
        if python3 -c "from importlib.metadata import version; from packaging.version import Version; import sys; sys.exit(Version(version('lmcache')) < Version('0.5.9rc0'))" 2>/dev/null; then
          MP_HOST="tcp://127.0.0.1"; SERVER_ARGS+=(--transport zmq)
        fi ;;
  *) echo "LMCACHE_TRANSPORT must be grpc or zmq"; exit 1 ;;
esac
echo "LMCache request transport: $LMCACHE_TRANSPORT ($MP_HOST:5555)"

lmcache server --host 127.0.0.1 --port 5555 --http-port 8090 \
  --l1-size-gb "$L1_GB" --eviction-policy LRU "${SERVER_ARGS[@]}" &
LMCACHE_PID=$!
trap 'kill $LMCACHE_PID 2>/dev/null || true' EXIT
sleep 5

KV='{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"'"$MP_HOST"'","lmcache.mp.port":5555}}'
EXTRA=()
if [[ "${KV_EVENTS:-0}" == 1 ]]; then   # for the engine join: prefixwise ... --kv-events tcp://127.0.0.1:5557
  EXTRA+=(--kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "topic": "kv-events", "endpoint": "tcp://*:5557"}')
fi
if [[ -n "${GPU_BLOCKS:-}" ]]; then
  EXTRA+=(--block-size 16 --num-gpu-blocks-override "$GPU_BLOCKS" --max-model-len "${MAX_MODEL_LEN:-16384}")
fi
echo "vLLM + LMCache: http://$HOST:$PORT  model $MODEL  L1 ${L1_GB} GB ${EXTRA[*]:-}"
# shellcheck disable=SC2086
vllm serve "$MODEL" --host "$HOST" --port "$PORT" \
  --served-model-name "$MODEL" "${MODEL}-alias" \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --kv-transfer-config "$KV" "${EXTRA[@]}" ${VLLM_ARGS:-}
