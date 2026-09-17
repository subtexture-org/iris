#!/usr/bin/env bash
# salad-vlm entrypoint — VRAM guard (32GB 5090), tailnet join, nginx allowlist, vLLM.
#
# Environment variables:
#   VLM_API_AUTH      user:pass for Basic auth (required)
#   TS_AUTHKEY        tag-scoped tailnet auth key (tag:vlm)
#   TS_TAG            default tag:vlm
#   TS_DEBUG_MTU      1150 on Salad (prevents WireGuard packet drop)
#   MIN_VRAM_MIB      default 30000 (32GB RTX 5090 guard)
#   MODEL_REPO        HuggingFace model repo (default Qwen/Qwen3.8-27B-FP8)
#   MODEL_DIR         local cache directory (default /app/models/qwen3.8-27b-fp8)

set -euo pipefail
# Everything this script and vLLM print also lands in /var/log/vlm.log, which nginx
# serves at /vlm.log behind the API password: Salad shows container logs only in
# its portal, and this is how the boot is read from the tailnet.
mkdir -p /var/log
exec > >(tee -a /var/log/vlm.log) 2>&1
echo "=== salad-vlm boot $(date -u +%FT%TZ) ==="

PYTHON="${PYTHON:-/usr/local/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python3

# ── 1. VRAM & Hardware Verification ──────────────────────────────────────────
nvidia-smi || { echo "FATAL: no GPU visible"; exit 1; }
MIN_VRAM_MIB="${MIN_VRAM_MIB:-30000}"
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    echo "FATAL: node VRAM ${vram}MiB < required ${MIN_VRAM_MIB}MiB — RTX 5090 32GB required, rejecting"
    exit 1
fi
echo "GPU verified: VRAM ${vram}MiB"
# System memory is the other budget on Salad (the container is capped at what the group
# asked for): print it at boot and sample it every 15 s into the log so a silent kill
# can be read as what it was.
echo "host memory: $(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "%d MB total, %d MB available", t/1024, a/1024}' /proc/meminfo); cgroup limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo unknown)"
( while sleep 15; do
    echo "mem $(date -u +%T) used=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print int((t-a)/1024)}' /proc/meminfo)MB cgroup=$(( $(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo 0) / 1048576 ))MB gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)MiB"
  done ) &

: "${VLM_API_AUTH:?FATAL: VLM_API_AUTH (user:pass) is required}"

# ── 2. Tailscale Userspace Join ───────────────────────────────────────────────
if [ -n "${TS_AUTHKEY:-}" ]; then
    mkdir -p /var/lib/tailscale /run/tailscale
    TS_SOCK=/run/tailscale/tailscaled.sock
    tailscaled --tun=userspace-networking \
               --state=/var/lib/tailscale/tailscaled.state \
               --socket="$TS_SOCK" >/tmp/tailscaled.log 2>&1 &
    for i in $(seq 1 30); do
        tailscale --socket="$TS_SOCK" status >/dev/null 2>&1 && break
        sleep 1
    done
    TS_HOST="salad-vlm-${SALAD_MACHINE_ID:-$(hostname)}"
    TS_HOST="${TS_HOST:0:63}"
    if ! tailscale --socket="$TS_SOCK" up \
            --authkey="$TS_AUTHKEY" --hostname="$TS_HOST" \
            --advertise-tags="${TS_TAG:-tag:vlm}" \
            --accept-dns=false --accept-routes=false; then
        echo "FATAL: tailscale up failed"
        tail -20 /tmp/tailscaled.log
        exit 1
    fi
    echo "tailnet connected: $(tailscale --socket="$TS_SOCK" ip -4) as ${TS_HOST} (MTU ${TS_DEBUG_MTU:-1150})"
else
    echo "WARN: TS_AUTHKEY unset — running outside tailnet"
fi

# ── 3. Nginx Allowlist Proxy (:8000 -> 127.0.0.1:8001) ───────────────────────
htpasswd -bc /etc/nginx/.htpasswd "${VLM_API_AUTH%%:*}" "${VLM_API_AUTH#*:}" >/dev/null 2>&1 \
    || { echo "FATAL: could not write htpasswd"; exit 1; }
chmod 644 /etc/nginx/.htpasswd

nginx -t -c /etc/nginx/vlm.conf || { echo "FATAL: nginx config test failed"; exit 1; }
nginx -c /etc/nginx/vlm.conf -g 'daemon off;' &
echo "nginx proxy started on port 8000"

# ── 4. Model Weights Check & Download ─────────────────────────────────────────
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3.8-27B-FP8}"
MODEL_DIR="${MODEL_DIR:-/app/models/qwen3.8-27b-fp8}"

if [ ! -f "${MODEL_DIR}/config.json" ]; then
    echo "fetching model weights from ${MODEL_REPO} into ${MODEL_DIR}..."
    mkdir -p "${MODEL_DIR}"
    export HF_HUB_ENABLE_HF_TRANSFER=1
    "$PYTHON" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${MODEL_REPO}', local_dir='${MODEL_DIR}')"
    echo "model download complete"
else
    echo "model preloaded at ${MODEL_DIR}"
fi

# ── 5. Launch vLLM with sm_120 Blackwell Optimizations ────────────────────────
echo "launching vLLM on 127.0.0.1:8001 (serving qwen/qwen3.8-27b)..."

export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_USE_FLASHINFER="${VLLM_USE_FLASHINFER:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
export VLLM_WSL2_ENABLE_PIN_MEMORY="${VLLM_WSL2_ENABLE_PIN_MEMORY:-1}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"

# vLLM's share of the card is a fraction of the TOTAL, and vLLM refuses to start unless
# that much is FREE. Salad 5090s are desktops: the host held 0.3 to 1.6 GiB of the card on
# the machines seen so far, and a fixed 0.95 came up 30 MB short on one of them. So the
# share is measured here: everything free minus a margin. The floor is what the model
# needs to serve one request (weights and overhead 28.81 GiB + activations 0.41 + one
# 2048-token KV 0.38 = 29.6 GiB); a host that cannot give it is refused out loud.
# The measurement is torch's own (cuda mem_get_info), the call vLLM's startup check uses.
# nvidia-smi inside a Salad container does not see what the Windows host holds: on
# 2026-09-17 it said 31644 MiB free while vLLM saw 30.2 GiB and refused a 0.962 share.
# GPU_MEMORY_UTILIZATION=auto (default) measures; a number pins it.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-auto}"
if [ "$GPU_MEMORY_UTILIZATION" = "auto" ]; then
    read -r gpu_free gpu_total <<<"$("$PYTHON" -c "
import torch
free, total = torch.cuda.mem_get_info(0)
print(free // 1048576, total // 1048576)" 2>/dev/null | tail -1)"
    if [ -z "${gpu_free:-}" ] || [ -z "${gpu_total:-}" ]; then
        echo "FATAL: could not measure free GPU memory with torch"
        exit 1
    fi
    GPU_MEMORY_UTILIZATION=$("$PYTHON" -c "
free, total = float('$gpu_free'), float('$gpu_total')
margin, floor = float('${GPU_FREE_MARGIN_MIB:-256}'), float('${GPU_FLOOR_MIB:-30310}')
want = free - margin
print('REFUSE' if want < floor else f'{int(want / total * 1000) / 1000:.3f}')")
    if [ "$GPU_MEMORY_UTILIZATION" = "REFUSE" ]; then
        echo "FATAL: only ${gpu_free} MiB of ${gpu_total} MiB free on the card; the model needs ${GPU_FLOOR_MIB:-30310} MiB plus a ${GPU_FREE_MARGIN_MIB:-256} MiB margin. Refusing this host."
        exit 1
    fi
    echo "GPU memory (torch): ${gpu_free} MiB free of ${gpu_total} MiB; nvidia-smi says $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB free; vLLM share set to ${GPU_MEMORY_UTILIZATION}"
fi
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"

EXTRA_ARGS=(
    --max-num-seqs "${MAX_NUM_SEQS}"
)

# Multi-modal limits: Pan only sends 1 image per request
if [ -z "${LIMIT_MM_PER_PROMPT:-}" ]; then
    LIMIT_MM_PER_PROMPT='{"image": 1}'
fi
if [ -n "$LIMIT_MM_PER_PROMPT" ]; then
    EXTRA_ARGS+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT")
fi

# Limit vision encoder resolution to 1024x1024 to prevent 16k token cache blowup
if [ -z "${MM_PROCESSOR_KWARGS:-}" ]; then
    MM_PROCESSOR_KWARGS='{"max_pixels": 1003520}'
fi
if [ -n "$MM_PROCESSOR_KWARGS" ]; then
    EXTRA_ARGS+=(--mm-processor-kwargs "$MM_PROCESSOR_KWARGS")
fi

if [ -n "${MM_PROCESSOR_CACHE_GB:-}" ]; then
    EXTRA_ARGS+=(--mm-processor-cache-gb "$MM_PROCESSOR_CACHE_GB")
fi

if [ -n "${SPECULATIVE_TOKENS:-}" ] && [ "$SPECULATIVE_TOKENS" -gt 0 ]; then
    EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPECULATIVE_TOKENS}}")
fi

if [ "${ENFORCE_EAGER:-0}" = "1" ] || [ "${ENFORCE_EAGER:-0}" = "true" ]; then
    EXTRA_ARGS+=(--enforce-eager)
fi

# Allow passing arbitrary extra arguments via environment variable
if [ -n "${VLLM_EXTRA_ARGS:-}" ]; then
    eval "EXTRA_VLLM_ARGS_PARSED=($VLLM_EXTRA_ARGS)"
    EXTRA_ARGS+=("${EXTRA_VLLM_ARGS_PARSED[@]}")
fi

exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_DIR}" \
    --served-model-name qwen/qwen3.8-27b \
    --port 8001 \
    --host 127.0.0.1 \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --attention-backend "${VLLM_ATTENTION_BACKEND}" \
    --reasoning-parser qwen3 \
    --trust-remote-code \
    "${EXTRA_ARGS[@]}" \
    "$@"

