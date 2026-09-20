#!/usr/bin/env bash
# salad-vlm-llama entrypoint — VRAM guard, tailnet join, nginx allowlist, llama-server.
#
# Environment variables:
#   VLM_API_AUTH      user:pass for Basic auth (required)
#   TS_AUTHKEY        tag-scoped tailnet auth key (tag:vlm)
#   TS_TAG            default tag:vlm
#   TS_DEBUG_MTU      1150 on Salad (prevents WireGuard packet drop)
#   MIN_VRAM_MIB      default 30000 (32 GB RTX 5090 guard)
#   MODEL_REPO        HF repo holding the GGUFs (default unsloth/Qwen3.8-27B-GGUF)
#   MODEL_FILE        language model GGUF (default Qwen3.8-27B-UD-Q6_K.gguf, 22.0 GB)
#   MMPROJ_FILE       vision projector GGUF (default mmproj-F16.gguf, 0.93 GB)
#   MODEL_DIR         where they land (default /app/models)
#   CTX_SIZE          total context across slots (default 32768)
#   PARALLEL          slots (default 4 → 8192 tokens each)
#   KV_TYPE           KV cache type for K and V (default q8_0)
#   IMAGE_MAX_TOKENS  cap on vision tokens per image (default 1024 ≈ one megapixel)
#   TEMP / MIN_P / REPEAT_PENALTY   server-side sampling defaults (0.6 / 0.05 / 1.05);
#                     a request that names its own values overrides them.
#   LLAMA_EXTRA_ARGS  anything else, eval'd into the arg list

set -euo pipefail
# Everything this script and llama-server print also lands in /var/log/vlm.log, which
# nginx serves at /vlm.log behind the API password: Salad shows container logs only in
# its portal, and this is how a boot is read from the tailnet.
mkdir -p /var/log
exec > >(tee -a /var/log/vlm.log) 2>&1
echo "=== salad-vlm-llama boot $(date -u +%FT%TZ) ==="

# ── 0. Every tool this script needs, named before anything else runs ─────────
# A missing binary used to surface as one line 80 lines down — `curl: command not
# found` — followed by a silent exit and a restart loop that looked like the host
# dropping us. kaniko's redo snapshot mode had dropped curl out of the image
# (2026-09-19). Check up front and say so.
# `command -v` is not the test: a curl on PATH whose libcurl was missing passed it and
# then died at the download. Each tool has to actually RUN.
missing=""
for c in nvidia-smi tailscale tailscaled nginx htpasswd curl; do
    command -v "$c" >/dev/null 2>&1 || { missing="$missing $c(absent)"; continue; }
done
curl --version >/dev/null 2>&1 || missing="$missing curl(will-not-run)"
nginx -v >/dev/null 2>&1 || missing="$missing nginx(will-not-run)"
[ -x /app/llama/llama-server ] || missing="$missing /app/llama/llama-server"
if [ -n "$missing" ]; then
    echo "FATAL: the image is missing:$missing — rebuild it (see deploy/salad-vlm-llama/Dockerfile)"
    exit 1
fi

# ── 1. VRAM & hardware verification ──────────────────────────────────────────
nvidia-smi || { echo "FATAL: no GPU visible"; exit 1; }
MIN_VRAM_MIB="${MIN_VRAM_MIB:-30000}"
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    echo "FATAL: node VRAM ${vram}MiB < required ${MIN_VRAM_MIB}MiB — RTX 5090 32GB required, rejecting"
    exit 1
fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${vram} MiB; nvidia-smi free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB (over-reports on Salad hosts by ~1 GiB)"
echo "host memory: $(awk '/MemTotal/{printf "%d MB total", $2/1024}' /proc/meminfo), $(awk '/MemAvailable/{printf "%d MB available", $2/1024}' /proc/meminfo)"
( while true; do
    echo "mem $(date -u +%T) used=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print int((t-a)/1024)}' /proc/meminfo)MB gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)MiB"
    sleep 60
  done ) &

: "${VLM_API_AUTH:?FATAL: VLM_API_AUTH (user:pass) is required}"

# ── 2. Tailscale userspace join ──────────────────────────────────────────────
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

# ── 3. Nginx allowlist proxy (:8000 -> 127.0.0.1:8001) ───────────────────────
htpasswd -bc /etc/nginx/.htpasswd "${VLM_API_AUTH%%:*}" "${VLM_API_AUTH#*:}" >/dev/null 2>&1 \
    || { echo "FATAL: could not write htpasswd"; exit 1; }
chmod 644 /etc/nginx/.htpasswd
nginx -t -c /etc/nginx/vlm.conf || { echo "FATAL: nginx config test failed"; exit 1; }
nginx -c /etc/nginx/vlm.conf -g 'daemon off;' &
echo "nginx proxy started on port 8000"

# ── 4. Weights: two GGUF files, fetched with resume, verified by size ─────────
MODEL_REPO="${MODEL_REPO:-unsloth/Qwen3.8-27B-GGUF}"
MODEL_FILE="${MODEL_FILE:-Qwen3.8-27B-UD-Q6_K.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-F16.gguf}"
MODEL_DIR="${MODEL_DIR:-/app/models}"
mkdir -p "$MODEL_DIR"
fetch() {  # fetch <file>: resume-capable download, skipped when the size already matches
    local f="$1" url="https://huggingface.co/${MODEL_REPO}/resolve/main/$1"
    local want have
    want=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
    have=$(stat -c %s "${MODEL_DIR}/$f" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "weights: $f present (${have} bytes)"; return; fi
    echo "weights: fetching $f (${want:-?} bytes) $(date -u +%T)"
    if ! curl -fL --retry 5 --retry-delay 5 -C - -o "${MODEL_DIR}/$f" "$url"; then
        echo "FATAL: could not fetch $f from $MODEL_REPO"
        exit 1
    fi
    echo "weights: $f done $(date -u +%T), $(stat -c %s "${MODEL_DIR}/$f") bytes"
}
fetch "$MMPROJ_FILE"
fetch "$MODEL_FILE"
echo "model download complete"

# ── 5. llama-server ──────────────────────────────────────────────────────────
CTX_SIZE="${CTX_SIZE:-32768}"
PARALLEL="${PARALLEL:-4}"
KV_TYPE="${KV_TYPE:-q8_0}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-1024}"
EXTRA_ARGS=()
if [ -n "${LLAMA_EXTRA_ARGS:-}" ]; then
    eval "EXTRA_PARSED=($LLAMA_EXTRA_ARGS)"
    EXTRA_ARGS+=("${EXTRA_PARSED[@]}")
fi
echo "launching llama-server on 127.0.0.1:8001 (serving qwen/qwen3.8-27b, ctx ${CTX_SIZE} over ${PARALLEL} slots, KV ${KV_TYPE}, image max ${IMAGE_MAX_TOKENS} tokens)..."
exec /app/llama/llama-server \
    -m "${MODEL_DIR}/${MODEL_FILE}" \
    --mmproj "${MODEL_DIR}/${MMPROJ_FILE}" \
    --alias qwen/qwen3.8-27b \
    --host 127.0.0.1 --port 8001 \
    -ngl 99 -fa on \
    -c "${CTX_SIZE}" -np "${PARALLEL}" \
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}" \
    --image-max-tokens "${IMAGE_MAX_TOKENS}" \
    --jinja \
    --temp "${TEMP:-0.6}" --min-p "${MIN_P:-0.05}" --repeat-penalty "${REPEAT_PENALTY:-1.05}" \
    --metrics \
    "${EXTRA_ARGS[@]}" \
    "$@"
