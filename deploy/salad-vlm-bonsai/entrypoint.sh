#!/usr/bin/env bash
# salad-vlm-bonsai entrypoint — VRAM guard, tailnet join, nginx allowlist, llama-server.
#
# Environment variables:
#   VLM_API_AUTH      user:pass for Basic auth (required)
#   TS_AUTHKEY        tag-scoped tailnet auth key (tag:vlm)
#   TS_TAG            default tag:vlm
#   TS_DEBUG_MTU      1150 on Salad (prevents WireGuard packet drop)
#   MIN_VRAM_MIB      default 11000 (12 GB RTX 3060 guard)
#   MODEL_REPO        HF repo holding the language GGUF
#                     (default sudoingx/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF)
#   MODEL_FILE        language model GGUF (default Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf,
#                     7.0 GB: PrismML's PTQ1_0 file with Qwen3.8-27B's MTP head appended;
#                     without SPEC_DRAFT_N_MAX it behaves exactly as the plain file)
#   MMPROJ_REPO       HF repo holding the vision projector (default prism-ml/Ternary-Bonsai-2-27B-gguf)
#   MMPROJ_FILE       vision projector GGUF (default Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf, 0.63 GB)
#   MODEL_DIR         where they land (default /app/models)
#   CTX_SIZE          total context across slots (default 32768)
#   PARALLEL          slots (default 2 → 16384 tokens each)
#   KV_TYPE           KV cache type for K and V (default q8_0)
#   IMAGE_MAX_TOKENS  cap on vision tokens per image (default 1024, same as the Q6_K image)
#   SPEC_DRAFT_N_MAX  MTP speculative decoding depth; 0 turns the head off (default 1 —
#                     the only depth that beat head-off on a 3060 at every context depth)
#   REASONING_EFFORT  chat-template reasoning_effort (default medium; the template's own
#                     default, xhigh, spent whole 4k-token answers inside <think>)
#   TEMP / MIN_P / REPEAT_PENALTY   server-side sampling defaults (0.6 / 0.05 / 1.05);
#                     a request that names its own values overrides them.
#   LLAMA_EXTRA_ARGS  anything else, eval'd into the arg list

set -euo pipefail
# Everything this script and llama-server print also lands in /var/log/vlm.log, which
# nginx serves at /vlm.log behind the API password: Salad shows container logs only in
# its portal, and this is how a boot is read from the tailnet.
mkdir -p /var/log
exec > >(tee -a /var/log/vlm.log) 2>&1
echo "=== salad-vlm-bonsai boot $(date -u +%FT%TZ) ==="

# ── 0. Every tool this script needs, named before anything else runs ─────────
# Each tool has to actually RUN: a curl on PATH whose libcurl was missing passed
# `command -v` and then died at the download (2026-09-19).
missing=""
for c in nvidia-smi tailscale tailscaled nginx htpasswd curl; do
    command -v "$c" >/dev/null 2>&1 || { missing="$missing $c(absent)"; continue; }
done
curl --version >/dev/null 2>&1 || missing="$missing curl(will-not-run)"
nginx -v >/dev/null 2>&1 || missing="$missing nginx(will-not-run)"
[ -x /app/llama/bin/llama-server ] || missing="$missing /app/llama/bin/llama-server"
if [ -n "$missing" ]; then
    echo "FATAL: the image is missing:$missing — rebuild it (see deploy/salad-vlm-bonsai/Dockerfile)"
    exit 1
fi

# ── 1. VRAM & hardware verification ──────────────────────────────────────────
nvidia-smi || { echo "FATAL: no GPU visible"; exit 1; }
MIN_VRAM_MIB="${MIN_VRAM_MIB:-11000}"
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    echo "FATAL: node VRAM ${vram}MiB < required ${MIN_VRAM_MIB}MiB — a 12 GB card is required, rejecting"
    exit 1
fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${vram} MiB; driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); nvidia-smi free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB (over-reports on Salad hosts by ~1 GiB)"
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
    TS_HOST="salad-bonsai-${SALAD_MACHINE_ID:-$(hostname)}"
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

# ── 4. Weights: two GGUF files from two repos, fetched with resume, verified by size ──
MODEL_REPO="${MODEL_REPO:-sudoingx/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF}"
MODEL_FILE="${MODEL_FILE:-Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf}"
MMPROJ_REPO="${MMPROJ_REPO:-prism-ml/Ternary-Bonsai-2-27B-gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf}"
MODEL_DIR="${MODEL_DIR:-/app/models}"
mkdir -p "$MODEL_DIR"
fetch() {  # fetch <repo> <file>: resume-capable download, skipped when the size already matches
    local repo="$1" f="$2" url="https://huggingface.co/$1/resolve/main/$2"
    local want have
    want=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
    have=$(stat -c %s "${MODEL_DIR}/$f" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "weights: $f present (${have} bytes)"; return; fi
    echo "weights: fetching $f from $repo (${want:-?} bytes) $(date -u +%T)"
    if ! curl -fL --retry 5 --retry-delay 5 -C - -o "${MODEL_DIR}/$f" "$url"; then
        echo "FATAL: could not fetch $f from $repo"
        exit 1
    fi
    echo "weights: $f done $(date -u +%T), $(stat -c %s "${MODEL_DIR}/$f") bytes"
}
fetch "$MMPROJ_REPO" "$MMPROJ_FILE"
fetch "$MODEL_REPO" "$MODEL_FILE"
echo "model download complete"

# ── 5. llama-server ──────────────────────────────────────────────────────────
CTX_SIZE="${CTX_SIZE:-32768}"
PARALLEL="${PARALLEL:-2}"
KV_TYPE="${KV_TYPE:-q8_0}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-1024}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
SPEC_ARGS=()
if [ "$SPEC_DRAFT_N_MAX" != "0" ]; then
    # The MTP head drafts one token ahead and the trunk verifies it in a 2-token batch.
    # GGML_CUDA_BATCH_INVARIANT makes that batch reduce in the same order as a single
    # token, so the output is bit-identical to running without the head (kernel branch).
    export GGML_CUDA_BATCH_INVARIANT=1
    SPEC_ARGS=(--spec-type draft-mtp --spec-draft-n-max "$SPEC_DRAFT_N_MAX")
    spec_desc="MTP head on, draft ${SPEC_DRAFT_N_MAX}"
else
    spec_desc="MTP head off"
fi
EXTRA_ARGS=()
if [ -n "${LLAMA_EXTRA_ARGS:-}" ]; then
    eval "EXTRA_PARSED=($LLAMA_EXTRA_ARGS)"
    EXTRA_ARGS+=("${EXTRA_PARSED[@]}")
fi
echo "launching llama-server on 127.0.0.1:8001 (serving prism-ml/ternary-bonsai-2-27b, ctx ${CTX_SIZE} over ${PARALLEL} slots, KV ${KV_TYPE}, image max ${IMAGE_MAX_TOKENS} tokens, ${spec_desc}, reasoning ${REASONING_EFFORT})..."
exec /app/llama/bin/llama-server \
    -m "${MODEL_DIR}/${MODEL_FILE}" \
    --mmproj "${MODEL_DIR}/${MMPROJ_FILE}" \
    --alias prism-ml/ternary-bonsai-2-27b \
    --host 127.0.0.1 --port 8001 \
    -ngl 99 -fa on \
    -c "${CTX_SIZE}" -np "${PARALLEL}" \
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}" \
    --image-max-tokens "${IMAGE_MAX_TOKENS}" \
    --jinja \
    --reasoning-effort "${REASONING_EFFORT}" \
    --temp "${TEMP:-0.6}" --min-p "${MIN_P:-0.05}" --repeat-penalty "${REPEAT_PENALTY:-1.05}" \
    --metrics \
    "${SPEC_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
