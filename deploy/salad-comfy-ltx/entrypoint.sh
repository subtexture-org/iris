#!/usr/bin/env bash
# salad-comfy-ltx entrypoint — hardware guard, tailnet join, nginx, models, ComfyUI.
#
# Reached over the tailnet only (tag:ltx), like the forge, percept and vlm nodes: no
# public gateway and no password (goodlux, 2026-11-09). COMFY_API_AUTH puts Basic auth
# back in front for a group that does have a public gateway; without it, a tailnet key
# is required so the interface is never open to the internet.
#
# Environment variables:
#   TS_AUTHKEY        tailnet key tagged tag:ltx (required unless COMFY_API_AUTH is set)
#   COMFY_API_AUTH    optional user:pass for Basic auth on the whole interface
#   HF_TOKEN          Hugging Face token of an account that accepted the LTX-2.5 licence (required)
#   MIN_VRAM_MIB      default 30000 (RTX 5090 32 GB guard)
#   MIN_DRIVER        default 580 (torch cu130's floor)
#   TRANSFORMER       int8 (default, the file clxbox runs) or nvfp4 (Blackwell-only 4-bit file)
#   PROMPT_ENHANCER   1 (default) fetches Gemma 4 E2B for the template's prompt_enhance switch
#   TS_TAG            default tag:ltx
#   TS_DEBUG_MTU      1150 on Salad (prevents WireGuard packet drop)
#   COMFY_EXTRA_ARGS  anything else for main.py, eval'd into the arg list
#
# Outputs live on the node's disk only. A Salad machine can be swapped at any time, and
# what it made goes with it: download each clip when it finishes.

set -euo pipefail
mkdir -p /var/log
exec > >(tee -a /var/log/comfy.log) 2>&1
echo "=== salad-comfy-ltx boot $(date -u +%FT%TZ) ==="

# ── 0. Every tool this script needs ──────────────────────────────────────────
missing=""
for c in nvidia-smi tailscale tailscaled nginx htpasswd curl python; do
    command -v "$c" >/dev/null 2>&1 || missing="$missing $c(absent)"
done
curl --version >/dev/null 2>&1 || missing="$missing curl(will-not-run)"
nginx -v >/dev/null 2>&1 || missing="$missing nginx(will-not-run)"
if [ -n "$missing" ]; then
    echo "FATAL: the image is missing:$missing — rebuild it (see deploy/salad-comfy-ltx/Dockerfile)"
    exit 1
fi

# ── 1. Hardware: card size and driver ────────────────────────────────────────
nvidia-smi || { echo "FATAL: no GPU visible"; exit 1; }
MIN_VRAM_MIB="${MIN_VRAM_MIB:-30000}"
MIN_DRIVER="${MIN_DRIVER:-580}"
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    echo "FATAL: node VRAM ${vram}MiB < required ${MIN_VRAM_MIB}MiB, rejecting"
    exit 1
fi
if [ "${driver%%.*}" -lt "$MIN_DRIVER" ]; then
    echo "FATAL: driver ${driver} < ${MIN_DRIVER} — torch cu130 cannot use this card, rejecting"
    exit 1
fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${vram} MiB, driver ${driver}"
echo "host memory: $(awk '/MemTotal/{printf "%d MB total", $2/1024}' /proc/meminfo), $(awk '/MemAvailable/{printf "%d MB available", $2/1024}' /proc/meminfo)"
echo "disk: $(df -h /app | tail -1)"
( while true; do
    echo "mem $(date -u +%T) used=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print int((t-a)/1024)}' /proc/meminfo)MB gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)MiB"
    sleep 60
  done ) &

if [ -z "${COMFY_API_AUTH:-}" ] && [ -z "${TS_AUTHKEY:-}" ]; then
    echo "FATAL: neither TS_AUTHKEY nor COMFY_API_AUTH is set — refusing to serve ComfyUI unprotected"
    exit 1
fi
: "${HF_TOKEN:?FATAL: HF_TOKEN is required (LTX-2.5 is a gated repo)}"

# ── 2. Tailnet join ─────────────────────────────────────────────────
if [ -n "${TS_AUTHKEY:-}" ]; then
    TS_SOCK=/run/tailscale/tailscaled.sock
    tailscaled --tun=userspace-networking --state=/var/lib/tailscale/tailscaled.state \
               --socket="$TS_SOCK" >/tmp/tailscaled.log 2>&1 &
    for i in $(seq 1 30); do tailscale --socket="$TS_SOCK" status >/dev/null 2>&1 && break; sleep 1; done
    TS_HOST="ltx-${SALAD_MACHINE_ID:-$(hostname)}"
    if ! tailscale --socket="$TS_SOCK" up --authkey="$TS_AUTHKEY" --hostname="${TS_HOST:0:63}" \
            --advertise-tags="${TS_TAG:-tag:ltx}" --accept-dns=false --accept-routes=false; then
        echo "FATAL: tailscale up failed"; tail -20 /tmp/tailscaled.log; exit 1
    fi
    echo "tailnet connected: $(tailscale --socket="$TS_SOCK" ip -4) as ${TS_HOST:0:63}"
else
    echo "no TS_AUTHKEY — reachable through the Salad Container Gateway only, behind Basic auth"
fi

# ── 3. nginx: the password only when COMFY_API_AUTH is set ───────────────────
if [ -n "${COMFY_API_AUTH:-}" ]; then
    htpasswd -bc /etc/nginx/.htpasswd "${COMFY_API_AUTH%%:*}" "${COMFY_API_AUTH#*:}" >/dev/null 2>&1 \
        || { echo "FATAL: could not write htpasswd"; exit 1; }
    chmod 644 /etc/nginx/.htpasswd
    echo "nginx: Basic auth on"
else
    sed -i '/auth_basic/d' /etc/nginx/comfy.conf
    echo "nginx: no password (tailnet only)"
fi
nginx -t -c /etc/nginx/comfy.conf || { echo "FATAL: nginx config test failed"; exit 1; }
nginx -c /etc/nginx/comfy.conf -g 'daemon off;' &
echo "nginx on port 8000"

# ── 4. Models: fetched with resume, each checked against its exact size ──────
M=/app/ComfyUI/models
LTX=https://huggingface.co/Lightricks/LTX-2.5/resolve/main
case "${TRANSFORMER:-int8}" in
    int8)  TF=ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors; TF_SIZE=21504034224 ;;
    nvfp4) TF=ltx-2.5-22b-distilled-transformer-nvfp4.safetensors;              TF_SIZE=18721548408 ;;
    *) echo "FATAL: TRANSFORMER must be int8 or nvfp4, not ${TRANSFORMER}"; exit 1 ;;
esac
# dest|url|bytes — sizes as published on Hugging Face and verified on clxbox, 2026-11-08
FILES=(
  "diffusion_models/$TF|$LTX/diffusion_models/$TF|$TF_SIZE"
  "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors|$LTX/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors|15372969374"
  "vae/ltx-2.5-video-vae-bf16.safetensors|$LTX/vae/ltx-2.5-video-vae-bf16.safetensors|1472223346"
  "vae/ltx-2.5-audio-vae-bf16.safetensors|$LTX/vae/ltx-2.5-audio-vae-bf16.safetensors|364866540"
  "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors|$LTX/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors|995778752"
  "loras/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors|https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors|654465352"
)
if [ "${PROMPT_ENHANCER:-1}" = "1" ]; then
  FILES+=("text_encoders/gemma4_e2b_it_int8_convrot.safetensors|https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_e2b_it_int8_convrot.safetensors|5199997904")
fi
t0=$(date +%s)
for spec in "${FILES[@]}"; do
    IFS='|' read -r dest url want <<< "$spec"
    mkdir -p "$M/$(dirname "$dest")"
    have=$(stat -c %s "$M/$dest" 2>/dev/null || echo 0)
    if [ "$have" = "$want" ]; then echo "model: $dest present"; continue; fi
    echo "model: fetching $dest ($want bytes) $(date -u +%T)"
    curl -fL --retry 5 --retry-delay 5 -C - -H "Authorization: Bearer ${HF_TOKEN}" -o "$M/$dest" "$url" \
        || { echo "FATAL: could not fetch $dest"; exit 1; }
    have=$(stat -c %s "$M/$dest")
    [ "$have" = "$want" ] || { echo "FATAL: $dest is $have bytes, expected $want"; exit 1; }
    echo "model: $dest done $(date -u +%T)"
done
echo "models complete in $(( $(date +%s) - t0 )) s"

# ── 5. ComfyUI, with clxbox's flags ──────────────────────────────────────────
EXTRA_ARGS=()
if [ -n "${COMFY_EXTRA_ARGS:-}" ]; then eval "EXTRA_ARGS=($COMFY_EXTRA_ARGS)"; fi
echo "launching ComfyUI on 127.0.0.1:8188 (transformer ${TRANSFORMER:-int8})"
exec python main.py --listen 127.0.0.1 --port 8188 \
    --use-ck-attention --disable-comfy-compiler --disable-auto-launch \
    "${EXTRA_ARGS[@]}"
