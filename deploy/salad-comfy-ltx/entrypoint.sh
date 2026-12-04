#!/usr/bin/env bash
# Clip node entrypoint — hardware guard, tailnet join, nginx, models, ComfyUI.
#
# Every line a person needs is prefixed "stage:", "fetch:" or "STOP:", so the Salad log
# view can be filtered to them (text_log startswith "stage:"). The stages, in order:
#   stage: boot, stage: hardware ok, stage: tailnet joined, stage: downloading models,
#   stage: models ready after N min, stage: starting ComfyUI, stage: ready for clips after N min
# A machine that cannot work says why on one "STOP:" line, then asks Salad for a
# different machine (instance metadata service, POST /v1/reallocate); Salad keeps a
# machine given up this way out of the group for 48 hours. A plain exit can bring the
# container back on the SAME machine without the files it had downloaded.
#
# Names seen outside our tailnet (the Salad group, the image tag, the tailnet hostname,
# these log lines) carry the code NODE_CODE, not the software's name.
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
#   NODE_CODE         default mvx; the tailnet hostname is <NODE_CODE>-<machine id>
#   RANGES            connections per model file (default 8)
#   SLOW_CHECK_MIN    minutes of downloading before judging the machine's speed (default 10)
#   SLOW_LIMIT_MIN    reallocate if the download would take longer than this in total (default 60)
#   FETCH_DEADLINE_MIN  hard stop for the whole download (default 180)
#   REALLOCATE        1 (default): give up a machine that cannot work; 0: just stop and log
#
# Outputs live on the node's disk only. A Salad machine can be swapped at any time, and
# what it made goes with it: download each clip when it finishes.

set -euo pipefail
mkdir -p /var/log
exec > >(tee -a /var/log/comfy.log) 2>&1
NODE_CODE="${NODE_CODE:-mvx}"
T_BOOT=$(date +%s)
mins() { echo $(( ( $(date +%s) - T_BOOT + 30 ) / 60 )); }
echo "stage: boot ${NODE_CODE} $(date -u +%FT%TZ), machine ${SALAD_MACHINE_ID:-unknown}"

# Give this machine back to Salad with a reason, instead of exiting into a restart loop.
give_up() {
    echo "STOP: $1"
    if [ "${REALLOCATE:-1}" = "1" ]; then
        echo "stage: asking Salad for a different machine"
        curl -s -m 20 -X POST -H "Metadata: true" -H "Content-Type: application/json" \
             -d "{\"reason\": \"$(echo "$1" | tr -d '"' | cut -c1-200)\"}" \
             http://169.254.169.254/v1/reallocate || true
        echo
        sleep 30      # Salad moves the instance and keeps this machine out for 48 hours
    fi
    exit 1
}

# ── 0. Every tool this script needs ──────────────────────────────────────────
missing=""
for c in nvidia-smi tailscale tailscaled nginx htpasswd curl python; do
    command -v "$c" >/dev/null 2>&1 || missing="$missing $c(absent)"
done
curl --version >/dev/null 2>&1 || missing="$missing curl(will-not-run)"
nginx -v >/dev/null 2>&1 || missing="$missing nginx(will-not-run)"
if [ -n "$missing" ]; then
    echo "STOP: the image is missing:$missing — rebuild it"
    exit 1
fi

# ── 1. Hardware: card size and driver ────────────────────────────────────────
nvidia-smi >/dev/null 2>&1 || give_up "no GPU visible on this machine"
MIN_VRAM_MIB="${MIN_VRAM_MIB:-30000}"
MIN_DRIVER="${MIN_DRIVER:-580}"
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    give_up "GPU memory ${vram} MiB is below the ${MIN_VRAM_MIB} MiB this job needs"
fi
if [ "${driver%%.*}" -lt "$MIN_DRIVER" ]; then
    give_up "NVIDIA driver ${driver} is older than ${MIN_DRIVER}, which this image needs"
fi
mem_total=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
disk_free=$(df -BG --output=avail /app | tail -1 | tr -dc 0-9)
echo "stage: hardware ok: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${vram} MiB GPU, driver ${driver}, ${mem_total} MB memory, ${disk_free} GB disk free"
# A clip holds about 40 GB in ComfyUI and 53 GB on the whole machine (clxbox and a Salad
# 4090, both measured); the models need 46 GB of disk.
[ "${mem_total}" -ge 56000 ] || give_up "only ${mem_total} MB memory; a clip needs about 53 GB"
[ "${disk_free}" -ge 48 ] || give_up "only ${disk_free} GB disk free; the models need 46 GB"
# One line every 5 minutes for the life of the container: memory, GPU memory and disk.
( while true; do
    sleep 300
    echo "stage: health $(mins) min after boot: memory used $(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print int((t-a)/1024)}' /proc/meminfo) of ${mem_total} MB, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1) of ${vram} MiB, disk free $(df -BG --output=avail /app | tail -1 | tr -dc 0-9) GB"
  done ) &

if [ -z "${COMFY_API_AUTH:-}" ] && [ -z "${TS_AUTHKEY:-}" ]; then
    echo "STOP: neither TS_AUTHKEY nor COMFY_API_AUTH is set; refusing to serve unprotected"
    exit 1
fi
: "${HF_TOKEN:?STOP: HF_TOKEN is required (the model repo is gated)}"

# ── 2. Tailnet join ─────────────────────────────────────────────────
if [ -n "${TS_AUTHKEY:-}" ]; then
    TS_SOCK=/run/tailscale/tailscaled.sock
    tailscaled --tun=userspace-networking --state=/var/lib/tailscale/tailscaled.state \
               --socket="$TS_SOCK" >/tmp/tailscaled.log 2>&1 &
    for i in $(seq 1 30); do tailscale --socket="$TS_SOCK" status >/dev/null 2>&1 && break; sleep 1; done
    TS_HOST="${NODE_CODE}-${SALAD_MACHINE_ID:-$(hostname)}"
    if ! ts_err=$(tailscale --socket="$TS_SOCK" up --authkey="$TS_AUTHKEY" --hostname="${TS_HOST:0:63}" \
            --advertise-tags="${TS_TAG:-tag:ltx}" --accept-dns=false --accept-routes=false 2>&1); then
        # A rejected key is the same on every machine: say so, and do not reallocate.
        echo "STOP: could not join the tailnet: ${ts_err}"
        case "$ts_err" in *"invalid key"*|*"not valid"*|*"expired"*)
            echo "STOP: the Tailscale auth key (TS_AUTHKEY) was rejected; make a new tagged key and update the group" ;;
        esac
        tail -5 /tmp/tailscaled.log
        sleep 600; exit 1
    fi
    echo "stage: tailnet joined as ${TS_HOST:0:63} ($(tailscale --socket="$TS_SOCK" ip -4)) after $(mins) min"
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
nginx -t -q -c /etc/nginx/comfy.conf || { echo "STOP: nginx config test failed"; exit 1; }
nginx -c /etc/nginx/comfy.conf -g 'daemon off;' &
echo "stage: web front on port 8000 (answers 502 until ComfyUI is up)"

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
MANIFEST=/tmp/models.manifest
printf '%s\n' "${FILES[@]}" > "$MANIFEST"
echo "stage: downloading models ($(( $(awk -F'|' '{s+=$3}END{print int(s/1e9)}' "$MANIFEST") )) GB) after $(mins) min"
# Judge the machine's speed after SLOW_CHECK_MIN minutes: if the rest would take longer
# than SLOW_LIMIT_MIN in total, this machine's connection is the problem; give it up.
MODELS_DIR="$M" python /app/fetch_models.py "$MANIFEST" &
FETCH_PID=$!
( sleep $(( ${SLOW_CHECK_MIN:-10} * 60 ))
  kill -0 "$FETCH_PID" 2>/dev/null || exit 0
  have=$(du -sb "$M" | cut -f1)
  want=$(awk -F'|' '{s+=$3}END{printf "%d", s}' "$MANIFEST")
  per_min=$(( have / ${SLOW_CHECK_MIN:-10} ))
  [ "$per_min" -gt 0 ] || per_min=1
  total_min=$(( want / per_min ))
  if [ "$total_min" -gt "${SLOW_LIMIT_MIN:-60}" ]; then
      echo "stage: download too slow: $(( per_min / 1000000 )) MB per min would take ${total_min} min, limit ${SLOW_LIMIT_MIN:-60}" > /tmp/slow
      kill "$FETCH_PID"
  fi ) &
SLOW_PID=$!
set +e; wait "$FETCH_PID"; rc=$?; set -e
kill "$SLOW_PID" 2>/dev/null || true
if [ -s /tmp/slow ]; then
    cat /tmp/slow
    give_up "this machine downloads too slowly to be useful; $(cat /tmp/slow | sed 's/^stage: //')"
fi
case $rc in
    0) ;;
    3) give_up "the download did not finish within ${FETCH_DEADLINE_MIN:-180} min" ;;
    4) give_up "not enough disk for the models" ;;
    *) give_up "the model download failed (exit $rc)" ;;
esac
echo "stage: models ready after $(mins) min"

# ── 5. ComfyUI, with clxbox's flags ──────────────────────────────────────────
EXTRA_ARGS=()
if [ -n "${COMFY_EXTRA_ARGS:-}" ]; then eval "EXTRA_ARGS=($COMFY_EXTRA_ARGS)"; fi
echo "stage: starting ComfyUI after $(mins) min"
# Announce readiness once ComfyUI answers; the group's startup probe reads the same /healthz.
( for i in $(seq 1 180); do
      if curl -sf -m 5 -o /dev/null http://127.0.0.1:8000/healthz; then
          echo "stage: ready for clips after $(mins) min"; exit 0
      fi
      sleep 5
  done
  echo "stage: ComfyUI has not answered 15 min after starting" ) &
exec python main.py --listen 127.0.0.1 --port 8188 \
    --use-ck-attention --disable-comfy-compiler --disable-auto-launch \
    "${EXTRA_ARGS[@]}"
