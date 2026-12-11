#!/usr/bin/env bash
# Colab clip node: ComfyUI with full-precision LTX-2.5 on a Colab GPU, joined to the
# tailnet as a clip server that Arke finds the same way it finds the Salad clip nodes
# (tailnet hostname starting "ltx-", ComfyUI on port 8000).
#
# Colab runs no custom image, so this script does on the VM what the Salad image does at
# build time and boot. It is safe to run again: every step checks what is already there.
#
# Weights: the bf16 transformer (42 GB) and the bf16 Gemma text encoder (26 GB) instead of
# the int8 files a 24 GB card needs. The caller's workflow names the int8 files, so each
# int8 name is a symlink to its bf16 file; the graph is otherwise unchanged. A card with
# less than 75 GB keeps the int8 files (WEIGHTS=int8).
#
# Run on the VM as root, from the folder holding this script, fetch_models.py and
# delete_file.py, with HF_TOKEN and TS_AUTHKEY in the environment.
#
# Environment:
#   HF_TOKEN      Hugging Face token of an account that accepted the LTX-2.5 licence (required)
#   TS_AUTHKEY    tailnet key that may tag tag:ltx (required)
#   NODE_NAME     tailnet hostname (default ltx-colab-<gpu>); must start with "ltx-" for Arke
#   WEIGHTS       bf16 (default when the card has 75 GB or more) or int8
#   ROOT          install folder (default /content/clipnode)
#
# Log lines a person needs start with "stage:" or "STOP:". ComfyUI logs to $ROOT/comfy.log.
set -euo pipefail
trap 'echo "STOP: setup failed at line $LINENO"' ERR
HERE="$(cd "$(dirname "$0")" && pwd)"
# Colab's kernel environment sends uv installs to the system Python and puts its own
# modules on PYTHONPATH; neither belongs in this node's venv.
unset UV_SYSTEM_PYTHON PYTHONPATH
ROOT="${ROOT:-/content/clipnode}"
COMFY_COMMIT=bdb0816a
TORCH_VERSION=2.14.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130
TAILSCALE_VERSION=1.102.3
T0=$(date +%s)
mins() { echo $(( ( $(date +%s) - T0 + 30 ) / 60 )); }
stop() { echo "STOP: $1"; exit 1; }

: "${HF_TOKEN:?STOP: HF_TOKEN is required (the model repo is gated)}"
: "${TS_AUTHKEY:?STOP: TS_AUTHKEY is required (the node is reached over the tailnet only)}"
mkdir -p "$ROOT"

# ── 1. Hardware ───────────────────────────────────────────────────────────────
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
mem=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
disk=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
echo "stage: hardware: ${gpu}, ${vram} MiB GPU, driver ${driver}, ${mem} MB memory, ${disk} GB disk free"
[ "${driver%%.*}" -ge 580 ] || stop "driver ${driver} is older than 580, which torch cu130 needs"
WEIGHTS="${WEIGHTS:-$([ "$vram" -ge 75000 ] && echo bf16 || echo int8)}"
echo "stage: weights ${WEIGHTS}"

# ── 2. Tailnet: a kernel TUN device when the VM allows one, else userspace ────
# Userspace networking moved a start image at about 18 KB/s; a kernel device is tried
# first. In kernel mode ComfyUI must listen on the tailnet address itself (LISTEN below).
if ! command -v tailscaled >/dev/null; then
    curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" | tar -xz -C /tmp
    install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/
fi
TS="tailscale --socket=/run/tailscale/tailscaled.sock"
TUN_MODE=userspace
if ! $TS status >/dev/null 2>&1; then
    mkdir -p /var/lib/tailscale /run/tailscale /dev/net
    [ -c /dev/net/tun ] || mknod /dev/net/tun c 10 200 2>/dev/null || true
    if [ "${TS_TUN:-kernel}" = kernel ] && [ -c /dev/net/tun ]; then
        setsid nohup tailscaled --tun=tailscale0 --state=/var/lib/tailscale/tailscaled.state \
              --socket=/run/tailscale/tailscaled.sock >"$ROOT/tailscaled.log" 2>&1 &
        for i in $(seq 1 15); do $TS status >/dev/null 2>&1 && break; sleep 1; done
        if ip link show tailscale0 >/dev/null 2>&1; then
            TUN_MODE=kernel
        else
            pkill -x tailscaled || true; sleep 2
        fi
    fi
    if [ "$TUN_MODE" = userspace ]; then
        # 1150: the same packet size the Salad nodes need.
        TS_DEBUG_MTU="${TS_DEBUG_MTU:-1150}" setsid nohup tailscaled --tun=userspace-networking \
              --state=/var/lib/tailscale/tailscaled.state \
              --socket=/run/tailscale/tailscaled.sock >"$ROOT/tailscaled.log" 2>&1 &
        for i in $(seq 1 30); do $TS status >/dev/null 2>&1 && break; sleep 1; done
    fi
else
    ip link show tailscale0 >/dev/null 2>&1 && TUN_MODE=kernel
fi
echo "stage: tailnet device: ${TUN_MODE}"
slug=$(echo "$gpu" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9' '-' | tr -s '-' | sed 's/^-//;s/-$//' | cut -c1-30)
NODE_NAME="${NODE_NAME:-ltx-colab-${slug}}"
$TS up --authkey="$TS_AUTHKEY" --hostname="$NODE_NAME" --advertise-tags=tag:ltx \
       --accept-dns=false --accept-routes=false >/dev/null \
    || stop "could not join the tailnet; see $ROOT/tailscaled.log"
echo "stage: tailnet joined as ${NODE_NAME} ($($TS ip -4)) after $(mins) min"

# ── 3. ComfyUI at the commit the other clip nodes run, in its own venv ────────
# Colab's environment can point uv at the system Python, so every uv call names the venv's
# interpreter explicitly, and the venv only counts as installed once torch imports from it.
if ! "$ROOT/venv/bin/python" -c "import torch" 2>/dev/null; then
    command -v uv >/dev/null || pip install -q uv
    [ -d "$ROOT/ComfyUI" ] || { git clone -q https://github.com/comfyanonymous/ComfyUI.git "$ROOT/ComfyUI" \
                                && git -C "$ROOT/ComfyUI" checkout -q "$COMFY_COMMIT"; }
    rm -rf "$ROOT/venv" "$ROOT/venv.tmp"
    env -u UV_SYSTEM_PYTHON -u UV_PYTHON uv venv -q -p 3.12 "$ROOT/venv.tmp"
    VPY="$ROOT/venv.tmp/bin/python"
    env -u UV_SYSTEM_PYTHON uv pip install -q --python "$VPY" "torch==${TORCH_VERSION}" torchvision torchaudio --index-url "$TORCH_INDEX"
    env -u UV_SYSTEM_PYTHON uv pip install -q --python "$VPY" -r "$ROOT/ComfyUI/requirements.txt"
    mv "$ROOT/venv.tmp" "$ROOT/venv"
fi
mkdir -p "$ROOT/ComfyUI/custom_nodes/delete_file"
cp "$HERE/delete_file.py" "$ROOT/ComfyUI/custom_nodes/delete_file/__init__.py"
"$ROOT/venv/bin/python" -c "import torch; assert torch.cuda.is_available(); print('stage: torch', torch.__version__, 'cuda', torch.version.cuda)" \
    || stop "torch does not import or sees no GPU in $ROOT/venv"
echo "stage: ComfyUI installed after $(mins) min"

# ── 4. Models ────────────────────────────────────────────────────────────────
M="$ROOT/ComfyUI/models"
LTX=https://huggingface.co/Lightricks/LTX-2.5/resolve/main
TF_INT8=ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
TE_INT8=gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
if [ "$WEIGHTS" = bf16 ]; then
    TF=ltx-2.5-22b-distilled-transformer-bf16.safetensors;  TF_SIZE=42018190584
    TE=gemma4-12b-with-proj-ltx-2.5-bf16.safetensors;       TE_SIZE=26263858182
else
    TF=$TF_INT8; TF_SIZE=21504034224
    TE=$TE_INT8; TE_SIZE=15372969374
fi
cat > "$ROOT/models.manifest" <<EOF
diffusion_models/$TF|$LTX/diffusion_models/$TF|$TF_SIZE
text_encoders/$TE|$LTX/text_encoders/$TE|$TE_SIZE
vae/ltx-2.5-video-vae-bf16.safetensors|$LTX/vae/ltx-2.5-video-vae-bf16.safetensors|1472223346
vae/ltx-2.5-audio-vae-bf16.safetensors|$LTX/vae/ltx-2.5-audio-vae-bf16.safetensors|364866540
latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors|$LTX/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors|995778752
EOF
echo "stage: fetching models after $(mins) min"
MODELS_DIR="$M" RANGES=16 FETCH_DEADLINE_MIN=60 "$ROOT/venv/bin/python" "$HERE/fetch_models.py" "$ROOT/models.manifest" \
    || stop "model download failed"
if [ "$WEIGHTS" = bf16 ]; then
    ln -sfn "$TF" "$M/diffusion_models/$TF_INT8"
    ln -sfn "$TE" "$M/text_encoders/$TE_INT8"
    echo "stage: int8 names point at the bf16 files"
fi
echo "stage: models ready after $(mins) min"

# ── 5. ComfyUI on port 8000: localhost in userspace mode (tailscaled hands it the
#       tailnet's connections), the tailnet address too in kernel mode ──
LISTEN=127.0.0.1
[ "$TUN_MODE" = kernel ] && LISTEN="127.0.0.1,$($TS ip -4)"
if ! curl -sf -m 3 -o /dev/null http://127.0.0.1:8000/queue; then
    cd "$ROOT/ComfyUI"
    setsid nohup "$ROOT/venv/bin/python" main.py --listen "$LISTEN" --port 8000 \
          --use-ck-attention --disable-comfy-compiler --disable-auto-launch \
          >"$ROOT/comfy.log" 2>&1 &
    for i in $(seq 1 120); do curl -sf -m 3 -o /dev/null http://127.0.0.1:8000/queue && break; sleep 5; done
fi
curl -sf -m 3 -o /dev/null http://127.0.0.1:8000/queue || stop "ComfyUI did not answer; see $ROOT/comfy.log"
echo "stage: ready for clips after $(mins) min as ${NODE_NAME}"
