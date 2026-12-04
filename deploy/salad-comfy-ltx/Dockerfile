# salad-comfy-ltx — ComfyUI with LTX-2.5 (Lightricks' 22B video-and-audio model) for an
# RTX 5090 on Salad, used ad hoc for video while clxbox's 4090 stays on image renders
# (goodlux, 2026-11-08).
#
# Same ComfyUI commit, torch build and flags as the clxbox install that was measured on
# 2026-11-08 (v0.44.0 at bdb0816a, torch 2.14.1+cu130, Python 3.12), so the 5090 numbers
# compare against the 4090's. gcc and the Python headers are there because Triton (used by
# comfy-kitchen) compiles small launchers on first use; without them the first clip fails
# with "Failed to find C compiler" (comfy-ltx-v1.0 on a Salad 5090, 2026-11-09).
# torch cu130 needs an NVIDIA driver 580 or newer; the entrypoint rejects an older host
# so Salad moves the replica elsewhere.
#
# The models (~46 GB) are NOT in the image: Salad caps images at 35 GB compressed and
# int8 weights barely compress. The entrypoint fetches them from Hugging Face on boot
# (LTX-2.5 is gated, so the group carries an HF_TOKEN for an account that accepted it).
#
# The build runs with bare kaniko on a RunPod pod whose image IS this FROM.
FROM docker.io/nvidia/cuda:13.0.2-base-ubuntu24.04

ARG TAILSCALE_VERSION=1.102.3
ARG COMFY_COMMIT=bdb0816a
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/app/venv \
    PATH=/app/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev gcc libc6-dev \
        git nginx apache2-utils ca-certificates curl pciutils \
        libgl1 libglib2.0-0 \
    && curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" | tar -xz -C /tmp \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale  /usr/local/bin/tailscale \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled \
    && rm -rf /tmp/tailscale_* /var/lib/apt/lists/*

RUN git clone https://github.com/comfyanonymous/ComfyUI.git /app/ComfyUI \
    && cd /app/ComfyUI && git checkout "${COMFY_COMMIT}" && rm -rf .git \
    && python3.12 -m venv /app/venv \
    && pip install --no-cache-dir "torch==${TORCH_VERSION}" torchvision torchaudio --index-url "${TORCH_INDEX}" \
    && pip install --no-cache-dir -r /app/ComfyUI/requirements.txt \
    && mkdir -p /var/lib/tailscale /run/tailscale /var/log

WORKDIR /app/ComfyUI

# Run every tool the entrypoint needs, here, so a broken image fails the BUILD instead of
# restart-looping on a rented GPU. `command -v` is not the test; each one has to RUN.
RUN curl --version >/dev/null \
    && gcc --version >/dev/null \
    && test -f /usr/include/python3.12/Python.h \
    && nginx -v \
    && tailscale --version >/dev/null \
    && tailscaled --version >/dev/null \
    && htpasswd -nb probe probe >/dev/null \
    && python -c "import torch, torchvision, torchaudio, comfy_kitchen, av; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    && python main.py --help >/dev/null \
    && python main.py --help | grep -q -- --use-ck-attention \
    && python main.py --help | grep -q -- --disable-comfy-compiler \
    && echo "image self-check: curl, gcc, nginx, tailscale, htpasswd, torch and ComfyUI all run"

# 2026-11-21 goodlux: POST /delete_file, so callers can remove the files they uploaded and rendered
COPY delete_file /app/ComfyUI/custom_nodes/delete_file
COPY nginx.conf /etc/nginx/comfy.conf
COPY entrypoint.sh /entrypoint.sh
COPY fetch_models.py /app/fetch_models.py
RUN chmod +x /entrypoint.sh /app/fetch_models.py

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
