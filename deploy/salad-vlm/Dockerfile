# Dockerfile for salad-vlm — Qwen3.8-27B FP8 on RTX 5090 (Blackwell sm_120)
#
# FROM is the RunPod pod image the build runs on (arke/deploy/salad/RUNBOOK.md rule 1:
# bare kaniko unpacks the base over the live host, so base == host or the pod dies).
# torch 2.8 / cu128 comes pre-installed in /usr/local/bin/python.
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ARG TAILSCALE_VERSION=1.102.3

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    VLLM_USE_FLASHINFER=0 \
    VLLM_ATTENTION_BACKEND=TRITON_ATTN \
    VLLM_WSL2_ENABLE_PIN_MEMORY=1 \
    VLLM_USE_V2_MODEL_RUNNER=0

# Install system dependencies, tailscale static binary, nginx
RUN apt-get update && apt-get install -y --no-install-recommends \
        nginx apache2-utils ca-certificates curl pciutils \
    && curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" | tar -xz -C /tmp \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale  /usr/local/bin/tailscale \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled \
    && rm -rf /tmp/tailscale_* /var/lib/apt/lists/*

# Install vLLM & multimodal serving dependencies into /usr/local/bin/python
RUN /usr/local/bin/python -m pip install --no-cache-dir \
        "vllm>=0.26.1" \
        "transformers>=5.8.0" \
        "qwen-vl-utils>=0.0.14" \
        accelerate \
        hf_transfer \
        "huggingface_hub[cli]"

# Setup application directories
WORKDIR /app
RUN mkdir -p /app/models /var/lib/tailscale /run/tailscale /etc/nginx

COPY nginx.conf /etc/nginx/vlm.conf
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]
