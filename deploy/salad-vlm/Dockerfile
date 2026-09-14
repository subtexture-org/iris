# Dockerfile for salad-vlm — Qwen3.8-27B FP8 on RTX 5090 (Blackwell sm_120)
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    VLLM_FLASH_ATTN_VERSION=2 \
    HF_HUB_ENABLE_HF_TRANSFER=1

# Install system dependencies, tailscale, nginx
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    gnupg \
    lsb-release \
    nginx \
    apache2-utils \
    git \
    pciutils \
    python3 \
    python3-pip \
    python3-venv \
    && curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.noarmor.gpg | tee /usr/share/keyrings/tailscale-archive-keyring.gpg >/dev/null \
    && curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.tailscale-keyring.list | tee /etc/apt/sources.list.d/tailscale.list \
    && apt-get update && apt-get install -y --no-install-recommends tailscale \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch & vLLM with sm_120 support
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python3 -m pip install --no-cache-dir \
        torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
    && python3 -m pip install --no-cache-dir \
        "vllm>=0.26.1" \
        "transformers>=5.8.0" \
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
