# salad-vlm-llama — Qwen3.8-27B (Q6_K GGUF) on llama.cpp, RTX 5090, for Salad.
#
# Why llama.cpp and Q6_K (goodlux, 2026-09-18): the 8-bit weights under vLLM left the
# 5090 a 2,048-token window (0.6 GiB of cache at vLLM's ~190 KB/token). Q6_K is 22 GB,
# llama.cpp books 8-bit KV at ~34 KB/token on this model, so the same card gets a real
# window and several slots. Weights are fetched at boot (22.9 GB), not baked.
#
# The build runs with bare kaniko on a RunPod pod whose image IS this FROM (bare kaniko
# unpacks the base over the live host). CUDA 12.8 knows sm_120 (Blackwell).
FROM docker.io/nvidia/cuda:12.8.1-runtime-ubuntu24.04

ARG TAILSCALE_VERSION=1.102.3
ARG LLAMA_TAG=server-cuda-b11028

ENV DEBIAN_FRONTEND=noninteractive \
    LD_LIBRARY_PATH=/app/llama:/usr/local/cuda/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
        nginx apache2-utils ca-certificates curl pciutils libgomp1 libcurl4 \
    && curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" | tar -xz -C /tmp \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale  /usr/local/bin/tailscale \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled \
    && rm -rf /tmp/tailscale_* /var/lib/apt/lists/*

# The stock llama.cpp server build (CUDA 12.8, all backends as shared libs) — binaries only.
COPY --from=ghcr.io/ggml-org/llama.cpp:server-cuda-b11028 /app /app/llama

WORKDIR /app
RUN mkdir -p /app/models /var/lib/tailscale /run/tailscale /etc/nginx /var/log \
    && /app/llama/llama-server --version

COPY nginx.conf /etc/nginx/vlm.conf
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
