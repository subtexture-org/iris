# salad-vlm-bonsai — Ternary Bonsai 2 27B (PrismML's 1.75-bit Qwen3.8-27B, 7.0 GB with the
# MTP head) on the PrismML llama.cpp fork, for a 12 GB RTX 3060 on Salad.
#
# Why (goodlux, 2026-09-22): the same 27B that runs on the 5090 as a 22 GB Q6_K, packed
# ternary into 6 GB, fits the most common 12 GB card at a fifth of the hourly price.
# Exploratory — not a replacement for the Q6_K image until measured against it.
#
# Stock llama.cpp cannot read PTQ1_0 files. The binaries here are sudoingX's prebuilt
# bundle of the fork's `bonsai2` branch (PrismML-Eng/llama.cpp at 9a9394a plus pull
# requests 217 and 218: the PTQ1_0 mat-vec kernel and the MTP Hadamard fix). CUDA 12.4
# runtime and cuBLAS are inside the bundle; the image needs only the driver. Built for
# sm_86 and sm_89 (RTX 30 and 40 series) — an RTX 50 card needs a CUDA 12.8 build.
#
# The build runs with bare kaniko on a RunPod pod whose image IS this FROM (bare kaniko
# unpacks the base over the live host). Ubuntu 22.04 = glibc 2.35, the bundle's floor.
FROM docker.io/nvidia/cuda:12.4.1-base-ubuntu22.04

ARG TAILSCALE_VERSION=1.102.3
ARG BUNDLE=bonsai2-small-gpu-linux-x64-cuda12.4-sm86-sm89-dcc3be7.tar.gz
ARG BUNDLE_SHA256=ed4995bc0745ea3d87d1dc6c51928ab589091d5157245ebca36a1ffa1bac6dca
ARG BUNDLE_URL=https://huggingface.co/sudoingx/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF/resolve/main/${BUNDLE}

ENV DEBIAN_FRONTEND=noninteractive \
    LD_LIBRARY_PATH=/app/llama/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
        nginx apache2-utils ca-certificates curl pciutils libgomp1 libcurl4 \
    && curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" | tar -xz -C /tmp \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale  /usr/local/bin/tailscale \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled \
    && rm -rf /tmp/tailscale_* /var/lib/apt/lists/*

# The fork's llama-server, llama-bench and llama-cli with their libraries, checksummed
# twice: the tarball against the value published next to it, every file inside against
# the bundle's own SHA256SUMS.
RUN mkdir -p /app/llama /app/models /var/lib/tailscale /run/tailscale /etc/nginx /var/log \
    && curl -fL --retry 5 --retry-delay 5 -o /tmp/bundle.tgz "${BUNDLE_URL}" \
    && echo "${BUNDLE_SHA256}  /tmp/bundle.tgz" | sha256sum -c - \
    && tar -xzf /tmp/bundle.tgz -C /app/llama --strip-components=1 \
    && rm -f /tmp/bundle.tgz \
    && cd /app/llama && sha256sum -c SHA256SUMS >/dev/null \
    && ls -la /app/llama/bin

WORKDIR /app

# Run every tool the entrypoint needs, here, so a broken image fails the BUILD instead
# of restart-looping on a GPU (two caption images shipped without a working curl on
# 2026-09-19). Each tool has to actually RUN; `command -v` is not the test. The server
# must also know every flag the entrypoint passes — a flag this fork lacks would be one
# line in a restart loop on a Salad host.
RUN curl --version >/dev/null \
    && nginx -v \
    && tailscale --version >/dev/null \
    && tailscaled --version >/dev/null \
    && htpasswd -nb probe probe >/dev/null \
    && /app/llama/bin/llama-server --version \
    && /app/llama/bin/llama-server --help > /tmp/help.txt \
    && for f in --mmproj --image-max-tokens --spec-type --spec-draft-n-max --reasoning-effort --alias --jinja --metrics; do \
         grep -q -- "$f" /tmp/help.txt || { echo "FATAL: llama-server does not accept $f"; exit 1; }; \
       done \
    && rm -f /tmp/help.txt \
    && echo "image self-check: curl, nginx, tailscale, htpasswd and llama-server all run"

COPY nginx.conf /etc/nginx/vlm.conf
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
