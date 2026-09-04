# percept — Iris's segment / embed / see_pose gazes on a cheap CUDA card, in the
# salad-forge v2.2 node shape (tailnet + allowlisting nginx + loopback-only app).
#
# FROM is the RunPod pod image the build runs on (arke/deploy/salad/RUNBOOK.md rule 1:
# bare kaniko unpacks the base over the live host, so base == host or the pod dies).
# torch 2.8 / cu128 comes with it; SAM3 wants torch>=2.7, the Qwen embedder 2.8.
#
# models/ is PREFETCHED on the pod by fetch-models.sh (the HF token stays on the pod,
# never in a layer; SAM3 comes from a hash-verified mirror — see that script) and
# COPY'd in; HF_HUB_OFFLINE=1 so nothing phones home at boot.
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
ARG TAILSCALE_VERSION=1.102.3
ARG SAM3_REF=main
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models/hf HF_HUB_OFFLINE=1 \
    XDG_CACHE_HOME=/app/models/cache \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        nginx apache2-utils ca-certificates curl libgl1 libglib2.0-0 \
    && curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" | tar -xz -C /tmp \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale  /usr/local/bin/tailscale \
    && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/tailscaled \
    && rm -rf /tmp/tailscale_* /var/lib/apt/lists/*

# /usr/local/bin/python explicitly: the runpod base has TWO interpreters and a bare
# `pip` in a build step landed everything on the one the entrypoint does not run
# ("/usr/local/bin/python: No module named uvicorn", percept-v1, 2026-09-04).
RUN /usr/local/bin/python -m pip install --no-cache-dir \
        "fastapi>=0.115" "uvicorn[standard]>=0.30" python-multipart pillow numpy \
        opencv-python-headless "rtmlib>=0.0.15" "onnxruntime-gpu>=1.20" \
        "transformers>=4.57,<5" "huggingface_hub<1.0" "qwen-vl-utils>=0.0.14" accelerate einops pycocotools \
    && /usr/local/bin/python -m pip install --no-cache-dir "git+https://github.com/facebookresearch/sam3.git@${SAM3_REF}" \
    && /usr/local/bin/python -c "import sam3.model_builder, sam3.model.sam3_image_processor, rtmlib, transformers, onnxruntime; print('ort providers', onnxruntime.get_available_providers())"
# (einops + pycocotools: sam3 imports them and does not declare them; huggingface_hub<1.0: transformers 4.x
#  refuses the 1.x client — both found the hard way on the build pod, 2026-09-04)

COPY models/ /app/models/
COPY app.py /app/percept/app.py
COPY nginx.conf /etc/nginx/percept.conf
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && nginx -v \
    && ls /app/models/hf/hub /app/models/sam3/sam3.pt /app/models/cache/rtmlib/hub/checkpoints

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
