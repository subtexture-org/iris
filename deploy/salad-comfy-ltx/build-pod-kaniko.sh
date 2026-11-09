#!/usr/bin/env bash
# Runs ON the build pod to build and push salad-comfy-ltx via bare kaniko. The build pod
# image must be this Dockerfile's FROM (nvidia/cuda:13.0.2-base-ubuntu24.04).
# Copied from deploy/salad-vlm-bonsai/build-pod-kaniko.sh; only the in-image check differs.
#
# Usage (the pod's docker-args does the first line BEFORE installing anything):
#   dpkg-query -W -f='${binary:Package}\n' | sort > /workspace/base-pkgs.txt
#   apt-get install curl ca-certificates; unpack the context to /workspace/ctx
#   DOCKERHUB_USER=<u> DOCKERHUB_TOKEN=<t> IMAGE_TAG=goodlux/salad-forge:comfy-ltx-v1.2 \
#     ./build-pod-kaniko.sh
set -euo pipefail
: "${DOCKERHUB_USER:?}"; : "${DOCKERHUB_TOKEN:?}"; : "${IMAGE_TAG:?}"
CTX="${CTX:-/workspace/ctx}"; DF="${DF:-Dockerfile}"
BASE_PKGS="${BASE_PKGS:-/workspace/base-pkgs.txt}"
KANIKO_VERSION="${KANIKO_VERSION:-v1.23.2}"
CRANE_VERSION="${CRANE_VERSION:-v0.20.3}"

if [ ! -x /kaniko/executor ]; then
  cd /workspace
  curl -fsSL "https://github.com/google/go-containerregistry/releases/download/${CRANE_VERSION}/go-containerregistry_Linux_x86_64.tar.gz" | tar xz crane
  # The executor AND the kaniko image's own CA bundle: the host's ca-certificates is
  # purged below, so every TLS connection kaniko and crane make from here on must
  # trust something the purge does not touch.
  ./crane export "gcr.io/kaniko-project/executor:${KANIKO_VERSION}" - | tar -x -C /workspace kaniko/executor kaniko/ssl
  mkdir -p /kaniko && cp -r /workspace/kaniko/. /kaniko/ && chmod +x /kaniko/executor
fi
export SSL_CERT_FILE=/kaniko/ssl/certs/ca-certificates.crt SSL_CERT_DIR=/kaniko/ssl/certs
mv /workspace/crane /kaniko/crane 2>/dev/null || true

# Bare kaniko snapshots the LIVE host, and its baseline is whatever the host already
# has. The pod installs curl before calling this script (it is how crane gets here),
# and curl drags in a dozen libraries — krb5, ldap, sasl, nghttp2, psl, ssh — that the
# Dockerfile's own `apt-get install curl` then finds already present and does not
# touch, so kaniko records nothing and the image ships without them. Four images went
# out that way (2026-09-19 and 2026-09-22); the last one purged curl and libcurl by
# name and still lost libgssapi_krb5. Stop naming packages: put the host back to the
# base image's package set exactly, from the list taken before anything was installed.
if [ "${PURGE_BOOTSTRAP:-1}" = "1" ]; then
  [ -s "$BASE_PKGS" ] || { echo "FATAL: $BASE_PKGS missing — the pod must record the base package list before installing curl"; exit 1; }
  extra=$(comm -13 "$BASE_PKGS" <(dpkg-query -W -f='${binary:Package}\n' | sort))
  if [ -n "$extra" ]; then
    echo "kaniko: purging what the bootstrap added to the host:" $extra
    DEBIAN_FRONTEND=noninteractive apt-get purge -y $extra >/dev/null
    DEBIAN_FRONTEND=noninteractive apt-get autoremove -y --purge >/dev/null
  fi
  left=$(comm -13 "$BASE_PKGS" <(dpkg-query -W -f='${binary:Package}\n' | sort))
  [ -z "$left" ] || { echo "FATAL: still on the host after the purge:" $left; exit 1; }
  rm -f /usr/bin/curl; find /usr/lib /lib -name 'libcurl.so*' -delete 2>/dev/null || true
  rm -rf /var/lib/apt/lists/*
  echo "kaniko: host package set matches the base image ($(wc -l < "$BASE_PKGS") packages)"
fi

mkdir -p /kaniko/.docker
printf '{"auths":{"https://index.docker.io/v1/":{"auth":"%s"}}}' \
  "$(printf '%s:%s' "$DOCKERHUB_USER" "$DOCKERHUB_TOKEN" | tr -d '\n' | base64 | tr -d '\n')" > /kaniko/.docker/config.json
chmod 600 /kaniko/.docker/config.json

echo "kaniko: building ${IMAGE_TAG} from ${CTX}/${DF}"
DOCKER_CONFIG=/kaniko/.docker /kaniko/executor \
  --dockerfile="${CTX}/${DF}" --context="dir://${CTX}" \
  --destination="docker.io/${IMAGE_TAG}" \
  --snapshot-mode=full --compressed-caching=false \
  --ignore-path=/workspace --ignore-path=/kaniko --ignore-path=/root/.ssh --ignore-path=/tmp \
  --verbosity=info
echo "PUSHED docker.io/${IMAGE_TAG}"

# The build's self-check ran on the HOST, where the bootstrap's libraries still sat
# beside the image's files, so it proves nothing about the image. Pull the pushed
# image back, unpack it, and run the same tools INSIDE it. This is the test the four
# broken images would have failed.
echo "verify: exporting the pushed image"
rm -rf /workspace/img && mkdir -p /workspace/img
DOCKER_CONFIG=/kaniko/.docker /kaniko/crane export "docker.io/${IMAGE_TAG}" - | tar -x -C /workspace/img
cp /etc/resolv.conf /workspace/img/etc/resolv.conf
# torch reads /dev/urandom at import and a bare chroot has no /dev. RunPod pods may not
# mount (2026-11-08: "permission denied"), so fall back to making the two device nodes.
mount --bind /dev /workspace/img/dev 2>/dev/null \
  || { mknod -m 444 /workspace/img/dev/urandom c 1 9 && mknod -m 666 /workspace/img/dev/null c 1 3; } 2>/dev/null \
  || echo "verify: no /dev inside the chroot — the torch check below will fail; prove the image on a real pod instead"
if chroot /workspace/img /bin/sh -c '
    set -e
    curl --version >/dev/null && echo "  curl runs"
    gcc --version >/dev/null && test -f /usr/include/python3.12/Python.h && echo "  gcc and Python.h present (Triton)"
    nginx -v 2>&1 | head -1
    tailscale --version | head -1
    htpasswd -nb probe probe >/dev/null && echo "  htpasswd runs"
    /app/venv/bin/python -c "import torch, comfy_kitchen, av; print(\"  torch\", torch.__version__)"
    cd /app/ComfyUI && /app/venv/bin/python main.py --help >/dev/null && echo "  ComfyUI main.py runs"
    curl -fsSI https://huggingface.co >/dev/null && echo "  curl reaches huggingface.co over TLS"
  '; then
  echo "VERIFIED docker.io/${IMAGE_TAG}: every tool runs inside the pushed image"
else
  echo "FATAL: docker.io/${IMAGE_TAG} is pushed but BROKEN — a tool does not run inside it. Do not deploy this tag."
  exit 1
fi
rm -f /kaniko/.docker/config.json
