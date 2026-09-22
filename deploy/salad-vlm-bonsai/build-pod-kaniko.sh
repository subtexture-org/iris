#!/usr/bin/env bash
# Runs ON the build pod to build and push salad-vlm-bonsai via bare kaniko.
# Identical to salad-vlm-llama/build-pod-kaniko.sh; the build pod image must be this
# Dockerfile's FROM (nvidia/cuda:12.4.1-base-ubuntu22.04).
#
# Usage:
#   DOCKERHUB_USER=<u> DOCKERHUB_TOKEN=<t> IMAGE_TAG=goodlux/salad-forge:bonsai-v1.0 \
#     ./build-pod-kaniko.sh
set -euo pipefail
: "${DOCKERHUB_USER:?}"; : "${DOCKERHUB_TOKEN:?}"; : "${IMAGE_TAG:?}"
CTX="${CTX:-/workspace/ctx}"; DF="${DF:-Dockerfile}"
# snapshot-mode: FULL, not redo — redo decides a file is unchanged from its size and
# mtime, and dpkg restores both from the .deb.
KANIKO_VERSION="${KANIKO_VERSION:-v1.23.2}"
CRANE_VERSION="${CRANE_VERSION:-v0.20.3}"

if [ ! -x /kaniko/executor ]; then
  cd /workspace
  curl -fsSL "https://github.com/google/go-containerregistry/releases/download/${CRANE_VERSION}/go-containerregistry_Linux_x86_64.tar.gz" | tar xz crane
  ./crane export "gcr.io/kaniko-project/executor:${KANIKO_VERSION}" - | tar -x -C /workspace kaniko/executor
  mkdir -p /kaniko && cp /workspace/kaniko/executor /kaniko/executor && chmod +x /kaniko/executor
fi
# Bare kaniko snapshots the LIVE host, and its baseline is whatever the host already
# has. This pod installs curl before calling this script (it is how crane gets here),
# so /usr/bin/curl sits in that baseline; the Dockerfile's own `apt-get install curl`
# then writes a byte-identical file, kaniko sees nothing new, and the image ships
# WITHOUT curl. It built clean, pushed clean, and restart-looped on Salad and RunPod
# for a day and a half on `curl: command not found` (2026-09-19). Neither snapshot
# mode saves you: the content really is unchanged. The host has to stop having it.
if [ "${PURGE_BOOTSTRAP_CURL:-1}" = "1" ]; then
  echo "kaniko: removing the bootstrap curl and its libraries so the image's own install is a real change"
  apt-get remove -y --purge curl libcurl4 libcurl4t64 >/dev/null 2>&1 || true
  apt-get autoremove -y --purge >/dev/null 2>&1 || true
  rm -f /usr/bin/curl
  # purge misses nothing only if the libraries go too: the first attempt removed the
  # binary alone and the image shipped a curl that died on `libcurl.so.4: cannot open
  # shared object file`. Take every trace, then let the Dockerfile put them back.
  find /usr/lib /lib -name 'libcurl.so*' -delete 2>/dev/null || true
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
rm -f /kaniko/.docker/config.json
echo "PUSHED docker.io/${IMAGE_TAG}"
