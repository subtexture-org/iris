#!/usr/bin/env bash
# Runs ON the build pod to build and push salad-vlm-llama via bare kaniko.
#
# Usage:
#   DOCKERHUB_USER=<u> DOCKERHUB_TOKEN=<t> IMAGE_TAG=goodlux/salad-forge:vlm-v1.0 \
#     ./build-pod-kaniko.sh
set -euo pipefail
: "${DOCKERHUB_USER:?}"; : "${DOCKERHUB_TOKEN:?}"; : "${IMAGE_TAG:?}"
CTX="${CTX:-/workspace/ctx}"; DF="${DF:-Dockerfile}"
KANIKO_VERSION="${KANIKO_VERSION:-v1.23.2}"
CRANE_VERSION="${CRANE_VERSION:-v0.20.3}"

if [ ! -x /kaniko/executor ]; then
  cd /workspace
  curl -fsSL "https://github.com/google/go-containerregistry/releases/download/${CRANE_VERSION}/go-containerregistry_Linux_x86_64.tar.gz" | tar xz crane
  ./crane export "gcr.io/kaniko-project/executor:${KANIKO_VERSION}" - | tar -x -C /workspace kaniko/executor
  mkdir -p /kaniko && cp /workspace/kaniko/executor /kaniko/executor && chmod +x /kaniko/executor
fi
mkdir -p /kaniko/.docker
printf '{"auths":{"https://index.docker.io/v1/":{"auth":"%s"}}}' \
  "$(printf '%s:%s' "$DOCKERHUB_USER" "$DOCKERHUB_TOKEN" | tr -d '\n' | base64 | tr -d '\n')" > /kaniko/.docker/config.json
chmod 600 /kaniko/.docker/config.json

echo "kaniko: building ${IMAGE_TAG} from ${CTX}/${DF}"
DOCKER_CONFIG=/kaniko/.docker /kaniko/executor \
  --dockerfile="${CTX}/${DF}" --context="dir://${CTX}" \
  --destination="docker.io/${IMAGE_TAG}" \
  --snapshot-mode=redo --compressed-caching=false \
  --ignore-path=/workspace --ignore-path=/kaniko --ignore-path=/root/.ssh --ignore-path=/tmp \
  --verbosity=info
rm -f /kaniko/.docker/config.json
echo "PUSHED docker.io/${IMAGE_TAG}"
