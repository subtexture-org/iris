#!/usr/bin/env bash
# Deploy the salad-vlm-bonsai container group on SaladCloud — Ternary Bonsai 2 27B on the
# PrismML llama.cpp fork, RTX 3060 (12 GB).
#
# Environment variables:
#   SALAD_API_KEY      Salad organization API key (required)
#   SALAD_ORG          Default: repolex-ai
#   SALAD_PROJECT      Default: m3rc-magic
#   DOCKERHUB_USER     Default: goodlux
#   DOCKERHUB_TOKEN    Read-only token for container registry (required)
#   TS_AUTHKEY         Tailnet auth key with tag:vlm (required)
#   VLM_API_AUTH       user:pass for node Basic auth (required)
#   GROUP_NAME         Default: bonsai-a
#   MEMORY_MB          Default: 16384
#   IMAGE              Default: docker.io/goodlux/salad-forge:bonsai-v1.1
#   REPLICAS           Default: 1
#   PRIORITY           Default: low   ($0.053/h on the 3060 12 GB class, 2026-09-22)

set -euo pipefail

: "${SALAD_API_KEY:?}"
SALAD_ORG="${SALAD_ORG:-repolex-ai}"
SALAD_PROJECT="${SALAD_PROJECT:-m3rc-magic}"
DOCKERHUB_USER="${DOCKERHUB_USER:-goodlux}"
: "${DOCKERHUB_TOKEN:?}"
: "${TS_AUTHKEY:?}"
: "${VLM_API_AUTH:?}"

# Salad keeps the names of deleted groups reserved; roll to the next letter.
GROUP_NAME="${GROUP_NAME:-bonsai-a}"
# v1.0 shipped without libgssapi_krb5 (curl could not run); v1.1 is the first tag whose
# tools were run INSIDE the pushed image before it left the build pod (2026-09-22).
IMAGE="${IMAGE:-docker.io/goodlux/salad-forge:bonsai-v1.1}"
REPLICAS="${REPLICAS:-1}"
MEMORY_MB="${MEMORY_MB:-16384}"
PRIORITY="${PRIORITY:-low}"
TS_TAG="${TS_TAG:-tag:vlm}"
TS_DEBUG_MTU="${TS_DEBUG_MTU:-1150}"

# RTX 3060 12 GB class ID on SaladCloud (the 8 GB 3060 is a different class and cannot hold this)
GPU_CLASSES='["f51baccc-dc95-40fb-a5d1-6d0ee0db31d2"]'

API="https://api.salad.com/api/public/organizations/${SALAD_ORG}/projects/${SALAD_PROJECT}/containers"

echo "Deploying ${GROUP_NAME} (${REPLICAS}x RTX 3060 12GB, priority=${PRIORITY}) to SaladCloud..."

OUT=$(mktemp)
CODE=$(curl -sS -o "$OUT" -w "%{http_code}" -X POST "$API" \
  -H "Salad-Api-Key: ${SALAD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d @- <<JSON
{
  "name": "${GROUP_NAME}",
  "display_name": "${GROUP_NAME}",
  "container": {
    "image": "${IMAGE}",
    "image_caching": true,
    "resources": {
      "cpu": 4,
      "memory": ${MEMORY_MB},
      "shm_size": 1024,
      "storage_amount": 32212254720,
      "gpu_classes": ${GPU_CLASSES}
    },
    "priority": "${PRIORITY}",
    "environment_variables": {
      "TS_AUTHKEY": "${TS_AUTHKEY}",
      "TS_TAG": "${TS_TAG}",
      "VLM_API_AUTH": "${VLM_API_AUTH}",
      "TS_DEBUG_MTU": "${TS_DEBUG_MTU}",
      "MIN_VRAM_MIB": "11000",
      "CTX_SIZE": "32768",
      "PARALLEL": "2",
      "KV_TYPE": "q8_0",
      "IMAGE_MAX_TOKENS": "1024",
      "SPEC_DRAFT_N_MAX": "1",
      "REASONING_EFFORT": "medium",
      "TEMP": "0.6",
      "MIN_P": "0.05",
      "REPEAT_PENALTY": "1.05"
    },
    "registry_authentication": {
      "basic": { "username": "${DOCKERHUB_USER}", "password": "${DOCKERHUB_TOKEN}" }
    }
  },
  "autostart_policy": true,
  "restart_policy": "always",
  "replicas": ${REPLICAS},
  "liveness_probe": {
    "http": { "path": "/healthz", "port": 8000, "scheme": "http", "headers": [] },
    "initial_delay_seconds": 600,
    "period_seconds": 120,
    "timeout_seconds": 15,
    "success_threshold": 1,
    "failure_threshold": 20
  },
  "startup_probe": {
    "http": { "path": "/healthz", "port": 8000, "scheme": "http", "headers": [] },
    "initial_delay_seconds": 600,
    "period_seconds": 120,
    "timeout_seconds": 15,
    "failure_threshold": 20,
    "success_threshold": 1
  }
}
JSON
)

if [ "${CODE#2}" = "$CODE" ]; then
  echo "salad: create ${GROUP_NAME} failed HTTP ${CODE}: $(cat "$OUT")" >&2
  rm -f "$OUT"
  exit 1
fi
cat "$OUT"
rm -f "$OUT"
echo

# A created group does not always start automatically; trigger start explicitly
echo "Triggering group start..."
for i in $(seq 1 30); do
  SC=$(curl -sS -o /dev/null -w "%{http_code}" -X POST -H "Salad-Api-Key: ${SALAD_API_KEY}" "${API}/${GROUP_NAME}/start")
  if [ "${SC#2}" != "$SC" ]; then
    echo "start: HTTP ${SC}"
    break
  fi
  sleep 10
done

# Patch US-only location
echo "Setting country_codes=[us]..."
for i in $(seq 1 30); do
  CC=$(curl -sS -o /dev/null -w "%{http_code}" -X PATCH -H "Salad-Api-Key: ${SALAD_API_KEY}" \
        -H "Content-Type: application/merge-patch+json" "${API}/${GROUP_NAME}" -d '{"country_codes":["us"]}')
  if [ "${CC#2}" != "$CC" ]; then
    echo "country_codes=[us]: HTTP ${CC}"
    break
  fi
  sleep 15
done

echo "Group ${GROUP_NAME} created and starting. Watch 'tailscale status' for salad-bonsai-* peers."
