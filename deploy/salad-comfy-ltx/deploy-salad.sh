#!/usr/bin/env bash
# Deploy the salad-comfy-ltx container group on SaladCloud — ComfyUI + LTX-2.5 on one
# RTX 5090 or RTX 4090 (GPU=4090, goodlux 2026-11-15: the 5090 rendered a clip only
# ~15% faster, costs ~37% more, and the 4090 matches clxbox).
#
# Reached over the tailnet only, as ltx-<machine id> tagged tag:ltx, like the forge,
# percept and vlm groups: no Salad gateway, so no public address and no password
# (goodlux, 2026-11-09). comfy-ltx-a had a gateway; a gateway cannot be removed from a
# group, so it was replaced rather than patched.
#
# No startup or liveness probe: the models (~46 GB) download after the container starts,
# and on a slow host that can outrun Salad's 60-minute probe ceiling. If ComfyUI dies the
# entrypoint exits with it and Salad restarts the container.
#
# Environment variables:
#   SALAD_API_KEY      Salad organization API key (required)
#   DOCKERHUB_TOKEN    read token for the private image (required)
#   HF_TOKEN           Hugging Face token that accepted the LTX-2.5 licence (required)
#   TS_AUTHKEY         tailnet key tagged tag:ltx (required)
#   GROUP_NAME         default comfy-ltx-b (deleted names stay reserved: roll the letter)
#   IMAGE              default docker.io/goodlux/salad-forge:comfy-ltx-v1.2
#   TRANSFORMER        int8 (default) or nvfp4
#   MEMORY_MB          default 61440 — Salad's ceiling is 60 GB; clxbox has 62 GB and
#                      that is what capped clip length there (2026-11-08)
#   PRIORITY           default low
#   GPU                5090 (default) or 4090 — picks the Salad class and the VRAM guard
#   COMFY_EXTRA_ARGS   default "--reserve-vram 2 --cache-ram 20" (what comfy-ltx-b runs)

set -euo pipefail
: "${SALAD_API_KEY:?}"; : "${DOCKERHUB_TOKEN:?}"; : "${HF_TOKEN:?}"; : "${TS_AUTHKEY:?}"
SALAD_ORG="${SALAD_ORG:-repolex-ai}"
SALAD_PROJECT="${SALAD_PROJECT:-m3rc-magic}"
DOCKERHUB_USER="${DOCKERHUB_USER:-goodlux}"
GROUP_NAME="${GROUP_NAME:-comfy-ltx-b}"
IMAGE="${IMAGE:-docker.io/goodlux/salad-forge:comfy-ltx-v1.2}"
TRANSFORMER="${TRANSFORMER:-int8}"
MEMORY_MB="${MEMORY_MB:-61440}"
PRIORITY="${PRIORITY:-low}"
GPU="${GPU:-5090}"
COMFY_EXTRA_ARGS="${COMFY_EXTRA_ARGS:---reserve-vram 2 --cache-ram 20}"
case "$GPU" in
  5090) GPU_CLASSES='["851399fb-7329-4195-a042-d6514b28cf33"]'; MIN_VRAM_MIB=30000 ;;  # RTX 5090 32 GB
  4090) GPU_CLASSES='["ed563892-aacd-40f5-80b7-90c9be6c759b"]'; MIN_VRAM_MIB=23000 ;;  # RTX 4090 24 GB
  *) echo "GPU must be 5090 or 4090, not ${GPU}" >&2; exit 1 ;;
esac
API="https://api.salad.com/api/public/organizations/${SALAD_ORG}/projects/${SALAD_PROJECT}/containers"

echo "Deploying ${GROUP_NAME} (1x RTX ${GPU}, ${MEMORY_MB} MB RAM, priority=${PRIORITY}, transformer ${TRANSFORMER})..."
OUT=$(mktemp)
CODE=$(curl -sS -o "$OUT" -w "%{http_code}" -X POST "$API" \
  -H "Salad-Api-Key: ${SALAD_API_KEY}" -H "Content-Type: application/json" -d @- <<JSON
{
  "name": "${GROUP_NAME}",
  "display_name": "${GROUP_NAME}",
  "container": {
    "image": "${IMAGE}",
    "image_caching": true,
    "resources": {
      "cpu": 8,
      "memory": ${MEMORY_MB},
      "shm_size": 4096,
      "storage_amount": 68719476736,
      "gpu_classes": ${GPU_CLASSES}
    },
    "priority": "${PRIORITY}",
    "environment_variables": {
      "TS_AUTHKEY": "${TS_AUTHKEY}",
      "TS_TAG": "tag:ltx",
      "TS_DEBUG_MTU": "1150",
      "HF_TOKEN": "${HF_TOKEN}",
      "TRANSFORMER": "${TRANSFORMER}",
      "MIN_VRAM_MIB": "${MIN_VRAM_MIB}",
      "COMFY_EXTRA_ARGS": "${COMFY_EXTRA_ARGS}"
    },
    "registry_authentication": {
      "basic": { "username": "${DOCKERHUB_USER}", "password": "${DOCKERHUB_TOKEN}" }
    }
  },
  "autostart_policy": true,
  "restart_policy": "always",
  "replicas": 1
}
JSON
)
if [ "${CODE#2}" = "$CODE" ]; then
  echo "salad: create ${GROUP_NAME} failed HTTP ${CODE}: $(cat "$OUT")" >&2
  rm -f "$OUT"; exit 1
fi
python3 -c "import json,sys; g=json.load(open(sys.argv[1])); print('created', g['name'])" "$OUT"
rm -f "$OUT"

# A created group does not always start by itself.
for i in $(seq 1 30); do
  SC=$(curl -sS -o /dev/null -w "%{http_code}" -X POST -H "Salad-Api-Key: ${SALAD_API_KEY}" "${API}/${GROUP_NAME}/start")
  if [ "${SC#2}" != "$SC" ]; then echo "start: HTTP ${SC}"; break; fi
  sleep 10
done
for i in $(seq 1 30); do
  CC=$(curl -sS -o /dev/null -w "%{http_code}" -X PATCH -H "Salad-Api-Key: ${SALAD_API_KEY}" \
        -H "Content-Type: application/merge-patch+json" "${API}/${GROUP_NAME}" -d '{"country_codes":["us"]}')
  if [ "${CC#2}" != "$CC" ]; then echo "country_codes=[us]: HTTP ${CC}"; break; fi
  sleep 15
done
echo "Started. It joins the tailnet as ltx-<machine id>; ComfyUI on port 8000."
echo "Stop it when the session ends: POST ${API}/${GROUP_NAME}/stop"
