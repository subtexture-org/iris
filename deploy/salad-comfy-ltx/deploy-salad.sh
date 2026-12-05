#!/usr/bin/env bash
# Deploy the clip node container group on SaladCloud — ComfyUI + LTX-2.5 on one RTX 4090
# (per goodlux: the 5090 rendered a clip only ~15% faster and costs ~37% more).
#
# Names seen outside our tailnet carry a short code, not the software's name: the group
# is <NODE_CODE>-<letter>, the image tag <NODE_CODE>-<version>, and each machine joins
# the tailnet as <NODE_CODE>-<machine id> (Arke finds them by that prefix), per goodlux.
#
# Reached over the tailnet only, tagged tag:ltx: no Salad gateway, so no public address
# and no password.
#
# Resources, each measured: a clip holds ~40 GB in ComfyUI and ~53 GB on the whole
# machine (clxbox and a Salad 4090 agree), so MEMORY_MB is 60 GB; the models take 46 GB
# of disk, so 64 GB of storage; shared memory use is ~2 MB, so 1 GB is plenty; ComfyUI
# uses 1–2 cores, with bursts to ~16 while encoding, so 8 CPUs.
#
# One startup probe, as a backstop: GET /healthz on port 8000 (200 once ComfyUI answers),
# checked every 120 s after 1200 s, 20 failures allowed — Salad's ceiling, about 60 min.
# A machine that has not finished by then is moved elsewhere. The entrypoint itself gives
# up a machine much sooner when its download is too slow (SLOW_CHECK_MIN/SLOW_LIMIT_MIN).
# No liveness probe: on Salad it has been seen to run before the startup probe passed.
# No readiness probe: Salad offers it only with a gateway or job queue.
#
# Any country: Salad's US and Canada machines are 50–60% of the pool, and a slow
# machine anywhere is caught by the entrypoint's speed check. COUNTRY_CODES=us limits it.
#
# Environment variables:
#   SALAD_API_KEY      Salad organization API key (required)
#   DOCKERHUB_TOKEN    Docker Hub token that can read the private image (required)
#   HF_TOKEN           Hugging Face token that accepted the LTX-2.5 licence (required)
#   TS_AUTHKEY         a Tailscale OAuth client secret limited to tag:ltx, written as
#                      '<secret>?ephemeral=true&preauthorized=true' (required). An OAuth
#                      secret does not expire, unlike an auth key (90 days).
#   NODE_CODE          default mvx
#   GROUP_NAME         default <NODE_CODE>-a (deleted names stay reserved: roll the letter)
#   IMAGE              default docker.io/goodlux/salad-forge:<NODE_CODE>-1.4
#   TRANSFORMER        int8 (default) or nvfp4
#   MEMORY_MB          default 61440 (60 GB; see Resources above)
#   PRIORITY           default low
#   GPU                4090 (default) or 5090 — picks the Salad class and the VRAM guard
#   COUNTRY_CODES      optional JSON list, e.g. '["us"]'; unset means any country
#   COMFY_EXTRA_ARGS   default "--reserve-vram 2 --cache-ram 20" (what comfy-ltx-b runs)

set -euo pipefail
: "${SALAD_API_KEY:?}"; : "${DOCKERHUB_TOKEN:?}"; : "${HF_TOKEN:?}"; : "${TS_AUTHKEY:?}"
SALAD_ORG="${SALAD_ORG:-repolex-ai}"
SALAD_PROJECT="${SALAD_PROJECT:-m3rc-magic}"
DOCKERHUB_USER="${DOCKERHUB_USER:-goodlux}"
NODE_CODE="${NODE_CODE:-mvx}"
GROUP_NAME="${GROUP_NAME:-${NODE_CODE}-a}"
IMAGE="${IMAGE:-docker.io/goodlux/salad-forge:${NODE_CODE}-1.4}"
TRANSFORMER="${TRANSFORMER:-int8}"
MEMORY_MB="${MEMORY_MB:-61440}"
PRIORITY="${PRIORITY:-low}"
GPU="${GPU:-4090}"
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
      "shm_size": 1024,
      "storage_amount": 68719476736,
      "gpu_classes": ${GPU_CLASSES}
    },
    "priority": "${PRIORITY}",
    "environment_variables": {
      "TS_AUTHKEY": "${TS_AUTHKEY}",
      "TS_TAG": "tag:ltx",
      "NODE_CODE": "${NODE_CODE}",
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
  "startup_probe": {
    "http": { "path": "/healthz", "port": 8000, "scheme": "http", "headers": [] },
    "initial_delay_seconds": 1200, "period_seconds": 120, "timeout_seconds": 10,
    "success_threshold": 1, "failure_threshold": 20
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
if [ -n "${COUNTRY_CODES:-}" ]; then
  for i in $(seq 1 30); do
    CC=$(curl -sS -o /dev/null -w "%{http_code}" -X PATCH -H "Salad-Api-Key: ${SALAD_API_KEY}" \
          -H "Content-Type: application/merge-patch+json" "${API}/${GROUP_NAME}" \
          -d "{\"country_codes\":${COUNTRY_CODES}}")
    if [ "${CC#2}" != "$CC" ]; then echo "country_codes=${COUNTRY_CODES}: HTTP ${CC}"; break; fi
    sleep 15
  done
fi
echo "Started. It joins the tailnet as ${NODE_CODE}-<machine id>; ComfyUI on port 8000."
echo "Stop it when the session ends: POST ${API}/${GROUP_NAME}/stop"
