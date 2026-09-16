#!/usr/bin/env bash
# Create the `percept` container group on SaladCloud — Iris's segment / embed /
# pose / depth gazes on cheap 12 GB cards, reached over the tailnet (no gateway).
# Sibling of arke/deploy/salad/deploy-salad.sh; same traps apply (RUNBOOK there):
#   - org quota counts replicas across ALL groups, running or not
#   - a new group sits "pending" ~10 min and never autostarts → POST …/start
#   - merge-patch REPLACES environment_variables wholesale — resend all four keys
#   - TS_DEBUG_MTU=1150 or every response past one packet vanishes
#
#   SALAD_API_KEY=<key> SALAD_ORG=repolex-ai SALAD_PROJECT=m3rc-magic \
#   DOCKERHUB_USER=goodlux DOCKERHUB_TOKEN=<read-only token> \
#   TS_AUTHKEY=<tag:percept key> PERCEPT_API_AUTH=iris:<secret> \
#   GROUP_NAME=percept IMAGE=docker.io/goodlux/salad-forge:percept-v1.3 \
#   REPLICAS=3 ./deploy-salad.sh
set -euo pipefail

: "${SALAD_API_KEY:?}"; : "${SALAD_ORG:?}"; : "${SALAD_PROJECT:?}"
: "${DOCKERHUB_USER:?}"; : "${DOCKERHUB_TOKEN:?}"
: "${TS_AUTHKEY:?}"; : "${PERCEPT_API_AUTH:?}"
: "${GROUP_NAME:?}"; : "${IMAGE:?}"
REPLICAS="${REPLICAS:-3}"; PRIORITY="${PRIORITY:-low}"; TS_TAG="${TS_TAG:-tag:percept}"
TS_DEBUG_MTU="${TS_DEBUG_MTU:-1150}"
# 12 GB is the floor: SAM3 (~3.5 GB) + the 2B embedder in bf16 (~4 GB) + RTMW (<1 GB)
# + CUDA context = 9.2 GB resident. ONE class: the RTX 3060 12GB at $0.053/h. The
# 4060 Ti 16GB ($0.127), 3080 Ti 12GB ($0.12) and 4070 12GB ($0.12) were in this list
# as "margin" and Salad handed out two 4060 Tis at twice the price for nothing the
# 3060 does not do (2026-09-05). Add a class only with its price next to it.
GPU_CLASSES="${GPU_CLASSES:-[\"f51baccc-dc95-40fb-a5d1-6d0ee0db31d2\"]}"

API="https://api.salad.com/api/public/organizations/${SALAD_ORG}/projects/${SALAD_PROJECT}/containers"

# Fail on anything but 2xx: Salad answers 400 (quota, name held, bad class) with a
# problem body, and a script that prints "created" over it sends you looking at the
# wrong thing. The quota counts replicas across ALL groups, running or not.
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
      "memory": 24576,
      "shm_size": 64,
      "gpu_classes": ${GPU_CLASSES}
    },
    "priority": "${PRIORITY}",
    "environment_variables": {
      "TS_AUTHKEY": "${TS_AUTHKEY}",
      "TS_TAG": "${TS_TAG}",
      "PERCEPT_API_AUTH": "${PERCEPT_API_AUTH}",
      "TS_DEBUG_MTU": "${TS_DEBUG_MTU}"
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
    "initial_delay_seconds": 60, "period_seconds": 30, "timeout_seconds": 10,
    "success_threshold": 1, "failure_threshold": 5
  },
  "startup_probe": {
    "http": { "path": "/healthz", "port": 8000, "scheme": "http", "headers": [] },
    "initial_delay_seconds": 60,
    "period_seconds": 30,
    "timeout_seconds": 10,
    "failure_threshold": 20,
    "success_threshold": 1
  }
}
JSON
)
if [ "${CODE#2}" = "$CODE" ]; then
  echo "salad: create ${GROUP_NAME} failed HTTP ${CODE}: $(cat "$OUT")" >&2
  rm -f "$OUT"; exit 1
fi
cat "$OUT"; echo; rm -f "$OUT"

# A created group does NOT start on its own (autostart_policy notwithstanding): it sits
# "stopped"/"pending" until told. 2026-09-05 a v1.4 group sat 33 minutes for want of this.
# Salad answers 400 to a start in the first seconds after create; retry until 2xx.
for i in $(seq 1 30); do
  SC=$(curl -sS -o /dev/null -w "%{http_code}" -X POST -H "Salad-Api-Key: ${SALAD_API_KEY}" "${API}/${GROUP_NAME}/start")
  [ "${SC#2}" != "$SC" ] && { echo "start: HTTP ${SC}"; break; }
  sleep 15
done
# US only. Salad refuses this patch while the group is still pending; retry until it lands.
for i in $(seq 1 30); do
  CC=$(curl -sS -o /dev/null -w "%{http_code}" -X PATCH -H "Salad-Api-Key: ${SALAD_API_KEY}" \
        -H "Content-Type: application/merge-patch+json" "${API}/${GROUP_NAME}" -d '{"country_codes":["us"]}')
  [ "${CC#2}" != "$CC" ] && { echo "country_codes=[us]: HTTP ${CC}"; break; }
  sleep 20
done
echo
echo "created — no gateway; watch \`tailscale status\` for percept-* peers, and the door's /health .percept"
# gpu_classes (org repolex-ai, 2026-09-04), low-priority $/hr:
#   f51baccc-dc95-40fb-a5d1-6d0ee0db31d2 = RTX 3060 12GB       $0.053  the ONLY class in use
#   65247de0-746f-45c6-8537-650ba613966a = RTX 3080 Ti 12GB    $0.12   not used — same job, 2.3x the price
#   0798d5aa-2d17-42ee-81b8-ea92e3bc088e = RTX 4070 12GB       $0.12   not used
#   2b73eef8-be49-4667-8fc0-5c0cb127cfe0 = RTX 4060 Ti 16GB    $0.127  not used
#   (RTX 2060 12GB is not a class Salad offers; the 2060 class is the 6 GB card)
