#!/usr/bin/env bash
# percept entrypoint — VRAM guard, tailnet join, allowlisting proxy, the app.
# Same skeleton as arke/deploy/salad/entrypoint.sh (salad-forge v2.2); the only
# differences are the smaller VRAM floor, the hostname prefix, the tag, and that the
# credential is checked by nginx (htpasswd) because the app has no auth of its own.
#
# Required env (set on the Salad container group):
#   PERCEPT_API_AUTH  user:pass — what Iris sends as Basic auth
#   TS_AUTHKEY        tag-scoped, ephemeral, reusable tailnet auth key (tag:percept)
# Optional:
#   TS_TAG            default tag:percept (must be in the auth key's tags)
#   TS_DEBUG_MTU      set 1150 on Salad — the path drops packets past ~1208 B
#   TS_HOST_PREFIX    tailnet hostname prefix (default percept); Iris tells node kinds apart by it
#   MIN_VRAM_MIB      refuse nodes below this (default 11000 — the three models are ~11 GB)
set -u
echo "=== percept boot $(date -u +%FT%TZ) ==="

nvidia-smi || { echo "FATAL: no GPU visible"; exit 1; }
MIN_VRAM_MIB="${MIN_VRAM_MIB:-11000}"
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    echo "FATAL: node VRAM ${vram}MiB < required ${MIN_VRAM_MIB}MiB — refusing, reallocate me"
    exit 1
fi
echo "VRAM ok: ${vram}MiB"

: "${PERCEPT_API_AUTH:?FATAL: PERCEPT_API_AUTH (user:pass) is required}"

# ── tailnet ──────────────────────────────────────────────────────────────────
if [ -n "${TS_AUTHKEY:-}" ]; then
    mkdir -p /var/lib/tailscale /run/tailscale
    TS_SOCK=/run/tailscale/tailscaled.sock
    tailscaled --tun=userspace-networking \
               --state=/var/lib/tailscale/tailscaled.state \
               --socket="$TS_SOCK" >/tmp/tailscaled.log 2>&1 &
    for i in $(seq 1 30); do
        tailscale --socket="$TS_SOCK" status >/dev/null 2>&1 && break; sleep 1
    done
    TS_HOST="${TS_HOST_PREFIX:-percept}-${SALAD_MACHINE_ID:-$(hostname)}"; TS_HOST="${TS_HOST:0:63}"
    if ! tailscale --socket="$TS_SOCK" up \
            --authkey="$TS_AUTHKEY" --hostname="$TS_HOST" \
            --advertise-tags="${TS_TAG:-tag:percept}" \
            --accept-dns=false --accept-routes=false; then
        echo "FATAL: tailscale up failed"; tail -20 /tmp/tailscaled.log; exit 1
    fi
    echo "tailnet: $(tailscale --socket="$TS_SOCK" ip -4) as ${TS_HOST} (MTU ${TS_DEBUG_MTU:-default})"
else
    echo "WARN: TS_AUTHKEY unset — not joining a tailnet; reachable only through a Salad gateway"
fi

# ── the allowlisting proxy ───────────────────────────────────────────────────
htpasswd -bc /etc/nginx/.htpasswd "${PERCEPT_API_AUTH%%:*}" "${PERCEPT_API_AUTH#*:}" >/dev/null 2>&1 \
    || { echo "FATAL: could not write htpasswd"; exit 1; }
# 644, not 600: nginx's workers run as www-data and must read this file; at 600 every
# credentialed route returns a bare nginx 500 while /healthz stays green.
chmod 644 /etc/nginx/.htpasswd
nginx -t -c /etc/nginx/percept.conf || { echo "FATAL: nginx config"; exit 1; }
nginx -c /etc/nginx/percept.conf -g 'daemon off;' &

# ── the app, loopback only ───────────────────────────────────────────────────
cd /app/percept
echo "launching percept on 127.0.0.1:7870"
exec /usr/local/bin/python -m uvicorn app:app --host 127.0.0.1 --port 7870 --workers 1 --log-level info
