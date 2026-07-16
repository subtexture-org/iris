#!/usr/bin/env bash
# restart_eye.sh — bounce the live OpenIris eye SAFELY (Day 92, m3rc).
#
# Replicates copia-up's start_iris/stop_iris, but GATES the start on full port
# release. The hazard (learned the hard way Day 92): SIGTERM returns before the OS
# frees port 1215 if the old pid is mid-render (the render holds the socket through
# uvicorn's graceful shutdown). Starting while the old one drains → the new process
# fails to bind → the eye ends up DOWN. So: stop → WAIT for port-free → start →
# wait for /health all-models-ready. Every eye bounce blips the live conv path
# (worker RetryBackoff absorbs in-flight tickets, no Moment lost), so bounce sparingly
# — batch multiple changes into ONE restart.
set -euo pipefail

IRIS_DIR="${IRIS_DIR:-/Users/rob/repos/repolex-ai/iris}"
# Log in ~/.iris (runtime dir, OUTSIDE the repo — logs don't belong in code). Robust to
# repo moves + the copia/ reorg that vanished the old copia/.openiris.log (2026-07-16).
# Created below if missing. Override with $IRIS_LOG.
IRIS_LOG="${IRIS_LOG:-$HOME/.iris/iris.log}"
mkdir -p "$(dirname "$IRIS_LOG")"
PORT=1215

port_held() { lsof -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; }

echo "restart_eye: stopping current eye (if any)..."
pkill -f "$IRIS_DIR/.venv/bin/openiris" 2>/dev/null || pkill -f "bin/openiris" 2>/dev/null || true

# GATE: wait for the OS to actually free the port (old pid may be draining a render).
i=0
while port_held && [ $i -lt 60 ]; do sleep 1; i=$((i+1)); done
if port_held; then
  echo "restart_eye: ERROR — port $PORT still held after ${i}s (old render not draining?). Aborting start to avoid a bind collision." >&2
  exit 1
fi
echo "restart_eye: port $PORT free after ${i}s — starting fresh eye."

( cd "$IRIS_DIR" && nohup .venv/bin/openiris >> "$IRIS_LOG" 2>&1 & disown )

# wait for /health to report all 4 models resident
i=0
while [ $i -lt 120 ]; do
  if curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null \
       | python3 -c "import sys,json;sys.exit(0 if all(json.load(sys.stdin).get('ready',{}).values()) else 1)" 2>/dev/null; then
    pid=$(lsof -tiTCP:$PORT -sTCP:LISTEN 2>/dev/null || echo '?')
    echo "restart_eye: READY after ${i}s — eye live on :$PORT (pid $pid)."
    exit 0
  fi
  sleep 2; i=$((i+2))
done
echo "restart_eye: ERROR — eye did not become ready within ${i}s. Check $IRIS_LOG." >&2
exit 1
