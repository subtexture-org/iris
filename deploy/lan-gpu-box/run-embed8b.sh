#!/usr/bin/env bash
# Start the Qwen3-VL-Embedding-8B node on a local GPU box: the Salad percept app
# (deploy/salad-percept/app.py) with only the 8B embedder, 8-bit, on 127.0.0.1:7870, and
# the password gate on the tailnet address, port 8010. Same settings as the Salad 8B node.
#   EMBED_DIR  holds venv/, app.py, api-auth (user:pass, the percept password), hf/, logs
#              (default ~/embed8b)
# A process whose port is already listening is left as it is, so running this twice is safe.
#   LISTEN     gate address (default <tailscale ip -4>:8010)
set -euo pipefail
D="${EMBED_DIR:-$HOME/embed8b}"
LISTEN="${LISTEN:-$(tailscale ip -4 | head -1):8010}"
cd "$D"
listening() { [ -n "$(ss -Hltn "sport = :$1")" ]; }
if listening 7870; then echo "8B app already on 7870"; else
PERCEPT_MODELS=embed EMBED_MODEL=Qwen/Qwen3-VL-Embedding-8B EMBED_QUANT=int8 \
PERCEPT_ROLE=qwen-8b-embedder PERCEPT_PROVIDER="${PERCEPT_PROVIDER:-$(hostname -s)}" HF_HOME="$D/hf" HF_HUB_OFFLINE=0 PYTHONUNBUFFERED=1 \
    nohup "$D/venv/bin/python" -m uvicorn app:app --host 127.0.0.1 --port 7870 --workers 1 \
    --log-level info >> "$D/app.log" 2>&1 < /dev/null &
echo "8B app pid $!"
fi
if listening "${LISTEN##*:}"; then echo "gate already on $LISTEN"; else
nohup python3 "$(dirname "$0")/gate.py" --listen "$LISTEN" --upstream 127.0.0.1:7870 \
    --auth-file "$D/api-auth" --health /healthz=/healthz --post /embed --post /embed-video \
    >> "$D/gate.log" 2>&1 < /dev/null &
echo "gate pid $! on $LISTEN"
fi
