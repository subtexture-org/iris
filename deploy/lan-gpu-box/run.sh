#!/usr/bin/env bash
# Start a Bonsai caption node on a local GPU box: llama-server on 127.0.0.1:8001 and the
# password gate on the tailnet address, port 8000. Same model, projector and settings as
# the Salad node (deploy/salad-vlm-bonsai/entrypoint.sh); PARALLEL defaults to 2 slots.
#   BONSAI_DIR  holds llama/ (the bundle), models/, api-auth (user:pass), logs  (default ~/bonsai)
#   LISTEN      gate address (default <tailscale ip -4>:8000)
set -euo pipefail
D="${BONSAI_DIR:-$HOME/bonsai}"
PARALLEL="${PARALLEL:-2}"
CTX_SIZE="${CTX_SIZE:-$((16384 * PARALLEL))}"
LISTEN="${LISTEN:-$(tailscale ip -4 | head -1):8000}"
export LD_LIBRARY_PATH="$D/llama/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_CUDA_BATCH_INVARIANT=1
nohup "$D/llama/bin/llama-server" \
    -m "$D/models/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf" \
    --mmproj "$D/models/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf" \
    --alias prism-ml/ternary-bonsai-2-27b \
    --host 127.0.0.1 --port 8001 \
    -ngl 99 -fa on -c "$CTX_SIZE" -np "$PARALLEL" -ctk q8_0 -ctv q8_0 \
    --image-max-tokens 1024 --spec-type draft-mtp --spec-draft-n-max 1 \
    --reasoning-effort medium --jinja --metrics \
    --temp 0.6 --min-p 0.05 --repeat-penalty 1.05 \
    >> "$D/llama.log" 2>&1 < /dev/null &
echo "llama-server pid $!"
nohup python3 "$(dirname "$0")/gate.py" --listen "$LISTEN" --upstream 127.0.0.1:8001 \
    --auth-file "$D/api-auth" >> "$D/gate.log" 2>&1 < /dev/null &
echo "gate pid $! on $LISTEN"
