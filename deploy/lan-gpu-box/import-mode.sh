#!/usr/bin/env bash
# Import mode for a local GPU box: the Bonsai caption node (one slot) and the 8B embedder,
# each behind its password gate. Run by Arke's machine control (the `import` use) to
# switch the box between work; safe to run either command twice.
#   import-mode.sh start    start whatever of the four is not already listening
#   import-mode.sh stop     stop the four, by the port each one holds
#   import-mode.sh status   print the four ports and who holds them
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ports=(8001 8000 7870 8010)   # llama-server, its gate, the 8B app, its gate
case "${1:-}" in
  start)
    PARALLEL="${PARALLEL:-1}" bash "$here/run.sh"
    bash "$here/run-embed8b.sh" ;;
  stop)
    for p in "${ports[@]}"; do fuser -s -k -TERM "$p/tcp" || true; done
    for _ in $(seq 30); do
      held=0; for p in "${ports[@]}"; do fuser -s "$p/tcp" && held=1; done
      [ "$held" = 0 ] && break; sleep 1
    done
    for p in "${ports[@]}"; do fuser -s -k -KILL "$p/tcp" || true; done
    echo "stopped" ;;
  status)
    for p in "${ports[@]}"; do echo "$p: $(fuser "$p/tcp" 2>/dev/null || echo free)"; done ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
