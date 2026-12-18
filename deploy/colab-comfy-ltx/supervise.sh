#!/usr/bin/env bash
# Keep a Colab clip node running while Horae has clips, and stop it when it has none.
#   1. Wait until horaed reports clips queued (GET $HORAE/horae/health, clips.queued).
#   2. Ask Colab for a card, one at a time, in $CARDS order.
#   3. Run one kernel cell in the background (make_cell.py): setup.sh, then hold the
#      kernel busy while ComfyUI runs.
#   4. Every minute read Arke ($ARKE/gen/ltx) and horaed. After IDLE_MIN minutes with no
#      clips queued and nothing on the card: colab stop, back to 1. If Colab ends the
#      session itself: back to 1.
# Kernel cells only: `colab ssh` is refused (HTTP 403) on these runtimes.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export COLAB_CLI_ASSIGN_RETRIES=0
C="${COLAB:-colab} --auth=adc"
HORAE="${HORAE:-http://127.0.0.1:7405}"
ARKE="${ARKE:-http://127.0.0.1:7407}"
STATE="${STATE:-$HOME/.local/state/iris/colab}"
IDLE_MIN="${IDLE_MIN:-20}"
CARDS="${CARDS:-G4;A100 --high-mem;A100;H100}"
export HF_TOKEN_FILE TS_AUTHKEY_FILE
: "${HF_TOKEN_FILE:?}" "${TS_AUTHKEY_FILE:?}"
mkdir -p "$STATE"
ts() { date '+%F %T'; }
hq() { curl -s -m 10 "$HORAE/horae/health" | python3 -c 'import json,sys; print(json.load(sys.stdin)["clips"]["queued"])' 2>/dev/null || echo "?"; }
card() { curl -s -m 10 "$ARKE/gen/ltx" | python3 -c 'import json,sys; d=json.load(sys.stdin)["servers"]; c=[v for k,v in d.items() if "colab" in k]; print("gone" if not c else ("down" if not c[0]["up"] else (c[0]["running"] or 0)+(c[0]["pending"] or 0)))' 2>/dev/null || echo "?"; }
active() { $C usage 2>&1 | grep -o 'Active assignments: [0-9]*' | tr -dc 0-9; }
name_of() { echo "ltx-$(echo "$1" | tr -d ' -' | tr 'A-Z' 'a-z')"; }

while true; do
    said=0
    while true; do
        q=$(hq); [ "$q" != "?" ] && [ "$q" -gt 0 ] && break
        [ $said -eq 0 ] && { echo "$(ts) no clips queued in horae; waiting"; said=1; }
        sleep 60
    done
    echo "$(ts) horae has $q clips queued; asking for a card"
    IFS=';' read -ra tries <<< "$CARDS"
    for t in "${tries[@]}"; do $C stop -s "$(name_of "$t")" >/dev/null 2>&1; done

    S=; n=0
    while [ -z "$S" ]; do
        for t in "${tries[@]}"; do
            set -- $t
            if $C new -s "$(name_of "$t")" --gpu "$@" 2>&1 | grep -q 'Session READY'; then
                S=$(name_of "$t"); echo "$(ts) assigned: $t ($($C usage 2>&1 | grep -o 'Usage rate: [0-9.]*/hr'))"; break
            fi
        done
        [ -n "$S" ] && break
        n=$((n+1)); [ $((n % 20)) -eq 1 ] && echo "$(ts) no card yet (round $n)"
    done

    LOG="$STATE/cell-$S-$(date +%m%d-%H%M).log"
    python3 "$HERE/make_cell.py" "$STATE/cell.py"
    $C exec -s "$S" --timeout 0 -f "$STATE/cell.py" > "$LOG" 2>&1 &
    CELL=$!
    sleep 20; rm -f "$STATE/cell.py"
    echo "$(ts) setup running on $S (log $LOG)"

    up=0
    for i in $(seq 1 60); do
        sleep 30
        c=$(card); [[ "$c" =~ ^[0-9]+$ ]] && { up=1; break; }
        grep -q '^STOP' "$LOG" && break
    done
    grep -a -E '^stage: (hardware|weights|tailnet device|torch|ready)' "$LOG" | sed "s/^/$(ts) /"
    if [ $up -eq 0 ]; then
        echo "$(ts) $S did not come up as a clip server in 30 min; stopping it. $(grep -a '^STOP' "$LOG" | tail -1)"
        $C stop -s "$S" >/dev/null 2>&1; kill $CELL 2>/dev/null
        exit 1
    fi
    echo "$(ts) $S is up in Arke"

    idle=0; gone=0
    while true; do
        sleep 60
        c=$(card); q=$(hq)
        if [[ "$c" =~ ^[0-9]+$ ]]; then gone=0; else gone=$((gone+1)); fi
        if [ $gone -ge 3 ] && [ "$(active)" = 0 ]; then
            echo "$(ts) Colab ended $S itself; $(grep -a -E '^(heartbeat|STOP)' "$LOG" | tail -1)"
            kill $CELL 2>/dev/null; break
        fi
        if [ "$c" = 0 ] && [ "$q" = 0 ]; then idle=$((idle+1)); else idle=0; fi
        if [ $idle -ge $IDLE_MIN ]; then
            echo "$(ts) idle $IDLE_MIN min; stopping $S"
            $C stop -s "$S" 2>&1 | grep -v -E 'new version|colab update|silence'
            kill $CELL 2>/dev/null
            break
        fi
    done
done
