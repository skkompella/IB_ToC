#!/usr/bin/env bash
#
# Auto-sweep watcher: polls the Tier-2 done markers and runs the (idempotent,
# marker-gated) sweep script whenever a finished job lacks an up-to-date sweep
# CSV. Exits when every Tier-2 job is done AND swept, or after MAX_HOURS.
#
# This is a SEPARATE process on purpose — the running queue script must not be
# edited in place. For future queues (tier-3+), fold the sweep call directly
# into the queue script right after the done-marker `touch` instead.
#
# Usage:
#   nohup ./scripts/watch_and_sweep.sh > results/logs/watch_and_sweep.log 2>&1 &
#   MAX_HOURS=48 ./scripts/watch_and_sweep.sh     # override the 24h default

cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

MAX_HOURS="${MAX_HOURS:-24}"
POLL_SEC=60
LOG_DIR=results/logs
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))

MARKERS=(
    tier2_F1_kdsnrext_C128
    tier2_F2_kd_C8
    tier2_F2_kd_C4
    tier2_F3_snrext15_C4
    tier2_F2_kd_C16
    tier2_F2_kd_C32
    tier2_F2_kd_C64
)

echo "[watch] $(date '+%F %T') Watching ${#MARKERS[@]} Tier-2 jobs (max ${MAX_HOURS}h, poll ${POLL_SEC}s)."

while true; do
    # Sweep script is idempotent: marker-gated + freshness-checked, so calling
    # it repeatedly only does GPU work when a new finished job needs a sweep.
    need_sweep=$(./scripts/run_tier2_sweeps.sh 2>&1 | tee /dev/stderr | grep -c "sweeping" || true)
    [[ "$need_sweep" -gt 0 ]] && echo "[watch] $(date '+%F %T') ran $need_sweep sweep(s)."

    all_done=1
    for m in "${MARKERS[@]}"; do
        [[ -f "$LOG_DIR/${m}.done" ]] || { all_done=0; break; }
    done
    if [[ "$all_done" -eq 1 ]]; then
        # One final invocation above already swept everything; confirm no work left.
        remaining=$(./scripts/run_tier2_sweeps.sh 2>&1 | grep -c "sweeping" || true)
        if [[ "$remaining" -eq 0 ]]; then
            echo "[watch] $(date '+%F %T') All Tier-2 jobs done and swept. Exiting."
            exit 0
        fi
    fi
    if (( $(date +%s) > deadline )); then
        echo "[watch] $(date '+%F %T') MAX_HOURS=${MAX_HOURS} reached — exiting with jobs still pending."
        exit 1
    fi
    sleep "$POLL_SEC"
done
