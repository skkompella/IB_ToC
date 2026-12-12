#!/usr/bin/env bash
# Pause the Tier-1 experiment queue gracefully.
#
# Creates results/PAUSE. The in-flight training run saves a full resume
# checkpoint (<ckpt>_resume.pt) at the NEXT EPOCH BOUNDARY (~1 min) and exits;
# the queue then stops. Nothing is lost.
#
# Resume later with:
#   nohup ./scripts/run_tier1_queue.sh > results/logs/tier1_queue.log 2>&1 &

cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
touch results/PAUSE
echo "PAUSE requested ($(date '+%F %T')). The current run will stop at the next"
echo "epoch boundary and save its resume state. Watch it wind down with:"
echo "  tail -f results/logs/tier1_queue.log"
