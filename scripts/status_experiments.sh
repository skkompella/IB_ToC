#!/usr/bin/env bash
# One-shot status report for the experiment queues (tier1/tier2/...).
#
# Shows per-queue job states (done/running/paused/failed/pending), the
# in-flight run's epoch progress + ETA (parsed from its training CSV, since
# stdout is tqdm noise), the PAUSE-file state, and GPU load.
#
# Usage: ./scripts/status_experiments.sh

cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE

echo "=== IB-ToC experiment status — $(date '+%F %T') ==="

[[ -f "$PAUSE_FILE" ]] \
    && echo "PAUSE file: PRESENT (runs will stop at next epoch boundary)" \
    || echo "PAUSE file: absent"

queues=$(pgrep -fa "run_tier[0-9]_queue.sh" | grep -v pgrep || true)
[[ -n "$queues" ]] && echo "Queue processes: $queues" || echo "Queue processes: none"

for qlog in "$LOG_DIR"/tier[0-9]_queue.log; do
    [[ -f "$qlog" ]] || continue
    tier=$(basename "$qlog" _queue.log)
    epochs=$(grep -oP 'Queue start: \d+ jobs, \K\d+' "$qlog" | tail -1)
    epochs=${epochs:-150}
    echo
    echo "--- ${tier} (${epochs} epochs/job) ---"

    # Enumerate jobs from the queue script (authoritative — queue logs get
    # truncated on resume, so absent START lines don't mean "pending").
    qscript="run_${tier}_queue.sh"
    if [[ -f "$qscript" ]]; then
        # Job names may contain '.' (e.g. G2_kd0.5_C128) — match anything up to '|'.
        # Tier-4 lines are "kind|name|..." (kind in joint/pretrain/teacher);
        # earlier tiers are "name|...".
        job_list=$(grep -oP '^\s*"\K[^"]+' "$qscript" | awk -F'|' \
            '{ print ($1=="joint" || $1=="pretrain" || $1=="teacher") ? $2 : $1 }')
    else
        job_list=$(grep -oP '===== START \K\S+' "$qlog" | awk '!seen[$0]++')
    fi
    while read -r job; do
        state="PENDING"
        grep -q "===== START $job" "$qlog" && state="RUNNING"
        grep -q "===== FAILED $job" "$qlog" && state="FAILED"
        grep -q "===== PAUSED $job" "$qlog" && state="PAUSED"
        [[ -f "$LOG_DIR/${tier}_${job}.done" ]] && state="DONE"

        if [[ "$state" == "RUNNING" ]]; then
            # Locate the run CSV via the info line following this job's START
            # ("C=<C> tag=<tag> flags: ..." — same format in every tier).
            info=$(grep -A1 "===== START $job" "$qlog" | tail -1)
            C=$(grep -oP 'C=\K\d+' <<<"$info")
            tag=$(grep -oP 'tag=\K\S+' <<<"$info")
            csvf="$LOG_DIR/joint_nohead_A_C${C}_beta0.01_conv_se_gap_${tag}.csv"
            if [[ -f "$csvf" ]]; then
                progress=$(awk -F, '
                    NR==1 { for (i=1;i<=NF;i++) if ($i=="val_acc") v=i; next }
                    { n=NR-1; last=$v; if ($v>best) best=$v }
                    END { printf "%d %s %.4f", n, last, best }' "$csvf")
                read -r done_ep last_acc best_acc <<<"$progress"
                start_line=$(grep "===== START $job" "$qlog" | tail -1)
                start_ts=$(date -d "$(grep -oP '\[\w+\] \K[0-9-]+ [0-9:]+' <<<"$start_line")" +%s 2>/dev/null)
                now_ts=$(stat -c %Y "$csvf")
                if [[ -n "$start_ts" && "$done_ep" -gt 0 ]]; then
                    per_ep=$(( (now_ts - start_ts) / done_ep ))
                    eta_min=$(( per_ep * (epochs - done_ep) / 60 ))
                    eta="~${eta_min}min left (${per_ep}s/epoch)"
                else
                    eta="ETA unknown"
                fi
                printf "  %-22s %-8s epoch %s/%s  last=%.1f%% best=%.1f%%  %s\n" \
                    "$job" "$state" "$done_ep" "$epochs" \
                    "$(awk "BEGIN{print $last_acc*100}")" \
                    "$(awk "BEGIN{print $best_acc*100}")" "$eta"
                continue
            fi
        fi
        printf "  %-22s %s\n" "$job" "$state"
    done <<<"$job_list"
done

echo
if command -v nvidia-smi >/dev/null; then
    echo "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader)"
fi
training=$(pgrep -fa "train/joint_vib.py" | grep -v "pgrep\|forkserver" | head -1 || true)
[[ -n "$training" ]] && echo "Training PID: ${training%% *}" || echo "Training: none running"
