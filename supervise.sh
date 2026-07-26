#!/usr/bin/env bash
# supervise.sh - keep a resumable runner alive.
#   * restarts it if it CRASHES (non-zero exit: flex 429, network drop, etc.)
#   * STOPS when the arm FINISHES cleanly (exit 0 = every scenario logged)
# Runners are resumable, so a restart skips already-logged scenarios - no rework.
#
# Set STEP 0 env vars in the terminal FIRST (they're inherited), then:
#   bash supervise.sh python baselines/handoff.py --dataset NEJM_Ext --start 0 --end 60
#
# Backoff between restarts grows 60s, 120s ... capped at 600s, so a long flex
# capacity outage doesn't get hammered.

cd "$(dirname "$0")" || exit 1

n=0
until "$@"; do
    code=$?
    n=$((n + 1))
    wait_s=$(( n * 60 )); [ "$wait_s" -gt 600 ] && wait_s=600
    echo "[$(date +%H:%M:%S)] EXIT $code - restart #$n in ${wait_s}s: $*" >&2
    sleep "$wait_s"
done
echo "[$(date +%H:%M:%S)] COMPLETED cleanly: $*" >&2
