#!/bin/bash
# Run a list of run_belief_ssl.py jobs, one per GPU at a time.
#   scripts/run_belief_ssl_queue.sh <file>     each line: <tag> [arguments ...]
# Runs that already have scores are skipped.
cd "$(dirname "$0")/.." || exit 1
gpus=${GPUS:-4}
worker() {
  gpu=$1
  awk -v g="$gpu" -v n="$gpus" '(NR - 1) % n == g' "$2" | while read -r tag rest; do
    [ -s "outputs/ssl/logs/$tag.json" ] && continue
    # shellcheck disable=SC2086
    scripts/run_belief_ssl_one.sh "$gpu" "$tag" $rest < /dev/null
  done
}
for gpu in $(seq 0 $((gpus - 1))); do worker "$gpu" "$1" & done
wait
