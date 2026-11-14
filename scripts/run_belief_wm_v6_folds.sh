#!/bin/bash
# Run BeliefWMv6 on the five expanding folds, one run per GPU, four at a time.
#
#   scripts/run_belief_wm_v6_folds.sh <name> "<seeds>" [arguments of run_belief_wm_v6.py ...]
#   scripts/run_belief_wm_v6_folds.sh main "0 1 2"
#   scripts/run_belief_wm_v6_folds.sh no_person "0" --person-weight 0
#
# Writes outputs/v6/logs/<name>_f<fold>_s<seed>.json (the scores) and .err (the log);
# scripts/tabulate_belief_wm_v6.py pools them.
cd "$(dirname "$0")/.." || exit 1
mkdir -p outputs/v6/logs
name=$1; seeds=$2; shift 2; gpu=0
gpus=${GPUS:-4}
for seed in $seeds; do
  for fold in 0 1 2 3 4; do
    tag=${name}_f${fold}_s${seed}
    CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/run_belief_wm_v6.py --tag "$tag" \
      --fold "$fold" --seed "$seed" "$@" 2> "outputs/v6/logs/$tag.err" \
      | tail -n 1 > "outputs/v6/logs/$tag.json" &
    gpu=$(( (gpu + 1) % gpus )); [ $gpu -eq 0 ] && wait
  done
done
wait
