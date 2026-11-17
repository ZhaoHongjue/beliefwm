#!/bin/bash
# One run of run_belief_ssl.py: scripts/run_belief_ssl_one.sh <gpu> <tag> [arguments ...]
# Writes outputs/ssl/logs/<tag>.json (the scores) and .err (the log).
cd "$(dirname "$0")/.." || exit 1
mkdir -p outputs/ssl/logs
gpu=$1; tag=$2; shift 2
CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/run_belief_ssl.py --tag "$tag" "$@" \
  2> "outputs/ssl/logs/$tag.err" | tail -n 1 > "outputs/ssl/logs/$tag.json"
