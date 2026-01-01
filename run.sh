#!/usr/bin/env bash
set -euo pipefail

run_one() {
  local dataset="$1"
  python train_stage_2.py --dataset "${dataset}" >/dev/null 2>&1 &
}

# run_one "celeba"
run_one "affectnet"
# run_one "jigsaw"
