#!/usr/bin/env bash
set -euo pipefail
folder=reproduction/runs/textzoom-stratified-20261127
mkdir -p "$folder"
exec 9>"$folder/gpu0.lock"
flock -n 9
seed=42
for arm in original reverse; do
    if [[ -f "$folder/$arm-s$seed/complete.json" ]]; then
      continue
    fi
    printf '%s waiting_gpu0 %s %s\n' "$(date -Iseconds)" "$arm" "$seed"
    while true; do
      IFS=, read -r memory util < <(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
      if (( memory < 2048 && util < 10 )); then
        break
      fi
      sleep 30
    done
    printf '%s training_gpu0 %s %s\n' "$(date -Iseconds)" "$arm" "$seed"
    mkdir -p "$folder/$arm-s$seed"
    docker exec --user 1001:1001 -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=2 -e USER=gyf -e LOGNAME=gyf \
      svtrv2-early-gpu0-20261117 python -u -m reproduction.textzoom.stratified.train \
      --arm "$arm" --seed "$seed" >>"$folder/$arm-s$seed/train.log" 2>&1
done
printf '%s training_complete\n' "$(date -Iseconds)"
