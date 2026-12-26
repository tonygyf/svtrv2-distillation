#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=/home/gyf
study="$base/research-audits/iccv2027-idea-20261202/experiments"
key=stage0-all-norm1
test ! -e "$study/results/$key"
test -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)"
sha256sum -c "$key-protocol.sha256"
out=$(mktemp -d "$PWD/outputs/run-XXXXXXXX")
mkdir -p "$study/archive-dark-probe"
echo "本次输出 $out"
docker run --rm --label gyf.branch=C --label "gyf.run=$(basename "$out")" \
 --gpus device=1 --user "$(id -u):$(id -g)" --cpus 4 --shm-size 2g \
 -e USER=gyf -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
 -e PYTHONPATH="/study:$base/svtrv2-distillation:$base/smtr-focalsvtr-reproduction/research" \
 -v "$study:/study:ro" -v "$out:/study/results" \
 -v "$study/results/valid.json:/study/results/valid.json:ro" \
 -v "$study/results/dark-probe:/study/archive-dark-probe:ro" \
 -v "$base/svtrv2-distillation:$base/svtrv2-distillation:ro" \
 -v "$base/smtr-focalsvtr-reproduction:$base/smtr-focalsvtr-reproduction:ro" \
 -w "$base/svtrv2-distillation" --entrypoint python svtrv2-distillation:recovery-20261030 "$PWD/stage0_all_norm1.py"
test -f "$out/$key/result.json"
ln -sT "$out/$key" "$study/results/$key"
