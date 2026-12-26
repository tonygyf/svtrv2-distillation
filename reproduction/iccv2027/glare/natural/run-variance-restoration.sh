#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=/home/gyf
study="$base/research-audits/iccv2027-idea-20261202/experiments"
svtr="$base/svtrv2-distillation"
smtr="$base/smtr-focalsvtr-reproduction"
tt="$base/1-1-2-2-3-mm24/data/raw/totaltext"
if (( $# != 3 )); then echo "Usage: $0 SCREEN_DIR HUMAN_REVIEW_CSV VERIFIED_STAGE1_SUMMARY"; exit 2; fi
items=()
for p in "$@"; do
  q=$(realpath -e "$p")
  case "$q" in "$here"/*) items+=("$q");; *) echo "Review files must remain under $here"; exit 2;; esac
done
mkdir -p "$here/runs"
out=$(mktemp -d "$here/runs/restoration-XXXXXXXX")
echo "Receipt destination: $out/natural"
exec docker run --rm --pull=never --network=none --gpus device=1 --user "$(id -u):$(id -g)" \
 --cpus 4 --shm-size 2g -e USER=gyf -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
 -e PYTHONDONTWRITEBYTECODE=1 -e "PYTHONPATH=/study:$svtr:$smtr/research" \
 -v "$study:/study:ro" -v "$svtr:$svtr:ro" -v "$smtr:$smtr:ro" -v "$tt:$tt:ro" -v "$out:/results" \
 -w "$svtr" --entrypoint python iccv2027-ocr:w1 -u "$here/restore_variance.py" \
 --screen "${items[0]}" --review "${items[1]}" --stage1 "${items[2]}" --out /results/natural
