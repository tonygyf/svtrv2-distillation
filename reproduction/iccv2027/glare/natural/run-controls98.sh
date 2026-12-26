#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=/home/gyf
study="$base/research-audits/iccv2027-idea-20261202/experiments"
svtr="$base/svtrv2-distillation"
smtr="$base/smtr-focalsvtr-reproduction"
tt="$base/1-1-2-2-3-mm24/data/raw/totaltext"
if (( $# != 4 )); then echo "Usage: $0 SCREEN_DIR HUMAN_REVIEW_CSV CONTROLS_DIR CONTROL_REVIEW_CSV"; exit 2; fi
core=()
for p in "$@"; do
  q=$(realpath -e "$p")
  case "$q" in "$here"/*) core+=("$q");; *) echo "Review files must remain under $here"; exit 2;; esac
done
mkdir -p "$here/runs"
out=$(mktemp -d "$here/runs/controls98-XXXXXXXX")
echo "Receipt destination: $out/natural"
exec docker run --rm --pull=never --network=none --gpus device=1 --user "$(id -u):$(id -g)" \
 --cpus 4 --shm-size 2g -e MPLCONFIGDIR=/tmp/glare-mpl -e USER=gyf -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
 -e PYTHONDONTWRITEBYTECODE=1 -e "PYTHONPATH=/study:$svtr:$smtr/research" \
 -v "$study:/study:ro" -v "$svtr:$svtr:ro" -v "$smtr:$smtr:ro" -v "$tt:$tt:ro" -v "$out:/results" \
 -w "$svtr" --entrypoint python iccv2027-ocr:w1 -u "$here/validate_controls98.py" evaluate \
 --screen "${core[0]}" --review "${core[1]}" --controls-dir "${core[2]}" --control-review "${core[3]}" --out /results/natural
