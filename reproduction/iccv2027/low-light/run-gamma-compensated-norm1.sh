#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/home/gyf
study="$base/research-audits/iccv2027-idea-20261202/experiments"
audit="$study/results/dec05"
out="$audit/low-light"
while systemctl --user is-active --quiet gyf-smtr-error-localization-recovery-20261205.service; do
    sleep 15
done
test -s "$audit/eval-alignment/local-50/predictions.jsonl"
exec 9>"$audit/gpu2.lock"
flock 9
test -z "$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader)"
sha256sum -c gamma-compensated-norm1-protocol.sha256
mkdir -p "$out"
test ! -e "$out/gamma-compensated-norm1/result.json"
docker run --rm --label gyf.branch=C --gpus device=2 --user "$(id -u):$(id -g)" \
 --cpus 4 --shm-size 2g \
 -e USER=gyf -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
 -e PYTHONUNBUFFERED=1 \
 -e PYTHONPATH="/study:$base/svtrv2-distillation:$base/smtr-focalsvtr-reproduction/research" \
 -v "$study:/study:ro" -v "$out:/study/results" \
 -v "$study/results/valid.json:/study/results/valid.json:ro" \
 -v "$study/results/dark-probe:/study/archive-dark-probe:ro" \
 -v "$base/svtrv2-distillation:$base/svtrv2-distillation:ro" \
 -v "$base/smtr-focalsvtr-reproduction:$base/smtr-focalsvtr-reproduction:ro" \
 -w "$base/svtrv2-distillation" --entrypoint python svtrv2-distillation:recovery-20261030 \
 "$PWD/gamma_compensated_norm1.py"
test -s "$out/gamma-compensated-norm1/result.json"
python3 - "$out/gamma-compensated-norm1" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
r = json.loads((folder / "result.json").read_text())
lines = ["# C 线六层 γ 补偿扫描", "",
         "U14M 训练侧 Dev 5,000 张，固定发布权重。每档干净图与 k=20 同图配对。", "",
         "| c | 干净词准 | 干净变化 | k=20 词准 | k=20 变化 | 干净 / k=20 严格词准 |",
         "|---:|---:|---:|---:|---:|---:|"]
for c, scores in r["scores"].items():
    a, b = scores["1"], scores["20"]
    lines.append(f'| {c} | {a["correct"]:.2%} | {a["delta_pp"]:+.2f} pp | {b["correct"]:.2%} | {b["delta_pp"]:+.2f} pp | {a["strict_correct"]:.2%} / {b["strict_correct"]:.2%} |')
if r["passing_c"]:
    lines += ["", f'通过档位 {r["passing_c"]}。下一步 L1 等待用户确认。']
else:
    lines += ["", "没有档位同时满足干净位移绝对值 ≤0.30 pp、k=20 增益 ≥1.0 pp。L1 等待用户确认。"]
lines += ["", "[完整分档与逐层幅度](result.json) · [逐样本预测](predictions.jsonl) · [冒烟检查](smoke.json)"]
(folder / "report.md").write_text("\n".join(lines) + "\n")
PY
