#!/bin/bash
set -eu
cd "$(dirname "$0")"
[[ ${GPU:-cpu} == 1 || ${GPU:-cpu} == 3 ]] || { echo "MDiff4STR 发布解码器需要 CUDA，请使用 GPU=1 或 GPU=3" >&2; exit 2; }
exec /home/gyf/research-audits/iccv2027-idea-20261202/experiments/branch-run.sh "$PWD" svtrv2-distillation:recovery-20261030 disagreement.py dark "$@"
