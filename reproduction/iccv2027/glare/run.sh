#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec /home/gyf/research-audits/iccv2027-idea-20261202/experiments/branch-run.sh "$PWD" svtrv2-distillation:recovery-20261030 rectified.py infer glare svtr "$@"
