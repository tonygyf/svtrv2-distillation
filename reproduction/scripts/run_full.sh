#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
exec 9>logs/full-pipeline.lock
if ! flock -n 9 || pgrep -f '^python -m reproduction.scripts.run_suite$' >/dev/null; then
  echo 'The full experiment pipeline is already running.' >&2
  exit 1
fi
trap 'python -m reproduction.scripts.report' EXIT
python reproduction/scripts/download_data.py > logs/download-data.log 2>&1
python -m reproduction.tests.test_losses > reproduction/results/loss-tests.txt
python -m reproduction.scripts.run_suite > logs/full-suite.log 2>&1
