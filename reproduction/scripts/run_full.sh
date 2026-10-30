#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
trap 'python -m reproduction.scripts.report' EXIT
python reproduction/scripts/download_data.py > logs/download-data.log 2>&1
python -m reproduction.tests.test_losses > reproduction/results/loss-tests.txt
python -m reproduction.scripts.run_suite > logs/full-suite.log 2>&1
