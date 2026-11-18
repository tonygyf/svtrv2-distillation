"""Frozen follow-up on the same five folds and the archived anchor arms."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

OUT=ROOT/'reproduction/results/textzoom/oof-extended-20261118'
RUNS=ROOT/'reproduction/runs/textzoom-oof-extended-20261118'
ANCHORS=ROOT/'reproduction/runs/textzoom-oof-20261118'
ARMS=('safm','lsk','safm-lsk','dual-hr','dual-lr','late-dyt')
COMPARISONS=(
    ('safm','reverse'),('lsk','reverse'),('safm-lsk','reverse'),
    ('safm-lsk','safm'),('safm-lsk','lsk'),
    ('dual-hr','original'),('dual-lr','original'),('dual-hr','dual-lr'),('late-dyt','original'),
)
EPOCHS=30
