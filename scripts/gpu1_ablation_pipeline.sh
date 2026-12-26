#!/bin/bash
set -euo pipefail

# GPU 1 Serial Pipeline: SMTR Frozen Ablation → PARSeq Training → NRTR Training
# 用途: 确保 GPU 1 持续工作，任务串联执行，无停机

REPO_SMTR="/home/gyf/smtr-focalsvtr-reproduction"
REPO_SVTR="/home/gyf/svtrv2-distillation"
GPU_ID=1
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ============================================================
# Phase 1: SMTR Frozen Identity Ablation on GPU 1 (3 hours)
# ============================================================
echo "[$(date)] ========== PHASE 1: SMTR Frozen Ablation =========="
cd "$REPO_SMTR"

docker run --rm \
  --user 1001:1001 \
  -e PYTHONPATH=/workspace/upstream/OpenOCR:/workspace/research \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  --shm-size 8g \
  --entrypoint python \
  -v "$REPO_SMTR:/workspace" \
  -w /workspace/upstream/OpenOCR \
  --gpus "device=$GPU_ID" \
  smtr-focalsvtr:ngc25.12 \
  -u /workspace/frozen_ablation_smtr.py \
  2>&1 | tee "results/frozen_ablation_smtr_${TIMESTAMP}.log"

echo "[$(date)] ✓ SMTR Frozen Ablation Complete"
sleep 5

# ============================================================
# Phase 2: PARSeq 20-epoch Baseline Training (10-12 hours)
# ============================================================
echo "[$(date)] ========== PHASE 2: PARSeq Baseline Training =========="
cd "$REPO_SVTR"

OUTPUT_DIR="output/rec/parseq_baseline_20epoch_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"

docker run --rm \
  --user 1001:1001 \
  -e PYTHONPATH=/workspace:/workspace/tools \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  --shm-size 16g \
  -v "$REPO_SVTR:/workspace" \
  -v "$REPO_SVTR/data:/workspace/data" \
  -w /workspace \
  --gpus "device=$GPU_ID" \
  svtrv2-distillation:recovery-20261030 \
  python tools/train_rec.py \
    -c reproduction/norm_ablation/configs/parseq_u14m_pathfix.yml \
    -o "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/training_${TIMESTAMP}.log"

echo "[$(date)] ✓ PARSeq Training Complete"
sleep 5

# ============================================================
# Phase 3: NRTR 20-epoch Baseline Training (10-12 hours)
# ============================================================
echo "[$(date)] ========== PHASE 3: NRTR Baseline Training =========="

OUTPUT_DIR_NRTR="output/rec/nrtr_baseline_20epoch_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR_NRTR"

docker run --rm \
  --user 1001:1001 \
  -e PYTHONPATH=/workspace:/workspace/tools \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  --shm-size 16g \
  -v "$REPO_SVTR:/workspace" \
  -v "$REPO_SVTR/data:/workspace/data" \
  -w /workspace \
  --gpus "device=$GPU_ID" \
  svtrv2-distillation:recovery-20261030 \
  python tools/train_rec.py \
    -c reproduction/norm_ablation/configs/nrtr_u14m_pathfix.yml \
    -o "$OUTPUT_DIR_NRTR" \
  2>&1 | tee "$OUTPUT_DIR_NRTR/training_${TIMESTAMP}.log"

echo "[$(date)] ✓ NRTR Training Complete"
sleep 5

# ============================================================
# Phase 4: MATRN 20-epoch Baseline Training (10-12 hours)
# ============================================================
echo "[$(date)] ========== PHASE 4: MATRN Baseline Training =========="

OUTPUT_DIR_MATRN="output/rec/matrn_baseline_20epoch_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR_MATRN"

docker run --rm \
  --user 1001:1001 \
  -e PYTHONPATH=/workspace:/workspace/tools \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  --shm-size 16g \
  -v "$REPO_SVTR:/workspace" \
  -v "$REPO_SVTR/data:/workspace/data" \
  -w /workspace \
  --gpus "device=$GPU_ID" \
  svtrv2-distillation:recovery-20261030 \
  python tools/train_rec.py \
    -c reproduction/norm_ablation/configs/matrn_u14m_pathfix.yml \
    -o "$OUTPUT_DIR_MATRN" \
  2>&1 | tee "$OUTPUT_DIR_MATRN/training_${TIMESTAMP}.log"

echo "[$(date)] ✓ MATRN Training Complete"

# ============================================================
# Pipeline Complete
# ============================================================
echo "[$(date)] ========== ALL PHASES COMPLETE =========="
echo "SMTR Ablation Results: $REPO_SMTR/results/frozen_ablation_smtr/"
echo "PARSeq Checkpoint: $REPO_SVTR/$OUTPUT_DIR/best.pth"
echo "NRTR Checkpoint: $REPO_SVTR/$OUTPUT_DIR_NRTR/best.pth"
echo "MATRN Checkpoint: $REPO_SVTR/$OUTPUT_DIR_MATRN/best.pth"
