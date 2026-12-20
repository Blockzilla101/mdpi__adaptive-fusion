#!/bin/bash
#SBATCH --job-name=timestamp_aligned_sweep
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project directory}"

# Load/activate your cluster's CUDA and Python environment here if needed.
# Example only; module names differ between HPC systems:
# module load cuda
# source .venv/bin/activate

# Run after the timestamp_grid_v2 caches have been built/transferred.
REQUIRE_CACHES=1 \
PLAN=finalize FINAL_TAG=timestamp_aligned \
WINDOW_GRID="5:2 10:5 20:10 30:15 40:20" \
EMOTION_METRIC=video_macro_f1 VALENCE_METRIC=video_macro_f1 BINARY_METRIC=video_macro_f1 \
VALENCE_ARGS="--lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1 --epochs 160 --patience 25" \
GPUS="0 1" THREADS="${SLURM_CPUS_PER_TASK:-8}" BATCH=1024 \
bash run_all.sh
