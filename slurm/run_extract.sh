#!/bin/bash
# Feature extraction (learned_attack/extract_features.py), one split per Slurm array task.
# Submit with slurm/submit_extract.sh, which submits one job per split with its own time limit
# (fit: FIT_TIME, default 12 h; other splits: SPLIT_TIME, default 1 h; the --time below is only the fallback):
#
#   bash slurm/submit_extract.sh
#   SPLITS="dev" EXTRA_ARGS="--n-layers all" bash slurm/submit_extract.sh
#
# Task i extracts split i of SPLITS (default: fit dev validation) into the feature store
# <features_dir>/<model>/<split>_<eval_set>/ (features_dir from config.json, or --features-dir in EXTRA_ARGS).
# Runs are resumable: a task that hits its time limit or crashes continues from the stored chunks when
# resubmitted, and a complete split is skipped without loading the model.
#
# Setup as for the baselines (see run_baselines.sh): venv, config.json with features_dir (point it at
# project or scratch storage with room: about 10 GB for StarCoder2-3B with the default 10 blocks), and
#   MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh   # model, dataset and the split id files
#
# The defaults below target Alliance Nibi (H100 80GB); see run_baselines.sh for Grex.
#SBATCH --job-name=pc-extract
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=Output/slurm_logs/%x-%A_%a.out

set -uo pipefail

MODEL="${MODEL:-bigcode/starcoder2-3b}"
SPLITS="${SPLITS:-fit dev validation}"
BATCH_SIZE="${BATCH_SIZE:-2}"          # files per forward pass; all hidden states of a batch stay in memory
EXTRA_ARGS="${EXTRA_ARGS:-}"          # e.g. "--n-layers all", "--features logit_lens" or "--overwrite"
MODULES="${MODULES:-gcc arrow python/3.11}"

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/slurm/config.sh"
VENV="${VENV:-$(cfg_path slurm.venv .venv-hpc)}"

read -ra split_list <<< "$SPLITS"
task_id="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$task_id" -ge "${#split_list[@]}" ]; then
    echo "Array index $task_id out of range: only ${#split_list[@]} splits (${split_list[*]})" >&2
    exit 1
fi
split="${split_list[$task_id]}"

if command -v module >/dev/null 2>&1 && [ -n "$MODULES" ]; then
    module load $MODULES
fi
source "$VENV/bin/activate"

# Model and dataset come from the caches filled by slurm/prefetch.sh.
export HF_HOME="${HF_HOME:-$(cfg_path hf_home .hf_home)}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TQDM_DISABLE=1                 # progress goes to Output/Logs/extract_*.log every 10% instead
export PYTHONUNBUFFERED=1

echo "job=${SLURM_ARRAY_JOB_ID:-local}_${task_id} host=$(hostname) model=$MODEL split=$split"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
python learned_attack/extract_features.py --model "$MODEL" --split "$split" --batch-size "$BATCH_SIZE" \
    --config "$CONFIG" $EXTRA_ARGS
