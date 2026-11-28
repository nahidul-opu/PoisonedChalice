#!/bin/bash

# Learned attack training (python -m learned_attack_model.run), one run config (JSON) per Slurm array task.
# Submit with slurm/submit_train.sh, which sizes the array from the configs:
#
#   CONFIG_DIR=./run_configs bash slurm/submit_train.sh
#

#SBATCH --job-name=pc-train
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=Output/slurm_logs/%x-%A_%a.out

set -uo pipefail

MODEL="${MODEL:-bigcode/starcoder2-3b}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
MODULES="${MODULES:-gcc arrow python/3.11}"

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/slurm/config.sh"
VENV="${VENV:-$(cfg_path slurm.venv .venv-hpc)}"

if [ -z "${CONFIG_DIR:-}" ] || [ ! -d "$CONFIG_DIR" ]; then
    echo "Set CONFIG_DIR to a folder of run configs (*.json), got '${CONFIG_DIR:-}'" >&2
    exit 1
fi
mapfile -t configs < <(LC_ALL=C find "$CONFIG_DIR" -maxdepth 1 -name '*.json' -type f | LC_ALL=C sort)
task_id="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$task_id" -ge "${#configs[@]}" ]; then
    echo "Array index $task_id out of range: only ${#configs[@]} configs in $CONFIG_DIR" >&2
    exit 1
fi
config="${configs[$task_id]}"

if command -v module >/dev/null 2>&1 && [ -n "$MODULES" ]; then
    module load $MODULES
fi
source "$VENV/bin/activate"

export HF_HOME="${HF_HOME:-$(cfg_path hf_home .hf_home)}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "job=${SLURM_ARRAY_JOB_ID:-local}_${task_id} host=$(hostname) model=$MODEL config=$config"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

python -m learned_attack_model.run "$config" --model "$MODEL" $EXTRA_ARGS
