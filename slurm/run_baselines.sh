#!/bin/bash
# One baseline (attack, split) per Slurm array task. Submit with slurm/submit_baselines.sh,
# which sizes the array from ATTACKS x SPLITS:
#
#   bash slurm/submit_baselines.sh
#   ATTACKS="mink_attack" SPLITS="dev test" EXTRA_ARGS="--k 10" bash slurm/submit_baselines.sh
#
# Task i runs the i-th pair in this order: for split in SPLITS, for attack in ATTACKS.
# Parallel tasks share Output/Results/<model>.csv (written under a file lock); tables and ROC figures
# are written only with EXTRA_ARGS="--save-reports". S_nov is NOT computed here.
#
# Setup (once, on a login node, from the project root):
#   module load python/3.11
#   python -m venv .venv-hpc && source .venv-hpc/bin/activate
#   pip install -r requirements.txt     # on Alliance clusters: pip install --no-index ... where wheels exist
#   mkdir -p Output/slurm_logs
#   MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh   # compute nodes are offline; also builds the
#                                                         # split id files in <cache_dir>/splits
#
# Runs are resumable: a task that hits its time limit or crashes continues from
# its submission file when resubmitted.
#
# The account and mail settings come from the slurm section of config.json (added by
# submit_baselines.sh), and hf_home is exported as HF_HOME unless already set. The venv
# is slurm.venv (default .venv-hpc), unless VENV is set.
#
# The defaults below target Alliance Nibi (H100 80GB). For Grex, swap the GPU line
# for its partition, e.g.:
#   #SBATCH --partition=<grex-gpu-partition>
#   #SBATCH --gpus=1
#SBATCH --job-name=pc-baselines
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=Output/slurm_logs/%x-%A_%a.out

set -uo pipefail

MODEL="${MODEL:-bigcode/starcoder2-3b}"
SPLITS="${SPLITS:-dev test}"
ATTACKS="${ATTACKS:-loss_attack mink_attack}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"          # e.g. "--k 10" or "--overwrite"
MODULES="${MODULES:-gcc arrow python/3.11}"

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/slurm/config.sh"
VENV="${VENV:-$(cfg_path slurm.venv .venv-hpc)}"

# Pick this task's (attack, split)
tasks=()
for split in $SPLITS; do
    for attack in $ATTACKS; do
        tasks+=("$attack $split")
    done
done
task_id="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$task_id" -ge "${#tasks[@]}" ]; then
    echo "Array index $task_id out of range: only ${#tasks[@]} tasks (${tasks[*]})" >&2
    exit 1
fi
read -r attack split <<< "${tasks[$task_id]}"

if command -v module >/dev/null 2>&1 && [ -n "$MODULES" ]; then
    module load $MODULES
fi
source "$VENV/bin/activate"

# Model and dataset come from the caches filled by slurm/prefetch.sh.
export HF_HOME="${HF_HOME:-$(cfg_path hf_home .hf_home)}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TQDM_DISABLE=1                 # progress goes to Output/Logs/*.log every 10% instead
export PYTHONUNBUFFERED=1

echo "job=${SLURM_ARRAY_JOB_ID:-local}_${task_id} host=$(hostname) model=$MODEL attack=$attack split=$split"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
python "baseline/$attack.py" --model "$MODEL" --split "$split" --batch-size "$BATCH_SIZE" --config "$CONFIG" $EXTRA_ARGS
