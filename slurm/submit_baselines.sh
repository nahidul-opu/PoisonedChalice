#!/bin/bash
# Submit slurm/run_baselines.sh as an array with one task per (attack, split).
# Run from the project root. Settings are environment variables (same as run_baselines.sh):
#
#   bash slurm/submit_baselines.sh
#   ATTACKS="loss_attack mink_attack" SPLITS="dev test validation" MAX_PARALLEL=2 bash slurm/submit_baselines.sh
#
# The account and mail settings come from the slurm section of config.json
# (see config.example.json). Extra sbatch options can follow and win over the config,
# e.g. `bash slurm/submit_baselines.sh --time=04:00:00`.
# When the tasks finish, run build_novelty_baseline.py by hand (no GPU needed).
set -euo pipefail

SPLITS="${SPLITS:-dev test}"
ATTACKS="${ATTACKS:-loss_attack mink_attack}"
MAX_PARALLEL="${MAX_PARALLEL:-}"      # cap on tasks running at once (empty = no cap)

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_DIR/slurm/config.sh"
account="$(cfg slurm.account)"
mail_user="$(cfg slurm.mail_user)"
mail_type="$(cfg slurm.mail_type END,FAIL)"
if [ -z "$account" ]; then
    echo "Set slurm.account in $CONFIG (see config.example.json)" >&2
    exit 1
fi
sbatch_opts=(--account="$account")
if [ -n "$mail_user" ]; then
    sbatch_opts+=(--mail-user="$mail_user" --mail-type="$mail_type")
fi

read -ra split_list <<< "$SPLITS"
read -ra attack_list <<< "$ATTACKS"
n=$(( ${#split_list[@]} * ${#attack_list[@]} ))
if [ "$n" -eq 0 ]; then
    echo "No tasks: set ATTACKS and SPLITS" >&2
    exit 1
fi

array="0-$((n - 1))${MAX_PARALLEL:+%$MAX_PARALLEL}"
i=0
for split in "${split_list[@]}"; do
    for attack in "${attack_list[@]}"; do
        echo "task $i: $attack $split"
        i=$((i + 1))
    done
done

cd "$PROJECT_DIR"
mkdir -p Output/slurm_logs
export SPLITS ATTACKS CONFIG
sbatch --array="$array" --export=ALL "${sbatch_opts[@]}" "$@" slurm/run_baselines.sh
