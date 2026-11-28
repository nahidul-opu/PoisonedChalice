#!/bin/bash

#
#   bash slurm/submit_extract.sh
#   SPLITS="dev" EXTRA_ARGS="--n-layers all" bash slurm/submit_extract.sh
#   FIT_TIME=24:00:00 bash slurm/submit_extract.sh
#

set -euo pipefail

SPLITS="${SPLITS:-fit dev validation}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
FIT_TIME="${FIT_TIME:-12:00:00}"      # time limit of the fit job
SPLIT_TIME="${SPLIT_TIME:-01:00:00}"  # time limit of every other split's job (dev, validation, ...)

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_DIR/slurm/config.sh"
account="$(cfg slurm.account)"
mail_user="$(cfg slurm.mail_user)"
mail_type="$(cfg slurm.mail_type END,FAIL)"
if [ -z "$account" ]; then
    echo "Set slurm.account in $CONFIG (see config.example.json)" >&2
    exit 1
fi
if [[ "$EXTRA_ARGS" != *"--features "* ]]; then
    echo "Pick the features of one store with --features in EXTRA_ARGS (its folder comes from feature_dirs in $CONFIG)" >&2
    exit 1
fi
sbatch_opts=(--account="$account")
if [ -n "$mail_user" ]; then
    sbatch_opts+=(--mail-user="$mail_user" --mail-type="$mail_type")
fi

read -ra split_list <<< "$SPLITS"
if [ "${#split_list[@]}" -eq 0 ]; then
    echo "No tasks: set SPLITS" >&2
    exit 1
fi

cd "$PROJECT_DIR"
mkdir -p Output/slurm_logs
export EXTRA_ARGS CONFIG
for split in "${split_list[@]}"; do
    if [ "$split" = "fit" ]; then time_limit="$FIT_TIME"; else time_limit="$SPLIT_TIME"; fi
    echo "split $split: --time=$time_limit"
    # one-task array (index 0) so run_extract.sh picks this split; options in "$@" come last and win
    SPLITS="$split" sbatch --array=0 --time="$time_limit" --export=ALL "${sbatch_opts[@]}" "$@" slurm/run_extract.sh
done
