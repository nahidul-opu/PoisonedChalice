#!/bin/bash

# Submit the learned-attack training of every run config (*.json) in CONFIG_DIR as one Slurm array (task i = the i-th
# config, sorted by name). Run from the project root. Settings are environment variables (see run_train.sh):
#
#   CONFIG_DIR=./run_configs bash slurm/submit_train.sh
#   CONFIG_DIR=... MAX_PARALLEL=4 bash slurm/submit_train.sh               # at most 4 tasks at once
#   CONFIG_DIR=... EXTRA_ARGS="--fit-limit 5000 --out-dir Output/quick" bash slurm/submit_train.sh --time=02:00:00
#

set -euo pipefail

MAX_PARALLEL="${MAX_PARALLEL:-}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_DIR/slurm/config.sh"
account="$(cfg slurm.account)"
mail_user="$(cfg slurm.mail_user)"
mail_type="$(cfg slurm.mail_type END,FAIL)"
if [ -z "$account" ]; then
    echo "Set slurm.account in $CONFIG (see config.example.json)" >&2
    exit 1
fi
if [ -z "${CONFIG_DIR:-}" ]; then
    echo "Set CONFIG_DIR to a folder of run configs (*.json)" >&2
    exit 1
fi
cd "$PROJECT_DIR"
if [ ! -d "$CONFIG_DIR" ]; then
    echo "CONFIG_DIR $CONFIG_DIR is not a folder" >&2
    exit 1
fi
CONFIG_DIR="$(cd "$CONFIG_DIR" && pwd)"  # absolute, so the jobs find the files whatever their working directory
mapfile -t configs < <(LC_ALL=C find "$CONFIG_DIR" -maxdepth 1 -name '*.json' -type f | LC_ALL=C sort)
n="${#configs[@]}"
if [ "$n" -eq 0 ]; then
    echo "No *.json run configs in $CONFIG_DIR" >&2
    exit 1
fi

# every config must be JSON with its own name (two runs with one name would share, and wipe, one run folder)
python3 - "${configs[@]}" <<'PY'
import collections, json, sys
names = collections.defaultdict(list)
for path in sys.argv[1:]:
    try:
        names[json.load(open(path)).get("name")].append(path)
    except (OSError, ValueError, AttributeError) as err:
        sys.exit(f"{path}: not a JSON run config ({err})")
if None in names:
    sys.exit(f"run configs without a name: {names[None]}")
dup = {n: p for n, p in names.items() if len(p) > 1}
if dup:
    sys.exit("run configs share a name (each run needs its own): "
             + "; ".join(f"{n}: {', '.join(p)}" for n, p in dup.items()))
PY

sbatch_opts=(--account="$account" --export=ALL)
if [ -n "$mail_user" ]; then
    sbatch_opts+=(--mail-user="$mail_user" --mail-type="$mail_type")
fi
mkdir -p Output/slurm_logs
export CONFIG_DIR CONFIG

array="0-$((n - 1))"
if [ -n "$MAX_PARALLEL" ]; then
    array="$array%$MAX_PARALLEL"
fi
echo "training array of $n run configs from $CONFIG_DIR (--array=$array):"
for i in "${!configs[@]}"; do
    echo "  task $i: $(basename "${configs[$i]}")"
done
sbatch --array="$array" "${sbatch_opts[@]}" "$@" slurm/run_train.sh
