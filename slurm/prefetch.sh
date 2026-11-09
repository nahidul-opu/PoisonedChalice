#!/bin/bash
# Download the model and dataset into the project caches, then build the split id files
# (<cache_dir>/splits, needed by SPLITS="dev test"). Run this on a LOGIN node
# (compute nodes usually have no internet), from the project root:
#
#   MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh
#
# Uses the same HF_HOME / dataset cache as slurm/run_baselines.sh: hf_home and cache_dir
# in config.json (defaults .hf_home/ and .cache/). An HF_HOME in the environment wins.
# The venv is slurm.venv in config.json (default .venv-hpc/), unless VENV is set.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-bigcode/starcoder2-3b}"
source "$PROJECT_DIR/slurm/config.sh"
VENV="${VENV:-$(cfg_path slurm.venv .venv-hpc)}"
MODULES="${MODULES:-gcc arrow python/3.11}"
export HF_HOME="${HF_HOME:-$(cfg_path hf_home .hf_home)}"

cd "$PROJECT_DIR"
if command -v module >/dev/null 2>&1 && [ -n "$MODULES" ]; then
    module load $MODULES
fi
source "$VENV/bin/activate"

python - "$MODEL" "$CONFIG" <<'EOF'
import sys
sys.path.insert(0, ".")
from huggingface_hub import snapshot_download
from utilities.config import get_path_setting
from utilities.data import LANGUAGES, load_hf_token, load_split

model, config = sys.argv[1:3]
token = load_hf_token(config)
cache_dir = get_path_setting("cache_dir", ".cache", config)
print(f"Model: {snapshot_download(model, token=token)}")
for split in ("train", "validation"):
    df = load_split(LANGUAGES, split, cache_dir, token)
    print(f"Dataset {split}: {len(df)} rows")
EOF

# Split id files (test/dev/fit/calib) in <cache_dir>/splits, with the seed from config.json
python -m utilities.splits --config "$CONFIG"
