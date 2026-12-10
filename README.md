# Multi-Layer Hybrid Features for White-Box Membership Inference on Code Language Models

*Course project for COMP 7950: Deep Learning, University of Manitoba. Instructor: Dr. Christopher Henry.*

This repository holds the code and results for a membership inference attack (MIA) on code language models. It is built on the task and data of the [Poisoned Chalice 2027](https://poisoned-chalice.org) competition (ICSE 2027). Given white-box access to a code LLM and one source file, the attack outputs a score: the higher the score, the more likely the file was in the model's training data. One use is auditing whether public code was used for training without consent.

**Target model:** `bigcode/starcoder2-3b`.
**Data:** [`Poisoned-Chalice/ICSE-2027-public`](https://huggingface.co/datasets/Poisoned-Chalice/ICSE-2027-public), in Go, Java, Python, Ruby and Rust. Members come from The Stack v2 and non-members from The Heap.

**Method.** One forward pass of the target model gives the output of every transformer block. For each file and block we store three pooled vectors:
- `mean_pool`: the mean over tokens
- `weighted_pool`: a SERSEM-weighted mean, where identifiers, literals and comments count more than keywords and syntax
- `last_token`: the state at the last token

Optionally we also store per-token logit-lens signals. A small attack model trained on these features outputs one score per file. The four architectures are `flat_mlp`, `probe_mlp`, `probe_gru` and `depth_gru`. The best attack, SL1, is a flat MLP on the step differences of the three pools over blocks 13–23.

**Metrics:** AUC-ROC, TPR at 1% FPR, and the competition score `S_final = ½ (AUC + S_nov)`. S_nov rewards members that few reference attacks catch.

**Results on test** (2,500 labelled validation files):

| Attack | AUC | TPR@1%FPR | S_nov | S_final |
|---|---|---|---|---|
| LOSS | 0.551 | 0.012 | 0.003 | 0.277 |
| MINK10 | 0.560 | 0.013 | 0.003 | 0.282 |
| **SL1** (flat_mlp, all three pool deltas) | **0.875** | **0.279** | **0.257** | **0.566** |
| SL2 (flat_mlp, + mean_pool + scalars) | 0.872 | 0.242 | 0.221 | 0.546 |
| SL5 (probe_mlp) | 0.870 | 0.236 | 0.215 | 0.543 |
| SL7 (probe_gru) | 0.865 | 0.207 | 0.190 | 0.528 |

Every number in the paper is in `Output/Results/bigcode_starcoder2-3b.csv`.

---

## Contents
1. [Folder structure](#1-folder-structure)
2. [Setup](#2-setup)
3. [Slurm setup](#3-slurm-setup)
4. [Baseline attacks: how to create one](#4-baseline-attacks-how-to-create-one)
5. [Baseline attacks: how to run them](#5-baseline-attacks-how-to-run-them)
6. [Features: how to add one](#6-features-how-to-add-one)
7. [Features: how to extract them](#7-features-how-to-extract-them)
8. [Attack models: how to create one](#8-attack-models-how-to-create-one)
9. [Attack models: how to train them](#9-attack-models-how-to-train-them)
10. [Evaluation](#10-evaluation)
11. [Analysis](#11-analysis)
12. [Qualitative analysis](#12-qualitative-analysis)

**Shortcuts.** You don't have to run everything:

| Goal | Steps | GPU |
|---|---|---|
| Check the reported numbers | 2, 10 (score files are committed) | no |
| Retrain the attack models | 2, download the features, 9, 10 | optional |
| Reproduce everything from scratch | 2–10 | yes (H100-class) |

---

## 1. Folder structure

```
.
├── baseline/                  baseline attacks, one script each
│   ├── loss_attack.py         LOSS: mean token log-probability
│   └── mink_attack.py         MINK<k>: mean log-prob of the k% least likely tokens
├── learned_attack/
│   ├── extract_features.py    feature extractor (one forward pass, writes the feature stores)
│   └── *_playground.ipynb     notebooks used while designing features and models
├── learned_attack_model/      attack models: training, scoring, data loading
│   ├── run.py                 train one run config, score dev/test/validation
│   ├── score.py               re-score a trained run from its checkpoints
│   ├── config.py              run-config schema and defaults
│   ├── data.py                reads the feature stores, builds the step differences
│   ├── train.py               training loop (early stopping, checkpoints, resume)
│   ├── layers.py              shared layers and the AttackModel base class
│   └── flat_mlp.py, probe_mlp.py, probe_gru.py, depth_gru.py   the four architectures
├── run_configs/               run configs (JSON) for every experiment
│   ├── all_options.jsonc      every option with its default (reference only)
│   ├── stage_a/, stage_a_1/, stage_b/, stage_c/   staged feature and model search
│   ├── all_combinations/      every pool combination × architecture (one folder per architecture)
│   ├── shortlist/             SL1–SL8: the best all-combinations configs with 3 seeds
│   └── ablation/              blocks, model size, loss, select_on (on SL1/SL2/SL5/SL7)
├── utilities/                 shared code: data, splits, runner, metrics, novelty, feature store, token weights
├── slurm/                     Slurm scripts (prefetch, baselines, extraction, training)
├── build_novelty_baseline.py  reference tables for S_nov
├── evaluate.py                AUC, TPR@1%FPR, S_nov, S_final for any attack
├── Analysis.ipynb             paper tables and figures
├── Qualitative.ipynb          false-positive analysis
├── LossAttack.ipynb           first LOSS baseline (notebook version)
├── config.example.json        settings template (copy to config.json)
├── submission/                score files of our attacks (sample_id, membership_score)
└── Output/
    ├── Baselines/             baseline score files + SERSEM/CalibratedProbs flags
    ├── NoveltyBaseline/       S_nov reference tables
    ├── Results/               all metrics, one CSV per target model
    ├── Figures/               paper figures
    ├── Analysis/              analysis outputs
    ├── AttackModels/          trained attack models (download, see Setup)
    └── Logs/                  run logs (created on first run)
```

Not in the repository. These are the uploaded files (links in [Downloads](#downloads)), shown where they go after unpacking:

```
.cache/                                    cache_dir
└── splits/                                split id files (sample_id, language, membership)
    ├── fit_seed42.csv                     46,540 rows: training
    ├── dev_seed42.csv                     2,500 rows: selection
    ├── test_seed42.csv                    2,500 rows: final evaluation
    └── calib_seed42.csv                   5,000 rows: Stage 2 only
.features_pooled/                          hidden feature store (feature_dirs.hidden)
└── bigcode_starcoder2-3b/
    ├── fit_all/                           meta.json + chunk_*.npz: mean_pool, weighted_pool, last_token, all 30 blocks
    ├── dev_all/
    └── validation_all/                    all 5,000 validation rows (test is part of it)
.features_lens/                            logit-lens feature store (feature_dirs.logit_lens)
└── bigcode_starcoder2-3b/
    ├── fit_all/                           meta.json + chunk_*.npz: nll, entropy, logp_std per token, all 30 blocks
    ├── dev_all/
    └── validation_all/
.features_block_change/                    block-change feature store (feature_dirs.block_change)
└── bigcode_starcoder2-3b/
    ├── fit_all/                           meta.json + chunk_*.npz: norm, step, cos per token
    ├── dev_all/
    └── validation_all/
Output/AttackModels/
└── bigcode_starcoder2-3b/
    └── learned_attack_model/
        └── SL1_…, SL2_…, SL5_…, SL7_…/     config.json, run.json, metrics.json, seed<k>_{best,last}.pt,
                                           scores_{dev,test,validation}.csv
```

Created by the code itself, not uploaded:

```
.cache/Poisoned-Chalice___icse-2027-public/            the HF dataset, downloaded on first use
.hf_home/                                              model cache on the cluster (hf_home)
.features_pooled/bigcode_starcoder2-3b/derived/        step-difference (<pool>_delta) caches, built on first use
```

---

## 2. Setup

### Environment
We used Python 3.11 on the cluster and 3.12 on a Mac.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-tree-sitter.txt
pip install --no-deps libauc==2.0.1
```

- `requirements-tree-sitter.txt`: the parsers for the SERSEM token weights (`weighted_pool`). If they are missing, `weighted_pool` silently falls back to regex weights, so check the install with the command in [Tree-sitter on a cluster](#tree-sitter-on-a-cluster), step 4.
- `libauc`: needed only for the pAUC loss ablation. Installing it with `--no-deps` stops it from pulling in a different torch.

### Config
```bash
cp config.example.json config.json
```

| Key | Default | Used for |
|---|---|---|
| `hf_token` | none | Hugging Face token (dataset and model download) |
| `cache_dir` | `.cache` | dataset cache and split id files |
| `hf_home` | HF default (Slurm: `.hf_home`) | model cache |
| `seed` | `42` | the global seed (splits first) |
| `feature_dirs.hidden` | `.features_pooled` | hidden feature store root |
| `feature_dirs.logit_lens` | `.features_lens` | logit-lens feature store root |
| `feature_dirs.block_change` | `.features_block_change` | block-change feature store root |
| `slurm.*` | | see [Slurm setup](#3-slurm-setup) |

Relative paths resolve against the project root. `config.json` is gitignored because it holds your token, so never commit it.

### Dataset
The code downloads the dataset into `cache_dir` on first use. Nothing to do on a machine with internet access (for the cluster, see `prefetch.sh`).

### Data splits
| Partition | From | Rows | Used for |
|---|---|---|---|
| `fit` | train minus dev | 46,540 | training attack models |
| `dev` | train, same count per (language, membership) as test | 2,500 | model selection, early stopping |
| `test` | every labelled validation row | 2,500 | final evaluation only |
| `calib` | train + labelled validation | 5,000 | Stage 2 only, never used locally |

`validation` (all 5,000 rows, half unlabelled) is what gets scored for the submission. Labels for unlabelled rows are left out of every metric.

The split files are deterministic: seed 42 plus a hash of each sample_id. Download them (below) or build them:

```bash
python -m utilities.splits              # writes missing files; reports "up to date" or exits 1 on a difference
```

### Downloads
All archives are in the Hugging Face dataset [`opu-nahidul/COMP_7950_PC`](https://huggingface.co/datasets/opu-nahidul/COMP_7950_PC). Each one holds its top folder, so unpack it in the folder shown and it lands at the path from [Folder structure](#1-folder-structure). 

| Archive | Download | Contains | Unpack in | Needed for |
|---|---|---|---|---|
| [AttackModels.zip](https://huggingface.co/datasets/opu-nahidul/COMP_7950_PC/resolve/main/AttackModels.zip) | ~1 GB | `AttackModels/bigcode_starcoder2-3b/learned_attack_model/SL{1,2,5,7}_…` | `Output/` | re-scoring without training |
| [features_pooled.tar.gz](https://huggingface.co/datasets/opu-nahidul/COMP_7950_PC/resolve/main/features_pooled.tar.gz) | ~52 GB | `.features_pooled/bigcode_starcoder2-3b/` | project root | training any attack model |
| [features_lens.zip](https://huggingface.co/datasets/opu-nahidul/COMP_7950_PC/resolve/main/features_lens.zip) | ~11 GB | `.features_lens/bigcode_starcoder2-3b/` | project root | configs with logit-lens scalars (e.g. SL2) |
| [features_block_change.zip](https://huggingface.co/datasets/opu-nahidul/COMP_7950_PC/resolve/main/features_block_change.zip) | ~15 GB | `.features_block_change/bigcode_starcoder2-3b/` | project root | configs with `norm_mean`/`step_mean`/`cos_mean` (e.g. SL2) |
| [splits.zip](https://huggingface.co/datasets/opu-nahidul/COMP_7950_PC/resolve/main/splits.zip) | ~5 MB | `splits/*_seed42.csv` | `.cache/` | everything with partitions (or build them, above) |
---

## 3. Slurm setup

The Slurm scripts target Alliance Nibi (H100). For another cluster, change the `#SBATCH --gpus-per-node` line in `slurm/run_*.sh` and the modules (`MODULES`).

One-time setup, from the project root on a **login node** (compute nodes have no internet):

```bash
module load gcc arrow python/3.11
python -m venv .venv-hpc && source .venv-hpc/bin/activate
pip install -r requirements.txt
pip install --no-deps libauc==2.0.1
cp config.example.json config.json        # set hf_token, slurm.account, slurm.mail_user
mkdir -p Output/slurm_logs
MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh
```

`prefetch.sh` downloads the model into `hf_home` and the dataset into `cache_dir`, then builds the split files. Jobs then run offline from those caches.

Extra `config.json` keys used on the cluster:

| Key | Default | Used for |
|---|---|---|
| `slurm.account` | required | `sbatch --account` |
| `slurm.mail_user`, `slurm.mail_type` | no mail, `END,FAIL` | job mails |
| `slurm.venv` | `.venv-hpc` | venv the jobs activate |
| `hf_home` | `.hf_home` | model cache |
| `feature_dirs.*` | | put these on project or scratch storage with ~100 GB free |

Variables every submit script accepts: `MODEL` (default `bigcode/starcoder2-3b`), `EXTRA_ARGS` (extra CLI options), `MODULES` (default `gcc arrow python/3.11`), `VENV` and `CONFIG` (settings file, default `config.json`). Extra `sbatch` options after the command win, e.g. `bash slurm/submit_train.sh --time=04:00:00`. Job output goes to `Output/slurm_logs/`, and each run's own log goes to `Output/Logs/`.

### Tree-sitter on a cluster
On Alliance clusters, `pip install -r requirements-tree-sitter.txt` fails: pip builds the grammars from source against an old system header. Install PyPI's prebuilt wheels instead, with the HPC venv active:

1. Download the wheels:
   ```bash
   pip download --no-deps --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.11 --implementation cp -d wheels/tree-sitter -r requirements-tree-sitter.txt
   ```
2. Rename the platform tag (Alliance pip refuses `manylinux` wheels):
   ```bash
   cd wheels/tree-sitter && for f in *manylinux*.whl; do mv "$f" "${f%%-manylinux*}-linux_x86_64.whl"; done; cd -
   ```
3. Install them:
   ```bash
   pip install --no-deps wheels/tree-sitter/*.whl
   ```
4. Check them. This should print `['Go', 'Java', 'Python', 'Ruby', 'Rust']` and `Rust Ruby`:
   ```bash
   python -c "from utilities.token_weights import _parsers, detect_language; print(sorted(_parsers())); print(detect_language('fn main() { let x = 1; }'), detect_language('class A\n  def f; end\nend\n'))"
   ```

---

## 4. Baseline attacks: how to create one

A baseline is a script in `baseline/` that defines `score_fn(texts, ctx)` and hands it to `run_attack`. The shared runner handles the rest: loading the data and model, batching, resume, score files, metrics and logs.

`ctx` holds `model`, `tokenizer`, `device`, `max_length` (the model's context length) and `args`. `utilities.scoring.token_logprobs(texts, ctx)` returns the per-token log-probabilities and a padding mask. Return one float per text, with `nan` for files under 2 tokens. Higher scores must mean "more likely a member".

```python
# baseline/my_attack.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities.attack import run_attack
from utilities.scoring import token_logprobs
from utilities.utils import BASELINES_DIR


def add_args(parser):                       # optional: attack-specific options, read as ctx.args
    parser.add_argument("--k", type=int, default=20)


def score_fn(texts, ctx):
    out = token_logprobs(texts, ctx)
    if out is None:
        return [float("nan")] * len(texts)
    logprobs, mask = out
    return [lp[m].mean().item() if m.any() else float("nan") for lp, m in zip(logprobs, mask)]


if __name__ == "__main__":
    # the name may be a string or a function of args, e.g. lambda a: f"MYATTACK{a.k}"
    run_attack("MYATTACK", score_fn, add_args=add_args, output_dir=BASELINES_DIR, default_splits=("dev", "test"))
```

`baseline/mink_attack.py` is a complete example. Nothing model-specific may be hardcoded: dtype and context length come from the checkpoint.

**SERSEM and CalibratedProbs.** These two reference attacks have no script here. Their fixed 0/1 predictions for all 5,000 validation rows (caught or not at 1% FPR) are in `Output/Baselines/validation_with_baseline_predictions.csv`. `build_novelty_baseline.py` reads them as the references `SERSEM_FLAG` and `CALIBRATED_PROBS_FLAG`, on test only. They have no scores, so they count toward S_nov but get no AUC.

---

## 5. Baseline attacks: how to run them

The committed score files in `Output/Baselines/` come from these runs: LOSS and MINK10/20/30 on fit, dev, test and validation.

### Locally
```bash
# dev and test by default
python baseline/loss_attack.py --model bigcode/starcoder2-3b
python baseline/mink_attack.py --model bigcode/starcoder2-3b --k 10
python baseline/mink_attack.py --model bigcode/starcoder2-3b --k 20
python baseline/mink_attack.py --model bigcode/starcoder2-3b --k 30

# other splits (all 5,000 validation rows, or the training rows)
python baseline/loss_attack.py --model bigcode/starcoder2-3b --split validation fit --batch-size 4
```

| Option | Default | Description |
|---|---|---|
| `--model` | required | HF model ID or local path |
| `--split` | `dev test` | any of `fit`, `dev`, `test`, `validation`, `train` |
| `--languages` | all | any of `Go Java Python Ruby Rust` |
| `--sample-limit` | none | rows per language |
| `--batch-size` | 1 | files per forward pass |
| `--save-reports` | off | also write a ROC figure and results table |
| `--overwrite` | off | delete the split's score file and score again |
| `--k` | 20 | Min-K% only |

Output: `Output/Baselines/submission_<model>_<attack>_<split>_<eval_set>.csv` (scores appended after every batch), plus rows in `Output/Results/<model>.csv` and a log in `Output/Logs/`. A rerun resumes a partial file and skips a complete one.

### Slurm
One GPU task per (attack, split):

```bash
bash slurm/submit_baselines.sh                                                   # LOSS + MINK20 on dev and test
ATTACKS="mink_attack" EXTRA_ARGS="--k 10" bash slurm/submit_baselines.sh          # MINK10
ATTACKS="mink_attack" EXTRA_ARGS="--k 30" bash slurm/submit_baselines.sh          # MINK30
SPLITS="validation fit" bash slurm/submit_baselines.sh            # other splits
```

| Variable | Default |
|---|---|
| `ATTACKS` | `loss_attack mink_attack` |
| `SPLITS` | `dev test` |
| `BATCH_SIZE` | `4` |

If a job hits the time limit, resubmit the same command and it resumes. Out of memory on long files: use a smaller `BATCH_SIZE`.

---

## 6. Features: how to add one

Features live in `learned_attack/extract_features.py`. A feature function is registered with `@feature("name")`. It receives one batch's forward pass (`Forward`) and returns one dict of numpy arrays per file. All selected features share one forward pass.

`Forward` gives you `input_ids`, `attention_mask`, `lengths`, `logits`, `texts` and `blocks` (the raw output of each transformer block, `[B, T, H]` each). `selected_blocks(fwd, ctx)` gives the blocks to keep (`--n-layers`).

```python
@feature("max_pool")
@torch.inference_mode()
def max_pool(fwd: "Forward", ctx) -> list:
    """Per kept block: max of the block output over the file's real tokens. hidden: [N, H] float32."""
    mask = fwd.attention_mask.unsqueeze(-1).bool()

    def pool(h):
        return h.float().masked_fill(~mask, float("-inf")).amax(dim=1)

    return [{"hidden": hidden} for hidden in _pool_blocks(fwd, ctx, pool)]
```

Then:
1. Add the feature to `FEATURE_STORE` in `utilities/feature_store.py`. It maps each feature to its store (`hidden`, `logit_lens` or `block_change`). A store holds features of one kind. A new kind needs a new key here and in `feature_dirs` in `config.json`.
2. For a pooled `[N, H]` vector in the hidden store, `learned_attack_model` can use it straight away as a pool name in `inputs.pools`, and as `<name>_delta`. For a per-token feature that should become a scalar, add a reducer to `SCALAR_POOLS` in `learned_attack_model/data.py`.

Registered features:

| Feature | Store | Per file | What |
|---|---|---|---|
| `mean_pool` | hidden | `hidden [N, H]` | mean of the block output over tokens |
| `weighted_pool` | hidden | `hidden [N, H]` | SERSEM-weighted mean (needs tree-sitter) |
| `last_token` | hidden | `hidden [N, H]` | block output at the last real token |
| `logit_lens` | logit_lens | `nll, entropy, logp_std [n−1, N]` | each block read through the final norm and LM head |
| `block_change` | block_change | `norm, step, cos [n, N]` | block output norm, relative step from the block's input, cosine |

---

## 7. Features: how to extract them

Each run writes the features of **one store** (the store root comes from `feature_dirs`). The paper's stores keep every block (`--n-layers all`). An attack config picks its blocks later.

**`weighted_pool` and the SERSEM token weights.** `weighted_pool` is a weighted mean of each block's output over the file's tokens. The code and token weights are taken from SERSEM (Dikici et al., "SERSEM: Selective entropy-weighted scoring for membership inference in code language models", FSE Companion '26, doi:10.1145/3803437.3807734), ported to `utilities/token_weights.py`:
- **Character weights:** a tree-sitter AST of the file gives each character a weight. Keywords and syntax get low weights; identifiers, literals and comments get high ones. `TODO` comments and formatting errors are adjusted as in SERSEM.
- **Token weights:** each token takes the maximum weight of its characters (through the tokenizer's offset mapping), and the weights are divided by the file's maximum.


`weighted_pool` therefore needs the tree-sitter parsers (`requirements-tree-sitter.txt`). Without them it falls back to SERSEM's regex weights and logs one warning, so check the install before extracting (see [Tree-sitter on a cluster](#tree-sitter-on-a-cluster), step 4).

### Locally
```bash
python learned_attack/extract_features.py --model bigcode/starcoder2-3b --features mean_pool weighted_pool last_token --n-layers all
python learned_attack/extract_features.py --model bigcode/starcoder2-3b --features logit_lens --n-layers all
python learned_attack/extract_features.py --model bigcode/starcoder2-3b --features block_change --n-layers all
```

| Option | Default | Description |
|---|---|---|
| `--split` | `fit dev validation` | one store folder per split (test is part of validation) |
| `--features` | all | must all belong to one store |
| `--n-layers` | `10` | blocks to keep, evenly by depth; `all` = every block |
| `--batch-size` | 1 | files per forward pass |
| `--files-per-chunk` | `256` | files per `.npz` chunk |
| `--overwrite` | off | delete the split's store and extract again |

Output: `<root>/<model>/<split>_all/meta.json` + `chunk_*.npz`. Each chunk holds `sample_ids`, `valid` (False for files under 2 tokens) and the features. A rerun skips stored files. Settings that differ from `meta.json` stop the run until you pass `--overwrite`.

Sizes for StarCoder2-3B with all 30 blocks: about 56 GB for the hidden store (three pools) and about 13 GB for the logit-lens store. Fit takes most of it.

### Slurm
One GPU job per split, with a longer time limit for fit:

```bash
EXTRA_ARGS="--features mean_pool weighted_pool last_token --n-layers all" bash slurm/submit_extract.sh
EXTRA_ARGS="--features logit_lens --n-layers all" bash slurm/submit_extract.sh
EXTRA_ARGS="--features block_change --n-layers all" bash slurm/submit_extract.sh
```

| Variable | Default |
|---|---|
| `SPLITS` | `fit dev validation` |
| `BATCH_SIZE` | `2` |
| `FIT_TIME` | `12:00:00` |
| `SPLIT_TIME` | `01:00:00` (dev, validation) |

`EXTRA_ARGS` must contain `--features`. If fit runs out of time, resubmit the same command and it resumes from the stored chunks. Install tree-sitter before extracting `weighted_pool`.

---

## 8. Attack models: how to create one

An attack model is described by one **run config**, a JSON file. `run_configs/all_options.jsonc` lists every option with its default. Copy the keys you need into a `.json` file, and leave out any key you want at its default.

```json
{
  "name": "MY_flat_mlp_mean+mean_delta",
  "arch": "flat_mlp",
  "model": {"hidden": [128, 64, 32], "dropout": 0.2, "in_dropout": 0.3},
  "inputs": {
    "pools": ["mean_pool", "mean_pool_delta"],
    "scalars": [],
    "blocks": [13, 14, 15, 16, 18, 19, 20, 21, 22, 23]
  },
  "train": {
    "lr": 1e-4, "weight_decay": 0.01, "batch_size": 256, "epochs": 60, "patience": 8,
    "seeds": [0, 1, 2], "warmup_epochs": 1, "clip_norm": 1.0, "select_on": "tpr"
  },
  "notes": "free text"
}
```

| Section | Key | Meaning |
|---|---|---|
| | `name` | run folder name. It must be unique (letters, digits, `. _ = + -`). |
| | `arch` | `flat_mlp`, `probe_mlp`, `probe_gru` or `depth_gru` (below) |
| `model` | | architecture options (`all_options.jsonc` says which apply to which arch). Unknown keys raise an error. |
| `inputs` | `pools` | hidden vectors: `mean_pool`, `weighted_pool`, `last_token`, and `<pool>_delta` for step differences (block t minus the previous selected block, computed and cached on first use) |
| | `scalars` | per-block scalars: `loss_mean`, `loss_mink`, `loss_std`, `entropy_mean`, `minkpp` (logit_lens store) and `norm_mean`, `step_mean`, `cos_mean` (block_change store). `[]` = none. |
| | `blocks` | an int N (evenly by depth), a list of 1-based blocks, or `"all"` |
| `train` | `seeds` | one model per seed; the final score is the mean logit over seeds |
| | `select_on` | dev metric for early stopping and the best epoch: `auc`, `tpr` (TPR@1%FPR) or `pauc` |
| | `loss` | `bce` (default), `pauc` or `bce+pauc` (needs libauc) |

Architectures (`learned_attack_model/<arch>.py`):

| Arch | Idea |
|---|---|
| `flat_mlp` | all selected blocks' vectors and scalars in one long vector, then an MLP |
| `probe_mlp` | one probe per block maps its vectors to a small latent; latents joined, then an MLP |
| `probe_gru` | the same per-block probes, then a GRU over depth with attention pooling |
| `depth_gru` | a GRU over depth that reads each block's standardised vectors directly |

The paper's configs are in `run_configs/`, in the order they were run: `all_combinations` → `shortlist` → `ablation`. The shortlist (SL1–SL8) holds the best all-combinations configs, rerun with 3 seeds. The ablations change one setting of SL1, SL2, SL5 or SL7.

To add a new architecture, subclass `AttackModel` (`learned_attack_model/layers.py`):
1. Set `arch = "my_arch"`.
2. Take the options as constructor arguments with defaults, and store them in `self.options`.
3. Implement `forward(hid, x)`, which returns logits `[B]`.
4. Add the class to `MODELS` in `learned_attack_model/__init__.py`.

Its constructor arguments then become valid `model` keys.

---

## 9. Attack models: how to train them

`learned_attack_model.run` trains one config. It loads the features it needs (fit, dev, test, validation), trains one model per seed with early stopping on dev, and scores dev, test and validation with the best checkpoints. Test labels are used only for the reported metrics.

### Locally
```bash
python -m learned_attack_model.run run_configs/shortlist/SL1_flat_mlp_mean_delta+weighted_delta+last_delta.json

# re-score a trained or downloaded run from its checkpoints (no training)
python -m learned_attack_model.score "Output/AttackModels/bigcode_starcoder2-3b/learned_attack_model/SL1_flat_mlp_mean_delta+weighted_delta+last_delta"
```

| Option | Default | Description |
|---|---|---|
| `--model` | `bigcode/starcoder2-3b` | target model whose features are read |
| `--out-dir` | `Output/AttackModels/<model>/learned_attack_model` | where run folders go |
| `--fit-limit` | none | train on a random subset of fit |
| `--overwrite` | off | train again even if the run is done |
| `--which` (score.py) | `best` | `best` or `last` checkpoints |

Output, in `<out-dir>/<name>/`:
- `config.json`, `run.json`
- `seed<k>_best.pt`, `seed<k>_last.pt`
- `scores_{dev,test,validation}.csv`
- `metrics.json` (AUC and TPR@1%FPR on dev and test; written last, and marks the run as done)

It also writes `submission/submission_<model>_<name>_{validation,dev}_all.csv`, which `evaluate.py` reads.

A run with `metrics.json` is skipped. A stopped run resumes after its last finished epoch. The training data needs a lot of RAM: fit with three pools at 10 blocks is about 17 GB. The device is CUDA, else MPS, else CPU.

### Slurm
One GPU task per config in a folder:

```bash
CONFIG_DIR=run_configs/shortlist bash slurm/submit_train.sh
CONFIG_DIR=run_configs/all_combinations/flat_mlp MAX_PARALLEL=8 bash slurm/submit_train.sh
CONFIG_DIR=run_configs/ablation/blocks bash slurm/submit_train.sh --time=03:00:00
```

| Variable | Default |
|---|---|
| `CONFIG_DIR` | required: a folder of `*.json` run configs (not recursive) |
| `MAX_PARALLEL` | no cap |
| `EXTRA_ARGS` | none (`run.py` options) |

The submit script checks that every config has a unique `name` before it submits. The default time limit is 1 hour; if a task runs out, resubmit and it resumes.

---

## 10. Evaluation

Evaluation needs no GPU. It has two steps.

**1. Reference tables for S_nov.** Build these once all baselines have scored dev and test:

```bash
python build_novelty_baseline.py --model bigcode/starcoder2-3b
```

The references are every baseline score file in `Output/Baselines/`, plus `SERSEM_FLAG` and `CALIBRATED_PROBS_FLAG` on test. For each partition it writes `Output/NoveltyBaseline/<model>_<partition>_all.csv` (which reference catches which member at 1% FPR, `k_i`, `N`). It also gives each baseline its leave-one-out S_nov and S_final. Rebuild after adding or rerunning a baseline.

**2. Evaluate attacks:**

```bash
python evaluate.py --model bigcode/starcoder2-3b --attacks "SL1_flat_mlp_mean_delta+weighted_delta+last_delta"
python evaluate.py --model bigcode/starcoder2-3b --attacks LOSS MINK10 --scores-dir Output/Baselines --partitions test
```

| Option | Default | Description |
|---|---|---|
| `--attacks` | required | attack names (score-file names) |
| `--partitions` | `dev test` | partitions to evaluate |
| `--scores-dir` | `submission/` | where the score files are |
| `--save-reports` | off | also write the results table and ROC figures |

It writes AUC, TPR@1%FPR, S_nov, S_final, 95% bootstrap CIs and N into the attack's rows of `Output/Results/<model>.csv`. Pass the same `--languages` and `--sample-limit` you used for the runs.

### Slurm
Both scripts are CPU-only and take a few minutes. Run them on a login node, or wrap them:

```bash
sbatch --account=<account> --time=00:30:00 --cpus-per-task=2 --mem=16G --output=Output/slurm_logs/evaluate-%j.out \
  --wrap="source .venv-hpc/bin/activate && python build_novelty_baseline.py --model bigcode/starcoder2-3b && python evaluate.py --model bigcode/starcoder2-3b --attacks SL1_flat_mlp_mean_delta+weighted_delta+last_delta"
```

---

## 11. Analysis

`Analysis.ipynb` builds the paper's tables and figures from `Output/Results/bigcode_starcoder2-3b.csv`, the run folders in `Output/AttackModels/` and the score files. It needs no GPU. Run it top to bottom from the project root.

| Section | Reads | Writes |
|---|---|---|
| Stats | `Output/Analysis/dataset_file_stats.parquet` | `Output/Figures/dataset_splits.pdf`, `dataset_token_length_by_split.pdf` |
| Results: selection from all combinations, 3 seeds for the top 4 | Results CSV, run folders | tables in the notebook |
| Baseline comparison | `Output/Baselines/`, `submission/` | `Output/Figures/test_roc_baselines_vs_sl1.pdf` |
| Ablation: features, select_on, loss | Results CSV | `Output/ablation_features.csv`, `Output/Figures/loss_SL1.pdf` |
| Empirical sensitivity map: layers, model size | Results CSV | `Output/Figures/blocks_SL1_combined.pdf` |

The method and architecture diagrams in `Output/Figures/` (`overall_methodology.pdf`, `attack_*.pdf`) were drawn by hand.

---

## 12. Qualitative analysis

`Qualitative.ipynb` looks at the files SL1 gets wrong. On the labelled validation rows (test), it takes the 1%-FPR threshold and lists the false positives (non-members scored above it) and true positives, with their source code. It writes the false positives, sorted by language and score, to `Output/Analysis/FalsePositives.csv`. The last cells print individual false positives next to similar training files (`code_of(sample_id, split="train")`), to compare them by eye.

It needs no GPU. It reads SL1's validation score file from `submission/` and the dataset from `cache_dir`. To look at another attack, pass its score-file name to `fp_tp_code(...)`.

---

<sub>**Acknowledgement:** Claude Code was used to automate and generate some parts of the repo, for example, configs, logging, Slurm resume logic, polishing readme.</sub>
