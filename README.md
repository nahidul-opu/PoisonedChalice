# PoisonedChalice

White-box membership inference attacks on code language models for the
[Poisoned Chalice 2027](https://poisoned-chalice.org) competition (ICSE 2027).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `config.example.json` to `config.json` (gitignored) and fill it in:

```bash
cp config.example.json config.json
```

| Key | Default if unset | Used for |
|---|---|---|
| `hf_token` | none | Hugging Face token for the dataset and gated models |
| `cache_dir` | `.cache` | dataset cache (`--cache-dir` overrides it) |
| `hf_home` | Hugging Face's own default (Slurm scripts: `.hf_home`) | `HF_HOME`, the model cache. An `HF_HOME` already in the environment wins |
| `seed` | `42` | the one global seed for everything random (data splits first) |
| `slurm.account` | required for `submit_baselines.sh` | `sbatch --account` |
| `slurm.mail_user`, `slurm.mail_type` | no mail; `END,FAIL` | `sbatch --mail-user`, `--mail-type` |

Relative paths are resolved against the project root. On your laptop you can leave out `hf_home` and the `slurm` section. Never commit `config.json`: it holds your token.

## Data splits

The final deliverable scores all 5,000 validation rows (`--split validation`), labelled or not. For local work and Stage 2 the data is split into id files in `<cache_dir>/splits/` (by default `.cache/splits/`, not committed):

| File | From | Rows | Used for |
|---|---|---|---|
| `test_seed<seed>.csv` | every labelled validation row | 2,500 (245 member + 255 non-member per language) | final local evaluation |
| `dev_seed<seed>.csv` | train, same count per (language, membership) as test | 2,500 | selection during development |
| `fit_seed<seed>.csv` | train minus dev | 46,540 | training attack models |
| `calib_seed<seed>.csv` | train + labelled validation, 500 per (language, membership), with a `rank` column | 5,000 | Stage 2 and the final notebook only; `rank < K` gives K per stratum (default 50), nested |

Each file has the columns `sample_id, language, membership` (calib also `rank`). Rows are picked in each (language, membership) stratum in the order of `sha256(f"dev:{seed}:{sample_id}")` for dev and `sha256(f"calib:{seed}:{sample_id}")` for calib, so a build is deterministic. `--cache-dir` builds them under another cache. Build them once, or check existing files against a fresh build:

```bash
python -m utilities.splits              # writes missing files, reports "up to date" or exits 1 on a difference
python -m utilities.splits --overwrite  # rewrites them
```

In code: `utilities.splits.load_partition_ids("dev")`, `load_calib_ids(k=50)`, or `load_partition("fit", languages, cache_dir)` for the rows with their content. Calib may overlap test, dev and fit, so never use it in local experiments.

## Baseline attacks

Each baseline is a script in `baseline/`. `--model` takes a Hugging Face model ID or a local path.

| Script | Attack | Score |
|---|---|---|
| `baseline/loss_attack.py` | `LOSS` | mean token log-probability (= -loss) |
| `baseline/mink_attack.py` | `MINK<k>` | mean log-probability of the k% least likely tokens (default k = 20) |

### Quick smoke test
20 Python files of dev and 20 of test (the defaults):

```bash
python baseline/loss_attack.py --model bigcode/starcoderbase-1b --languages Python --sample-limit 20
python baseline/mink_attack.py --model bigcode/starcoderbase-1b --languages Python --sample-limit 20
```

### Full run on dev and test
All languages; each script scores the dev and the test partition (one run, file and log per split):

```bash
python baseline/loss_attack.py --model bigcode/starcoder2-3b
python baseline/mink_attack.py --model bigcode/starcoder2-3b
```

### Other options

```bash
# Different k for Min-K% (each k is a separate baseline: MINK10, MINK20, ...)
python baseline/mink_attack.py --model bigcode/starcoder2-3b --k 10

# All 5,000 validation rows (labelled or not), batched
python baseline/loss_attack.py --model bigcode/starcoder2-3b --split validation --batch-size 8
```

| Option | Default | Description |
|---|---|---|
| `--model` | required | HF model ID or local path |
| `--split` | `dev test` for baselines (`validation` for other attacks) | one or more of `fit`, `dev`, `test` (partitions, see Data splits), `validation`, `train` (HF splits); one run per split |
| `--languages` | all | any of `Go Java Python Ruby Rust` |
| `--sample-limit` | none | rows per language, for quick tests |
| `--batch-size` | 1 | files per forward pass |
| `--cache-dir` | `cache_dir` in `config.json`, else `.cache` | dataset cache |
| `--config` | `config.json` | settings file (see [Setup](#setup)) |
| `--save-reports` | off | also write the results table and the ROC figure; without it a run only updates the Results CSV |
| `--overwrite` | off | re-score from scratch when the submission file is already complete (see below) |
| `--k` | 20 | Min-K% only: percent of tokens to average |

The model always runs in its own checkpoint dtype and at its own context length (16,384 tokens for StarCoder2), so long files need a lot of memory. Baseline runs don't compute S_nov; see [Novelty](#novelty-s_nov-and-s_final) below.

### Resuming and re-running

Scores are appended to the submission file after every batch. Each run writes to a fixed file name built from its settings: `Output/Baselines/submission_<model>_<attack>_<split>_<eval_set>.csv` for the baselines (`submission/` is kept for the final deliverables of our own attacks).

- **The file doesn't exist:** a new run starts.
- **The file exists but is incomplete:** the run resumes, scoring only the files that are missing.
- **The file is complete:** nothing is scored and the model is not loaded; the metrics (and with `--save-reports` the table and figure) are recorded again from the saved scores. `--overwrite` re-scores it from scratch.
- **Scores of the same rows exist under the related split** (test ⊂ validation, fit and dev ⊂ train, any eval set): they are copied instead of scored again.
- **No rows** (e.g. a language without dev rows): the split is skipped with a warning.
- **The file holds ids outside the split** (e.g. dev scored before a seed change): the run stops; `--overwrite` starts that split again.

```bash
python baseline/loss_attack.py --model bigcode/starcoder2-3b --overwrite
```

Submission files are never deleted, except by `--overwrite` on that same file.

### Novelty: S_nov and S_final

Baseline runs only score and evaluate themselves. `compute_novelty.py` builds the novelty values once the baselines you want have finished. You run it by hand; it needs no GPU.

```bash
python compute_novelty.py --model bigcode/starcoder2-3b --split validation --reference LOSS MINK20
```

To score your own method against the baselines without making it a reference:

```bash
python compute_novelty.py --model bigcode/starcoder2-3b --split validation --reference LOSS MINK20 --attacks LOSS MINK20 OURS
```

- **`--reference`** names the attacks that make up N and k_i. Each reference attack is scored against the other N−1, leaving itself out.
- **`--attacks`** names the attacks to score; the default is the reference list. An attack that isn't a reference is scored against all N.
- **`--cache-dir`** and **`--config`** work as for the baselines.
- **Matching the eval set:** pass the same `--languages` and `--sample-limit` as the baseline runs. The script finds their submission files by name and stops with a list if any are missing or incomplete.

What it writes:
- `Output/NoveltyBaseline/<model>_<split>_<eval_set>.csv`, rebuilt from scratch: one 0/1 column per reference attack, plus `k_i` and `N`
- `s_nov_est`, `s_final_est` and `n_ref_attacks` in `Output/Results/<model>.csv`
- the rebuilt table in `Output/Tables/`

Re-running a baseline clears its S_nov columns, so run `compute_novelty.py` again afterwards.

### Running on HPC (Slurm)

The baselines run in parallel as a Slurm array, with one GPU task per (attack, split). The default is 4 tasks: Loss and Min-K% on dev and on test. Add `validation` to `SPLITS` to score all 5,000 validation rows too.

One-time setup, from the project root on a **login node**:

```bash
module load python/3.11
python -m venv .venv-hpc && source .venv-hpc/bin/activate
pip install -r requirements.txt
cp config.example.json config.json   # then set hf_token, slurm.account and slurm.mail_user
mkdir -p Output/slurm_logs
MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh   # model, dataset and the split id files
```

`config.json` is gitignored, so it has to be created on the cluster too. If your venv is not `.venv-hpc`, set `slurm.venv` to its path. `prefetch.sh` downloads the model into `hf_home` and the dataset into `cache_dir` (by default `.hf_home/` and `.cache/`), because compute nodes usually have no internet, then builds the split id files in `<cache_dir>/splits` (`python -m utilities.splits`), which the default `SPLITS="dev test"` needs. The jobs then run offline from those caches.

`submit_baselines.sh` passes `slurm.account` and, if set, `slurm.mail_user` and `slurm.mail_type` to `sbatch`; it stops if the account is missing. The GPU line in `slurm/run_baselines.sh` targets Alliance Nibi (H100); for Grex, swap in its GPU partition.

Submit from the project root. `submit_baselines.sh` sizes the array for you:

```bash
bash slurm/submit_baselines.sh
```

Settings are passed as environment variables:

```bash
ATTACKS="mink_attack" SPLITS=validation EXTRA_ARGS="--k 10" MAX_PARALLEL=2 bash slurm/submit_baselines.sh
```

| Variable | Default |
|---|---|
| `MODEL` | `bigcode/starcoder2-3b` |
| `SPLITS` | `dev test` |
| `ATTACKS` | `loss_attack mink_attack` |
| `BATCH_SIZE` | `4` |
| `EXTRA_ARGS` | none (any baseline option, e.g. `--k 10`, `--overwrite`) |
| `MAX_PARALLEL` | no cap (maximum tasks running at once) |
| `MODULES` | `python/3.11` (modules to `module load`) |
| `VENV` | `slurm.venv` in `config.json`, else `.venv-hpc` |
| `CONFIG` | `config.json` (settings file) |
| `HF_HOME` | `hf_home` in `config.json`, else `.hf_home` |

Extra `sbatch` options can follow and win over the config, e.g. `bash slurm/submit_baselines.sh --time=04:00:00`.

- **Job output:** goes to `Output/slurm_logs/<job>-<array id>_<task>.out`. Each attack's own log is in `Output/Logs/`.
- **Shared files:** parallel tasks share `Output/Results/<model>.csv` (and `Output/Tables/` with `EXTRA_ARGS="--save-reports"`), so they write them under a file lock (`Output/Results/<model>.csv.lock`).
- **Time limit or crash:** resubmit, and every task resumes from its submission file.
- **Out of memory on long files:** resubmit with a smaller `BATCH_SIZE`.
- **After the array finishes:** run `compute_novelty.py` for each split.

### Outputs

| Folder | Contents |
|---|---|
| `submission/` | final deliverables of our own attacks: `sample_id, membership_score` for all 5,000 validation rows |
| `Output/Baselines/` | baseline score files (same format and names, saved after every batch) and `validation_with_baseline_predictions.csv` (SERSEM / CalibratedProbs flags) |
| `Output/Results/<model>.csv` | AUC-ROC, TPR@1%FPR, runtime and memory per attack, overall and per language. S_nov and S_final are filled by `compute_novelty.py` |
| `Output/Figures/` | ROC curves (PDF + PNG), one per model, attack, split and eval set (`--save-reports` only) |
| `Output/Tables/` | results table for each model, split and eval set (LaTeX + PDF; `--save-reports` only) |
| `Output/NoveltyBaseline/` | written by `compute_novelty.py`: which members each reference attack caught at 1% FPR, plus `k_i` and `N` |
| `Output/Logs/` | one log per run (same name as its submission file) plus `novelty_*.log`, appended on resume, with progress every 10% and any traceback |

File names have no timestamps, so re-runs overwrite the figures and tables. Logs are the exception: they are appended to.

S_nov is estimated only from our own baselines, so `--reference` needs at least two baselines run on the same model and eval set. Validation rows without labels are scored for the submission but left out of the metrics.
