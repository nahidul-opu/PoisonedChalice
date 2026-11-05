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
| `slurm.account` | required for `submit_baselines.sh` | `sbatch --account` |
| `slurm.mail_user`, `slurm.mail_type` | no mail; `END,FAIL` | `sbatch --mail-user`, `--mail-type` |

Relative paths are resolved against the project root. On your laptop you can leave out `hf_home` and the `slurm` section. Never commit `config.json`: it holds your token.

## Baseline attacks

Each baseline is a script in `baseline/`. `--model` takes a Hugging Face model ID or a local path.

| Script | Attack | Score |
|---|---|---|
| `baseline/loss_attack.py` | `LOSS` | mean token log-probability (= -loss) |
| `baseline/mink_attack.py` | `MINK<k>` | mean log-probability of the k% least likely tokens (default k = 20) |

### Quick smoke test
20 Python files:

```bash
python baseline/loss_attack.py --model bigcode/starcoderbase-1b --languages Python --sample-limit 20
python baseline/mink_attack.py --model bigcode/starcoderbase-1b --languages Python --sample-limit 20
```

### Full run on validation
All languages:

```bash
python baseline/loss_attack.py --model bigcode/starcoder2-3b
python baseline/mink_attack.py --model bigcode/starcoder2-3b
```

### Other options

```bash
# Different k for Min-K% (each k is a separate baseline: MINK10, MINK20, ...)
python baseline/mink_attack.py --model bigcode/starcoder2-3b --k 10

# Train split, batched
python baseline/loss_attack.py --model bigcode/starcoder2-3b --split train --batch-size 8
```

| Option | Default | Description |
|---|---|---|
| `--model` | required | HF model ID or local path |
| `--split` | `validation` | `train` or `validation` |
| `--languages` | all | any of `Go Java Python Ruby Rust` |
| `--sample-limit` | none | rows per language, for quick tests |
| `--batch-size` | 1 | files per forward pass |
| `--cache-dir` | `cache_dir` in `config.json`, else `.cache` | dataset cache |
| `--config` | `config.json` | settings file (see [Setup](#setup)) |
| `--overwrite` | off | re-score from scratch when the submission file is already complete (see below) |
| `--k` | 20 | Min-K% only: percent of tokens to average |

The model always runs in its own checkpoint dtype and at its own context length (16,384 tokens for StarCoder2), so long files need a lot of memory. Baseline runs don't compute S_nov; see [Novelty](#novelty-s_nov-and-s_final) below.

### Resuming and re-running

Scores are appended to the submission file after every batch. Each run writes to a fixed file name built from its settings: `submission/submission_<model>_<attack>_<split>_<eval_set>.csv`.

- **The file doesn't exist:** a new run starts.
- **The file exists but is incomplete:** the run resumes, scoring only the files that are missing.
- **The file is complete:** the run does nothing, unless you pass `--overwrite`, which re-scores it from scratch.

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

The baselines run in parallel as a Slurm array, with one GPU task per (attack, split). The default is 4 tasks: Loss and Min-K% on validation and on train.

One-time setup, from the project root on a **login node**:

```bash
module load python/3.11
python -m venv .venv-hpc && source .venv-hpc/bin/activate
pip install -r requirements.txt
cp config.example.json config.json   # then set hf_token, slurm.account and slurm.mail_user
mkdir -p Output/slurm_logs
MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh
```

`config.json` is gitignored, so it has to be created on the cluster too. If your venv is not `.venv-hpc`, set `slurm.venv` to its path. `prefetch.sh` downloads the model into `hf_home` and the dataset into `cache_dir` (by default `.hf_home/` and `.cache/`), because compute nodes usually have no internet. The jobs then run offline from those caches.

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
| `SPLITS` | `validation train` |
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
- **Shared files:** parallel tasks share `Output/Results/<model>.csv` and `Output/Tables/`, so they write them under a file lock (`Output/Results/<model>.csv.lock`).
- **Time limit or crash:** resubmit, and every task resumes from its submission file.
- **Out of memory on long files:** resubmit with a smaller `BATCH_SIZE`.
- **After the array finishes:** run `compute_novelty.py` for each split.

### Outputs

| Folder | Contents |
|---|---|
| `submission/` | competition submission CSV: `sample_id, membership_score`, saved after every batch |
| `Output/Results/<model>.csv` | AUC-ROC, TPR@1%FPR, runtime and memory per attack, overall and per language. S_nov and S_final are filled by `compute_novelty.py` |
| `Output/Figures/` | ROC curves (PDF + PNG), one per model, attack, split and eval set |
| `Output/Tables/` | results table for each model, split and eval set (LaTeX + PDF) |
| `Output/NoveltyBaseline/` | written by `compute_novelty.py`: which members each reference attack caught at 1% FPR, plus `k_i` and `N` |
| `Output/Logs/` | one log per run (same name as its submission file) plus `novelty_*.log`, appended on resume, with progress every 10% and any traceback |

File names have no timestamps, so re-runs overwrite the figures and tables. Logs are the exception: they are appended to.

S_nov is estimated only from our own baselines, so `--reference` needs at least two baselines run on the same model and eval set. Validation rows without labels are scored for the submission but left out of the metrics.
