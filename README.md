# PoisonedChalice

White-box membership inference attacks on code language models for the
[Poisoned Chalice 2027](https://poisoned-chalice.org) competition (ICSE 2027).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-tree-sitter.txt
```

`requirements-tree-sitter.txt` holds the tree-sitter parsers for the SERSEM token weights (`utilities/token_weights.py`, the `weighted_pool` feature). On a cluster that cannot build them, install them as in [Tree-sitter on a cluster](#tree-sitter-on-a-cluster).

LibAUC is needed only for the pAUC training losses of `learned_attack_model` (`train.loss` = `"pauc"` or `"bce+pauc"`). Install it without its dependencies, which are unpinned and would otherwise pull in a different torch and many unused packages (`libauc.losses` needs only torch and numpy), in the Mac `.venv` and the cluster `.venv-hpc`:

```bash
pip install --no-deps libauc==2.0.1
```

Copy `config.example.json` to `config.json` (gitignored) and fill it in:

```bash
cp config.example.json config.json
```

| Key | Default if unset | Used for |
|---|---|---|
| `hf_token` | none | Hugging Face token for the dataset and gated models |
| `cache_dir` | `.cache` | dataset cache (`--cache-dir` overrides it) |
| `feature_dirs.hidden`, `.logit_lens`, `.block_change` | none | the three feature store roots: where `learned_attack/extract_features.py` writes each store's features and where `learned_attack_model` reads them |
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
| `--overwrite` | off | delete the split's score file and score it from scratch (no reuse from related splits) |
| `--k` | 20 | Min-K% only: percent of tokens to average |

The model always runs in its own checkpoint dtype and at its own context length (16,384 tokens for StarCoder2), so long files need a lot of memory. Baseline runs don't compute S_nov; see [Novelty](#novelty-s_nov-and-s_final) below.

### Resuming and re-running

Scores are appended to the submission file after every batch. Each run writes to a fixed file name built from its settings: `Output/Baselines/submission_<model>_<attack>_<split>_<eval_set>.csv` for the baselines (`submission/` is kept for the final deliverables of our own attacks).

- **The file doesn't exist:** a new run starts.
- **The file exists but is incomplete:** the run resumes, scoring only the files that are missing.
- **The file is complete:** nothing is scored and the model is not loaded; the metrics (and with `--save-reports` the table and figure) are recorded again from the saved scores. This replaces the attack's Results rows, so their S_nov columns are cleared until the novelty step runs again. `--overwrite` deletes the file and scores the split from scratch, also a partial one.
- **Scores of the same rows exist under the related split** (test ⊂ validation, fit and dev ⊂ train, any eval set): they are copied instead of scored again.
- **No rows** (e.g. a language without dev rows): the split is skipped with a warning.
- **The file holds ids outside the split** (e.g. dev scored before a seed change): the run stops; `--overwrite` starts that split again.

```bash
python baseline/loss_attack.py --model bigcode/starcoder2-3b --overwrite
```

Submission files are never deleted, except by `--overwrite` on that same file.

### Novelty: S_nov and S_final

`S_nov = (1/|T|) Σ_{caught members i} (1 − k_i/N)` and `S_final = ½ (AUC + S_nov)`, where N is the number of reference attacks and k_i how many of them catch member i at 1% FPR. Both steps run by hand and need no GPU.

**1. Build the reference tables** once the baselines have scored dev and test:

```bash
python build_novelty_baseline.py --model bigcode/starcoder2-3b
python build_novelty_baseline.py --model bigcode/starcoder2-3b --partitions test --reference LOSS SERSEM_FLAG   # only some references
```

- The references are every baseline with a score file in `Output/Baselines/` for that partition or its HF split, plus on test the SERSEM and CalibratedProbs flags of `validation_with_baseline_predictions.csv` as `SERSEM_FLAG` and `CALIBRATED_PROBS_FLAG` (joined by `sample_id`; the build stops if a test id has no flag, or if a score file is named like a flag reference). `--reference` keeps only the named ones.
- Each reference's members caught at 1% FPR (threshold set on that partition) become a 0/1 column of `Output/NoveltyBaseline/<model>_<partition>_<eval_set>.csv`, one row per true member, then `k_i` and `N`.
- Each score baseline gets its AUC, TPR@1%FPR and leave-one-out S_nov / S_final (against the other N−1) in its Results rows. The flags have no scores, so they get no rows.

**2. Evaluate an attack** against those tables:

```bash
python evaluate.py --model bigcode/starcoder2-3b --attacks MY_ATTACK                                   # score files in submission/
python evaluate.py --model bigcode/starcoder2-3b --attacks LOSS --scores-dir Output/Baselines --partitions test
```

- Scores come from the partition's own score file, else from the file of its HF split restricted to the partition (validation for test, train for dev). The run stops with a list if a file is missing or misses ids.
- An attack that is itself a reference is scored leave-one-out; any other attack against all N.
- It writes AUC, TPR@1%FPR, S_nov, S_final and N into the attack's Results rows for that partition (runtime columns kept from its runner row). `--save-reports` also writes the table and ROC figures.
- **Matching the eval set:** pass the same `--languages` and `--sample-limit` to both steps and the attack runs.

Rebuild the reference tables (step 1) after re-running a baseline or adding one; re-running a baseline clears its S_nov columns.

## Learned attack: feature extraction

`learned_attack/extract_features.py` runs the target model once per batch (`output_hidden_states`) and stores per-file features from the transformer blocks (`hidden_states[1..L]`) for training an attack model later. It uses the runner's shared core (same `--split`, `--languages`, `--sample-limit`, `--batch-size`, resume and logging as the baselines) but writes to the feature store instead of a score file, and reads no labels.

To design a feature function, use `learned_attack/feature_playground.ipynb`: it loads a small model (StarCoderBase-1B by default; set `PC_NOTEBOOK_MODEL` to change it), runs the extractor's forward pass once on a few files of a partition, and lets you re-run a feature function on those cached passes, inspect its outputs (shapes, per-block means for members vs non-members, token-by-token heatmaps) and check it against `extract_fn`.

Feature functions are registered in that file with `@feature("name")`; each gets the batch's forward pass and returns one dict of arrays per file. All selected functions (`--features`, default all) share one forward pass. They keep `--n-layers` blocks (default 10), picked evenly by relative depth (`ceil(i·L/N)`, ending with the last block), so every model gives the same number of columns; the blocks of a store are `select_layers(L, n_layers)` with L from `meta.json`. Five are registered:

| Feature | Keys (per file) | What |
|---|---|---|
| `block_change` | `norm`, `step`, `cos`: `[n tokens, N]` | norm of each kept block's output, relative step ‖h_l − h_(l−1)‖/‖h_(l−1)‖ from the block's input, cosine between the two (`norm` float32, the rest float16) |
| `logit_lens` | `nll`, `entropy`, `logp_std`: `[n − 1, N]` | each kept block read through the final norm and LM head (the last block: the model's logits); row t predicts token t+1: loss −log p(next token), entropy, std of log p (float16) |
| `mean_pool` | `hidden`: `[N, H]` | mean of each kept block's output over the file's tokens (float32) |
| `weighted_pool` | `hidden`: `[N, H]` | SERSEM-weighted mean of each kept block's output (`utilities/token_weights.py`, needs tree-sitter; float32) |
| `last_token` | `hidden`: `[N, H]` | each kept block's output at the file's last real token (for a truncated file, the cut point; float32) |

The pools (`mean_pool`, `weighted_pool`, `last_token`) are independent; each takes N·H·4 bytes per file (StarCoder2-3B, N = 10: about 5.7 GB for fit; N = 30: about 17 GB). Without tree-sitter, `weighted_pool` silently falls back to regex weights (one warning in the log), so check the install first (below).

**Step differences (`<vector>_delta`).** Training (`learned_attack_model`) can also use the step differences of every stored vector: `mean_pool_delta`, `weighted_pool_delta` and `last_token_delta`. They are not extracted. Name one in a run config's `inputs.pools` (e.g. `"pools": ["mean_pool", "mean_pool_delta"]`) and it is computed from the hidden store on first use: step t = h(block t) − h(block t−1) over the run's selected blocks, step 0 = 0, NaN rows for files without a record, in the store's dtype (float32). Each one is cached per split, vector and block selection as `<hidden root>/<model>/derived/<split>_all_<vector>_delta_b<blocks>.npy` (+ `_ids.npz`, written last), so later runs only read it. The cache is rebuilt when the store's files change, and parallel jobs share one build through a file lock. A cache is the same size as the vector it comes from (fit at N = 10: about 5.7 GB on disk and in RAM). `"pools": null` loads only the stored vectors, never the deltas.

With StarCoder2-3B and the default 10 blocks, the store takes about 10 GB for fit and about 1 GB each for dev and validation.

```bash
python learned_attack/extract_features.py --model bigcode/starcoder2-3b                     # fit, dev and validation
python learned_attack/extract_features.py --model bigcode/starcoder2-3b --split dev --languages Python --sample-limit 20
```

| Option | Default | Description |
|---|---|---|
| `--split` | `fit dev validation` | one store per split; test is part of validation |
| `--features` | all registered | feature functions to run |
| `--n-layers` | `10` | blocks to keep, evenly by relative depth; `all` keeps every block |
| `--files-per-chunk` | `256` | files per saved chunk |
| `--overwrite` | off | delete the split's store and extract it again |

The store is `<root>/<model>/<split>_<eval_set>/`: `meta.json` (settings, model config, runtime) and `chunk_00000.npz`, … Each chunk holds `sample_ids`, `valid` (False for files under 2 tokens) and per feature `<name>__data` (files concatenated on axis 0) plus `<name>__offsets`. Chunks are written atomically. A rerun skips stored files, a complete split loads no model, and settings that differ from `meta.json` stop the run until `--overwrite`. Read records with `utilities.feature_store.FeatureStore(path).iter_records()`.

### Extraction on HPC (Slurm)

One GPU task per split, with the same one-time setup as the baselines (below). Set `feature_dirs` in the cluster's `config.json` to storage with room (project or scratch space), then extract each store's features:

```bash
EXTRA_ARGS="--features logit_lens --n-layers all" bash slurm/submit_extract.sh
EXTRA_ARGS="--features mean_pool weighted_pool last_token --n-layers all" bash slurm/submit_extract.sh
SPLITS="dev" EXTRA_ARGS="--features block_change" bash slurm/submit_extract.sh
```

The store folder always comes from `feature_dirs` in `config.json`: each submission extracts the features of one store (`hidden`, `logit_lens` or `block_change`). A store records its feature list in `meta.json`, so a feature of another kind needs its own store, an entry in `feature_dirs` and in `FEATURE_STORE` (`utilities/feature_store.py`), before it can be extracted.

| Variable | Default |
|---|---|
| `MODEL` | `bigcode/starcoder2-3b` |
| `SPLITS` | `fit dev validation` |
| `BATCH_SIZE` | `2` (files per forward pass; every hidden state of a batch stays in memory) |
| `EXTRA_ARGS` | none (any extractor option, e.g. `--n-layers all`, `--features logit_lens`, `--overwrite`) |
| `FIT_TIME` | `12:00:00` (time limit of the fit job) |
| `SPLIT_TIME` | `01:00:00` (time limit of every other split's job) |

Each split is its own job, so fit and the small splits get different time limits (a Slurm array has one limit for all tasks); extra sbatch options after the command, e.g. `--time=24:00:00`, apply to every job and win. A split that runs out of time resumes from the stored chunks when you resubmit the same command; a finished split is skipped without loading the model. Job output goes to `Output/slurm_logs/pc-extract-*.out` and the extraction log to `Output/Logs/extract_<model>_<split>_all.log`.

### Running on HPC (Slurm)

The baselines run in parallel as a Slurm array, with one GPU task per (attack, split). The default is 4 tasks: Loss and Min-K% on dev and on test. Add `validation` to `SPLITS` to score all 5,000 validation rows too.

One-time setup, from the project root on a **login node**:

```bash
module load python/3.11
python -m venv .venv-hpc && source .venv-hpc/bin/activate
pip install -r requirements.txt   # tree-sitter separately: see "Tree-sitter on a cluster"
cp config.example.json config.json   # then set hf_token, slurm.account and slurm.mail_user
mkdir -p Output/slurm_logs
MODEL=bigcode/starcoder2-3b bash slurm/prefetch.sh   # model, dataset and the split id files
```

The extraction's `weighted_pool` feature also needs tree-sitter: see [Tree-sitter on a cluster](#tree-sitter-on-a-cluster).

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
| `MODULES` | `gcc arrow python/3.11` (modules to `module load`) |
| `VENV` | `slurm.venv` in `config.json`, else `.venv-hpc` |
| `CONFIG` | `config.json` (settings file) |
| `HF_HOME` | `hf_home` in `config.json`, else `.hf_home` |

Extra `sbatch` options can follow and win over the config, e.g. `bash slurm/submit_baselines.sh --time=04:00:00`.

- **Job output:** goes to `Output/slurm_logs/<job>-<array id>_<task>.out`. Each attack's own log is in `Output/Logs/`.
- **Shared files:** parallel tasks share `Output/Results/<model>.csv` (and `Output/Tables/` with `EXTRA_ARGS="--save-reports"`), so they write them under a file lock (`Output/Results/<model>.csv.lock`).
- **Time limit or crash:** resubmit, and every task resumes from its submission file.
- **Out of memory on long files:** resubmit with a smaller `BATCH_SIZE`.
- **After the array finishes:** run `build_novelty_baseline.py` (it needs no GPU).

### Tree-sitter on a cluster

On Alliance clusters (Nibi), `pip install -r requirements-tree-sitter.txt` fails: pip does not take PyPI's ready-built Linux wheels there, so it compiles the grammars from source, and the compiler picks up an older `tree_sitter/parser.h` from the system (`unknown type name 'TSCharacterRange'`, `'TSLanguage' has no member named ...`). Changing the grammar version does not help. Because one failed build stops the whole `pip install`, none of the parsers gets installed.

Install PyPI's ready-built wheels instead, from the project root on a **login node**, with the HPC venv active (the venv the jobs use: `slurm.venv`, else `.venv-hpc`):

```bash
module load gcc arrow python/3.11
source .venv-hpc/bin/activate
```

1. Download the wheels for Linux and Python 3.11 (the versions in `requirements-tree-sitter.txt`):

   ```bash
   pip download --no-deps --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.11 --implementation cp -d wheels/tree-sitter -r requirements-tree-sitter.txt
   ```

2. The Alliance pip also refuses wheels whose file name says `manylinux`, so rename the platform tag (the wheels only need the C library):

   ```bash
   cd wheels/tree-sitter && for f in *manylinux*.whl; do mv "$f" "${f%%-manylinux*}-linux_x86_64.whl"; done; ls; cd -
   ```

   `ls` should list six wheels: `tree_sitter` and `tree_sitter_{go,java,python,ruby,rust}`.

3. Install them:

   ```bash
   pip install --no-deps wheels/tree-sitter/*.whl
   ```

4. Check that all five parsers load and parse:

   ```bash
   python -c "from utilities.token_weights import _parsers, detect_language; print(sorted(_parsers())); print(detect_language('fn main() { let x = 1; }'), detect_language('class A\n  def f; end\nend\n'))"
   ```

   It should print `['Go', 'Java', 'Python', 'Ruby', 'Rust']` and `Rust Ruby`. `No module named 'tree_sitter'` means the wrong venv is active or step 3 did not run; `[]` with a warning means a parser is missing.

Do not extract `weighted_pool` until step 4 passes: without the parsers every file silently gets the regex weights. `wheels/` is gitignored. pyenchant (the optional dictionary rule, in `requirements.txt`) is not needed: `weighted_pool` runs with that rule off.

### Outputs

| Folder | Contents |
|---|---|
| `submission/` | final deliverables of our own attacks: `sample_id, membership_score` for all 5,000 validation rows |
| `Output/Baselines/` | baseline score files (same format and names, saved after every batch) and `validation_with_baseline_predictions.csv` (SERSEM / CalibratedProbs flags) |
| `Output/Results/<model>.csv` | AUC-ROC, TPR@1%FPR, runtime and memory per attack, overall and per language. S_nov and S_final are filled by `build_novelty_baseline.py` (baselines) and `evaluate.py` (other attacks) |
| `Output/Figures/` | ROC curves (PDF + PNG), one per model, attack, split and eval set (`--save-reports` only) |
| `Output/Tables/` | results table for each model, split and eval set (LaTeX + PDF; `--save-reports` only) |
| `Output/NoveltyBaseline/` | written by `build_novelty_baseline.py`: one table per partition, which members each reference caught at 1% FPR, plus `k_i` and `N` |
| `Output/Logs/` | one log per run (same name as its submission file) plus `novelty_baseline_*.log` and `evaluate_*.log`, appended on resume, with progress every 10% and any traceback |

File names have no timestamps, so re-runs overwrite the figures and tables. Logs are the exception: they are appended to.

S_nov is estimated only from our own baselines, so `--reference` needs at least two baselines run on the same model and eval set. Validation rows without labels are scored for the submission but left out of the metrics.
