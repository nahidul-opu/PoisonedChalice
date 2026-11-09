"""Shared CLI and pipeline for baseline attacks.

A baseline only defines `score_fn(texts, ctx) -> list[float]` (higher = more
likely member, NaN for inputs under 2 tokens) and calls `run_attack`.
Attack-specific CLI args go in `add_args(parser)`; they are available as
`ctx.args`. `attack` may be a callable `args -> name` when the name depends on
those args (e.g. MINK20).

`--split` takes one or more splits; each is its own run with its own score file,
log and Results rows. The model is loaded once, on the first split that has
files left to score.
"""
import argparse
import glob
import logging
import sys
import time
from types import SimpleNamespace

import pandas as pd
import torch
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .config import CONFIG_PATH, get_path_setting
from .data import LANGUAGES, eval_set_name, load_hf_token, load_split, run_name
from .log import setup_logging
from .metrics import auc_roc, threshold_at_fpr, tpr_at_fpr
from .model import default_max_length, get_device, load_model, model_name
from .reporting import (
    load_results, results_lock, results_path, save_results, save_results_table, save_roc_figure, upsert_results,
)
from .splits import HF_SPLIT_OF, PARTITIONS, load_partition
from .utils import OUTPUT_DIR, append_scores, read_scores, relative_path, submission_path, timestamp

logger = logging.getLogger(__name__)

HF_SPLITS = ("train", "validation")
SPLITS = HF_SPLITS + PARTITIONS
RUNTIME_COLS = ("max_length", "dtype", "ms_per_sample", "peak_mem_mb")


def _positive_int(value: str) -> int:
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return int(value)


def build_parser(description: str, default_splits=("validation",)) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", required=True, help="HF model id or local path")
    p.add_argument("--split", nargs="+", default=list(default_splits), choices=SPLITS,
                   help=f"one run per split: {' / '.join(HF_SPLITS)} (HF splits) or "
                        f"{' / '.join(PARTITIONS)} (partitions, see utilities.splits) "
                        f"(default: {' '.join(default_splits)})")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--batch-size", type=_positive_int, default=1)
    p.add_argument("--sample-limit", type=_positive_int, default=None, help="rows per language (smoke tests)")
    p.add_argument("--config", default=str(CONFIG_PATH), help="JSON with hf_token, cache_dir, hf_home, seed")
    p.add_argument("--cache-dir", default=None, help="dataset cache (default: cache_dir in --config, else .cache)")
    p.add_argument("--save-reports", action="store_true",
                   help="also write the results table (LaTeX + PDF) and the ROC figure (default: Results CSV only)")
    p.add_argument("--overwrite", action="store_true",
                   help="re-score from scratch if the submission file is already complete "
                        "(a partial file is always resumed)")
    return p


def _peak_mem_mb(device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return float("nan")


def _free_memory(device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def run_attack(attack, score_fn, add_args=None, argv=None, output_dir=None, default_splits=("validation",)) -> None:
    """Run an attack from the command line, once per --split; score files go to `output_dir` (default: submission/)."""
    doc = sys.modules[score_fn.__module__].__doc__ or "Membership inference baseline."
    parser = build_parser(doc.strip().split("\n\n")[0], default_splits)
    if add_args is not None:
        add_args(parser)
    args = parser.parse_args(argv)
    args.cache_dir = args.cache_dir or str(get_path_setting("cache_dir", ".cache", args.config))
    attack = attack(args) if callable(attack) else attack
    name = model_name(args.model)
    eval_set = eval_set_name(args.languages, args.sample_limit)
    token = load_hf_token(args.config)
    device = get_device()
    loaded = {}  # model, tokenizer, max_length, dtype: loaded on the first split that needs them

    def get_model() -> dict:
        if not loaded:
            logger.info("Loading model %s on %s", args.model, device)
            tokenizer, model = load_model(args.model, device, token)
            loaded.update(model=model, tokenizer=tokenizer, max_length=default_max_length(model, tokenizer),
                          dtype=str(next(model.parameters()).dtype).replace("torch.", ""))
        return loaded

    for split in dict.fromkeys(args.split):  # in the given order, without repeats
        run_args = argparse.Namespace(**{**vars(args), "split": split})
        stem = run_name(name, attack, split, eval_set)
        # One log per run (same stem as the submission file), appended on resume.
        setup_logging(OUTPUT_DIR / "Logs" / f"{stem}.log")
        logger.info("=== %s | split %s | args: %s", attack, split, vars(run_args))
        try:
            _run(attack, score_fn, run_args, name, eval_set, submission_path(stem, output_dir),
                 token, device, get_model)
        except Exception:
            logger.exception("%s failed", attack)
            raise
        finally:
            _free_memory(device)


def load_rows(split: str, args, token) -> pd.DataFrame:
    """Rows to score: an HF split, or a partition (utilities.splits) of one."""
    if split in PARTITIONS:
        return load_partition(split, args.languages, args.cache_dir, token, args.sample_limit,
                              config_path=args.config)
    return load_split(args.languages, split, args.cache_dir, token, args.sample_limit)


def related_splits(split: str) -> list:
    """Splits whose score files may already hold scores for this split's rows: a partition's HF split, or an
    HF split's partitions."""
    if split in PARTITIONS:
        return [HF_SPLIT_OF[split]]
    return [p for p in PARTITIONS if HF_SPLIT_OF[p] == split]


def reuse_scores(submission_file, todo, name: str, attack: str, tags: list) -> int:
    """Copy scores of `todo` ids from the score files of related splits (any eval set) into `submission_file`."""
    wanted, found = set(todo), {}
    for tag in tags:
        pattern = glob.escape(str(submission_file.parent / f"submission_{name}_{attack}_{tag}_")) + "*.csv"
        for path in sorted(glob.glob(pattern)):
            for sample_id, score in read_scores(path).items():
                if sample_id in wanted and sample_id not in found:
                    found[sample_id] = score
    if found:
        append_scores(submission_file, list(found), list(found.values()))
        logger.info("Reused %d scores from the score files of %s", len(found), ", ".join(tags))
    return len(found)


def previous_runtime(name: str, attack: str, tags: list, eval_set: str) -> dict:
    """Runtime columns of an earlier Results row (attack, first tag found, eval_set); NaN if none."""
    results = load_results(results_path(OUTPUT_DIR, name))
    for tag in tags:
        rows = results[(results["attack"] == attack) & (results["split"] == tag) &
                       (results["eval_set"] == eval_set) & (results["language"] == "ALL")]
        if len(rows):
            return {col: rows.iloc[0][col] for col in RUNTIME_COLS}
    return {col: float("nan") for col in RUNTIME_COLS}


def _run(attack, score_fn, args, name, eval_set, submission_file, token, device, get_model) -> None:
    tag = args.split
    # The submission file is the run's output, saved after every batch.
    # Exists and complete: record metrics from it (or re-score with --overwrite). Exists and partial: resume.
    df = load_rows(args.split, args, token)
    if df.empty:
        logger.warning("No rows in split %s for languages %s with sample limit %s: skipping this split",
                       tag, " ".join(args.languages), args.sample_limit)
        return
    saved = read_scores(submission_file)
    outside = set(saved) - set(df.index)
    complete = df.index.isin(list(saved)).all()
    if args.overwrite and (complete or outside):
        logger.info("=== overwrite: re-scoring %s ===", submission_file.name)
        submission_file.unlink()
        saved, outside, complete = {}, set(), False
    if outside:
        raise ValueError(f"{submission_file} holds {len(outside):,} ids that are not in split {tag} "
                         f"(e.g. {sorted(outside)[0]}); pass --overwrite to score this split from scratch")
    related = related_splits(args.split)
    runtime = None
    if complete:
        logger.info("%s already complete: %s. Recording metrics from the saved scores; pass --overwrite to "
                    "score again.", attack, submission_file)
    else:
        if saved:
            logger.info("Resuming %s: %d/%d files already scored", submission_file.name, len(saved), len(df))
        todo = df.index[~df.index.isin(list(saved))]
        reused = 0 if args.overwrite else reuse_scores(submission_file, todo, name, attack, related)
        todo = todo[~todo.isin(list(read_scores(submission_file)))]
        if len(todo):
            runtime = _score(attack, score_fn, args, eval_set, tag, df, todo, submission_file, device, get_model)
        elif reused:
            logger.info("Every remaining file was reused: no model needed")
    if runtime is None:  # nothing scored in this session: keep the runtime of the run that scored these files
        runtime = previous_runtime(name, attack, [tag] + related, eval_set)
    df["membership_score"] = df.index.map(read_scores(submission_file)).astype(float)
    logger.info("Submission: %s", submission_file)

    if "label" not in df.columns or df["label"].isna().all():
        logger.warning("No labels in this split: skipping metrics, figures and tables.")
        return
    record_metrics(attack, tag, eval_set, name, df, runtime, submission_file, args.save_reports)


def _score(attack, score_fn, args, eval_set, tag, df, todo, submission_file, device, get_model) -> dict:
    """Score the `todo` files, appending each batch to the submission file; returns the runtime columns."""
    m = get_model()
    logger.info("model=%s device=%s dtype=%s max_length=%s split=%s eval_set=%s attack=%s n=%d to_score=%d",
                args.model, device, m["dtype"], m["max_length"], tag, eval_set, attack, len(df), len(todo))
    ctx = SimpleNamespace(model=m["model"], tokenizer=m["tokenizer"], device=device, max_length=m["max_length"],
                          args=args)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()  # peak memory per split
    texts = df.loc[todo, "content"].tolist()
    peak = 0.0
    start = time.perf_counter()
    n_done = len(df) - len(todo)
    next_pct = 10 * (100 * n_done // len(df) // 10 + 1)  # first 10% step not yet reached
    with logging_redirect_tqdm():
        for i in tqdm(range(0, len(texts), args.batch_size), desc=f"Scoring ({attack})"):
            batch_ids = todo[i:i + args.batch_size]
            append_scores(submission_file, batch_ids, score_fn(texts[i:i + args.batch_size], ctx))
            peak = max(peak, _peak_mem_mb(device))
            n_done += len(batch_ids)
            while 100 * n_done / len(df) >= next_pct:  # readable progress for batch-job logs
                logger.info("scored %s/%s (%d%%)", f"{n_done:,}", f"{len(df):,}", next_pct)
                next_pct += 10
    ms_per_sample = 1000 * (time.perf_counter() - start) / len(texts)  # this session only
    return dict(max_length=m["max_length"], dtype=m["dtype"], ms_per_sample=ms_per_sample, peak_mem_mb=peak)


def record_metrics(attack, split, eval_set, name, df, runtime: dict, submission_file, save_reports: bool = False) -> None:
    """Metrics of df[label, membership_score, language] into Results (overall + per language); with
    `save_reports`, also the model's results table and the attack's ROC figure."""
    common = dict(attack=attack, split=split, eval_set=eval_set, **runtime, timestamp=timestamp(),
                  submission_file=relative_path(submission_file))
    rows = []
    for lan, g in [("ALL", df)] + list(df.groupby("language")):
        labels, s = g["label"], g["membership_score"]
        rows.append(dict(common, language=lan, n_samples=len(g), n_members=int(labels.fillna(False).sum()),
                         auc_roc=auc_roc(labels, s), tpr_at_1pct_fpr=tpr_at_fpr(labels, s),
                         threshold_1pct_fpr=threshold_at_fpr(labels, s)))

    # Results and the model's table are shared by parallel jobs: write them under a lock.
    # S_nov columns stay empty here; they are filled by the novelty step.
    results_file = results_path(OUTPUT_DIR, name)
    with results_lock(results_file):
        results = upsert_results(load_results(results_file), rows)
        save_results(results, results_file)
        table_paths = save_results_table(OUTPUT_DIR, name, split, eval_set, results) if save_reports else []
    logger.info("Results: %s", results_file)
    if save_reports:
        for path in table_paths:
            logger.info("Table: %s", path)
        for path in save_roc_figure(OUTPUT_DIR, name, attack, split, eval_set, df):
            logger.info("Figure: %s", path)

    overall = rows[0]
    logger.info("%s: AUC=%.4f  TPR@1%%FPR=%.4f", attack, overall["auc_roc"], overall["tpr_at_1pct_fpr"])
