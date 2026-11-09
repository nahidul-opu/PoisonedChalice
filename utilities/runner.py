"""Shared CLI and pipeline for baseline attacks.

A baseline only defines `score_fn(texts, ctx) -> list[float]` (higher = more
likely member, NaN for inputs under 2 tokens) and calls `run_attack`.
Attack-specific CLI args go in `add_args(parser)`; they are available as
`ctx.args`. `attack` may be a callable `args -> name` when the name depends on
those args (e.g. MINK20).
"""
import argparse
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .config import CONFIG_PATH, get_path_setting
from .data import LANGUAGES, eval_set_name, load_hf_token, load_split, run_name
from .log import setup_logging
from .metrics import auc_roc, threshold_at_fpr, tpr_at_fpr
from .model import default_max_length, get_device, load_model, model_name
from .splits import load_partition
from .reporting import (
    load_results, results_lock, results_path, save_results, save_results_table, save_roc_figure, upsert_results,
)
from .utils import OUTPUT_DIR, PROJECT_ROOT, append_scores, read_scores, submission_path, timestamp

logger = logging.getLogger(__name__)


SPLITS = ("train", "validation", "fit", "dev", "test")  # HF splits, plus the partitions of utilities.splits


def build_parser(description: str, default_splits=("validation",)) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", required=True, help="HF model id or local path")
    p.add_argument("--split", nargs="+", default=list(default_splits), choices=SPLITS,
                   help="one run per split: train / validation (HF splits), fit / dev (partitions of train) or "
                        f"test (labelled validation rows) (default: {' '.join(default_splits)})")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--sample-limit", type=int, default=None, help="rows per language (smoke tests)")
    p.add_argument("--config", default=str(CONFIG_PATH), help="JSON with hf_token, cache_dir, hf_home")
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
    for split in dict.fromkeys(args.split):  # in the given order, without repeats
        run_args = argparse.Namespace(**{**vars(args), "split": split})
        stem = run_name(name, attack, split, eval_set)
        # One log per run (same stem as the submission file), appended on resume.
        setup_logging(OUTPUT_DIR / "Logs" / f"{stem}.log")
        logger.info("=== %s | args: %s", attack, vars(run_args))
        try:
            _run(attack, score_fn, run_args, name, eval_set, stem, output_dir)
        except Exception:
            logger.exception("%s failed", attack)
            raise


def load_rows(split: str, args, token):
    """Rows to score: an HF split, or the fit / dev / test partition (utilities.splits) of one."""
    if split in ("fit", "dev", "test"):
        return load_partition(split, args.languages, args.cache_dir, token, args.sample_limit,
                              config_path=args.config)
    return load_split(args.languages, split, args.cache_dir, token, args.sample_limit)


def _run(attack, score_fn, args, name, eval_set, stem, output_dir=None) -> None:
    token = load_hf_token(args.config)
    device = get_device()

    # The submission file is the run's output, saved after every batch.
    # Exists and complete: skip (or re-score with --overwrite). Exists and partial: resume.
    submission_file = submission_path(stem, output_dir)
    df = load_rows(args.split, args, token)
    done = read_scores(submission_file)
    complete = len(done) > 0 and df.index.isin(list(done)).all()
    if complete and args.overwrite:
        logger.info("=== overwrite: re-scoring %s ===", submission_file.name)
        submission_file.unlink()
        done = {}
    elif complete:
        logger.info("%s already complete: %s. Nothing to do; pass --overwrite to score again.",
                    attack, submission_file)
        return
    elif done:
        logger.info("Resuming %s: %d/%d files already scored", submission_file.name, len(done), len(df))
    todo = df.index[~df.index.isin(list(done))]

    tokenizer, model = load_model(args.model, device, token)
    max_length = default_max_length(model, tokenizer)
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    logger.info("model=%s device=%s dtype=%s max_length=%s split=%s eval_set=%s attack=%s n=%d to_score=%d",
                args.model, device, dtype, max_length, args.split, eval_set, attack, len(df), len(todo))
    ctx = SimpleNamespace(model=model, tokenizer=tokenizer, device=device, max_length=max_length, args=args)

    # Score the remaining files, appending each batch to the submission file
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    texts = df.loc[todo, "content"].tolist()
    peak = 0.0
    start = time.perf_counter()
    n_done = len(done)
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
    ms_per_sample = 1000 * (time.perf_counter() - start) / max(len(texts), 1)  # this session only
    df["membership_score"] = df.index.map(read_scores(submission_file)).astype(float)
    logger.info("Submission: %s", submission_file)

    if "label" not in df.columns or df["label"].isna().all():
        logger.warning("No labels in this split: skipping metrics, figures and tables.")
        return

    runtime = dict(max_length=max_length, dtype=dtype, ms_per_sample=ms_per_sample, peak_mem_mb=peak)
    record_metrics(attack, args.split, eval_set, name, df, runtime, submission_file, args.save_reports)


def record_metrics(attack, split, eval_set, name, df, runtime: dict, submission_file, save_reports: bool = False) -> None:
    """Metrics of df[label, membership_score, language] into Results (overall + per language); with
    `save_reports`, also the model's results table and the attack's ROC figure."""
    common = dict(attack=attack, split=split, eval_set=eval_set, **runtime, timestamp=timestamp(),
                  submission_file=str(Path(submission_file).relative_to(PROJECT_ROOT)))
    rows = []
    for lan, g in [("ALL", df)] + list(df.groupby("language")):
        labels, s = g["label"], g["membership_score"]
        rows.append(dict(common, language=lan, n_samples=len(g), n_members=int(labels.fillna(False).sum()),
                         auc_roc=auc_roc(labels, s), tpr_at_1pct_fpr=tpr_at_fpr(labels, s),
                         threshold_1pct_fpr=threshold_at_fpr(labels, s)))

    # Results and the model's table are shared by parallel jobs: write them under a lock.
    # S_nov columns stay empty here; compute_novelty.py fills them.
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
    logger.info("%s: AUC=%.4f  TPR@1%%FPR=%.4f  (run compute_novelty.py for S_nov)",
                attack, overall["auc_roc"], overall["tpr_at_1pct_fpr"])
