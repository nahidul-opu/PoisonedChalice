"""Generic engine: run a function over the files of one or more splits and hand its outputs to a Job.

`run(job, fn, argv)` parses the shared CLI plus the job's options, then for each --split (its own run and log):
loads the rows, skips an empty split, asks the job what is already done, handles --overwrite, stops
when the output holds ids outside the split, and runs `fn(texts, ctx) -> list` (one output per file)
in batches over the remaining files, passing every batch to `job.write`. The model is loaded once,
lazily, on the first split with files left to process; `ctx` holds model, tokenizer, device,
max_length and args.

A Job owns one kind of output; the front ends are utilities.attack (`ScoreJob`, `run_attack`) and
utilities.extraction (`FeatureJob`, `run_extraction`). All CLI options beyond the shared ones
come from the job (`Job.add_cli_args`), including the script's own (`add_args` given to the job);
they are available as `ctx.args`.
"""
import argparse
import logging
import sys
import time
from types import SimpleNamespace
from typing import Optional

import pandas as pd
import torch
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .config import CONFIG_PATH, get_path_setting
from .data import LANGUAGES, eval_set_name, load_hf_token, load_split
from .log import setup_logging
from .model import default_max_length, get_device, load_model, model_name
from .splits import PARTITIONS, load_partition
from .utils import OUTPUT_DIR

logger = logging.getLogger(__name__)

HF_SPLITS = ("train", "validation")
SPLITS = HF_SPLITS + PARTITIONS


class Job:
    """One kind of output. The engine calls, per split:

    open -> [clear if --overwrite] -> check -> done_ids -> (nothing left: finish(df, None))
         -> prepare -> write (per batch) -> close -> finish(df, runtime)

    `runtime` is None when this session processed nothing (the output was already complete).
    """
    name = "job"  # shown in logs and the progress bar
    default_splits = ("validation",)

    def add_cli_args(self, parser: argparse.ArgumentParser) -> None:
        """Options of this kind of job and of the script that uses it."""

    def configure(self, args) -> None:
        """Called once after parsing, before any split."""

    def log_stem(self, split: str, env) -> str:
        """Name of the split's log file in Output/Logs (without .log)."""
        raise NotImplementedError

    def open(self, args, env) -> None:
        """Set up the split's output (args.split is the split)."""
        raise NotImplementedError

    def describe(self) -> str:
        """Where the split's output lives, for messages."""
        raise NotImplementedError

    def clear(self) -> None:
        """Delete the split's output (--overwrite)."""
        raise NotImplementedError

    def check(self) -> None:
        """Raise if the existing output cannot be resumed (e.g. made with other settings)."""

    def done_ids(self) -> set:
        """Ids already in the split's output."""
        raise NotImplementedError

    def prepare(self, df: pd.DataFrame, todo: pd.Index) -> pd.Index:
        """Before processing: may fill part of the output another way; returns the ids still to process."""
        return todo

    def write(self, ids, outputs: list) -> None:
        """Store one batch of outputs."""
        raise NotImplementedError

    def close(self) -> None:
        """After processing (also on an error): flush buffers."""

    def finish(self, df: pd.DataFrame, runtime: Optional[dict]) -> None:
        """After the split is complete."""


def positive_int(value: str) -> int:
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
    p.add_argument("--batch-size", type=positive_int, default=1)
    p.add_argument("--sample-limit", type=positive_int, default=None, help="rows per language (smoke tests)")
    p.add_argument("--config", default=str(CONFIG_PATH), help="JSON with hf_token, cache_dir, hf_home, seed")
    p.add_argument("--cache-dir", default=None, help="dataset cache (default: cache_dir in --config, else .cache)")
    p.add_argument("--overwrite", action="store_true",
                   help="delete the split's existing output and process it from scratch (otherwise a partial "
                        "output is resumed and a complete one is kept)")
    return p


def load_rows(split: str, args, token) -> pd.DataFrame:
    """Rows of a split: an HF split, or a partition (utilities.splits) of one."""
    if split in PARTITIONS:
        return load_partition(split, args.languages, args.cache_dir, token, args.sample_limit,
                              config_path=args.config)
    return load_split(args.languages, split, args.cache_dir, token, args.sample_limit)


def run(job: Job, fn, argv=None) -> None:
    """Parse the CLI (shared + the job's options) and run `fn` over every --split, writing through `job`."""
    doc = sys.modules[fn.__module__].__doc__ or "Run a function over the files of a split."
    parser = build_parser(doc.strip().split("\n\n")[0], job.default_splits)
    job.add_cli_args(parser)
    args = parser.parse_args(argv)
    args.cache_dir = args.cache_dir or str(get_path_setting("cache_dir", ".cache", args.config))
    job.configure(args)

    device = get_device()
    env = SimpleNamespace(model_name=model_name(args.model), eval_set=eval_set_name(args.languages, args.sample_limit),
                          token=load_hf_token(args.config), device=device)
    loaded = {}  # model, tokenizer, max_length, dtype: loaded on the first split that needs them

    def get_model() -> dict:
        if not loaded:
            logger.info("Loading model %s on %s", args.model, device)
            tokenizer, model = load_model(args.model, device, env.token)
            loaded.update(model=model, tokenizer=tokenizer, max_length=default_max_length(model, tokenizer),
                          dtype=str(next(model.parameters()).dtype).replace("torch.", ""))
        return loaded

    env.get_model = get_model
    for split in dict.fromkeys(args.split):  # in the given order, without repeats
        split_args = argparse.Namespace(**{**vars(args), "split": split})
        setup_logging(OUTPUT_DIR / "Logs" / f"{job.log_stem(split, env)}.log")  # appended on resume
        logger.info("=== %s | split %s | args: %s", job.name, split, vars(split_args))
        try:
            _run_split(job, fn, split_args, env)
        except Exception:
            logger.exception("%s failed", job.name)
            raise
        finally:
            _free_memory(device)


def _run_split(job: Job, fn, args, env) -> None:
    df = load_rows(args.split, args, env.token)
    if df.empty:
        logger.warning("No rows in split %s for languages %s with sample limit %s: skipping this split",
                       args.split, " ".join(args.languages), args.sample_limit)
        return
    job.open(args, env)
    if args.overwrite:
        if job.done_ids():
            logger.info("=== overwrite: deleting %s ===", job.describe())
        job.clear()  # also leftovers without processed files (e.g. a store's meta.json)
    job.check()
    done = job.done_ids()
    outside = done - set(df.index)
    if outside:
        raise ValueError(f"{job.describe()} holds {len(outside):,} ids that are not in split {args.split} "
                         f"(e.g. {sorted(outside)[0]}); pass --overwrite to process this split from scratch")
    todo = df.index[~df.index.isin(list(done))]
    if not len(todo):
        logger.info("Nothing left to process: %s holds all %s files of split %s (--overwrite processes it again)",
                    job.describe(), f"{len(df):,}", args.split)
        job.finish(df, None)
        return
    if done:
        logger.info("Resuming %s: %s/%s files already done", job.describe(), f"{len(done):,}", f"{len(df):,}")
    todo = job.prepare(df, todo)
    runtime = None
    try:
        if len(todo):
            runtime = _process(job, fn, args, df, todo, env)
    finally:
        job.close()
    job.finish(df, runtime)


def _process(job: Job, fn, args, df: pd.DataFrame, todo: pd.Index, env) -> dict:
    """Run `fn` over the `todo` files in batches, passing each batch to job.write; returns the runtime."""
    device = env.device
    m = env.get_model()
    logger.info("model=%s device=%s dtype=%s max_length=%s split=%s eval_set=%s job=%s n=%d to_process=%d",
                args.model, device, m["dtype"], m["max_length"], args.split, env.eval_set, job.name, len(df), len(todo))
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
        for i in tqdm(range(0, len(texts), args.batch_size), desc=job.name):
            batch_ids = todo[i:i + args.batch_size]
            outputs = fn(texts[i:i + args.batch_size], ctx)
            if len(outputs) != len(batch_ids):
                raise ValueError(f"{job.name}: {len(outputs)} outputs for a batch of {len(batch_ids)} files")
            job.write(batch_ids, outputs)
            peak = max(peak, _peak_mem_mb(device))
            n_done += len(batch_ids)
            while 100 * n_done / len(df) >= next_pct:  # readable progress for batch-job logs
                logger.info("processed %s/%s (%d%%)", f"{n_done:,}", f"{len(df):,}", next_pct)
                next_pct += 10
    ms_per_sample = 1000 * (time.perf_counter() - start) / len(texts)  # this session only
    return dict(max_length=m["max_length"], dtype=m["dtype"], ms_per_sample=ms_per_sample, peak_mem_mb=peak)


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
