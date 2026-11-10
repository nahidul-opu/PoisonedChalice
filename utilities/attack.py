"""Attacks on the engine (utilities.runner): `run_attack(attack, score_fn, ...)` and its `ScoreJob`.

An attack only defines `score_fn(texts, ctx) -> list[float]` (higher = more likely member, NaN for
inputs under 2 tokens) and calls `run_attack`. `attack` is the name, or a callable `args -> name`
when it depends on the attack's own args (e.g. MINK20).

Per split, scores are appended to submission_<model>_<attack>_<split>_<eval_set>.csv in `output_dir`
(default submission/; the baselines use Output/Baselines). Before scoring, scores of the same files
are copied from the files of related splits (test <-> validation, fit/dev <-> train, any eval set),
except with --overwrite. A labelled split gets its metrics in Results; --save-reports also writes
the results table and the ROC figure. A complete file records its metrics again without the model.
"""
import glob
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .data import run_name
from .metrics import auc_roc, threshold_at_fpr, tpr_at_fpr
from .reporting import (
    load_results, results_lock, results_path, save_results, save_results_table, save_roc_figure, upsert_results,
)
from .runner import Job, run
from .splits import HF_SPLIT_OF, PARTITIONS
from .utils import OUTPUT_DIR, append_scores, read_scores, relative_path, submission_path, timestamp

logger = logging.getLogger(__name__)

RUNTIME_COLS = ("max_length", "dtype", "ms_per_sample", "peak_mem_mb")


class ScoreJob(Job):
    """Scores in a score file per split; metrics in Results."""

    def __init__(self, attack, output_dir: Optional[Path] = None, default_splits=("validation",), add_args=None):
        self.attack, self.output_dir, self.default_splits = attack, output_dir, tuple(default_splits)
        self.add_args = add_args  # the attack script's own options (e.g. --k of MINK)

    def add_cli_args(self, parser) -> None:
        parser.add_argument("--save-reports", action="store_true",
                            help="also write the results table (LaTeX + PDF) and the ROC figure "
                                 "(default: Results CSV only)")
        if self.add_args is not None:
            self.add_args(parser)

    def configure(self, args) -> None:
        if callable(self.attack):
            self.attack = self.attack(args)
        self.name = self.attack

    def log_stem(self, split: str, env) -> str:  # also the score file's stem
        return run_name(env.model_name, self.attack, split, env.eval_set)

    def open(self, args, env) -> None:
        self.args, self.env = args, env
        self.file = submission_path(self.log_stem(args.split, env), self.output_dir)

    def describe(self) -> str:
        return str(self.file)

    def clear(self) -> None:
        self.file.unlink(missing_ok=True)

    def done_ids(self) -> set:
        return set(read_scores(self.file))

    def prepare(self, df: pd.DataFrame, todo: pd.Index) -> pd.Index:
        if not self.args.overwrite:
            reuse_scores(self.file, todo, self.env.model_name, self.attack, related_splits(self.args.split))
        return todo[~todo.isin(list(read_scores(self.file)))]

    def write(self, ids, outputs) -> None:
        append_scores(self.file, ids, outputs)

    def finish(self, df: pd.DataFrame, runtime: Optional[dict]) -> None:
        split, name, eval_set = self.args.split, self.env.model_name, self.env.eval_set
        if runtime is None:  # nothing scored in this session: keep the runtime of the run that scored these files
            runtime = previous_runtime(name, self.attack, [split] + related_splits(split), eval_set)
        df = df.assign(membership_score=df.index.map(read_scores(self.file)).astype(float))
        logger.info("Submission: %s", self.file)
        if "label" not in df.columns or df["label"].isna().all():
            logger.warning("No labels in this split: skipping metrics, figures and tables.")
            return
        record_metrics(self.attack, split, eval_set, name, df, runtime, self.file, self.args.save_reports)


def run_attack(attack, score_fn, add_args=None, argv=None, output_dir=None, default_splits=("validation",)) -> None:
    """Run an attack from the command line, once per --split; score files go to `output_dir` (default: submission/)."""
    run(ScoreJob(attack, output_dir, default_splits, add_args), score_fn, argv)


def related_splits(split: str) -> list:
    """Splits whose score files may already hold scores for this split's rows: a partition's HF split, or an
    HF split's partitions."""
    if split in PARTITIONS:
        return [HF_SPLIT_OF[split]]
    return [p for p in PARTITIONS if HF_SPLIT_OF[p] == split]


def reuse_scores(submission_file: Path, todo, name: str, attack: str, splits: list) -> int:
    """Copy scores of `todo` ids from the score files of `splits` (any eval set) into `submission_file`."""
    wanted, found = set(todo), {}
    for split in splits:
        pattern = glob.escape(str(submission_file.parent / f"submission_{name}_{attack}_{split}_")) + "*.csv"
        for path in sorted(glob.glob(pattern)):
            for sample_id, score in read_scores(path).items():
                if sample_id in wanted and sample_id not in found:
                    found[sample_id] = score
    if found:
        append_scores(submission_file, list(found), list(found.values()))
        logger.info("Reused %d scores from the score files of %s", len(found), ", ".join(splits))
    return len(found)


def previous_runtime(name: str, attack: str, splits: list, eval_set: str) -> dict:
    """Runtime columns of an earlier Results row (attack, first split found, eval_set); NaN if none."""
    results = load_results(results_path(OUTPUT_DIR, name))
    for split in splits:
        rows = results[(results["attack"] == attack) & (results["split"] == split) &
                       (results["eval_set"] == eval_set) & (results["language"] == "ALL")]
        if len(rows):
            return {col: rows.iloc[0][col] for col in RUNTIME_COLS}
    return {col: float("nan") for col in RUNTIME_COLS}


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
