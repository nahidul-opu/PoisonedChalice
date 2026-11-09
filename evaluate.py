"""Evaluate attacks on the dev and test partitions: AUC-ROC, TPR@1%FPR, S_nov and S_final.

Needs the partition's novelty reference table (build_novelty_baseline.py). For each attack and
partition it reads the attack's score file from --scores-dir: the partition's own file
(submission_<model>_<attack>_<partition>_<eval_set>.csv), else the file of its HF split restricted to
the partition (validation for test, train for dev). It flags the members caught at 1% FPR, scores
S_nov against the N references (leave-one-out if the attack is itself a reference) and writes the
metrics, S_nov and S_final into the attack's Results rows. CPU only.

Usage:
    python evaluate.py --model bigcode/starcoder2-3b --attacks MY_ATTACK
    python evaluate.py --model bigcode/starcoder2-3b --attacks LOSS --scores-dir Output/Baselines --partitions test
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from utilities.config import CONFIG_PATH, get_path_setting
from utilities.data import LANGUAGES, eval_set_name, load_hf_token
from utilities.log import setup_logging
from utilities.model import model_name
from utilities.novelty import (
    attack_columns, caught, load_scores, metric_rows, novelty_path, partition_labels, s_nov, score_file, write_rows,
)
from utilities.reporting import save_results_table, save_roc_figure
from utilities.utils import OUTPUT_DIR, PROJECT_ROOT, SUBMISSION_DIR

logger = logging.getLogger(__name__)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="HF model id or local path (as given to the attack runs)")
    p.add_argument("--attacks", nargs="+", required=True, help="attack names, as in their score files")
    p.add_argument("--partitions", nargs="+", default=["dev", "test"], choices=["dev", "test"])
    p.add_argument("--scores-dir", type=Path, default=SUBMISSION_DIR,
                   help="folder of the score files (default: submission/; baselines: Output/Baselines)")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--sample-limit", type=int, default=None, help="must match the attack runs and the novelty table")
    p.add_argument("--save-reports", action="store_true", help="also write the results table and ROC figures")
    p.add_argument("--config", default=str(CONFIG_PATH))
    p.add_argument("--cache-dir", default=None, help="dataset cache (default: cache_dir in --config, else .cache)")
    args = p.parse_args(argv)
    if args.sample_limit is not None and args.sample_limit < 1:
        p.error("--sample-limit must be >= 1")
    if not args.scores_dir.is_absolute():
        args.scores_dir = PROJECT_ROOT / args.scores_dir
    args.cache_dir = args.cache_dir or str(get_path_setting("cache_dir", ".cache", args.config))
    return args


def evaluate_partition(args, name: str, eval_set: str, partition: str) -> list:
    """Results rows of every attack on one partition; returns summary rows."""
    path = novelty_path(OUTPUT_DIR, name, partition, eval_set)
    if not path.exists():
        raise SystemExit(f"{partition}: no novelty table {path}; run build_novelty_baseline.py first "
                         "(with the same --languages / --sample-limit)")
    novelty = pd.read_csv(path, index_col="sample_id")
    frame = partition_labels(partition, args.languages, args.cache_dir, load_hf_token(args.config),
                             args.sample_limit, args.config)
    members = frame.index[frame["label"]]
    if set(members) != set(novelty.index):
        raise SystemExit(f"{partition}: the members of {path.name} differ from this eval set's; rebuild it")

    scores, problems = {}, []
    for attack in dict.fromkeys(args.attacks):
        source = score_file(args.scores_dir, name, attack, partition, eval_set)
        scores[attack], problem = load_scores(source, frame.index)
        if problem:
            problems.append(f"{attack}: {problem} (in {args.scores_dir})")
        else:
            logger.info("%s on %s: scores from %s", attack, partition, source.name)
    if problems:
        raise SystemExit(f"{partition}: cannot evaluate:\n  " + "\n  ".join(problems))

    summary, rows = [], []
    for attack, s in scores.items():
        mask = caught(frame, s)
        loo = attack in attack_columns(novelty)
        snov, n_ref = s_nov(mask, novelty, exclude=attack if loo else None)
        attack_rows = metric_rows(attack, partition, eval_set, frame, s, snov, n_ref,
                                  score_file(args.scores_dir, name, attack, partition, eval_set))
        rows += attack_rows
        overall = attack_rows[0]  # the ALL row
        summary.append(dict(attack=attack, partition=partition, auc=overall["auc_roc"],
                            tpr=overall["tpr_at_1pct_fpr"], caught=int(mask.sum()), s_nov=snov, N=n_ref,
                            leave_one_out=loo, s_final=overall["s_final_est"]))
        if args.save_reports:
            for fig in save_roc_figure(OUTPUT_DIR, name, attack, partition, eval_set,
                                       frame.assign(membership_score=s)):
                logger.info("Figure: %s", fig)
    results = write_rows(name, rows)
    if args.save_reports:
        for table in save_results_table(OUTPUT_DIR, name, partition, eval_set, results):
            logger.info("Table: %s", table)
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    name = model_name(args.model)
    eval_set = eval_set_name(args.languages, args.sample_limit)
    setup_logging(OUTPUT_DIR / "Logs" / f"evaluate_{name}_{eval_set}.log")
    logger.info("=== evaluate | args: %s", vars(args))
    try:
        summary = [row for partition in dict.fromkeys(args.partitions)
                   for row in evaluate_partition(args, name, eval_set, partition)]
    except SystemExit as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Summary (%s, %s):\n%s", name, eval_set,
                pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
