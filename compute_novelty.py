"""Estimate S_nov / S_final from finished baseline submissions.

Reads each attack's submission file, finds the members it catches at 1% FPR,
writes Output/NoveltyBaseline/<model>_<split>_<eval_set>.csv (one 0/1 column per
reference attack, k_i, N), and fills s_nov_est / s_final_est / n_ref_attacks
in Output/Results/<model>.csv. Reference attacks are scored leave-one-out; other
attacks (e.g. your own method) are scored against all N references.

Usage:
    python compute_novelty.py --model bigcode/starcoder2-3b --split validation --reference LOSS MINK20
    python compute_novelty.py --model bigcode/starcoder2-3b --split validation \\
        --reference LOSS MINK20 --attacks LOSS MINK20 OURS
"""
import argparse
import logging
import sys

import pandas as pd

from utilities.config import CONFIG_PATH, get_path_setting
from utilities.data import LANGUAGES, eval_set_name, load_hf_token, load_split, run_name
from utilities.log import setup_logging
from utilities.metrics import auc_roc, caught_members
from utilities.model import model_name
from utilities.novelty import build_novelty, novelty_path, s_nov
from utilities.reporting import (
    load_results, refresh_s_nov, results_lock, results_path, save_results, save_results_table,
)
from utilities.utils import OUTPUT_DIR, PROJECT_ROOT, read_scores, submission_path

logger = logging.getLogger("compute_novelty")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="HF model id or local path (as given to the baselines)")
    p.add_argument("--split", default="validation", choices=["train", "validation"])
    p.add_argument("--reference", nargs="+", required=True, help="attacks that form N and k_i, e.g. LOSS MINK20")
    p.add_argument("--attacks", nargs="+", default=None,
                   help="attacks to score (default: the reference attacks)")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--sample-limit", type=int, default=None, help="must match the baseline runs")
    p.add_argument("--config", default=str(CONFIG_PATH), help="JSON with hf_token, cache_dir, hf_home")
    p.add_argument("--cache-dir", default=None, help="dataset cache (default: cache_dir in --config, else .cache)")
    args = p.parse_args(argv)
    args.cache_dir = args.cache_dir or str(get_path_setting("cache_dir", ".cache", args.config))
    return args


def load_submissions(attacks, name, split, eval_set, index) -> dict:
    """{attack: score Series over `index`}; fails if any file is missing or incomplete."""
    scores, problems = {}, []
    for attack in attacks:
        path = submission_path(run_name(name, attack, split, eval_set))
        saved = read_scores(path)
        missing = index.difference(list(saved))
        if not path.exists():
            problems.append(f"{attack}: missing {path.relative_to(PROJECT_ROOT)}")
        elif len(missing):
            problems.append(f"{attack}: incomplete {path.relative_to(PROJECT_ROOT)} "
                            f"({len(index) - len(missing)}/{len(index)} scored)")
        else:
            scores[attack] = pd.Series(saved).reindex(index).astype(float)
    if problems:
        message = "Cannot compute novelty:\n  " + "\n  ".join(problems)
        logger.error(message)
        raise SystemExit(1)
    return scores


def main(argv=None) -> None:
    args = parse_args(argv)
    name = model_name(args.model)
    eval_set = eval_set_name(args.languages, args.sample_limit)
    reference = list(dict.fromkeys(args.reference))
    attacks = list(dict.fromkeys(args.attacks or reference))
    setup_logging(OUTPUT_DIR / "Logs" / f"novelty_{name}_{args.split}_{eval_set}.log")
    logger.info("=== novelty | args: %s", vars(args))

    df = load_split(args.languages, args.split, args.cache_dir, load_hf_token(args.config), args.sample_limit)
    if "label" not in df.columns or df["label"].isna().all():
        logger.error("Split %r has no labels: S_nov needs them.", args.split)
        raise SystemExit(1)
    scores = load_submissions(list(dict.fromkeys(reference + attacks)), name, args.split, eval_set, df.index)

    caught = {a: pd.Series(caught_members(df["label"], s), index=df.index) for a, s in scores.items()}
    members = df.loc[df["label"].fillna(False).astype(bool), "language"]
    novelty = build_novelty(members, {a: caught[a] for a in reference})
    nov_file = novelty_path(OUTPUT_DIR, name, args.split, eval_set)
    nov_file.parent.mkdir(parents=True, exist_ok=True)
    novelty.to_csv(nov_file)
    logger.info("Novelty baseline: %s (N=%d: %s, |T|=%d members)",
                nov_file, len(reference), ", ".join(reference), len(members))

    summary, loo = [], {}
    for attack in attacks:
        snov, n_ref = s_nov(caught[attack], novelty, exclude=attack if attack in reference else None)
        auc = auc_roc(df["label"], scores[attack])
        loo[attack] = (snov, n_ref)
        summary.append(dict(attack=attack, reference=attack in reference, auc=auc,
                            caught=int(caught[attack].sum()), s_nov=snov, N=n_ref, s_final=0.5 * (auc + snov)))

    results_file = results_path(OUTPUT_DIR, name)
    with results_lock(results_file):
        results = load_results(results_file)
        have = set(results.loc[(results["split"] == args.split) & (results["eval_set"] == eval_set)
                               & (results["language"] == "ALL"), "attack"])
        for attack in attacks:
            if attack not in have:
                logger.warning("%s has no row in %s (its baseline run did not write metrics); "
                               "S_nov only shown below", attack, results_file.name)
        results = refresh_s_nov(results, args.split, eval_set, loo)
        save_results(results, results_file)
        table_paths = save_results_table(OUTPUT_DIR, name, args.split, eval_set, results)
    logger.info("Results: %s", results_file)
    for path in table_paths:
        logger.info("Table: %s", path)

    table = pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.4f}")
    logger.info("Summary (%s, %s):\n%s", args.split, eval_set, table)


if __name__ == "__main__":
    sys.exit(main())
