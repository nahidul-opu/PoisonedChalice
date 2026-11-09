"""Build the novelty reference tables of the dev and test partitions from the baseline score files.

For each partition, every baseline with a score file in Output/Baselines/ (or the ones named in
--reference) becomes a reference attack: its members caught at 1% FPR on that partition form one
0/1 column of Output/NoveltyBaseline/<model>_<partition>_<eval_set>.csv (rows = true members,
then k_i and N). On test, the SERSEM and CalibratedProbs flags of
Output/Baselines/validation_with_baseline_predictions.csv (joined by sample_id) are references too,
named SERSEM_FLAG and CALIBRATED_PROBS_FLAG. Score files of the partition or of its HF split count.
Each score baseline's leave-one-out S_nov and S_final go into its Results rows. CPU only.

Usage:
    python build_novelty_baseline.py --model bigcode/starcoder2-3b
    python build_novelty_baseline.py --model bigcode/starcoder2-3b --partitions test --reference LOSS SERSEM_FLAG
"""
import argparse
import logging
import sys

import pandas as pd

from utilities.config import CONFIG_PATH, get_path_setting
from utilities.data import LANGUAGES, eval_set_name, load_hf_token
from utilities.log import setup_logging
from utilities.model import model_name
from utilities.novelty import (
    FLAG_PARTITIONS, FLAG_REFERENCES, build_novelty, caught, discover_partition_attacks, load_flags, load_scores,
    metric_rows, novelty_path, partition_labels, s_nov, score_file, write_rows,
)
from utilities.utils import BASELINES_DIR, OUTPUT_DIR

logger = logging.getLogger(__name__)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="HF model id or local path (as given to the baselines)")
    p.add_argument("--partitions", nargs="+", default=["dev", "test"], choices=["dev", "test"])
    p.add_argument("--reference", nargs="+", default=None,
                   help="only these references (default: every baseline found, plus "
                        f"{' '.join(FLAG_REFERENCES)} on test)")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--sample-limit", type=int, default=None, help="must match the baseline runs")
    p.add_argument("--config", default=str(CONFIG_PATH))
    p.add_argument("--cache-dir", default=None, help="dataset cache (default: cache_dir in --config, else .cache)")
    args = p.parse_args(argv)
    if args.sample_limit is not None and args.sample_limit < 1:
        p.error("--sample-limit must be >= 1")
    args.cache_dir = args.cache_dir or str(get_path_setting("cache_dir", ".cache", args.config))
    return args


def build_partition(args, name: str, eval_set: str, partition: str) -> list:
    """Write the partition's reference table and its baselines' Results rows; returns summary rows."""
    frame = partition_labels(partition, args.languages, args.cache_dir, load_hf_token(args.config),
                             args.sample_limit, args.config)
    found = discover_partition_attacks(BASELINES_DIR, name, partition, eval_set)
    clash = [a for a in found if a in FLAG_REFERENCES]
    if clash:
        raise SystemExit(f"{partition}: score files in {BASELINES_DIR} are named like flag references "
                         f"({', '.join(clash)}); rename them")
    flags = list(FLAG_REFERENCES) if partition in FLAG_PARTITIONS else []
    wanted = list(dict.fromkeys(args.reference or found + flags))
    unknown = [r for r in wanted if r not in found and r not in FLAG_REFERENCES]
    if unknown:
        raise SystemExit(f"{partition}: no score file in {BASELINES_DIR} for {', '.join(unknown)} "
                         f"(found: {', '.join(found) or 'none'})")
    skipped = [r for r in wanted if r in FLAG_REFERENCES and r not in flags]
    if skipped:
        logger.info("%s: %s skipped (flags exist only for %s)", partition, ", ".join(skipped), ", ".join(FLAG_PARTITIONS))
    attacks = [r for r in wanted if r in found]
    flag_refs = [r for r in wanted if r in flags]

    scores, problems = {}, []
    for attack in attacks:
        path = score_file(BASELINES_DIR, name, attack, partition, eval_set)
        scores[attack], problem = load_scores(path, frame.index)
        if problem:
            problems.append(f"{attack}: {problem}")
    if problems:
        raise SystemExit(f"{partition}: cannot build the reference table:\n  " + "\n  ".join(problems))
    refs = {a: caught(frame, s) for a, s in scores.items()}
    refs.update(load_flags(flag_refs, frame.index))
    if not refs:
        raise SystemExit(f"{partition}: no reference attacks")

    members = frame.loc[frame["label"], "language"]
    novelty = build_novelty(members, refs)
    path = novelty_path(OUTPUT_DIR, name, partition, eval_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    novelty.to_csv(path)
    logger.info("%s: %s (N=%d: %s; |T|=%d members; k_i counts %s)", partition, path, len(refs), ", ".join(refs),
                len(members), novelty["k_i"].value_counts().sort_index().to_dict())

    summary, rows = [], []
    for ref, mask in refs.items():
        entry = dict(partition=partition, reference=ref, caught=int((mask & frame["label"]).sum()))  # members only
        if ref in scores:  # score baselines get Results rows; flags have no scores
            snov, n_ref = s_nov(mask, novelty, exclude=ref)
            ref_rows = metric_rows(ref, partition, eval_set, frame, scores[ref], snov, n_ref,
                                   score_file(BASELINES_DIR, name, ref, partition, eval_set))
            rows += ref_rows
            entry.update(auc=ref_rows[0]["auc_roc"], s_nov=snov, N=n_ref)  # ref_rows[0] is the ALL row
        summary.append(entry)
    if rows:
        write_rows(name, rows)
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    name = model_name(args.model)
    eval_set = eval_set_name(args.languages, args.sample_limit)
    setup_logging(OUTPUT_DIR / "Logs" / f"novelty_baseline_{name}_{eval_set}.log")
    logger.info("=== build_novelty_baseline | args: %s", vars(args))
    try:
        summary = [row for partition in dict.fromkeys(args.partitions)
                   for row in build_partition(args, name, eval_set, partition)]
    except SystemExit as exc:
        logger.error("%s", exc)
        return 1
    table = pd.DataFrame(summary)
    if "s_nov" in table:
        table["s_final"] = 0.5 * (table["auc"] + table["s_nov"])
        table["N"] = table["N"].astype("Int64")
    logger.info("References (S_nov leave-one-out; flags have no scores):\n%s",
                table.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
