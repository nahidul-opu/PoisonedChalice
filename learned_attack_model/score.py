"""Command line: score dev, test and validation with a trained run's saved checkpoints (no training).

    python -m learned_attack_model.score RUN_DIR [--model bigcode/starcoder2-3b] [--which best|last]

RUN_DIR is a run folder written by learned_attack_model.run (config.json, run.json, seed<k>_<which>.pt). Loads the
features the run's config uses (data.load_for_run, roles dev, test and validation), scores them with the `which`
checkpoint of every seed (mean logit), and writes, like run.py:

    <RUN_DIR>/scores_{dev,test,validation}.csv          sample_id,score
    <RUN_DIR>/metrics_<which>.json                      AUC and TPR@1%FPR on dev and test
    submission/submission_<model>_<name>_{validation,dev}_all.csv   (evaluate.py reads these)

Use it to re-score runs trained before train.py loaded the best epoch again. Test labels are read only for the
metrics. Run `python evaluate.py --model M --attacks <name>` afterwards for S_nov and S_final.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd

from utilities.log import setup_logging
from utilities.utils import OUTPUT_DIR

from .data import load_for_run, model_name
from .run import DEFAULT_MODEL, EVAL_SET, SCORED, role_metrics, submission_files, write_scores
from .train import load_run, write_json

log = logging.getLogger(__name__)


def build_parser():
    p = argparse.ArgumentParser(prog="python -m learned_attack_model.score", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="run folder (config.json, run.json, seed<k>_<which>.pt)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="target model (HF id or path) the features come from")
    p.add_argument("--which", choices=("best", "last"), default="best", help="checkpoint of every seed to score with")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    run = load_run(args.run_dir, which=args.which)
    cfg, mname = run.config, model_name(args.model)
    setup_logging(OUTPUT_DIR / "Logs" / f"score_{mname}_{cfg.name}_{args.which}_{EVAL_SET}.log")
    log.info("scoring %s with the %s checkpoints (epochs %s); args %s", args.run_dir, args.which,
             [s[f"{args.which}_epoch"] for s in run.meta["seeds"]], vars(args))

    data = load_for_run(cfg, args.model, SCORED, eval_set=EVAL_SET)
    scores = {}
    for role in SCORED:
        t0 = time.time()
        scores[role] = run.predict(data[role])
        log.info("  %s: %d files in %.1fs", role, len(data[role]), time.time() - t0)
        write_scores(args.run_dir / f"scores_{role}.csv", data[role].ids, scores[role])

    metrics = {role: role_metrics(data[role], scores[role]) for role in ("dev", "test")}
    for role, path in zip(("validation", "dev"), submission_files(mname, cfg)):
        tmp = path.with_name(path.name + ".tmp")
        pd.DataFrame({"membership_score": scores[role]}, index=pd.Index(data[role].ids, name="sample_id")).to_csv(
            tmp, columns=["membership_score"])
        os.replace(tmp, path)
        log.info("  wrote %s", path)
    write_json({"name": cfg.name, "which": args.which, "model": args.model, "metrics": metrics,
                "epochs": [s[f"{args.which}_epoch"] for s in run.meta["seeds"]]},
               args.run_dir / f"metrics_{args.which}.json")
    d, t = metrics["dev"], metrics["test"]
    log.info("%s (%s): dev AUC %.4f TPR@1%% %.3f | test AUC %.4f TPR@1%% %.3f", cfg.name, args.which, d["auc"],
             d["tpr@1%fpr"], t["auc"], t["tpr@1%fpr"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
