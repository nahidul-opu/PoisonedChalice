"""Command line: train one run config, score every role, write the results. One call per Slurm array task.

    python -m learned_attack_model.run CONFIG.json [--model bigcode/starcoder2-3b] [--overwrite] [--fit-limit N]

Training (one config): loads the features the config uses (data.load_for_run: fit, dev, test, validation), trains
(train.train: best and last checkpoints per seed), scores dev, test and validation with the best checkpoints, and
writes into <out-dir>/<name>/ (next to config.json, run.json and the checkpoints):

    scores_dev.csv, scores_test.csv, scores_validation.csv   sample_id,score (NaN for files without a record)
    metrics.json   AUC and TPR@1%FPR on dev and test, epochs, timings (attack_ms_per_file: the
                   attack model alone, not feature extraction); written last: it marks the run done

and the validation and dev scores in the submission format to submission/submission_<model>_<name>_
{validation,dev}_all.csv, so `python evaluate.py --model M --attacks <name>` adds S_nov and S_final.

A run whose metrics.json exists is skipped (unless --overwrite), whatever settings it was made with: give a changed
config a new name. A run folder without metrics.json (stopped, or killed by a Slurm time limit) is resumed when its
config.json matches the run config: finished seeds are kept and the cut-off seed continues after its last completed
epoch (train.py, seed<k>_resume.pt), so resubmitting the same job finishes it. A folder of a different config, or
--overwrite, is trained again from the start. Old submission files are removed first either way. Test labels are read only for the metrics here, never by training or scoring.
Settings (the store roots in feature_dirs, seed, cache_dir with the partitions) come from the project's
config.json; the log goes to Output/Logs/.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from utilities.log import setup_logging
from utilities.metrics import auc_roc, tpr_at_fpr
from utilities.utils import OUTPUT_DIR, SUBMISSION_DIR, submission_path

from .config import load_config
from .data import ROLES, load_for_run, model_name
from .train import resumable, train, write_json

log = logging.getLogger(__name__)
SCORED = ("dev", "test", "validation")
DEFAULT_MODEL = "bigcode/starcoder2-3b"
EVAL_SET = "all"  # always the full feature stores (<split>_all)


def build_parser():
    p = argparse.ArgumentParser(prog="python -m learned_attack_model.run", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config_file", type=Path, help="run config JSON file")
    p.add_argument("--model", default=DEFAULT_MODEL, help="target model (HF id or path) the features come from")
    p.add_argument("--out-dir", type=Path, help="run folders go here "
                   "(default: Output/AttackModels/<model>/learned_attack_model)")
    p.add_argument("--fit-limit", type=int, help="train on a random subset of fit (quick runs)")
    p.add_argument("--overwrite", action="store_true", help="train again even if the run has metrics.json")
    return p


def role_metrics(data, scores):
    # AUC and TPR@1%FPR over the labelled files (NaN scores never flagged).
    return {"auc": auc_roc(data.y, scores), "tpr@1%fpr": tpr_at_fpr(data.y, scores), "n": len(data),
            "members": int(data.y.sum())}


def write_scores(path, ids, scores):
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame({"score": scores}, index=pd.Index(ids, name="sample_id")).to_csv(tmp)
    os.replace(tmp, path)


def submission_files(mname, cfg):
    return [submission_path(f"{mname}_{cfg.name}_{role}_{EVAL_SET}", SUBMISSION_DIR)
            for role in ("validation", "dev")]


def run_one(cfg_path, args):
    cfg = load_config(cfg_path)
    mname = model_name(args.model)
    
    out_dir = args.out_dir or OUTPUT_DIR / "AttackModels" / mname / "learned_attack_model"
    run_dir = Path(out_dir) / cfg.name

    setup_logging(OUTPUT_DIR / "Logs" / f"learned_{mname}_{cfg.name}_{EVAL_SET}.log")
    log.info("run config %s; args %s", cfg_path, vars(args))

    if (run_dir / "metrics.json").exists() and not args.overwrite:
        log.info("%s is done (metrics.json exists): skipped; --overwrite trains it again", run_dir)
        return 0

    unfinished = run_dir.exists() and any(run_dir.iterdir())
    resume = False
    if unfinished and not args.overwrite:
        why = resumable(run_dir, cfg)
        resume = why is None
        if resume:
            log.info("%s holds an unfinished run (no metrics.json): resuming it", run_dir)
        else:
            log.info("%s holds an unfinished run that cannot be resumed (%s): training it again from the start",
                     run_dir, why)

    t0 = time.time()
    data = load_for_run(cfg, args.model, ROLES, eval_set=EVAL_SET, fit_limit=args.fit_limit)
    load_seconds = time.time() - t0

    for path in submission_files(mname, cfg):  # an earlier run's scores must never outlive a retrain
        path.unlink(missing_ok=True)

    t0 = time.time()
    run = train(cfg, data["fit"], data["dev"], out_dir, overwrite=unfinished or args.overwrite, resume=resume)
    train_seconds = time.time() - t0

    scores, attack_ms = {}, None
    for role in SCORED:
        t0 = time.time()
        scores[role] = run.predict(data[role])
        if role == "validation":  # the attack model alone, on features in memory (not the LM forward pass)
            attack_ms = 1000 * (time.time() - t0) / len(data[role])
        write_scores(run_dir / f"scores_{role}.csv", data[role].ids, scores[role])

    metrics = {role: role_metrics(data[role], scores[role]) for role in ("dev", "test")}
    for role, path in zip(("validation", "dev"), submission_files(mname, cfg)):  # evaluate.py reads these
        tmp = path.with_name(path.name + ".tmp")
        pd.DataFrame({"membership_score": scores[role]}, index=pd.Index(data[role].ids, name="sample_id")).to_csv(
            tmp, columns=["membership_score"])
        os.replace(tmp, path)

    seeds = [{k: s[k] for k in ("seed", "best_epoch", "last_epoch", "stop_reason", "seconds")} for s in run.meta["seeds"]]
    result = {"name": cfg.name, "arch": cfg.arch, "model": args.model, "eval_set": EVAL_SET,
              "fit_limit": args.fit_limit, "inputs": run.inputs, "n_weights": run.meta["n_weights"],
              "n_train": run.meta["n_train"], "device": run.meta["device"],
              "metrics": metrics, "seeds": seeds, "load_seconds": load_seconds, "train_seconds": train_seconds,
              "attack_ms_per_file": attack_ms}
    write_json(result, run_dir / "metrics.json")  # last: marks the run done
    
    a = metrics["dev"], metrics["test"]
    log.info("%s: dev AUC %.4f TPR@1%% %.3f | test AUC %.4f TPR@1%% %.3f | train %.0fs, attack model %.3f ms/file "
             "-> %s", cfg.name, a[0]["auc"], a[0]["tpr@1%fpr"], a[1]["auc"], a[1]["tpr@1%fpr"], train_seconds,
             attack_ms, run_dir)
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.fit_limit is not None and args.fit_limit < 1:
        raise SystemExit("--fit-limit must be >= 1")
    return run_one(args.config_file, args)


if __name__ == "__main__":
    sys.exit(main())
