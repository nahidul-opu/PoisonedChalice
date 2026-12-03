"""Training of one run config.

    run = train(cfg, train_data, dev_data, out_dir)      # cfg: config.RunConfig; data: data.FeatureData
    scores = run.predict(test_data)                       # mean logit over the seeds; NaN for files without a record
    run = load_run(out_dir / cfg.name, which="last")      # "best" (default) or "last" checkpoints

Every setting comes from the run config; nothing here reads globals. Labels are read only from the train and dev
data; predict() never reads them. Statistics for the input standardisation are fitted on the training rows only. Every check
(labels, inputs, model options) runs before anything is written or an old run is deleted.

Files in <out_dir>/<cfg.name>/:
    config.json       the run config with every default filled in (config.load_config reads it back)
    seed<k>_best.pt   the epoch with the best dev metric (train.select_on), rewritten whenever dev improves
    seed<k>_last.pt   the model when training stopped: early stop, epoch limit, Ctrl-C or an error (not when the
                      process is killed, e.g. by a Slurm time limit)
    run.json          the inputs, input sizes and, per seed, the best and last epoch, the stop
                      reason and the per-epoch history; written when training ends, status "complete", or "stopped"
                      after Ctrl-C or an error
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from utilities.metrics import auc_roc, tpr_at_fpr

from . import build_model, rebuild_model
from .config import RunConfig, load_config, save_config
from .data import FeatureData
from .layers import InputStats

log = logging.getLogger(__name__)


def auto_device():
    # cuda, else mps, else cpu
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def model_logits(model, data: FeatureData, rows, device, batch_size):
    model.eval()
    out = np.empty(len(rows), np.float32)
    for i in range(0, len(rows), batch_size):
        r = rows[i:i + batch_size]
        h, x = data.batch(r)
        h, x = torch.from_numpy(h).to(device), None if x is None else torch.from_numpy(x).float().to(device)
        out[i:i + len(r)] = model(h, x).float().cpu().numpy()
    return out
    return out


def dev_metrics(tc, y, scores):
    if not np.isfinite(scores).all():
        return {"dev_auc": math.nan, "dev_tpr": math.nan, "dev_select": math.nan}
    auc, tpr = auc_roc(y, scores), tpr_at_fpr(y, scores)
    select = {"auc": auc, "tpr": tpr}.get(tc.select_on)
    if select is None:  # "pauc": standardised partial AUC up to select_max_fpr
        select = float(roc_auc_score(y, scores, max_fpr=tc.select_max_fpr))
    return {"dev_auc": auc, "dev_tpr": tpr, "dev_select": select}


def param_groups(model, weight_decay):
    decay, rest = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bias = name.rsplit(".", 1)[-1].startswith("bias")
        (decay if p.ndim >= 2 and not is_bias else rest).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]


def atomic_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def checkpoint(state_dict, model, cfg, picked, seed, epoch, kind, dev, stop_reason=None):
    return {"state_dict": {k: v.detach().cpu() for k, v in state_dict.items()}, "config": model.config,
            "shapes": model.shapes, "inputs": picked, "run": cfg.name, "seed": seed, "epoch": epoch, "kind": kind,
            "dev": dev, "stop_reason": stop_reason}


@dataclass
class Run:
    """A trained run: one model per seed (the best or the last checkpoints) and how it was trained."""
    config: RunConfig
    run_dir: Path
    inputs: dict
    models: list
    meta: dict
    which: str = "best"
    histories: list = field(default_factory=list)  # one DataFrame per seed (epoch, train_loss, dev_auc, ...)

    def predict(self, data: FeatureData, batch_size=None) -> np.ndarray:
        """Scores of every file of `data`"""
        if not self.models:
            raise ValueError(f"{self.run_dir}: no trained model")
        if data.inputs != self.inputs:
            raise ValueError(f"the data holds {data.inputs}, the run was trained on {self.inputs}")
        device = next(self.models[0].parameters()).device
        rows = np.arange(len(data))
        bs = batch_size or self.config.train.eval_batch_size
        scores = np.mean([model_logits(m, data, rows, device, bs) for m in self.models], axis=0)
        scores[~data.valid] = np.nan
        return scores


def train(cfg: RunConfig, train_data: FeatureData, dev_data: FeatureData, out_dir, overwrite=False) -> Run:
    """Train `cfg` on train_data (its valid rows) with early stopping on dev_data; save to <out_dir>/<cfg.name>/.

    An existing run folder raises FileExistsError unless overwrite=True, which deletes it, but only after every
    check has passed.
    """
    tc = cfg.train
    run_dir = Path(out_dir) / cfg.name
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{run_dir} already holds a run; pass overwrite=True to replace it")

    for role, d in (("train", train_data), ("dev", dev_data)):
        if d.y is None:
            raise ValueError(f"the {role} data has no labels")

    picked = train_data.inputs
    if dev_data.inputs != picked:
        raise ValueError(f"train and dev data hold different inputs: {picked} vs {dev_data.inputs}")
    tr_rows, dev_rows = np.flatnonzero(train_data.valid), np.flatnonzero(dev_data.valid)
    y_tr, y_dev = train_data.y[tr_rows], dev_data.y[dev_rows]

    for role, y in (("train", y_tr), ("dev", y_dev)):
        if y.all() or not y.any():
            raise ValueError(f"the valid {role} rows hold only one class ({len(y)} rows)")

    if train_data.x is not None:  # every picked scalar needs values at every picked block (not NaN everywhere)
        empty = ~np.isfinite(train_data.x[tr_rows]).any(axis=0)  # [N, F]
        if empty.any():
            pairs = [(picked["blocks"][t], picked["scalars"][f]) for t, f in zip(*np.nonzero(empty))]
            raise ValueError(f"scalar features have no values at these (block, scalar) pairs: {pairs}; pick blocks "
                             "where the per-token store has them, or drop the scalars")

    device = auto_device()
    stats = InputStats.fit(list(train_data.hid.values()), train_data.x, tr_rows)
    build_model(cfg.arch, stats, **cfg.model)  # raises now if the arch cannot use these inputs

    if run_dir.exists() and overwrite:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    save_config(cfg, run_dir / "config.json")
    meta = {"name": cfg.name, "arch": cfg.arch, "status": "running", "inputs": picked, "shapes": stats.shapes, "n_weights": None, "n_train": len(tr_rows),
            "n_dev": len(dev_rows), "device": device, "seeds": []}
    log.info("%s: %s on %s; %d training files, %d dev files; inputs %s", cfg.name, cfg.arch, device,
             len(tr_rows), len(dev_rows), picked)

    models, histories = [], []
    try:
        for seed in tc.seeds:
            model = _train_seed(cfg, seed, stats, picked, train_data, tr_rows, y_tr, dev_data, dev_rows, y_dev,
                                device, run_dir, meta)
            models.append(model)
            histories.append(pd.DataFrame(meta["seeds"][-1]["history"]))
    except BaseException:
        meta["status"] = "stopped"
        write_json(meta, run_dir / "run.json")
        raise

    meta["status"] = "complete"
    write_json(meta, run_dir / "run.json")
    
    return Run(cfg, run_dir, picked, models, meta, "best", histories)


def make_loss(tc, n_train, device):
    if tc.loss == "bce":
        return lambda logit, target, index: F.binary_cross_entropy_with_logits(logit, target)
    from libauc.losses import pAUC_DRO_Loss 

    pauc = pAUC_DRO_Loss(data_len=n_train, gamma=tc.pauc_gamma, margin=tc.pauc_margin, Lambda=tc.pauc_lambda,
                         device=device)

    def loss(logit, target, index):
        bce = F.binary_cross_entropy_with_logits(logit, target) if tc.loss == "bce+pauc" else None
        pos = target == 1
        if pos.all() or not pos.any():
            p = logit.sum() * 0.0
        else:
            p = pauc(torch.sigmoid(logit).view(-1, 1), target.view(-1, 1), index)
        return p if bce is None else bce + tc.pauc_weight * p

    return loss


def _train_seed(cfg, seed, stats, picked, train_data, tr_rows, y_tr, dev_data, dev_rows, y_dev, device, run_dir, meta):
    # One seed: train with early stopping; save best (on every improvement) and last (when it stops, however it
    # stops); append the seed's summary to meta["seeds"]; return the model with the best epoch's weights.
    tc = cfg.train
    torch.manual_seed(seed)
    model = build_model(cfg.arch, stats, **cfg.model).to(device)
    meta["n_weights"] = model.n_weights()
    if seed == tc.seeds[0]:
        log.info("  %s", model.describe())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=tc.lr)
    n, bs = len(tr_rows), tc.batch_size
    warmup = tc.warmup_epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
    gen = torch.Generator().manual_seed(seed)
    target_all = torch.from_numpy(y_tr.astype(np.float32))
    loss_fn = make_loss(tc, n, device)
    best, best_state, best_epoch, bad, history = -math.inf, None, None, 0, []
    stop_reason, t0 = "max_epochs", time.time()
    try:
        for epoch in range(tc.epochs):
            model.train()
            t_epoch, total = time.time(), 0.0
            perm = torch.randperm(n, generator=gen).numpy()
            for i in range(0, n, bs):
                idx = np.sort(perm[i:i + bs])  # sorted reads are faster on memmaps; order within a batch is irrelevant
                h, x = train_data.batch(tr_rows[idx])
                h, x = torch.from_numpy(h).to(device), None if x is None else torch.from_numpy(x).float().to(device)
                logit = model(h, x)
                loss = loss_fn(logit.float(), target_all[idx].to(device), torch.from_numpy(idx).to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if tc.clip_norm:
                    torch.nn.utils.clip_grad_norm_(params, tc.clip_norm)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            s = model_logits(model, dev_data, dev_rows, device, tc.eval_batch_size)
            row = {"epoch": epoch, "train_loss": total / n, **dev_metrics(tc, y_dev, s),
                   "lr": float(opt.param_groups[0]["lr"]), "seconds": time.time() - t_epoch}
            history.append(row)
            log.info("  seed %d epoch %3d  train %s %.4f  dev AUC %.4f  dev TPR@1%% %.3f  dev %s %.4f  (%.0fs)", seed,
                     epoch, tc.loss, row["train_loss"], row["dev_auc"], row["dev_tpr"], tc.select_on, row["dev_select"],
                     row["seconds"])
            if row["dev_select"] > best:  # NaN never improves
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_save(checkpoint(state, model, cfg, picked, seed, epoch, "best", row),
                            run_dir / f"seed{seed}_best.pt")
                best, best_epoch, best_state, bad = row["dev_select"], epoch, state, 0  # only once the file is saved
            else:
                bad += 1
                if bad >= tc.patience:
                    stop_reason = "early_stop"
                    break
    except BaseException as err:
        stop_reason = "interrupted" if isinstance(err, KeyboardInterrupt) else f"error: {type(err).__name__}: {err}"
        raise
    finally:
        last_epoch = len(history) - 1  # last completed epoch (-1: none); if stopped mid-epoch, weights are mid-epoch
        meta["seeds"].append({"seed": seed, "stop_reason": stop_reason, "best_epoch": best_epoch,
                              "best_dev": history[best_epoch] if best_epoch is not None else None,
                              "last_epoch": last_epoch, "seconds": time.time() - t0, "history": history})
        try:
            atomic_save(checkpoint(model.state_dict(), model, cfg, picked, seed, last_epoch, "last",
                                   history[-1] if history else None, stop_reason), run_dir / f"seed{seed}_last.pt")
        except Exception:  # noqa: BLE001 - never hide the error that stopped training
            log.exception("could not save the last checkpoint of seed %d", seed)
        log.info("  seed %d: %s after %d epochs; best dev %s %.4f at epoch %s", seed, stop_reason, len(history),
                 tc.select_on, best, best_epoch)
    if best_state is None:
        raise RuntimeError(f"seed {seed}: no epoch gave a finite dev {tc.select_on}")
    model.load_state_dict(best_state)
    return model.eval()


def load_run(run_dir, which="best") -> Run:
    """A saved run with the `which` ("best" or "last") checkpoint of every seed in run.json (on cuda, else mps,
    else cpu)."""
    if which not in ("best", "last"):
        raise ValueError(f"which must be 'best' or 'last', got {which!r}")
    run_dir = Path(run_dir)
    if not (run_dir / "run.json").exists():
        raise FileNotFoundError(f"{run_dir} has no run.json (not a run folder)")
    meta = json.loads((run_dir / "run.json").read_text())
    if meta["status"] != "complete":
        log.warning("%s: training %s (%s)", run_dir, meta["status"], [s["stop_reason"] for s in meta["seeds"]])
    cfg = load_config(run_dir / "config.json")
    device = auto_device()
    models = []
    for s in meta["seeds"]:
        path = run_dir / f"seed{s['seed']}_{which}.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing (seed {s['seed']}: {s['stop_reason']})")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        models.append(rebuild_model(ckpt["config"], ckpt["shapes"], ckpt["state_dict"]).to(device).eval())
    histories = [pd.DataFrame(s["history"]) for s in meta["seeds"]]
    return Run(cfg, run_dir, meta["inputs"], models, meta, which, histories)
